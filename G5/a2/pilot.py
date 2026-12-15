#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=r"Protobuf gencode version .* older than the runtime",
    category=UserWarning,
    module=r"google\.protobuf\.runtime_version",
)

import rclpy
from px4_msgs.msg import AutosoaringControl, AutosoaringStatus
from rclpy.node import Node

from common.channel_state import write_state
from common.dds_qos import PX4_IN_QOS, PX4_OUT_QOS
from common.mavlink_telemetry import MavlinkState
from common.event_log import EventLog
from common.faults import FAULTS, make_fault
from common.glide_trigger import GlideTrigger
from common.landing_stop import (
    LANDING_EVENT,
    MISSION_LAST_WAYPOINT_EVENT,
    is_landing_flight_mode,
)
from common.offboard_path import horizontal_m
from common.soaring_admission import glide_admission_from_status
from common.mission_index import (
    MissionCurrentListener,
    mission_seq_reached,
    penultimate_geo_waypoint,
    penultimate_mission_seq,
    within_capture_m,
)

PREFAULT_GLIDE_S = 30.0
STATUS_MAX_AGE_S = 1.5
ADMISSION_TIMEOUT_S = 120.0


def _clock():
    try:
        from autosoaring_pkg import sim_time

        sim_time.start()
        return sim_time.now
    except Exception:
        origin = time.monotonic()
        return lambda: time.monotonic() - origin


class HySoarGlidePilot(Node):
    def __init__(self, run_dir: Path, airspeed_m_s: float, mavlink_url: str, fault_name: str):
        super().__init__("g5_a2_hysoar_glide")
        self._now = _clock()
        self._airspeed_m_s = airspeed_m_s
        self._state = MavlinkState(mavlink_url)
        mission_csv = run_dir / "mission_uploaded.csv"
        self._stop_at_seq = penultimate_mission_seq(mission_csv) if mission_csv.is_file() else None
        self._stop_geo = penultimate_geo_waypoint(mission_csv) if mission_csv.is_file() else None
        self._mission_current = MissionCurrentListener.try_create()
        self._mission_end_latched = False
        self._glide = GlideTrigger()
        self._requesting = False
        self._request_started_s: float | None = None
        self._admitted = False
        self._fault_due_s = None
        self._channel = make_fault(fault_name)
        self._events = EventLog(run_dir / "companion_events.csv")
        self._state_path = run_dir / "channel_state.json"
        self._last_phase = "prefault"
        self._done_at = None
        self._finish_started_at = None
        self._airborne_seen = False
        self._status: AutosoaringStatus | None = None
        self._status_recv_mono: float | None = None
        self._pub = self.create_publisher(AutosoaringControl, "/fmu/in/autosoaring_control", PX4_IN_QOS)
        self.create_subscription(
            AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, PX4_OUT_QOS
        )
        self.create_timer(0.5, self._tick)
        self._started = False

    def _on_status(self, msg: AutosoaringStatus) -> None:
        self._status = msg
        self._status_recv_mono = time.monotonic()

    def _admission(self):
        age = None if self._status_recv_mono is None else time.monotonic() - self._status_recv_mono
        st = self._status
        return glide_admission_from_status(
            fmu_soaring_phase=None if st is None else int(st.fmu_soaring_phase),
            soaring_mode_effective=None if st is None else int(st.soaring_mode_effective),
            soaring_exit_cause=None if st is None else int(st.soaring_exit_cause),
            status_age_s=age,
            max_age_s=STATUS_MAX_AGE_S,
        )

    def _time_s(self):
        t_s = self._now()
        if t_s > 1.0e8:
            return None
        return t_s

    def _tick(self) -> None:
        t_s = self._time_s()
        if t_s is None:
            return
        if not self._started:
            self._started = True
            geo_detail = ""
            if self._stop_geo is not None:
                seq, lat, lon = self._stop_geo
                geo_detail = (
                    f" stop_at_penultimate_seq={self._stop_at_seq}"
                    f" stop_geo_seq={seq} lat={lat:.7f} lon={lon:.7f}"
                )
            self._events.write(t_s, "pilot_start", f"A2 SOARING_GLIDE_FIXED{geo_detail}")
        if is_landing_flight_mode(self._state.flight_mode):
            self._events.write(
                t_s,
                LANDING_EVENT,
                f"mode={self._state.flight_mode} seq={self._state.mission_current}",
            )
            raise SystemExit(0)
        altitude_m = self._state.altitude_m
        airspeed = self._state.airspeed
        if altitude_m is None or airspeed is None:
            return
        self._airborne_seen = self._airborne_seen or self._state.armed

        if not self._requesting:
            glide_state = (
                self._glide.update(t_s, altitude_m)
                if airspeed >= self._airspeed_m_s - 0.5
                else "waiting"
            )
            if glide_state == "altitude_not_reached":
                self._events.write(t_s, "invalid", glide_state)
                raise SystemExit(2)
            if glide_state == "gliding":
                self._requesting = True
                self._request_started_s = t_s
                self._events.write(
                    t_s,
                    "glide_requested",
                    f"altitude_m={altitude_m:.1f} waiting_admission=1 "
                    f"admission_timeout_s={ADMISSION_TIMEOUT_S:.0f}",
                )

        if self._requesting and not self._admitted:
            admission = self._admission()
            if admission.ok:
                self._admitted = True
                self._fault_due_s = t_s + PREFAULT_GLIDE_S
                self._events.write(
                    t_s,
                    "glide_started",
                    f"altitude_m={altitude_m:.1f} fault_due_s={self._fault_due_s:.3f} "
                    f"admission={admission.detail}",
                )
                self._events.write(t_s, "glide_admitted", admission.detail)
            elif (
                self._request_started_s is not None
                and t_s - self._request_started_s > ADMISSION_TIMEOUT_S
            ):
                self._events.write(
                    t_s,
                    "invalid",
                    f"glide_admission_timeout after_s={t_s - self._request_started_s:.1f} "
                    f"{admission.detail}",
                )
                raise SystemExit(2)

        if (
            self._admitted
            and self._channel.fault_time_s is None
            and self._fault_due_s is not None
            and t_s < self._fault_due_s
        ):
            admission = self._admission()
            if not admission.ok:
                self._events.write(
                    t_s,
                    "invalid",
                    f"glide_admission_lost_during_prefault {admission.detail}",
                )
                raise SystemExit(2)

        if (
            self._admitted
            and self._channel.fault_time_s is None
            and self._fault_due_s is not None
            and t_s >= self._fault_due_s
        ):
            if not 400.0 <= altitude_m <= 520.0:
                self._events.write(
                    t_s,
                    "invalid",
                    f"fault_altitude_out_of_range altitude_m={altitude_m:.1f}",
                )
                raise SystemExit(2)
            admission = self._admission()
            if not admission.ok:
                self._events.write(
                    t_s,
                    "invalid",
                    f"fault_without_active_glide {admission.detail}",
                )
                raise SystemExit(2)
            self._channel.arm(t_s)
            self._events.write(
                t_s,
                "prefault_glide_complete",
                f"duration_s={PREFAULT_GLIDE_S:.0f} altitude_m={altitude_m:.1f} "
                f"airspeed_m_s={airspeed:.2f} admission={admission.detail} "
                f"admission_checked=continuous",
            )

        phase = self._channel.phase(t_s)
        allowed = self._channel.allows_publish(t_s)
        if phase != self._last_phase:
            self._events.write(t_s, phase, f"altitude_m={altitude_m:.1f} airspeed_m_s={airspeed:.2f}")
            self._last_phase = phase
        mission_seq = self._current_mission_seq()
        write_state(
            self._state_path,
            t_s=t_s,
            phase=phase,
            publish_allowed=allowed,
            mission_index=mission_seq,
        )
        if phase == "killed":
            self._channel.kill_now()
        observation_start_s = self._channel.observation_start_s()
        if (
            self._done_at is None
            and self._finish_started_at is None
            and observation_start_s is not None
            and t_s >= observation_start_s
        ):
            self._done_at = t_s + 60.0
            self._events.write(
                t_s,
                "fault_pattern_end",
                f"{self._channel.name} seq={self._current_mission_seq()}",
            )

        if self._finish_started_at is not None:
            self._publish_off(t_s)
        elif self._requesting and allowed:
            self._publish_glide(t_s)
        if self._done_at is not None and t_s >= self._done_at:
            self._events.write(
                t_s,
                "observation_done",
                f"60s after {self._channel.name}; normal SOARING_OFF requested so mission can finish",
            )
            self._done_at = None
            self._finish_started_at = t_s
        if self._finish_started_at is not None and not self._mission_end_latched:
            end_detail = self._mission_end_detail(mission_seq)
            if end_detail is not None:
                self._mission_end_latched = True
                self._events.write(t_s, MISSION_LAST_WAYPOINT_EVENT, end_detail)
                raise SystemExit(0)
        if self._finish_started_at is not None and t_s - self._finish_started_at > 3600.0:
            self._events.write(t_s, "invalid", "mission_finish_timeout")
            raise SystemExit(3)

    def _publish_glide(self, t_s: float) -> None:
        msg = AutosoaringControl()
        msg.timestamp = int(t_s * 1_000_000)
        msg.soaring_mode = AutosoaringControl.SOARING_GLIDE_FIXED
        msg.airspeed_cmd = float(self._airspeed_m_s)
        msg.loiter_radius_m = float("nan")
        msg.loiter_lat = float("nan")
        msg.loiter_lon = float("nan")
        msg.bank_angle_cmd = float("nan")
        msg.loiter_clockwise = True
        self._pub.publish(msg)

    def _publish_off(self, t_s: float) -> None:
        msg = AutosoaringControl()
        msg.timestamp = int(t_s * 1_000_000)
        msg.soaring_mode = AutosoaringControl.SOARING_OFF
        msg.loiter_radius_m = float("nan")
        msg.loiter_lat = float("nan")
        msg.loiter_lon = float("nan")
        msg.airspeed_cmd = float("nan")
        msg.bank_angle_cmd = float("nan")
        msg.loiter_clockwise = True
        self._pub.publish(msg)

    def _current_mission_seq(self) -> int:
        mavlink_seq = self._mission_current.seq if self._mission_current is not None else -1
        return max(mavlink_seq, self._state.mission_current)

    def _mission_end_detail(self, mission_seq: int) -> str | None:
        lat = self._state.latitude_deg
        lon = self._state.longitude_deg
        if self._stop_at_seq is not None and mission_seq_reached(mission_seq, self._stop_at_seq):
            return f"reason=mission_seq current_seq={mission_seq} stop_at_penultimate_seq={self._stop_at_seq}"
        if self._stop_geo is not None and lat is not None and lon is not None:
            geo_seq, tlat, tlon = self._stop_geo
            if within_capture_m(lat, lon, tlat, tlon):
                dist = horizontal_m(lat, lon, tlat, tlon)
                return (
                    f"reason=geo_penultimate seq={geo_seq} dist_m={dist:.1f} "
                    f"current_seq={mission_seq} lat={lat:.7f} lon={lon:.7f}"
                )
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--airspeed", type=float, default=12.0)
    parser.add_argument("--url", default="udpin://0.0.0.0:14540")
    parser.add_argument("--fault", default="F1", choices=FAULTS)
    parser.add_argument(
        "--pilot-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="true for engineering pilots; false for campaign finals (--triplet)",
    )
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "run_config.yaml").write_text(
        f"architecture: A2\npilot_run: {'true' if args.pilot_run else 'false'}\n"
        + make_fault(args.fault).config_yaml()
        + f"prefault_glide_s: {PREFAULT_GLIDE_S:.0f}\n"
        "require_glide_admission: true\n"
        "mission_altitude_m: 500\nglide_start_altitude_window_m: [500, 520]\n"
        "fault_altitude_safety_window_m: [400, 520]\n"
        "altitude_max_m: 700\n"
        "control_topic: /fmu/in/autosoaring_control\n"
        "status_topic: /fmu/out/autosoaring_status\n",
        encoding="utf-8",
    )
    rclpy.init()
    node = HySoarGlidePilot(args.run_dir, args.airspeed, args.url, args.fault)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
