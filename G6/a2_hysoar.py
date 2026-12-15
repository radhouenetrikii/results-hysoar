#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import rclpy
from px4_msgs.msg import AutosoaringControl, AutosoaringStatus
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g6_common import EventWriter, Telemetry, load_frozen

IN_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)
OUT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)
NAN = float("nan")
PHASE_GLIDING = 1
PHASE_THERMAL = (2, 3)


class HySoarCompanion(Node):
    def __init__(self, run_dir: Path, url: str):
        super().__init__("g6_a2_hysoar")
        self.cfg = load_frozen()
        self.m = self.cfg["mission"]
        self.c = self.cfg["control"]
        self.ev = EventWriter(run_dir / "companion_events.csv")
        self.tm = Telemetry(url)
        self.status: AutosoaringStatus | None = None
        self.state = "climb"
        self.state_t0 = time.monotonic()
        self.center = (NAN, NAN)
        self.admitted = False
        self.off_count = 0
        self.pub = self.create_publisher(AutosoaringControl, "/fmu/in/autosoaring_control", IN_QOS)
        self.create_subscription(AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, OUT_QOS)
        self.create_timer(1.0 / float(self.c["a2_control_hz"]), self._tick)
        self.ev.write("companion_start", None, "A2 HySoar MAVSDK telemetry + DDS control")

    def _on_status(self, msg) -> None:
        self.status = msg

    def _publish(self, mode: int) -> None:
        msg = AutosoaringControl()
        msg.timestamp = int(time.time() * 1_000_000)
        msg.soaring_mode = mode
        msg.loiter_radius_m = NAN
        msg.loiter_lat = NAN
        msg.loiter_lon = NAN
        msg.airspeed_cmd = NAN
        msg.bank_angle_cmd = NAN
        msg.loiter_clockwise = bool(self.c["thermal_clockwise"])
        if mode == AutosoaringControl.SOARING_GLIDE_FIXED:
            msg.airspeed_cmd = float(self.c["glide_airspeed_m_s"])
            msg.soaring_phase = AutosoaringControl.SOARING_PHASE_GLIDING
        elif mode == AutosoaringControl.SOARING_THERMAL_LOITER:
            msg.airspeed_cmd = float(self.c["thermal_airspeed_m_s"])
            msg.loiter_radius_m = float(self.c["thermal_radius_m"])
            msg.bank_angle_cmd = float(self.c["thermal_bank_deg"])
            msg.loiter_lat, msg.loiter_lon = self.center
            msg.soaring_phase = AutosoaringControl.SOARING_PHASE_THERMAL
        self.pub.publish(msg)

    def _enter(self, state: str) -> None:
        self.state = state
        self.state_t0 = time.monotonic()
        self.admitted = False

    def _check_exit(self, alt: float) -> bool:
        st = self.status
        if st is not None and int(st.soaring_exit_cause) != 0:
            self.ev.write("invalid", alt, f"safety_exit cause={int(st.soaring_exit_cause)} state={self.state}")
            return True
        return False

    def _tick(self) -> None:
        if not self.tm.ready():
            return
        alt = self.tm.rel_alt
        lat, lon = self.tm.lat, self.tm.lon
        elapsed = time.monotonic() - self.state_t0
        st = self.status
        eff = None if st is None else int(st.soaring_mode_effective)
        phase = None if st is None else int(st.fmu_soaring_phase)

        if self.state == "climb":
            if alt >= float(self.m["glide_start_alt_m"]):
                self.ev.write("glide_request", alt, f"lat={lat:.7f} lon={lon:.7f}")
                self._enter("glide")
            elif elapsed > float(self.m["climb_timeout_s"]):
                self.ev.write("invalid", alt, "climb_timeout")
                raise SystemExit(2)
            else:
                return

        if self.state == "glide":
            self._publish(AutosoaringControl.SOARING_GLIDE_FIXED)
            if not self.admitted and eff == AutosoaringControl.SOARING_GLIDE_FIXED and phase == PHASE_GLIDING:
                self.admitted = True
                self.ev.write("glide_admitted", alt, f"elapsed_s={elapsed:.2f}")
            if self._check_exit(alt):
                raise SystemExit(2)
            if alt <= float(self.m["glide_end_alt_m"]):
                self.center = (lat, lon)
                self.ev.write("glide_end", alt, f"duration_s={elapsed:.1f}")
                self.ev.write("thermal_request", alt, f"lat={lat:.7f} lon={lon:.7f}")
                self._enter("thermal")
                self._publish(AutosoaringControl.SOARING_THERMAL_LOITER)
            elif elapsed > float(self.m["glide_timeout_s"]):
                self.ev.write("invalid", alt, "glide_timeout")
                raise SystemExit(2)
            return

        if self.state == "thermal":
            self._publish(AutosoaringControl.SOARING_THERMAL_LOITER)
            if not self.admitted and eff == AutosoaringControl.SOARING_THERMAL_LOITER and phase in PHASE_THERMAL:
                self.admitted = True
                self.ev.write("thermal_admitted", alt, f"elapsed_s={elapsed:.2f}")
            if self._check_exit(alt):
                raise SystemExit(2)
            if alt >= float(self.m["thermal_end_alt_m"]):
                self.ev.write("thermal_end", alt, f"duration_s={elapsed:.1f}")
                self._enter("off")
            elif elapsed > float(self.m["thermal_timeout_s"]):
                self.ev.write("invalid", alt, "thermal_timeout")
                raise SystemExit(2)
            return

        if self.state == "off":
            self._publish(AutosoaringControl.SOARING_OFF)
            self.off_count += 1
            if self.off_count >= 6:
                self.ev.write("companion_done", alt, "SOARING_OFF sent")
                raise SystemExit(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--url", default="udpin://0.0.0.0:14540")
    args = ap.parse_args()
    rclpy.init()
    node = HySoarCompanion(args.run_dir, args.url)
    code = 0
    try:
        rclpy.spin(node)
    except SystemExit as exc:
        code = int(exc.code or 0)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
