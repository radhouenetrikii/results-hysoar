
from __future__ import annotations

import argparse
import asyncio
import math
import time
from pathlib import Path

from mavsdk import System
from pymavlink import mavutil

from common.channel_state import write_state
from common.event_log import EventLog
from common.landing_stop import (
    LANDING_EVENT,
    MISSION_LAST_WAYPOINT_EVENT,
    is_landing_flight_mode,
)
from common.faults import FAULTS, make_fault
from common.glide_trigger import GlideTrigger
from common.offboard_path import (
    GlobalMission,
    climb_alt_m,
    global_points,
    horizontal_m,
    orbit_carrot,
    wrap_deg,
)
from common.mission_index import (
    penultimate_geo_waypoint,
    penultimate_mission_end_detail,
    penultimate_mission_seq,
    write_mission_uploaded_csv,
)
from common.qgc_plan import DEFAULT_PLAN, load_mission_items

_GLOBAL_MASK = (
    mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
    | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE
    | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
    | mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
)
_GLOBAL_POSITION_ONLY_MASK = (
    _GLOBAL_MASK
    | mavutil.mavlink.POSITION_TARGET_TYPEMASK_VX_IGNORE
    | mavutil.mavlink.POSITION_TARGET_TYPEMASK_VY_IGNORE
    | mavutil.mavlink.POSITION_TARGET_TYPEMASK_VZ_IGNORE
)
_PATH_SPEED_M_S = 15.0
TAKEOFF_HANDOFF_ALT_M = 30.0
TAKEOFF_HANDOFF_AIRSPEED_M_S = 10.0
SURVEY_START_ALT_M = 490.0
PREGLIDE_ALT_MARGIN_M = 8.0
_GLIDE_LOOKAHEAD_M = 150.0
_GLIDE_ROLL_GAIN = 0.7
_GLIDE_ROLL_LIMIT_DEG = 20.0
_GLIDE_PITCH_DEG = 0.0
TELEMETRY_MAX_AGE_S = 1.5


def _clock():
    try:
        from autosoaring_pkg import sim_time

        sim_time.start()
        return sim_time.now
    except Exception:
        origin = time.monotonic()
        return lambda: time.monotonic() - origin


def _euler_to_quaternion(roll_rad: float, pitch_rad: float, yaw_rad: float) -> list[float]:
    cr, sr = math.cos(roll_rad / 2.0), math.sin(roll_rad / 2.0)
    cp, sp = math.cos(pitch_rad / 2.0), math.sin(pitch_rad / 2.0)
    cy, sy = math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


class OffboardLink:
    def __init__(self, px4_port: int = 14580):
        self._mav = mavutil.mavlink_connection(
            f"udpout:127.0.0.1:{px4_port}",
            source_system=246,
            source_component=191,
        )
        self.enabled = False
        self.mode = "global"
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self.yaw_deg = 0.0
        self.thrust = 0.0
        self.lat_deg = 0.0
        self.lon_deg = 0.0
        self.alt_m = 0.0
        self.velocity_n = _PATH_SPEED_M_S
        self.velocity_e = 0.0
        self.velocity_d = 0.0
        self.position_only = False

    def send_once(self) -> None:
        if not self.enabled:
            return
        if self.mode == "global":
            self._mav.mav.set_position_target_global_int_send(
                0,
                1,
                1,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                _GLOBAL_POSITION_ONLY_MASK if self.position_only else _GLOBAL_MASK,
                int(self.lat_deg * 1.0e7),
                int(self.lon_deg * 1.0e7),
                self.alt_m,
                self.velocity_n,
                self.velocity_e,
                self.velocity_d,
                0.0,
                0.0,
                0.0,
                math.radians(self.yaw_deg),
                0.0,
            )
            return
        quaternion = _euler_to_quaternion(
            math.radians(self.roll_deg),
            math.radians(self.pitch_deg),
            math.radians(self.yaw_deg),
        )
        self._mav.mav.set_attitude_target_send(
            0, 1, 1, 7, quaternion, 0.0, 0.0, 0.0, self.thrust
        )

    def request_offboard_mode(self) -> None:
        self._mav.mav.command_long_send(
            1,
            1,
            mavutil.mavlink.MAV_CMD_DO_SET_MODE,
            0,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            6,
            0,
            0,
            0,
            0,
            0,
        )


async def _follow(stream, box: dict, key: str) -> None:
    async for item in stream:
        box[key] = item
        box[f"{key}_recv_mono"] = time.monotonic()


async def _send_setpoints(link: OffboardLink) -> None:
    while True:
        link.send_once()
        await asyncio.sleep(0.05)


def _groundspeed_m_s(velocity) -> float:
    if velocity is None:
        return 0.0
    return math.hypot(float(velocity.north_m_s), float(velocity.east_m_s))


async def run(
    url: str,
    run_dir: Path,
    plan: Path,
    altitude_max_m: float,
    fault_name: str,
    architecture: str,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    events = EventLog(run_dir / "companion_events.csv")
    state_path = run_dir / "channel_state.json"
    items = load_mission_items(plan, mission_altitude_m=500.0)
    mission_csv = run_dir / "mission_uploaded.csv"
    write_mission_uploaded_csv(items, mission_csv)
    stop_at_seq = penultimate_mission_seq(mission_csv)
    stop_geo = penultimate_geo_waypoint(mission_csv)
    drone = System()
    await drone.connect(system_address=url)
    geo_detail = (
        f" stop_at_penultimate_seq={stop_at_seq}"
        f" stop_geo_seq={stop_geo[0]} lat={stop_geo[1]:.7f} lon={stop_geo[2]:.7f}"
    )
    events.write(0.0, "pilot_start", f"{architecture} offboard global {url}{geo_detail}")
    print(f"waiting for position on {url}", flush=True)
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            break
    print(f"setting FW_ALT_MAX={altitude_max_m:.0f} m", flush=True)
    await drone.param.set_param_float("FW_ALT_MAX", altitude_max_m)

    latest: dict = {}
    listeners = [
        asyncio.create_task(_follow(drone.telemetry.position(), latest, "position")),
        asyncio.create_task(_follow(drone.telemetry.position_velocity_ned(), latest, "ned")),
        asyncio.create_task(_follow(drone.telemetry.fixedwing_metrics(), latest, "metrics")),
        asyncio.create_task(_follow(drone.telemetry.velocity_ned(), latest, "velocity")),
        asyncio.create_task(_follow(drone.telemetry.heading(), latest, "heading")),
        asyncio.create_task(_follow(drone.telemetry.flight_mode(), latest, "flight_mode")),
        asyncio.create_task(_follow(drone.telemetry.armed(), latest, "armed")),
    ]
    while latest.get("position") is None or latest.get("heading") is None:
        await asyncio.sleep(0.1)
    home = latest["position"]
    mission_points = global_points(items)
    mission = GlobalMission(mission_points, capture_only=True)
    _, link_lat, link_lon, link_alt = mission.points[0]
    events.write(
        0.0,
        "global_mission",
        f"home_lat={float(home.latitude_deg):.7f} home_lon={float(home.longitude_deg):.7f} "
        f"points={len(mission.points)} first_alt_m={link_alt:.0f}",
    )
    print(
        f"global mission, {len(mission.points)} waypoints, first altitude {link_alt:.0f} m",
        flush=True,
    )

    link = OffboardLink()
    link.mode = "global"
    link.lat_deg = link_lat
    link.lon_deg = link_lon
    link.alt_m = link_alt
    link.yaw_deg = float(latest["heading"].heading_deg)
    link.velocity_n, link.velocity_e, link.velocity_d = mission.path_velocity(
        _PATH_SPEED_M_S, float(home.latitude_deg), float(home.longitude_deg)
    )
    link.enabled = False
    sender = asyncio.create_task(_send_setpoints(link))
    print(f"arming in PX4 TAKEOFF; Offboard handoff at {TAKEOFF_HANDOFF_ALT_M:.0f} m", flush=True)
    await drone.param.set_param_float("MIS_TAKEOFF_ALT", 500.0)
    await drone.param.set_param_float("RWTO_ROT_AIRSPD", 18.0)
    await drone.action.set_takeoff_altitude(500.0)
    await drone.action.arm()
    await drone.action.takeoff()
    events.write(
        0.0,
        "takeoff_mode_requested",
        f"AUTO_TAKEOFF handoff_alt_m={TAKEOFF_HANDOFF_ALT_M:.0f} no AUTO_MISSION",
    )

    now = _clock()
    channel = make_fault(fault_name)
    glide = GlideTrigger()
    try:
        await _fly(
            events,
            state_path,
            link,
            mission,
            latest,
            now,
            channel,
            glide,
            home_lat=float(home.latitude_deg),
            home_lon=float(home.longitude_deg),
            stop_at_seq=stop_at_seq,
            stop_geo=stop_geo,
        )
    finally:
        sender.cancel()
        for task in listeners:
            task.cancel()


def _in_offboard(latest: dict) -> bool:
    return str(latest.get("flight_mode")) == "OFFBOARD"


def _telemetry_age_s(latest: dict, key: str) -> float | None:
    stamp = latest.get(f"{key}_recv_mono")
    if stamp is None:
        return None
    return time.monotonic() - float(stamp)


def _offboard_ready(latest: dict, max_age_s: float = TELEMETRY_MAX_AGE_S) -> tuple[bool, str]:
    if not _in_offboard(latest):
        return False, f"mode={latest.get('flight_mode')}"
    for key in ("position", "metrics", "flight_mode"):
        age = _telemetry_age_s(latest, key)
        if age is None:
            return False, f"no_{key}"
        if age > max_age_s:
            return False, f"stale_{key} age_s={age:.2f}"
    return True, "offboard_fresh"


def _steer_takeoff_climb(
    link: OffboardLink,
    mission: GlobalMission,
    home_lat: float,
    home_lon: float,
    lat: float,
    lon: float,
    altitude_m: float,
) -> tuple[int, float]:
    seq, takeoff_lat, takeoff_lon, mission_alt_m = mission.points[0]
    carrot_lat, carrot_lon, course_deg = orbit_carrot(takeoff_lat, takeoff_lon, lat, lon)
    link.mode = "global"
    link.position_only = True
    link.lat_deg = carrot_lat
    link.lon_deg = carrot_lon
    link.alt_m = climb_alt_m(mission_alt_m + PREGLIDE_ALT_MARGIN_M, altitude_m)
    link.yaw_deg = course_deg
    return seq, horizontal_m(lat, lon, takeoff_lat, takeoff_lon)


def _steer_survey(
    link: OffboardLink,
    mission: GlobalMission,
    lat: float,
    lon: float,
    altitude_m: float,
    stop_at_seq: int,
    alt_margin_m: float = 0.0,
) -> tuple[int, float]:
    link.mode = "global"
    link.position_only = False
    link.lat_deg, link.lon_deg, mission_alt_m, seq, distance_m = mission.update(
        lat, lon, stop_at_seq=stop_at_seq
    )
    link.alt_m = climb_alt_m(mission_alt_m + alt_margin_m, altitude_m)
    link.velocity_n, link.velocity_e, link.velocity_d = mission.path_velocity(
        _PATH_SPEED_M_S, lat, lon
    )
    link.yaw_deg = math.degrees(math.atan2(link.velocity_e, link.velocity_n))
    return seq, distance_m


def _ground_track_deg(velocity, heading_deg: float) -> float:
    if velocity is not None:
        north_m_s = float(velocity.north_m_s)
        east_m_s = float(velocity.east_m_s)
        if math.hypot(north_m_s, east_m_s) > 3.0:
            return math.degrees(math.atan2(east_m_s, north_m_s)) % 360.0
    return heading_deg


def _steer_glide(
    link: OffboardLink,
    mission: GlobalMission,
    lat: float,
    lon: float,
    stop_at_seq: int,
    heading_deg: float,
    velocity,
) -> tuple[int, float]:
    link.mode = "attitude"
    link.thrust = 0.0
    link.pitch_deg = _GLIDE_PITCH_DEG
    link.lat_deg, link.lon_deg, link.alt_m, seq, distance_m = mission.update(
        lat, lon, stop_at_seq=stop_at_seq
    )
    course_deg, cross_m = mission.course_and_cross_track(lat, lon)
    desired_deg = course_deg - math.degrees(math.atan2(cross_m, _GLIDE_LOOKAHEAD_M))
    track_deg = _ground_track_deg(velocity, heading_deg)
    roll_deg = _GLIDE_ROLL_GAIN * wrap_deg(desired_deg - track_deg)
    link.roll_deg = max(-_GLIDE_ROLL_LIMIT_DEG, min(_GLIDE_ROLL_LIMIT_DEG, roll_deg))
    link.yaw_deg = heading_deg
    return seq, distance_m


async def _fly(
    events,
    state_path,
    link,
    mission,
    latest,
    now,
    channel,
    glide,
    *,
    home_lat: float,
    home_lon: float,
    stop_at_seq: int,
    stop_geo: tuple[int, float, float],
) -> None:
    fault_due_s = None
    done_at = None
    finish_started_s = None
    mission_end_latched = False
    last_phase = "prefault"
    last_report_s = -10.0
    last_glide_defer_s = -10.0
    guided_seq = 0
    distance_m = 0.0
    attitude_glide = False
    takeoff = True
    climbing = False
    takeoff_airborne_logged = False

    while True:
        t_s = now()
        if t_s > 1.0e8:
            await asyncio.sleep(0.1)
            continue
        position = latest.get("position")
        metrics = latest.get("metrics")
        if position is None or metrics is None:
            await asyncio.sleep(0.1)
            continue
        altitude_m = float(position.relative_altitude_m)
        speed = float(metrics.airspeed_m_s)
        lat = float(position.latitude_deg)
        lon = float(position.longitude_deg)
        if takeoff:
            link.enabled = False
            if altitude_m >= 15.0 and speed >= 12.0 and not takeoff_airborne_logged:
                takeoff_airborne_logged = True
                print(
                    f"airborne at {altitude_m:.1f}m in {latest.get('flight_mode')}; "
                    f"PX4 TAKEOFF continues to {TAKEOFF_HANDOFF_ALT_M:.0f} m",
                    flush=True,
                )
                events.write(
                    t_s,
                    "takeoff_airborne",
                    f"altitude_m={altitude_m:.1f} mode={latest.get('flight_mode')}",
                )
            if altitude_m >= TAKEOFF_HANDOFF_ALT_M and speed >= TAKEOFF_HANDOFF_AIRSPEED_M_S:
                guided_seq, distance_m = _steer_takeoff_climb(
                    link, mission, home_lat, home_lon, lat, lon, altitude_m
                )
                link.enabled = True
                for _ in range(20):
                    link.send_once()
                    await asyncio.sleep(0.05)
                link.request_offboard_mode()
                takeoff = False
                climbing = True
                print(
                    f"OFFBOARD requested at {altitude_m:.1f}m climb_seq={guided_seq} "
                    f"from mode={latest.get('flight_mode')}",
                    flush=True,
                )
                events.write(
                    t_s,
                    "global_mission_started",
                    f"altitude_m={altitude_m:.1f} seq={guided_seq} climb_to_m={SURVEY_START_ALT_M:.0f} "
                    f"previous_mode={latest.get('flight_mode')}",
                )

        preglide_margin_m = (
            PREGLIDE_ALT_MARGIN_M if fault_due_s is None and channel.fault_time_s is None else 0.0
        )
        if climbing and altitude_m >= SURVEY_START_ALT_M:
            mission.index = max(mission.index, 1)
            mission.skip_passed(lat, lon)
            guided_seq, distance_m = _steer_survey(
                link, mission, lat, lon, altitude_m, stop_at_seq, preglide_margin_m
            )
            climbing = False
            print(
                f"survey started at {altitude_m:.1f}m seq={guided_seq}",
                flush=True,
            )
            events.write(
                t_s,
                "survey_started",
                f"altitude_m={altitude_m:.1f} seq={guided_seq}",
            )

        if (
            not takeoff
            and not climbing
            and channel.fault_time_s is None
            and fault_due_s is None
            and glide.update(t_s, altitude_m) == "gliding"
            and speed >= 11.5
        ):
            ready, ready_detail = _offboard_ready(latest)
            if not ready:
                if t_s - last_glide_defer_s >= 5.0:
                    events.write(
                        t_s,
                        "glide_start_deferred",
                        f"need_offboard_fresh detail={ready_detail} altitude_m={altitude_m:.1f}",
                    )
                    last_glide_defer_s = t_s
            else:
                fault_due_s = t_s + 30.0
                attitude_glide = True
                print(
                    f"PATH GLIDE at {altitude_m:.1f}m toward seq={guided_seq}; "
                    f"{channel.name} in 30s ({ready_detail})",
                    flush=True,
                )
                events.write(
                    t_s,
                    "glide_started",
                    f"altitude_m={altitude_m:.1f} fault_due_s={fault_due_s:.3f} "
                    f"guide_seq={guided_seq} {ready_detail}",
                )

        if not takeoff and is_landing_flight_mode(latest.get("flight_mode")):
            events.write(t_s, LANDING_EVENT, f"mode={latest.get('flight_mode')}")
            link.enabled = False
            return

        if takeoff:
            pass
        elif climbing and channel.allows_publish(t_s):
            guided_seq, distance_m = _steer_takeoff_climb(
                link, mission, home_lat, home_lon, lat, lon, altitude_m
            )
        elif channel.allows_publish(t_s) and attitude_glide:
            heading = latest.get("heading")
            heading_deg = float(heading.heading_deg) if heading is not None else 0.0
            guided_seq, distance_m = _steer_glide(
                link,
                mission,
                lat,
                lon,
                stop_at_seq,
                heading_deg,
                latest.get("velocity"),
            )
        elif channel.allows_publish(t_s):
            guided_seq, distance_m = _steer_survey(
                link, mission, lat, lon, altitude_m, stop_at_seq, preglide_margin_m
            )

        if fault_due_s is not None and channel.fault_time_s is None and t_s >= fault_due_s:
            if not 400.0 <= altitude_m <= 520.0:
                events.write(t_s, "invalid", f"fault_altitude_out_of_range altitude_m={altitude_m:.1f}")
                return
            ready, ready_detail = _offboard_ready(latest)
            if not ready:
                events.write(
                    t_s,
                    "invalid",
                    f"fault_without_offboard_fresh detail={ready_detail} "
                    f"altitude_m={altitude_m:.1f}",
                )
                return
            link.enabled = False
            channel.arm(t_s)
            events.write(
                t_s,
                "prefault_glide_complete",
                f"duration_s=30 altitude_m={altitude_m:.1f} airspeed_m_s={speed:.2f} "
                f"{ready_detail}",
            )
        if t_s - last_report_s >= 5.0:
            print(
                f"{link.mode} seq={guided_seq} dist={distance_m:.0f}m "
                f"lat={link.lat_deg:.5f} lon={link.lon_deg:.5f} alt={link.alt_m:.0f} "
                f"altitude={altitude_m:.1f}m airspeed={speed:.1f}m/s thrust={link.thrust:.2f} "
                f"mode={latest.get('flight_mode')}",
                flush=True,
            )
            last_report_s = t_s

        phase = channel.phase(t_s)
        allowed = channel.allows_publish(t_s)
        if phase != last_phase:
            print(
                f"{channel.name} phase={phase} mode={latest.get('flight_mode')} "
                f"altitude={altitude_m:.1f}m airspeed={speed:.2f}m/s",
                flush=True,
            )
            events.write(t_s, phase, f"altitude_m={altitude_m:.1f} airspeed_m_s={speed:.2f} seq={guided_seq}")
            last_phase = phase
            if phase == "silent":
                link.enabled = False
            if phase == "restored":
                link.enabled = True
        if not allowed:
            link.enabled = False
        write_state(state_path, t_s=t_s, phase=phase, publish_allowed=allowed, mission_index=guided_seq)
        if phase == "killed":
            channel.kill_now()

        observation_start_s = channel.observation_start_s()
        if done_at is None and finish_started_s is None and observation_start_s is not None and t_s >= observation_start_s:
            done_at = t_s + 60.0
            events.write(t_s, "fault_pattern_end", f"{channel.name} mode={latest.get('flight_mode')} seq={guided_seq}")

        if done_at is not None and t_s >= done_at:
            events.write(t_s, "observation_done", f"60s after {channel.name} mode={latest.get('flight_mode')} seq={guided_seq}")
            done_at = None
            finish_started_s = t_s
            if not _in_offboard(latest):
                events.write(t_s, "offboard_mission_abandoned", f"mode={latest.get('flight_mode')} seq={guided_seq}")
                return
        watching_finish = done_at is not None or finish_started_s is not None
        if watching_finish and not mission_end_latched:
            end_detail = penultimate_mission_end_detail(
                guided_seq, lat, lon, stop_at_seq, stop_geo
            )
            if end_detail is not None:
                mission_end_latched = True
                if done_at is not None:
                    events.write(
                        t_s,
                        "observation_done",
                        f"penultimate reached during observation mode={latest.get('flight_mode')} seq={guided_seq}",
                    )
                    done_at = None
                    finish_started_s = t_s
                events.write(t_s, MISSION_LAST_WAYPOINT_EVENT, end_detail)
                events.write(t_s, "global_mission_finished", end_detail)
                link.enabled = False
                return
        if finish_started_s is not None and t_s - finish_started_s > 3600.0:
            events.write(t_s, "invalid", f"mission_finish_timeout seq={guided_seq}")
            link.enabled = False
            return

        await asyncio.sleep(0.05)


def main(architecture: str, extra_config: str = "") -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="udpin://0.0.0.0:14540")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--altitude-max", type=float, default=700.0)
    parser.add_argument("--fault", default="F1", choices=FAULTS)
    parser.add_argument(
        "--pilot-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="true for engineering pilots; false for campaign finals",
    )
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "run_config.yaml").write_text(
        f"architecture: {architecture}\npilot_run: {'true' if args.pilot_run else 'false'}\n"
        + make_fault(args.fault).config_yaml()
        + "navigation_mode: offboard_global\n"
        "mission_mode: never\n"
        "mission_altitude_m: 500\n"
        "glide_start_altitude_window_m: [500, 520]\n"
        "fault_altitude_safety_window_m: [400, 520]\n"
        f"altitude_max_m: {args.altitude_max:.0f}\n"
        "control_channel: set_position_target_global_int\n"
        "glide_control: set_attitude_target_thrust_0\n"
        "publisher_requests_mode_after_fault: false\n"
        + extra_config,
        encoding="utf-8",
    )
    asyncio.run(
        run(
            args.url,
            args.run_dir,
            args.plan,
            args.altitude_max,
            args.fault,
            architecture,
        )
    )
