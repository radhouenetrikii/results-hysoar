#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

from pymavlink import mavutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g6_common import G, EventWriter, Telemetry, en_from_latlon, load_frozen, wrap_deg

GLIDE_LOOKAHEAD_M = 150.0
GLIDE_ROLL_GAIN = 0.7
GLIDE_ROLL_LIMIT_DEG = 25.0
CORNER_SWITCH_M = 60.0
ORBIT_LOOKAHEAD_M = 25.0
ORBIT_ROLL_GAIN = 1.0
ORBIT_ROLL_MAX_DEG = 45.0
PITCH_TRIM_DEG = -2.0
PITCH_KP = 2.0
PITCH_KI = 0.5
PITCH_I_LIMIT = 25.0
PITCH_MIN_DEG, PITCH_MAX_DEG = -15.0, 25.0
OFFBOARD_MAIN_MODE = 6


def quaternion(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    r, p, y = (math.radians(a) / 2.0 for a in (roll_deg, pitch_deg, yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


class SpeedLoop:
    def __init__(self):
        self.i = 0.0

    def pitch(self, airspeed: float, ref: float, dt: float) -> float:
        err = airspeed - ref
        self.i = max(-PITCH_I_LIMIT, min(PITCH_I_LIMIT, self.i + PITCH_KI * err * dt))
        return max(PITCH_MIN_DEG, min(PITCH_MAX_DEG, PITCH_TRIM_DEG + PITCH_KP * err + self.i))


class CircuitGuide:
    def __init__(self, corners_en: list[tuple[float, float]]):
        self.c = corners_en
        self.i = None

    def _leg(self, i: int):
        a, b = self.c[i - 1], self.c[i]
        de, dn = b[0] - a[0], b[1] - a[1]
        length = math.hypot(de, dn)
        return a, (de / length, dn / length), length

    def _project(self, i: int, e: float, n: float):
        a, u, length = self._leg(i)
        we, wn = e - a[0], n - a[1]
        along = we * u[0] + wn * u[1]
        cross = we * u[1] - wn * u[0]
        return along, cross, u, length

    def desired_course(self, e: float, n: float) -> float:
        if self.i is None:
            best = None
            for i in range(len(self.c)):
                along, cross, _, length = self._project(i, e, n)
                if 0.0 <= along <= length and (best is None or abs(cross) < best[0]):
                    best = (abs(cross), i)
            self.i = best[1] if best else 0
        along, cross, u, length = self._project(self.i, e, n)
        if along >= length - CORNER_SWITCH_M:
            self.i = (self.i + 1) % len(self.c)
            along, cross, u, length = self._project(self.i, e, n)
        course = math.degrees(math.atan2(u[0], u[1]))
        return course - math.degrees(math.atan2(cross, GLIDE_LOOKAHEAD_M))


class OffboardLink:
    def __init__(self, port: int = 14580):
        self.mav = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=246, source_component=191)
        self.boot = time.monotonic()

    def attitude(self, roll: float, pitch: float, yaw: float, thrust: float) -> None:
        t_ms = int((time.monotonic() - self.boot) * 1000)
        self.mav.mav.set_attitude_target_send(t_ms, 1, 1, 7, quaternion(roll, pitch, yaw), 0.0, 0.0, 0.0, thrust)

    def request_offboard(self) -> None:
        self.mav.mav.command_long_send(
            1, 1, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, OFFBOARD_MAIN_MODE, 0, 0, 0, 0, 0,
        )


def run(run_dir: Path, url: str) -> int:
    cfg = load_frozen()
    m, c = cfg["mission"], cfg["control"]
    lat0, lon0 = m["home_lat"], m["home_lon"]
    ev = EventWriter(run_dir / "companion_events.csv")
    tm = Telemetry(url)
    link = OffboardLink()
    guide = CircuitGuide([tuple(p) for p in m["circuit_en_m"]])
    speed = SpeedLoop()
    period = 1.0 / float(c["a1_setpoint_hz"])
    radius = float(c["thermal_radius_m"])
    cw = 1.0 if c["thermal_clockwise"] else -1.0
    ev.write("companion_start", None, "A1 Offboard MAVSDK telemetry + MAVLink attitude setpoints")

    state, t0 = "climb", time.monotonic()
    admitted = False
    last_mode_req = 0.0
    center_en = (0.0, 0.0)
    next_t = time.monotonic()
    while True:
        next_t += period
        delay = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if not tm.ready():
            continue
        now = time.monotonic()
        elapsed = now - t0
        alt, v = tm.rel_alt, tm.airspeed
        e, n = en_from_latlon(tm.lat, tm.lon, lat0, lon0)
        track = tm.track_deg()

        if state == "climb":
            if alt >= float(m["glide_start_alt_m"]):
                ev.write("glide_request", alt, f"lat={tm.lat:.7f} lon={tm.lon:.7f}")
                state, t0, admitted = "glide", now, False
            elif elapsed > float(m["climb_timeout_s"]):
                ev.write("invalid", alt, "climb_timeout")
                return 2
            else:
                continue

        if state in ("glide", "thermal"):
            if state == "glide":
                desired = guide.desired_course(e, n)
                roll = GLIDE_ROLL_GAIN * wrap_deg(desired - track)
                roll = max(-GLIDE_ROLL_LIMIT_DEG, min(GLIDE_ROLL_LIMIT_DEG, roll))
                ref = float(c["glide_airspeed_m_s"])
            else:
                de, dn = e - center_en[0], n - center_en[1]
                d = math.hypot(de, dn)
                bearing = math.degrees(math.atan2(de, dn))
                corr = math.degrees(math.atan2(d - radius, ORBIT_LOOKAHEAD_M))
                desired = bearing + cw * (90.0 + corr)
                ff = math.degrees(math.atan(v * v / (G * radius))) if d < 2.5 * radius else 0.0
                roll = cw * ff + ORBIT_ROLL_GAIN * wrap_deg(desired - track)
                roll = max(-ORBIT_ROLL_MAX_DEG, min(ORBIT_ROLL_MAX_DEG, roll))
                ref = float(c["thermal_airspeed_m_s"])
            pitch = speed.pitch(v, ref, period)
            link.attitude(roll, pitch, tm.heading_deg, 0.0)
            in_offboard = tm.flight_mode == "OFFBOARD"
            if not in_offboard and now - last_mode_req > 1.0 and elapsed > 0.5:
                link.request_offboard()
                last_mode_req = now
            if not admitted and in_offboard:
                admitted = True
                ev.write(f"{state}_admitted", alt, f"elapsed_s={elapsed:.2f}")

        if state == "glide":
            if alt <= float(m["glide_end_alt_m"]):
                center_en = (e, n)
                ev.write("glide_end", alt, f"duration_s={elapsed:.1f}")
                ev.write("thermal_request", alt, f"lat={tm.lat:.7f} lon={tm.lon:.7f}")
                state, t0, admitted = "thermal", now, tm.flight_mode == "OFFBOARD"
                if admitted:
                    ev.write("thermal_admitted", alt, "elapsed_s=0.00")
            elif elapsed > float(m["glide_timeout_s"]):
                ev.write("invalid", alt, "glide_timeout")
                return 2
        elif state == "thermal":
            if alt >= float(m["thermal_end_alt_m"]):
                ev.write("thermal_end", alt, f"duration_s={elapsed:.1f}")
                ev.write("companion_done", alt, "setpoint stream stopped")
                return 0
            if alt < float(m["glide_end_alt_m"]) - 40.0:
                ev.write("invalid", alt, "thermal_sink")
                return 2
            if elapsed > float(m["thermal_timeout_s"]):
                ev.write("invalid", alt, "thermal_timeout")
                return 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--url", default="udpin://0.0.0.0:14540")
    args = ap.parse_args()
    sys.exit(run(args.run_dir, args.url))


if __name__ == "__main__":
    main()
