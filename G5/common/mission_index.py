
from __future__ import annotations

import csv
import logging
import threading
import time
from pathlib import Path

from pymavlink import mavutil

from common.offboard_path import horizontal_m

_log = logging.getLogger(__name__)

MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_DO_LAND_START = 189

DEFAULT_MISSION_CURRENT_HOST = "127.0.0.1"
DEFAULT_MISSION_CURRENT_PORT = 18570


def write_mission_uploaded_csv(items, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seq",
                "frame",
                "command",
                "current",
                "autocontinue",
                "param1",
                "param2",
                "param3",
                "param4",
                "x",
                "y",
                "z",
            ]
        )
        for item in items:
            writer.writerow(
                [
                    item.seq,
                    item.frame,
                    item.command,
                    item.current,
                    item.autocontinue,
                    item.param1,
                    item.param2,
                    item.param3,
                    item.param4,
                    item.x,
                    item.y,
                    item.z,
                ]
            )


def penultimate_mission_end_detail(
    guided_seq: int,
    lat_deg: float | None,
    lon_deg: float | None,
    stop_at_seq: int | None,
    stop_geo: tuple[int, float, float] | None,
) -> str | None:
    if stop_at_seq is not None and mission_seq_reached(guided_seq, stop_at_seq):
        return (
            f"reason=mission_seq current_seq={guided_seq} "
            f"stop_at_penultimate_seq={stop_at_seq}"
        )
    if stop_geo is not None and lat_deg is not None and lon_deg is not None:
        geo_seq, tlat, tlon = stop_geo
        if within_capture_m(lat_deg, lon_deg, tlat, tlon):
            dist = horizontal_m(lat_deg, lon_deg, tlat, tlon)
            return (
                f"reason=geo_penultimate seq={geo_seq} dist_m={dist:.1f} "
                f"current_seq={guided_seq} lat={lat_deg:.7f} lon={lon_deg:.7f}"
            )
    return None


def penultimate_mission_seq(mission_csv: Path) -> int:
    rows = list(csv.DictReader(mission_csv.open(encoding="utf-8")))
    if len(rows) < 2:
        raise ValueError(f"mission needs at least 2 items: {mission_csv}")
    return int(rows[-2]["seq"])


def _geo_rows(mission_csv: Path) -> list[tuple[int, float, float]]:
    points: list[tuple[int, float, float]] = []
    for row in csv.DictReader(mission_csv.open(encoding="utf-8")):
        x, y = int(row["x"]), int(row["y"])
        if x == 0 and y == 0:
            continue
        points.append((int(row["seq"]), float(x) / 1.0e7, float(y) / 1.0e7))
    return points


def penultimate_geo_waypoint(mission_csv: Path) -> tuple[int, float, float]:
    geo = _geo_rows(mission_csv)
    if len(geo) < 2:
        raise ValueError(f"mission needs 2 geographic items: {mission_csv}")
    return geo[-2]


def last_survey_waypoint(mission_csv: Path) -> tuple[int, float, float]:
    rows = list(csv.DictReader(mission_csv.open(encoding="utf-8")))
    last_wp: tuple[int, float, float] | None = None
    for row in rows:
        cmd = int(row["command"])
        if cmd == MAV_CMD_DO_LAND_START:
            break
        x, y = int(row["x"]), int(row["y"])
        if cmd == MAV_CMD_NAV_WAYPOINT and x != 0 and y != 0:
            last_wp = (int(row["seq"]), float(x) / 1.0e7, float(y) / 1.0e7)
    if last_wp is None:
        raise ValueError(f"no survey waypoints before land in {mission_csv}")
    return last_wp


def mission_seq_reached(current_seq: int, stop_at_seq: int) -> bool:
    return current_seq >= 0 and current_seq >= stop_at_seq


def within_capture_m(
    lat_deg: float,
    lon_deg: float,
    target_lat: float,
    target_lon: float,
    radius_m: float = 120.0,
) -> bool:
    return horizontal_m(lat_deg, lon_deg, target_lat, target_lon) <= radius_m


class MissionCurrentListener:

    def __init__(self, host: str, port: int):
        self.seq = -1
        self.latitude_deg = None
        self.longitude_deg = None
        self._mav = mavutil.mavlink_connection(
            f"udpout:{host}:{port}",
            source_system=248,
            source_component=193,
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @classmethod
    def try_create(
        cls,
        host: str = DEFAULT_MISSION_CURRENT_HOST,
        port: int = DEFAULT_MISSION_CURRENT_PORT,
    ) -> MissionCurrentListener | None:
        try:
            listener = cls(host, port)
            print(f"MISSION_CURRENT listener udpout:{host}:{port}", flush=True)
            return listener
        except OSError as exc:
            print(f"MISSION_CURRENT listener disabled ({exc})", flush=True)
            _log.warning("MISSION_CURRENT listener disabled (%s)", exc)
            return None

    def _loop(self) -> None:
        last_hb = 0.0
        while True:
            now = time.monotonic()
            if now - last_hb >= 1.0:
                self._mav.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0,
                    0,
                    0,
                )
                last_hb = now
            msg = self._mav.recv_match(blocking=True, timeout=0.5)
            if msg is None:
                continue
            kind = msg.get_type()
            if kind == "MISSION_CURRENT":
                self.seq = int(msg.seq)
            elif kind == "GLOBAL_POSITION_INT":
                self.latitude_deg = float(msg.lat) / 1.0e7
                self.longitude_deg = float(msg.lon) / 1.0e7
