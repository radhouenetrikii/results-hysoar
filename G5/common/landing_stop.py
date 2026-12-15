
from __future__ import annotations

from pathlib import Path

LANDING_EVENT = "landing_mode_reached"
MISSION_LAST_WAYPOINT_EVENT = "mission_last_waypoint_reached"

SITL_STOP_EVENTS = (
    LANDING_EVENT,
    MISSION_LAST_WAYPOINT_EVENT,
    "global_mission_finished",
    "mission_finished_disarmed",
)


def companion_events_request_sitl_stop(events_path: Path | str) -> bool:
    events_path = Path(events_path)
    if not events_path.is_file():
        return False
    text = events_path.read_text(encoding="utf-8", errors="replace")
    return any(name in text for name in SITL_STOP_EVENTS)

try:
    from mavsdk.telemetry import FlightMode

    _LAND = FlightMode.LAND
except Exception:
    _LAND = None


def is_landing_flight_mode(mode) -> bool:
    if mode is None:
        return False
    if _LAND is not None and mode == _LAND:
        return True
    name = getattr(mode, "name", None) or str(mode)
    return name.upper() in ("LAND", "FLIGHTMODE.LAND")
