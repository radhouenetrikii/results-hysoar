
from __future__ import annotations

import json
from pathlib import Path

from mavsdk.mission_raw import MissionItem

MAV_FRAME_MISSION = 2
MAV_FRAME_GLOBAL_RELATIVE_ALT = 3
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_NAV_LAND = 21
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_LOITER_TO_ALT = 31
MAV_CMD_DO_CHANGE_SPEED = 178
MAV_CMD_DO_LAND_START = 189

DEFAULT_PLAN = Path("/home/radhouene/Documents/results_vf/waypoints.plan")


def _num(value) -> float:
    if value is None:
        return float("nan")
    return float(value)


def _simple_item(entry: dict) -> dict:
    params = list(entry.get("params") or [None] * 7)
    while len(params) < 7:
        params.append(None)
    return {
        "command": int(entry["command"]),
        "frame": int(entry.get("frame", MAV_FRAME_MISSION)),
        "autocontinue": 1 if entry.get("autoContinue", True) else 0,
        "params": params,
    }


def _landing_items(entry: dict) -> list[dict]:
    approach = entry["landingApproachCoordinate"]
    land = entry["landCoordinate"]
    radius = float(entry.get("loiterRadius", 75))
    if not entry.get("loiterClockwise", True):
        radius = -radius
    approach_alt = float(approach[2]) if len(approach) > 2 else 40.0
    land_alt = float(land[2]) if len(land) > 2 else 0.0
    items = [
        {
            "command": MAV_CMD_DO_LAND_START,
            "frame": MAV_FRAME_MISSION,
            "autocontinue": 1,
            "params": [0, 0, 0, 0, None, None, None],
        }
    ]
    if entry.get("useLoiterToAlt", True):
        items.append(
            {
                "command": MAV_CMD_NAV_LOITER_TO_ALT,
                "frame": MAV_FRAME_GLOBAL_RELATIVE_ALT,
                "autocontinue": 1,
                "params": [0, radius, 0, 1, approach[0], approach[1], approach_alt],
            }
        )
    items.append(
        {
            "command": MAV_CMD_NAV_LAND,
            "frame": MAV_FRAME_GLOBAL_RELATIVE_ALT,
            "autocontinue": 1,
            "params": [0, 0, 0, float("nan"), land[0], land[1], land_alt],
        }
    )
    return items


def _expand(entry: dict) -> list[dict]:
    if entry.get("type") == "SimpleItem":
        return [_simple_item(entry)]
    if entry.get("complexItemType") == "fwLandingPattern":
        return _landing_items(entry)
    nested = entry.get("TransectStyleComplexItem", {}).get("Items", [])
    items: list[dict] = []
    for child in nested:
        if child.get("type") == "SimpleItem":
            items.extend(_expand(child))
    return items


def _with_cruise_speed(items: list[dict], cruise_speed_m_s: float) -> list[dict]:
    speed_item = {
        "command": MAV_CMD_DO_CHANGE_SPEED,
        "frame": MAV_FRAME_MISSION,
        "autocontinue": 1,
        "params": [0, float(cruise_speed_m_s), -1, 0, 0, 0, 0],
    }
    for index, item in enumerate(items):
        if item["command"] == MAV_CMD_NAV_TAKEOFF:
            return items[: index + 1] + [speed_item] + items[index + 1 :]
    return [speed_item] + items


def load_mission_items(
    plan_path: Path = DEFAULT_PLAN,
    mission_altitude_m: float | None = None,
) -> list[MissionItem]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    flat: list[dict] = []
    for entry in plan["mission"]["items"]:
        flat.extend(_expand(entry))
    cruise = plan["mission"].get("cruiseSpeed")
    if cruise:
        flat = _with_cruise_speed(flat, float(cruise))

    if mission_altitude_m is not None:
        for item in flat:
            if item["command"] in (MAV_CMD_NAV_TAKEOFF, MAV_CMD_NAV_WAYPOINT):
                item["params"][6] = float(mission_altitude_m)

    mission: list[MissionItem] = []
    for seq, item in enumerate(flat):
        params = item["params"]
        lat = params[4]
        lon = params[5]
        has_geo = lat is not None and lon is not None and item["frame"] != MAV_FRAME_MISSION
        mission.append(
            MissionItem(
                seq,
                item["frame"],
                item["command"],
                1 if seq == 0 else 0,
                item["autocontinue"],
                _num(params[0]),
                _num(params[1]),
                _num(params[2]),
                _num(params[3]),
                int(round(float(lat) * 1e7)) if has_geo else 0,
                int(round(float(lon) * 1e7)) if has_geo else 0,
                _num(params[6]) if params[6] is not None else 0.0,
                0,
            )
        )
    if not any(item.command == MAV_CMD_NAV_TAKEOFF for item in mission):
        raise ValueError(f"{plan_path} has no takeoff item")
    return mission
