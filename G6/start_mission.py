#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
from pathlib import Path

from mavsdk import System
from mavsdk.mission_raw import MissionItem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g6_common import circuit_latlon, latlon_from_en, load_frozen

FRAME_MISSION = 2
FRAME_REL = 3
NAV_WAYPOINT = 16
NAV_LAND = 21
NAV_TAKEOFF = 22
NAV_LOITER_TO_ALT = 31
DO_LAND_START = 189
DO_JUMP = 177
DO_CHANGE_SPEED = 178


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def build_items(cfg: dict) -> list[MissionItem]:
    m = cfg["mission"]
    to_lat, to_lon = latlon_from_en(0.0, m["takeoff_north_m"], m["home_lat"], m["home_lon"])
    rows = [
        (FRAME_REL, NAV_TAKEOFF, [0, 0, 0, float("nan"), to_lat, to_lon, m["takeoff_alt_m"]]),
        (FRAME_MISSION, DO_CHANGE_SPEED, [0, m["cruise_speed_m_s"], -1, 0, 0, 0, 0]),
    ]
    first_wp = len(rows)
    for lat, lon in circuit_latlon(cfg):
        rows.append((FRAME_REL, NAV_WAYPOINT, [0, 0, 0, float("nan"), lat, lon, m["cruise_alt_m"]]))
    rows.append((FRAME_MISSION, DO_JUMP, [first_wp, m["do_jump_repeat"], 0, 0, 0, 0, 0]))
    ap_lat, ap_lon = latlon_from_en(0.0, -600.0, m["home_lat"], m["home_lon"])
    rows.append((FRAME_MISSION, DO_LAND_START, [0, 0, 0, 0, 0, 0, 0]))
    rows.append((FRAME_REL, NAV_LOITER_TO_ALT, [0, 75.0, 0, 1, ap_lat, ap_lon, 60.0]))
    rows.append((FRAME_REL, NAV_LAND, [0, 0, 0, float("nan"), m["home_lat"], m["home_lon"], 0.0]))
    items = []
    for seq, (frame, cmd, p) in enumerate(rows):
        geo = frame != FRAME_MISSION
        items.append(
            MissionItem(
                seq, frame, cmd, 1 if seq == 0 else 0, 1,
                float(p[0]), float(p[1]), float(p[2]), float(p[3]),
                int(round(p[4] * 1e7)) if geo else int(p[4]),
                int(round(p[5] * 1e7)) if geo else int(p[5]),
                float(p[6]), 0,
            )
        )
    return items


async def run(url: str, run_dir: Path, air_timeout_s: float) -> None:
    cfg = load_frozen()
    drone = System(port=free_port())
    await drone.connect(system_address=url)
    async for state in drone.core.connection_state():
        if state.is_connected:
            break
    print("waiting for global position", flush=True)
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            break
    readback = {}
    for name, value in cfg["params"].items():
        if isinstance(value, int):
            await drone.param.set_param_int(name, value)
            readback[name] = await drone.param.get_param_int(name)
        else:
            await drone.param.set_param_float(name, float(value))
            readback[name] = await drone.param.get_param_float(name)
        if abs(readback[name] - value) > 1e-3:
            raise RuntimeError(f"{name} readback {readback[name]} != {value}")
    (run_dir / "params_readback.json").write_text(json.dumps(readback, indent=2))
    print(f"params set: {readback}", flush=True)
    items = build_items(cfg)
    await drone.mission_raw.upload_mission(items)
    print(f"uploaded {len(items)} items", flush=True)
    await drone.action.arm()
    await drone.mission.start_mission()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + air_timeout_s
    async for pos in drone.telemetry.position():
        if pos.relative_altitude_m >= 15.0:
            print(f"airborne at {pos.relative_altitude_m:.1f} m", flush=True)
            return
        if loop.time() > deadline:
            raise TimeoutError("still on the ground")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="udpin://0.0.0.0:14540")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--air-timeout", type=float, default=180.0)
    args = ap.parse_args()
    asyncio.run(run(args.url, args.run_dir, args.air_timeout))


if __name__ == "__main__":
    main()
