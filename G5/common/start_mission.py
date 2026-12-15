#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import csv
from pathlib import Path

from grpc.aio import AioRpcError

from common.mavlink_telemetry import connect_system
from common.qgc_plan import DEFAULT_PLAN, load_mission_items


async def fly_plan(
    url: str,
    plan_path: Path,
    air_timeout_s: float,
    mission_altitude_m: float,
    altitude_max_m: float,
    effective_mission_output: Path | None,
) -> None:
    items = load_mission_items(plan_path, mission_altitude_m=mission_altitude_m)
    print(
        f"loaded {len(items)} mission items from {plan_path}; "
        f"takeoff/survey altitude={mission_altitude_m:.1f} m"
    )
    if effective_mission_output is not None:
        effective_mission_output.parent.mkdir(parents=True, exist_ok=True)
        with effective_mission_output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "seq", "frame", "command", "current", "autocontinue",
                    "param1", "param2", "param3", "param4", "x", "y", "z",
                ]
            )
            for item in items:
                writer.writerow(
                    [
                        item.seq, item.frame, item.command, item.current,
                        item.autocontinue, item.param1, item.param2, item.param3,
                        item.param4, item.x, item.y, item.z,
                    ]
                )
    drone = await connect_system(url)
    print(f"waiting for position on {url}")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            break
    print(f"setting FW_ALT_MAX={altitude_max_m:.1f} m")
    await drone.param.set_param_float("FW_ALT_MAX", altitude_max_m)
    actual_altitude_max = await drone.param.get_param_float("FW_ALT_MAX")
    if abs(actual_altitude_max - altitude_max_m) > 0.01:
        raise RuntimeError(
            f"FW_ALT_MAX readback {actual_altitude_max} != requested {altitude_max_m}"
        )
    rotation_airspeed_m_s = 18.0
    print(f"setting RWTO_ROT_AIRSPD={rotation_airspeed_m_s:.0f} m/s")
    await drone.param.set_param_float("RWTO_ROT_AIRSPD", rotation_airspeed_m_s)
    print("uploading mission")
    await drone.mission_raw.upload_mission(items)
    print("arming")
    await drone.action.arm()
    print("starting mission (takeoff is the NAV_TAKEOFF item)")
    await drone.mission.start_mission()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + air_timeout_s
    next_print = 0.0
    print("waiting until relative altitude exceeds 15 m")
    while True:
        try:
            async for position in drone.telemetry.position():
                altitude_m = float(position.relative_altitude_m)
                now = loop.time()
                if now >= next_print:
                    print(f"takeoff altitude={altitude_m:.1f} m")
                    next_print = now + 5.0
                if altitude_m >= 15.0:
                    print(f"airborne at {altitude_m:.1f} m")
                    return
                if now > deadline:
                    raise TimeoutError(f"still on the ground after {air_timeout_s:.0f}s")
            raise TimeoutError("position stream ended before airborne")
        except AioRpcError as exc:
            if loop.time() > deadline:
                raise TimeoutError(f"still on the ground after {air_timeout_s:.0f}s") from exc
            print(f"MAVSDK dropped ({exc.code().name}); reconnecting telemetry", flush=True)
            await asyncio.sleep(1.0)
            drone = await connect_system(url)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="udpin://0.0.0.0:14540")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--air-timeout", type=float, default=180.0)
    parser.add_argument("--mission-altitude", type=float, default=500.0)
    parser.add_argument("--altitude-max", type=float, default=700.0)
    parser.add_argument("--effective-mission-output", type=Path)
    args = parser.parse_args()
    asyncio.run(
        fly_plan(
            args.url,
            args.plan,
            args.air_timeout,
            args.mission_altitude,
            args.altitude_max,
            args.effective_mission_output,
        )
    )


if __name__ == "__main__":
    main()
