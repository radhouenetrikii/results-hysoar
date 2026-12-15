
from __future__ import annotations

import asyncio
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import rclpy
from mavsdk import System
from rclpy.executors import SingleThreadedExecutor

from common.mission_index import (
    penultimate_geo_waypoint,
    penultimate_mission_end_detail,
    penultimate_mission_seq,
)
from g7.event_log import EventLog
from g7.freeze import (
    DEFAULT_FAIL_S,
    MARG_HIGH,
    MARG_NOMINAL,
    OFF_MOTORIZED_S,
    THERMAL_HOLD_S,
    injection_for,
    load_freeze,
    operator_params_from_freeze,
    thermal_command_deg,
)
from g7.soaring_bridge import STATUS_MAX_AGE_S, SoaringBridge

GLIDE = 1
THERMAL_BANK = 4
PHASE_GLIDING = 1
PHASE_THERMAL = 3
PHASE_PREPARING = 4
EXIT_NONE = 0
MISSION_LAST_WAYPOINT_EVENT = "mission_last_waypoint_reached"
PENULTIMATE_FINISH_TIMEOUT_S = 3600.0


def _clock_origin():
    origin = time.monotonic()
    return lambda: time.monotonic() - origin


async def _follow(stream, box: dict, key: str) -> None:
    async for item in stream:
        box[key] = item


async def _follow_mission(drone: System, box: dict) -> None:
    async for progress in drone.mission_raw.mission_progress():
        box["mission_seq"] = int(progress.current)
        box["mission_total"] = int(progress.total)


async def _set_float(drone: System, name: str, value: float) -> float:
    if not math.isfinite(value):
        raise RuntimeError(f"{name} refuse non-finite write value={value!r}")
    await drone.param.set_param_float(name, float(value))
    got = await drone.param.get_param_float(name)
    if not math.isfinite(got):
        raise RuntimeError(f"{name} readback non-finite ({got!r})")
    if abs(got - value) > 0.02:
        raise RuntimeError(f"{name} readback {got} != {value}")
    return got


async def restore_marg(drone: System, now, events: EventLog) -> None:
    try:
        got = await _set_float(drone, "FW_SOAR_V_MARG", MARG_NOMINAL)
        events.write(now(), "marg_restore", f"FW_SOAR_V_MARG={got}")
    except Exception as exc:
        events.write(now(), "marg_restore_failed", str(exc))
        raise


async def _apply_operator(
    drone: System, fail_s: float, events: EventLog, now, freeze: dict | None = None
) -> None:
    params = operator_params_from_freeze(freeze or {})
    params["FW_SOAR_V_FAIL"] = float(fail_s)
    for name, value in params.items():
        got = await _set_float(drone, name, value)
        events.write(now(), "param", f"{name}={got}")


async def _wait_altitude(box: dict, now, events: EventLog, target_m: float, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    next_print = 0.0
    while time.monotonic() < deadline:
        position = box.get("position")
        altitude = float(position.relative_altitude_m) if position is not None else 0.0
        t_s = now()
        if t_s >= next_print:
            print(f"altitude={altitude:.1f} m (need {target_m:.0f})")
            next_print = t_s + 5.0
        if altitude >= target_m:
            events.write(t_s, "altitude_ready", f"altitude_m={altitude:.1f}")
            return
        await asyncio.sleep(0.2)
    raise TimeoutError(f"altitude stayed below {target_m:.0f} m")


async def _hold(duration_s: float, now, bridge: SoaringBridge, events: EventLog, label: str) -> None:
    end = time.monotonic() + duration_s
    next_print = 0.0
    events.write(now(), "hold_start", f"{label} duration_s={duration_s:.2f}")
    while time.monotonic() < end:
        t_s = now()
        if t_s >= next_print:
            print(f"{label} t={t_s:.1f} {bridge.snapshot()}")
            events.write(t_s, "status", bridge.snapshot())
            next_print = t_s + 2.0
        await asyncio.sleep(0.2)
    events.write(now(), "hold_end", label)


async def wait_glide_admitted(
    bridge: SoaringBridge,
    now,
    events: EventLog,
    timeout_s: float = 45.0,
    stable_s: float = 2.0,
    preparing_timeout_s: float = 180.0,
) -> None:
    start = time.monotonic()
    deadline = start + timeout_s
    hard_deadline = start + max(timeout_s, preparing_timeout_s)
    preparing_seen = False
    stable_since = None
    next_print = 0.0
    last_msg_ts = None
    last_progress_mono = time.monotonic()
    while time.monotonic() < deadline:
        status = bridge.status
        fresh = bridge.status_fresh()
        if status is not None:
            msg_ts = int(status.timestamp)
            if last_msg_ts is None or msg_ts != last_msg_ts:
                last_msg_ts = msg_ts
                last_progress_mono = time.monotonic()
        if time.monotonic() - last_progress_mono > 3.0:
            raise RuntimeError(
                f"autosoaring_status stalled >3s during glide wait: {bridge.snapshot()}"
            )
        ok = (
            status is not None
            and fresh
            and status.soaring_mode_requested == GLIDE
            and status.soaring_mode_effective == GLIDE
            and status.fmu_soaring_phase == PHASE_GLIDING
            and status.soaring_exit_cause == EXIT_NONE
            and math.isfinite(status.measured_eas_m_s)
            and math.isfinite(status.guard_eas_m_s)
            and status.measured_eas_m_s >= status.guard_eas_m_s
        )
        preparing = status is not None and status.fmu_soaring_phase == PHASE_PREPARING
        t_s = now()
        if preparing and not preparing_seen:
            preparing_seen = True
            events.write(t_s, "glide_preparing", bridge.snapshot())
        if t_s >= next_print:
            print(f"WAIT_GLIDE t={t_s:.1f} ok={ok} fresh={fresh} {bridge.snapshot()}")
            events.write(t_s, "wait_glide", f"ok={ok} {bridge.snapshot()}")
            next_print = t_s + 2.0
        if ok:
            if stable_since is None:
                stable_since = time.monotonic()
            if time.monotonic() - stable_since >= stable_s:
                events.write(
                    t_s,
                    "glide_admitted",
                    f"stable_s={stable_s:.1f} wait_s={time.monotonic() - start:.1f} {bridge.snapshot()}",
                )
                return
            deadline = min(hard_deadline, max(deadline, stable_since + stable_s + 1.0))
        else:
            stable_since = None
            if preparing:
                deadline = min(hard_deadline, max(deadline, time.monotonic() + 5.0))
        await asyncio.sleep(0.2)
    status = bridge.status
    snap = bridge.snapshot()
    if status is not None and status.fmu_soaring_phase == PHASE_PREPARING:
        events.write(now(), "functional_refuse", f"glide_admission_preparing_timeout {snap}")
        raise RuntimeError(
            f"glide not admitted (functional: PREPARING, EAS never held >= FW_SOAR_V_ENT 1 s): {snap}"
        )
    if status is not None and (
        status.soaring_exit_cause != EXIT_NONE
        or status.soaring_mode_effective != status.soaring_mode_requested
    ):
        events.write(now(), "functional_refuse", f"glide_admission {snap}")
        raise RuntimeError(f"glide not admitted (functional): {snap}")
    raise RuntimeError(f"glide not admitted (infrastructure): {snap}")


async def wait_thermal_active(
    bridge: SoaringBridge,
    now,
    events: EventLog,
    timeout_s: float = 30.0,
    stable_s: float = 2.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    stable_since = None
    next_print = 0.0
    last_msg_ts = None
    last_progress_mono = time.monotonic()
    while time.monotonic() < deadline:
        status = bridge.status
        fresh = bridge.status_fresh()
        if status is not None:
            msg_ts = int(status.timestamp)
            if last_msg_ts is None or msg_ts != last_msg_ts:
                last_msg_ts = msg_ts
                last_progress_mono = time.monotonic()
        if time.monotonic() - last_progress_mono > 3.0:
            raise RuntimeError(
                f"autosoaring_status stalled >3s during thermal wait: {bridge.snapshot()}"
            )
        ok = (
            status is not None
            and fresh
            and status.soaring_mode_requested == THERMAL_BANK
            and status.soaring_mode_effective == THERMAL_BANK
            and status.soaring_exit_cause == EXIT_NONE
            and status.fmu_soaring_phase == PHASE_THERMAL
        )
        t_s = now()
        if t_s >= next_print:
            print(f"WAIT_THERMAL t={t_s:.1f} ok={ok} fresh={fresh} {bridge.snapshot()}")
            next_print = t_s + 2.0
        if ok:
            if stable_since is None:
                stable_since = time.monotonic()
            if time.monotonic() - stable_since >= stable_s:
                events.write(
                    t_s,
                    "thermal_active",
                    f"stable_s={stable_s:.1f} max_age_s={STATUS_MAX_AGE_S:.1f} {bridge.snapshot()}",
                )
                return
        else:
            stable_since = None
        await asyncio.sleep(0.2)
    status = bridge.status
    snap = bridge.snapshot()
    if status is not None and (
        status.soaring_exit_cause != EXIT_NONE
        or (
            status.soaring_mode_requested == THERMAL_BANK
            and status.soaring_mode_effective != THERMAL_BANK
        )
    ):
        events.write(now(), "natural_exit_before_inject", snap)
        raise RuntimeError(f"natural_exit_before_inject (functional): {snap}")
    raise RuntimeError(f"thermal not active before MARG inject (infrastructure): {snap}")


async def _latlon(box: dict) -> tuple[float, float]:
    for _ in range(50):
        position = box.get("position")
        if position is not None:
            return float(position.latitude_deg), float(position.longitude_deg)
        await asyncio.sleep(0.1)
    raise RuntimeError("no GPS position")


async def _off(bridge: SoaringBridge, now, events: EventLog, duration_s: float) -> None:
    bridge.set_off()
    events.write(now(), "soaring_off", f"duration_s={duration_s:.1f}")
    await _hold(duration_s, now, bridge, events, "OFF")


async def _glide(bridge: SoaringBridge, now, events: EventLog, duration_s: float) -> None:
    bridge.set_glide_fixed()
    events.write(now(), "glide_request", f"duration_s={duration_s:.1f}")
    await _hold(duration_s, now, bridge, events, "GLIDE")


async def _thermal(
    bridge: SoaringBridge,
    box: dict,
    now,
    events: EventLog,
    duration_s: float,
    bank_cmd_deg: float,
) -> None:
    lat, lon = await _latlon(box)
    bridge.set_thermal_bank(lat, lon, bank_cmd_deg)
    events.write(
        now(),
        "thermal_request",
        f"lat={lat:.7f} lon={lon:.7f} bank_cmd_deg={bank_cmd_deg:.1f} duration_s={duration_s:.1f}",
    )
    await _hold(duration_s, now, bridge, events, "THERMAL")


async def _inject_marg(
    drone: System,
    high: float,
    hold_s: float,
    now,
    events: EventLog,
    label: str,
) -> None:
    events.write(now(), "injection_start", f"{label} marg={high} hold_s={hold_s:.2f}")
    t_high = None
    try:
        await _set_float(drone, "FW_SOAR_V_MARG", high)
        t_high = now()
        await asyncio.sleep(hold_s)
    finally:
        await restore_marg(drone, now, events)
        if t_high is not None:
            t_end = now()
            events.write(
                t_end,
                "injection_end",
                f"{label} commanded_s={hold_s:.2f} since_high_s={t_end - t_high:.2f}",
            )


async def run_sequence(
    pilot: str, drone: System, bridge: SoaringBridge, box: dict, freeze, now, events: EventLog
) -> None:
    if pilot in {"P1", "P2", "P3", "S2"}:
        if pilot == "S2":
            if not freeze.get("frozen") or freeze.get("fail_s") is None:
                raise RuntimeError("S2 requires freeze.yaml frozen: true")
            cfg = {
                "fail_s": float(freeze["fail_s"]),
                "injection_short_s": float(freeze["injection_short_s"]),
                "injection_long_s": float(freeze["injection_long_s"]),
                "injection_marg": float(freeze["injection_marg"]),
            }
        else:
            cfg = injection_for(pilot, freeze)
        await _apply_operator(drone, cfg["fail_s"], events, now, freeze)
        await _glide(bridge, now, events, 20.0)
        await wait_glide_admitted(bridge, now, events)
        await _inject_marg(drone, cfg["injection_marg"], cfg["injection_short_s"], now, events, "short")
        await _hold(15.0, now, bridge, events, "POST_SHORT")
        await wait_glide_admitted(bridge, now, events)
        await _inject_marg(drone, cfg["injection_marg"], cfg["injection_long_s"], now, events, "long")
        await _hold(20.0, now, bridge, events, "POST_LONG")
        await _off(bridge, now, events, 5.0)
        return

    fail_s = float(freeze["fail_s"]) if freeze.get("frozen") and freeze.get("fail_s") is not None else DEFAULT_FAIL_S
    await _apply_operator(drone, fail_s, events, now, freeze)
    bank_cmd = thermal_command_deg(freeze)

    if pilot in {"P4", "S1"}:
        await _glide(bridge, now, events, 20.0)
        await _off(bridge, now, events, OFF_MOTORIZED_S)
        await _thermal(bridge, box, now, events, THERMAL_HOLD_S, bank_cmd)
        await _off(bridge, now, events, 5.0)
        return

    if pilot in {"P5", "S3"}:
        await _off(bridge, now, events, OFF_MOTORIZED_S)
        await _thermal(bridge, box, now, events, THERMAL_HOLD_S, bank_cmd)
        await wait_thermal_active(bridge, now, events)
        events.write(now(), "marg_high", f"marg={MARG_HIGH}")
        try:
            await _set_float(drone, "FW_SOAR_V_MARG", MARG_HIGH)
            await _hold(20.0, now, bridge, events, "MARG_HIGH")
        finally:
            await restore_marg(drone, now, events)
        events.write(now(), "marg_restore_done", f"marg={MARG_NOMINAL} expect_latch")
        await _hold(60.0, now, bridge, events, "LATCH_HOLD")
        await _off(bridge, now, events, 10.0)
        await _thermal(bridge, box, now, events, THERMAL_HOLD_S, bank_cmd)
        await _off(bridge, now, events, 5.0)
        return

    raise ValueError(f"unknown pilot {pilot}")


PX4_SITL_BINARY = "/home/radhouene/Pictures/PX4-Autopilot/build/px4_sitl_default/bin/px4"
GZ_SIM_PATTERN = "gz sim.*advanced_plane"


def _px4_running() -> bool:
    return subprocess.run(["pgrep", "-f", PX4_SITL_BINARY], capture_output=True).returncode == 0


def stop_sitl(now, events: EventLog) -> None:
    if os.environ.get("G7_STOP_SITL", "1") == "0":
        events.write(now(), "sitl_stop_skipped", "G7_STOP_SITL=0")
        return
    if not _px4_running():
        events.write(now(), "sitl_stop_skipped", "px4 not running")
        return
    print("stopping PX4 SITL and Gazebo (SIGINT)", flush=True)
    events.write(now(), "sitl_stop", f"pkill -INT -f {PX4_SITL_BINARY}")
    subprocess.run(["pkill", "-INT", "-f", PX4_SITL_BINARY], check=False)
    deadline = time.monotonic() + 20.0
    while _px4_running() and time.monotonic() < deadline:
        time.sleep(0.2)
    if _px4_running():
        subprocess.run(["pkill", "-TERM", "-f", PX4_SITL_BINARY], check=False)
        time.sleep(1.0)
    subprocess.run(["pkill", "-INT", "-f", GZ_SIM_PATTERN], check=False)
    time.sleep(2.0)
    events.write(now(), "sitl_stopped", f"px4_running={_px4_running()}")


def _box_latlon(box: dict) -> tuple[float | None, float | None]:
    position = box.get("position")
    if position is None:
        return None, None
    return float(position.latitude_deg), float(position.longitude_deg)


async def _watch_penultimate(
    box: dict,
    stop_at_seq: int,
    stop_geo: tuple[int, float, float],
    reached: asyncio.Event,
    armed: asyncio.Event,
    result: dict,
    now,
    events: EventLog,
) -> None:
    await armed.wait()
    next_print = 0.0
    while not reached.is_set():
        seq = int(box.get("mission_seq", -1))
        lat, lon = _box_latlon(box)
        t_s = now()
        if t_s >= next_print:
            print(f"mission seq={seq} stop_at={stop_at_seq} lat={lat} lon={lon}", flush=True)
            events.write(
                t_s,
                "mission_progress",
                f"seq={seq} stop_at_penultimate_seq={stop_at_seq} lat={lat} lon={lon}",
            )
            next_print = t_s + 5.0
        detail = penultimate_mission_end_detail(seq, lat, lon, stop_at_seq, stop_geo)
        if detail is not None:
            result["detail"] = detail
            events.write(now(), MISSION_LAST_WAYPOINT_EVENT, detail)
            events.write(now(), "global_mission_finished", detail)
            print(f"penultimate reached ({detail})", flush=True)
            reached.set()
            return
        await asyncio.sleep(0.2)


async def _end_at_penultimate(drone: System, now, events: EventLog, detail: str) -> None:
    try:
        await asyncio.wait_for(drone.mission.pause_mission(), timeout=5.0)
        events.write(now(), "mission_paused", detail)
    except Exception as exc:
        events.write(now(), "mission_pause_failed", repr(exc))
    try:
        await asyncio.wait_for(drone.action.hold(), timeout=5.0)
        events.write(now(), "hold_requested", detail)
    except Exception as exc:
        events.write(now(), "hold_failed", repr(exc))
    stop_sitl(now, events)


async def _wait_penultimate_or_timeout(
    reached: asyncio.Event,
    stop_at_seq: int,
    now,
    events: EventLog,
    timeout_s: float = PENULTIMATE_FINISH_TIMEOUT_S,
) -> None:
    if reached.is_set():
        return
    print(f"mission continues; stop at the penultimate item (seq {stop_at_seq})", flush=True)
    events.write(now(), "waiting_penultimate", f"stop_at_penultimate_seq={stop_at_seq}")
    try:
        await asyncio.wait_for(reached.wait(), timeout=timeout_s)
    except asyncio.TimeoutError:
        events.write(now(), "penultimate_timeout", f"stop_at_penultimate_seq={stop_at_seq}")
        print(f"penultimate timeout after {timeout_s:.0f}s (seq target {stop_at_seq})", flush=True)


async def _run_until_penultimate(sequence, reached: asyncio.Event, now, events: EventLog) -> bool:
    seq_task = asyncio.create_task(sequence)
    stop_task = asyncio.create_task(reached.wait())
    try:
        done, _ = await asyncio.wait({seq_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        if seq_task in done:
            seq_task.result()
            return True
        events.write(now(), "sequence_interrupted_penultimate", "mission reached penultimate item")
        print("penultimate reached during the soaring sequence; interrupting it", flush=True)
        seq_task.cancel()
        try:
            await seq_task
        except asyncio.CancelledError:
            pass
        return False
    finally:
        stop_task.cancel()


async def fly(url: str, pilot: str, run_dir: Path, freeze_path: Path, altitude_m: float) -> None:
    freeze = load_freeze(freeze_path)
    events = EventLog(run_dir / "g7_events.csv")
    now = _clock_origin()
    events.write(now(), "pilot_start", f"pilot={pilot} frozen={bool(freeze.get('frozen'))}")

    mission_csv = run_dir / "mission_uploaded.csv"
    if not mission_csv.is_file():
        raise FileNotFoundError(
            f"missing {mission_csv} (start_mission must write effective mission before fly)"
        )
    stop_at_seq = penultimate_mission_seq(mission_csv)
    stop_geo = penultimate_geo_waypoint(mission_csv)
    events.write(
        now(),
        "penultimate_armed",
        f"stop_at_penultimate_seq={stop_at_seq} "
        f"stop_geo_seq={stop_geo[0]} lat={stop_geo[1]:.7f} lon={stop_geo[2]:.7f}",
    )

    rclpy.init()
    node = rclpy.create_node("g7_pilot")
    bridge = SoaringBridge(node)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    drone = System()
    await drone.connect(system_address=url)
    box: dict = {"mission_seq": -1}
    reached = asyncio.Event()
    cruise_armed = asyncio.Event()
    penultimate: dict = {}
    tasks = [
        asyncio.create_task(_follow(drone.telemetry.position(), box, "position")),
        asyncio.create_task(_follow_mission(drone, box)),
        asyncio.create_task(
            _watch_penultimate(
                box, stop_at_seq, stop_geo, reached, cruise_armed, penultimate, now, events
            )
        ),
    ]

    error: Exception | None = None
    try:
        try:
            print(f"waiting for {altitude_m:.0f} m AGL (takeoff WP done) then {pilot}")
            await _wait_altitude(box, now, events, altitude_m, timeout_s=600.0)
            cruise_armed.set()
            completed = await _run_until_penultimate(
                run_sequence(pilot, drone, bridge, box, freeze, now, events), reached, now, events
            )
            if completed:
                events.write(now(), "pilot_done", bridge.snapshot())
            else:
                error = RuntimeError("sequence interrupted: mission reached penultimate item (infrastructure)")
                events.write(now(), "pilot_error", str(error))
        except Exception as exc:
            error = exc
            events.write(now(), "pilot_error", str(exc))

        try:
            await restore_marg(drone, now, events)
        except Exception as exc:
            events.write(now(), "cleanup_marg_failed", str(exc))
        bridge.set_off()
        events.write(now(), "cleanup_off", bridge.snapshot())

        if cruise_armed.is_set():
            await _wait_penultimate_or_timeout(reached, stop_at_seq, now, events)
        if reached.is_set():
            await _end_at_penultimate(drone, now, events, penultimate.get("detail", ""))
        else:
            events.write(
                now(),
                "penultimate_not_reached",
                f"seq={box.get('mission_seq')} stop_at={stop_at_seq}",
            )
            await asyncio.sleep(3.0)
    finally:
        for task in tasks:
            task.cancel()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    if error is not None:
        raise error
