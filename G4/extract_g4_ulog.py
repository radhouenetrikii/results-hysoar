#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import yaml
from pyulog import ULog

MAV_CMD_NAV_WAYPOINT = 16
SOURCE_SAFETY_EXIT = 3
END_EVENT = "mission_last_waypoint_reached"
DEFAULT_MAX_GAP_S = 0.25
STATUS_MAX_AGE_S = 1.5
TURN_ROLL_DEG = 15.0
EARTH_R_M = 6378137.0

EXPERIMENTAL_REASONS = frozenset({"ulog_without_flight", "no_soaring_episode"})


def topic(ulog: ULog, name: str) -> dict:
    matches = [data.data for data in ulog.data_list if data.name == name and data.multi_id == 0]
    if not matches:
        raise RuntimeError(f"ULog has no {name} topic")
    return matches[0]


def optional_topic(ulog: ULog, name: str) -> dict | None:
    try:
        return topic(ulog, name)
    except RuntimeError:
        return None


def at_or_before(timestamps: np.ndarray, values: np.ndarray, target: int):
    indices = np.flatnonzero(timestamps.astype(np.int64) <= target)
    return None if not len(indices) else values[int(indices[-1])]


def fw_soar_v_ent_required(cfg: dict) -> bool:
    flag = (cfg.get("firmware_identity") or {}).get("has_fw_soar_v_ent")
    if flag is False or str(flag).lower() == "false":
        return False
    if flag is True or str(flag).lower() == "true":
        return True
    return cfg.get("params", {}).get("FW_SOAR_V_ENT") is not None


def v_ent_experimental_reason(cfg: dict, v_ent_param) -> str | None:
    if not fw_soar_v_ent_required(cfg):
        return None
    expected = cfg.get("params", {}).get("FW_SOAR_V_ENT")
    if expected is None:
        return "fw_soar_v_ent_expected_in_yaml"
    if v_ent_param is None:
        return "fw_soar_v_ent_missing"
    if abs(float(v_ent_param) - float(expected)) > 0.02:
        return f"fw_soar_v_ent_{v_ent_param}_expected_{expected}"
    return None


def is_experimental_reason(reason: str) -> bool:
    if reason in EXPERIMENTAL_REASONS:
        return True
    prefixes = (
        "ulog_unreadable",
        "fw_glide_ramp_t_",
        "fw_soar_v_ent_",
        "incomplete_",
        "stale_",
    )
    return any(reason.startswith(prefix) for prefix in prefixes)


def held_thrust_start(
    timestamps: np.ndarray,
    values: np.ndarray,
    start_us: int,
    threshold: float,
    hold_us: int,
    end_us: int | None = None,
    max_gap_us: int | None = None,
) -> int | None:
    if max_gap_us is None:
        max_gap_us = int(DEFAULT_MAX_GAP_S * 1e6)
    held_start = None
    prev_t = None
    for timestamp, value in zip(timestamps.astype(np.int64), values):
        t = int(timestamp)
        if t < start_us:
            continue
        if end_us is not None and t > end_us:
            break
        if prev_t is not None and held_start is not None and t - prev_t > max_gap_us:
            held_start = None
        prev_t = t
        if math.isfinite(float(value)) and float(value) > threshold:
            if held_start is None:
                held_start = t
            if t - held_start >= hold_us:
                return held_start
        else:
            held_start = None
    return None


def last_sample_age_us(timestamps: np.ndarray, target_us: int) -> int | None:
    indices = np.flatnonzero(timestamps.astype(np.int64) <= target_us)
    if not len(indices):
        return None
    return target_us - int(timestamps[int(indices[-1])])


def window_is_complete(
    timestamps: np.ndarray,
    start_us: int,
    end_us: int,
    max_gap_us: int,
    values: np.ndarray | None = None,
) -> bool:
    ts = timestamps.astype(np.int64)
    mask = (ts >= start_us) & (ts <= end_us)
    if values is not None:
        mask = mask & np.isfinite(np.asarray(values, dtype=float))
    times = ts[mask]
    if len(times) < 2:
        return False
    if times[0] - start_us > max_gap_us:
        return False
    if end_us - times[-1] > max_gap_us:
        return False
    return not bool(np.any(np.diff(times) > max_gap_us))


def pitch_deg(attitude: dict) -> np.ndarray:
    w, x, y, z = (attitude[f"q[{index}]"].astype(float) for index in range(4))
    return np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))


def roll_deg(attitude: dict) -> np.ndarray:
    w, x, y, z = (attitude[f"q[{index}]"].astype(float) for index in range(4))
    return np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))


def first_floor_crossing(
    timestamps: np.ndarray,
    altitude: np.ndarray,
    soaring_t: np.ndarray,
    effective: np.ndarray,
    active_start_us: int,
    floor_m: float,
) -> int | None:
    after_start = np.flatnonzero(timestamps.astype(np.int64) >= active_start_us)
    if not len(after_start):
        return None
    start_index = int(after_start[0])
    seen_high = False
    last_on_us = None
    grace_us = 1_000_000
    for index in range(start_index + 1, len(altitude)):
        t = int(timestamps[index])
        mode = at_or_before(soaring_t, effective, t)
        if mode is not None and int(mode) != 0:
            last_on_us = t
        still_active = last_on_us is not None and t - last_on_us <= grace_us
        if not still_active:
            if seen_high:
                return None
            continue
        if altitude[index - 1] > floor_m + 20.0:
            seen_high = True
        if seen_high and altitude[index] <= floor_m < altitude[index - 1]:
            return t
    return None


def horizontal_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_R_M * math.asin(math.sqrt(min(1.0, a)))


def local_to_latlon(north_m: float, east_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    lat = ref_lat + north_m / 111320.0
    cos_lat = math.cos(math.radians(ref_lat))
    lon = ref_lon + east_m / (111320.0 * cos_lat) if abs(cos_lat) > 1e-6 else ref_lon
    return lat, lon


def geo_waypoints(mission_csv: Path) -> list[tuple[int, float, float]]:
    points: list[tuple[int, float, float]] = []
    with mission_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            x, y = int(float(row["x"])), int(float(row["y"]))
            if x == 0 and y == 0:
                continue
            points.append((int(row["seq"]), x / 1.0e7, y / 1.0e7))
    return points


def penultimate_geo(mission_csv: Path) -> tuple[int, float, float] | None:
    points = geo_waypoints(mission_csv)
    return points[-2] if len(points) >= 2 else None


def stop_geo_by_seq(mission_csv: Path, stop_seq: int) -> tuple[int, float, float] | None:
    with mission_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["seq"]) != stop_seq:
                continue
            x, y = int(float(row["x"])), int(float(row["y"]))
            if x == 0 and y == 0:
                return None
            return (stop_seq, x / 1.0e7, y / 1.0e7)
    return None


def companion_penultimate_reached(path: Path | None) -> bool:
    if path is None or not path.is_file():
        return False
    with path.open(encoding="utf-8") as handle:
        return any(row.get("event") == END_EVENT for row in csv.DictReader(handle))


def min_distance_m(lats: np.ndarray, lons: np.ndarray, lat0: float, lon0: float) -> float | None:
    best = None
    for lat, lon in zip(lats.astype(float), lons.astype(float)):
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        dist = horizontal_m(lat, lon, lat0, lon0)
        if best is None or dist < best:
            best = dist
    return best


def min_distance_after(
    lats: np.ndarray,
    lons: np.ndarray,
    timestamps: np.ndarray,
    after_us: int,
    lat0: float,
    lon0: float,
) -> float | None:
    ts = timestamps.astype(np.int64)
    mask = ts >= after_us
    if not np.any(mask):
        return None
    return min_distance_m(lats[mask], lons[mask], lat0, lon0)


def geo_capture_reached(
    ulog: ULog,
    local: dict,
    stop: tuple[int, float, float],
    radius_m: float,
    after_us: int,
) -> bool:
    _, lat0, lon0 = stop
    glob = optional_topic(ulog, "vehicle_global_position")
    if glob is not None and "lat" in glob and "lon" in glob and "timestamp" in glob:
        dist = min_distance_after(glob["lat"], glob["lon"], glob["timestamp"], after_us, lat0, lon0)
        if dist is not None and dist <= radius_m:
            return True
    x = local["x"].astype(float)
    y = local["y"].astype(float)
    local_t = local["timestamp"].astype(np.int64)
    ref_lat = np.asarray(local["ref_lat"], dtype=float)
    ref_lon = np.asarray(local["ref_lon"], dtype=float)
    if ref_lat.size == 1:
        ref_lat = np.full(len(x), float(ref_lat))
        ref_lon = np.full(len(x), float(ref_lon))
    lats = np.empty(len(x), dtype=float)
    lons = np.empty(len(x), dtype=float)
    for i in range(len(x)):
        lats[i], lons[i] = local_to_latlon(
            x[i], y[i], float(ref_lat[min(i, len(ref_lat) - 1)]), float(ref_lon[min(i, len(ref_lon) - 1)])
        )
    dist = min_distance_after(lats, lons, local_t, after_us, lat0, lon0)
    return dist is not None and dist <= radius_m


def param_at(ulog: ULog, name: str, timestamp_us: int | None):
    value = ulog.initial_parameters.get(name)
    if timestamp_us is None:
        return value
    for changed_t, changed_name, changed_value in ulog.changed_parameters:
        if changed_name == name and changed_t <= timestamp_us:
            value = changed_value
    return value


def write_parameters(ulog: ULog, path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp_us", "name", "value", "source"])
        for name, value in sorted(ulog.initial_parameters.items()):
            writer.writerow([ulog.start_timestamp, name, value, "initial"])
        for timestamp, name, value in ulog.changed_parameters:
            writer.writerow([timestamp, name, value, "change"])


def nav_sequences_from(mission_csv: Path) -> list[int]:
    with mission_csv.open(encoding="utf-8") as handle:
        return sorted(int(row["seq"]) for row in csv.DictReader(handle) if int(row["command"]) == MAV_CMD_NAV_WAYPOINT)


def extract(args: argparse.Namespace, ulog: ULog, cfg: dict) -> dict:
    mission_cfg = cfg["mission"]
    metrics_cfg = cfg["recovery_metrics"]
    state_cfg = cfg["states"][args.state]
    floor_m = float(mission_cfg["floor_m"])
    required_waypoints = int(mission_cfg["waypoints_after_recovery"])
    stop_seq = int(mission_cfg["stop_at_penultimate_seq"])
    capture_radius_m = float(mission_cfg.get("capture_radius_m", 120.0))
    expected_ramp = float(cfg["ramps"][args.ramp])
    threshold = float(metrics_cfg["thrust_threshold"])
    hold_us = int(float(metrics_cfg["thrust_hold_s"]) * 1e6)
    window_us = int(float(metrics_cfg["window_s"]) * 1e6)
    max_gap_s = float(metrics_cfg.get("max_sample_gap_s", DEFAULT_MAX_GAP_S))
    max_gap_us = int(max_gap_s * 1e6)

    local = topic(ulog, "vehicle_local_position")
    thrust = topic(ulog, "vehicle_thrust_setpoint")
    airspeed = topic(ulog, "airspeed_validated")
    attitude = topic(ulog, "vehicle_attitude")
    soaring = topic(ulog, "autosoaring_status")
    mission = topic(ulog, "mission_result")
    experimental: list[str] = []
    operational: list[str] = []

    local_t = local["timestamp"].astype(np.int64)
    altitude = -local["z"].astype(float)
    if float(np.nanmax(altitude)) < floor_m + 20.0:
        experimental.append("ulog_without_flight")

    soaring_t = soaring["timestamp"].astype(np.int64)
    effective = soaring["soaring_mode_effective"].astype(int)
    requested = soaring["soaring_mode_requested"].astype(int)
    phase = soaring["fmu_soaring_phase"].astype(int)
    source = soaring["source"].astype(int)
    exit_cause = soaring["soaring_exit_cause"].astype(int)

    active_indices = np.flatnonzero(np.isin(phase, (1, 2, 3)))
    active_start = int(soaring_t[int(active_indices[0])]) if len(active_indices) else None
    if active_start is None:
        experimental.append("no_soaring_episode")

    expected_modes = [int(mode) for mode in state_cfg["requested_modes"]]
    observed_modes = [int(mode) for mode in np.unique(requested) if mode != 0]
    if sorted(observed_modes) != sorted(expected_modes):
        operational.append(f"requested_modes_{observed_modes}_expected_{expected_modes}")

    floor_t = (
        first_floor_crossing(local_t, altitude, soaring_t, effective, active_start, floor_m)
        if active_start is not None
        else None
    )
    if floor_t is None:
        operational.append("no_floor_crossing")

    ramp_param = param_at(ulog, "FW_GLIDE_RAMP_T", active_start)
    if ramp_param is None or abs(float(ramp_param) - expected_ramp) > 0.02:
        experimental.append(f"fw_glide_ramp_t_{ramp_param}_expected_{expected_ramp}")

    v_ent_param = param_at(ulog, "FW_SOAR_V_ENT", active_start)
    v_ent_reason = v_ent_experimental_reason(cfg, v_ent_param)
    if v_ent_reason:
        experimental.append(v_ent_reason)

    safety_window_end = floor_t if floor_t is not None else int(soaring_t[-1]) if len(soaring_t) else 0
    in_episode = (soaring_t >= (active_start or 0)) & (soaring_t <= safety_window_end)
    safety_exit = bool(np.any(in_episode & ((source == SOURCE_SAFETY_EXIT) | (exit_cause != 0))))
    if active_start is not None and safety_exit:
        operational.append("safety_exit_before_floor")

    effective_at_floor = int(at_or_before(soaring_t, effective, floor_t)) if floor_t is not None else None
    soaring_active_at_floor = effective_at_floor is not None and effective_at_floor != 0
    if floor_t is not None:
        status_age = last_sample_age_us(soaring_t, floor_t)
        if status_age is None or status_age > int(STATUS_MAX_AGE_S * 1e6):
            experimental.append("stale_soaring_status")

    thrust_t = thrust["timestamp"].astype(np.int64)
    thrust_x = thrust["xyz[0]"].astype(float)
    thrust_start = (
        held_thrust_start(
            thrust_t,
            thrust_x,
            floor_t,
            threshold,
            hold_us,
            end_us=floor_t + window_us,
            max_gap_us=max_gap_us,
        )
        if floor_t is not None
        else None
    )
    if floor_t is not None and thrust_start is None:
        operational.append("no_thrust_cmd_recovery")

    mode_off_t = None
    source_at_mode_off = None
    exit_cause_at_mode_off = None
    if floor_t is not None:
        mode_off = np.flatnonzero((soaring_t >= floor_t) & (effective == 0))
        if len(mode_off):
            off_i = int(mode_off[0])
            mode_off_t = int(soaring_t[off_i])
            source_at_mode_off = int(source[off_i])
            exit_cause_at_mode_off = int(exit_cause[off_i])

    def window(timestamps: np.ndarray) -> np.ndarray:
        if floor_t is None:
            return np.zeros(len(timestamps), dtype=bool)
        return (timestamps >= floor_t) & (timestamps <= floor_t + window_us)

    local_window = window(local_t)
    air_t = airspeed["timestamp"].astype(np.int64)
    air_window = window(air_t)
    attitude_t = attitude["timestamp"].astype(np.int64)
    pitch = pitch_deg(attitude)
    roll = roll_deg(attitude)
    pitch_window = window(attitude_t)

    roll_at_floor = None
    if floor_t is not None:
        roll_age = last_sample_age_us(attitude_t, floor_t)
        if roll_age is not None and roll_age <= max_gap_us:
            raw_roll = at_or_before(attitude_t, roll, floor_t)
            roll_at_floor = float(raw_roll) if raw_roll is not None else None
    in_turn_at_floor = roll_at_floor is not None and abs(roll_at_floor) >= TURN_ROLL_DEG

    mission_t = mission["timestamp"].astype(np.int64)
    seq = mission["seq_current"].astype(int)
    seq_before = int(at_or_before(mission_t, seq, floor_t)) if floor_t is not None else None
    seq_after = int(seq[-1]) if len(seq) else None
    seq_max = int(seq.max()) if len(seq) else None
    after_floor_seq = seq[mission_t >= floor_t] if floor_t is not None else np.array([])
    seq_regressed = bool(np.any(np.diff(after_floor_seq) < 0)) if len(after_floor_seq) > 1 else False
    nav_sequences = nav_sequences_from(args.mission_csv)
    nav_advanced = (
        sum(seq_before < item_seq <= seq_after for item_seq in nav_sequences)
        if seq_before is not None and seq_after is not None
        else 0
    )
    continuity = not seq_regressed and nav_advanced >= required_waypoints
    if floor_t is not None and not continuity:
        operational.append("no_mission_continuity")

    events_path = getattr(args, "events", None) or (args.out_dir / "companion_events.csv")
    companion_reached = companion_penultimate_reached(events_path)
    stop_geo = stop_geo_by_seq(args.mission_csv, stop_seq)
    geo_after = floor_t
    if geo_after is None and active_start is not None:
        off_before = np.flatnonzero((soaring_t >= active_start) & (effective == 0))
        geo_after = int(soaring_t[int(off_before[0])]) if len(off_before) else active_start
    geo_reached = (
        geo_capture_reached(ulog, local, stop_geo, capture_radius_m, geo_after)
        if stop_geo is not None and geo_after is not None
        else False
    )
    seq_reached_stop = seq_max is not None and seq_max >= stop_seq
    penultimate_reached = companion_reached or geo_reached
    if not penultimate_reached:
        operational.append("penultimate_not_reached")

    entry_alt = None
    entry_seq = None
    if active_start is not None:
        entry_alt = float(at_or_before(local_t, altitude, active_start))
        entry_seq = int(at_or_before(mission_t, seq, active_start)) if len(seq) else None

    effective_after_start = effective[soaring_t >= active_start] if active_start is not None else effective
    mode_changes = (
        int(np.count_nonzero(np.diff(effective_after_start) != 0))
        if len(effective_after_start) > 1
        else 0
    )
    altitude_min = None
    v_min = None
    pitch_max = None
    if floor_t is not None:
        window_end = floor_t + window_us
        if window_is_complete(local_t, floor_t, window_end, max_gap_us, altitude):
            altitude_min = float(np.nanmin(altitude[local_window]))
        else:
            experimental.append("incomplete_altitude_window")
        cas = airspeed["calibrated_airspeed_m_s"].astype(float)
        if window_is_complete(air_t, floor_t, window_end, max_gap_us, cas):
            v_min = float(np.nanmin(cas[air_window]))
        else:
            experimental.append("incomplete_airspeed_window")
        if window_is_complete(attitude_t, floor_t, window_end, max_gap_us, pitch):
            pitch_max = float(np.nanmax(pitch[pitch_window]))
        else:
            experimental.append("incomplete_pitch_window")
    floor_loss = None if altitude_min is None else max(0.0, floor_m - altitude_min)
    valid = not experimental
    success = valid and not operational
    reasons = experimental + operational

    def rel_s(timestamp_us: int | None):
        return None if timestamp_us is None else (timestamp_us - ulog.start_timestamp) / 1e6

    def since_floor(timestamp_us: int | None):
        return None if floor_t is None or timestamp_us is None else (timestamp_us - floor_t) / 1e6

    t_thrust_cmd_s = since_floor(thrust_start)
    return {
        "id": args.run_id,
        "state": args.state,
        "ramp": args.ramp,
        "fw_glide_ramp_t_s": ramp_param,
        "fw_soar_v_ent_m_s": v_ent_param,
        "valid": "true" if valid else "false",
        "success": "true" if success else "false",
        "exclusion": ";".join(reasons),
        "t_entry_s": rel_s(active_start),
        "entry_alt_m": entry_alt,
        "entry_seq": entry_seq,
        "t_floor_s": rel_s(floor_t),
        "t_mode_s": since_floor(mode_off_t),
        "t_thrust_cmd_s": t_thrust_cmd_s,
        "t_thrust_s": t_thrust_cmd_s,
        "t_recovery_s": t_thrust_cmd_s,
        "altitude_min_m": altitude_min,
        "floor_loss_m": floor_loss,
        "v_min_m_s": v_min,
        "pitch_max_deg": pitch_max,
        "roll_at_floor_deg": roll_at_floor,
        "in_turn_at_floor": in_turn_at_floor,
        "soaring_active_at_floor": soaring_active_at_floor,
        "effective_mode_at_floor": effective_at_floor,
        "source_at_mode_off": source_at_mode_off,
        "exit_cause_at_mode_off": exit_cause_at_mode_off,
        "safety_exit_before_floor": safety_exit,
        "seq_before": seq_before,
        "seq_after": seq_after,
        "nav_waypoints_advanced": nav_advanced,
        "seq_regressed": seq_regressed,
        "continuity": continuity,
        "seq_reached_stop": seq_reached_stop,
        "companion_penultimate": companion_reached,
        "geo_penultimate": geo_reached,
        "penultimate_reached": penultimate_reached,
        "mode_changes": mode_changes,
        "thrust_threshold": threshold,
        "thrust_hold_s": hold_us / 1e6,
        "thrust_max_gap_s": max_gap_s,
        "recovery_window_s": window_us / 1e6,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulog", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--ramp", required=True)
    parser.add_argument("--frozen", type=Path, default=Path(__file__).resolve().parent / "g4_frozen.yaml")
    parser.add_argument("--mission-csv", type=Path, required=True)
    parser.add_argument("--events", type=Path, default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.frozen.read_text(encoding="utf-8"))
    ulog = ULog(str(args.ulog), [
        "vehicle_local_position",
        "vehicle_global_position",
        "vehicle_thrust_setpoint",
        "airspeed_validated",
        "vehicle_attitude",
        "autosoaring_status",
        "mission_result",
    ])
    try:
        metrics = extract(args, ulog, cfg)
    except (RuntimeError, KeyError) as exc:
        metrics = {
            "id": args.run_id,
            "state": args.state,
            "ramp": args.ramp,
            "valid": "false",
            "success": "false",
            "exclusion": f"ulog_unreadable:{type(exc).__name__}:{exc}",
        }
    with (args.out_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    write_parameters(ulog, args.out_dir / "parameters.csv")
    print(
        f"{args.out_dir / 'metrics.csv'} valid={metrics['valid']} "
        f"success={metrics.get('success', '')} exclusion={metrics['exclusion']}"
    )


if __name__ == "__main__":
    main()
