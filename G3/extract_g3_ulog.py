#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import yaml
from pyulog import ULog

PHASE_GLIDING = 1
PHASE_SEARCHING = 2
PHASE_THERMAL = 3
MODE_GLIDE_FIXED = 1
MODE_THERMAL = 3
DEFAULT_MAX_GAP_S = 1.0
STATUS_MAX_AGE_S = 1.5


def topic(ulog: ULog, name: str) -> dict | None:
    matches = [data.data for data in ulog.data_list if data.name == name and data.multi_id == 0]
    return matches[0] if matches else None


def value_at(timestamps: np.ndarray, values: np.ndarray, target: int):
    indices = np.flatnonzero(timestamps <= target)
    if not len(indices):
        return None
    return values[int(indices[-1])]


def value_at_fresh(
    timestamps: np.ndarray,
    values: np.ndarray,
    target: int,
    max_age_us: int,
):
    indices = np.flatnonzero(timestamps.astype(np.int64) <= target)
    if not len(indices):
        return None
    index = int(indices[-1])
    if target - int(timestamps[index]) > max_age_us:
        return None
    return values[index]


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


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def active_param(ulog: ULog, name: str, at_us: int | None = None):
    value = ulog.initial_parameters.get(name)
    for timestamp, changed, new in ulog.changed_parameters:
        if changed == name and (at_us is None or timestamp <= at_us):
            value = new
    return value


def write_parameters(ulog: ULog, path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp_us", "name", "value", "source"])
        for name, value in sorted(ulog.initial_parameters.items()):
            writer.writerow([ulog.start_timestamp, name, value, "initial"])
        for timestamp, name, value in ulog.changed_parameters:
            writer.writerow([timestamp, name, value, "change"])


def first_mode(control_t: np.ndarray, control_mode: np.ndarray, mode: int, after_us: int) -> int | None:
    hits = np.flatnonzero((control_t >= after_us) & (control_mode == mode))
    return None if not len(hits) else int(control_t[int(hits[0])])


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


def continuous_hold_duration_us(
    timestamps: np.ndarray,
    condition: np.ndarray,
    start_us: int,
    end_us: int,
    hold_us: int,
    max_gap_us: int,
) -> tuple[bool, float | None, int | None]:
    ts = timestamps.astype(np.int64)
    held_start = None
    prev_t = None
    best_duration = 0
    best_start = None
    for t, ok in zip(ts, condition.astype(bool)):
        t = int(t)
        if t < start_us:
            continue
        if t > end_us:
            break
        if prev_t is not None and held_start is not None and t - prev_t > max_gap_us:
            held_start = None
        prev_t = t
        if ok:
            if held_start is None:
                held_start = t
            duration = t - held_start
            if duration > best_duration:
                best_duration = duration
                best_start = held_start
            if duration >= hold_us:
                return True, duration / 1e6, held_start
        else:
            held_start = None
    if best_start is None:
        return False, None, None
    return False, best_duration / 1e6, best_start


def extract(ulog_path: Path, out_dir: Path, frozen: dict) -> dict:
    meta = read_yaml(out_dir / "metadata.yaml")
    events = read_events(out_dir / "companion_events.csv")
    event_names = {row.get("event") for row in events}
    seq_cfg = frozen.get("sequence") or {}
    ceiling_m = float(meta.get("ceiling_m", frozen["mission"]["ceiling_m"]))
    hyst_m = float(meta.get("hyst_m", frozen["mission"]["hyst_m"]))
    hold_s = float(seq_cfg.get("same_request_hold_s", 8.0))
    hold_us = int(hold_s * 1e6)
    metrics_cfg = frozen.get("metrics") or {}
    max_gap_us = int(float(metrics_cfg.get("max_gap_s", DEFAULT_MAX_GAP_S)) * 1e6)
    status_max_age_us = int(float(metrics_cfg.get("status_max_age_s", STATUS_MAX_AGE_S)) * 1e6)
    thrust_threshold = float(metrics_cfg["thrust_threshold"])
    thrust_window_us = int(float(metrics_cfg["thrust_window_s"]) * 1e6)
    names = [
        "vehicle_local_position",
        "tecs_status",
        "vehicle_thrust_setpoint",
        "airspeed_validated",
        "autosoaring_status",
        "autosoaring_control",
        "mission_result",
        "vehicle_status",
        "estimator_status",
    ]
    ulog = ULog(str(ulog_path), names)
    local = topic(ulog, "vehicle_local_position")
    tecs = topic(ulog, "tecs_status")
    thrust_sp = topic(ulog, "vehicle_thrust_setpoint")
    airspeed = topic(ulog, "airspeed_validated")
    status = topic(ulog, "autosoaring_status")
    control = topic(ulog, "autosoaring_control")
    mission = topic(ulog, "mission_result")
    vehicle_status = topic(ulog, "vehicle_status")
    estimator_status = topic(ulog, "estimator_status")
    if local is None or status is None or control is None:
        raise RuntimeError("ULog is missing local position, autosoaring_status, or autosoaring_control")

    experimental: list[str] = []
    operational: list[str] = []
    effective = (
        status["soaring_mode_effective"].astype(int)
        if "soaring_mode_effective" in status
        else np.zeros(len(status["timestamp"]), dtype=int)
    )

    t0 = int(ulog.start_timestamp)
    local_t = local["timestamp"].astype(np.int64)
    altitude = -local["z"].astype(float)
    climb = -local["vz"].astype(float) if "vz" in local else np.full(len(altitude), np.nan)
    status_t = status["timestamp"].astype(np.int64)
    phase = status["fmu_soaring_phase"].astype(int)
    control_t = control["timestamp"].astype(np.int64)
    control_mode = control["soaring_mode"].astype(int)

    thr_t = thr = None
    thr_tecs_t = thr_tecs = None
    thrust_signal = None
    if thrust_sp is not None and "xyz[0]" in thrust_sp:
        thr_t = thrust_sp["timestamp"].astype(np.int64)
        thr = thrust_sp["xyz[0]"].astype(float)
        thrust_signal = "vehicle_thrust_setpoint.xyz[0]"
    if tecs is not None and "throttle_sp" in tecs:
        thr_tecs_t = tecs["timestamp"].astype(np.int64)
        thr_tecs = tecs["throttle_sp"].astype(float)
        if thrust_signal is None:
            thr_t, thr = thr_tecs_t, thr_tecs
            thrust_signal = "tecs_status.throttle_sp"

    thermal_req = np.flatnonzero(control_mode == MODE_THERMAL)
    thermal_start = int(control_t[int(thermal_req[0])]) if len(thermal_req) else None
    cross_t = None
    if thermal_start is not None:
        after = np.flatnonzero((local_t >= thermal_start) & (altitude >= ceiling_m))
        if len(after):
            cross_t = int(local_t[int(after[0])])

    exit_cause = status["soaring_exit_cause"].astype(int) if "soaring_exit_cause" in status else np.zeros(len(status_t), int)
    safety_exit_t = None
    if thermal_start is not None:
        hits = np.flatnonzero((status_t >= thermal_start) & (exit_cause != 0))
        if len(hits):
            safety_exit_t = int(status_t[int(hits[0])])
    safety_exit_before_ceiling = safety_exit_t is not None and (cross_t is None or safety_exit_t < cross_t)
    safety_exit_after_ceiling = (
        safety_exit_t is not None and cross_t is not None and safety_exit_t >= cross_t
    )
    if safety_exit_before_ceiling:
        cross_t = None

    if thermal_start is None:
        experimental.append("thermal_request_not_in_ulog")
    if safety_exit_before_ceiling:
        operational.append("safety_exit_before_ceiling")
    if safety_exit_after_ceiling:
        operational.append("safety_exit_after_ceiling")

    applied = meta.get("params_applied") or {}
    for name in ("FW_ALT_MAX", "FW_ALT_MIN", "FW_ALT_HYST"):
        planned = applied.get(name)
        active = active_param(ulog, name, thermal_start)
        if planned is None or active is None or abs(float(active) - float(planned)) > 0.5:
            experimental.append(f"{name.lower()}_mismatch")
    v_ent_param = active_param(ulog, "FW_SOAR_V_ENT", thermal_start)
    v_ent_reason = v_ent_experimental_reason(frozen, v_ent_param)
    if v_ent_reason:
        experimental.append(v_ent_reason)
    if "mission_last_waypoint_reached" not in event_names:
        operational.append("penultimate_not_reached")

    protocol_end = safety_exit_t
    if protocol_end is None and len(status_t):
        protocol_end = int(status_t[-1])
    failsafe_seen = False
    estimator_fault_seen = False
    if thermal_start is not None:
        end = protocol_end if protocol_end is not None else int(status_t[-1])
        if vehicle_status is not None and "failsafe" in vehicle_status:
            vs_t = vehicle_status["timestamp"].astype(np.int64)
            vs_fs = vehicle_status["failsafe"].astype(bool)
            failsafe_seen = bool(np.any((vs_t >= thermal_start) & (vs_t <= end) & vs_fs))
        if estimator_status is not None and "filter_fault_flags" in estimator_status:
            es_t = estimator_status["timestamp"].astype(np.int64)
            faults = estimator_status["filter_fault_flags"].astype(np.uint32)
            estimator_fault_seen = bool(np.any((es_t >= thermal_start) & (es_t <= end) & (faults != 0)))
    if estimator_fault_seen:
        experimental.append("estimator_fault")
    elif failsafe_seen:
        operational.append("failsafe_activated")

    valid = not experimental
    success = valid and not operational and cross_t is not None

    row = {
        "id": meta.get("experiment_id", out_dir.name),
        "strength": meta.get("strength"),
        "wi_m_s": meta.get("wi_m_s"),
        "repetition": meta.get("repetition"),
        "pilot_run": meta.get("pilot_run"),
        "mission_altitude_m": meta.get("mission_altitude_m"),
        "ceiling_m": ceiling_m,
        "hyst_m": hyst_m,
        "fw_alt_max_active_amsl": active_param(ulog, "FW_ALT_MAX", thermal_start),
        "fw_alt_hyst_active": active_param(ulog, "FW_ALT_HYST", thermal_start),
        "ceiling_crossed": cross_t is not None,
        "outcome": ("safety_exit_before_ceiling" if safety_exit_before_ceiling
                    else "safety_exit_after_ceiling" if safety_exit_after_ceiling
                    else "ceiling_not_reached" if cross_t is None else "crossed"),
        "t_thermal_request_s": None if thermal_start is None else (thermal_start - t0) / 1e6,
        "t_safety_exit_s": None if safety_exit_t is None else (safety_exit_t - t0) / 1e6,
        "safety_exit_cause": None if safety_exit_t is None else int(value_at(status_t, exit_cause, safety_exit_t)),
        "alt_at_thermal_request_m": None,
        "t_cross_s": None,
        "climb_at_cross_m_s": None,
        "h_peak_m": None,
        "overshoot_m": None,
        "t_reaction_s": None,
        "alt_at_reaction_m": None,
        "thrust_signal": thrust_signal,
        "thrust_tecs_signal": "tecs_status.throttle_sp" if thr_tecs is not None else None,
        "thrust_mean_after_exit": None,
        "thrust_max_after_exit": None,
        "thrust_max_forced_glide": None,
        "motor_off_forced_glide": None,
        "phase_transitions_cross_to_rearm": None,
        "same_request_reentry": None,
        "below_hyst_seen": None,
        "same_request_held_below_hyst": None,
        "below_hyst_hold_s": None,
        "new_request_admitted": None,
        "t_admit_s": None,
        "alt_at_admit_m": None,
        "second_thermal_duration_s": None,
        "alt_at_second_exit_m": None,
        "v_min_m_s": None,
        "fw_soar_v_ent_m_s": None if v_ent_param is None else float(v_ent_param),
        "mission_seq_delta": None,
        "mission_continued": "mission_last_waypoint_reached" in event_names,
        "valid": valid,
        "success": False,
        "exclusion": ";".join(experimental + operational),
    }
    if thermal_start is not None:
        alt = value_at(local_t, altitude, thermal_start)
        row["alt_at_thermal_request_m"] = None if alt is None else float(alt)
    if cross_t is None:
        if thermal_start is not None and not safety_exit_before_ceiling:
            operational.append("ceiling_not_reached")
            row["exclusion"] = ";".join(experimental + operational)
            row["valid"] = not experimental
            row["success"] = False
        return row

    row["t_cross_s"] = (cross_t - t0) / 1e6
    climb_at = value_at(local_t, climb, cross_t)
    row["climb_at_cross_m_s"] = None if climb_at is None else float(climb_at)
    status_age = last_sample_age_us(status_t, cross_t)
    if status_age is None or status_age > status_max_age_us:
        experimental.append("stale_soaring_status")

    glide_gap_t = first_mode(control_t, control_mode, MODE_GLIDE_FIXED, cross_t)
    peak_end = glide_gap_t if glide_gap_t is not None else cross_t + 20_000_000
    peak_window = (local_t >= cross_t) & (local_t <= peak_end)
    if np.any(peak_window):
        if window_is_complete(local_t, cross_t, peak_end, max_gap_us, altitude):
            peak = float(np.nanmax(altitude[peak_window]))
            row["h_peak_m"] = peak
            row["overshoot_m"] = peak - ceiling_m
        else:
            experimental.append("incomplete_altitude_window")
            peak = float(np.nanmax(altitude[peak_window]))
            row["h_peak_m"] = peak
            row["overshoot_m"] = peak - ceiling_m

    glide_hits = np.flatnonzero((status_t >= cross_t) & (phase == PHASE_GLIDING))
    reaction_t = None if not len(glide_hits) else int(status_t[int(glide_hits[0])])
    if reaction_t is not None:
        row["t_reaction_s"] = (reaction_t - cross_t) / 1e6
        alt = value_at(local_t, altitude, reaction_t)
        row["alt_at_reaction_m"] = None if alt is None else float(alt)

    reentry_end = glide_gap_t if glide_gap_t is not None else int(status_t[-1])
    if thr is not None and reaction_t is not None:
        window = (thr_t >= reaction_t) & (thr_t <= reaction_t + thrust_window_us)
        if np.any(window):
            if window_is_complete(thr_t, reaction_t, reaction_t + thrust_window_us, max_gap_us, thr):
                row["thrust_mean_after_exit"] = float(np.nanmean(thr[window]))
                row["thrust_max_after_exit"] = float(np.nanmax(thr[window]))
            else:
                experimental.append("incomplete_thrust_window")
                row["thrust_mean_after_exit"] = float(np.nanmean(thr[window]))
                row["thrust_max_after_exit"] = float(np.nanmax(thr[window]))
        glide_window = (thr_t >= reaction_t) & (thr_t <= reentry_end)
        if np.any(glide_window):
            row["thrust_max_forced_glide"] = float(np.nanmax(thr[glide_window]))
            row["motor_off_forced_glide"] = bool(row["thrust_max_forced_glide"] < thrust_threshold)
            if not row["motor_off_forced_glide"]:
                operational.append("motor_on_forced_glide")

    before_cross = np.flatnonzero(status_t <= cross_t)
    band_start = int(status_t[int(before_cross[-1])]) if len(before_cross) else cross_t
    band = (status_t >= band_start) & (status_t <= reentry_end)
    band_phase = phase[band]
    row["phase_transitions_cross_to_rearm"] = int(np.count_nonzero(np.diff(band_phase))) if len(band_phase) else 0
    reentries = 0
    was_glide = False
    for value in band_phase:
        if was_glide and int(value) in (PHASE_SEARCHING, PHASE_THERMAL):
            reentries += 1
            was_glide = False
        elif int(value) == PHASE_GLIDING:
            was_glide = True
    row["same_request_reentry"] = reentries
    if reentries > 0:
        operational.append("same_request_reentry")

    hyst_floor = ceiling_m - hyst_m
    def _fresh_float(timestamps, values, target):
        sample = value_at_fresh(timestamps, values, int(target), status_max_age_us)
        return np.nan if sample is None else float(sample)

    phase_at_local = np.array(
        [_fresh_float(status_t, phase, t) for t in local_t], dtype=float
    )
    mode_at_local = np.array(
        [_fresh_float(control_t, control_mode, t) for t in local_t], dtype=float
    )
    below_cond = (
        (altitude < hyst_floor)
        & (phase_at_local == PHASE_GLIDING)
        & (mode_at_local == MODE_THERMAL)
        & np.isfinite(altitude)
        & np.isfinite(phase_at_local)
        & np.isfinite(mode_at_local)
    )
    below_seen = bool(np.any((local_t >= cross_t) & (local_t <= reentry_end) & (altitude < hyst_floor)))
    row["below_hyst_seen"] = below_seen
    held, hold_duration_s, _hold_start = continuous_hold_duration_us(
        local_t, below_cond, cross_t, reentry_end, hold_us, max_gap_us,
    )
    row["same_request_held_below_hyst"] = held
    row["below_hyst_hold_s"] = hold_duration_s
    if not below_seen:
        operational.append("below_hyst_not_seen")
    elif not held:
        operational.append("below_hyst_hold_incomplete")

    new_thermal_t = None
    if glide_gap_t is not None:
        new_thermal_t = first_mode(control_t, control_mode, MODE_THERMAL, glide_gap_t + 1)
    admitted_t = None
    if new_thermal_t is not None:
        after_new = np.flatnonzero(
            (status_t >= new_thermal_t)
            & (effective == MODE_THERMAL)
            & np.isin(phase, [PHASE_SEARCHING, PHASE_THERMAL])
        )
        for index in after_new:
            t_admit = int(status_t[int(index)])
            alt = value_at_fresh(local_t, altitude, t_admit, status_max_age_us)
            req = value_at_fresh(control_t, control_mode, t_admit, status_max_age_us)
            if alt is None or req is None or int(req) != MODE_THERMAL:
                continue
            if float(alt) < ceiling_m:
                admitted_t = t_admit
                row["alt_at_admit_m"] = float(alt)
                break
    row["new_request_admitted"] = admitted_t is not None
    if admitted_t is None:
        operational.append("new_request_not_admitted")
    if admitted_t is not None and new_thermal_t is not None:
        row["t_admit_s"] = (admitted_t - new_thermal_t) / 1e6
        second_exit_t = first_mode(control_t, control_mode, MODE_GLIDE_FIXED, admitted_t)
        if second_exit_t is not None:
            row["second_thermal_duration_s"] = (second_exit_t - admitted_t) / 1e6
            alt = value_at(local_t, altitude, second_exit_t)
            row["alt_at_second_exit_m"] = None if alt is None else float(alt)
        else:
            operational.append("no_second_thermal_exit")

    if airspeed is not None and "calibrated_airspeed_m_s" in airspeed:
        air_t = airspeed["timestamp"].astype(np.int64)
        cas = airspeed["calibrated_airspeed_m_s"].astype(float)
        end = admitted_t or reentry_end
        air_window = (air_t >= cross_t) & (air_t <= end)
        if np.any(air_window):
            if window_is_complete(air_t, cross_t, end, max_gap_us, cas):
                row["v_min_m_s"] = float(np.nanmin(cas[air_window]))
            else:
                experimental.append("incomplete_airspeed_window")
                row["v_min_m_s"] = float(np.nanmin(cas[air_window]))

    if mission is not None and "seq_current" in mission:
        mission_t = mission["timestamp"].astype(np.int64)
        seq = mission["seq_current"].astype(int)
        seq_before = value_at(mission_t, seq, cross_t)
        seq_after = value_at(mission_t, seq, reentry_end)
        if seq_before is not None and seq_after is not None:
            row["mission_seq_delta"] = int(seq_after) - int(seq_before)

    seen: set[str] = set()
    experimental = [x for x in experimental if not (x in seen or seen.add(x))]
    seen.clear()
    operational = [x for x in operational if not (x in seen or seen.add(x))]
    row["valid"] = not experimental
    row["success"] = row["valid"] and not operational
    row["exclusion"] = ";".join(experimental + operational)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulog", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, default=Path(__file__).resolve().parent / "g3_frozen.yaml")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frozen = read_yaml(args.frozen)
    try:
        metrics = extract(args.ulog, args.out_dir, frozen)
    except Exception as exc:
        metrics = {
            "id": args.out_dir.name,
            "valid": False,
            "success": False,
            "exclusion": f"ulog_unreadable:{type(exc).__name__}:{exc}",
        }
    with (args.out_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    try:
        ulog = ULog(str(args.ulog), [])
        write_parameters(ulog, args.out_dir / "parameters.csv")
    except Exception:
        pass
    print(args.out_dir / "metrics.csv")
    print(
        f"valid={metrics.get('valid')} success={metrics.get('success')} "
        f"exclusion={metrics.get('exclusion')}"
    )


if __name__ == "__main__":
    main()
