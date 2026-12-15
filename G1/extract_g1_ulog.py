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
NAV_STATE_AUTO_MISSION = 3
SOURCE_SAFETY_EXIT = 3
MODE_OFF = 0
MODE_GLIDE_FIXED = 1
GRID_DT_S = 0.05
TOPICS = [
    "vehicle_local_position",
    "airspeed_validated",
    "vehicle_attitude",
    "vehicle_angular_velocity",
    "vehicle_acceleration",
    "vehicle_thrust_setpoint",
    "vehicle_torque_setpoint",
    "tecs_status",
    "autosoaring_status",
    "autosoaring_control",
    "vehicle_status",
    "mission_result",
]


def topic(ulog: ULog, name: str) -> dict:
    matches = [data.data for data in ulog.data_list if data.name == name and data.multi_id == 0]
    if not matches:
        raise RuntimeError(f"ULog has no {name} topic")
    return matches[0]


def param_at(ulog: ULog, name: str, timestamp_us: int | None):
    value = ulog.initial_parameters.get(name)
    for changed_t, changed_name, changed_value in ulog.changed_parameters:
        if changed_name == name and (timestamp_us is None or changed_t <= timestamp_us):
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


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def event_detail(events: list[dict], name: str) -> dict:
    for row in events:
        if row.get("event") == name:
            return dict(part.split("=", 1) for part in (row.get("detail") or "").split() if "=" in part)
    return {}


def nav_sequences_from(mission_csv: Path) -> list[int]:
    with mission_csv.open(encoding="utf-8") as handle:
        return sorted(int(row["seq"]) for row in csv.DictReader(handle) if int(row["command"]) == MAV_CMD_NAV_WAYPOINT)


class Signals:

    def __init__(self, ulog: ULog):
        local = topic(ulog, "vehicle_local_position")
        air = topic(ulog, "airspeed_validated")
        att = topic(ulog, "vehicle_attitude")
        rate = topic(ulog, "vehicle_angular_velocity")
        acc = topic(ulog, "vehicle_acceleration")
        thrust = topic(ulog, "vehicle_thrust_setpoint")
        torque = topic(ulog, "vehicle_torque_setpoint")
        tecs = topic(ulog, "tecs_status")
        status = topic(ulog, "autosoaring_status")
        control = topic(ulog, "autosoaring_control")
        vstatus = topic(ulog, "vehicle_status")
        mission = topic(ulog, "mission_result")

        self.t0 = int(ulog.start_timestamp)
        start = int(local["timestamp"][0])
        end = int(local["timestamp"][-1])
        self.t = np.arange(start, end, int(GRID_DT_S * 1e6), dtype=np.int64)

        def cont(data: dict, field: str, scale: float = 1.0) -> np.ndarray:
            return np.interp(self.t, data["timestamp"].astype(np.int64), data[field].astype(float) * scale,
                             left=np.nan, right=np.nan)

        def held(data: dict, field: str) -> np.ndarray:
            ts = data["timestamp"].astype(np.int64)
            idx = np.searchsorted(ts, self.t, side="right") - 1
            values = data[field].astype(float)
            out = np.where(idx >= 0, values[np.clip(idx, 0, len(values) - 1)], np.nan)
            return out

        self.alt = cont(local, "z", -1.0)
        self.vz = cont(local, "vz")
        self.cas = cont(air, "calibrated_airspeed_m_s")
        self.tas = cont(air, "true_airspeed_m_s")
        w, x, y, z = (att[f"q[{i}]"].astype(float) for i in range(4))
        att_t = att["timestamp"].astype(np.int64)
        pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        self.pitch = np.interp(self.t, att_t, pitch, left=np.nan, right=np.nan)
        self.roll = np.interp(self.t, att_t, roll, left=np.nan, right=np.nan)
        self.att_finite = np.interp(self.t, att_t, np.isfinite(w + x + y + z).astype(float)) > 0.5
        self.q = cont(rate, "xyz[1]", math.degrees(1.0))
        self.az = cont(acc, "xyz[2]")
        self.thrust = cont(thrust, "xyz[0]")
        self.thrust_t = thrust["timestamp"].astype(np.int64)
        self.thrust_raw = thrust["xyz[0]"].astype(float)
        self.torque = np.vstack([cont(torque, f"xyz[{i}]") for i in range(3)])
        eas_to_tas = np.where(self.cas > 1.0, self.tas / np.where(self.cas > 1.0, self.cas, 1.0), np.nan)
        self.eas_sp = cont(tecs, "true_airspeed_sp") / eas_to_tas
        self.eas_sp_input = cont(tecs, "equivalent_airspeed_sp")
        self.guard = held(status, "guard_eas_m_s")
        self.eff_mode = held(status, "soaring_mode_effective")
        self.phase = held(status, "fmu_soaring_phase")
        self.ctrl_mode = held(control, "soaring_mode")
        self.ctrl_airspeed = held(control, "airspeed_cmd")
        self.nav_state = held(vstatus, "nav_state")
        self.seq = held(mission, "seq_current")

        self.status_t = status["timestamp"].astype(np.int64)
        self.status_source = status["source"].astype(int)
        self.status_cause = status["soaring_exit_cause"].astype(int)
        self.control_t = control["timestamp"].astype(np.int64)
        self.control_mode = control["soaring_mode"].astype(int)
        self.control_airspeed = control["airspeed_cmd"].astype(float)

    def mask(self, start_us: int, end_us: int) -> np.ndarray:
        return (self.t >= start_us) & (self.t <= end_us)

    def at(self, values: np.ndarray, t_us: int) -> float:
        idx = int(np.clip(np.searchsorted(self.t, t_us), 0, len(self.t) - 1))
        return float(values[idx])

    def rel_s(self, t_us: int | None) -> float | None:
        return None if t_us is None else round((t_us - self.t0) / 1e6, 3)


def longest_run_s(flags: np.ndarray) -> float:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best * GRID_DT_S


def control_segments(sig: Signals) -> list[dict]:
    segments: list[dict] = []
    for t_us, mode, speed in zip(sig.control_t, sig.control_mode, sig.control_airspeed):
        key = (int(mode), round(float(speed), 1) if math.isfinite(float(speed)) else None)
        if segments and segments[-1]["key"] == key:
            segments[-1]["end"] = int(t_us)
        else:
            if segments:
                segments[-1]["end"] = int(t_us)
            segments.append({"key": key, "mode": key[0], "airspeed": key[1], "start": int(t_us), "end": int(t_us)})
    return segments


def held_thrust_start(sig: Signals, start_us: int, threshold: float, hold_us: int) -> int | None:
    held_start = None
    for timestamp, value in zip(sig.thrust_t, sig.thrust_raw):
        if timestamp < start_us:
            continue
        if math.isfinite(float(value)) and float(value) > threshold:
            if held_start is None:
                held_start = int(timestamp)
            if int(timestamp) - held_start >= hold_us:
                return held_start
        else:
            held_start = None
    return None


def nan_to_none(value):
    if value is None:
        return None
    value = float(value)
    return None if not math.isfinite(value) else round(value, 4)


def safe_stat(fn, values: np.ndarray):
    values = values[np.isfinite(values)]
    return nan_to_none(fn(values)) if len(values) else None


def recovery(sig: Signals, cfg: dict, event_start_us: int, t_rec: int, end_us: int,
             nav_sequences: list[int], v_allowed: float, prefix: str) -> dict:
    crit = cfg["recovery_criteria"]
    window_us = int(float(crit["control_window_s"]) * 1e6)
    win = sig.mask(t_rec, min(t_rec + window_us, end_us))
    span = sig.mask(event_start_us, min(t_rec + window_us, end_us))

    thrust_start = held_thrust_start(sig, t_rec, float(crit["thrust_threshold"]), int(float(crit["thrust_hold_s"]) * 1e6))
    t_thrust = None if thrust_start is None else (thrust_start - t_rec) / 1e6
    propulsion = t_thrust is not None and t_thrust <= float(crit["thrust_deadline_s"])

    after = sig.mask(t_rec, end_us)
    speed_hits = np.flatnonzero(after & (sig.cas >= float(crit["speed_recovered_m_s"])))
    t_speed = None if not len(speed_hits) else (int(sig.t[int(speed_hits[0])]) - t_rec) / 1e6
    speed_ok = t_speed is not None and t_speed <= float(crit["speed_deadline_s"])

    roll_max = safe_stat(np.max, np.abs(sig.roll[win]))
    pitch_min = safe_stat(np.min, sig.pitch[win])
    pitch_max = safe_stat(np.max, sig.pitch[win])
    pitch_lo, pitch_hi = (float(v) for v in crit["pitch_range_deg"])
    control_ok = (
        roll_max is not None and roll_max <= float(crit["roll_abs_max_deg"])
        and pitch_min is not None and pitch_min >= pitch_lo and pitch_max <= pitch_hi
    )
    stall_s = longest_run_s(sig.cas[span] < float(crit["durable_stall_m_s"]))
    durable_stall = stall_s >= float(crit["durable_stall_s"])
    saturation_s = max(longest_run_s(np.abs(sig.torque[i][win]) >= float(crit["saturation_abs"])) for i in range(3))
    durable_saturation = saturation_s >= float(crit["saturation_s"])
    nonfinite = bool(
        np.any(~sig.att_finite[win]) or np.any(~np.isfinite(sig.cas[win]))
        or np.any(~np.isfinite(sig.thrust[win])) or np.any(~np.isfinite(sig.torque[:, win]))
    )
    nav_deadline = min(t_rec + int(float(crit["auto_mission_deadline_s"]) * 1e6), end_us)
    auto_mission = sig.at(sig.nav_state, nav_deadline) == NAV_STATE_AUTO_MISSION
    seq_rec = sig.at(sig.seq, t_rec)
    seq_end = sig.at(sig.seq, end_us)
    advanced = sum(seq_rec < item <= seq_end for item in nav_sequences) if math.isfinite(seq_rec + seq_end) else 0
    mission_resumed = auto_mission and advanced >= int(crit["nav_waypoints_after"])
    seq_window = sig.seq[sig.mask(t_rec, end_us)]
    seq_regressed = bool(np.any(np.diff(seq_window[np.isfinite(seq_window)]) < 0)) if len(seq_window) > 1 else False

    alt_rec = sig.at(sig.alt, t_rec)
    alt_min = safe_stat(np.min, sig.alt[win])
    success = (propulsion and speed_ok and control_ok and not durable_stall
               and not durable_saturation and not nonfinite and mission_resumed and not seq_regressed)
    return {
        f"{prefix}_t_thrust_s": nan_to_none(t_thrust),
        f"{prefix}_t_speed_s": nan_to_none(t_speed),
        f"{prefix}_v_min_m_s": safe_stat(np.min, sig.cas[span]),
        f"{prefix}_time_below_allowed_s": round(float(np.count_nonzero(sig.cas[span] < v_allowed)) * GRID_DT_S, 3),
        f"{prefix}_alt_loss_m": None if alt_min is None else round(max(0.0, alt_rec - alt_min), 3),
        f"{prefix}_roll_abs_max_deg": roll_max,
        f"{prefix}_pitch_min_deg": pitch_min,
        f"{prefix}_pitch_max_deg": pitch_max,
        f"{prefix}_durable_stall_s": round(stall_s, 3),
        f"{prefix}_saturation_s": round(saturation_s, 3),
        f"{prefix}_propulsion_restored": propulsion,
        f"{prefix}_speed_recovered": speed_ok,
        f"{prefix}_control_ok": control_ok,
        f"{prefix}_durable_stall": durable_stall,
        f"{prefix}_durable_saturation": durable_saturation,
        f"{prefix}_nonfinite": nonfinite,
        f"{prefix}_auto_mission": auto_mission,
        f"{prefix}_nav_advanced": advanced,
        f"{prefix}_seq_regressed": seq_regressed,
        f"{prefix}_mission_resumed": mission_resumed,
        f"{prefix}_recovery_success": success,
    }


def extract(args: argparse.Namespace, ulog: ULog, cfg: dict) -> tuple[dict, list[dict], Signals]:
    sig = Signals(ulog)
    events = read_events(args.out_dir / "companion_events.csv")
    nav_sequences = nav_sequences_from(args.mission_csv)
    low_cfg = cfg["low_speed"]
    ramp_cfg = cfg["ramp_event"]
    bands = ramp_cfg["bands"]
    rm = cfg["ramp_metrics"]
    reasons: list[str] = []
    ramp_reasons: list[str] = []
    end_us = int(sig.t[-1])

    if float(np.nanmax(sig.alt)) < float(cfg["mission"]["start_altitude_m"]) - 100.0:
        reasons.append("ulog_without_flight")

    segments = control_segments(sig)
    steps = low_cfg["steps"]
    first = next((i for i, s in enumerate(segments)
                  if s["mode"] == MODE_GLIDE_FIXED and s["airspeed"] == round(float(steps[0]["airspeed_m_s"]), 1)), None)
    if first is None:
        reasons.append("no_glide_segment")
        return {"id": args.run_id, "ramp": args.ramp, "valid": "false", "exclusion": ";".join(reasons)}, [], sig

    low_segments = []
    index = first
    while index < len(segments) and segments[index]["mode"] == MODE_GLIDE_FIXED:
        low_segments.append(segments[index])
        index += 1
    off1 = segments[index] if index < len(segments) else None
    t_low_start = low_segments[0]["start"]
    t_off1 = off1["start"] if off1 is not None else end_us
    for seg, step in zip(low_segments, steps):
        seg["name"] = step["name"]
        seg["requested"] = float(step["airspeed_m_s"])
        seg["hold_s"] = float(step["hold_s"])
    for seg in low_segments[len(steps):]:
        seg["name"] = "unexpected"

    for name in ("FW_AIRSPD_STALL", "FW_SOAR_V_MARG", "FW_SOAR_V_FAIL"):
        active = param_at(ulog, name, t_low_start)
        if active is None or abs(float(active) - float(cfg["params"][name])) > 0.02:
            reasons.append(f"{name.lower()}_{active}_expected_{cfg['params'][name]}")
    expected_ramp = float(cfg["ramps"][args.ramp])
    ramp_param = param_at(ulog, "FW_GLIDE_RAMP_T", t_low_start)
    if ramp_param is None or abs(float(ramp_param) - expected_ramp) > 0.02:
        reasons.append(f"fw_glide_ramp_t_{ramp_param}_expected_{expected_ramp}")
    stall = float(param_at(ulog, "FW_AIRSPD_STALL", t_low_start) or cfg["params"]["FW_AIRSPD_STALL"])
    marg = float(param_at(ulog, "FW_SOAR_V_MARG", t_low_start) or cfg["params"]["FW_SOAR_V_MARG"])
    v_allowed = stall * marg

    window_us = int(float(low_cfg["analysis_window_s"]) * 1e6)
    step_rows: list[dict] = []
    for seg in low_segments:
        seg_end = seg["end"] if seg is not low_segments[-1] else t_off1
        win = sig.mask(max(seg["start"], seg_end - window_us), seg_end)
        duration = (seg_end - seg["start"]) / 1e6
        glide_frac = float(np.mean(sig.eff_mode[win] == MODE_GLIDE_FIXED)) if np.any(win) else 0.0
        err_req = sig.cas[win] - seg.get("requested", np.nan)
        err_sp = sig.cas[win] - sig.eas_sp[win]
        step_rows.append({
            "id": args.run_id,
            "ramp": args.ramp,
            "step": seg["name"],
            "requested_m_s": seg.get("requested"),
            "t_start_s": sig.rel_s(seg["start"]),
            "duration_s": round(duration, 3),
            "complete": duration >= seg.get("hold_s", 0.0) - 1.0,
            "effective_sp_mean_m_s": safe_stat(np.mean, sig.eas_sp[win]),
            "guard_mean_m_s": safe_stat(np.mean, sig.guard[win]),
            "cas_mean_m_s": safe_stat(np.mean, sig.cas[win]),
            "cas_std_m_s": safe_stat(np.std, sig.cas[win]),
            "err_vs_request_mean_m_s": safe_stat(np.mean, err_req),
            "err_vs_setpoint_mean_m_s": safe_stat(np.mean, err_sp),
            "err_vs_setpoint_rms_m_s": safe_stat(lambda v: np.sqrt(np.mean(v * v)), err_sp),
            "sink_mean_m_s": safe_stat(np.mean, sig.vz[win]),
            "pitch_mean_deg": safe_stat(np.mean, sig.pitch[win]),
            "thrust_mean": safe_stat(np.mean, sig.thrust[win]),
            "glide_effective_fraction": round(glide_frac, 3),
        })
    if not step_rows or step_rows[0]["glide_effective_fraction"] < 0.5:
        reasons.append("glide_not_admitted")

    exits = np.flatnonzero((sig.status_t >= t_low_start) & (sig.status_t <= t_off1 + 1_000_000)
                           & (sig.status_source == SOURCE_SAFETY_EXIT))
    low_end = event_detail(events, "low_speed_end")
    if len(exits):
        t_rec = int(sig.status_t[int(exits[0])])
        trigger = "px4_safety_exit"
        cause = int(sig.status_cause[int(exits[0])])
    else:
        t_rec = t_off1
        trigger = low_end.get("reason", "companion_off")
        cause = 0
    trigger_step = next((seg["name"] for seg in low_segments if seg["start"] <= t_rec <= seg["end"] + 600_000),
                        low_segments[-1]["name"])

    ramp_setup = segments[index + 1] if off1 is not None and index + 1 < len(segments) else None
    if ramp_setup is not None and ramp_setup["mode"] != MODE_GLIDE_FIXED:
        ramp_setup = None
    exit_seg = segments[index + 2] if ramp_setup is not None and index + 2 < len(segments) else None
    t_ramp_setup = ramp_setup["start"] if ramp_setup is not None else None
    t_exit = exit_seg["start"] if exit_seg is not None and exit_seg["mode"] == MODE_OFF else None

    low_end_us = t_ramp_setup if t_ramp_setup is not None else end_us
    row = {
        "id": args.run_id,
        "ramp": args.ramp,
        "fw_glide_ramp_t_s": ramp_param,
        "v_allowed_m_s": round(v_allowed, 3),
        "valid": None,
        "low_speed_valid": None,
        "ramp_valid": None,
        "exclusion": None,
        "t_low_start_s": sig.rel_s(t_low_start),
        "low_start_alt_m": nan_to_none(sig.at(sig.alt, t_low_start)),
        "ls_trigger": trigger,
        "ls_exit_cause": cause,
        "ls_trigger_step": trigger_step,
        "t_ls_rec_s": sig.rel_s(t_rec),
        "ls_cas_at_trigger_m_s": nan_to_none(sig.at(sig.cas, t_rec)),
        "ls_guard_at_trigger_m_s": nan_to_none(sig.at(sig.guard, t_rec)),
        "ls_hold_s": round((t_rec - low_segments[-1]["start"]) / 1e6, 3),
    }
    row.update(recovery(sig, cfg, t_low_start, t_rec, low_end_us, nav_sequences, v_allowed, "ls"))
    for step_row in step_rows:
        name = step_row["step"]
        row[f"{name}_sp_mean_m_s"] = step_row["effective_sp_mean_m_s"]
        row[f"{name}_cas_mean_m_s"] = step_row["cas_mean_m_s"]
        row[f"{name}_err_rms_m_s"] = step_row["err_vs_setpoint_rms_m_s"]
    if event_detail(events, "standard_condition_timeout") or any(
        r.get("event") == "standard_condition_timeout" for r in events
    ):
        ramp_reasons.append("standard_condition_timeout")

    if t_exit is None:
        ramp_reasons.append("ramp_event_missing")
    else:
        setup_exits = np.flatnonzero((sig.status_t >= t_ramp_setup) & (sig.status_t <= t_exit + 500_000)
                                     & (sig.status_source == SOURCE_SAFETY_EXIT))
        if len(setup_exits):
            ramp_reasons.append("ramp_setup_safety_exit")
        target = float(ramp_cfg["airspeed_m_s"])
        if ramp_setup["airspeed"] != round(target, 1):
            ramp_reasons.append(f"ramp_setup_airspeed_{ramp_setup['airspeed']}")
        stable = sig.mask(t_exit - int(float(ramp_cfg["stable_s"]) * 1e6), t_exit)
        tail = sig.mask(t_exit - int(float(bands["tail_s"]) * 1e6), t_exit)
        eas_err_max = safe_stat(np.max, np.abs(sig.cas[stable] - target))
        roll_tail = safe_stat(np.max, np.abs(sig.roll[tail]))
        alt_exit = nan_to_none(sig.at(sig.alt, t_exit))
        pitch_mean = safe_stat(np.mean, sig.pitch[tail])
        pitch_std = safe_stat(np.std, sig.pitch[tail])
        sink_mean = safe_stat(np.mean, sig.vz[tail])
        glide_before = sig.at(sig.eff_mode, t_exit - 200_000) == MODE_GLIDE_FIXED
        band_fail = []
        if (t_exit - t_ramp_setup) / 1e6 < float(ramp_cfg["stable_s"]) or not glide_before:
            band_fail.append("glide_not_held")
        if eas_err_max is None or eas_err_max > float(bands["eas_abs_err_max_m_s"]):
            band_fail.append("eas")
        if roll_tail is None or roll_tail > float(bands["roll_abs_max_deg"]):
            band_fail.append("roll")
        lo, hi = bands["altitude_m"]
        if alt_exit is None or not lo <= alt_exit <= hi:
            band_fail.append("altitude")
        lo, hi = bands["pitch_mean_deg"]
        if pitch_mean is None or not lo <= pitch_mean <= hi:
            band_fail.append("pitch_mean")
        if pitch_std is None or pitch_std > float(bands["pitch_std_max_deg"]):
            band_fail.append("pitch_std")
        lo, hi = bands["sink_mean_m_s"]
        if sink_mean is None or not lo <= sink_mean <= hi:
            band_fail.append("sink")
        if band_fail:
            ramp_reasons.append("ramp_initial_condition_out_of_band:" + "+".join(band_fail))

        pre = sig.mask(t_exit - int(float(rm["pre_exit_s"]) * 1e6), t_exit)
        win_end = min(t_exit + int(float(rm["window_s"]) * 1e6), end_us)
        win = sig.mask(t_exit, win_end)
        theta0 = safe_stat(np.mean, sig.pitch[pre])
        az0 = safe_stat(np.mean, sig.az[pre])
        dtheta = sig.pitch[win] - (theta0 if theta0 is not None else np.nan)
        thrust_win = sig.thrust[win]
        thrust_peak = safe_stat(np.max, thrust_win)
        rise_hits = np.flatnonzero(win & (sig.thrust >= 0.9 * (thrust_peak or np.inf)))
        thrust_steps = np.diff(sig.thrust_raw[(sig.thrust_t >= t_exit) & (sig.thrust_t <= win_end)])

        settle_ok = (np.abs(sig.cas - sig.eas_sp) <= float(rm["settle_eas_err_m_s"])) & (
            np.abs(sig.q) <= float(rm["settle_rate_deg_s"]))
        hold_n = int(round(float(rm["settle_hold_s"]) / GRID_DT_S))
        settle_s = None
        win_idx = np.flatnonzero(win)
        for k in win_idx:
            if k + hold_n <= len(settle_ok) and np.all(settle_ok[k:k + hold_n]):
                settle_s = (int(sig.t[k]) - t_exit) / 1e6
                break
        err = sig.cas[win] - sig.eas_sp[win]
        row.update({
            "t_ramp_setup_s": sig.rel_s(t_ramp_setup),
            "t_ramp_exit_s": sig.rel_s(t_exit),
            "ramp_exit_reason": event_detail(events, "ramp_exit").get("reason"),
            "ramp_setup_duration_s": round((t_exit - t_ramp_setup) / 1e6, 3),
            "ic_eas_err_max_m_s": eas_err_max,
            "ic_roll_abs_max_deg": roll_tail,
            "ic_alt_m": alt_exit,
            "ic_pitch_mean_deg": pitch_mean,
            "ic_pitch_std_deg": pitch_std,
            "ic_sink_mean_m_s": sink_mean,
            "ic_bands_ok": not band_fail,
            "theta0_deg": theta0,
            "dtheta_max_deg": safe_stat(np.max, np.abs(dtheta)),
            "dtheta_up_max_deg": safe_stat(np.max, dtheta),
            "dtheta_down_max_deg": safe_stat(np.min, dtheta),
            "pitch_rate_abs_max_deg_s": safe_stat(np.max, np.abs(sig.q[win])),
            "az_dev_max_m_s2": safe_stat(np.max, np.abs(sig.az[win] - (az0 if az0 is not None else np.nan))),
            "thrust_peak": thrust_peak,
            "thrust_rise90_s": None if not len(rise_hits) else round((int(sig.t[int(rise_hits[0])]) - t_exit) / 1e6, 3),
            "thrust_step_max": nan_to_none(np.max(thrust_steps)) if len(thrust_steps) else None,
            "settle_time_s": nan_to_none(settle_s),
            "speed_err_rms_m_s": safe_stat(lambda v: np.sqrt(np.mean(v * v)), err),
        })
        row.update(recovery(sig, cfg, t_exit, t_exit, end_us, nav_sequences, v_allowed, "ramp"))

    if any(r.get("event") == "mission_too_short" for r in events):
        reasons.append("mission_too_short")
    row["low_speed_valid"] = not reasons
    row["ramp_valid"] = not reasons and not ramp_reasons
    row["valid"] = "true" if row["ramp_valid"] else "false"
    row["exclusion"] = ";".join(reasons + ramp_reasons)
    return row, step_rows, sig


def write_timeseries(sig: Signals, path: Path, every: int = 2) -> None:
    columns = {
        "cas_m_s": sig.cas, "eas_sp_m_s": sig.eas_sp, "eas_sp_input_m_s": sig.eas_sp_input,
        "guard_eas_m_s": sig.guard, "thrust": sig.thrust,
        "pitch_deg": sig.pitch, "roll_deg": sig.roll, "q_deg_s": sig.q, "az_m_s2": sig.az,
        "alt_m": sig.alt, "vz_m_s": sig.vz, "ctrl_mode": sig.ctrl_mode, "ctrl_airspeed_m_s": sig.ctrl_airspeed,
        "eff_mode": sig.eff_mode, "fmu_phase": sig.phase, "nav_state": sig.nav_state, "mission_seq": sig.seq,
    }
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_s", *columns])
        for k in range(0, len(sig.t), every):
            writer.writerow([f"{(sig.t[k] - sig.t0) / 1e6:.2f}",
                             *(("" if not math.isfinite(v[k]) else f"{v[k]:.4g}") for v in columns.values())])


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulog", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ramp", required=True)
    parser.add_argument("--frozen", type=Path, default=Path(__file__).resolve().parent / "g1_frozen.yaml")
    parser.add_argument("--mission-csv", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.frozen.read_text(encoding="utf-8"))
    ulog = ULog(str(args.ulog), TOPICS)
    step_rows: list[dict] = []
    sig = None
    try:
        metrics, step_rows, sig = extract(args, ulog, cfg)
    except (RuntimeError, KeyError, IndexError, ValueError) as exc:
        metrics = {
            "id": args.run_id,
            "ramp": args.ramp,
            "valid": "false",
            "exclusion": f"ulog_unreadable:{type(exc).__name__}:{exc}",
        }
    write_rows(args.out_dir / "metrics.csv", [metrics])
    write_rows(args.out_dir / "glide_steps.csv", step_rows)
    if sig is not None:
        write_timeseries(sig, args.out_dir / "timeseries.csv")
    write_parameters(ulog, args.out_dir / "parameters.csv")
    print(f"{args.out_dir / 'metrics.csv'} valid={metrics['valid']} exclusion={metrics['exclusion']}")


if __name__ == "__main__":
    main()
