#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from pyulog import ULog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from allen_model import group_w

MODE_THERMAL = 3
PHASE_SEARCHING = 2
PHASE_THERMAL = 3
MAV_CMD_DO_REPOSITION = 192
G = 9.80665
ORIGIN_LAT = 47.397971057728974
ORIGIN_LON = 8.546163739800146
EARTH_RADIUS_M = 6371000.0
LIFTDRAG_TREE_SO = ("/home/radhouene/Pictures/PX4-Autopilot/Tools/simulation/gz/GZ_Plugins/"
                    "liftdrag_advanced/build/libLiftDragAdvanced1.so")
SEGMENTS = ("pre_birth", "growing", "stable", "fading", "expired")
FIELD_SEGMENTS = ("growing", "stable", "fading", "expired")
ORBIT_TOL_FRAC = 0.25
ORBIT_TOL_MIN_M = 8.0
ORBIT_MIN_LIFE_FRAC = 0.95
DEFAULT_MAX_GAP_LOCAL_S = 0.25
DEFAULT_MAX_GAP_GLOBAL_S = 0.5
DEFAULT_MAX_GAP_AIRSPEED_S = 0.5
STATUS_MAX_AGE_S = 1.5
EXPERIMENTAL_PREFIXES = (
    "ulog_unreadable",
    "thermal_request_not_in_ulog",
    "window_count_",
    "fw_soar_v_ent_",
    "fw_soar_v_marg_",
    "fw_thermal_bank_",
    "fw_airspd_stall_",
    "liftdrag_plugin_unverified",
    "incomplete_",
    "stale_",
    "interpolation_",
)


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


def is_experimental_token(token: str) -> bool:
    if token in {"thermal_request_not_in_ulog", "liftdrag_plugin_unverified"}:
        return True
    return any(token.startswith(prefix) for prefix in EXPERIMENTAL_PREFIXES)


def max_sample_gap_s(timestamps: np.ndarray) -> float:
    if len(timestamps) < 2:
        return float("inf")
    gaps = np.diff(timestamps.astype(np.int64)) / 1e6
    return float(np.max(gaps))


def max_bracket_gap_s(queries: np.ndarray, source_t: np.ndarray) -> float:
    if len(source_t) < 2 or not len(queries):
        return float("inf")
    st = source_t.astype(np.int64)
    worst = 0.0
    for q in queries.astype(np.int64):
        idx = int(np.searchsorted(st, q))
        if idx <= 0 or idx >= len(st):
            return float("inf")
        worst = max(worst, (st[idx] - st[idx - 1]) / 1e6)
    return float(worst)


def source_brackets_window(source_t: np.ndarray, a_us: int, b_us: int, edge_s: float) -> str | None:
    if len(source_t) < 2:
        return "no_source"
    st = source_t.astype(np.int64)
    edge_us = int(edge_s * 1e6)
    before = st[st <= a_us]
    after = st[st >= b_us]
    if not len(before) or not len(after):
        return "missing_edge_bracket"
    if a_us - int(before[-1]) > edge_us:
        return f"start_bracket_{(a_us - int(before[-1])) / 1e6:.3f}s"
    if int(after[0]) - b_us > edge_us:
        return f"end_bracket_{(int(after[0]) - b_us) / 1e6:.3f}s"
    return None


def check_window_coverage(
    tl: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    tas: np.ndarray,
    glob_t: np.ndarray,
    tas_t: np.ndarray,
    a_us: int,
    b_us: int,
    label: str,
    gaps: dict,
) -> list[str]:
    issues = []
    window_s = (b_us - a_us) / 1e6
    if window_s <= 0:
        return [f"coverage_{label}_degenerate"]
    mask = (tl >= a_us) & (tl <= b_us)
    if not np.any(mask):
        return [f"coverage_{label}_empty"]
    sub_t = tl[mask]
    span_s = (int(sub_t[-1]) - int(sub_t[0])) / 1e6
    min_span = float(gaps.get("min_local_span_ratio", 0.85)) * window_s
    if span_s + 1e-9 < min_span:
        issues.append(f"coverage_{label}_local_short_span_{span_s:.3f}s_of_{window_s:.3f}s")
    if max_sample_gap_s(sub_t) > gaps["local"]:
        issues.append(f"coverage_{label}_local_gap_{max_sample_gap_s(sub_t):.3f}s")
    if not np.all(np.isfinite(lat[mask])) or not np.all(np.isfinite(lon[mask])):
        issues.append(f"coverage_{label}_global_bounds")
    if not np.all(np.isfinite(tas[mask])):
        issues.append(f"coverage_{label}_airspeed_bounds")
    edge_s = max(gaps["global"], gaps["airspeed"])
    for stream, name, limit in (
        (glob_t, "global", gaps["global"]),
        (tas_t, "airspeed", gaps["airspeed"]),
    ):
        bracket = source_brackets_window(stream, a_us, b_us, edge_s)
        if bracket:
            issues.append(f"coverage_{label}_{name}_{bracket}")
        bracket_gap = max_bracket_gap_s(sub_t, stream)
        if bracket_gap > limit:
            issues.append(f"coverage_{label}_{name}_interp_gap_{bracket_gap:.3f}s")
        inside = stream[(stream >= a_us) & (stream <= b_us)]
        if len(inside) >= 2 and max_sample_gap_s(inside) > limit:
            issues.append(f"coverage_{label}_{name}_inner_gap_{max_sample_gap_s(inside):.3f}s")
    return issues


def assess_operational(
    planned: list[dict], events: list[dict], window_rows: list, event_names: set[str]
) -> list[str]:
    operational: list[str] = []
    if "mission_last_waypoint_reached" not in event_names:
        operational.append("penultimate_not_reached")
    for row in events:
        name = row.get("event") or ""
        detail = row.get("detail") or ""
        if name == "thermal_leg_missed":
            operational.append(f"column_leg_missed_{detail.split()[0] if detail else 'unknown'}")
        elif name == "thermal_not_reached":
            operational.append(f"column_not_reached_{detail.split()[0] if detail else 'unknown'}")
        elif name == "orbit_not_admitted":
            operational.append(f"orbit_not_admitted_{detail.split()[0] if detail else 'unknown'}")
    bases = {w[0]["label"]: w[0] for w in window_rows}
    for plan in planned:
        label = plan.get("label") or ""
        kind = plan.get("kind")
        base = bases.get(label, {})
        admitted = bool(base.get("admitted")) or str(plan.get("admitted", "")).lower() == "true"
        if kind == "orbit_zero" and not admitted:
            operational.append(f"orbit_zero_not_admitted_{label}")
        if kind != "thermal":
            continue
        if plan.get("admit_failure"):
            operational.append(f"column_admit_failure_{label}")
        elif not admitted:
            operational.append(f"column_not_admitted_{label}")
        elif as_float(plan.get("birth_sim_s")) is None:
            operational.append(f"column_no_birth_{label}")
        elif not base.get("window_valid", True):
            if base.get("safety_exit_cause") or plan.get("safety_exit_cause"):
                operational.append(f"column_safety_exit_{label}")
            else:
                operational.append(f"column_window_invalid_{label}")
    n_thermal = sum(1 for p in planned if p.get("kind") == "thermal")
    n_admitted = sum(
        1
        for p in planned
        if p.get("kind") == "thermal"
        and (str(p.get("admitted", "")).lower() == "true" or bases.get(p.get("label", ""), {}).get("admitted"))
    )
    if n_admitted < n_thermal:
        operational.append(f"insufficient_thermal_admissions_{n_admitted}_of_{n_thermal}")
    return operational


def value_at_fresh(status_t: np.ndarray, values: np.ndarray, target: int, max_age_us: int):
    hits = np.flatnonzero(status_t <= target)
    if not len(hits):
        return None, None
    index = int(hits[-1])
    if target - int(status_t[index]) > max_age_us:
        return None, index
    return values[index], index


def topic(ulog: ULog, name: str) -> dict | None:
    matches = [data.data for data in ulog.data_list if data.name == name and data.multi_id == 0]
    return matches[0] if matches else None


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value) -> float | None:
    if value in (None, "", "None"):
        return None
    return float(value)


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


def haversine_xy(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat1 = math.radians(ORIGIN_LAT)
    lat2 = np.radians(lat)
    east = EARTH_RADIUS_M * np.radians(lon - ORIGIN_LON) * np.cos((lat1 + lat2) / 2.0)
    north = EARTH_RADIUS_M * np.radians(lat - ORIGIN_LAT)
    return east, north


def thermal_windows(control_t: np.ndarray, control_mode: np.ndarray) -> list[tuple[int, int]]:
    windows = []
    start = None
    for t, mode in zip(control_t, control_mode):
        if mode == MODE_THERMAL and start is None:
            start = int(t)
        elif mode != MODE_THERMAL and start is not None:
            windows.append((start, int(t)))
            start = None
    if start is not None:
        windows.append((start, int(control_t[-1])))
    return windows


def first_reposition(cmd: dict | None, start_us: int, end_us: int) -> tuple[float | None, int | None]:
    if cmd is None:
        return None, None
    hits = np.flatnonzero(
        (cmd["command"].astype(int) == MAV_CMD_DO_REPOSITION)
        & (cmd["timestamp"].astype(np.int64) >= start_us)
        & (cmd["timestamp"].astype(np.int64) <= end_us)
    )
    if not len(hits):
        return None, None
    i = int(hits[0])
    return abs(float(cmd["param3"][i])), int(cmd["timestamp"][i])


def r_min_m(v_m_s: float, bank_deg: float) -> float:
    return float(v_m_s) ** 2 / (G * math.tan(math.radians(float(bank_deg))))


def moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values
    kernel = np.ones(width) / width
    return np.convolve(values, kernel, mode="same")


def bounded_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    if len(xp) < 2:
        return np.full_like(x, np.nan, dtype=float)
    y = np.interp(x, xp, fp)
    outside = (x < xp[0]) | (x > xp[-1])
    if np.any(outside):
        y = y.astype(float, copy=True)
        y[outside] = np.nan
    return y


def param_audit(ulog: ULog, name: str) -> tuple[float | None, str]:
    if name not in ulog.initial_parameters and not any(c[1] == name for c in ulog.changed_parameters):
        return None, "not_in_ulog"
    value = active_param(ulog, name)
    return (None if value is None else float(value)), "initial_or_change"


def whole_turns(course: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, float]:
    if len(idx) < 2:
        return idx, 0.0
    swept = np.abs(course[idx] - course[idx[0]])
    total = float(swept[-1]) / (2.0 * math.pi)
    k = math.floor(total)
    if k < 1:
        return idx, total
    end = int(np.flatnonzero(swept >= 2.0 * math.pi * k)[0])
    return idx[: end + 1], float(k)


def mean_or_none(values: np.ndarray) -> float | None:
    return None if not len(values) else float(np.nanmean(values))


def extract(ulog_path: Path, out_dir: Path, frozen: dict, *, strict: bool = True) -> dict:
    meta = read_yaml(out_dir / "metadata.yaml")
    events = read_csv(out_dir / "companion_events.csv")
    event_names = {row.get("event") for row in events}
    planned = read_csv(out_dir / "windows.csv")
    model = meta.get("thermal_model") or frozen["thermal_model"]
    orbit_cfg = meta.get("orbit_zero") or frozen["orbit_zero"]
    ref_cfg = meta.get("reference") or frozen["reference"]
    zi = float(model["zi_m"])
    life_s = float(model["lifetime_s"])
    settle_s = float(orbit_cfg["settle_s"])
    orbit_s = float(orbit_cfg["duration_s"])
    baseline_s = float(ref_cfg["baseline_s"])
    expiry_settle_s = float(ref_cfg["expiry_settle_s"])
    bank_deg = float(meta.get("bank_deg"))

    ulog = ULog(str(ulog_path), [
        "vehicle_local_position", "vehicle_global_position", "vehicle_command",
        "airspeed_validated", "autosoaring_status", "autosoaring_control",
    ])
    write_parameters(ulog, out_dir / "parameters.csv")
    local = topic(ulog, "vehicle_local_position")
    glob = topic(ulog, "vehicle_global_position")
    airspeed = topic(ulog, "airspeed_validated")
    status = topic(ulog, "autosoaring_status")
    control = topic(ulog, "autosoaring_control")
    command = topic(ulog, "vehicle_command")
    if local is None or glob is None or status is None or control is None or airspeed is None:
        raise RuntimeError("ULog misses local/global position, airspeed, autosoaring_status or autosoaring_control")

    t0 = int(ulog.start_timestamp)
    tl = local["timestamp"].astype(np.int64)
    z = -local["z"].astype(float)
    climb = -local["vz"].astype(float)
    course = np.unwrap(np.arctan2(local["vy"].astype(float), local["vx"].astype(float)))
    glob_t = glob["timestamp"].astype(np.int64)
    glob_lat = glob["lat"].astype(float)
    glob_lon = glob["lon"].astype(float)
    tas_t = airspeed["timestamp"].astype(np.int64)
    tas_raw = airspeed["true_airspeed_m_s"].astype(float)
    lat = bounded_interp(tl, glob_t, glob_lat)
    lon = bounded_interp(tl, glob_t, glob_lon)
    tas = bounded_interp(tl, tas_t, tas_raw)
    east, north = haversine_xy(lat, lon)
    dt_s = float(np.median(np.diff(tl))) / 1e6 if len(tl) > 1 else 0.02
    tas_smooth = moving_average(tas, max(1, int(round(1.0 / dt_s))))
    e_dot = climb + tas_smooth * np.gradient(tas_smooth, tl / 1e6) / G

    status_t = status["timestamp"].astype(np.int64)
    phase = status["fmu_soaring_phase"].astype(int)
    effective = status["soaring_mode_effective"].astype(int)
    status_exit = status["soaring_exit_cause"].astype(int)
    v_ent_value, v_ent_source = param_audit(ulog, "FW_SOAR_V_ENT")
    windows = thermal_windows(control["timestamp"].astype(np.int64), control["soaring_mode"].astype(int))

    experimental: list[str] = []
    operational: list[str] = []
    if not windows:
        experimental.append("thermal_request_not_in_ulog")
    if len(windows) != len(planned):
        experimental.append(f"window_count_{len(windows)}_vs_{len(planned)}")
    applied = meta.get("params_applied") or {}
    check_at = int(windows[0][0]) if windows else t0
    for name in ("FW_SOAR_V_MARG", "FW_THERMAL_BANK", "FW_AIRSPD_STALL", "FW_SOAR_V_ENT"):
        if name == "FW_SOAR_V_ENT":
            reason = v_ent_experimental_reason(frozen, active_param(ulog, name, check_at))
            if reason:
                experimental.append(reason)
            continue
        want = applied.get(name, frozen.get("params", {}).get(name))
        got = active_param(ulog, name, check_at)
        if want is None or got is None or abs(float(got) - float(want)) > 0.05:
            experimental.append(f"{name.lower()}_{got}_expected_{want}")
    metrics_cfg = frozen.get("metrics") or {}
    gap_limits = {
        "local": float(metrics_cfg.get("max_gap_local_s", DEFAULT_MAX_GAP_LOCAL_S)),
        "global": float(metrics_cfg.get("max_gap_global_s", DEFAULT_MAX_GAP_GLOBAL_S)),
        "airspeed": float(metrics_cfg.get("max_gap_airspeed_s", DEFAULT_MAX_GAP_AIRSPEED_S)),
        "min_local_span_ratio": float(metrics_cfg.get("min_local_span_ratio", 0.85)),
    }
    loaded = meta.get("liftdrag_loaded_so") or []
    if list(loaded) != [LIFTDRAG_TREE_SO]:
        experimental.append("liftdrag_plugin_unverified")
    warnings = []
    status_max_age_us = int(STATUS_MAX_AGE_S * 1e6)

    columns_meta = {c["id"]: c for c in meta.get("columns") or []}
    born = []
    for row in planned:
        if row.get("kind") == "thermal" and as_float(row.get("birth_sim_s")) is not None:
            col = dict(columns_meta.get(row["label"], {}))
            birth = float(row["birth_sim_s"])
            col.update({"id": row["label"], "wi_m_s": float(row["wi_m_s"]),
                        "birth_sim_s": birth, "lifetime_s": life_s})
            retired = as_float(row.get("safety_exit_sim_s"))
            if retired is not None:
                col["lifetime_s"] = max(0.0, retired - birth)
            born.append(col)
    born.sort(key=lambda c: int(c.get("gz_id", 0)))

    r_min = float(meta.get("r_min_m"))
    r_cmd = float(meta.get("r_cmd_m"))
    window_rows = []
    trace_rows = []
    sim_of_sample = np.full(len(tl), np.nan)
    window_of_sample = np.full(len(tl), "", dtype=object)
    for k, plan_row in enumerate(planned[: len(windows)]):
        start_us, end_us = windows[k]
        sim_request = as_float(plan_row.get("sim_request_s"))
        offset_s = start_us / 1e6 - sim_request if sim_request is not None else None
        mask = (tl >= start_us) & (tl <= end_us)
        if offset_s is not None:
            sim_of_sample[mask] = tl[mask] / 1e6 - offset_s
        window_of_sample[mask] = plan_row["label"]
        admit_us = None
        for t_us in status_t[(status_t >= start_us) & (status_t <= end_us)]:
            ph, _ = value_at_fresh(status_t, phase, int(t_us), status_max_age_us)
            eff_mode, _ = value_at_fresh(status_t, effective, int(t_us), status_max_age_us)
            if ph is None or eff_mode is None:
                continue
            if int(eff_mode) == MODE_THERMAL and int(ph) in (PHASE_SEARCHING, PHASE_THERMAL):
                admit_us = int(t_us)
                break
        if admit_us is None:
            hits = np.flatnonzero(
                (status_t >= start_us)
                & (status_t <= end_us)
                & np.isin(phase, (PHASE_SEARCHING, PHASE_THERMAL))
                & (effective == MODE_THERMAL)
            )
            if len(hits):
                experimental.append(f"stale_admission_{plan_row.get('label')}")
        elif (admit_us - start_us) > int(STATUS_MAX_AGE_S * 1e6):
            warnings.append(f"{plan_row.get('label')}_admit_delay_large")
        r_applied, repo_us = first_reposition(command, start_us, end_us)
        r_cmd_w = as_float(plan_row.get("r_cmd_m"))
        if r_cmd_w is None:
            r_cmd_w = r_cmd
        if repo_us is None:
            tas_entry = None
        else:
            tas_entry = float(bounded_interp(np.array([repo_us]), tas_t, tas_raw)[0])
            if not math.isfinite(tas_entry):
                tas_entry = None
        r_min_entry = None if tas_entry is None else r_min_m(tas_entry, bank_deg)
        r_expected = None if r_min_entry is None else max(r_cmd_w, r_min_entry)
        exit_cause = as_float(plan_row.get("safety_exit_cause"))
        exit_us = None
        if admit_us is not None:
            ex = np.flatnonzero((status_t >= admit_us) & (status_t <= end_us) & (status_exit != 0))
            if len(ex):
                exit_us = int(status_t[int(ex[0])])
                exit_cause = exit_cause or float(status_exit[int(ex[0])])
        valid_w = str(plan_row.get("window_valid", "True")).lower() == "true" and not exit_cause
        base = {
            "label": plan_row["label"],
            "kind": plan_row["kind"],
            "wi_m_s": as_float(plan_row.get("wi_m_s")),
            "t_request_s": (start_us - t0) / 1e6,
            "admitted": admit_us is not None,
            "admit_delay_s": None if admit_us is None else (admit_us - start_us) / 1e6,
            "r_cmd_m": r_cmd_w,
            "r_min_cmd_m": r_min,
            "tas_entry_m_s": tas_entry,
            "r_min_entry_m": r_min_entry,
            "r_expected_m": r_expected,
            "r_applied_m": r_applied,
            "r_applied_minus_rmin_cmd": None if r_applied is None else r_applied - r_min,
            "r_applied_minus_rmin_entry": None if None in (r_applied, r_min_entry) else r_applied - r_min_entry,
            "r_applied_minus_expected": None if None in (r_applied, r_expected) else r_applied - r_expected,
            "v_min_tas_m_s": float(np.nanmin(tas[mask])) if np.any(mask) else None,
            "alt_gain_m": (
                None
                if not np.any(mask)
                else float(z[np.flatnonzero(mask)[-1]] - z[np.flatnonzero(mask)[0]])
            ),
            "alt_amplitude_m": float(np.nanmax(z[mask]) - np.nanmin(z[mask])) if np.any(mask) else None,
            "safety_exit_cause": None if not exit_cause else int(exit_cause),
            "safety_exit_after_admit_s": None if exit_us is None else (exit_us - admit_us) / 1e6,
            "window_valid": valid_w and admit_us is not None,
            "life_on_orbit_frac": None,
            "orbit_lost": False,
        }
        for token in check_window_coverage(
            tl, lat, lon, tas, glob_t, tas_t, start_us, end_us, str(plan_row.get("label")), gap_limits
        ):
            if token.startswith("coverage_"):
                experimental.append(token)

        window_rows.append((base, start_us, end_us, admit_us, offset_s, plan_row))

    operational.extend(assess_operational(planned, events, window_rows, event_names))

    def segment_row(base: dict, name: str, a_us: float, b_us: float) -> dict:
        idx = np.flatnonzero((tl >= a_us) & (tl < b_us))
        idx, turns = whole_turns(course, idx)
        w_allen = None
        if len(idx):
            values = [group_w(east[i], north[i], z[i], sim_of_sample[i], born, zi)[0] for i in idx]
            w_allen = float(np.mean(values))
        return {
            **{key: base[key] for key in ("label", "kind", "wi_m_s")},
            "segment": name,
            "t_start_s": (a_us - t0) / 1e6,
            "duration_s": None if len(idx) < 2 else (tl[idx[-1]] - tl[idx[0]]) / 1e6,
            "n_turns": turns,
            "e_dot_m_s": mean_or_none(e_dot[idx]) if turns >= 1.0 else None,
            "e_ref_m_s": None,
            "w_hat_m_s": None,
            "w_allen_m_s": w_allen,
            "w_hat_minus_allen": None,
            "w_hat_o0_m_s": None,
            "w_hat_o0_minus_allen": None,
            "mean_dist_center_m": None,
            "mean_alt_m": mean_or_none(z[idx]),
        }

    def whole_turn_mean(row: dict) -> float | None:
        return row["e_dot_m_s"] if row["n_turns"] >= 1.0 else None

    e0_values = {}
    segment_rows = []
    for base, start_us, end_us, admit_us, offset_s, _plan in window_rows:
        if base["kind"] != "orbit_zero" or admit_us is None or not base["window_valid"]:
            continue
        a = admit_us + settle_s * 1e6
        row = segment_row(base, "orbit_zero", a, min(end_us, a + orbit_s * 1e6))
        e0_values[base["label"]] = whole_turn_mean(row)
        segment_rows.append(row)
    e0_list = [v for v in e0_values.values() if v is not None]
    e0 = float(np.mean(e0_list)) if e0_list else None
    if e0 is None:
        warnings.append("orbit_zero_missing")

    capture_s = float(ref_cfg["capture_settle_s"])
    e_ref_of = {}
    column_rows = []
    for base, start_us, end_us, admit_us, offset_s, plan_row in window_rows:
        if base["kind"] != "thermal" or admit_us is None or not base["window_valid"]:
            continue
        birth_sim = as_float(plan_row.get("birth_sim_s"))
        if birth_sim is None or offset_s is None:
            continue
        tb = (birth_sim + offset_s) * 1e6
        td = tb + life_s * 1e6
        bounds = {
            "pre_birth": (max(admit_us + capture_s * 1e6, tb - baseline_s * 1e6), tb),
            "growing": (tb, tb + 0.25 * life_s * 1e6),
            "stable": (tb + 0.25 * life_s * 1e6, tb + 0.75 * life_s * 1e6),
            "fading": (tb + 0.75 * life_s * 1e6, td),
            "expired": (td + expiry_settle_s * 1e6, min(end_us, td + (expiry_settle_s + baseline_s) * 1e6)),
        }
        col = columns_meta.get(base["label"], {})
        r_orbit = base["r_applied_m"] or base["r_expected_m"]
        if col and r_orbit:
            tol = max(ORBIT_TOL_MIN_M, ORBIT_TOL_FRAC * r_orbit)
            life = np.flatnonzero((tl >= tb) & (tl < td))
            if len(life):
                d_life = np.hypot(east[life] - col["east_m"], north[life] - col["north_m"])
                on_frac = float(np.mean(np.abs(d_life - r_orbit) <= tol))
                base["life_on_orbit_frac"] = on_frac
                if on_frac < ORBIT_MIN_LIFE_FRAC:
                    base["window_valid"] = False
                    base["orbit_lost"] = True
                    operational.append(f"column_orbit_lost_{base['label']}")
                    continue
            for name, keep_end in (("pre_birth", True), ("expired", False)):
                a, b = bounds[name]
                idx = np.flatnonzero((tl >= a) & (tl < b))
                if not len(idx):
                    continue
                off = np.abs(np.hypot(east[idx] - col["east_m"], north[idx] - col["north_m"]) - r_orbit) > tol
                if not off.any():
                    continue
                if keep_end:
                    last_off = int(np.flatnonzero(off)[-1])
                    bounds[name] = (tl[idx[last_off + 1]] if last_off + 1 < len(idx) else b, b)
                else:
                    first_off = int(np.flatnonzero(off)[0])
                    bounds[name] = (a, tl[idx[first_off]])
        rows = {}
        for name in SEGMENTS:
            a, b = bounds[name]
            row = segment_row(base, name, a, b)
            idx = np.flatnonzero((tl >= a) & (tl < b))
            if len(idx) and col:
                row["mean_dist_center_m"] = float(np.mean(np.hypot(east[idx] - col["east_m"],
                                                                   north[idx] - col["north_m"])))
            rows[name] = row
        pre = whole_turn_mean(rows["pre_birth"])
        post = whole_turn_mean(rows["expired"])
        if pre is not None and post is not None:
            e_ref, ref_source = 0.5 * (pre + post), "both"
        elif pre is not None:
            e_ref, ref_source = pre, "pre"
        elif post is not None:
            e_ref, ref_source = post, "post"
        else:
            e_ref, ref_source = None, "none"
        e_ref_of[base["label"]] = e_ref
        for row in rows.values():
            e = row["e_dot_m_s"]
            wa = row["w_allen_m_s"]
            row["e_ref_m_s"] = e_ref
            if e is not None and e_ref is not None:
                row["w_hat_m_s"] = e - e_ref
                if wa is not None:
                    row["w_hat_minus_allen"] = row["w_hat_m_s"] - wa
            if e is not None and e0 is not None:
                row["w_hat_o0_m_s"] = e - e0
                if wa is not None:
                    row["w_hat_o0_minus_allen"] = row["w_hat_o0_m_s"] - wa
            segment_rows.append(row)
        column_rows.append({
            "label": base["label"],
            "e_ref_pre_m_s": pre,
            "e_ref_post_m_s": post,
            "e_ref_source": ref_source,
            "pre_on_orbit_s": (bounds["pre_birth"][1] - bounds["pre_birth"][0]) / 1e6,
            "post_on_orbit_s": (bounds["expired"][1] - bounds["expired"][0]) / 1e6,
            "e_ref_drift_m_s": None if (pre is None or post is None) else post - pre,
            "e0_minus_ref_m_s": None if (e0 is None or e_ref is None) else e0 - e_ref,
        })
        if e_ref is None:
            warnings.append(f"{base['label']}_reference_missing")

    period_s = 2.0 * math.pi * max(r_cmd, r_min) / max(float(meta.get("eas_m_s") or 1.0), 1.0)
    ref_of_sample = np.array([e_ref_of.get(label, None) if label else None for label in window_of_sample],
                             dtype=float)
    w_hat_t = moving_average(e_dot, max(1, int(round(period_s / dt_s)))) - ref_of_sample
    for i in np.flatnonzero(window_of_sample != "")[:: max(1, int(round(0.2 / dt_s)))]:
        w, active = group_w(east[i], north[i], z[i], sim_of_sample[i], born, zi)
        trace_rows.append({
            "t_s": (tl[i] - t0) / 1e6, "window": window_of_sample[i], "sim_t_s": sim_of_sample[i],
            "east_m": east[i], "north_m": north[i], "alt_m": z[i], "tas_m_s": tas[i],
            "e_dot_m_s": e_dot[i], "w_hat_turn_avg_m_s": w_hat_t[i],
            "w_allen_m_s": w, "active_column": active or "",
        })

    def write_rows(name: str, rows: list[dict]) -> None:
        with (out_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["label"])
            writer.writeheader()
            writer.writerows(rows)

    write_rows("allen_segments.csv", segment_rows)
    write_rows("allen_trace.csv", trace_rows)
    write_rows("radius_windows.csv", [w[0] for w in window_rows])
    write_rows("reference_columns.csv", column_rows)

    def fit(key: str) -> dict:
        pairs = []
        for r in segment_rows:
            if r["kind"] != "thermal" or r["segment"] not in FIELD_SEGMENTS:
                continue
            if (r.get("n_turns") or 0) < 1.0:
                continue
            if r["w_allen_m_s"] is None or r[key] is None:
                continue
            pairs.append((r["w_allen_m_s"], r[key]))
        out = {"n": len(pairs), "bias": None, "rmse": None, "slope": None, "intercept": None}
        if pairs:
            allen = np.array([a for a, _ in pairs])
            meas = np.array([m for _, m in pairs])
            out["bias"] = float(np.mean(meas - allen))
            out["rmse"] = float(np.sqrt(np.mean((meas - allen) ** 2)))
            if len(pairs) >= 3 and np.ptp(allen) > 1e-6:
                slope, intercept = np.polyfit(allen, meas, 1)
                out["slope"] = float(slope)
                out["intercept"] = float(intercept)
        return out

    def span(key: str, kind: str) -> tuple[float | None, float | None]:
        values = [w[0][key] for w in window_rows if w[0]["kind"] == kind and w[0][key] is not None]
        return (min(values), max(values)) if values else (None, None)

    local = fit("w_hat_m_s")
    global_o0 = fit("w_hat_o0_m_s")
    th_cmd = span("r_applied_minus_rmin_cmd", "thermal")
    th_entry = span("r_applied_minus_rmin_entry", "thermal")
    th_expected = span("r_applied_minus_expected", "thermal")
    o0_expected = span("r_applied_minus_expected", "orbit_zero")
    o0_r = span("r_applied_m", "orbit_zero")
    th_r = span("r_applied_m", "thermal")
    drifts = [c["e_ref_drift_m_s"] for c in column_rows if c["e_ref_drift_m_s"] is not None]
    o0_gaps = [c["e0_minus_ref_m_s"] for c in column_rows if c["e0_minus_ref_m_s"] is not None]
    e0_pre = e0_values.get("O0_PRE")
    e0_post = e0_values.get("O0_POST")
    thermal_windows_ = [w[0] for w in window_rows if w[0]["kind"] == "thermal"]
    row = {
        "id": meta.get("experiment_id", out_dir.name),
        "config": meta.get("config"),
        "tag": meta.get("tag"),
        "pilot_run": meta.get("pilot_run"),
        "repetition": meta.get("repetition"),
        "eas_m_s": meta.get("eas_m_s"),
        "bank_deg": meta.get("bank_deg"),
        "radius_factor": meta.get("radius_factor"),
        "v_guard_m_s": meta.get("v_guard_m_s"),
        "r_min_cmd_m": r_min,
        "r_cmd_m": r_cmd,
        "r_applied_thermal_min_m": th_r[0],
        "r_applied_thermal_max_m": th_r[1],
        "r_applied_orbit_zero_min_m": o0_r[0],
        "r_applied_orbit_zero_max_m": o0_r[1],
        "r_applied_minus_rmin_cmd_min": th_cmd[0],
        "r_applied_minus_rmin_cmd_max": th_cmd[1],
        "r_applied_minus_rmin_entry_min": th_entry[0],
        "r_applied_minus_rmin_entry_max": th_entry[1],
        "r_applied_minus_expected_min": th_expected[0],
        "r_applied_minus_expected_max": th_expected[1],
        "r_orbit_zero_minus_expected_min": o0_expected[0],
        "r_orbit_zero_minus_expected_max": o0_expected[1],
        "n_windows": len(windows),
        "n_admitted": sum(1 for w in window_rows if w[0]["admitted"]),
        "n_safety_exits": sum(1 for w in window_rows if w[0]["safety_exit_cause"]),
        "n_columns_planned": len(columns_meta),
        "n_columns_valid": sum(1 for w in thermal_windows_ if w["window_valid"]),
        "n_columns_with_reference": sum(1 for v in e_ref_of.values() if v is not None),
        "e_ref_drift_mean_m_s": float(np.mean(drifts)) if drifts else None,
        "e_ref_drift_max_abs_m_s": float(np.max(np.abs(drifts))) if drifts else None,
        "e0_pre_m_s": e0_pre,
        "e0_post_m_s": e0_post,
        "e0_drift_m_s": None if (e0_pre is None or e0_post is None) else e0_post - e0_pre,
        "e0_minus_ref_mean_m_s": float(np.mean(o0_gaps)) if o0_gaps else None,
        "n_field_segments": local["n"],
        "w_bias_m_s": local["bias"],
        "w_rmse_m_s": local["rmse"],
        "w_slope": local["slope"],
        "w_intercept_m_s": local["intercept"],
        "w_o0_bias_m_s": global_o0["bias"],
        "w_o0_rmse_m_s": global_o0["rmse"],
        "w_o0_slope": global_o0["slope"],
        "mission_continued": "mission_last_waypoint_reached" in event_names,
        "valid": not experimental,
        "success": not experimental and not operational,
        "exclusion": ";".join([*experimental, *operational]),
        "experimental_exclusion": ";".join(experimental),
        "operational_exclusion": ";".join(operational),
        "warnings": ";".join(warnings),
        "extract_policy": "protocol_v2" if strict else "legacy",
        "fw_soar_v_ent_ulog": v_ent_value,
        "fw_soar_v_ent_source": v_ent_source,
    }
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ulog", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Deprecated extraction (pre protocol_v2); default is protocol-aligned.",
    )
    parser.add_argument(
        "--metrics-name",
        default="metrics.csv",
        help="Output CSV name (use metrics_reanalysis.csv to keep legacy metrics.csv untouched).",
    )
    args = parser.parse_args()
    frozen = yaml.safe_load(args.frozen.read_text(encoding="utf-8"))
    row = extract(args.ulog, args.out_dir, frozen, strict=not args.legacy)
    path = args.out_dir / args.metrics_name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(
        f"wrote {path} valid={row['valid']} success={row.get('success')} "
        f"exclusion={row['exclusion'] or '-'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
