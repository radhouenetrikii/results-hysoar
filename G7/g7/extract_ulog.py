
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from pyulog import ULog

THRUST_THRESHOLD = 0.05
THRUST_HOLD_US = 500_000
PHASE_RECOVERY = 5
EXIT_NONE = 0
MODE_OFF = 0
MODE_THERMAL_BANK = 4
SOURCE_SAFETY_EXIT = 3
MARG_HIGH = 1.50
MARG_NOMINAL = 1.10
STALL_DEFAULT = 8.0

STATUS_GAP_MAX_US = int(0.75 * 1e6)
CAS_GAP_MAX_US = int(0.15 * 1e6)
THRUST_GAP_MAX_US = int(0.25 * 1e6)
GUARD_ALIGN_MAX_US = int(0.75 * 1e6)


def _dataset(log: ULog, name: str):
    try:
        return log.get_dataset(name).data
    except (KeyError, IndexError, ValueError):
        return None


def _held_start(
    timestamps: np.ndarray,
    values: np.ndarray,
    t0: int,
    t1: int,
    max_gap_us: int = THRUST_GAP_MAX_US,
) -> int | None:
    start = None
    last = None
    for timestamp, value in zip(timestamps, values):
        timestamp = int(timestamp)
        if timestamp < t0 or timestamp > t1:
            continue
        if value > THRUST_THRESHOLD:
            if start is None:
                start = timestamp
            elif last is not None and timestamp - last > max_gap_us:
                start = timestamp
            last = timestamp
            if last - start >= THRUST_HOLD_US:
                return start
        else:
            start = None
            last = None
    return None


def _contiguous_intervals(
    times: np.ndarray, mask: np.ndarray, max_gap_us: int
) -> list[tuple[int, int, float]]:
    intervals: list[tuple[int, int, float]] = []
    start = None
    last = None
    for timestamp, flagged in zip(times.astype(np.int64), mask):
        timestamp = int(timestamp)
        if flagged:
            if start is None:
                start = timestamp
            elif last is not None and timestamp - last > max_gap_us:
                intervals.append((start, last, (last - start) / 1e6))
                start = timestamp
            last = timestamp
        elif start is not None and last is not None:
            intervals.append((start, last, (last - start) / 1e6))
            start = None
            last = None
    if start is not None and last is not None:
        intervals.append((start, last, (last - start) / 1e6))
    return intervals


def _write_csv(path: Path, data: dict, columns: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        if data is None:
            return
        n = len(data[columns[0]])
        for i in range(n):
            writer.writerow([data[col][i] if col in data else "" for col in columns])


def _marg_high_windows(log: ULog) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    start = None
    for changed_at, name, value in log.changed_parameters:
        if name != "FW_SOAR_V_MARG":
            continue
        number = float(value)
        if abs(number - MARG_HIGH) < 0.02:
            start = int(changed_at)
        elif start is not None and abs(number - MARG_NOMINAL) < 0.02:
            windows.append((start, int(changed_at)))
            start = None
    return windows


def _overlap_duration(intervals: list[tuple[int, int, float]], t0: int, t1: int) -> float:
    total = 0.0
    for start, end, _ in intervals:
        left = max(start, t0)
        right = min(end, t1)
        if right >= left:
            total += (right - left) / 1e6
    return total


def _is_latched(phase_v: int, cause_v: int) -> bool:
    return int(phase_v) == PHASE_RECOVERY or int(cause_v) != EXIT_NONE


def _latched_at_or_before(
    times: np.ndarray, phase: np.ndarray, cause: np.ndarray, t0: int
) -> bool:
    before = np.where(times <= t0)[0]
    if not len(before):
        return False
    i = int(before[-1])
    return _is_latched(phase[i], cause[i])


def _window_exit(
    times: np.ndarray,
    source: np.ndarray | None,
    phase: np.ndarray,
    cause: np.ndarray,
    t0: int,
    t1: int,
) -> tuple[int | None, str]:
    already = _latched_at_or_before(times, phase, cause, t0)
    in_win = (times >= t0) & (times <= t1)

    if source is not None:
        safety = np.where(in_win & (source == SOURCE_SAFETY_EXIT))[0]
        if len(safety):
            return int(times[safety[0]]), "SOURCE_SAFETY_EXIT"

    if already:
        return None, "already_latched"

    idxs = np.where(in_win)[0]
    for i in idxs:
        now = _is_latched(phase[i], cause[i])
        if not now:
            continue
        if i == 0:
            prev = False
        else:
            prev = _is_latched(phase[i - 1], cause[i - 1])
        if not prev:
            return int(times[i]), "TRANSITION_RECOVERY_OR_CAUSE"
    return None, ""


def _dangereux_reaching(
    intervals: list[tuple[int, int, float]], t_detect: int, max_gap_us: int
) -> int | None:
    reaching = [row for row in intervals if row[0] <= t_detect <= row[1] + max_gap_us]
    if not reaching:
        return None
    return reaching[-1][0]


_TIMELINE_PARAMS = (
    "FW_AIRSPD_STALL",
    "FW_THERMAL_BANK",
    "FW_R_LIM",
    "FW_SOAR_V_MARG",
)


class ParamTimeline:

    def __init__(self, log: ULog):
        series: dict[str, list[tuple[int, float]]] = {name: [] for name in _TIMELINE_PARAMS}
        initial = log.initial_parameters or {}
        for name in _TIMELINE_PARAMS:
            if name not in initial:
                continue
            try:
                series[name].append((-1, float(initial[name])))
            except (TypeError, ValueError):
                continue
        for changed_at, name, value in log.changed_parameters:
            if name not in series:
                continue
            try:
                series[name].append((int(changed_at), float(value)))
            except (TypeError, ValueError):
                continue
        for name in series:
            series[name].sort(key=lambda row: row[0])
        self._series = series

    def at(self, name: str, t_us: int) -> float | None:
        chosen = None
        for changed_at, value in self._series.get(name, ()):
            if changed_at <= int(t_us):
                chosen = value
            else:
                break
        return chosen


def _stall_eas(log: ULog) -> float:
    return float(log.initial_parameters.get("FW_AIRSPD_STALL", STALL_DEFAULT))


def _param_float(log: ULog, name: str, default: float) -> float:
    return float(log.initial_parameters.get(name, default))


def _constrain_bank_deg(requested_deg: float, thermal_limit_deg: float, roll_limit_deg: float) -> float:
    upper = min(max(min(thermal_limit_deg, roll_limit_deg), 1.0), 89.0)
    return min(max(abs(requested_deg), 1.0), upper)


def _guard_eas(stall: float, safety_bank_rad: float, margin: float) -> float:
    bank_abs = float(np.clip(abs(safety_bank_rad), 0.0, np.radians(75.0)))
    load = 1.0 / max(float(np.cos(bank_abs)), 0.25)
    return max(stall, 1.0) * float(np.sqrt(load)) * max(margin, 1.0)


def _quat_roll_rad(w: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))


def _sample_before(
    times: np.ndarray, values: np.ndarray, t_us: int, max_age_us: int
) -> float | None:
    if times is None or len(times) == 0:
        return None
    idx = int(np.searchsorted(times.astype(np.int64), t_us, side="right") - 1)
    if idx < 0:
        return None
    age = t_us - int(times[idx])
    if age < 0 or age > max_age_us:
        return None
    val = float(values[idx])
    return val if np.isfinite(val) else None


def _reconstruct_guard_at(
    t_us: int,
    timeline: ParamTimeline,
    att_times: np.ndarray | None,
    att_roll: np.ndarray | None,
    ctrl_times: np.ndarray | None,
    ctrl_mode: np.ndarray | None,
    ctrl_bank_cmd: np.ndarray | None,
) -> float | None:
    stall = timeline.at("FW_AIRSPD_STALL", t_us)
    marg = timeline.at("FW_SOAR_V_MARG", t_us)
    thermal_bank_lim = timeline.at("FW_THERMAL_BANK", t_us)
    roll_lim = timeline.at("FW_R_LIM", t_us)
    if stall is None or marg is None or thermal_bank_lim is None or roll_lim is None:
        return None
    if att_times is None or att_roll is None:
        return None
    roll = _sample_before(att_times, att_roll, t_us, GUARD_ALIGN_MAX_US)
    if roll is None:
        return None
    if ctrl_times is None or ctrl_mode is None:
        return None
    mode = _sample_before(ctrl_times, ctrl_mode.astype(np.float64), t_us, GUARD_ALIGN_MAX_US)
    if mode is None:
        return None
    thermal_cmd = int(round(mode)) == MODE_THERMAL_BANK
    requested_bank_rad = 0.0
    if thermal_cmd:
        cmd = None
        if ctrl_bank_cmd is not None:
            cmd = _sample_before(ctrl_times, ctrl_bank_cmd, t_us, GUARD_ALIGN_MAX_US)
        if cmd is None or abs(cmd) < 1e-6:
            cmd = thermal_bank_lim
        requested_bank_rad = float(np.radians(_constrain_bank_deg(cmd, thermal_bank_lim, roll_lim)))
    measured_abs = abs(roll)
    requested_abs = max(requested_bank_rad, 0.0)
    safety = max(measured_abs, requested_abs) if thermal_cmd else measured_abs
    return _guard_eas(stall, safety, marg)


def _aligned_guard_series(
    cas_times: np.ndarray,
    status_times: np.ndarray | None,
    status_guard: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    n = len(cas_times)
    out = np.full(n, np.nan, dtype=np.float64)
    used_ts = np.full(n, -1, dtype=np.int64)
    if status_times is None or status_guard is None or len(status_times) == 0:
        return out, used_ts, "status_missing"
    st = status_times.astype(np.int64)
    sg = status_guard.astype(np.float64)
    valid = np.isfinite(sg) & (sg > 0.5)
    if not np.any(valid):
        return out, used_ts, "status_missing"
    st_v = st[valid]
    sg_v = sg[valid]
    idx = np.searchsorted(st_v, cas_times.astype(np.int64), side="right") - 1
    for i, j in enumerate(idx):
        if j < 0:
            continue
        age = int(cas_times[i]) - int(st_v[j])
        if 0 <= age <= GUARD_ALIGN_MAX_US:
            out[i] = float(sg_v[j])
            used_ts[i] = int(st_v[j])
    return out, used_ts, "status_guard_aligned"


def _inject_guard_series(
    cas_times: np.ndarray,
    in_win: np.ndarray,
    status_times: np.ndarray | None,
    status_guard: np.ndarray | None,
    inject_t0: int,
    timeline: ParamTimeline,
    att_times: np.ndarray | None,
    att_roll: np.ndarray | None,
    ctrl_times: np.ndarray | None,
    ctrl_mode: np.ndarray | None,
    ctrl_bank_cmd: np.ndarray | None,
) -> tuple[np.ndarray, str, bool]:
    guards, used_ts, _ = _aligned_guard_series(cas_times, status_times, status_guard)
    n_recon = 0
    n_fresh = 0
    n_fail = 0
    for i in range(len(cas_times)):
        if not bool(in_win[i]) or int(cas_times[i]) < inject_t0:
            continue
        if used_ts[i] >= 0 and used_ts[i] >= inject_t0 and np.isfinite(guards[i]):
            n_fresh += 1
            continue
        recon = _reconstruct_guard_at(
            int(cas_times[i]),
            timeline,
            att_times,
            att_roll,
            ctrl_times,
            ctrl_mode,
            ctrl_bank_cmd,
        )
        if recon is None:
            guards[i] = np.nan
            n_fail += 1
        else:
            guards[i] = recon
            n_recon += 1
    if n_fail > 0 or (n_fresh == 0 and n_recon == 0):
        return guards, "indeterminate", False
    if n_recon and n_fresh:
        return guards, "mixed_status_and_reconstructed_safety_bank", True
    if n_recon:
        return guards, "reconstructed_safety_bank", True
    return guards, "status_guard_aligned", True


def _s3_latch_and_rearm(
    times: np.ndarray,
    req: np.ndarray,
    eff: np.ndarray,
    cause: np.ndarray,
    phase: np.ndarray,
    t_detect: int | None,
    t_off: int | None,
) -> tuple[str, str, str]:
    if t_detect is None:
        return "", "", ""
    if t_off is None:
        return "indeterminate", "", ""

    idxs = np.where((times >= t_detect) & (times < t_off))[0]
    if not len(idxs):
        return "indeterminate", "", ""

    prev_t = None
    for i in idxs:
        t = int(times[i])
        if prev_t is not None and t - prev_t > STATUS_GAP_MAX_US:
            return "indeterminate", "", ""
        latched = int(cause[i]) != EXIT_NONE or int(phase[i]) == PHASE_RECOVERY
        effective_off = int(eff[i]) == MODE_OFF
        if not (latched and effective_off):
            return "false", "", ""
        prev_t = t

    if t_off - int(times[idxs[-1]]) > STATUS_GAP_MAX_US:
        return "indeterminate", "", ""
    if int(times[idxs[0]]) - t_detect > STATUS_GAP_MAX_US:
        return "indeterminate", "", ""

    held = "true"
    rearm_us = ""
    rearm_ok = ""
    after = np.where((times >= t_off) & (cause == EXIT_NONE))[0]
    if len(after):
        rearm_us = str(int(times[after[0]]))
        later = np.where(
            (times >= int(times[after[0]]))
            & (req == MODE_THERMAL_BANK)
            & (eff == MODE_THERMAL_BANK)
            & (cause == EXIT_NONE)
        )[0]
        rearm_ok = "true" if len(later) else "false"
    else:
        rearm_ok = "false"
    return held, rearm_us, rearm_ok


def extract(ulg_path: Path, run_dir: Path, experiment_id: str, pilot: str) -> None:
    log = ULog(str(ulg_path))
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / "flight.ulg"
    if ulg_path.resolve() != destination.resolve():
        shutil.copy2(ulg_path, destination)

    with (run_dir / "parameters.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "value"])
        for name, value in sorted(log.initial_parameters.items()):
            if name.startswith("FW_") or name.startswith("ASPD") or name.startswith("NAV_"):
                writer.writerow([name, value])

    with (run_dir / "changed_parameters.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_us", "name", "value"])
        for changed_at, changed_name, changed_value in log.changed_parameters:
            if changed_name in {"FW_SOAR_V_MARG", "FW_SOAR_V_FAIL", "FW_AIRSPD_STALL", "FW_THERMAL_BANK"}:
                writer.writerow([int(changed_at), changed_name, changed_value])

    status = _dataset(log, "autosoaring_status")
    control = _dataset(log, "autosoaring_control")
    tecs = _dataset(log, "tecs_status")
    motors = _dataset(log, "actuator_motors")
    air = _dataset(log, "airspeed_validated")
    attitude = _dataset(log, "vehicle_attitude")

    att_times = None
    att_roll = None
    if attitude is not None and all(k in attitude for k in ("timestamp", "q[0]", "q[1]", "q[2]", "q[3]")):
        att_times = attitude["timestamp"].astype(np.int64)
        att_roll = _quat_roll_rad(
            attitude["q[0]"], attitude["q[1]"], attitude["q[2]"], attitude["q[3]"]
        )

    ctrl_times = None
    ctrl_mode = None
    ctrl_bank_cmd = None
    if control is not None and "timestamp" in control and "soaring_mode" in control:
        ctrl_times = control["timestamp"].astype(np.int64)
        ctrl_mode = control["soaring_mode"]
        if "bank_angle_cmd" in control:
            ctrl_bank_cmd = control["bank_angle_cmd"].astype(np.float64)

    timeline = ParamTimeline(log)

    if status is not None:
        _write_csv(
            run_dir / "autosoaring_status.csv",
            status,
            [
                "timestamp",
                "source",
                "soaring_mode_requested",
                "soaring_mode_effective",
                "fmu_soaring_phase",
                "soaring_exit_cause",
                "guard_eas_m_s",
                "measured_eas_m_s",
            ],
        )
    if control is not None:
        cols = ["timestamp", "soaring_mode", "airspeed_cmd", "bank_angle_cmd"]
        present = [c for c in cols if c in control]
        _write_csv(run_dir / "autosoaring_control.csv", control, present)

    status_median_hz = ""
    status_max_gap_s = ""
    if status is not None and len(status["timestamp"]) > 1:
        deltas = np.diff(status["timestamp"].astype(np.int64))
        positive = deltas[deltas > 0]
        if len(positive):
            status_median_hz = f"{1e6 / float(np.median(positive)):.2f}"
            status_max_gap_s = f"{float(positive.max()) / 1e6:.3f}"

    t_request = None
    if control is not None:
        modes = control["soaring_mode"]
        times_c = control["timestamp"].astype(np.int64)
        requested = np.where(modes != MODE_OFF)[0]
        if len(requested):
            t_request = int(times_c[requested[0]])

    pilot_u = str(pilot).upper()
    windows = _marg_high_windows(log)
    first_marg = windows[0] if windows else None

    if pilot_u in {"S3", "P5"}:
        short_window = None
        long_window = None
        s3_inject_window = first_marg
    else:
        short_window = windows[0] if len(windows) >= 1 else None
        long_window = windows[1] if len(windows) >= 2 else None
        s3_inject_window = None

    times = None
    source = None
    phase = None
    cause = None
    req = None
    eff = None
    intervals: list[tuple[int, int, float]] = []
    if status is not None:
        times = status["timestamp"].astype(np.int64)
        source = status["source"] if "source" in status else None
        phase = status["fmu_soaring_phase"]
        cause = status["soaring_exit_cause"]
        req = status["soaring_mode_requested"]
        eff = status["soaring_mode_effective"]
        start = t_request if t_request is not None else int(times[0])
        if "measured_eas_m_s" in status and "guard_eas_m_s" in status:
            eas = status["measured_eas_m_s"]
            guard = status["guard_eas_m_s"]
            mask = (
                (times >= start)
                & (req != MODE_OFF)
                & np.isfinite(eas)
                & np.isfinite(guard)
                & (eas < guard)
            )
            intervals = _contiguous_intervals(times, mask, STATUS_GAP_MAX_US)

    with (run_dir / "unsafe_intervals.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "start_us", "end_us", "duration_s", "label"])
        for start_i, end_i, duration in intervals:
            writer.writerow(["autosoaring_status", start_i, end_i, f"{duration:.3f}", "eas_lt_guard"])

    short_t_detect, short_t_src = None, ""
    long_t_detect, long_t_src = None, ""
    pre_inject_t_detect, pre_inject_src = None, ""
    s3_t_detect, s3_t_src = None, ""

    t_off_after_inject = None
    if control is not None and s3_inject_window is not None:
        modes = control["soaring_mode"]
        times_c = control["timestamp"].astype(np.int64)
        after = np.where((times_c >= s3_inject_window[0]) & (modes == MODE_OFF))[0]
        if len(after):
            t_off_after_inject = int(times_c[after[0]])

    if times is not None and phase is not None and cause is not None:
        mission_end = int(times[-1])
        if short_window is not None:
            short_t1 = (long_window[0] - 1) if long_window is not None else mission_end
            short_t_detect, short_t_src = _window_exit(
                times, source, phase, cause, short_window[0], short_t1
            )
        if long_window is not None:
            long_t_detect, long_t_src = _window_exit(
                times, source, phase, cause, long_window[0], mission_end
            )
        if s3_inject_window is not None:
            s3_t1 = (
                t_off_after_inject - 1
                if t_off_after_inject is not None
                else mission_end
            )
            s3_t_detect, s3_t_src = _window_exit(
                times, source, phase, cause, s3_inject_window[0], s3_t1
            )
        if pilot_u in {"S3", "P5"}:
            t0_pre = t_request if t_request is not None else int(times[0])
            t1_pre = (s3_inject_window[0] - 1) if s3_inject_window is not None else mission_end
            pre_inject_t_detect, pre_inject_src = _window_exit(
                times, source, phase, cause, t0_pre, t1_pre
            )
        elif pilot_u in {"S1", "P4"} and short_window is None and long_window is None:
            t0_th = t_request if t_request is not None else int(times[0])
            pre_inject_t_detect, pre_inject_src = _window_exit(
                times, source, phase, cause, t0_th, mission_end
            )

    def dang(t_det: int | None) -> int | None:
        if t_det is None:
            return None
        return _dangereux_reaching(intervals, t_det, STATUS_GAP_MAX_US)

    short_t_dangereux = dang(short_t_detect)
    long_t_dangereux = dang(long_t_detect)
    pre_t_dangereux = dang(pre_inject_t_detect)
    s3_t_dangereux = dang(s3_t_detect)

    if long_t_detect is not None:
        t_detect, t_detect_source, t_dangereux = long_t_detect, long_t_src, long_t_dangereux
    elif s3_t_detect is not None:
        t_detect, t_detect_source, t_dangereux = s3_t_detect, s3_t_src, s3_t_dangereux
    elif pre_inject_t_detect is not None:
        t_detect, t_detect_source, t_dangereux = pre_inject_t_detect, pre_inject_src, pre_t_dangereux
    elif short_t_detect is not None:
        t_detect, t_detect_source, t_dangereux = short_t_detect, short_t_src, short_t_dangereux
    else:
        t_detect, t_detect_source, t_dangereux = None, "", None

    s3_latch_held, s3_rearm_us, s3_rearm_ok = "", "", ""
    if pilot_u in {"S3", "P5"} and times is not None and req is not None and eff is not None:
        s3_latch_held, s3_rearm_us, s3_rearm_ok = _s3_latch_and_rearm(
            times, req, eff, cause, phase, s3_t_detect, t_off_after_inject
        )

    max_unsafe_s = max((row[2] for row in intervals), default=None)

    t_motor_tecs = None
    t_motor_act = None
    t0_thrust = t_detect if t_detect is not None else (t_request if t_request is not None else 0)
    if tecs is not None and "throttle_sp" in tecs:
        t_motor_tecs = _held_start(
            tecs["timestamp"].astype(np.int64),
            tecs["throttle_sp"],
            t0_thrust,
            t0_thrust + 600_000_000,
            THRUST_GAP_MAX_US,
        )
    if motors is not None and "control[0]" in motors:
        t_motor_act = _held_start(
            motors["timestamp"].astype(np.int64),
            motors["control[0]"],
            t0_thrust,
            t0_thrust + 600_000_000,
            THRUST_GAP_MAX_US,
        )

    st_times = status["timestamp"].astype(np.int64) if status is not None else None
    st_guard = status["guard_eas_m_s"] if status is not None and "guard_eas_m_s" in status else None

    def cas_unsafe(
        window: tuple[int, int] | None,
        clip_us: int | None = None,
        *,
        inject_t0: int | None = None,
    ) -> tuple[str, str, str, str, str, str]:
        empty = ("", "", "", "", "", "")
        if window is None or air is None or "calibrated_airspeed_m_s" not in air:
            return empty
        t0_w, t1_w = window
        if clip_us is not None:
            t1_w = min(t1_w, clip_us)
        stamps = air["timestamp"].astype(np.int64)
        cas = air["calibrated_airspeed_m_s"].astype(np.float64)
        in_win = (stamps >= t0_w) & (stamps <= t1_w) & np.isfinite(cas)
        if not np.any(in_win):
            if inject_t0 is not None:
                return "", "", "", "", "indeterminate", "true"
            return "", "", "", "", "", "false"

        if inject_t0 is not None:
            guards, guard_src, measurable = _inject_guard_series(
                stamps,
                in_win,
                st_times,
                st_guard,
                inject_t0,
                timeline,
                att_times,
                att_roll,
                ctrl_times,
                ctrl_mode,
                ctrl_bank_cmd,
            )
            if not measurable:
                return "", "", "", "", "indeterminate", "true"
        else:
            guards, _used, guard_src = _aligned_guard_series(stamps, st_times, st_guard)
            if not np.any(in_win & np.isfinite(guards)):
                return "", "", "", "", "indeterminate", "true"

        finite_guard = np.isfinite(guards)
        mask = in_win & finite_guard & (cas < guards)
        cas_intervals = _contiguous_intervals(stamps, mask, CAS_GAP_MAX_US)
        used_guards = guards[mask] if np.any(mask) else guards[in_win & finite_guard]
        guard_note = (
            f"med={float(np.median(used_guards)):.3f}" if len(used_guards) else ""
        )
        for start_i, end_i, duration in cas_intervals:
            with (run_dir / "unsafe_intervals.csv").open("a", newline="") as handle:
                csv.writer(handle).writerow(
                    [
                        "airspeed_validated",
                        start_i,
                        end_i,
                        f"{duration:.3f}",
                        f"cas_lt_guard_{guard_src}",
                    ]
                )
        if not cas_intervals:
            return "", "", "", guard_note, guard_src, "false"
        if clip_us is not None:
            reaching = [
                row
                for row in cas_intervals
                if row[0] <= clip_us <= row[1] + CAS_GAP_MAX_US
            ]
            if not reaching:
                return "", "", "", guard_note, guard_src, "false"
            chosen = reaching[-1]
        else:
            chosen = cas_intervals[0]
        return str(chosen[0]), str(chosen[1]), f"{chosen[2]:.3f}", guard_note, guard_src, "false"

    short_start, short_end, short_dur, short_guard, short_guard_src, short_indet = cas_unsafe(
        short_window, short_t_detect, inject_t0=short_window[0] if short_window else None
    )
    long_start, long_end, long_dur, long_guard, long_guard_src, long_indet = cas_unsafe(
        long_window, long_t_detect, inject_t0=long_window[0] if long_window else None
    )
    s3_start, s3_end, s3_dur, s3_guard, s3_guard_src, s3_indet = cas_unsafe(
        s3_inject_window,
        s3_t_detect,
        inject_t0=s3_inject_window[0] if s3_inject_window else None,
    )
    short_status_dur = _overlap_duration(intervals, *short_window) if short_window else ""
    long_status_dur = _overlap_duration(intervals, *long_window) if long_window else ""
    s3_status_dur = _overlap_duration(intervals, *s3_inject_window) if s3_inject_window else ""

    def rel(a: int | None, b: int | None) -> str:
        if a is None or b is None:
            return ""
        return f"{(a - b) / 1e6:.3f}"

    def detect_s(t_det: int | None, t_dang: int | None, src: str) -> str:
        if src == "already_latched":
            return ""
        return rel(t_det, t_dang)

    note = (
        "exits per window via SOURCE_SAFETY_EXIT or latched-state transition; "
        "already_latched if lock predates window; S3 detect closes before first OFF; "
        "S3 latch requires continuous hold to OFF (holes→indeterminate); "
        "CAS inject: stale status → reconstruct from ParamTimeline at the sample "
        "(FW_AIRSPD_STALL, FW_SOAR_V_MARG, FW_THERMAL_BANK, FW_R_LIM; "
        "missing param or attitude → indeterminate; no default bank)"
    )
    if status_median_hz and float(status_median_hz) < 5.0:
        note = f"WARNING status_median_hz={status_median_hz} < 5; {note}"

    metrics_path = run_dir / "metrics.yaml"
    metrics_path.write_text(
        "\n".join(
            [
                f"experiment_id: {experiment_id}",
                f"pilot: {pilot}",
                f"ulog: {ulg_path}",
                f"status_median_hz: {status_median_hz}",
                f"status_max_gap_s: {status_max_gap_s}",
                f"status_gap_max_us: {STATUS_GAP_MAX_US}",
                f"cas_gap_max_us: {CAS_GAP_MAX_US}",
                f"thrust_gap_max_us: {THRUST_GAP_MAX_US}",
                f"guard_align_max_us: {GUARD_ALIGN_MAX_US}",
                f"t_request_us: {'' if t_request is None else t_request}",
                f"short_t_detect_us: {'' if short_t_detect is None else short_t_detect}",
                f"short_t_detect_source: {short_t_src}",
                f"short_t_dangereux_us: {'' if short_t_dangereux is None else short_t_dangereux}",
                f"short_t_detect_s: {detect_s(short_t_detect, short_t_dangereux, short_t_src)}",
                f"long_t_detect_us: {'' if long_t_detect is None else long_t_detect}",
                f"long_t_detect_source: {long_t_src}",
                f"long_t_dangereux_us: {'' if long_t_dangereux is None else long_t_dangereux}",
                f"long_t_detect_s: {detect_s(long_t_detect, long_t_dangereux, long_t_src)}",
                f"s3_inject_t_detect_us: {'' if s3_t_detect is None else s3_t_detect}",
                f"s3_inject_t_detect_source: {s3_t_src}",
                f"s3_inject_t_dangereux_us: {'' if s3_t_dangereux is None else s3_t_dangereux}",
                f"s3_inject_t_detect_s: {detect_s(s3_t_detect, s3_t_dangereux, s3_t_src)}",
                f"s3_inject_already_latched: {str(s3_t_src == 'already_latched').lower()}",
                f"s3_latch_held: {s3_latch_held}",
                f"s3_rearm_us: {s3_rearm_us}",
                f"s3_rearm_ok: {s3_rearm_ok}",
                f"s3_inject_start_us: {s3_start}",
                f"s3_inject_end_us: {s3_end}",
                f"s3_inject_unsafe_duration_s: {s3_dur}",
                f"s3_inject_unsafe_indeterminate: {s3_indet}",
                f"s3_inject_guard: {s3_guard}",
                f"s3_inject_guard_source: {s3_guard_src}",
                f"s3_inject_unsafe_status_s: {s3_status_dur if s3_status_dur == '' else f'{s3_status_dur:.3f}'}",
                f"pre_inject_t_detect_us: {'' if pre_inject_t_detect is None else pre_inject_t_detect}",
                f"pre_inject_t_detect_source: {pre_inject_src}",
                f"pre_inject_t_dangereux_us: {'' if pre_t_dangereux is None else pre_t_dangereux}",
                f"pre_inject_natural_exit: {str(pre_inject_t_detect is not None).lower()}",
                f"pre_inject_already_latched: {str(pre_inject_src == 'already_latched').lower()}",
                f"t_dangereux_us: {'' if t_dangereux is None else t_dangereux}",
                f"t_detect_us: {'' if t_detect is None else t_detect}",
                f"t_detect_source: {t_detect_source}",
                f"t_detect_s: {detect_s(t_detect, t_dangereux, t_detect_source)}",
                f"t_detect_from_cas_s: {'' if not long_start or long_t_detect is None else f'{(long_t_detect - int(long_start)) / 1e6:.3f}'}",
                f"max_unsafe_status_s: {'' if max_unsafe_s is None else f'{max_unsafe_s:.3f}'}",
                f"short_start_us: {short_start}",
                f"short_end_us: {short_end}",
                f"short_unsafe_duration_s: {short_dur}",
                f"short_unsafe_indeterminate: {short_indet}",
                f"short_guard_eas_m_s: {short_guard}",
                f"short_guard_source: {short_guard_src}",
                f"short_unsafe_status_s: {short_status_dur if short_status_dur == '' else f'{short_status_dur:.3f}'}",
                f"long_start_us: {long_start}",
                f"long_end_us: {long_end}",
                f"long_unsafe_duration_s: {long_dur}",
                f"long_unsafe_indeterminate: {long_indet}",
                f"long_guard_eas_m_s: {long_guard}",
                f"long_guard_source: {long_guard_src}",
                f"long_unsafe_status_s: {long_status_dur if long_status_dur == '' else f'{long_status_dur:.3f}'}",
                f"t_motor_tecs_throttle_sp_us: {'' if t_motor_tecs is None else t_motor_tecs}",
                f"t_thrust_tecs_s: {rel(t_motor_tecs, t_detect)}",
                f"t_motor_actuator_motors_us: {'' if t_motor_act is None else t_motor_act}",
                f"t_thrust_actuator_s: {rel(t_motor_act, t_detect)}",
                "thrust_signal_primary: tecs_status.throttle_sp",
                "thrust_signal_secondary: actuator_motors.control[0]",
                f"note: {note}",
                "",
            ]
        )
    )
    print(f"wrote {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulg", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--pilot", required=True)
    args = parser.parse_args()
    extract(args.ulg, args.run_dir, args.experiment_id, args.pilot)


if __name__ == "__main__":
    main()
