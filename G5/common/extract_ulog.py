
from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import numpy as np
from pyulog import ULog

NAV_AUTO_MISSION = 3
NAV_OFFBOARD = 14
SOURCE_WATCHDOG = 1
GLIDE_MODE = 1
SOARING_EXIT_NONE = 0
THRUST_THRESHOLD = 0.05
THRUST_HOLD_US = 500_000
THRUST_MAX_GAP_US = 250_000
WINDOW_US = 60_000_000
PREFAULT_CHECK_US = 5_000_000
PREFAULT_MAX_GAP_US = 1_500_000
PREFAULT_MAX_AGE_US = 1_500_000
PREFAULT_MIN_SAMPLES = 3
OBS_MAX_GAP_US = 2_000_000
OBS_MAX_AGE_US = 2_000_000
OBS_MIN_SAMPLES = 20
PUB_SILENCE_MIN_US = 1_500_000
PUB_PERIOD_SLACK_US = 300_000
SILENCE_DURATION_SLACK_US = PUB_PERIOD_SLACK_US
SILENCE_ALIGN_SLACK_US = 1_500_000
SILENCE_START_SLACK_US = SILENCE_ALIGN_SLACK_US
SILENCE_END_SLACK_US = SILENCE_DURATION_SLACK_US
HYSOAR_WATCHDOG_US = 2_000_000
COM_OF_LOSS_US = 1_000_000
F3_TRANSIT_SLACK_US = 500_000
F2_EXPECTED_CYCLES = 6
FAULT_ALT_MIN_M = 400.0
FAULT_ALT_MAX_M = 520.0
PATH_REACHED_EVENTS = (
    "mission_last_waypoint_reached",
    "global_mission_finished",
)
ABANDON_EVENTS = ("offboard_mission_abandoned",)
EXPERIMENT_END_EVENTS = PATH_REACHED_EVENTS + ABANDON_EVENTS + (
    "observation_done",
)


def _quat_to_euler(w, x, y, z):
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def _at(timestamps: np.ndarray, values: np.ndarray, target: int):
    index = int(np.argmin(np.abs(timestamps.astype(np.int64) - target)))
    return values[index]


def _try_dataset(log: ULog, name: str):
    try:
        return log.get_dataset(name).data
    except (KeyError, IndexError, ValueError):
        return None


def _write_aborted_extract(run_dir: Path, experiment_id: str, reason: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "extract_aborted.txt").write_text(f"{reason}\n", encoding="utf-8")
    (run_dir / "metadata.yaml").write_text(
        f"experiment_id: {experiment_id}\nstatus: aborted\nreason: {reason!r}\n",
        encoding="utf-8",
    )
    print(f"extract skipped: {reason}")


def _companion_events(path: Path) -> list[tuple[int, str, str]]:
    rows: list[tuple[int, str, str]] = []
    if not path.exists():
        return rows
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                timestamp = int(round(float(row["t_s"]) * 1_000_000))
            except (KeyError, TypeError, ValueError):
                continue
            rows.append((timestamp, row.get("event", ""), row.get("detail", "")))
    return rows


def _first_event(events: list[tuple[int, str, str]], name: str) -> int | None:
    for timestamp, event, _ in events:
        if event == name:
            return timestamp
    return None


def _all_events(events: list[tuple[int, str, str]], name: str) -> list[int]:
    return [timestamp for timestamp, event, _ in events if event == name]


def _silence_intervals(events: list[tuple[int, str, str]], fault: str) -> list[tuple[int, int | None]]:
    intervals: list[tuple[int, int | None]] = []
    if fault == "F3":
        killed = _first_event(events, "killed")
        if killed is not None:
            intervals.append((killed, None))
        return intervals
    open_silent: int | None = None
    for timestamp, event, _ in events:
        if event == "silent":
            if open_silent is None:
                open_silent = timestamp
        elif event == "restored" and open_silent is not None:
            intervals.append((open_silent, timestamp))
            open_silent = None
        elif event == "fault_pattern_end" and open_silent is not None:
            intervals.append((open_silent, timestamp))
            open_silent = None
    if open_silent is not None:
        intervals.append((open_silent, None))
    return intervals


def _series_coverage(
    timestamps: np.ndarray,
    t0: int,
    t1: int,
    *,
    max_gap_us: int,
    max_age_at_end_us: int,
    min_samples: int,
) -> tuple[bool, str]:
    if t1 <= t0:
        return False, "empty_window"
    ts = np.asarray(timestamps, dtype=np.int64)
    win = ts[(ts >= t0) & (ts < t1)]
    if len(win) < min_samples:
        return False, f"too_few_samples n={len(win)} need>={min_samples}"
    if int(win[0]) - t0 > max_gap_us:
        return False, f"late_first_sample delay_us={int(win[0]) - t0}"
    if t1 - int(win[-1]) > max_age_at_end_us:
        return False, f"stale_last_sample age_us={t1 - int(win[-1])}"
    gaps = np.diff(win)
    if len(gaps) and int(np.max(gaps)) > max_gap_us:
        return False, f"max_gap_us={int(np.max(gaps))}"
    return True, f"n={len(win)} max_gap_us={0 if len(gaps) == 0 else int(np.max(gaps))}"


def _held_start(
    timestamps: np.ndarray,
    values: np.ndarray,
    t0: int,
    t1: int,
    *,
    max_gap_us: int = THRUST_MAX_GAP_US,
) -> int | None:
    start = None
    last_t = None
    for timestamp, value in zip(timestamps.astype(np.int64), values):
        timestamp = int(timestamp)
        if timestamp < t0 or timestamp > t1:
            continue
        if last_t is not None and timestamp - last_t > max_gap_us:
            start = None
        last_t = timestamp
        if value > THRUST_THRESHOLD:
            if start is None:
                start = timestamp
            if timestamp - start >= THRUST_HOLD_US:
                return start
        else:
            start = None
    return None


def _publication_silences(
    timestamps: np.ndarray,
    *,
    log_end_us: int | None = None,
    min_gap_us: int = PUB_SILENCE_MIN_US,
) -> list[tuple[int, int, bool]]:
    ts = np.asarray(timestamps, dtype=np.int64)
    if len(ts) == 0:
        return []
    silences: list[tuple[int, int, bool]] = []
    for i in range(len(ts) - 1):
        if int(ts[i + 1] - ts[i]) >= min_gap_us:
            silences.append((int(ts[i]), int(ts[i + 1]), False))
    last = int(ts[-1])
    if log_end_us is not None and int(log_end_us) - last >= min_gap_us:
        silences.append((last, int(log_end_us), True))
    return silences


def _protection_delay_us(architecture: str) -> int:
    if architecture == "hysoar":
        return HYSOAR_WATCHDOG_US
    return COM_OF_LOSS_US


def _match_silence_to_gap(
    requested: tuple[int, int | None],
    silences: list[tuple[int, int, bool]],
    *,
    used: set[int],
    require_resume: bool,
    min_duration_us: int,
    align_slack_us: int = SILENCE_ALIGN_SLACK_US,
    duration_slack_us: int = SILENCE_DURATION_SLACK_US,
) -> tuple[int, int] | None:
    req_start, req_end = requested
    if req_end is None:
        return None
    requested_dur = int(req_end - req_start)
    need_us = max(min_duration_us, requested_dur - duration_slack_us)
    for index, (start, end, terminal) in enumerate(silences):
        if index in used:
            continue
        if require_resume and terminal:
            continue
        if abs(start - req_start) > align_slack_us:
            continue
        observed_dur = end - start
        if observed_dur < need_us:
            continue
        overlap = min(end, req_end) - max(start, req_start)
        if overlap < min_duration_us:
            continue
        used.add(index)
        return start, end
    return None


def _verify_f3_terminal_silence(
    pub_timestamps: np.ndarray,
    killed_us: int,
    log_end_us: int | None,
    *,
    transit_us: int = F3_TRANSIT_SLACK_US,
    observation_us: int = WINDOW_US,
) -> tuple[bool, str, int | None]:
    ts = np.asarray(pub_timestamps, dtype=np.int64)
    if len(ts) < 1:
        return False, "no_publication_timestamps", None
    if log_end_us is None:
        return False, "f3_needs_log_end_for_terminal_silence", None
    cutoff = killed_us + transit_us
    after = ts[ts > cutoff]
    if len(after):
        return (
            False,
            f"f3_publications_after_kill first_at_us={int(after[0])} "
            f"cutoff_us={cutoff}",
            None,
        )
    before = ts[ts <= cutoff]
    if len(before) == 0:
        return False, "f3_no_publication_before_kill", None
    last = int(before[-1])
    if last < killed_us - SILENCE_START_SLACK_US:
        return False, f"f3_last_pub_too_early last_us={last} killed_us={killed_us}", None
    obs_end = killed_us + observation_us
    covered_end = int(log_end_us)
    if covered_end < obs_end - OBS_MAX_AGE_US:
        return (
            False,
            f"f3_log_short_of_observation log_end_us={covered_end} need_us={obs_end}",
            None,
        )
    if covered_end - last < PUB_SILENCE_MIN_US:
        return False, f"f3_terminal_silence_too_short dur_us={covered_end - last}", None
    return (
        True,
        f"f3_terminal_silence dur_s={(covered_end - last) / 1e6:.3f} "
        f"obs_covered_s={(min(covered_end, obs_end) - killed_us) / 1e6:.3f}",
        last,
    )


def _verify_fault_in_ulog(
    architecture: str,
    fault: str,
    events: list[tuple[int, str, str]],
    pub_timestamps: np.ndarray | None,
    *,
    log_end_us: int | None = None,
) -> tuple[bool, str, int | None, list[tuple[int, int | None]], list[float]]:
    requested = _silence_intervals(events, fault)
    empty: list[float] = []
    if not requested:
        return False, "no_companion_silence_events", None, [], empty
    if fault == "F2" and len(requested) != F2_EXPECTED_CYCLES:
        return (
            False,
            f"f2_cycle_count={len(requested)} want={F2_EXPECTED_CYCLES}",
            None,
            requested,
            empty,
        )
    if pub_timestamps is None or len(pub_timestamps) < 1:
        return False, "no_publication_timestamps", None, requested, empty

    if fault == "F3":
        killed = requested[0][0]
        ok, detail, actual = _verify_f3_terminal_silence(
            pub_timestamps, killed, log_end_us
        )
        dur_s: list[float] = []
        if ok and actual is not None and log_end_us is not None:
            dur_s = [(int(log_end_us) - actual) / 1e6]
        return ok, detail, actual, requested, dur_s

    silences = _publication_silences(pub_timestamps, log_end_us=log_end_us)
    if not silences:
        return False, "no_publication_gap_ge_1_5s", None, requested, empty
    protection_us = _protection_delay_us(architecture)
    used: set[int] = set()
    observed_starts: list[int] = []
    observed_durs_s: list[float] = []
    for interval in requested:
        matched = _match_silence_to_gap(
            interval,
            silences,
            used=used,
            require_resume=True,
            min_duration_us=protection_us,
        )
        if matched is None:
            return (
                False,
                f"unmatched_silence_at_us={interval[0]} "
                f"need_protection_us={protection_us} "
                f"duration_slack_us={SILENCE_DURATION_SLACK_US}",
                None,
                requested,
                empty,
            )
        start, end = matched
        observed_starts.append(start)
        observed_durs_s.append((end - start) / 1e6)
    if fault == "F2":
        for index in sorted(used):
            _start, _end, terminal = silences[index]
            if terminal:
                return False, "f2_terminal_silence_not_allowed", None, requested, empty
        if len(set(observed_starts)) != len(observed_starts):
            return False, "f2_reused_silence_gap", None, requested, empty
        if observed_starts != sorted(observed_starts):
            return False, "f2_silence_order", None, requested, empty
        if any(d * 1e6 < protection_us for d in observed_durs_s):
            return (
                False,
                f"f2_silence_below_protection durations_s={observed_durs_s} "
                f"need_s={protection_us / 1e6:.3f}",
                None,
                requested,
                observed_durs_s,
            )
    dur_txt = ",".join(f"{d:.3f}" for d in observed_durs_s)
    return (
        True,
        f"matched_silences={len(observed_starts)} durations_s=[{dur_txt}] "
        f"protection_s={protection_us / 1e6:.3f}",
        observed_starts[0],
        requested,
        observed_durs_s,
    )


def _prefault_hysoar_ok(status: dict, t_fault: int) -> tuple[bool, str]:
    status_t = status["timestamp"].astype(np.int64)
    covered, cover_detail = _series_coverage(
        status_t,
        t_fault - PREFAULT_CHECK_US,
        t_fault,
        max_gap_us=PREFAULT_MAX_GAP_US,
        max_age_at_end_us=PREFAULT_MAX_AGE_US,
        min_samples=PREFAULT_MIN_SAMPLES,
    )
    if not covered:
        return False, f"prefault_coverage {cover_detail}"
    win = (status_t >= t_fault - PREFAULT_CHECK_US) & (status_t < t_fault)
    phase = status["fmu_soaring_phase"][win]
    exit_cause = status["soaring_exit_cause"][win]
    if not np.all(phase == GLIDE_MODE):
        return False, f"not_gliding_before_fault phases={sorted(set(map(int, phase)))}"
    if not np.all(exit_cause == SOARING_EXIT_NONE):
        return False, f"exit_latched_before_fault causes={sorted(set(map(int, exit_cause)))}"
    if "soaring_mode_effective" in status:
        effective = status["soaring_mode_effective"][win]
        if not np.all(effective == GLIDE_MODE):
            return False, f"effective_not_glide before_fault={sorted(set(map(int, effective)))}"
    return True, f"hysoar_glide_admitted {cover_detail}"


def _prefault_offboard_ok(nav: np.ndarray, nav_t: np.ndarray, t_fault: int) -> tuple[bool, str]:
    covered, cover_detail = _series_coverage(
        nav_t,
        t_fault - PREFAULT_CHECK_US,
        t_fault,
        max_gap_us=PREFAULT_MAX_GAP_US,
        max_age_at_end_us=PREFAULT_MAX_AGE_US,
        min_samples=PREFAULT_MIN_SAMPLES,
    )
    if not covered:
        return False, f"prefault_coverage {cover_detail}"
    win = (nav_t >= t_fault - PREFAULT_CHECK_US) & (nav_t < t_fault)
    states = nav[win]
    if not np.all(states == NAV_OFFBOARD):
        return False, f"not_offboard_before_fault nav={sorted(set(map(int, states)))}"
    return True, f"offboard_active {cover_detail}"


def _window_metrics(
    local_t, altitude, air_t, cas, att_t, attitude, t0: int, t1: int
) -> dict:
    empty = {
        "Vmin": float("nan"),
        "alt_loss": float("nan"),
        "roll_max": float("nan"),
        "pitch_max": float("nan"),
        "alt_min": float("nan"),
        "coverage_ok": False,
        "coverage_detail": "empty_window",
        "position_coverage_ok": False,
        "airspeed_coverage_ok": False,
        "attitude_coverage_ok": False,
    }
    if t1 <= t0:
        return empty
    cov_kwargs = dict(
        max_gap_us=OBS_MAX_GAP_US,
        max_age_at_end_us=OBS_MAX_AGE_US,
        min_samples=OBS_MIN_SAMPLES,
    )
    pos_ok, pos_detail = _series_coverage(local_t, t0, t1, **cov_kwargs)
    air_ok, air_detail = _series_coverage(air_t, t0, t1, **cov_kwargs)
    att_ok, att_detail = _series_coverage(att_t, t0, t1, **cov_kwargs)

    alt_min = float("nan")
    alt_loss = float("nan")
    if pos_ok:
        alt_fault = float(_at(local_t, altitude, t0))
        alt_window = altitude[(local_t >= t0) & (local_t <= t1)]
        alt_min = float(np.min(alt_window)) if len(alt_window) else float("nan")
        alt_loss = alt_fault - alt_min if math.isfinite(alt_min) else float("nan")

    v_min = float("nan")
    if air_ok:
        cas_window = cas[(air_t >= t0) & (air_t <= t1)]
        finite = cas_window[np.isfinite(cas_window)]
        v_min = float(np.min(finite)) if len(finite) else float("nan")

    roll_max = pitch_max = float("nan")
    if att_ok:
        in_window = (att_t >= t0) & (att_t <= t1)
        if np.any(in_window):
            roll, pitch = _quat_to_euler(
                attitude["q[0]"][in_window],
                attitude["q[1]"][in_window],
                attitude["q[2]"][in_window],
                attitude["q[3]"][in_window],
            )
            roll_max = float(np.max(np.abs(roll)))
            pitch_max = float(np.max(np.abs(pitch)))

    details = []
    if not pos_ok:
        details.append(f"position:{pos_detail}")
    if not air_ok:
        details.append(f"airspeed:{air_detail}")
    if not att_ok:
        details.append(f"attitude:{att_detail}")
    all_ok = pos_ok and air_ok and att_ok
    return {
        "Vmin": v_min,
        "alt_loss": alt_loss,
        "roll_max": math.degrees(roll_max) if math.isfinite(roll_max) else float("nan"),
        "pitch_max": math.degrees(pitch_max) if math.isfinite(pitch_max) else float("nan"),
        "alt_min": alt_min,
        "coverage_ok": all_ok,
        "coverage_detail": "ok" if all_ok else "; ".join(details),
        "position_coverage_ok": pos_ok,
        "airspeed_coverage_ok": air_ok,
        "attitude_coverage_ok": att_ok,
    }


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or not math.isfinite(x):
        return ""
    return f"{x:.{nd}f}"


def _parameter_at(log: ULog, name: str, timestamp: int):
    value = log.initial_parameters.get(name, "")
    for changed_at, changed_name, changed_value in log.changed_parameters:
        if changed_name == name and int(changed_at) <= timestamp:
            value = changed_value
    return value


def extract(
    ulg_path: Path,
    run_dir: Path,
    experiment_id: str,
    architecture: str,
    fault: str,
    pilot_run: bool,
    triplet: int | None,
    seed: int | None,
    architecture_order: str,
) -> None:
    log = ULog(str(ulg_path))
    air = log.get_dataset("airspeed_validated").data
    local = log.get_dataset("vehicle_local_position").data
    attitude = log.get_dataset("vehicle_attitude").data
    motors = log.get_dataset("actuator_motors").data
    try:
        mission = log.get_dataset("mission_result").data
    except (KeyError, IndexError, ValueError):
        mission = {
            "timestamp": np.array([0], dtype=np.int64),
            "seq_current": np.array([-1]),
            "seq_total": np.array([0]),
            "finished": np.array([0]),
        }
    vehicle = log.get_dataset("vehicle_status").data
    companion = _companion_events(run_dir / "companion_events.csv")
    if _first_event(companion, "silent") is None and _first_event(companion, "killed") is None:
        _write_aborted_extract(
            run_dir,
            experiment_id,
            "companion log has no fault (pilot crashed or run ended before F1/F2/F3)",
        )
        return

    nav_t = vehicle["timestamp"].astype(np.int64)
    nav = vehicle["nav_state"]
    local_t_all = local["timestamp"].astype(np.int64)
    log_end_us = int(max(int(local_t_all[-1]), int(nav_t[-1]), int(air["timestamp"][-1])))
    t_fault_requested = _first_event(companion, "silent") or _first_event(companion, "killed")
    assert t_fault_requested is not None

    pub_t = None
    status = None
    control = None
    if architecture == "hysoar":
        control = _try_dataset(log, "autosoaring_control")
        status = _try_dataset(log, "autosoaring_status")
        if control is None or status is None:
            _write_aborted_extract(
                run_dir,
                experiment_id,
                "ULog missing autosoaring_control or autosoaring_status (run too short)",
            )
            return
        pub_t = control["timestamp"].astype(np.int64)
    else:
        ocm = _try_dataset(log, "offboard_control_mode")
        if ocm is not None:
            pub_t = ocm["timestamp"].astype(np.int64)

    (
        fault_ok,
        fault_detail,
        t_fault_actual,
        requested_intervals,
        silence_durations_s,
    ) = _verify_fault_in_ulog(
        architecture, fault, companion, pub_t, log_end_us=log_end_us
    )
    t_fault = t_fault_actual if t_fault_actual is not None else t_fault_requested
    t_restore_requested = _first_event(companion, "fault_pattern_end")
    if fault == "F3":
        t_restore = t_fault
        t_obs_start = t_fault
    else:
        t_restore = t_restore_requested if t_restore_requested is not None else t_fault + WINDOW_US
        t_obs_start = t_restore

    if architecture == "hysoar":
        assert control is not None and status is not None
        control_t = control["timestamp"].astype(np.int64)
        glide_indexes = np.where(control["soaring_mode"] == GLIDE_MODE)[0]
        t_glide = int(control_t[glide_indexes[0]]) if len(glide_indexes) else int(control_t[0])
        status_t = status["timestamp"].astype(np.int64)
        watchdog = status_t[(status_t >= t_fault) & (status["source"] == SOURCE_WATCHDOG)]
        t_watchdog = int(watchdog[0]) if len(watchdog) else None
        phase = status["fmu_soaring_phase"]
        left_glide = status_t[(status_t >= t_fault) & (phase != GLIDE_MODE)]
        t_mode = int(left_glide[0]) if len(left_glide) else None
        prefault_ok, prefault_detail = _prefault_hysoar_ok(status, t_fault)
    else:
        t_glide = _first_event(companion, "glide_started") or (t_fault - 30_000_000)
        left_offboard = nav_t[(nav_t >= t_fault) & (nav != NAV_OFFBOARD)]
        t_mode = int(left_offboard[0]) if len(left_offboard) else None
        t_watchdog = t_mode
        prefault_ok, prefault_detail = _prefault_offboard_ok(nav, nav_t, t_fault)

    t_prefault_complete = _first_event(companion, "prefault_glide_complete") or t_fault

    motor_t = motors["timestamp"].astype(np.int64)
    thrust_search_t0 = t_fault
    thrust_search_t1 = t_obs_start + WINDOW_US
    t_thrust = _held_start(motor_t, motors["control[0]"], thrust_search_t0, thrust_search_t1)

    mission_t = mission["timestamp"].astype(np.int64)
    seq = mission["seq_current"]
    before_fault = seq[mission_t <= t_fault]
    seq_before = int(before_fault[-1]) if len(before_fault) else int(seq[0])
    recovery_time = t_mode if t_mode is not None else t_restore
    after_recovery = seq[mission_t >= recovery_time]
    seq_after = int(after_recovery[0]) if len(after_recovery) else seq_before
    mission_px4_finished = bool(int(mission["finished"][-1]))
    cleanup_used = _first_event(companion, "cleanup_mission_requested") is not None
    path_objective_reached = any(event in PATH_REACHED_EVENTS for _, event, _ in companion)
    abandoned = any(event in ABANDON_EVENTS for _, event, _ in companion)
    path_end_event = next(
        (event for _, event, _ in companion if event in PATH_REACHED_EVENTS),
        "",
    )
    abandon_event = next(
        (event for _, event, _ in companion if event in ABANDON_EVENTS),
        "",
    )
    experiment_ended = (
        path_objective_reached
        or abandoned
        or any(event in EXPERIMENT_END_EVENTS for _, event, _ in companion)
    )
    mission_done = path_objective_reached and not cleanup_used

    nav_window = nav[(nav_t >= t_fault) & (nav_t <= t_obs_start + WINDOW_US)]
    stayed_in_mission = len(nav_window) > 0 and set(nav_window.tolist()) == {NAV_AUTO_MISSION}
    if stayed_in_mission:
        t_mission_timestamp = t_fault
    else:
        cleanup_time = _first_event(companion, "cleanup_mission_requested")
        cleanup_time = cleanup_time if cleanup_time is not None else t_obs_start + WINDOW_US + 1
        mission_returns = nav_t[
            (nav_t >= t_fault) & (nav_t < cleanup_time) & (nav == NAV_AUTO_MISSION)
        ]
        t_mission_timestamp = int(mission_returns[0]) if len(mission_returns) else None
    t_mission = None if t_mission_timestamp is None else (t_mission_timestamp - t_fault) / 1e6

    local_t = local_t_all
    altitude = -local["z"]
    air_t = air["timestamp"].astype(np.int64)
    cas = air["calibrated_airspeed_m_s"]
    att_t = attitude["timestamp"].astype(np.int64)
    alt_fault = float(_at(local_t, altitude, t_fault))
    cas_fault = float(_at(air_t, cas, t_fault))

    during_t1 = t_restore if fault != "F3" else t_fault + WINDOW_US
    during = _window_metrics(local_t, altitude, air_t, cas, att_t, attitude, t_fault, during_t1)
    post = _window_metrics(
        local_t, altitude, air_t, cas, att_t, attitude, t_obs_start, t_obs_start + WINDOW_US
    )
    windows_covered = bool(during["coverage_ok"] and post["coverage_ok"])

    exclusion_parts: list[str] = []
    if not prefault_ok:
        exclusion_parts.append(prefault_detail)
    if not (FAULT_ALT_MIN_M <= alt_fault <= FAULT_ALT_MAX_M):
        exclusion_parts.append(f"fault_altitude_out_of_range altitude_m={alt_fault:.1f}")
    if not fault_ok:
        exclusion_parts.append(f"fault_not_observed_in_ulog {fault_detail}")
    if not during["coverage_ok"]:
        exclusion_parts.append(f"during_fault_coverage {during['coverage_detail']}")
    if not post["coverage_ok"]:
        exclusion_parts.append(f"post_restore_coverage {post['coverage_detail']}")
    exclusion = "; ".join(exclusion_parts)
    valid_run = (
        prefault_ok
        and fault_ok
        and (FAULT_ALT_MIN_M <= alt_fault <= FAULT_ALT_MAX_M)
        and windows_covered
    )

    def rel(timestamp: int | None) -> str:
        if timestamp is None:
            return ""
        return f"{(timestamp - t_fault) / 1e6:.3f}"

    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / "flight.ulg"
    if not destination.exists() and ulg_path.resolve() != destination.resolve():
        shutil.copy2(ulg_path, destination)
    mission_source = Path("/home/radhouene/Documents/results_vf/waypoints.plan")
    if mission_source.exists():
        shutil.copy2(mission_source, run_dir / "mission.plan")
    model_source = Path(
        "/home/radhouene/Pictures/PX4-Autopilot/"
        "Tools/simulation/gz/models/advanced_plane/model.sdf"
    )
    if model_source.exists():
        shutil.copy2(model_source, run_dir / "gazebo_model.sdf")
    with (run_dir / "parameters.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "value"])
        for name, value in sorted(log.initial_parameters.items()):
            writer.writerow([name, value])

    events = [
        (t_glide, "glide_started", f"architecture={architecture}"),
        (t_prefault_complete, "prefault_glide_complete", "30s glide completed"),
        (t_fault_requested, "fault_requested", f"{fault} requested companion"),
    ]
    if t_fault_actual is not None:
        events.append(
            (
                t_fault_actual,
                "fault_observed_in_ulog",
                f"publication_silence_start architecture={architecture} detail={fault_detail}",
            )
        )
    events.append(
        (
            t_fault,
            "silence_started",
            f"altitude_m={alt_fault:.2f} airspeed_m_s={cas_fault:.2f} seq={seq_before}",
        )
    )
    for i, (start, end) in enumerate(requested_intervals, start=1):
        events.append((start, "companion_silence_cycle", f"cycle={i} end_us={end}"))
    if fault == "F3":
        events.append((t_fault_requested, "process_killed", "not restarted"))
    elif t_restore_requested is not None:
        events.append(
            (
                t_restore_requested,
                "fault_ended",
                f"duration_s={(t_restore_requested - t_fault_requested) / 1e6:.3f} seq={seq_after}",
            )
        )
    if t_watchdog is not None:
        detection_name = "staleness_watchdog" if architecture == "hysoar" else "offboard_failsafe"
        events.append((t_watchdog, detection_name, f"t_detect_s={rel(t_watchdog)}"))
    if t_mode is not None:
        events.append((t_mode, "glide_stopped", f"t_mode_s={rel(t_mode)}"))
    if t_thrust is not None:
        events.append(
            (t_thrust, "thrust_above_0.05", f"t_thrust_s={rel(t_thrust)} hold_s>=0.5 continuous_gap_us<={THRUST_MAX_GAP_US}")
        )
    if stayed_in_mission:
        events.append((t_fault, "auto_mission_held", f"seq_before={seq_before} seq_after={seq_after}"))
    elif t_mission_timestamp is not None:
        events.append((t_mission_timestamp, "auto_mission_returned", f"t_mission_s={t_mission:.3f}"))
    if path_objective_reached:
        events.append(
            (
                _first_event(companion, path_end_event) or int(mission_t[-1]),
                "path_objective_reached",
                f"event={path_end_event} mission_px4_finished={int(mission_px4_finished)}",
            )
        )
    elif abandoned:
        events.append(
            (
                _first_event(companion, abandon_event) or int(mission_t[-1]),
                "path_abandoned",
                f"event={abandon_event} mission_px4_finished={int(mission_px4_finished)}",
            )
        )
    else:
        events.append(
            (
                int(mission_t[-1]),
                "path_objective_not_reached",
                f"mission_px4_finished={int(mission_px4_finished)} cleanup_used={int(cleanup_used)}",
            )
        )
    if experiment_ended:
        end_name = path_end_event or abandon_event or "observation_done"
        events.append(
            (
                _first_event(companion, end_name) or int(mission_t[-1]),
                "experiment_ended",
                f"path_objective_reached={int(path_objective_reached)} abandoned={int(abandoned)}",
            )
        )
    events.sort()
    with (run_dir / "fault_events.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_us", "event", "detail"])
        for timestamp, name, detail in events:
            writer.writerow([timestamp, name, detail])

    info = log.msg_info_dict
    metadata = "\n".join(
        [
            f"experiment_id: {experiment_id}",
            "group: G5",
            f"pilot_run: {'true' if pilot_run else 'false'}",
            "environment: SITL",
            f"architecture: {architecture}",
            f"fault: {fault}",
            f"triplet: {'' if triplet is None else triplet}",
            f"seed: {'' if seed is None else seed}",
            f"architecture_order: {architecture_order}",
            "px4_commit: " + str(info.get("ver_sw", "")),
            "px4_branch: " + str(info.get("ver_sw_branch", "")),
            f"com_of_loss_t_s: {_parameter_at(log, 'COM_OF_LOSS_T', t_fault)}",
            f"com_obl_rc_act: {_parameter_at(log, 'COM_OBL_RC_ACT', t_fault)}",
            "hysoar_watchdog_s: 2.0",
            "mission_file: /home/radhouene/Documents/results_vf/waypoints.plan",
            "mission_altitude_m: 500",
            "altitude_min_m: 100",
            "altitude_max_m: 700",
            "glide_start_altitude_window_m: [500, 520]",
            "fault_altitude_safety_window_m: [400, 520]",
            "prefault_glide_s: 30",
            "fault_duration_requested_s: " + {"F1": "30.0", "F2": "33.0", "F3": "permanent"}.get(fault, ""),
            f"fault_time_requested_us: {t_fault_requested}",
            f"fault_time_actual_us: {'' if t_fault_actual is None else t_fault_actual}",
            "# fault_time_actual_us comes from ULog publication silence; empty if not observed.",
            f"fault_observed_in_ulog: {'true' if fault_ok else 'false'}",
            f"fault_observe_detail: {fault_detail!r}",
            "fault_silence_durations_s: ["
            + ", ".join(f"{d:.3f}" for d in silence_durations_s)
            + "]",
            f"window_during_fault_us: [{t_fault}, {during_t1}]",
            f"window_post_restore_60s_us: [{t_obs_start}, {t_obs_start + WINDOW_US}]",
            f"during_fault_coverage_ok: {'true' if during['coverage_ok'] else 'false'}",
            f"during_fault_coverage_detail: {during['coverage_detail']!r}",
            f"during_fault_position_coverage_ok: {'true' if during['position_coverage_ok'] else 'false'}",
            f"during_fault_airspeed_coverage_ok: {'true' if during['airspeed_coverage_ok'] else 'false'}",
            f"during_fault_attitude_coverage_ok: {'true' if during['attitude_coverage_ok'] else 'false'}",
            f"post_restore_coverage_ok: {'true' if post['coverage_ok'] else 'false'}",
            f"post_restore_coverage_detail: {post['coverage_detail']!r}",
            f"post_restore_position_coverage_ok: {'true' if post['position_coverage_ok'] else 'false'}",
            f"post_restore_airspeed_coverage_ok: {'true' if post['airspeed_coverage_ok'] else 'false'}",
            f"post_restore_attitude_coverage_ok: {'true' if post['attitude_coverage_ok'] else 'false'}",
            f"altitude_at_fault_m: {alt_fault:.3f}",
            f"airspeed_at_fault_m_s: {cas_fault:.3f}",
            f"prefault_state_valid: {'true' if prefault_ok else 'false'}",
            f"prefault_detail: {prefault_detail!r}",
            f"path_objective_reached: {'true' if path_objective_reached else 'false'}",
            f"abandoned: {'true' if abandoned else 'false'}",
            f"experiment_ended: {'true' if experiment_ended else 'false'}",
            f"path_end_event: {path_end_event!r}",
            f"abandon_event: {abandon_event!r}",
            f"mission_px4_finished: {'true' if mission_px4_finished else 'false'}",
            f"valid_run: {'true' if valid_run else 'false'}",
            f"exclusion_reason: {exclusion!r}" if exclusion else "exclusion_reason: null",
            "# valid_run = prefault + fault in ULog + full observation windows. Not recovery.",
            "# path_objective_reached ≠ abandoned; experiment_ended covers both + observation_done.",
            "# Vmin/alt_loss/roll/pitch in metrics: during_fault; *_obs = post_restore_60s.",
            "# Incomplete window coverage → metrics blank (NaN) and valid_run=false.",
            "# A1=companion attitude glide; A2=PX4 TECS mission — compare authority, not polar.",
            f"ulog_source: {ulg_path}",
            "",
        ]
    )
    (run_dir / "metadata.yaml").write_text(metadata, encoding="utf-8")

    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        columns = [
            "id",
            "architecture",
            "fault",
            "valid",
            "t_detect",
            "t_mode",
            "t_thrust",
            "t_mission",
            "Vmin",
            "alt_loss",
            "roll_max",
            "pitch_max",
            "Vmin_obs",
            "alt_loss_obs",
            "roll_max_obs",
            "pitch_max_obs",
            "seq_before",
            "seq_after",
            "recovery",
            "continuity",
            "mission_done",
            "path_objective_reached",
            "abandoned",
            "experiment_ended",
            "mission_px4_finished",
            "exclusion",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(
            {
                "id": experiment_id,
                "architecture": architecture,
                "fault": fault,
                "valid": "true" if valid_run else "false",
                "t_detect": rel(t_watchdog),
                "t_mode": rel(t_mode),
                "t_thrust": rel(t_thrust),
                "t_mission": "" if t_mission is None else f"{t_mission:.3f}",
                "Vmin": _fmt(during["Vmin"]),
                "alt_loss": _fmt(during["alt_loss"]),
                "roll_max": _fmt(during["roll_max"], 2),
                "pitch_max": _fmt(during["pitch_max"], 2),
                "Vmin_obs": _fmt(post["Vmin"]),
                "alt_loss_obs": _fmt(post["alt_loss"]),
                "roll_max_obs": _fmt(post["roll_max"], 2),
                "pitch_max_obs": _fmt(post["pitch_max"], 2),
                "seq_before": seq_before,
                "seq_after": seq_after,
                "recovery": "",
                "continuity": "",
                "mission_done": "true" if mission_done else "false",
                "path_objective_reached": "true" if path_objective_reached else "false",
                "abandoned": "true" if abandoned else "false",
                "experiment_ended": "true" if experiment_ended else "false",
                "mission_px4_finished": "true" if mission_px4_finished else "false",
                "exclusion": exclusion,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulg", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--architecture", default="hysoar")
    parser.add_argument("--fault", default="F1")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--triplet", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--architecture-order", default="")
    args = parser.parse_args()
    extract(
        args.ulg,
        args.run_dir,
        args.experiment_id,
        args.architecture,
        args.fault,
        args.pilot,
        args.triplet,
        args.seed,
        args.architecture_order,
    )


if __name__ == "__main__":
    main()
