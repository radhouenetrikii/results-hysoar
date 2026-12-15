#!/usr/bin/env python3

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np

from extract_g4_ulog import (
    first_floor_crossing,
    held_thrust_start,
    is_experimental_reason,
    min_distance_after,
    stop_geo_by_seq,
    v_ent_experimental_reason,
    window_is_complete,
)
from verify_g4_firmware import firmware_identity_mismatches

US = 1_000_000


def test_held_thrust_rejects_ten_second_gap():
    timestamps = np.array([0, 10 * US], dtype=np.int64)
    values = np.array([0.2, 0.2], dtype=float)
    assert (
        held_thrust_start(
            timestamps,
            values,
            start_us=0,
            threshold=0.05,
            hold_us=int(0.5 * US),
            end_us=10 * US,
            max_gap_us=int(0.25 * US),
        )
        is None
    )


def test_held_thrust_accepts_dense_hold_inside_window():
    timestamps = np.arange(0, US, 20_000, dtype=np.int64)
    values = np.full(len(timestamps), 0.2, dtype=float)
    start = held_thrust_start(
        timestamps,
        values,
        start_us=0,
        threshold=0.05,
        hold_us=int(0.5 * US),
        end_us=int(10 * US),
        max_gap_us=int(0.25 * US),
    )
    assert start == 0


def test_held_thrust_ignores_hold_after_window():
    timestamps = np.arange(11 * US, 12 * US, 20_000, dtype=np.int64)
    values = np.full(len(timestamps), 0.4, dtype=float)
    assert (
        held_thrust_start(
            timestamps,
            values,
            start_us=0,
            threshold=0.05,
            hold_us=int(0.5 * US),
            end_us=int(10 * US),
            max_gap_us=int(0.25 * US),
        )
        is None
    )


def test_held_thrust_resets_on_drop_below_threshold():
    timestamps = np.arange(0, 2 * US, 20_000, dtype=np.int64)
    values = np.full(len(timestamps), 0.2, dtype=float)
    values[(timestamps >= int(0.2 * US)) & (timestamps < int(0.6 * US))] = 0.0
    start = held_thrust_start(
        timestamps,
        values,
        start_us=0,
        threshold=0.05,
        hold_us=int(0.5 * US),
        end_us=int(10 * US),
        max_gap_us=int(0.25 * US),
    )
    assert start == int(0.6 * US)


def test_floor_ignores_crossing_after_soaring_off():
    dt = 40_000
    timestamps = np.arange(0, 40 * US, dt, dtype=np.int64)
    altitude = np.full(len(timestamps), 200.0)
    for i, t in enumerate(timestamps):
        if t < 5 * US:
            altitude[i] = 200.0
        elif t < 15 * US:
            altitude[i] = 200.0 - 10.0 * ((t - 5 * US) / US)
        elif t < 25 * US:
            altitude[i] = 90.0
        else:
            altitude[i] = 90.0 - 5.0 * ((t - 25 * US) / US)
    soaring_t = np.array([0, 5 * US, 16 * US, 30 * US], dtype=np.int64)
    effective = np.array([1, 1, 0, 0], dtype=int)
    crossed = first_floor_crossing(timestamps, altitude, soaring_t, effective, 0, 100.0)
    assert crossed is not None
    assert 14 * US <= crossed <= 16 * US


def test_floor_tied_to_episode_not_later_descent():
    dt = 40_000
    timestamps = np.arange(0, 40 * US, dt, dtype=np.int64)
    altitude = np.full(len(timestamps), 200.0)
    for i, t in enumerate(timestamps):
        if t < 8 * US:
            altitude[i] = 200.0 - 2.5 * (t / US)
        else:
            altitude[i] = 180.0 - 10.0 * ((t - 8 * US) / US)
    soaring_t = np.array([0, 6 * US, 7 * US], dtype=np.int64)
    effective = np.array([1, 0, 0], dtype=int)
    assert first_floor_crossing(timestamps, altitude, soaring_t, effective, 0, 100.0) is None


def test_floor_rejects_landing_only_crossing():
    dt = 40_000
    timestamps = np.arange(0, 30 * US, dt, dtype=np.int64)
    altitude = np.full(len(timestamps), 180.0)
    for i, t in enumerate(timestamps):
        if t >= 10 * US:
            altitude[i] = 180.0 - 12.0 * ((t - 10 * US) / US)
    soaring_t = np.array([0, 2 * US, 3 * US], dtype=np.int64)
    effective = np.array([1, 0, 0], dtype=int)
    assert first_floor_crossing(timestamps, altitude, soaring_t, effective, 0, 100.0) is None


def test_operational_reasons_are_not_experimental():
    assert is_experimental_reason("ulog_without_flight")
    assert is_experimental_reason("no_soaring_episode")
    assert is_experimental_reason("fw_glide_ramp_t_None_expected_2.0")
    assert is_experimental_reason("ulog_unreadable:KeyError:x")
    assert is_experimental_reason("fw_soar_v_ent_missing")
    assert is_experimental_reason("fw_soar_v_ent_1.0_expected_0.0")
    assert is_experimental_reason("incomplete_altitude_window")
    assert is_experimental_reason("incomplete_airspeed_window")
    assert is_experimental_reason("incomplete_pitch_window")
    assert is_experimental_reason("stale_soaring_status")
    assert not is_experimental_reason("safety_exit_before_floor")
    assert not is_experimental_reason("no_floor_crossing")
    assert not is_experimental_reason("no_thrust_cmd_recovery")
    assert not is_experimental_reason("penultimate_not_reached")


def test_window_complete_dense():
    timestamps = np.arange(0, US, 20_000, dtype=np.int64)
    assert window_is_complete(timestamps, 0, int(timestamps[-1]), int(0.25 * US))


def test_window_incomplete_gap():
    timestamps = np.array([0, int(0.5 * US), 2 * US], dtype=np.int64)
    assert not window_is_complete(timestamps, 0, 2 * US, int(0.25 * US))


def test_window_incomplete_late_start():
    timestamps = np.arange(int(0.5 * US), 2 * US, 20_000, dtype=np.int64)
    assert not window_is_complete(timestamps, 0, 2 * US, int(0.25 * US))


def test_window_incomplete_nan_hole():
    timestamps = np.arange(0, US, 20_000, dtype=np.int64)
    values = np.ones(len(timestamps), dtype=float)
    values[10:30] = np.nan
    assert not window_is_complete(timestamps, 0, int(timestamps[-1]), int(0.25 * US), values)


def test_min_distance_after_ignores_early_pass():
    latitudes = np.array([47.0, 47.1], dtype=float)
    longitudes = np.array([8.0, 8.1], dtype=float)
    timestamps = np.array([0, 10 * US], dtype=np.int64)
    after = min_distance_after(latitudes, longitudes, timestamps, 5 * US, 47.0, 8.0)
    assert after is not None and after > 1000.0
    including_early = min_distance_after(latitudes, longitudes, timestamps, 0, 47.0, 8.0)
    assert including_early is not None and including_early < 1.0


def test_stop_geo_by_seq_selects_stop_item():
    path = Path(tempfile.mkdtemp()) / "mission.csv"
    path.write_text(
        "seq,command,x,y\n"
        "65,16,470000000,80000000\n"
        "66,31,471000000,80100000\n"
        "67,21,0,0\n",
        encoding="utf-8",
    )
    stop = stop_geo_by_seq(path, 66)
    assert stop == (66, 47.1, 8.01)
    assert stop_geo_by_seq(path, 67) is None


def test_v_ent_absent_on_historical_firmware():
    cfg = {"firmware_identity": {"has_fw_soar_v_ent": False}, "params": {}}
    assert v_ent_experimental_reason(cfg, None) is None
    cfg_with_leftover = {
        "firmware_identity": {"has_fw_soar_v_ent": False},
        "params": {"FW_SOAR_V_ENT": 0.0},
    }
    assert v_ent_experimental_reason(cfg_with_leftover, None) is None


def test_v_ent_required_when_firmware_has_it():
    cfg = {
        "firmware_identity": {"has_fw_soar_v_ent": True},
        "params": {"FW_SOAR_V_ENT": 0.0},
    }
    assert v_ent_experimental_reason(cfg, None) == "fw_soar_v_ent_missing"
    assert v_ent_experimental_reason(cfg, 0.0) is None
    assert v_ent_experimental_reason(cfg, 1.0) == "fw_soar_v_ent_1.0_expected_0.0"
    cfg_no_value = {"firmware_identity": {"has_fw_soar_v_ent": True}, "params": {}}
    assert v_ent_experimental_reason(cfg_no_value, 0.0) == "fw_soar_v_ent_expected_in_yaml"


def test_firmware_identity_mismatches():
    ident = {
        "px4_commit": "aaa",
        "px4_src_diff_sha256": "bbb",
        "px4_binary_sha256": "ccc",
        "px4_working_tree_diff_sha256": "ddd",
    }
    got = dict(ident)
    got["px4_commit"] = ident["px4_commit"]
    assert firmware_identity_mismatches(ident, got) == []
    wrong = dict(got)
    wrong["px4_binary_sha256"] = "zzz"
    problems = firmware_identity_mismatches(ident, wrong)
    assert any("px4_binary_sha256" in item for item in problems)
    missing = dict(got)
    missing["px4_commit"] = ""
    assert any("px4_commit missing from this run" in item for item in firmware_identity_mismatches(ident, missing))
    assert firmware_identity_mismatches(None, got) == ["firmware_identity missing"]
    incomplete = dict(ident)
    incomplete.pop("px4_binary_sha256")
    assert any("px4_binary_sha256 missing from firmware_identity" in item for item in firmware_identity_mismatches(incomplete, got))


def test_complete_without_mission_end():
    import g4_runner

    directory = Path(tempfile.mkdtemp())
    metrics = directory / "metrics.csv"
    with metrics.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["valid", "success", "exclusion"])
        writer.writeheader()
        writer.writerow(
            {"valid": "true", "success": "false", "exclusion": "penultimate_not_reached"}
        )
    assert g4_runner.experiment_status(directory) == "operational_failure"
    assert g4_runner.run_is_complete(directory)

    with metrics.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["valid", "success", "exclusion"])
        writer.writeheader()
        writer.writerow({"valid": "false", "success": "false", "exclusion": "ulog_without_flight"})
    assert g4_runner.experiment_status(directory) == "experimental_invalid"
    assert not g4_runner.run_is_complete(directory)

    metrics.unlink()
    assert g4_runner.experiment_status(directory) == "infrastructure"
    assert not g4_runner.run_is_complete(directory)


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} tests passed")
