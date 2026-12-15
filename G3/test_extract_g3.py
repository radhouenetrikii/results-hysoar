#!/usr/bin/env python3

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import extract_g3_ulog as ex
import g3_runner
from verify_g3_firmware import firmware_identity_mismatches


class ContinuousHoldTests(unittest.TestCase):
    def test_hold_requires_continuous_duration(self):
        ts = np.arange(0, 12_000_000, 100_000, dtype=np.int64)
        cond = np.zeros(len(ts), dtype=bool)
        cond[5:8] = True
        held, dur, _ = ex.continuous_hold_duration_us(ts, cond, 0, int(ts[-1]), 8_000_000, 1_000_000)
        self.assertFalse(held)

        cond[:] = False
        cond[10:10 + 90] = True
        held, dur, start = ex.continuous_hold_duration_us(ts, cond, 0, int(ts[-1]), 8_000_000, 1_000_000)
        self.assertTrue(held)
        self.assertGreaterEqual(dur, 8.0)
        self.assertIsNotNone(start)

    def test_gap_breaks_hold(self):
        ts = np.array([0, 1_000_000, 10_000_000, 11_000_000], dtype=np.int64)
        cond = np.array([True, True, True, True])
        held, _, _ = ex.continuous_hold_duration_us(ts, cond, 0, 11_000_000, 8_000_000, 1_000_000)
        self.assertFalse(held)


class WindowCompleteTests(unittest.TestCase):
    def test_window_rejects_nan_and_gap(self):
        ts = np.array([0, 500_000, 1_000_000], dtype=np.int64)
        vals = np.array([1.0, np.nan, 1.0])
        self.assertFalse(ex.window_is_complete(ts, 0, 1_000_000, 600_000, vals))
        vals = np.array([1.0, 1.0, 1.0])
        self.assertTrue(ex.window_is_complete(ts, 0, 1_000_000, 600_000, vals))

    def test_peak_end_not_shrunk_to_last_sample(self):
        start = 0
        peak_end = 20_000_000
        ts = np.arange(0, 3_000_001, 100_000, dtype=np.int64)
        alt = np.ones(len(ts), dtype=float)
        buggy_end = min(int(ts[-1]), peak_end)
        self.assertTrue(ex.window_is_complete(ts, start, buggy_end, 1_000_000, alt))
        self.assertFalse(ex.window_is_complete(ts, start, peak_end, 1_000_000, alt))


class FreshnessTests(unittest.TestCase):
    def test_value_at_fresh_rejects_stale(self):
        ts = np.array([0, 1_000_000], dtype=np.int64)
        vals = np.array([10.0, 20.0])
        self.assertEqual(ex.value_at_fresh(ts, vals, 1_200_000, 500_000), 20.0)
        self.assertIsNone(ex.value_at_fresh(ts, vals, 3_000_000, 500_000))
        self.assertEqual(ex.value_at(ts, vals, 3_000_000), 20.0)


class VEntTests(unittest.TestCase):
    def test_v_ent_required_and_mismatch(self):
        cfg = {"firmware_identity": {"has_fw_soar_v_ent": True}, "params": {"FW_SOAR_V_ENT": 0.0}}
        self.assertTrue(ex.fw_soar_v_ent_required(cfg))
        self.assertEqual(ex.v_ent_experimental_reason(cfg, None), "fw_soar_v_ent_missing")
        self.assertEqual(ex.v_ent_experimental_reason(cfg, 1.0), "fw_soar_v_ent_1.0_expected_0.0")
        self.assertIsNone(ex.v_ent_experimental_reason(cfg, 0.0))
        legacy = {"firmware_identity": {"has_fw_soar_v_ent": False}, "params": {}}
        self.assertFalse(ex.fw_soar_v_ent_required(legacy))
        self.assertIsNone(ex.v_ent_experimental_reason(legacy, None))


class ValidityModelTests(unittest.TestCase):
    def test_run_is_complete_keeps_operational_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "metrics.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["valid", "success", "exclusion"])
                writer.writeheader()
                writer.writerow({
                    "valid": "True",
                    "success": "False",
                    "exclusion": "safety_exit_after_ceiling",
                })
            self.assertEqual(g3_runner.experiment_status(root), "operational_failure")
            self.assertTrue(g3_runner.run_is_complete(root))

    def test_experimental_invalid_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "metrics.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["valid", "success", "exclusion"])
                writer.writeheader()
                writer.writerow({
                    "valid": "False",
                    "success": "False",
                    "exclusion": "estimator_fault",
                })
            self.assertEqual(g3_runner.experiment_status(root), "experimental_invalid")
            self.assertFalse(g3_runner.run_is_complete(root))

    def test_operational_tokens_not_experimental_prefixes(self):
        operational = {
            "safety_exit_before_ceiling",
            "safety_exit_after_ceiling",
            "penultimate_not_reached",
            "below_hyst_hold_incomplete",
            "new_request_not_admitted",
            "motor_on_forced_glide",
            "failsafe_activated",
        }
        experimental_markers = (
            "thermal_request_not_in_ulog",
            "mismatch",
            "incomplete_",
            "estimator_fault",
            "fw_soar_v_ent_",
            "stale_",
        )
        for token in operational:
            self.assertFalse(any(token.startswith(m) or m in token for m in ("incomplete_", "stale_")))
            self.assertNotIn(token, experimental_markers)


class FirmwareIdentityTests(unittest.TestCase):
    def test_mismatch_detected(self):
        ident = {
            "px4_commit": "aaa",
            "px4_src_diff_sha256": "bbb",
            "px4_binary_sha256": "ccc",
            "px4_working_tree_diff_sha256": "ddd",
        }
        got = dict(ident)
        got["px4_binary_sha256"] = "zzz"
        problems = firmware_identity_mismatches(ident, got)
        self.assertTrue(any("px4_binary_sha256" in item for item in problems))

    def test_missing_ident(self):
        problems = firmware_identity_mismatches({}, {"px4_commit": "a"})
        self.assertEqual(problems, ["firmware_identity missing"])


class ThrustPreferenceTests(unittest.TestCase):
    def test_docstring_states_thrust_setpoint_priority(self):
        self.assertIn("vehicle_thrust_setpoint", ex.__doc__)
        self.assertIn("success", ex.__doc__)


if __name__ == "__main__":
    unittest.main()
