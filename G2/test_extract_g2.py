#!/usr/bin/env python3

from __future__ import annotations

import unittest

import extract_g2_ulog as ex


class G2ValidityTests(unittest.TestCase):
    def test_penultimate_is_operational_not_experimental(self):
        self.assertFalse(ex.is_experimental_token("penultimate_not_reached"))

    def test_v_ent_required_when_in_yaml(self):
        cfg = {"firmware_identity": {"has_fw_soar_v_ent": True}, "params": {"FW_SOAR_V_ENT": 0.0}}
        self.assertIsNone(ex.v_ent_experimental_reason(cfg, 0.0))
        self.assertEqual(ex.v_ent_experimental_reason(cfg, None), "fw_soar_v_ent_missing")

    def test_v_ent_not_required_for_legacy_flag(self):
        cfg = {"firmware_identity": {"has_fw_soar_v_ent": False}}
        self.assertIsNone(ex.v_ent_experimental_reason(cfg, None))

    def test_coverage_rejects_short_local_span(self):
        import numpy as np

        tl = np.array([0, 1_000_000, 2_000_000], dtype=np.int64)
        lat = lon = tas = np.array([1.0, 1.0, 1.0])
        glob_t = np.linspace(0, 10_000_000, 50, dtype=np.int64)
        tas_t = glob_t.copy()
        gaps = {"local": 0.25, "global": 0.5, "airspeed": 0.5, "min_local_span_ratio": 0.85}
        issues = ex.check_window_coverage(tl, lat, lon, tas, glob_t, tas_t, 0, 10_000_000, "W", gaps)
        self.assertTrue(any("local_short_span" in token for token in issues))

    def test_coverage_rejects_wide_interp_gap(self):
        import numpy as np

        tl = np.linspace(0, 10_000_000, 200, dtype=np.int64)
        lat = lon = tas = np.ones(len(tl))
        glob_t = np.array([0, 12_000_000], dtype=np.int64)
        tas_t = np.linspace(0, 10_000_000, 40, dtype=np.int64)
        gaps = {"local": 0.25, "global": 0.5, "airspeed": 0.5, "min_local_span_ratio": 0.5}
        issues = ex.check_window_coverage(tl, lat, lon, tas, glob_t, tas_t, 0, 10_000_000, "W", gaps)
        self.assertTrue(any("global_interp_gap" in token for token in issues))

    def test_operational_missed_column(self):
        planned = [{"label": "C1", "kind": "thermal", "admitted": "false"}]
        events = [{"event": "thermal_leg_missed", "detail": "C1 seq=3"}]
        ops = ex.assess_operational(planned, events, [], {"mission_last_waypoint_reached"})
        self.assertIn("column_not_admitted_C1", ops)
        self.assertIn("column_leg_missed_C1", ops)


if __name__ == "__main__":
    unittest.main()
