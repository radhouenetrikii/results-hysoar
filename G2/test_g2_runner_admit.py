#!/usr/bin/env python3

from __future__ import annotations

import asyncio
import time
import unittest

import g2_runner as runner


class FakeLink:
    def __init__(self) -> None:
        self.lock = __import__("threading").Lock()
        self.status_wall_time = time.time()
        self.effective_mode = runner.SOARING_THERMAL_LOITER
        self.phase = runner.PHASE_THERMAL


class HoldAdmissionTests(unittest.TestCase):
    def test_hold_requires_full_duration_sim_clock(self) -> None:
        link = FakeLink()
        sim = {"t": 0.0}

        def sim_time() -> float:
            return sim["t"]

        async def run() -> bool:
            task = asyncio.create_task(runner.hold_thermal_admitted(link, 0.3, None, sim_time))
            for _ in range(6):
                await asyncio.sleep(0.05)
                sim["t"] += 0.05
            return await task

        self.assertTrue(asyncio.run(run()))
        self.assertGreaterEqual(sim["t"], 0.3)

    def test_hold_fails_if_admission_drops(self) -> None:
        link = FakeLink()
        sim = {"t": 0.0}

        def sim_time() -> float:
            return sim["t"]

        async def run() -> bool:
            task = asyncio.create_task(runner.hold_thermal_admitted(link, 0.5, None, sim_time))
            await asyncio.sleep(0.05)
            sim["t"] += 0.1
            link.phase = 0
            sim["t"] += 0.05
            return await task

        self.assertFalse(asyncio.run(run()))


class CampaignJobsTests(unittest.TestCase):
    def test_jobs_keep_existing_order_then_fill_to_ten(self):
        cfg = runner.load_frozen()
        jobs = runner.campaign_jobs(cfg)
        self.assertEqual(len(jobs), 120)
        self.assertEqual(
            [(row["rep"], row["config"]) for row in jobs[:24]],
            [(row["rep"], row["config"]) for row in cfg["campaign"]["order"]],
        )
        self.assertEqual(len({(row["rep"], row["config"]) for row in jobs}), 120)
        self.assertIn({"rep": 10, "config": "T3"}, jobs)
        self.assertIn({"rep": 10, "config": "B_OVER_V"}, jobs)


if __name__ == "__main__":
    unittest.main()
