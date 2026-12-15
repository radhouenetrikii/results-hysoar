#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from g7.flight import fly

PILOTS = {"P1", "P2", "P3", "P4", "P5"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="udpin://0.0.0.0:14540")
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=Path("/home/radhouene/Documents/results_vf/G7/freeze.yaml"))
    parser.add_argument("--altitude", type=float, default=500.0)
    args = parser.parse_args()
    pilot = args.pilot.upper()
    if pilot not in PILOTS:
        raise SystemExit(f"run_pilot accepts only {sorted(PILOTS)} (got {pilot}). Use g7.run_final for S1–S3.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    asyncio.run(fly(args.url, pilot, args.run_dir, args.freeze, args.altitude))


if __name__ == "__main__":
    main()
