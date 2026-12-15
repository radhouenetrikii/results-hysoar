#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from g7.flight import fly
from g7.freeze import load_freeze

FINALS = {"S1", "S2", "S3"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="udpin://0.0.0.0:14540")
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=Path("/home/radhouene/Documents/results_vf/G7/freeze.yaml"))
    parser.add_argument("--altitude", type=float, default=500.0)
    args = parser.parse_args()
    pilot = args.pilot.upper()
    if pilot not in FINALS:
        raise SystemExit(f"run_final accepts only {sorted(FINALS)} (got {pilot}). Use g7.run_pilot for P1–P5.")
    freeze = load_freeze(args.freeze)
    if not freeze.get("frozen") or freeze.get("fail_s") is None:
        raise SystemExit("finales require freeze.yaml frozen: true with fail_s set")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    asyncio.run(fly(args.url, pilot, args.run_dir, args.freeze, args.altitude))


if __name__ == "__main__":
    main()
