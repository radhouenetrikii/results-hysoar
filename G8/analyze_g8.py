#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", type=Path, default=ROOT / "g8_frozen.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.frozen.read_text())
    runs_root = Path(cfg["paths"]["experiments"]) / "runs"
    out = Path(cfg["paths"]["experiments"]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for d in sorted(runs_root.glob("G8_SITL_SEED_*_RUN_*")):
        m = d / "metrics.csv"
        if not m.is_file():
            rows.append(
                {
                    "id": d.name,
                    "seed": d.name.split("_SEED_")[-1].split("_RUN_")[0] if "_SEED_" in d.name else "",
                    "status": (d / "run_status.txt").read_text().strip() if (d / "run_status.txt").is_file() else "MISSING",
                    "continuity_ok": "",
                    "mission_completed": "",
                    "final_seq": "",
                }
            )
            continue
        with m.open() as fh:
            r = next(csv.DictReader(fh))
        rows.append(
            {
                "id": r.get("id", d.name),
                "seed": r.get("seed", ""),
                "status": (d / "run_status.txt").read_text().strip() if (d / "run_status.txt").is_file() else "",
                "continuity_ok": r.get("continuity_ok", ""),
                "mission_completed": r.get("mission_completed", ""),
                "final_seq": r.get("final_seq", ""),
                "seq_regression": r.get("seq_regression", ""),
                "duration_s": r.get("duration_s", ""),
            }
        )

    fields = list(rows[0].keys()) if rows else ["id"]
    with (out / "g8_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    n_ok = sum(1 for r in rows if str(r.get("continuity_ok")).lower() in ("true", "1"))
    n_done = sum(1 for r in rows if str(r.get("mission_completed")).lower() in ("true", "1"))
    summary = {
        "n_runs_with_dirs": n,
        "n_continuity_ok": n_ok,
        "n_mission_completed": n_done,
        "continuity_rate": (n_ok / n) if n else None,
        "completion_rate": (n_done / n) if n else None,
    }
    (out / "g8_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False))
    print(f"Wrote {out / 'g8_runs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
