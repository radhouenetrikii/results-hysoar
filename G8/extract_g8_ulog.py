#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

try:
    from pyulog import ULog
except ImportError as exc:
    raise SystemExit("pyulog required") from exc


def _topic(ulog: ULog, name: str):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == 0:
            return d.data
    return None


def extract(ulog_path: Path, out_dir: Path, frozen: dict) -> dict:
    ulog = ULog(str(ulog_path), None, disable_str_exceptions=True)
    stop_seq = int(frozen["mission"].get("stop_at_penultimate_seq") or 0)

    mission = _topic(ulog, "mission_result")
    status = _topic(ulog, "autosoaring_status")
    pos = _topic(ulog, "vehicle_local_position")
    nav = _topic(ulog, "navigator_mission_item")

    seq_series = []
    if nav is not None:
        key = "sequence_current" if "sequence_current" in nav else ("seq_current" if "seq_current" in nav else None)
        if key:
            seq_series = list(zip(nav["timestamp"], nav[key]))

    seq_regression = False
    max_seq = -1
    final_seq = -1
    for _, seq in seq_series:
        s = int(seq)
        final_seq = s
        if s < max_seq:
            seq_regression = True
        max_seq = max(max_seq, s)

    finished_mission = False
    if mission is not None and "finished" in mission:
        finished_mission = bool(int(mission["finished"][-1]))

    if stop_seq > 0:
        completed = final_seq >= stop_seq or finished_mission
    else:
        completed = finished_mission or (max_seq >= 3 and not seq_regression)

    continuity_ok = bool(completed and not seq_regression)

    n_thermal_phase = 0
    if status is not None and "fmu_soaring_phase" in status:
        phases = status["fmu_soaring_phase"]
        n_thermal_phase = int(sum(1 for p in phases if int(p) == 3))

    duration_s = float("nan")
    max_alt_m = float("nan")
    if pos is not None and len(pos["timestamp"]) > 1:
        duration_s = (float(pos["timestamp"][-1]) - float(pos["timestamp"][0])) * 1e-6
        max_alt_m = float((-pos["z"]).max())

    meta_seed = ""
    meta_path = out_dir / "metadata.yaml"
    if meta_path.is_file():
        meta_seed = yaml.safe_load(meta_path.read_text()).get("seed", "")

    row = {
        "id": out_dir.name,
        "seed": meta_seed,
        "valid": True,
        "exclusion": "",
        "mission_completed": completed,
        "seq_regression": seq_regression,
        "continuity_ok": continuity_ok,
        "final_seq": final_seq,
        "max_seq": max_seq,
        "stop_seq_target": stop_seq,
        "mission_finished_flag": finished_mission,
        "n_thermal_phase_samples": n_thermal_phase,
        "duration_s": duration_s,
        "max_alt_m": max_alt_m,
        "ulog": str(ulog_path),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ulog", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, default=Path(__file__).with_name("g8_frozen.yaml"))
    args = ap.parse_args()
    frozen = yaml.safe_load(args.frozen.read_text())
    row = extract(args.ulog, args.out_dir, frozen)
    print(
        f"continuity_ok={row['continuity_ok']} completed={row['mission_completed']} "
        f"final_seq={row['final_seq']} max_alt={row['max_alt_m']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
