#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
PLUGIN_MAIN = PX4_ROOT / "Tools/simulation/gz/GZ_Plugins/liftdrag_advanced/main.cc"
PROBE_SRC = ROOT / "tools" / "allen_plugin_probe.cc"
GOLDEN = ROOT / "data" / "allen_cpp_golden.csv"
GOLDEN_META = ROOT / "data" / "allen_cpp_golden_meta.yaml"
FN_MARKER = ROOT / "tools" / ".allen_plugin_fn_sha256"
SYNC = ROOT / "sync_allen_probe_from_plugin.py"
sys.path.insert(0, str(ROOT))
from allen_model import thermal_w


def sync_probe() -> str:
    if not SYNC.is_file():
        raise RuntimeError(f"missing {SYNC}")
    if not PLUGIN_MAIN.is_file():
        raise RuntimeError(f"missing plugin source {PLUGIN_MAIN}")
    subprocess.run([sys.executable, str(SYNC)], check=True)
    return FN_MARKER.read_text(encoding="utf-8").strip()


def build_probe() -> Path:
    out = ROOT / "tools" / "allen_plugin_probe"
    if not PROBE_SRC.is_file():
        raise RuntimeError(f"missing {PROBE_SRC}; run sync_allen_probe_from_plugin.py")
    cmd = ["g++", "-O2", "-std=c++17", str(PROBE_SRC), "-o", str(out)]
    subprocess.run(cmd, check=True)
    return out


def sample_grid(n: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        rows.append(
            (
                float(rng.uniform(-500, 500)),
                float(rng.uniform(-500, 500)),
                float(rng.uniform(50, 1200)),
                float(rng.uniform(-200, 200)),
                float(rng.uniform(-200, 200)),
                float(rng.uniform(0, 120)),
                float(rng.uniform(0.5, 5.0)),
            )
        )
    return rows


def python_w(row) -> float:
    x, y, z, tx, ty, age, wi0 = row
    out = thermal_w(x, y, z, tx, ty, 1250.0, wi0, age, 120.0, True)
    return 0.0 if out is None else float(out[0])


def run_cpp_probe(rows) -> list[float]:
    probe = build_probe()
    payload = "\n".join(" ".join(f"{v:.9f}" for v in r) for r in rows)
    out = subprocess.run([str(probe)], input=payload, text=True, capture_output=True, check=True)
    return [float(line) for line in out.stdout.splitlines() if line.strip()]


def write_golden(rows, cpp_values, fn_sha: str, seed: int) -> None:
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    with GOLDEN.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "z", "tx", "ty", "age", "wi0", "w_cpp"])
        for row, w in zip(rows, cpp_values):
            writer.writerow([*row, w])
    GOLDEN_META.write_text(
        yaml.safe_dump(
            {
                "allen_plugin_fn_sha256": fn_sha,
                "n_points": len(rows),
                "seed": seed,
                "plugin_main": str(PLUGIN_MAIN),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def load_golden() -> list[tuple[tuple, float]]:
    if not GOLDEN.is_file():
        return []
    with GOLDEN.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        out = []
        for row in reader:
            key = (
                float(row["x"]), float(row["y"]), float(row["z"]),
                float(row["tx"]), float(row["ty"]),
                float(row["age"]), float(row["wi0"]),
            )
            out.append((key, float(row["w_cpp"])))
        return out


def load_meta() -> dict:
    if not GOLDEN_META.is_file():
        return {}
    return yaml.safe_load(GOLDEN_META.read_text(encoding="utf-8")) or {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-golden", action="store_true")
    parser.add_argument("-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    fn_sha = sync_probe()
    rows = sample_grid(args.n, args.seed)
    if args.write_golden:
        cpp = run_cpp_probe(rows)
        write_golden(rows, cpp, fn_sha, args.seed)
        print(f"wrote {GOLDEN} ({len(cpp)} points) fn_sha={fn_sha}")
        return 0
    golden = load_golden()
    if not golden:
        print(f"no {GOLDEN}; run --write-golden after sync")
        return 2
    meta = load_meta()
    meta_sha = meta.get("allen_plugin_fn_sha256")
    if not meta_sha or meta_sha != fn_sha:
        print(f"FAIL: golden meta sha {meta_sha} != current plugin fn {fn_sha}")
        print("Re-run: python3 verify_allen_plugin.py --write-golden")
        return 1
    keys = [k for k, _ in golden]
    cpp_fresh = run_cpp_probe(keys)
    stored = [w for _, w in golden]
    if len(cpp_fresh) != len(stored):
        print("FAIL: C++ probe output length mismatch")
        return 1
    stale = max(abs(a - b) for a, b in zip(cpp_fresh, stored))
    if stale > 1e-12:
        print(f"FAIL: golden w_cpp stale vs current probe (max {stale:.3e})")
        return 1
    py_diffs = [abs(python_w(k) - w) for k, w in zip(keys, cpp_fresh)]
    max_diff = max(py_diffs)
    print(f"plugin={PLUGIN_MAIN} points={len(py_diffs)} max_abs_py_cpp={max_diff:.3e} m/s")
    if max_diff > 1e-5:
        print("FAIL: allen_model.py diverges from plugin ComputeThermalW")
        return 1
    print("OK: allen_model matches live plugin probe; golden meta current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
