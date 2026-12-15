#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "g3_frozen.yaml"
RUNS = ROOT.parent / "experiments" / "G3" / "runs"
OUT = ROOT.parent / "experiments" / "G3" / "result"
REQUIRED = (
    "px4_commit",
    "px4_src_diff_sha256",
    "px4_binary_sha256",
    "px4_working_tree_diff_sha256",
)


def firmware_identity_mismatches(ident, got: dict[str, str]) -> list[str]:
    if not isinstance(ident, dict) or not ident:
        return ["firmware_identity missing"]
    mismatches = []
    for key in REQUIRED:
        expected = ident.get(key)
        if not expected:
            mismatches.append(f"{key} missing from firmware_identity")
            continue
        value = got.get(key) or ""
        if not value:
            mismatches.append(f"{key} missing from this run")
        elif value != expected:
            mismatches.append(f"{key} {value} != frozen {expected}")
    return mismatches


def parse_versions(path: Path) -> dict[str, str]:
    rec: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            rec[key] = value
    return rec


def main() -> int:
    cfg = yaml.safe_load(FROZEN.read_text(encoding="utf-8"))
    ident = cfg.get("firmware_identity")
    if not isinstance(ident, dict) or not ident:
        print("ERROR: g3_frozen.yaml has no firmware_identity")
        return 1
    missing_ref = [key for key in REQUIRED if not ident.get(key)]
    if missing_ref:
        print("ERROR: firmware_identity missing keys:", ", ".join(missing_ref))
        return 1

    rows = []
    mismatches = []
    for directory in sorted(p for p in RUNS.iterdir() if p.is_dir() and "_RUN_" in p.name):
        versions_path = directory / "versions.txt"
        if not versions_path.is_file():
            print(f"ERROR: missing {versions_path}")
            return 1
        versions = parse_versions(versions_path)
        diff_path = directory / "px4_working_tree.diff"
        diff_sha = hashlib.sha256(diff_path.read_bytes()).hexdigest() if diff_path.is_file() else ""
        got = {
            "px4_commit": versions.get("px4_head", ""),
            "px4_src_diff_sha256": versions.get("px4_src_diff_sha256", ""),
            "px4_binary_sha256": versions.get("px4_binary_sha256", ""),
            "px4_working_tree_diff_sha256": versions.get("px4_working_tree_diff_sha256", "") or diff_sha,
        }
        row = {"id": directory.name, **got, "px4_binary_mtime_utc": versions.get("px4_binary_mtime_utc", "")}
        problems = firmware_identity_mismatches(ident, got)
        row["match_frozen"] = "true" if not problems else "false"
        rows.append(row)
        if problems:
            mismatches.append(directory.name)

    if not rows:
        print("ERROR: no counted G3 runs found")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "g3_firmware_identity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    unique = {tuple(r[key] for key in REQUIRED) for r in rows}
    print(f"runs={len(rows)} unique_firmware={len(unique)} mismatches={len(mismatches)}")
    if len(unique) != 1:
        print("ERROR: counted runs do not share a single firmware identity")
        return 1
    if mismatches:
        print("MISMATCH", ", ".join(mismatches))
        return 1
    print("all counted runs match frozen firmware_identity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
