
from __future__ import annotations

import csv
import math
from pathlib import Path

import yaml

from g6_common import load_frozen, read_events
from perf_counters import inherited_children
from perf_counters import parse as parse_perf
from resource_monitor import PROCESS_KEYS

PHASES = {
    "glide": ("glide_request", "glide_end"),
    "thermal": ("thermal_request", "thermal_end"),
}


def _event(events: list[dict], name: str) -> dict | None:
    return next((e for e in events if e["event"] == name), None)


def load_samples(path: Path) -> list[dict]:
    with path.open() as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def window_totals(samples: list[dict], t0: float, t1: float) -> dict:
    rows = [r for r in samples if t0 < r["wall_s"] <= t1]
    out = {"n_samples": len(rows), "duration_s": t1 - t0}
    busy = sum(r["sys_busy_cpu_s"] for r in rows)
    pkg = sum(r["rapl_pkg_j"] for r in rows)
    core = sum(r["rapl_core_j"] for r in rows)
    out["sys_busy_cpu_s"] = busy
    out["sys_mean_busy_cores"] = busy / out["duration_s"] if out["duration_s"] > 0 else math.nan
    out["rapl_pkg_j"] = pkg
    out["rapl_core_j"] = core
    out["rapl_pkg_mean_w"] = pkg / out["duration_s"] if out["duration_s"] > 0 else math.nan
    for k in PROCESS_KEYS:
        cpu = sum(r[f"{k}_cpu_s"] for r in rows)
        energy = sum(
            r["rapl_pkg_j"] * r[f"{k}_cpu_s"] / r["sys_busy_cpu_s"]
            for r in rows
            if r["sys_busy_cpu_s"] > 0
        )
        rss = [r[f"{k}_rss_b"] for r in rows if r[f"{k}_rss_b"] > 0]
        out[k] = {
            "cpu_s": cpu,
            "cpu_pct_one_core": 100.0 * cpu / out["duration_s"] if out["duration_s"] > 0 else math.nan,
            "rss_mean_mb": (sum(rss) / len(rss) / 1e6) if rss else 0.0,
            "energy_attr_j": energy,
        }
    out["comp_cpus_busy_s"] = sum(r.get("comp_cpus_busy_s", math.nan) for r in rows)
    return out


def perf_totals(perf_rows: list[dict], key: str, t0: float, t1: float, duration: float) -> dict:
    sel = [r for r in perf_rows if r["key"] == key and t0 < r["wall"] <= t1]
    if not sel:
        return {m: math.nan for m in PERF_SUM + ("ipc", "perf_min_enabled_pct")} | {"perf_intervals": 0}
    tot: dict[str, float] = {}
    for r in sel:
        tot[r["event"]] = tot.get(r["event"], 0.0) + r["value"]
    instr = tot.get("instructions:u", 0.0) + tot.get("instructions:k", 0.0)
    cycles = tot.get("cycles:u", 0.0) + tot.get("cycles:k", 0.0)
    pct = [r["pct_enabled"] for r in sel if r["event"] != "task-clock" and math.isfinite(r["pct_enabled"])]
    return {
        "perf_intervals": len({round(r["wall"], 1) for r in sel}),
        "instructions_u": tot.get("instructions:u", 0.0),
        "instructions_k": tot.get("instructions:k", 0.0),
        "instructions": instr,
        "cycles": cycles,
        "task_clock_s": tot.get("task-clock", 0.0) / 1e3,
        "minstr_per_s": instr / duration / 1e6 if duration > 0 else math.nan,
        "ipc": instr / cycles if cycles > 0 else math.nan,
        "perf_min_enabled_pct": min(pct) if pct else math.nan,
    }


PERF_SUM = ("instructions_u", "instructions_k", "instructions", "cycles", "task_clock_s", "minstr_per_s")


def analyze_run(run_dir: Path, arch: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_frozen()
    events = read_events(run_dir / "companion_events.csv")
    samples_path = run_dir / "resource_samples.csv"
    result = {"arch": arch, "valid": True, "reasons": [], "phases": {}}
    if any(e["event"] == "invalid" for e in events):
        result["valid"] = False
        result["reasons"] += [e["detail"] for e in events if e["event"] == "invalid"]
    if not samples_path.is_file():
        result["valid"] = False
        result["reasons"].append("no_resource_samples")
        return result
    samples = load_samples(samples_path)
    perf_rows = parse_perf(run_dir)
    children = inherited_children(run_dir)
    counted = "_RUN_" in run_dir.name
    host = cfg.get("host", {})
    side = cfg["measurement"]["companion_side"][arch]
    for phase, (start, end) in PHASES.items():
        a, b = _event(events, start), _event(events, end)
        if a is None or b is None:
            result["valid"] = False
            result["reasons"].append(f"missing_{phase}_window")
            continue
        t0, t1 = float(a["wall_s"]), float(b["wall_s"])
        w = window_totals(samples, t0, t1)
        w["alt_start_m"] = float(a["alt_m"]) if a["alt_m"] else math.nan
        w["alt_end_m"] = float(b["alt_m"]) if b["alt_m"] else math.nan
        w["companion_side"] = {
            "keys": list(side),
            "cpu_s": sum(w[k]["cpu_s"] for k in side),
            "cpu_pct_one_core": sum(w[k]["cpu_pct_one_core"] for k in side),
            "rss_mean_mb": sum(w[k]["rss_mean_mb"] for k in side),
            "energy_attr_j": sum(w[k]["energy_attr_j"] for k in side),
        }
        for k in PROCESS_KEYS:
            w[k].update(perf_totals(perf_rows, k, t0, t1, w["duration_s"]))
        for script, child in children.items():
            s, c = w[script], w[child]
            for m in PERF_SUM:
                s[m] -= c[m]
            s["ipc"] = s["instructions"] / s["cycles"] if s["cycles"] > 0 else math.nan
            s["perf_child_subtracted"] = child
        cs = w["companion_side"]
        for m in PERF_SUM:
            cs[m] = sum(w[k][m] for k in side)
        cs["ipc"] = cs["instructions"] / cs["cycles"] if cs["cycles"] > 0 else math.nan
        cs["perf_min_enabled_pct"] = min((w[k]["perf_min_enabled_pct"] for k in side), default=math.nan)
        busy = w["comp_cpus_busy_s"]
        w["foreign_on_comp_cpus_s"] = max(0.0, busy - cs["cpu_s"]) if math.isfinite(busy) else math.nan
        w["foreign_share"] = w["foreign_on_comp_cpus_s"] / busy if math.isfinite(busy) and busy > 0 else math.nan
        if perf_rows and any(w[k]["perf_intervals"] == 0 for k in side):
            result["reasons"].append(f"{phase}_perf_missing")
            if counted:
                result["valid"] = False
        if counted and host.get("require_prepared", True) and not perf_rows:
            result["valid"] = False
            result["reasons"].append(f"{phase}_no_perf")
        if w["foreign_share"] > host.get("max_foreign_share", 1.0):
            result["reasons"].append(f"{phase}_foreign_share_{w['foreign_share']:.2f}")
        if not math.isfinite(w["rapl_pkg_j"]):
            result["reasons"].append(f"{phase}_rapl_unavailable")
        result["phases"][phase] = w
    return result


def write_run_outputs(run_dir: Path, result: dict) -> None:
    (run_dir / "run_summary.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    with (run_dir / "windows.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "phase", "key", "cpu_s", "cpu_pct_one_core", "rss_mean_mb", "energy_attr_j", "duration_s",
            "minstr_per_s", "instructions", "ipc", "task_clock_s",
        ])
        for phase, data in result["phases"].items():
            for key in list(PROCESS_KEYS) + ["companion_side"]:
                d = data[key]
                w.writerow([
                    phase, key, f"{d['cpu_s']:.4f}", f"{d['cpu_pct_one_core']:.4f}",
                    f"{d['rss_mean_mb']:.2f}", f"{d['energy_attr_j']:.4f}", f"{data['duration_s']:.2f}",
                    f"{d['minstr_per_s']:.3f}", f"{d['instructions']:.0f}", f"{d['ipc']:.3f}",
                    f"{d['task_clock_s']:.3f}",
                ])
