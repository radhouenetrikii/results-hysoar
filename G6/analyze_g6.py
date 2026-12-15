#!/usr/bin/env python3

from __future__ import annotations

import csv
import math
import random
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from g6_common import load_frozen

CFG = load_frozen()
EXP = Path(CFG["paths"]["experiments"])
OUT = EXP / "analysis"
FIG = OUT / "figures"
PHASES = ("glide", "thermal")
KEYS = ("companion_side", "px4", "a1_companion", "a2_companion", "mavsdk_server", "xrce_agent", "gz_sim", "g6_runner")
PER_KEY = ("cpu_s", "cpu_pct_one_core", "energy_attr_j", "rss_mean_mb", "minstr_per_s", "ipc", "task_clock_s")
STAT_METRICS = (
    "companion_side.minstr_per_s",
    "companion_side.cpu_pct_one_core",
    "companion_side.energy_j_per_min",
    "companion_side.rss_mean_mb",
    "px4.minstr_per_s",
    "px4.cpu_pct_one_core",
)


def quantiles(vals: list[float]) -> tuple[float, float, float]:
    v = sorted(x for x in vals if x is not None and math.isfinite(x))
    if not v:
        return (math.nan,) * 3

    def q(p: float) -> float:
        k = (len(v) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)

    return q(0.25), q(0.5), q(0.75)


def load_runs() -> list[dict]:
    rows = []
    for d in sorted((EXP / "runs").glob("G6_SITL_A?_RUN_??")):
        f = d / "run_summary.yaml"
        if not f.is_file():
            continue
        s = yaml.safe_load(f.read_text())
        rep = int(d.name[-2:])
        base = {"id": d.name, "arch": s["arch"], "rep": rep, "valid": s["valid"], "reasons": ";".join(s["reasons"])}
        for phase in PHASES:
            w = s["phases"].get(phase)
            if not w:
                continue
            row = dict(base, phase=phase, duration_s=w["duration_s"], alt_start_m=w["alt_start_m"],
                       alt_end_m=w["alt_end_m"], rapl_pkg_mean_w=w["rapl_pkg_mean_w"],
                       sys_mean_busy_cores=w["sys_mean_busy_cores"],
                       foreign_share=w.get("foreign_share", math.nan))
            for key in KEYS:
                for m in PER_KEY:
                    row[f"{key}.{m}"] = w[key].get(m, math.nan)
            row["companion_side.energy_j_per_min"] = 60.0 * w["companion_side"]["energy_attr_j"] / w["duration_s"]
            row["companion_side.cpu_s_per_min"] = 60.0 * w["companion_side"]["cpu_s"] / w["duration_s"]
            rows.append(row)
    return rows


def bootstrap_ci(vals: list[float], level: float) -> tuple[float, float]:
    a = CFG.get("analysis", {})
    n, rng = int(a.get("bootstrap_resamples", 10000)), random.Random(a.get("bootstrap_seed", 6))
    k = len(vals)
    reps = sorted(statistics.median(vals[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return reps[int((1 - level) / 2 * n)], reps[int((1 + level) / 2 * n) - 1]


def paired(metric: str, pairs: list[tuple[float, float]]) -> dict:
    pairs = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
    out: dict = {"n_pairs": len(pairs)}
    if not pairs:
        return out
    diff = [b - a for a, b in pairs]
    ratio = [b / a for a, b in pairs if a > 0]
    out["median_A1"] = statistics.median(a for a, _ in pairs)
    out["median_A2"] = statistics.median(b for _, b in pairs)
    out["median_diff_A2_minus_A1"] = statistics.median(diff)
    out["ci95_diff"] = list(bootstrap_ci(diff, 0.95))
    if ratio:
        out["median_ratio_A2_over_A1"] = statistics.median(ratio)
        out["ci95_ratio"] = list(bootstrap_ci(ratio, 0.95))
    try:
        from scipy.stats import wilcoxon as wx

        if len(pairs) >= 5:
            res = wx([b for _, b in pairs], [a for a, _ in pairs])
            out["wilcoxon_statistic"], out["wilcoxon_p"] = float(res.statistic), float(res.pvalue)
    except ImportError:
        pass
    margin = CFG.get("analysis", {}).get("equivalence_margin_pct_core")
    if margin is not None and metric.endswith("cpu_pct_one_core"):
        lo, hi = bootstrap_ci(diff, 0.90)
        out["equivalence"] = {"margin": float(margin), "ci90_diff": [lo, hi], "equivalent": -margin < lo and hi < margin}
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_runs()
    if not rows:
        print("no runs")
        return 1
    with (OUT / "g6_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    valid = [r for r in rows if r["valid"]]
    summary, stats = [], {}
    cols = ["duration_s", "companion_side.minstr_per_s", "companion_side.ipc", "companion_side.cpu_pct_one_core",
            "companion_side.cpu_s_per_min", "companion_side.energy_attr_j", "companion_side.energy_j_per_min",
            "companion_side.rss_mean_mb", "a1_companion.cpu_pct_one_core", "a2_companion.cpu_pct_one_core",
            "mavsdk_server.cpu_pct_one_core", "xrce_agent.cpu_pct_one_core", "a1_companion.minstr_per_s",
            "a2_companion.minstr_per_s", "mavsdk_server.minstr_per_s", "xrce_agent.minstr_per_s",
            "px4.minstr_per_s", "px4.cpu_pct_one_core", "px4.energy_attr_j", "gz_sim.cpu_pct_one_core",
            "rapl_pkg_mean_w", "sys_mean_busy_cores", "foreign_share"]
    for phase in PHASES:
        for arch in ("A1", "A2"):
            sel = [r for r in valid if r["phase"] == phase and r["arch"] == arch]
            row = {"phase": phase, "arch": arch, "n": len(sel)}
            for c in cols:
                q1, med, q3 = quantiles([r[c] for r in sel])
                row[f"{c}.median"], row[f"{c}.q1"], row[f"{c}.q3"] = med, q1, q3
            summary.append(row)
        stats[phase] = {}
        for c in STAT_METRICS:
            by = {(r["arch"], r["rep"]): r[c] for r in valid if r["phase"] == phase}
            reps = sorted({k for a, k in by if a == "A1"} & {k for a, k in by if a == "A2"})
            stats[phase][c] = paired(c, [(by[("A1", k)], by[("A2", k)]) for k in reps])
    with (OUT / "g6_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    (OUT / "g6_stats.yaml").write_text(yaml.safe_dump(stats, sort_keys=False))
    write_latex(summary)
    plot(valid)
    print(f"runs={len(rows)} valid={len(valid)} -> {OUT}")
    return 0


def fmt(row: dict, c: str, nd: int = 2) -> str:
    med, q1, q3 = row[f"{c}.median"], row[f"{c}.q1"], row[f"{c}.q3"]
    if not math.isfinite(med):
        return "--"
    f = f"{{:.{nd}f}}"
    return f"{f.format(med)} [{f.format(q1)}--{f.format(q3)}]".replace(".", "{,}")


def write_latex(summary: list[dict]) -> None:
    lines = []
    for row in summary:
        lines.append(
            f"{'Plané' if row['phase'] == 'glide' else 'Thermique'} & {row['arch']} & {row['n']} & "
            f"{fmt(row, 'duration_s', 0)} & {fmt(row, 'companion_side.minstr_per_s', 1)} & "
            f"{fmt(row, 'companion_side.cpu_pct_one_core')} & "
            f"{fmt(row, 'companion_side.energy_j_per_min')} & {fmt(row, 'companion_side.rss_mean_mb', 0)} & "
            f"{fmt(row, 'px4.minstr_per_s', 1)} \\\\"
        )
    (OUT / "g6_table_main.tex").write_text("\n".join(lines) + "\n")
    detail = []
    for row in summary:
        detail.append(
            f"{'Plané' if row['phase'] == 'glide' else 'Thermique'} & {row['arch']} & "
            f"{fmt(row, 'a1_companion.minstr_per_s', 1)} & {fmt(row, 'a2_companion.minstr_per_s', 1)} & "
            f"{fmt(row, 'mavsdk_server.minstr_per_s', 1)} & {fmt(row, 'xrce_agent.minstr_per_s', 1)} & "
            f"{fmt(row, 'foreign_share')} \\\\"
        )
    (OUT / "g6_table_processes.tex").write_text("\n".join(detail) + "\n")


def plot(valid: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    specs = [
        ("companion_side.minstr_per_s", "Instructions côté compagnon (M/s)"),
        ("companion_side.cpu_pct_one_core", "CPU côté compagnon (% d'un cœur)"),
        ("companion_side.energy_j_per_min", "Énergie attribuée (J/min)"),
        ("px4.minstr_per_s", "Instructions PX4 (M/s)"),
    ]
    for ax, (c, title) in zip(axes, specs):
        data, labels = [], []
        for phase in PHASES:
            for arch in ("A1", "A2"):
                data.append([r[c] for r in valid if r["phase"] == phase and r["arch"] == arch])
                labels.append(f"{arch}\n{'plané' if phase == 'glide' else 'thermique'}")
        ax.boxplot(data, labels=labels, showfliers=True)
        for i, d in enumerate(data, start=1):
            ax.scatter([i] * len(d), d, s=10, alpha=0.6)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "g6_resource_boxplots.pdf")
    fig.savefig(FIG / "g6_resource_boxplots.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
