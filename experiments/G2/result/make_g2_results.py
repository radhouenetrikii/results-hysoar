
from __future__ import annotations

import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/radhouene/Documents/results_vf/experiments/G2/campaign_2026-10-13")
RUNS = ROOT / "runs"
OUT = ROOT / "result"
FIG = OUT / "figures"
TEX = OUT / "tables"
REPORT_FIG = Path("/home/radhouene/Downloads/hysoar_v3/experiments_and_results/figures/g2")
PHASES = (("growing", 0.0, 30.0), ("stable", 30.0, 90.0), ("fading", 90.0, 120.0))

CONFIGS = [
    "T1", "T2", "T3", "T4", "T5", "T6",
    "B_UNDER_R", "B_EXACT_R", "B_OVER_R",
    "B_UNDER_V", "B_EXACT_V", "B_OVER_V",
]
MAIN_CONFIGS = CONFIGS[:6]
FIELD_SEGMENTS = ("growing", "stable", "fading")
CONFIG_COLOR = {
    "T1": "#7f7f7f", "T2": "#bcbd22", "T3": "#1f77b4",
    "T4": "#ff7f0e", "T5": "#2ca02c", "T6": "#d62728",
    "B_UNDER_R": "#9467bd", "B_EXACT_R": "#8c564b", "B_OVER_R": "#e377c2",
    "B_UNDER_V": "#17becf", "B_EXACT_V": "#aec7e8", "B_OVER_V": "#393b79",
}
SEGMENT_MARKER = {"growing": "^", "stable": "o", "fading": "s"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.35,
    }
)


def fnum(value, default=None):
    if value in (None, "", "nan", "NaN"):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def truth(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_dirs() -> list[Path]:
    out = []
    for path in sorted(RUNS.glob("G2_SITL_*_RUN_*")):
        status = path / "run_status.txt"
        if not status.exists() or not status.read_text().startswith("COMPLETE"):
            continue
        if not (path / "metrics.csv").exists():
            continue
        metrics = read_csv(path / "metrics.csv")
        if metrics and truth(metrics[0].get("valid")):
            out.append(path)
    return out


def px4_hash(path: Path) -> str:
    for line in (path / "versions.txt").read_text().splitlines():
        if line.startswith("px4_binary_sha256="):
            return line.split("=", 1)[1][:8]
    return "?"


def load_runs() -> list[dict]:
    out = []
    for path in run_dirs():
        metric = read_csv(path / "metrics.csv")[0]
        config = metric["config"]
        radius = read_csv(path / "radius_windows.csv")
        allen = read_csv(path / "allen_segments.csv")
        windows = {row["label"]: row for row in read_csv(path / "windows.csv")}
        out.append(
            {
                "id": metric["id"],
                "path": path,
                "config": config,
                "rep": int(metric["repetition"]),
                "metric": metric,
                "radius": radius,
                "allen": allen,
                "windows": windows,
                "px4": px4_hash(path),
            }
        )
    order = {name: i for i, name in enumerate(CONFIGS)}
    return sorted(out, key=lambda r: (order[r["config"]], r["rep"]))


def field_points(runs: list[dict]) -> list[dict]:
    out = []
    for run in runs:
        for row in run["allen"]:
            if row.get("kind") != "thermal" or row.get("segment") not in FIELD_SEGMENTS:
                continue
            measured = fnum(row.get("w_hat_m_s"))
            expected = fnum(row.get("w_allen_m_s"))
            if measured is None or expected is None:
                continue
            out.append(
                {
                    "run": run["id"],
                    "config": run["config"],
                    "rep": run["rep"],
                    "column": row["label"],
                    "segment": row["segment"],
                    "w_allen": expected,
                    "w_hat": measured,
                    "error": measured - expected,
                }
            )
    return out


def radius_points(runs: list[dict], thermal_only=False) -> list[dict]:
    out = []
    for run in runs:
        for row in run["radius"]:
            if thermal_only and row.get("kind") != "thermal":
                continue
            applied = fnum(row.get("r_applied_m"))
            expected = fnum(row.get("r_expected_m"))
            if not truth(row.get("admitted")) or applied is None or expected is None:
                continue
            out.append(
                {
                    "run": run["id"],
                    "config": run["config"],
                    "rep": run["rep"],
                    "label": row["label"],
                    "kind": row["kind"],
                    "t_request": fnum(row.get("t_request_s")),
                    "r_cmd": fnum(row.get("r_cmd_m")),
                    "r_min_entry": fnum(row.get("r_min_entry_m")),
                    "r_expected": expected,
                    "r_applied": applied,
                    "error": applied - expected,
                    "v_min": fnum(row.get("v_min_tas_m_s")),
                    "valid": truth(row.get("window_valid")),
                    "safety_exit": row.get("safety_exit_cause", "") not in ("", "0"),
                }
            )
    return out


def window_outcomes(run: dict) -> list[dict]:
    radius = {row["label"]: row for row in run["radius"]}
    out = []
    for label, win in run["windows"].items():
        if win.get("kind") != "thermal":
            continue
        rad = radius.get(label, {})
        admitted = truth(rad.get("admitted"))
        safety = rad.get("safety_exit_cause", "") not in ("", "0")
        born = fnum(win.get("birth_sim_s")) is not None
        maintained = truth(rad.get("window_valid"))
        if not admitted:
            outcome = "not_admitted"
        elif maintained:
            outcome = "maintained"
        elif truth(rad.get("orbit_lost")):
            outcome = "orbit_lost"
        elif safety and not born:
            outcome = "exit_before_birth"
        elif safety:
            outcome = "exit_after_birth"
        else:
            outcome = "other"
        out.append({"run": run["id"], "config": run["config"], "label": label, "outcome": outcome,
                    "v_min": fnum(rad.get("v_min_tas_m_s"))})
    seen = {o["label"] for o in out}
    for label in ("C1", "C2", "C3", "C4", "C5"):
        if label not in seen:
            out.append({"run": run["id"], "config": run["config"], "label": label,
                        "outcome": "not_reached", "v_min": None})
    return out


def phase_mean(age, values, lo, hi):
    mask = (age >= lo) & (age < hi) & np.isfinite(values)
    if mask.sum() < 3:
        return math.nan
    return float(np.mean(values[mask]))


def lifecycle_windows(runs: list[dict]) -> list[dict]:
    out = []
    for run in runs:
        traces = defaultdict(list)
        for row in read_csv(run["path"] / "allen_trace.csv"):
            traces[row["window"]].append(row)
        valid = {row["label"] for row in run["radius"] if truth(row.get("window_valid"))}
        for label, win in run["windows"].items():
            if win.get("kind") != "thermal" or label not in valid:
                continue
            birth = fnum(win.get("birth_sim_s"))
            wi = fnum(win.get("wi_m_s"))
            rows = traces.get(label, [])
            if birth is None or not wi or not rows:
                continue
            age = np.array([fnum(r["sim_t_s"], np.nan) - birth for r in rows], dtype=float)
            allen = np.array([fnum(r["w_allen_m_s"], np.nan) for r in rows], dtype=float)
            what = np.array([fnum(r["w_hat_turn_avg_m_s"], np.nan) for r in rows], dtype=float)
            order = np.argsort(age)
            age, allen, what = age[order], allen[order], what[order]
            rec = {"run": run["id"], "config": run["config"], "label": label, "wi": wi}
            for name, lo, hi in PHASES:
                rec[f"fa_{name}"] = phase_mean(age, allen, lo, hi) / wi
                rec[f"fw_{name}"] = phase_mean(age, what, lo, hi) / wi
            rec["post_w_hat"] = phase_mean(age, what, 120.0, 130.0)
            life = (age >= 0) & (age <= 120) & np.isfinite(allen)
            inside = life[:-1] & life[1:] & (np.diff(age) < 0.5)
            jumps = np.abs(np.diff(allen))[inside]
            dt = np.diff(age)[inside]
            rec["max_jump"] = float(np.max(jumps)) if len(jumps) else math.nan
            rec["ramp_step"] = wi / 30.0 * float(np.median(dt)) if len(dt) else math.nan
            rec["complete"] = all(math.isfinite(rec[f"fw_{n}"]) and math.isfinite(rec[f"fa_{n}"])
                                  for n, _, _ in PHASES)
            out.append(rec)
    return out


def aggregate_field(points: list[dict]) -> dict:
    x = np.array([p["w_allen"] for p in points], dtype=float)
    y = np.array([p["w_hat"] for p in points], dtype=float)
    if len(x) < 2:
        return {"n": len(x), "bias": None, "rmse": None, "slope": None, "intercept": None}
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "n": len(x),
        "bias": float(np.mean(y - x)),
        "rmse": float(np.sqrt(np.mean((y - x) ** 2))),
        "slope": float(slope),
        "intercept": float(intercept),
    }


def cluster_bootstrap_field(points: list[dict], n_boot=10000, seed=2200) -> dict:
    grouped = defaultdict(list)
    for point in points:
        grouped[point["run"]].append(point)
    names = sorted(grouped)
    if len(names) < 2:
        return {key: (None, None) for key in ("bias", "rmse", "slope", "intercept")}
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(n_boot):
        selected = rng.choice(names, size=len(names), replace=True)
        sample = [point for name in selected for point in grouped[name]]
        stats = aggregate_field(sample)
        for key in ("bias", "rmse", "slope", "intercept"):
            samples[key].append(stats[key])
    return {
        key: (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        for key, vals in samples.items()
    }


def med_iqr(values) -> tuple[float | None, float | None, float | None]:
    values = np.array([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if not len(values):
        return None, None, None
    return (
        float(np.median(values)),
        float(np.percentile(values, 25)),
        float(np.percentile(values, 75)),
    )


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def figure_allen(runs: list[dict]) -> dict:
    points = field_points(runs)
    stats = aggregate_field(points)
    ci = cluster_bootstrap_field(points)
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    for segment in FIELD_SEGMENTS:
        for config in CONFIGS:
            selected = [p for p in points if p["segment"] == segment and p["config"] == config]
            if not selected:
                continue
            ax.scatter(
                [p["w_allen"] for p in selected],
                [p["w_hat"] for p in selected],
                marker=SEGMENT_MARKER[segment],
                color=CONFIG_COLOR[config],
                s=30,
                alpha=0.82,
                edgecolor="white",
                linewidth=0.45,
            )
    lim = (-0.05, max(5.0, max(max(p["w_allen"], p["w_hat"]) for p in points) + 0.25))
    grid = np.linspace(*lim, 200)
    ax.plot(grid, grid, color="#444444", ls="--", lw=1.1, label="droite idéale $y=x$")
    ax.plot(
        grid,
        stats["slope"] * grid + stats["intercept"],
        color="#d62728",
        lw=1.4,
        label=f"régression $y={stats['slope']:.3f}x{stats['intercept']:+.3f}$",
    )
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$w_{\mathrm{Allen}}$ au point UAV (m/s)")
    ax.set_ylabel(r"$\hat w=\dot e-\dot e_{\mathrm{ref}}$ (m/s)")
    ax.set_title("G2 — cohérence du champ Allen, segments valides")
    ax.text(
        0.03,
        0.97,
        f"$n={stats['n']}$ segments, {len(set(p['run'] for p in points))} missions\n"
        f"biais = {stats['bias']:+.3f} m/s "
        f"[{ci['bias'][0]:+.3f} ; {ci['bias'][1]:+.3f}]\n"
        f"RMSE = {stats['rmse']:.3f} m/s "
        f"[{ci['rmse'][0]:.3f} ; {ci['rmse'][1]:.3f}]",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.94),
    )
    handles = [
        plt.Line2D([], [], marker=SEGMENT_MARKER[s], ls="", color="#555555", label=s)
        for s in FIELD_SEGMENTS
    ]
    handles += [
        plt.Line2D([], [], marker="o", ls="", color=CONFIG_COLOR[c], label=c)
        for c in CONFIGS
        if any(p["config"] == c for p in points)
    ]
    handles += [
        plt.Line2D([], [], color="#444444", ls="--", label="droite idéale"),
        plt.Line2D([], [], color="#d62728", label="régression"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=2, framealpha=0.94, fontsize=6.5)
    fig.tight_layout()
    save(fig, "g2_allen")
    return {**stats, **{f"{k}_ci_lo": v[0] for k, v in ci.items()}, **{f"{k}_ci_hi": v[1] for k, v in ci.items()}}


def figure_radius(runs: list[dict]) -> dict:
    representative = next(r for r in runs if r["config"] == "T3" and r["rep"] == 1)
    rep = []
    for row in representative["radius"]:
        if truth(row.get("admitted")):
            rep.append(
                {
                    "label": row["label"],
                    "t": fnum(row["t_request_s"]),
                    "cmd": fnum(row["r_cmd_m"]),
                    "rmin": fnum(row["r_min_entry_m"]),
                    "expected": fnum(row["r_expected_m"]),
                    "applied": fnum(row["r_applied_m"]),
                }
            )
    points = radius_points(runs)
    thermal = [p for p in points if p["kind"] == "thermal"]
    errors = np.array([p["error"] for p in points], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    x = np.arange(len(rep))
    ax.plot(x, [p["cmd"] for p in rep], "o--", color="#1f77b4", label="$r_{cmd}$")
    ax.plot(x, [p["rmin"] for p in rep], "s--", color="#ff7f0e", label="$r_{min,entrée}$")
    ax.plot(x, [p["expected"] for p in rep], color="#555555", lw=1.2, label="$r_{attendu}$")
    ax.scatter(x, [p["applied"] for p in rep], marker="x", color="#d62728", s=38, label="$r_{appliqué}$", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([p["label"] for p in rep], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Rayon (m)")
    ax.set_title("a) T3 RUN_01 — séquence des orbites")
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.94)

    ax = axes[1]
    for config in CONFIGS:
        selected = [p for p in thermal if p["config"] == config]
        if selected:
            ax.scatter(
                [p["r_expected"] for p in selected],
                [p["r_applied"] for p in selected],
                color=CONFIG_COLOR[config],
                label=config,
                s=25,
                alpha=0.8,
                edgecolor="white",
                lw=0.4,
            )
    hi = max(max(p["r_expected"], p["r_applied"]) for p in thermal) + 2
    lo = min(min(p["r_expected"], p["r_applied"]) for p in thermal) - 2
    ax.plot([lo, hi], [lo, hi], color="#444444", ls="--", lw=1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\max(r_{cmd},r_{min,entrée})$ (m)")
    ax.set_ylabel(r"$r_{appliqué}$ (m)")
    ax.set_title(f"b) Toutes les orbites thermiques admises ($n={len(thermal)}$)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.2, framealpha=0.94)
    fig.suptitle(
        "G2 — rayon demandé, rayon minimal dynamique et rayon appliqué\n"
        f"écart appliqué−attendu : médiane {(np.median(errors) if abs(np.median(errors)) >= 5e-4 else 0.0):.3f} m, "
        f"max |écart| {np.max(np.abs(errors)):.3f} m",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "g2_rayons")
    return {
        "n_orbits_admitted": len(points),
        "n_thermal_admitted": len(thermal),
        "error_median_m": float(np.median(errors)),
        "error_rmse_m": float(np.sqrt(np.mean(errors**2))),
        "error_max_abs_m": float(np.max(np.abs(errors))),
        "n_below_rmin_entry": int(sum(p["r_applied"] + 1e-3 < p["r_min_entry"] for p in points)),
    }


def lifecycle_factor(age_s: np.ndarray) -> np.ndarray:
    age_s = np.asarray(age_s, dtype=float)
    out = np.zeros_like(age_s)
    growing = (age_s >= 0) & (age_s < 30)
    stable = (age_s >= 30) & (age_s < 90)
    fading = (age_s >= 90) & (age_s <= 120)
    out[growing] = age_s[growing] / 30.0
    out[stable] = 1.0
    out[fading] = (120.0 - age_s[fading]) / 30.0
    return np.clip(out, 0.0, 1.0)


def figure_lifecycle(runs: list[dict]):
    run = next(r for r in runs if r["config"] == "T3" and r["rep"] == 1)
    windows = read_csv(run["path"] / "windows.csv")
    target = next(row for row in windows if row["label"] == "C3")
    birth = fnum(target["birth_sim_s"])
    trace = read_csv(run["path"] / "allen_trace.csv")
    rows = [row for row in trace if row.get("window") == "C3"]
    age = np.array([fnum(row["sim_t_s"]) - birth for row in rows], dtype=float)
    altitude = np.array([fnum(row["alt_m"]) for row in rows], dtype=float)
    w_allen = np.array([fnum(row["w_allen_m_s"], np.nan) for row in rows], dtype=float)
    w_hat = np.array([fnum(row["w_hat_turn_avg_m_s"], np.nan) for row in rows], dtype=float)
    wi = 3.0
    factor = lifecycle_factor(age)
    alt0 = float(altitude[np.argmin(np.abs(age))])

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
    axes[0].plot(age, factor, color="#1f77b4", lw=1.5, label="facteur de cycle")
    axes[0].plot(age, wi * factor, color="#ff7f0e", lw=1.2, label=r"$w_i\times$ facteur (cœur)")
    axes[0].set_ylabel("Facteur / m/s")
    axes[0].set_ylim(-0.1, 3.25)
    axes[0].legend(loc="upper right", ncol=2, framealpha=0.94)

    axes[1].plot(age, w_allen, color="#d62728", lw=1.0, label=r"$w_{\mathrm{Allen}}$ au point UAV")
    axes[1].plot(age, w_hat, color="#2ca02c", lw=1.1, label=r"$\hat w$ moyenné sur un tour")
    axes[1].axhline(0.0, color="#777777", ls=":", lw=0.8)
    axes[1].set_ylabel("Ascendance (m/s)")
    axes[1].legend(loc="upper right", framealpha=0.94)

    axes[2].plot(age, altitude - alt0, color="#9467bd", lw=1.1)
    axes[2].set_ylabel(r"$h-h_{\mathrm{naissance}}$ (m)")
    axes[2].set_xlabel("Âge de la colonne C3 (s)")
    axes[2].set_xlim(-40, 160)
    for ax in axes:
        for x, label in ((0, "naissance"), (30, "stable"), (90, "déclin"), (120, "expiration")):
            ax.axvline(x, color="#555555", ls="--", lw=0.8)
            if ax is axes[0]:
                ax.text(x, 1.02, label, transform=ax.get_xaxis_transform(), rotation=90, va="bottom", ha="right", fontsize=6.5)
        ax.axvspan(0, 30, color="#9ecae1", alpha=0.12)
        ax.axvspan(30, 90, color="#a1d99b", alpha=0.12)
        ax.axvspan(90, 120, color="#fdae6b", alpha=0.12)
    fig.suptitle("G2 — cycle de vie représentatif, T3 RUN_01, colonne C3 ($w_i=3$ m/s)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "g2_cycle_vie")


def config_summary(runs: list[dict]) -> list[dict]:
    rows = []
    for config in CONFIGS:
        selected = [run for run in runs if run["config"] == config]
        if not selected:
            continue
        metrics = [run["metric"] for run in selected]
        radius = radius_points(selected, thermal_only=True)
        fields = field_points(selected)
        field = aggregate_field(fields)
        valid_columns = sum(int(float(m["n_columns_valid"])) for m in metrics)
        planned_columns = sum(int(float(m["n_columns_planned"])) for m in metrics)
        admitted = len(radius)
        safety = sum(bool(p["safety_exit"]) for p in radius)
        r_applied_med, r_applied_q1, r_applied_q3 = med_iqr([p["r_applied"] for p in radius])
        v_min_med, v_min_q1, v_min_q3 = med_iqr([p["v_min"] for p in radius])
        first = metrics[0]
        rows.append(
            {
                "config": config,
                "n_runs": len(selected),
                "eas_m_s": fnum(first["eas_m_s"]),
                "bank_deg": fnum(first["bank_deg"]),
                "r_min_cmd_m": fnum(first["r_min_cmd_m"]),
                "r_cmd_m": fnum(first["r_cmd_m"]),
                "thermal_admitted": admitted,
                "thermal_planned": planned_columns,
                "columns_valid": valid_columns,
                "thermal_safety_exits": safety,
                "r_applied_median_m": r_applied_med,
                "r_applied_q1_m": r_applied_q1,
                "r_applied_q3_m": r_applied_q3,
                "v_min_median_m_s": v_min_med,
                "v_min_q1_m_s": v_min_q1,
                "v_min_q3_m_s": v_min_q3,
                "n_field_segments": field["n"],
                "w_bias_m_s": field["bias"],
                "w_rmse_m_s": field["rmse"],
                "w_slope": field["slope"],
            }
        )
    return rows


def write_csvs(runs: list[dict], allen_stats: dict, radius_stats: dict) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = config_summary(runs)
    with (OUT / "g2_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    run_rows = []
    for run in runs:
        metric = run["metric"]
        run_rows.append(
            {
                "id": run["id"],
                "config": run["config"],
                "rep": run["rep"],
                "valid": metric["valid"],
                "n_admitted": metric["n_admitted"],
                "n_columns_valid": metric["n_columns_valid"],
                "n_safety_exits": metric["n_safety_exits"],
                "w_bias_m_s": metric["w_bias_m_s"],
                "w_rmse_m_s": metric["w_rmse_m_s"],
                "w_slope": metric["w_slope"],
                "r_applied_minus_expected_min": metric["r_applied_minus_expected_min"],
                "r_applied_minus_expected_max": metric["r_applied_minus_expected_max"],
                "mission_continued": metric["mission_continued"],
            }
        )
    with (OUT / "g2_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)

    overall = [{"family": "allen", **allen_stats}, {"family": "radius", **radius_stats}]
    keys = sorted({key for row in overall for key in row})
    with (OUT / "g2_overall.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(overall)
    return summaries


def copy_to_report():
    REPORT_FIG.mkdir(parents=True, exist_ok=True)
    for path in list(FIG.glob("g2_*.pdf")) + list(FIG.glob("g2_*.png")):
        shutil.copy2(path, REPORT_FIG / path.name)


def print_results(runs: list[dict], summaries: list[dict], allen: dict, radius: dict):
    print(f"valid missions: {sum(truth(r['metric']['valid']) for r in runs)}/{len(runs)}")
    print("ALLEN", allen)
    print("RADIUS", radius)
    print("CONFIG | n | admitted/planned | valid | safety | r_applied med[IQR] | Vmin med[IQR] | bias | RMSE")
    for row in summaries:
        def miq(name, nd=2):
            values = (row[name], row[name.replace("median", "q1")], row[name.replace("median", "q3")])
            return "—" if values[0] is None else f"{values[0]:.{nd}f} [{values[1]:.{nd}f}–{values[2]:.{nd}f}]"
        bias = "—" if row["w_bias_m_s"] is None else f"{row['w_bias_m_s']:+.3f}"
        rmse = "—" if row["w_rmse_m_s"] is None else f"{row['w_rmse_m_s']:.3f}"
        print(
            f"{row['config']} | {row['n_runs']} | {row['thermal_admitted']}/{row['thermal_planned']} | "
            f"{row['columns_valid']}/{row['thermal_planned']} | {row['thermal_safety_exits']} | "
            f"{miq('r_applied_median_m')} | {miq('v_min_median_m_s')} | {bias} | {rmse}"
        )


def tex_num(value, nd=2, sign=False):
    if value is None or not math.isfinite(value):
        return "---"
    if sign and round(value, nd) == 0:
        value = 0.0
    text = f"{abs(value):.{nd}f}".replace(".", ",")
    if value < 0 and round(abs(value), nd) > 0:
        return r"\(-\)" + text
    return ("+" if sign and value > 0 else "") + text


def tex_config(config: str) -> str:
    return config.replace("_", r"\_")


def write_tex_tables(runs: list[dict], outcomes: list[dict], cycles: list[dict]):
    TEX.mkdir(parents=True, exist_ok=True)
    rayon, allen, cycle, bilan = [], [], [], []
    for config in CONFIGS:
        sel = [r for r in runs if r["config"] == config]
        if not sel:
            continue
        if config == "B_UNDER_R":
            for rows in (rayon, allen, cycle, bilan):
                rows.append(r"\midrule")
        out = [o for o in outcomes if o["config"] == config and o["outcome"] != "not_reached"]
        n_plan = len(out)
        count = lambda kind: sum(o["outcome"] == kind for o in out)
        n_adm = n_plan - count("not_admitted")
        rad = radius_points(sel, thermal_only=True)
        err = np.array([p["error"] for p in rad], dtype=float)
        exp_m, exp_q1, exp_q3 = med_iqr([p["r_expected"] for p in rad])
        app_m, app_q1, app_q3 = med_iqr([p["r_applied"] for p in rad])
        n_exit = count("exit_before_birth") + count("exit_after_birth") + count("other") + count("orbit_lost")
        rayon.append(
            f"{tex_config(config)} & {n_adm}/{n_plan} & {count('maintained')}/{n_plan} & {n_exit} & "
            f"{tex_num(fnum(sel[0]['metric']['r_cmd_m']))} & "
            f"{tex_num(exp_m)} [{tex_num(exp_q1)}--{tex_num(exp_q3)}] & "
            f"{tex_num(app_m)} [{tex_num(app_q1)}--{tex_num(app_q3)}] & "
            f"{tex_num(float(np.mean(err)), 3, True)} & {tex_num(float(np.sqrt(np.mean(err**2))), 3)} \\\\"
        )
        bilan.append(
            f"{tex_config(config)} & {n_plan} & {n_adm} & {count('maintained')} & "
            f"{count('exit_before_birth') + count('other')} & {count('exit_after_birth')} & {count('orbit_lost')} \\\\"
        )
        fld = aggregate_field(field_points(sel))
        n_runs_field = len({p["run"] for p in field_points(sel)})
        allen.append(
            f"{tex_config(config)} & {fld['n']} & {n_runs_field} & "
            f"{tex_num(fld['bias'], 3, True) if fld['n'] else '---'} & "
            f"{tex_num(fld['rmse'], 3) if fld['n'] else '---'} \\\\"
        )
        cyc = [c for c in cycles if c["config"] == config]
        full = [c for c in cyc if c["complete"]]
        cells = []
        for name, _, _ in PHASES:
            fa = round(float(np.median([c[f"fa_{name}"] for c in full])), 2) if full else None
            fw = round(float(np.median([c[f"fw_{name}"] for c in full])), 2) if full else None
            cells += [tex_num(fa), tex_num(fw), tex_num(None if fa is None else fw - fa, 2, True)]
        cycle.append(f"{tex_config(config)} & {len(cyc)} & {len(full)} & " + " & ".join(cells) + r" \\")
    for name, rows in (("rayon", rayon), ("allen", allen), ("cycle", cycle), ("bilan", bilan)):
        (TEX / f"g2_{name}_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_lifecycle_csv(cycles: list[dict]):
    with (OUT / "g2_cycle_windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cycles[0]))
        writer.writeheader()
        writer.writerows(cycles)


def write_outcomes_csv(outcomes: list[dict]):
    with (OUT / "g2_window_outcomes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)


def print_extra(runs, outcomes, cycles):
    print("\nOUTCOMES", {k: sum(o["outcome"] == k for o in outcomes) for k in
                         ("not_reached", "not_admitted", "maintained", "exit_before_birth", "exit_after_birth", "other", "orbit_lost")})
    print("planned thermal windows", len(outcomes))
    for o in outcomes:
        if o["outcome"] in ("other", "not_admitted", "not_reached"):
            print("  ", o)
    post = defaultdict(list)
    for c in cycles:
        if math.isfinite(c["post_w_hat"]):
            post[c["config"]].append(c["post_w_hat"])
    print("post-extinction median w_hat per config:",
          {k: round(float(np.median(v)), 3) for k, v in post.items()})
    ratio = [c["max_jump"] / c["ramp_step"] for c in cycles
             if math.isfinite(c["max_jump"]) and c["ramp_step"]]
    print(f"max jump / ramp step: median {np.median(ratio):.2f} max {np.max(ratio):.2f}")
    jumps = [c["max_jump"] for c in cycles if math.isfinite(c["max_jump"])]
    print(f"max abs jump w_allen: {np.max(jumps):.3f} m/s, median {np.median(jumps):.3f}")
    incomplete = defaultdict(int)
    for c in cycles:
        if not c["complete"]:
            incomplete[c["config"]] += 1
    print("lifecycle incomplete windows per config:", dict(incomplete))
    print("maintained windows contributing to Allen:", len({(p["run"], p["column"]) for p in field_points(runs)}),
          "missions:", len({p["run"] for p in field_points(runs)}))
    print(f"lifecycle windows {len(cycles)} complete {sum(c['complete'] for c in cycles)}")
    dF = [c[f"fw_{n}"] - c[f"fa_{n}"] for c in cycles if c["complete"] for n, _, _ in PHASES]
    print(f"|dF| per window: median {np.median(np.abs(dF)):.3f} p90 {np.percentile(np.abs(dF), 90):.3f}")

    print("\nCOHORTS (px4 hash)")
    for h in sorted({r["px4"] for r in runs}):
        sel = [r for r in runs if r["px4"] == h]
        fld = aggregate_field(field_points(sel))
        out = [o for run in sel for o in window_outcomes(run)]
        print(f"  {h}: runs {len(sel)} configs {sorted({r['config'] for r in sel})}")
        print(f"     maintained {sum(o['outcome']=='maintained' for o in out)}/{len(out)} "
              f"exit_before_birth {sum(o['outcome']=='exit_before_birth' for o in out)} "
              f"allen n={fld['n']} bias={fld['bias']} rmse={fld['rmse']} slope={fld['slope']}")
    for config in MAIN_CONFIGS:
        line = []
        for h in sorted({r["px4"] for r in runs}):
            sel = [r for r in runs if r["px4"] == h and r["config"] == config]
            if not sel:
                continue
            out = [o for run in sel for o in window_outcomes(run)]
            fld = aggregate_field(field_points(sel))
            b = "—" if fld["bias"] is None else f"{fld['bias']:+.3f}/{fld['rmse']:.3f}"
            line.append(f"{h}: {len(sel)}r maint {sum(o['outcome']=='maintained' for o in out)}/{len(out)} "
                        f"pre {sum(o['outcome']=='exit_before_birth' for o in out)} allen {b}")
        print(f"  {config}: " + " | ".join(line))


def main():
    runs = load_runs()
    print(f"complete valid missions: {len(runs)}")
    for config in CONFIGS:
        print(f"  {config}: {sorted(r['rep'] for r in runs if r['config'] == config)}")
    outcomes = [o for run in runs for o in window_outcomes(run)]
    cycles = lifecycle_windows(runs)
    allen_stats = figure_allen(runs)
    radius_stats = figure_radius(runs)
    figure_lifecycle(runs)
    summaries = write_csvs(runs, allen_stats, radius_stats)
    write_lifecycle_csv(cycles)
    write_outcomes_csv(outcomes)
    write_tex_tables(runs, outcomes, cycles)
    copy_to_report()
    print_results(runs, summaries, allen_stats, radius_stats)
    print_extra(runs, outcomes, cycles)


if __name__ == "__main__":
    main()
