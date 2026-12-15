#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent / "experiments" / "G1"
RAMPS = ["R0", "R1", "R2", "R3"]
BOOT = 10000


def as_float(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out


def as_bool(value) -> bool:
    return str(value).strip().lower() == "true"


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def bootstrap_median(values: list[float], seed: int = 1) -> tuple[float, float, float]:
    data = np.array([v for v in values if math.isfinite(v)])
    if not len(data):
        return math.nan, math.nan, math.nan
    if len(data) == 1:
        return float(data[0]), math.nan, math.nan
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(data, size=(BOOT, len(data)), replace=True), axis=1)
    return float(np.median(data)), float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summary(values: list[float]) -> dict:
    data = np.array([v for v in values if math.isfinite(v)])
    med, lo, hi = bootstrap_median(list(data))
    return {
        "n": int(len(data)),
        "mean": float(np.mean(data)) if len(data) else math.nan,
        "sd": float(np.std(data, ddof=1)) if len(data) > 1 else math.nan,
        "median": med,
        "q1": float(np.percentile(data, 25)) if len(data) else math.nan,
        "q3": float(np.percentile(data, 75)) if len(data) else math.nan,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def fmt_med(stats: dict, digits: int = 2) -> str:
    if not stats["n"]:
        return "—"
    text = f"{stats['median']:.{digits}f}"
    if math.isfinite(stats["ci_lo"]):
        text += f" [{stats['ci_lo']:.{digits}f}; {stats['ci_hi']:.{digits}f}]"
    return text


def collect(pilots: bool) -> list[dict]:
    folders = sorted(EXPERIMENTS.glob("G1_SITL_*_PILOT_*")) if pilots else sorted((EXPERIMENTS / "runs").glob("G1_SITL_*_RUN_*"))
    rows = []
    for folder in folders:
        metrics = read_csv(folder / "metrics.csv")
        if metrics:
            row = metrics[0]
            row["folder"] = str(folder)
            rows.append(row)
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "|".join("---" for _ in keys) + "|"]
    lines += ["| " + " | ".join(str(row[k]) for k in keys) + " |" for row in rows]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ramp_table(valid: list[dict], cfg: dict) -> list[dict]:
    out = []
    for ramp in RAMPS:
        rows = [r for r in valid if r["ramp"] == ramp]
        k = sum(as_bool(r.get("ramp_recovery_success")) for r in rows)
        lo, hi = wilson(k, len(rows))
        out.append({
            "Rampe": f"{ramp} ({cfg['ramps'][ramp]} s)",
            "n": len(rows),
            "V_min [m/s]": fmt_med(summary([as_float(r.get("ramp_v_min_m_s")) for r in rows])),
            "Perte d'altitude [m]": fmt_med(summary([as_float(r.get("ramp_alt_loss_m")) for r in rows])),
            "Δθ_max [°]": fmt_med(summary([as_float(r.get("dtheta_max_deg")) for r in rows])),
            "|q|_max [°/s]": fmt_med(summary([as_float(r.get("pitch_rate_abs_max_deg_s")) for r in rows])),
            "Stabilisation [s]": fmt_med(summary([as_float(r.get("settle_time_s")) for r in rows])),
            "Réussite": f"{k}/{len(rows)}" + (f" [{lo:.2f}; {hi:.2f}]" if rows else ""),
        })
    return out


def low_speed_table(valid: list[dict]) -> list[dict]:
    out = []
    for ramp in RAMPS + ["all"]:
        rows = [r for r in valid if ramp == "all" or r["ramp"] == ramp]
        k = sum(as_bool(r.get("ls_recovery_success")) for r in rows)
        lo, hi = wilson(k, len(rows))
        triggers: dict[str, int] = {}
        for r in rows:
            key = f"{r.get('ls_trigger')}@{r.get('ls_trigger_step')}"
            triggers[key] = triggers.get(key, 0) + 1
        out.append({
            "Rampe": ramp,
            "n": len(rows),
            "Déclenchement": "; ".join(f"{key}×{count}" for key, count in sorted(triggers.items())) or "—",
            "V_min [m/s]": fmt_med(summary([as_float(r.get("ls_v_min_m_s")) for r in rows])),
            "Sous V_autorisée [s]": fmt_med(summary([as_float(r.get("ls_time_below_allowed_s")) for r in rows])),
            "Perte d'altitude [m]": fmt_med(summary([as_float(r.get("ls_alt_loss_m")) for r in rows])),
            "t_poussée [s]": fmt_med(summary([as_float(r.get("ls_t_thrust_s")) for r in rows])),
            "Décrochage durable": sum(as_bool(r.get("ls_durable_stall")) for r in rows),
            "Réussite": f"{k}/{len(rows)}" + (f" [{lo:.2f}; {hi:.2f}]" if rows else ""),
        })
    return out


def figure_distributions(valid: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("dtheta_max_deg", "Δθ_max [°]"),
        ("ramp_alt_loss_m", "Perte d'altitude [m]"),
        ("settle_time_s", "Temps de stabilisation [s]"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4))
    rng = np.random.default_rng(0)
    for ax, (key, label) in zip(axes, panels):
        for x, ramp in enumerate(RAMPS):
            values = [as_float(r.get(key)) for r in valid if r["ramp"] == ramp]
            values = [v for v in values if math.isfinite(v)]
            if values:
                ax.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values, s=22, alpha=0.75, color="C0")
                med, lo, hi = bootstrap_median(values)
                ax.plot([x - 0.25, x + 0.25], [med, med], color="k", lw=2)
                if math.isfinite(lo):
                    ax.vlines(x + 0.3, lo, hi, color="k", lw=1.2)
        ax.set_xticks(range(len(RAMPS)), RAMPS)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.suptitle("G1 — sortie du plané par rampe (points individuels, médiane, IC 95 % bootstrap)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_timeseries(folder: Path, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(folder / "timeseries.csv")
    metrics = read_csv(folder / "metrics.csv")
    if not rows:
        return
    col = {key: np.array([as_float(r[key]) for r in rows]) for key in rows[0]}
    t = col["t_s"]
    m = metrics[0] if metrics else {}
    marks = [(as_float(m.get("t_low_start_s")), "plané 12"), (as_float(m.get("t_ls_rec_s")), "récup. faible V"),
             (as_float(m.get("t_ramp_setup_s")), "plané 9"), (as_float(m.get("t_ramp_exit_s")), "sortie rampe")]
    fig, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
    axes[0].plot(t, col["cas_m_s"], label="CAS mesurée")
    axes[0].plot(t, col["eas_sp_m_s"], label="consigne TECS")
    axes[0].plot(t, col["ctrl_airspeed_m_s"], ".", ms=2, label="consigne demandée")
    axes[0].plot(t, col["guard_eas_m_s"], "--", lw=1, label="V_guard")
    axes[0].set_ylabel("vitesse [m/s]")
    axes[1].plot(t, col["thrust"])
    axes[1].set_ylabel("poussée [-]")
    axes[2].plot(t, col["pitch_deg"])
    axes[2].set_ylabel("tangage [°]")
    axes[3].plot(t, -col["vz_m_s"])
    axes[3].set_ylabel("vitesse vert. [m/s]")
    axes[4].plot(t, col["alt_m"])
    axes[4].set_ylabel("altitude [m]")
    axes[5].step(t, col["ctrl_mode"], where="post", label="mode demandé")
    axes[5].step(t, col["eff_mode"], where="post", label="mode effectif")
    axes[5].step(t, col["fmu_phase"], where="post", label="phase FMU")
    axes[5].set_ylabel("mode HySoar")
    axes[5].set_xlabel("temps depuis le début de l'ULog [s]")
    for ax in axes:
        ax.grid(alpha=0.3)
        for x, _ in marks:
            if math.isfinite(x):
                ax.axvline(x, color="grey", lw=0.8, ls=":")
    for x, text in marks:
        if math.isfinite(x):
            axes[0].annotate(text, (x, axes[0].get_ylim()[1]), fontsize=7, rotation=90, va="top")
    axes[0].legend(fontsize=7, loc="lower left")
    axes[5].legend(fontsize=7, loc="upper left")
    finite = [x for x, _ in marks if math.isfinite(x)]
    if finite:
        axes[0].set_xlim(finite[0] - 30, finite[-1] + 60)
    fig.suptitle(f"G1 — série temporelle représentative ({folder.name})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="folder name of the representative run for Figure 1")
    parser.add_argument("--pilots", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "g1_frozen.yaml").read_text(encoding="utf-8"))
    out = EXPERIMENTS / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    rows = collect(args.pilots)
    if not rows:
        print("no metrics.csv found")
        return
    keys: list[str] = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    with (out / "g1_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    valid = [r for r in rows if as_bool(r.get("valid"))]
    low_valid = [r for r in rows if as_bool(r.get("low_speed_valid"))]
    print(f"runs={len(rows)} valid_ramp={len(valid)} valid_low_speed={len(low_valid)}")
    write_table(out / "g1_table_ramp", ramp_table(valid, cfg))
    write_table(out / "g1_table_low_speed", low_speed_table(low_valid))

    steps = []
    for row in low_valid:
        steps += read_csv(Path(row["folder"]) / "glide_steps.csv")
    if steps:
        with (out / "g1_glide_steps.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(steps[0]))
            writer.writeheader()
            writer.writerows(steps)

    figure_distributions(valid, out / "fig_g1_ramp_distributions.png")
    if args.run:
        rep = next((Path(r["folder"]) for r in rows if Path(r["folder"]).name == args.run), None)
    else:
        rep = next((Path(r["folder"]) for r in valid if r["ramp"] == "R2"), None) or (
            Path(rows[0]["folder"]) if rows else None)
    if rep is not None:
        figure_timeseries(rep, out / "fig_g1_timeseries.png")
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
