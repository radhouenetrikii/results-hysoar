#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent / "experiments" / "G1"
RUNS = EXPERIMENTS / "runs"
ANALYSIS = EXPERIMENTS / "analysis"
RAMPS = ("R0", "R1", "R2", "R3")
COLORS = {"R0": "#1f77b4", "R1": "#ff7f0e", "R2": "#d62728", "R3": "#9467bd"}
LABELS = {"R0": "R0 = 0 s", "R1": "R1 = 0,5 s", "R2": "R2 = 2 s", "R3": "R3 = 3 s"}
BOOT = 20_000


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def columns(path: Path) -> dict[str, np.ndarray]:
    rows = read_csv(path)
    return {key: np.asarray([as_float(row[key]) for row in rows], dtype=float) for key in rows[0]}


def first_crossing(t: np.ndarray, values: np.ndarray, start: float, threshold: float) -> float:
    indices = np.flatnonzero((t >= start) & np.isfinite(values) & (values <= threshold))
    return float(t[indices[0]]) if len(indices) else math.nan


def value_at(t: np.ndarray, values: np.ndarray, instant: float) -> float:
    good = np.isfinite(t) & np.isfinite(values)
    return float(np.interp(instant, t[good], values[good]))


def finite(values) -> np.ndarray:
    data = np.asarray(list(values), dtype=float)
    return data[np.isfinite(data)]


def med_iqr(values, digits: int = 2) -> str:
    data = finite(values)
    if not len(data):
        return "---"
    return (
        f"{np.median(data):.{digits}f} "
        f"[{np.percentile(data, 25):.{digits}f}--{np.percentile(data, 75):.{digits}f}]"
    )


def bootstrap_effect(values, digits: int = 2, seed: int = 1) -> str:
    data = finite(values)
    if not len(data):
        return "---"
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(BOOT, len(data)), replace=True)
    medians = np.median(samples, axis=1)
    return (
        f"{np.median(data):+.{digits}f} "
        f"[{np.percentile(medians, 2.5):+.{digits}f}; "
        f"{np.percentile(medians, 97.5):+.{digits}f}]"
    )


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(base: Path, rows: list[dict]) -> None:
    write_rows(base.with_suffix(".csv"), rows)
    keys = list(rows[0])
    lines = [
        "| " + " | ".join(keys) + " |",
        "|" + "|".join("---" for _ in keys) + "|",
    ]
    lines.extend("| " + " | ".join(str(row[key]) for key in keys) + " |" for row in rows)
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect(cfg: dict) -> list[dict]:
    output: list[dict] = []
    for folder in sorted(RUNS.glob("G1_SITL_*_RUN_*")):
        metrics = read_csv(folder / "metrics.csv")[0]
        data = columns(folder / "timeseries.csv")
        t = data["t_s"]
        command_t = as_float(metrics["t_ramp_setup_s"])
        ramp = metrics["ramp"]
        ramp_s = float(cfg["ramps"][ramp])
        rep = int(folder.name.rsplit("_", 1)[-1])

        pre_command = (t >= command_t - 2.0) & (t < command_t)
        thrust_ref = float(np.nanmedian(data["thrust"][pre_command]))
        t90 = first_crossing(t, data["thrust"], command_t, 0.90 * thrust_ref)
        t10 = first_crossing(t, data["thrust"], t90, 0.10 * thrust_ref)
        if not math.isfinite(t90) or not math.isfinite(t10):
            raise RuntimeError(f"transition de poussée absente dans {folder.name}")

        pre = (t >= t90 - 2.0) & (t < t90)
        window = (t >= t90) & (t <= t90 + 10.0)
        thrust_window = (t >= command_t) & (t <= t10 + 0.5)
        theta0 = float(np.nanmean(data["pitch_deg"][pre]))
        alt0 = value_at(t, data["alt_m"], t90)
        dtheta = data["pitch_deg"][window] - theta0
        thrust_values = data["thrust"][thrust_window]
        thrust_steps = np.diff(thrust_values)

        output.append(
            {
                "id": metrics["id"],
                "ramp": ramp,
                "repetition": rep,
                "ramp_s": ramp_s,
                "command_t_s": command_t,
                "t90_s": round(t90, 3),
                "t10_s": round(t10, 3),
                "command_to_t90_s": round(t90 - command_t, 3),
                "cutoff_90_10_s": round(t10 - t90, 3),
                "thrust_ref": round(thrust_ref, 4),
                "thrust_drop_step_max": round(float(np.nanmax(-thrust_steps)), 4),
                "theta0_deg": round(theta0, 4),
                "dtheta_abs_max_deg": round(float(np.nanmax(np.abs(dtheta))), 4),
                "dtheta_down_max_deg": round(float(np.nanmin(dtheta)), 4),
                "pitch_rate_abs_max_deg_s": round(float(np.nanmax(np.abs(data["q_deg_s"][window]))), 4),
                "v_min_m_s": round(float(np.nanmin(data["cas_m_s"][window])), 4),
                "alt_loss_m": round(max(0.0, alt0 - float(np.nanmin(data["alt_m"][window]))), 4),
                "valid": True,
                "folder": str(folder),
            }
        )
    return output


def summary_table(rows: list[dict]) -> list[dict]:
    output = []
    for ramp in RAMPS:
        group = [row for row in rows if row["ramp"] == ramp]
        output.append(
            {
                "Coupure": f"{ramp} ({group[0]['ramp_s']:g} s)",
                "n": len(group),
                "Poussee initiale": med_iqr((row["thrust_ref"] for row in group), 3),
                "t90-10 [s]": med_iqr((row["cutoff_90_10_s"] for row in group), 2),
                "Saut poussee max": med_iqr((row["thrust_drop_step_max"] for row in group), 3),
                "Delta theta abs [deg]": med_iqr((row["dtheta_abs_max_deg"] for row in group), 2),
                "Delta theta bas [deg]": med_iqr((row["dtheta_down_max_deg"] for row in group), 2),
                "V_min [m/s]": med_iqr((row["v_min_m_s"] for row in group), 2),
                "Perte altitude [m]": med_iqr((row["alt_loss_m"] for row in group), 2),
            }
        )
    return output


def paired_table(rows: list[dict]) -> list[dict]:
    metrics = [
        ("Durée 90--10 [s]", "cutoff_90_10_s", 2),
        ("Saut poussée max", "thrust_drop_step_max", 3),
        ("Delta theta abs [deg]", "dtheta_abs_max_deg", 2),
        ("Delta theta bas [deg]", "dtheta_down_max_deg", 2),
        ("V_min [m/s]", "v_min_m_s", 2),
        ("Perte altitude [m]", "alt_loss_m", 2),
    ]
    baseline = {row["repetition"]: row for row in rows if row["ramp"] == "R0"}
    output = []
    for label, key, digits in metrics:
        line = {"Grandeur": label}
        for ramp in ("R1", "R2", "R3"):
            group = {row["repetition"]: row for row in rows if row["ramp"] == ramp}
            differences = [
                group[rep][key] - baseline[rep][key]
                for rep in sorted(set(group) & set(baseline))
            ]
            line[f"{ramp}-R0"] = bootstrap_effect(differences, digits)
        output.append(line)
    return output


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "savefig.bbox": "tight",
        }
    )
    return plt


def save_figure(fig, base: Path, export_dir: Path | None) -> None:
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=180)
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base.with_suffix(".pdf"), export_dir / base.with_suffix(".pdf").name)
        shutil.copy2(base.with_suffix(".png"), export_dir / base.with_suffix(".png").name)


def figure_curves(rows: list[dict], base: Path, export_dir: Path | None) -> None:
    plt = setup_matplotlib()
    grid = np.linspace(-2.0, 10.0, 241)
    signals = [
        ("thrust", "Poussée"),
        ("pitch_deg", r"Tangage ($^\circ$)"),
        ("cas_m_s", "CAS (m/s)"),
        ("alt_m", "Altitude relative (m)"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(9.5, 9.5), sharex=True)
    for ramp in RAMPS:
        curves = {key: [] for key, _ in signals}
        group = [row for row in rows if row["ramp"] == ramp]
        for row in group:
            data = columns(Path(row["folder"]) / "timeseries.csv")
            relative = data["t_s"] - row["t90_s"]
            for axis, (key, _) in zip(axes, signals):
                values = np.interp(grid, relative, data[key], left=np.nan, right=np.nan)
                curves[key].append(values)
                axis.plot(grid, values, color=COLORS[ramp], alpha=0.16, lw=0.8)
        for axis, (key, ylabel) in zip(axes, signals):
            axis.plot(
                grid,
                np.nanmedian(np.vstack(curves[key]), axis=0),
                color=COLORS[ramp],
                lw=2,
                label=LABELS[ramp],
            )
            axis.set_ylabel(ylabel)
    for axis in axes:
        axis.axvline(0, color="black", ls=":", lw=1)
    axes[0].legend(ncol=4, loc="upper center")
    axes[-1].set_xlabel("Temps relatif au franchissement de 90 % de la poussée initiale (s)")
    fig.suptitle("G1 — entrée en plané et coupure progressive de la poussée")
    fig.tight_layout()
    save_figure(fig, base, export_dir)
    plt.close(fig)


def figure_metrics(rows: list[dict], base: Path, export_dir: Path | None) -> None:
    plt = setup_matplotlib()
    panels = [
        ("cutoff_90_10_s", "Durée 90–10 % (s)"),
        ("thrust_drop_step_max", "Saut maximal de poussée"),
        ("dtheta_abs_max_deg", r"$\Delta\theta_{\max}$ ($^\circ$)"),
        ("alt_loss_m", "Perte d'altitude (m)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.2))
    rng = np.random.default_rng(7)
    for axis, (key, ylabel) in zip(axes, panels):
        for x, ramp in enumerate(RAMPS):
            values = np.asarray([row[key] for row in rows if row["ramp"] == ramp], dtype=float)
            axis.scatter(
                x + rng.uniform(-0.11, 0.11, len(values)),
                values,
                s=22,
                color=COLORS[ramp],
                alpha=0.9,
            )
            median = float(np.median(values))
            axis.plot([x - 0.22, x + 0.22], [median, median], color="black", lw=2)
        axis.set_xticks(range(4), RAMPS)
        axis.set_ylabel(ylabel)
    fig.suptitle("G1 — métriques de la coupure à l'entrée en plané")
    fig.tight_layout()
    save_figure(fig, base, export_dir)
    plt.close(fig)


def figure_chronology(rows: list[dict], base: Path, export_dir: Path | None) -> None:
    plt = setup_matplotlib()
    row = next(item for item in rows if item["id"] == "G1_SITL_R2_RUN_01")
    folder = Path(row["folder"])
    data = columns(folder / "timeseries.csv")
    metrics = read_csv(folder / "metrics.csv")[0]
    steps = read_csv(folder / "glide_steps.csv")
    t = data["t_s"]
    start = as_float(metrics["t_low_start_s"]) - 5.0
    end = as_float(metrics["t_ramp_exit_s"]) + 5.0
    visible = (t >= start) & (t <= end)
    fig, axes = plt.subplots(6, 1, figsize=(10.5, 10.5), sharex=True)
    axes[0].plot(t[visible], data["cas_m_s"][visible], label="CAS mesurée", lw=1.3)
    axes[0].plot(t[visible], data["eas_sp_m_s"][visible], label="consigne appliquée", lw=1.2)
    axes[0].plot(
        t[visible],
        data["ctrl_airspeed_m_s"][visible],
        "--",
        label="demande compagnon",
        lw=1.0,
    )
    axes[0].plot(
        t[visible],
        data["guard_eas_m_s"][visible],
        "r:",
        label=r"$V_{\mathrm{guard}}$",
        lw=1.1,
    )
    axes[0].set_ylabel("CAS (m/s)")
    axes[0].legend(ncol=4, loc="upper center")
    axes[1].plot(t[visible], data["thrust"][visible], color="#1f77b4")
    axes[1].set_ylabel("Poussée")
    axes[2].plot(t[visible], data["pitch_deg"][visible], color="#d62728")
    axes[2].set_ylabel(r"Tangage ($^\circ$)")
    axes[3].plot(t[visible], -data["vz_m_s"][visible], color="#2ca02c")
    axes[3].axhline(0, color="0.5", lw=0.7)
    axes[3].set_ylabel("Montée (m/s)")
    axes[4].plot(t[visible], data["alt_m"][visible], color="#9467bd")
    axes[4].set_ylabel("Altitude (m)")
    axes[5].step(t[visible], data["ctrl_mode"][visible], where="post", label="demandé")
    axes[5].step(t[visible], data["eff_mode"][visible], where="post", label="effectif")
    axes[5].step(t[visible], data["fmu_phase"][visible], where="post", label="phase FMU")
    axes[5].set_ylabel("Mode")
    axes[5].set_xlabel("Temps depuis le début de l'ULog (s)")
    axes[5].legend(ncol=3, loc="upper center")
    markers = [
        (as_float(step["t_start_s"]), step["step"].replace("glide_", ""))
        for step in steps
    ]
    markers += [
        (as_float(metrics["t_ls_rec_s"]), "récupération"),
        (as_float(metrics["t_ramp_setup_s"]), "demande plané 9"),
        (row["t90_s"], "début coupure R2"),
    ]
    for axis in axes:
        for instant, _ in markers:
            if math.isfinite(instant):
                axis.axvline(instant, color="0.45", lw=0.7, ls=":")
    for instant, label in markers:
        if math.isfinite(instant):
            axes[0].annotate(
                label,
                (instant, axes[0].get_ylim()[1]),
                rotation=90,
                va="top",
                ha="right",
                fontsize=7,
            )
    fig.suptitle("G1 — mission R2 : paliers, récupération et entrée standardisée en plané")
    fig.tight_layout()
    save_figure(fig, base, export_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "g1_frozen.yaml").read_text(encoding="utf-8"))
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    rows = collect(cfg)
    if len(rows) != 20:
        raise RuntimeError(f"20 missions attendues, {len(rows)} trouvées")
    write_rows(ANALYSIS / "g1_entry_runs.csv", rows)
    write_table(ANALYSIS / "g1_table_entry_chapter", summary_table(rows))
    write_table(ANALYSIS / "g1_table_entry_paired", paired_table(rows))
    figure_chronology(rows, ANALYSIS / "g1_entree_chronologie", args.export_dir)
    figure_curves(rows, ANALYSIS / "g1_entree_courbes", args.export_dir)
    figure_metrics(rows, ANALYSIS / "g1_entree_metriques", args.export_dir)
    print(f"missions={len(rows)}")
    print(f"sorties={ANALYSIS / 'g1_entry_runs.csv'}")


if __name__ == "__main__":
    main()
