#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from pyulog import ULog

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent / "experiments" / "G1"
RUNS = EXPERIMENTS / "runs"
ANALYSIS = EXPERIMENTS / "analysis"
RAMPS = ("R0", "R1", "R2", "R3")
COLORS = {"R0": "#1f77b4", "R1": "#ff7f0e", "R2": "#d62728", "R3": "#9467bd"}
LABELS = {"R0": "R0 = 0 s", "R1": "R1 = 0,5 s", "R2": "R2 = 2 s", "R3": "R3 = 3 s"}
BOOT = 20_000


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def as_bool(value) -> bool:
    return str(value).strip().lower() == "true"


def collect() -> list[dict]:
    rows: list[dict] = []
    for folder in sorted(RUNS.glob("G1_SITL_*_RUN_*")):
        metrics = read_csv(folder / "metrics.csv")
        if not metrics:
            continue
        row = metrics[0]
        row["folder"] = str(folder)
        row["rep"] = int(folder.name.rsplit("_", 1)[-1])
        rows.append(row)
    return rows


def finite(values) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    return array[np.isfinite(array)]


def stats(values) -> dict:
    data = finite(values)
    return {
        "n": len(data),
        "median": float(np.median(data)) if len(data) else math.nan,
        "q1": float(np.percentile(data, 25)) if len(data) else math.nan,
        "q3": float(np.percentile(data, 75)) if len(data) else math.nan,
        "mean": float(np.mean(data)) if len(data) else math.nan,
        "sd": float(np.std(data, ddof=1)) if len(data) > 1 else math.nan,
    }


def med_iqr(values, digits: int = 2) -> str:
    summary = stats(values)
    if not summary["n"]:
        return "—"
    return (
        f"{summary['median']:.{digits}f} "
        f"[{summary['q1']:.{digits}f}--{summary['q3']:.{digits}f}]"
    )


def bootstrap_median(values, seed: int = 1) -> tuple[float, float, float]:
    data = finite(values)
    if not len(data):
        return math.nan, math.nan, math.nan
    if len(data) == 1:
        return float(data[0]), math.nan, math.nan
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(BOOT, len(data)), replace=True)
    medians = np.median(samples, axis=1)
    return (
        float(np.median(data)),
        float(np.percentile(medians, 2.5)),
        float(np.percentile(medians, 97.5)),
    )


def fmt_effect(values, digits: int = 2) -> str:
    median, low, high = bootstrap_median(values)
    return f"{median:+.{digits}f} [{low:+.{digits}f}; {high:+.{digits}f}]"


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        keys.extend(key for key in row if key not in keys)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_table(base: Path, rows: list[dict]) -> None:
    write_rows(base.with_suffix(".csv"), rows)
    if not rows:
        return
    keys = list(rows[0])
    lines = [
        "| " + " | ".join(keys) + " |",
        "|" + "|".join("---" for _ in keys) + "|",
    ]
    lines.extend("| " + " | ".join(str(row.get(key, "")) for key in keys) + " |" for row in rows)
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def topic(ulog: ULog, name: str) -> dict:
    return next(item.data for item in ulog.data_list if item.name == name and item.multi_id == 0)


def raw_finite_audit(row: dict) -> tuple[bool, str]:
    folder = Path(row["folder"])
    flight = folder / "flight.ulg"
    start = as_float(row["t_ramp_exit_s"])
    if not flight.exists() or not math.isfinite(start):
        return False, "ULog ou instant de sortie absent"
    ulog = ULog(
        str(flight.resolve()),
        [
            "airspeed_validated",
            "vehicle_attitude",
            "vehicle_thrust_setpoint",
            "vehicle_torque_setpoint",
        ],
    )
    start_us = int(ulog.start_timestamp + start * 1e6)
    end_us = start_us + 30_000_000
    checks = [
        ("CAS", topic(ulog, "airspeed_validated"), ["calibrated_airspeed_m_s"]),
        ("attitude", topic(ulog, "vehicle_attitude"), [f"q[{i}]" for i in range(4)]),
        ("poussée", topic(ulog, "vehicle_thrust_setpoint"), ["xyz[0]"]),
        ("couple", topic(ulog, "vehicle_torque_setpoint"), [f"xyz[{i}]" for i in range(3)]),
    ]
    details: list[str] = []
    valid = True
    for label, data, fields in checks:
        timestamps = np.asarray(data["timestamp"], dtype=np.int64)
        mask = (timestamps >= start_us) & (timestamps <= end_us)
        if not np.any(mask):
            valid = False
            details.append(f"{label}:aucun échantillon")
            continue
        values_finite = all(np.all(np.isfinite(np.asarray(data[field], dtype=float)[mask])) for field in fields)
        last_gap_s = max(0.0, (end_us - int(timestamps[mask][-1])) / 1e6)
        if not values_finite or last_gap_s > 0.15:
            valid = False
        details.append(f"{label}:finite={values_finite},écart_fin={last_gap_s:.3f}s")
    return valid, "; ".join(details)


def audit_recovery(rows: list[dict]) -> list[dict]:
    audited: list[dict] = []
    required_true = (
        "ramp_propulsion_restored",
        "ramp_speed_recovered",
        "ramp_control_ok",
        "ramp_auto_mission",
        "ramp_mission_resumed",
    )
    required_false = (
        "ramp_durable_stall",
        "ramp_durable_saturation",
        "ramp_seq_regressed",
    )
    for row in rows:
        raw_ok, detail = raw_finite_audit(row)
        verified = (
            all(as_bool(row.get(key)) for key in required_true)
            and all(not as_bool(row.get(key)) for key in required_false)
            and raw_ok
        )
        audited.append(
            {
                "id": row["id"],
                "ramp": row["ramp"],
                "repetition": row["rep"],
                "verdict_protocole": row["ramp_recovery_success"],
                "ramp_nonfinite_interpole": row["ramp_nonfinite"],
                "signaux_bruts_finis": raw_ok,
                "recuperation_verifiee": verified,
                "audit": detail,
            }
        )
        row["raw_finite"] = raw_ok
        row["verified_recovery"] = verified
    return audited


def ramp_table(rows: list[dict], cfg: dict) -> list[dict]:
    output = []
    for ramp in RAMPS:
        group = [row for row in rows if row["ramp"] == ramp]
        strict = sum(as_bool(row["ramp_recovery_success"]) for row in group)
        verified = sum(bool(row["verified_recovery"]) for row in group)
        output.append(
            {
                "Rampe": f"{ramp} ({cfg['ramps'][ramp]:g} s)",
                "n": len(group),
                "V_min [m/s]": med_iqr(as_float(row["ramp_v_min_m_s"]) for row in group),
                "Perte altitude [m]": med_iqr(as_float(row["ramp_alt_loss_m"]) for row in group),
                "Delta theta max [deg]": med_iqr(as_float(row["dtheta_max_deg"]) for row in group),
                "|q| max [deg/s]": med_iqr(as_float(row["pitch_rate_abs_max_deg_s"]) for row in group),
                "Saut poussee max": med_iqr(
                    (as_float(row["thrust_step_max"]) for row in group), 3
                ),
                "Stabilisation [s]": med_iqr(as_float(row["settle_time_s"]) for row in group),
                "Recup. protocole": f"{strict}/{len(group)}",
                "Recup. verifiee": f"{verified}/{len(group)}",
            }
        )
    return output


def low_speed_table(rows: list[dict]) -> list[dict]:
    output = []
    for ramp in (*RAMPS, "ensemble"):
        group = rows if ramp == "ensemble" else [row for row in rows if row["ramp"] == ramp]
        safety_exit = sum(str(row["ls_trigger"]).startswith("px4_safety_exit") for row in group)
        timeout = sum(row["ls_trigger"] == "hold_timeout" for row in group)
        output.append(
            {
                "Rampe": ramp,
                "n": len(group),
                "Fin palier / sortie PX4": f"{timeout}/{safety_exit}",
                "V_min [m/s]": med_iqr(as_float(row["ls_v_min_m_s"]) for row in group),
                "Sous 8,8 m/s [s]": med_iqr(as_float(row["ls_time_below_allowed_s"]) for row in group),
                "Perte altitude [m]": med_iqr(as_float(row["ls_alt_loss_m"]) for row in group),
                "Delai poussee [s]": med_iqr(
                    (as_float(row["ls_t_thrust_s"]) for row in group), 3
                ),
                "Prop./vitesse/controle": (
                    f"{sum(as_bool(row['ls_propulsion_restored']) for row in group)}/"
                    f"{sum(as_bool(row['ls_speed_recovered']) for row in group)}/"
                    f"{sum(as_bool(row['ls_control_ok']) for row in group)}"
                ),
                "Decrochage durable": sum(as_bool(row["ls_durable_stall"]) for row in group),
                "Reprise WP stricte": f"{sum(as_bool(row['ls_mission_resumed']) for row in group)}/{len(group)}",
            }
        )
    return output


def tracking_table(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    all_steps: list[dict] = []
    for row in rows:
        for step in read_csv(Path(row["folder"]) / "glide_steps.csv"):
            step["ramp"] = row["ramp"]
            step["rep"] = row["rep"]
            all_steps.append(step)
    labels = {
        "glide_12": "12 m/s",
        "glide_9": "9 m/s",
        "glide_8": "8 m/s",
        "near_stall": "7 m/s",
    }
    output = []
    for step_name, label in labels.items():
        group = [row for row in all_steps if row["step"] == step_name]
        output.append(
            {
                "Demande": label,
                "n": len(group),
                "Consigne effective [m/s]": med_iqr(
                    (as_float(row["effective_sp_mean_m_s"]) for row in group), 3
                ),
                "CAS [m/s]": med_iqr(
                    (as_float(row["cas_mean_m_s"]) for row in group), 3
                ),
                "Erreur CAS-consigne [m/s]": med_iqr(
                    (as_float(row["err_vs_setpoint_mean_m_s"]) for row in group), 3
                ),
                "Erreur RMS [m/s]": med_iqr(
                    (as_float(row["err_vs_setpoint_rms_m_s"]) for row in group), 3
                ),
                "Taux chute [m/s]": med_iqr(
                    (as_float(row["sink_mean_m_s"]) for row in group), 3
                ),
                "Plané effectif": (
                    f"{100*np.median([as_float(row['glide_effective_fraction']) for row in group]):.1f} %"
                ),
            }
        )
    return output, all_steps


def paired_table(rows: list[dict]) -> list[dict]:
    metrics = [
        ("Saut poussee max", "thrust_step_max", 3),
        ("Delta theta max [deg]", "dtheta_max_deg", 2),
        ("Perte altitude [m]", "ramp_alt_loss_m", 2),
        ("Stabilisation [s]", "settle_time_s", 2),
        ("V_min [m/s]", "ramp_v_min_m_s", 2),
    ]
    baseline = {row["rep"]: row for row in rows if row["ramp"] == "R0"}
    output = []
    for label, key, digits in metrics:
        line = {"Grandeur": label}
        for ramp in ("R1", "R2", "R3"):
            group = {row["rep"]: row for row in rows if row["ramp"] == ramp}
            differences = [
                as_float(group[rep][key]) - as_float(baseline[rep][key])
                for rep in sorted(set(group) & set(baseline))
            ]
            line[f"{ramp}-R0"] = fmt_effect(differences, digits)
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
            "figure.titlesize": 11,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "savefig.bbox": "tight",
        }
    )
    return plt


def save_figure(fig, base: Path, export_dir: Path | None) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=180)
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base.with_suffix(".pdf"), export_dir / base.with_suffix(".pdf").name)
        shutil.copy2(base.with_suffix(".png"), export_dir / base.with_suffix(".png").name)


def timeseries_arrays(folder: Path) -> tuple[dict[str, np.ndarray], dict]:
    rows = read_csv(folder / "timeseries.csv")
    columns = {key: np.asarray([as_float(row[key]) for row in rows]) for key in rows[0]}
    metrics = read_csv(folder / "metrics.csv")[0]
    return columns, metrics


def figure_chronology(rows: list[dict], base: Path, export_dir: Path | None) -> None:
    plt = setup_matplotlib()
    representative = next(row for row in rows if row["id"] == "G1_SITL_R2_RUN_01")
    folder = Path(representative["folder"])
    data, metrics = timeseries_arrays(folder)
    steps = read_csv(folder / "glide_steps.csv")
    t = data["t_s"]
    start = as_float(metrics["t_low_start_s"]) - 5
    end = as_float(metrics["t_ramp_exit_s"]) + 30
    visible = (t >= start) & (t <= end)
    fig, axes = plt.subplots(6, 1, figsize=(10.5, 10.5), sharex=True)
    axes[0].plot(t[visible], data["cas_m_s"][visible], label="CAS mesurée", lw=1.3)
    axes[0].plot(t[visible], data["eas_sp_m_s"][visible], label="consigne appliquée", lw=1.2)
    axes[0].plot(t[visible], data["ctrl_airspeed_m_s"][visible], "--", label="demande companion", lw=1.0)
    axes[0].plot(t[visible], data["guard_eas_m_s"][visible], "r:", label=r"$V_{\mathrm{guard}}$", lw=1.1)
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
    markers = [(as_float(step["t_start_s"]), step["step"].replace("glide_", "")) for step in steps]
    markers += [
        (as_float(metrics["t_ls_rec_s"]), "sortie faible V"),
        (as_float(metrics["t_ramp_setup_s"]), "plané 9 (rampe)"),
        (as_float(metrics["t_ramp_exit_s"]), "sortie R2"),
    ]
    for axis in axes:
        for x, _ in markers:
            if math.isfinite(x):
                axis.axvline(x, color="0.45", lw=0.7, ls=":")
    for x, label in markers:
        if math.isfinite(x):
            axes[0].annotate(label, (x, axes[0].get_ylim()[1]), rotation=90, va="top", ha="right", fontsize=7)
    fig.suptitle("G1 — mission représentative R2 (2 s) : paliers, faible vitesse et sortie")
    fig.tight_layout()
    save_figure(fig, base, export_dir)
    plt.close(fig)


def figure_distributions(rows: list[dict], base: Path, export_dir: Path | None) -> None:
    plt = setup_matplotlib()
    panels = [
        ("thrust_step_max", "Saut maximal de poussée"),
        ("dtheta_max_deg", r"$\Delta\theta_{\max}$ ($^\circ$)"),
        ("ramp_alt_loss_m", "Perte d'altitude (m)"),
        ("settle_time_s", "Stabilisation (s)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.2))
    rng = np.random.default_rng(7)
    for axis, (key, ylabel) in zip(axes, panels):
        for x, ramp in enumerate(RAMPS):
            values = finite(as_float(row[key]) for row in rows if row["ramp"] == ramp)
            jitter = rng.uniform(-0.11, 0.11, len(values))
            axis.scatter(x + jitter, values, s=22, color=COLORS[ramp], alpha=0.9)
            median = float(np.median(values))
            axis.plot([x - 0.22, x + 0.22], [median, median], color="black", lw=2)
        axis.set_xticks(range(4), RAMPS)
        axis.set_ylabel(ylabel)
    axes[0].legend(
        [plt.Line2D([], [], marker="o", ls="", color=COLORS[ramp]) for ramp in RAMPS],
        [LABELS[ramp] for ramp in RAMPS],
        loc="upper right",
    )
    fig.suptitle("G1 — sortie standardisée du plané (points individuels, trait noir : médiane)")
    fig.tight_layout()
    save_figure(fig, base, export_dir)
    plt.close(fig)


def figure_ramp_curves(rows: list[dict], base: Path, export_dir: Path | None) -> None:
    plt = setup_matplotlib()
    grid = np.linspace(-2, 10, 241)
    signals = [
        ("thrust", "Poussée"),
        ("pitch_deg", r"Tangage ($^\circ$)"),
        ("cas_m_s", "CAS (m/s)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.2), sharex=True)
    for ramp in RAMPS:
        curves = {key: [] for key, _ in signals}
        for row in rows:
            if row["ramp"] != ramp:
                continue
            data, metrics = timeseries_arrays(Path(row["folder"]))
            rel = data["t_s"] - as_float(metrics["t_ramp_exit_s"])
            for key, _ in signals:
                values = np.interp(grid, rel, data[key], left=np.nan, right=np.nan)
                curves[key].append(values)
                axes[[item[0] for item in signals].index(key)].plot(
                    grid, values, color=COLORS[ramp], alpha=0.16, lw=0.8
                )
        for axis, (key, ylabel) in zip(axes, signals):
            median = np.nanmedian(np.vstack(curves[key]), axis=0)
            axis.plot(grid, median, color=COLORS[ramp], lw=2, label=LABELS[ramp])
            axis.set_ylabel(ylabel)
    for axis in axes:
        axis.axvline(0, color="black", ls=":", lw=1)
    axes[0].legend(ncol=4, loc="upper center")
    axes[-1].set_xlabel("Temps relatif à SOARING_OFF (s)")
    fig.suptitle("G1 — transitoire de sortie (traits fins : 5 répétitions ; épais : médiane)")
    fig.tight_layout()
    save_figure(fig, base, export_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, help="copie PDF/PNG, p. ex. Figures/g1")
    args = parser.parse_args()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    rows = collect()
    if len(rows) != 20:
        raise RuntimeError(f"20 missions attendues, {len(rows)} trouvées")
    if not all(as_bool(row["valid"]) for row in rows):
        raise RuntimeError("au moins une mission G1 n'est pas valide")
    cfg = yaml.safe_load((ROOT / "g1_frozen.yaml").read_text(encoding="utf-8"))

    audit = audit_recovery(rows)
    write_rows(ANALYSIS / "g1_recovery_audit.csv", audit)
    write_table(ANALYSIS / "g1_table_ramp_chapter", ramp_table(rows, cfg))
    write_table(ANALYSIS / "g1_table_low_speed_chapter", low_speed_table(rows))
    tracking, all_steps = tracking_table(rows)
    write_table(ANALYSIS / "g1_table_tracking", tracking)
    write_rows(ANALYSIS / "g1_glide_steps_chapter.csv", all_steps)
    write_table(ANALYSIS / "g1_table_paired", paired_table(rows))

    figure_chronology(rows, ANALYSIS / "g1_chronologie", args.export_dir)
    figure_distributions(rows, ANALYSIS / "g1_rampes", args.export_dir)
    figure_ramp_curves(rows, ANALYSIS / "g1_courbes_rampes", args.export_dir)

    print(f"missions={len(rows)} valid={sum(as_bool(row['valid']) for row in rows)}")
    print(
        "récupération sortie: "
        f"protocole={sum(as_bool(row['ramp_recovery_success']) for row in rows)}/20, "
        f"audit brut={sum(bool(row['verified_recovery']) for row in rows)}/20"
    )
    print(f"sorties faible vitesse PX4={sum(str(row['ls_trigger']).startswith('px4_safety_exit') for row in rows)}/20")
    print(f"artefacts nonfinite interpolés={sum(as_bool(row['ramp_nonfinite']) for row in rows)}/20")
    print(f"sorties dans {ANALYSIS}")


if __name__ == "__main__":
    main()
