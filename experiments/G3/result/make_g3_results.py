#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from pyulog import ULog

ROOT = Path("/home/radhouene/Documents/results_vf/experiments/G3")
RUNS = ROOT / "runs"
OUT = ROOT / "result"
FIG = OUT / "figures"
G3 = Path("/home/radhouene/Documents/results_vf/G3")
REPORT_FIG = Path(
    "/home/radhouene/Downloads/HySoar___architecture_hybride_pour_le_vol_à_voile_autonome_sécurisé_d_UAV_à_voilure_fixe_avec_requêtes_de_mode_d_un_ordinateur_de_bord_et_exécution_na(5)/Figures/g3"
)

STRENGTHS = ["weak", "mid", "strong"]
STRENGTH_TAG = {"weak": "WEAK", "mid": "MID", "strong": "STRONG"}
STRENGTH_FR = {"weak": "faible (2 m/s)", "mid": "moyen (3,5 m/s)", "strong": "fort (5 m/s)"}
STRENGTH_COLOR = {"weak": "#1f77b4", "mid": "#ff7f0e", "strong": "#d62728"}
REPS = list(range(1, 11))
CEILING_M = 600.0
HYST_M = 20.0
PHASE_NAMES = {0: "OFF", 1: "plané", 2: "rech.", 3: "therm.", 4: "prép."}
MODE_NAMES = {0: "OFF", 1: "plané", 3: "therm."}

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


EXTRACTOR = G3 / "extract_g3_ulog.py"
OPERATIONAL = {
    "safety_exit_before_ceiling",
    "safety_exit_after_ceiling",
    "penultimate_not_reached",
    "failsafe_activated",
    "ceiling_not_reached",
    "motor_on_forced_glide",
    "same_request_reentry",
    "below_hyst_not_seen",
    "below_hyst_hold_incomplete",
    "new_request_not_admitted",
    "no_second_thermal_exit",
}
NON_EXCLUDING = {"estimator_fault"}
_SELECTED: dict[tuple[str, int], Path] = {}


def run_name(strength: str, rep: int) -> str:
    return f"G3_SITL_{STRENGTH_TAG[strength]}_RUN_{rep:02d}"


def status_complete(run: Path) -> bool:
    path = run / "run_status.txt"
    return path.is_file() and path.read_text(encoding="utf-8").startswith("COMPLETE")


def started_utc(run: Path) -> str:
    for line in (run / "metadata.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("started_utc:"):
            return line.split(":", 1)[1].strip().strip("'\"")
    return ""


def reextracted_metrics(run: Path) -> Path:
    out = OUT / "reextract" / run.name
    path = out / "metrics.csv"
    if not path.is_file():
        out.mkdir(parents=True, exist_ok=True)
        for name in ("metadata.yaml", "companion_events.csv"):
            shutil.copy2(run / name, out / name)
        subprocess.run(
            [sys.executable, str(EXTRACTOR), "--ulog", str(ulog_file(run)), "--out-dir", str(out),
             "--frozen", str(run / "g3_frozen.yaml")],
            check=True, cwd=G3, stdout=subprocess.DEVNULL,
        )
    return path


def read_verdict(run: Path) -> dict:
    row = next(csv.DictReader(reextracted_metrics(run).open(encoding="utf-8")))
    reasons = [x for x in (row.get("exclusion") or "").split(";") if x]
    experimental = [x for x in reasons if x not in OPERATIONAL]
    valid = all(x in NON_EXCLUDING for x in experimental)
    row["estimator_fault"] = "estimator_fault" in reasons
    row["valid"] = valid
    row["success"] = valid and not any(x in OPERATIONAL for x in reasons)
    row["source_dir"] = str(run.relative_to(RUNS))
    row["started_utc"] = started_utc(run)
    return row


def launches(strength: str, rep: int) -> list[Path]:
    name = run_name(strength, rep)
    runs = [RUNS / name, *(RUNS / "_attempts").glob(f"{name}_*")]
    return sorted((r for r in runs if (r / "metadata.yaml").is_file()), key=started_utc)


def run_dir(strength: str, rep: int) -> Path:
    key = (strength, rep)
    if key not in _SELECTED:
        complete = [r for r in launches(strength, rep) if status_complete(r)]
        _SELECTED[key] = next((r for r in complete if read_verdict(r)["valid"]), RUNS / run_name(strength, rep))
    return _SELECTED[key]


def fnum(x, default=None):
    if x is None or x == "":
        return default
    try:
        value = float(x)
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def truth(x) -> bool:
    return str(x).lower() in ("true", "1", "yes")


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return x


def fr(x, nd=2) -> str:
    text = fmt(x, nd)
    return text.replace(".", ",") if text != "" else "—"


def med_iqr(vals) -> tuple[float | None, float | None, float | None]:
    v = np.array([x for x in vals if x is not None and math.isfinite(float(x))], dtype=float)
    if len(v) == 0:
        return None, None, None
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def padded_ylim(values, pad_frac: float = 0.15, include=(), lower=None, upper=None):
    xs = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    xs.extend(float(v) for v in include)
    if not xs:
        return lower, upper
    lo, hi = min(xs), max(xs)
    span = max(hi - lo, 1e-3)
    pad = span * pad_frac
    lo, hi = lo - pad, hi + pad
    if lower is not None:
        lo = min(lo, lower)
    if upper is not None:
        hi = max(hi, upper)
    return lo, hi


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def marks(ax, items, labels=True):
    items = [(x, c, L) for x, c, L in items if x is not None and math.isfinite(x)]
    items.sort(key=lambda z: z[0])
    used = []
    span = max(ax.get_xlim()[1] - ax.get_xlim()[0], 1e-3)
    for x, color, letter in items:
        ax.axvline(x, color=color, ls="--", lw=1.0, alpha=0.85, zorder=3)
        if not labels:
            continue
        y = 0.96
        while any(abs(x - u) < 0.05 * span and abs(y - v) < 0.11 for u, v in used):
            y -= 0.14
        ax.text(
            x,
            y,
            letter,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=color, lw=0.8),
            zorder=4,
        )
        used.append((x, y))


def ulog_file(run: Path) -> Path:
    archived = run / "flight.ulg"
    if archived.is_file():
        return archived
    real = next((p for p in run.glob("*.ulg") if not p.is_symlink()), None)
    if real is None:
        raise FileNotFoundError(f"no ULog in {run}")
    return real


def topic(ulog: ULog, name: str) -> dict | None:
    matches = [data.data for data in ulog.data_list if data.name == name and data.multi_id == 0]
    return matches[0] if matches else None


def load_metrics(strength: str, rep: int) -> dict | None:
    run = run_dir(strength, rep)
    if not (run / "metadata.yaml").is_file():
        return None
    row = read_verdict(run)
    row["strength"] = strength
    row["rep"] = rep
    row["id"] = row.get("id") or run.name
    for key in (
        "wi_m_s",
        "ceiling_m",
        "hyst_m",
        "t_thermal_request_s",
        "t_safety_exit_s",
        "t_cross_s",
        "climb_at_cross_m_s",
        "h_peak_m",
        "overshoot_m",
        "t_reaction_s",
        "alt_at_reaction_m",
        "thrust_mean_after_exit",
        "thrust_max_after_exit",
        "thrust_max_forced_glide",
        "below_hyst_hold_s",
        "t_admit_s",
        "alt_at_admit_m",
        "second_thermal_duration_s",
        "alt_at_second_exit_m",
        "v_min_m_s",
        "mission_seq_delta",
    ):
        row[key] = fnum(row.get(key))
    row["ceiling_crossed"] = truth(row.get("ceiling_crossed"))
    row["motor_off_forced_glide"] = truth(row.get("motor_off_forced_glide"))
    row["same_request_held_below_hyst"] = truth(row.get("same_request_held_below_hyst"))
    row["below_hyst_seen"] = truth(row.get("below_hyst_seen"))
    row["new_request_admitted"] = truth(row.get("new_request_admitted"))
    row["mission_continued"] = truth(row.get("mission_continued"))
    row["exclusion"] = row.get("exclusion") or ""
    return row


def all_metrics() -> list[dict]:
    rows = []
    for strength in STRENGTHS:
        for rep in REPS:
            row = load_metrics(strength, rep)
            if row is not None:
                rows.append(row)
    return rows


def cell(rows: list[dict], strength: str) -> list[dict]:
    return [row for row in rows if row["strength"] == strength]


def write_csvs(rows: list[dict]) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    run_cols = [
        "id",
        "source_dir",
        "started_utc",
        "strength",
        "rep",
        "wi_m_s",
        "valid",
        "success",
        "estimator_fault",
        "exclusion",
        "outcome",
        "ceiling_crossed",
        "overshoot_m",
        "climb_at_cross_m_s",
        "t_reaction_s",
        "motor_off_forced_glide",
        "same_request_held_below_hyst",
        "below_hyst_hold_s",
        "new_request_admitted",
        "t_admit_s",
        "second_thermal_duration_s",
        "v_min_m_s",
        "mission_continued",
        "thrust_signal",
    ]
    with (OUT / "g3_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=run_cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in run_cols}
            for key, value in list(out.items()):
                if isinstance(value, bool):
                    out[key] = str(value).lower()
                elif isinstance(value, float):
                    out[key] = fmt(value, 3)
            writer.writerow(out)

    thin_cols = [
        "id",
        "valid",
        "success",
        "exclusion",
        "outcome",
        "safety_exit_cause",
        "v_min_m_s",
        "same_request_held_below_hyst",
        "new_request_admitted",
        "thrust_signal",
    ]
    with (OUT / "g3_metrics_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=thin_cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in thin_cols}
            for key, value in list(out.items()):
                if isinstance(value, bool):
                    out[key] = str(value)
                elif isinstance(value, float):
                    out[key] = fmt(value, 6)
            writer.writerow(out)

    summary = []
    for strength in STRENGTHS:
        rs = cell(rows, strength)
        ok = [r for r in rs if r["success"]]
        rec = {
            "strength": strength,
            "n": len(rs),
            "valid": sum(r["valid"] for r in rs),
            "success": sum(r["success"] for r in rs),
            "ceiling_crossed": sum(r["ceiling_crossed"] for r in rs),
            "held_below_hyst": sum(r["same_request_held_below_hyst"] for r in rs),
            "readmit": sum(r["new_request_admitted"] for r in rs),
            "motor_off": sum(r["motor_off_forced_glide"] for r in rs),
        }
        for key in (
            "overshoot_m",
            "climb_at_cross_m_s",
            "t_reaction_s",
            "below_hyst_hold_s",
            "t_admit_s",
            "second_thermal_duration_s",
            "v_min_m_s",
        ):
            xs = [r[key] for r in ok]
            med, q1, q3 = med_iqr(xs)
            rec[key] = med
            rec[key + "_q1"] = q1
            rec[key + "_q3"] = q3
        summary.append(rec)

    with (OUT / "g3_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        for rec in summary:
            writer.writerow({k: (fmt(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})
    return summary


def figure_bilan(rows: list[dict]):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(STRENGTHS))
    width = 0.36
    n_ok = [sum(1 for r in cell(rows, s) if r["success"]) for s in STRENGTHS]
    n_op = [sum(1 for r in cell(rows, s) if r["valid"] and not r["success"]) for s in STRENGTHS]
    n_ex = [sum(1 for r in cell(rows, s) if not r["valid"]) for s in STRENGTHS]
    ax.bar(x - width / 2, n_ok, width, color="#2ca02c", label="succès opérationnel")
    ax.bar(x - width / 2, n_op, width, bottom=n_ok, color="#ff7f0e", label="échec opérationnel (valid)")
    ax.bar(x + width / 2, n_ex, width, color="#d62728", label="invalide expérimental")
    ax.set_xticks(x)
    ax.set_xticklabels([STRENGTH_FR[s] for s in STRENGTHS])
    ax.set_ylabel("Nombre de runs")
    ax.set_ylim(0, max(REPS) + 1)
    ax.set_title("G3 — bilan protocole (plafond / hystérésis / réarmement), n=10 par intensité")
    ax.legend(loc="upper right", framealpha=0.92)
    for i, s in enumerate(STRENGTHS):
        total = len(cell(rows, s))
        ax.text(i - width / 2, n_ok[i] + n_op[i] + 0.15, f"{n_ok[i]}/{total}", ha="center", fontsize=8)
    fig.tight_layout()
    save(fig, "g3_bilan")


def figure_metriques(rows: list[dict]):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    panels = [
        ("overshoot_m", "Dépassement plafond (m)", CEILING_M * 0),
        ("climb_at_cross_m_s", "Vz au franchissement (m/s)", None),
        ("below_hyst_hold_s", "Maintien sous hystérésis (s)", 8.0),
        ("v_min_m_s", "CAS minimale protocole (m/s)", 10.0),
    ]
    for ax, (key, title, href) in zip(axes.ravel(), panels):
        data, labels, colors = [], [], []
        for strength in STRENGTHS:
            vals = [
                r[key]
                for r in cell(rows, strength)
                if r["success"] and r[key] is not None and math.isfinite(float(r[key]))
            ]
            data.append(vals)
            labels.append(STRENGTH_FR[strength].split(" (")[0])
            colors.append(STRENGTH_COLOR[strength])
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.2)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        if href is not None:
            ax.axhline(href, color="#555555", ls=":", lw=0.9)
        for i, vals in enumerate(data):
            if not vals:
                ax.text(i + 1, ax.get_ylim()[0] if ax.get_ylim()[0] != ax.get_ylim()[1] else 0, "n=0", ha="center")
    fig.suptitle("G3 — métriques sur runs en succès opérationnel (médiane / IQR)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "g3_metriques")


def load_series(strength: str, rep: int, metrics: dict) -> dict:
    run = run_dir(strength, rep)
    ulog = ULog(
        str(ulog_file(run)),
        [
            "vehicle_local_position",
            "vehicle_thrust_setpoint",
            "tecs_status",
            "airspeed_validated",
            "autosoaring_status",
            "autosoaring_control",
        ],
    )
    local = topic(ulog, "vehicle_local_position")
    thrust = topic(ulog, "vehicle_thrust_setpoint")
    tecs = topic(ulog, "tecs_status")
    air = topic(ulog, "airspeed_validated")
    status = topic(ulog, "autosoaring_status")
    control = topic(ulog, "autosoaring_control")
    if local is None or status is None:
        raise RuntimeError(f"incomplete ULog in {run}")
    t_cross = metrics.get("t_cross_s")
    if t_cross is None:
        raise RuntimeError(f"no t_cross_s for {run.name}")
    t0 = ulog.start_timestamp + int(float(t_cross) * 1e6)

    def rel(ts):
        return (np.asarray(ts, dtype=np.int64) - t0) / 1e6

    thr_t = thr = None
    if thrust is not None and "xyz[0]" in thrust:
        thr_t, thr = rel(thrust["timestamp"]), thrust["xyz[0]"].astype(float)
    elif tecs is not None and "throttle_sp" in tecs:
        thr_t, thr = rel(tecs["timestamp"]), tecs["throttle_sp"].astype(float)

    return {
        "strength": strength,
        "rep": rep,
        "metrics": metrics,
        "lp_t": rel(local["timestamp"]),
        "alt": -local["z"].astype(float),
        "thr_t": thr_t,
        "thr": thr,
        "air_t": None if air is None else rel(air["timestamp"]),
        "cas": None if air is None else air["calibrated_airspeed_m_s"].astype(float),
        "st_t": rel(status["timestamp"]),
        "phase": status["fmu_soaring_phase"].astype(int),
        "effective": (
            status["soaring_mode_effective"].astype(int)
            if "soaring_mode_effective" in status
            else np.zeros(len(status["timestamp"]), dtype=int)
        ),
        "ctrl_t": None if control is None else rel(control["timestamp"]),
        "requested": None if control is None else control["soaring_mode"].astype(int),
        "t_reaction": metrics.get("t_reaction_s"),
        "t_admit": metrics.get("t_admit_s"),
        "hold_s": metrics.get("below_hyst_hold_s"),
    }


def _hold_step(t, y, tmin, tmax):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y)
    if not len(t):
        return t, y
    left = tmin if t[0] <= tmin else t[0]
    right = tmax if t[-1] >= tmax else t[-1]
    t = np.concatenate(([left], t, [right]))
    y = np.concatenate(([y[0]], y, [y[-1]]))
    mask = (t >= tmin - 1e-6) & (t <= tmax + 1e-6)
    return t[mask], y[mask]


def _pick_chrono_row(rows: list[dict], strength: str, prefer_success: bool) -> dict | None:
    pool = cell(rows, strength)
    if prefer_success:
        pool = [r for r in pool if r["success"] and r.get("t_cross_s") is not None]
    else:
        pool = [r for r in pool if (not r["success"]) and r.get("t_cross_s") is not None]
    return pool[0] if pool else None


def figure_chronologie(rows: list[dict]):
    series = []
    for strength in STRENGTHS:
        row = _pick_chrono_row(rows, strength, prefer_success=True)
        if row is None:
            series.append(None)
            continue
        series.append(load_series(strength, int(row["rep"]), row))

    tmin, tmax = -15.0, 55.0
    fig = plt.figure(figsize=(11.0, 9.2))
    gs = GridSpec(5, 3, figure=fig, hspace=0.14, wspace=0.14, height_ratios=[1.1, 0.85, 0.9, 0.85, 0.85])
    fig.suptitle(
        "G3 — chronologie protocole (un succès par intensité)\n"
        "A = franchissement $h_{\\max}$ · B = plané forcé · C = fin maintien 8 s / gap · D = réadmission\n"
        "Preuve hystérésis : requête companion = therm. pendant que mode effectif reste plané sous 580 m",
        fontsize=10,
    )
    axes = [[fig.add_subplot(gs[i, j]) for i in range(5)] for j in range(3)]
    for j in range(3):
        for i in range(1, 5):
            axes[j][i].sharex(axes[j][0])

    present = []
    for j, s in enumerate(series):
        a = axes[j]
        strength = STRENGTHS[j]
        if s is None:
            a[0].set_title(STRENGTH_FR[strength] + " — pas de succès")
            continue
        present.append(s)
        m = s["metrics"]
        t_c = None
        if m.get("below_hyst_hold_s") is not None and m.get("t_reaction_s") is not None:
            t_c = float(m["t_reaction_s"]) + 20.0
            below = np.flatnonzero((s["lp_t"] >= 0) & (s["alt"] < CEILING_M - HYST_M))
            if len(below):
                t_below = float(s["lp_t"][int(below[0])])
                t_c = t_below + float(m["below_hyst_hold_s"])
        t_d = None
        if m.get("t_admit_s") is not None and t_c is not None:
            t_d = t_c + 1.5 + float(m["t_admit_s"])
        ev = [
            (0.0, "#ff7f0e", "A"),
            (s["t_reaction"], "#e41a1c", "B"),
            (t_c, "#2ca02c", "C"),
            (t_d, "#9467bd", "D"),
        ]
        m_alt = (s["lp_t"] >= tmin) & (s["lp_t"] <= tmax)
        a[0].plot(s["lp_t"][m_alt], s["alt"][m_alt], color=STRENGTH_COLOR[strength], lw=1.0)
        a[0].axhline(CEILING_M, color="#555555", ls=":", lw=0.9)
        a[0].axhline(CEILING_M - HYST_M, color="#555555", ls="--", lw=0.8)
        if s["thr"] is not None:
            m_thr = (s["thr_t"] >= tmin) & (s["thr_t"] <= tmax)
            a[1].plot(s["thr_t"][m_thr], s["thr"][m_thr], color="#e377c2", lw=0.9)
            a[1].axhline(0.05, color="#999999", ls=":", lw=0.8)
            s["_thr_win"] = s["thr"][m_thr]
        else:
            s["_thr_win"] = np.array([])
        if s["cas"] is not None:
            m_air = (s["air_t"] >= tmin) & (s["air_t"] <= tmax)
            a[2].plot(s["air_t"][m_air], s["cas"][m_air], color="#1f77b4", lw=1.0)
            s["_cas_win"] = s["cas"][m_air]
        else:
            s["_cas_win"] = np.array([])
        if s["requested"] is not None:
            rt, ry = _hold_step(s["ctrl_t"], s["requested"], tmin, tmax)
            a[3].step(rt, ry, where="post", color="#17becf", lw=1.3)
        a[3].set_yticks([0, 1, 3])
        a[3].set_yticklabels(["OFF", "plané", "therm."])
        a[3].set_ylim(-0.4, 3.6)
        et, ey = _hold_step(s["st_t"], s["effective"], tmin, tmax)
        a[4].step(et, ey, where="post", color="#8c564b", lw=1.2)
        a[4].set_yticks([0, 1, 3])
        a[4].set_yticklabels(["OFF", "plané", "therm."])
        a[4].set_ylim(-0.4, 3.6)
        s["_alt_win"] = s["alt"][m_alt]
        for i, ax in enumerate(a):
            ax.set_xlim(tmin, tmax)
            marks(ax, ev, labels=(i == 0))
            if i < 4:
                ax.tick_params(labelbottom=False)
        a[0].set_title(f"{STRENGTH_FR[strength]} — RUN_{s['rep']:02d}")
        a[4].set_xlabel(r"$t=0$ : franchissement du plafond (s)")
        if j == 0:
            for ax, lab in zip(
                a,
                ["Altitude (m)", "Poussée cmd", "CAS (m/s)", "Requête companion", "Mode effectif"],
            ):
                ax.set_ylabel(lab)

    if present:
        alt_lim = padded_ylim([v for s in present for v in s["_alt_win"]], include=(CEILING_M, CEILING_M - HYST_M))
        thr_lim = padded_ylim([v for s in present for v in s["_thr_win"]], include=(0.0, 0.05), lower=-0.05)
        cas_lim = padded_ylim([v for s in present for v in s["_cas_win"]], include=(10.0,))
        for j, s in enumerate(series):
            if s is None:
                continue
            axes[j][0].set_ylim(*alt_lim)
            if len(s["_thr_win"]):
                axes[j][1].set_ylim(*thr_lim)
            if len(s["_cas_win"]):
                axes[j][2].set_ylim(*cas_lim)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.06)
    save(fig, "g3_chronologie")


def figure_echec(rows: list[dict]):
    fails = [r for r in rows if r["valid"] and not r["success"] and r.get("t_cross_s") is not None]
    if not fails:
        fails = [r for r in rows if not r["success"] and r.get("t_cross_s") is not None]
    if not fails:
        print("no operational failure with ceiling cross — skip g3_echec")
        return
    prefer = [r for r in fails if "safety_exit_after_ceiling" in (r.get("exclusion") or "")]
    row = prefer[0] if prefer else fails[0]
    s = load_series(row["strength"], int(row["rep"]), row)
    tmin, tmax = -10.0, 40.0
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 7.2), sharex=True)
    fig.suptitle(
        f"G3 — échec opérationnel {row['id']}\n{row.get('exclusion', '')}",
        fontsize=10,
    )
    m_alt = (s["lp_t"] >= tmin) & (s["lp_t"] <= tmax)
    axes[0].plot(s["lp_t"][m_alt], s["alt"][m_alt], color=STRENGTH_COLOR[row["strength"]], lw=1.1)
    axes[0].axhline(CEILING_M, color="#555555", ls=":", lw=0.9)
    axes[0].axhline(CEILING_M - HYST_M, color="#555555", ls="--", lw=0.8)
    axes[0].set_ylabel("Altitude (m)")
    if s["thr"] is not None:
        m_thr = (s["thr_t"] >= tmin) & (s["thr_t"] <= tmax)
        axes[1].plot(s["thr_t"][m_thr], s["thr"][m_thr], color="#e377c2", lw=1.0)
        axes[1].axhline(0.05, color="#999999", ls=":", lw=0.8)
    axes[1].set_ylabel("Poussée cmd")
    if s["cas"] is not None:
        m_air = (s["air_t"] >= tmin) & (s["air_t"] <= tmax)
        axes[2].plot(s["air_t"][m_air], s["cas"][m_air], color="#1f77b4", lw=1.0)
    axes[2].set_ylabel("CAS (m/s)")
    pt, py = _hold_step(s["st_t"], s["phase"], tmin, tmax)
    axes[3].step(pt, py, where="post", color="#555555", lw=1.2)
    axes[3].set_yticks([1, 2, 3])
    axes[3].set_yticklabels(["plané", "rech.", "therm."])
    axes[3].set_ylabel("Phase FMU")
    axes[3].set_xlabel(r"$t=0$ : franchissement du plafond (s)")
    t_exit = None
    if row.get("t_safety_exit_s") is not None and row.get("t_cross_s") is not None:
        t_exit = float(row["t_safety_exit_s"]) - float(row["t_cross_s"])
    ev = [(0.0, "#ff7f0e", "A"), (s["t_reaction"], "#e41a1c", "B"), (t_exit, "#d62728", "S")]
    for i, ax in enumerate(axes):
        ax.set_xlim(tmin, tmax)
        marks(ax, ev, labels=(i == 0))
    axes[0].legend(
        handles=[
            Patch(facecolor="none", edgecolor="#ff7f0e", label="A plafond"),
            Patch(facecolor="none", edgecolor="#e41a1c", label="B plané forcé"),
            Patch(facecolor="none", edgecolor="#d62728", label="S safety exit"),
        ],
        loc="best",
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "g3_echec")


def copy_to_report():
    REPORT_FIG.mkdir(parents=True, exist_ok=True)
    for path in list(FIG.glob("g3_*.pdf")) + list(FIG.glob("g3_*.png")):
        shutil.copy2(path, REPORT_FIG / path.name)
    print(f"copied figures → {REPORT_FIG}")


def verify_firmware_or_exit() -> None:
    verify = G3 / "verify_g3_firmware.py"
    verified = subprocess.run([sys.executable, str(verify)], capture_output=True, text=True)
    print(verified.stdout, flush=True)
    if verified.returncode:
        print(verified.stderr, flush=True)
        raise SystemExit(
            "firmware_identity mismatch — relancer la campagne sur le gel actuel, "
            "ou passer --skip-firmware-verify pour des figures d'archive."
        )


def print_tables(rows: list[dict], summary: list[dict]):
    print(f"runs={len(rows)} valid={sum(r['valid'] for r in rows)} success={sum(r['success'] for r in rows)}")
    for rec in summary:
        print(
            f"  {rec['strength']:6s} success={rec['success']}/{rec['n']}  "
            f"overshoot_med={fr(rec['overshoot_m'])} m  "
            f"hold_med={fr(rec['below_hyst_hold_s'])} s  "
            f"vmin_med={fr(rec['v_min_m_s'])} m/s"
        )
    fails = [r for r in rows if not r["success"]]
    if fails:
        print("échecs:")
        for r in fails:
            print(f"  {r['id']}: valid={r['valid']} excl={r['exclusion']}")


def main(copy_report: bool = False, verify_firmware: bool = False) -> None:
    if verify_firmware:
        verify_firmware_or_exit()
    rows = all_metrics()
    if len(rows) != 30:
        print(f"WARNING: expected 30 counted runs, found {len(rows)}")
    summary = write_csvs(rows)
    figure_bilan(rows)
    figure_metriques(rows)
    figure_chronologie(rows)
    figure_echec(rows)
    if copy_report:
        copy_to_report()
    print_tables(rows, summary)
    print(f"wrote CSV → {OUT}")
    print(f"wrote figures → {FIG}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy-report", action="store_true", help="copie g3_*.pdf/png vers Figures/g3 du mémoire")
    parser.add_argument(
        "--require-firmware-match",
        action="store_true",
        help="abort si verify_g3_firmware échoue (requis pour cohorte officielle post-relaunch)",
    )
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    args = parser.parse_args()
    RUNS = args.runs_dir
    main(copy_report=args.copy_report, verify_firmware=args.require_firmware_match)
