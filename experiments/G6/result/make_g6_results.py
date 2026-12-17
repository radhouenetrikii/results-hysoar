#!/usr/bin/env python3

from __future__ import annotations

import csv
import math
import shutil
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.ticker import FuncFormatter
from pyulog import ULog
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

G6 = Path("/home/radhouene/Documents/results_vf/G6")
sys.path.insert(0, str(G6))
from g6_common import read_events
from perf_counters import inherited_children, parse as parse_perf

EXP = Path("/home/radhouene/Documents/results_vf/experiments/G6")
RUNS = EXP / "runs"
OUT = EXP / "result"
FIG = OUT / "figures"
THESIS_FIG = Path("/home/radhouene/Downloads/hysoar_v3/experiments_and_results/figures/g6")
ARCHS = ("A1", "A2")
_REPS_BY_ARCH = {a: {int(p.name[-2:]) for p in RUNS.glob(f"G6_SITL_{a}_RUN_??")} for a in ARCHS}
REPS = tuple(sorted(set.intersection(*_REPS_BY_ARCH.values())))
_UNPAIRED = sorted(set.union(*_REPS_BY_ARCH.values()) - set(REPS))
if _UNPAIRED:
    print(f"WARNING: unpaired repetitions excluded: {_UNPAIRED}", file=sys.stderr)
PHASES = ("glide", "thermal")
ARCH_NAME = {"A1": "A1 Offboard", "A2": "A2 HySoar"}
ARCH_COLOR = {"A1": "#1f77b4", "A2": "#d62728"}
PHASE_NAME = {"glide": "plané", "thermal": "thermique"}
SCRIPT = {"A1": "a1_companion", "A2": "a2_companion"}
NAV_NAMES = {3: "AUTO_MISSION", 4: "AUTO_LOITER", 14: "OFFBOARD"}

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
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def run_dir(arch: str, rep: int) -> Path:
    return RUNS / f"G6_SITL_{arch}_RUN_{rep:02d}"


def topic(u: ULog, name: str):
    return next(d.data for d in u.data_list if d.name == name and d.multi_id == 0)


def roll_deg(att) -> np.ndarray:
    w, x, y, z = (att[f"q[{i}]"] for i in range(4))
    return np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))


def ulog_windows(u: ULog, events: list[dict]) -> dict:
    lp = topic(u, "vehicle_local_position")
    t = lp["timestamp"] / 1e6
    alt = -lp["z"]
    ev = {e["event"]: e for e in events}
    a_req, a_end, a_th = (float(ev[k]["alt_m"]) for k in ("glide_request", "glide_end", "thermal_end"))
    i0 = int(np.argmax(alt >= a_req - 0.5))
    i1 = i0 + int(np.argmax(alt[i0:] <= a_end + 0.5))
    i2 = i1 + int(np.argmax(alt[i1:] >= a_th - 0.5))
    assert i0 < i1 < i2, (i0, i1, i2)
    assert alt[i0] >= a_req - 0.5 and alt[i1] <= a_end + 0.5 and alt[i2] >= a_th - 0.5, "threshold not reached"
    assert not np.any(alt[i0:i1] <= a_end + 0.5) and not np.any(alt[i1 + 1:i2] >= a_th - 0.5)
    return {"t": t, "alt": alt, "lp": lp, "glide": (t[i0], t[i1]), "thermal": (t[i1], t[i2])}


def in_win(ts: np.ndarray, win: tuple[float, float]) -> np.ndarray:
    return (ts >= win[0]) & (ts <= win[1])


def flight_metrics(d: Path, events: list[dict]) -> tuple[dict, dict]:
    u = ULog(str(d / "flight.ulg"), ["vehicle_local_position", "vehicle_thrust_setpoint", "airspeed_validated",
                                      "vehicle_attitude", "vehicle_status"])
    uw = ulog_windows(u, events)
    thr, air, att, st = (topic(u, n) for n in ("vehicle_thrust_setpoint", "airspeed_validated",
                                               "vehicle_attitude", "vehicle_status"))
    th = list(csv.DictReader((d / "thermal.csv").open()))
    col_e, col_n = float(th[0]["x_east_m"]), float(th[0]["y_north_m"])
    roll = np.abs(roll_deg(att))
    ev = {e["event"]: float(e["wall_s"]) for e in events}
    out = {}
    for ph in PHASES:
        win = uw[ph]
        m_thr = in_win(thr["timestamp"] / 1e6, win)
        m_air = in_win(air["timestamp"] / 1e6, win)
        m_att = in_win(att["timestamp"] / 1e6, win)
        m_lp = in_win(uw["t"], win)
        nav = st["nav_state"][in_win(st["timestamp"] / 1e6, win)]
        modes = sorted({NAV_NAMES.get(int(n), str(int(n))) for n in nav})
        wall = ev["glide_end" if ph == "glide" else "thermal_end"] - ev["glide_request" if ph == "glide" else "thermal_request"]
        sim = win[1] - win[0]
        alt_w = uw["alt"][m_lp]
        dist = np.hypot(uw["lp"]["x"][m_lp] - col_n, uw["lp"]["y"][m_lp] - col_e)
        out[ph] = {
            "sim_s": sim,
            "rtf": sim / wall,
            "thrust_max": float(np.nanmax(thr["xyz[0]"][m_thr])),
            "cas_med": float(np.nanmedian(air["calibrated_airspeed_m_s"][m_air])),
            "cas_min": float(np.nanmin(air["calibrated_airspeed_m_s"][m_air])),
            "roll_med": float(np.median(roll[m_att])),
            "roll_p95": float(np.percentile(roll[m_att], 95)),
            "vz_mean": float((alt_w[-1] - alt_w[0]) / sim),
            "giveback_m": float(np.max(np.maximum.accumulate(alt_w) - alt_w)) if ph == "thermal" else math.nan,
            "dist_col_med": float(np.median(dist)) if ph == "thermal" else math.nan,
            "modes": "/".join(modes),
        }
    series = {"uw": uw, "air": air, "thr": thr}
    return out, series


def load_run(arch: str, rep: int) -> dict:
    d = run_dir(arch, rep)
    s = yaml.safe_load((d / "run_summary.yaml").read_text())
    events = read_events(d / "companion_events.csv")
    flight, series = flight_metrics(d, events)
    rows = []
    for ph in PHASES:
        w = s["phases"][ph]
        cs = w["companion_side"]
        scr = w[SCRIPT[arch]]
        row = {
            "id": d.name, "arch": arch, "rep": rep, "phase": ph, "valid": s["valid"],
            "duration_s": w["duration_s"], "alt_start_m": w["alt_start_m"], "alt_end_m": w["alt_end_m"],
            "side_minstr": cs["minstr_per_s"], "side_cpu": cs["cpu_pct_one_core"], "side_rss": cs["rss_mean_mb"],
            "side_ipc": cs["ipc"], "side_j_min": 60.0 * cs["energy_attr_j"] / w["duration_s"],
            "side_tc_over_cpu": cs["task_clock_s"] / cs["cpu_s"],
            "script_minstr": scr["minstr_per_s"], "script_cpu": scr["cpu_pct_one_core"], "script_rss": scr["rss_mean_mb"],
            "mavsdk_minstr": w["mavsdk_server"]["minstr_per_s"], "mavsdk_cpu": w["mavsdk_server"]["cpu_pct_one_core"],
            "mavsdk_rss": w["mavsdk_server"]["rss_mean_mb"],
            "xrce_minstr": w["xrce_agent"]["minstr_per_s"] if arch == "A2" else 0.0,
            "xrce_cpu": w["xrce_agent"]["cpu_pct_one_core"] if arch == "A2" else 0.0,
            "xrce_rss": w["xrce_agent"]["rss_mean_mb"] if arch == "A2" else 0.0,
            "px4_minstr": w["px4"]["minstr_per_s"], "px4_cpu": w["px4"]["cpu_pct_one_core"], "px4_rss": w["px4"]["rss_mean_mb"],
            "px4_ipc": w["px4"]["ipc"], "gz_cpu": w["gz_sim"]["cpu_pct_one_core"],
            "foreign_share": w["foreign_share"], "pkg_w": w["rapl_pkg_mean_w"], "busy_cores": w["sys_mean_busy_cores"],
        }
        row.update({f"fl_{k}": v for k, v in flight[ph].items()})
        rows.append(row)
    return {"rows": rows, "dir": d, "events": events, "series": series}


def companion_rate_series(d: Path, arch: str, t0: float) -> tuple[np.ndarray, np.ndarray]:
    keys = {SCRIPT[arch], "mavsdk_server"} | ({"xrce_agent"} if arch == "A2" else set())
    child = inherited_children(d)
    bins: dict[int, float] = {}
    for r in parse_perf(d):
        if r["key"] not in keys or not r["event"].startswith("instructions"):
            continue
        k = int(math.floor(r["wall"] - t0))
        bins[k] = bins.get(k, 0.0) + r["value"]
    if child.get(SCRIPT[arch]) == "mavsdk_server":
        for r in parse_perf(d):
            if r["key"] == "mavsdk_server" and r["event"].startswith("instructions"):
                k = int(math.floor(r["wall"] - t0))
                bins[k] = bins.get(k, 0.0) - r["value"]
    ks = np.array(sorted(bins))
    return ks.astype(float), np.array([bins[k] for k in ks]) / 1e6


def px4_rate_series(d: Path, t0: float) -> tuple[np.ndarray, np.ndarray]:
    bins: dict[int, float] = {}
    for r in parse_perf(d):
        if r["key"] == "px4" and r["event"].startswith("instructions"):
            k = int(math.floor(r["wall"] - t0))
            bins[k] = bins.get(k, 0.0) + r["value"]
    ks = np.array(sorted(bins))
    return ks.astype(float), np.array([bins[k] for k in ks]) / 1e6


def smooth(y: np.ndarray, n: int = 10) -> np.ndarray:
    if len(y) < n:
        return y
    return np.convolve(y, np.ones(n) / n, mode="same")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_chronologie(data: dict, rep: int) -> None:
    fig, ax = plt.subplots(4, 1, figsize=(10.5, 8.6), sharex=True)
    for arch in ARCHS:
        r = data[(arch, rep)]
        ev = {e["event"]: float(e["wall_s"]) for e in r["events"]}
        t0w = ev["glide_request"]
        uw = r["series"]["uw"]
        t0s = uw["glide"][0]
        c = ARCH_COLOR[arch]
        m = (uw["t"] >= t0s - 20) & (uw["t"] <= uw["thermal"][1] + 20)
        ax[0].plot(uw["t"][m] - t0s, uw["alt"][m], color=c, lw=1.1, label=ARCH_NAME[arch])
        air = r["series"]["air"]
        ta = air["timestamp"] / 1e6
        ma = (ta >= t0s - 20) & (ta <= uw["thermal"][1] + 20)
        ax[1].plot(ta[ma] - t0s, air["calibrated_airspeed_m_s"][ma], color=c, lw=0.6, alpha=0.8)
        x, y = companion_rate_series(r["dir"], arch, t0w)
        mx = (x >= -20) & (x <= ev["thermal_end"] - t0w + 20)
        ax[2].plot(x[mx], y[mx], color=c, lw=0.4, alpha=0.35)
        ax[2].plot(x[mx], smooth(y[mx]), color=c, lw=1.3, label=ARCH_NAME[arch])
        x, y = px4_rate_series(r["dir"], t0w)
        mx = (x >= -20) & (x <= ev["thermal_end"] - t0w + 20)
        ax[3].plot(x[mx], y[mx], color=c, lw=0.4, alpha=0.35)
        ax[3].plot(x[mx], smooth(y[mx]), color=c, lw=1.3, label=ARCH_NAME[arch])
        for a in ax:
            a.axvline(ev["thermal_request"] - t0w, color=c, ls="--", lw=0.9, alpha=0.8)
            a.axvline(ev["thermal_end"] - t0w, color=c, ls=":", lw=0.9, alpha=0.8)
    ax[0].axhline(200, color="#999999", ls=":", lw=0.8)
    ax[0].axhline(700, color="#999999", ls=":", lw=0.8)
    ax[0].set_ylabel("Altitude (m)")
    ax[0].legend(loc="upper right")
    ax[1].set_ylabel("CAS (m/s)")
    ax[1].axhline(12, color="#555555", ls=":", lw=0.8)
    ax[1].axhline(13, color="#555555", ls=":", lw=0.8)
    ax[1].set_ylim(9, 17)
    ax[2].set_ylabel("Côté compagnon\n(M instr./s)")
    ax[2].set_ylim(0, 100)
    ax[2].legend(loc="lower right")
    ax[3].set_ylabel("PX4\n(M instr./s)")
    ax[3].set_ylim(0, 480)
    ax[3].set_xlabel("Temps depuis la demande de plané (s)")
    ax[0].text(200, 640, "fenêtre plané", ha="center", fontsize=8)
    ax[0].text(560, 640, "fenêtre thermique", ha="center", fontsize=8)
    for a in ax:
        a.yaxis.set_major_formatter(COMMA)
    fig.suptitle(f"G6, répétition {rep} : plané puis thermique moteur coupé "
                 "(tirets : début du thermique, pointillés : 700 m atteints)", fontsize=10)
    fig.tight_layout()
    save(fig, "g6_chronologie")


def fig_par_mission(rows: list[dict]) -> None:
    specs = [
        ("side_minstr", "Côté compagnon (M instr./s)"),
        ("side_cpu", "Côté compagnon (% d'un cœur)"),
        ("side_rss", "Côté compagnon, RSS (Mo)"),
        ("px4_minstr", "PX4 (M instr./s)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6))
    for ax, (key, title) in zip(axes, specs):
        for j, ph in enumerate(PHASES):
            xs = {"A1": 2 * j, "A2": 2 * j + 0.8}
            for rep in REPS:
                v = {a: next(r[key] for r in rows if r["arch"] == a and r["rep"] == rep and r["phase"] == ph) for a in ARCHS}
                ax.plot([xs["A1"], xs["A2"]], [v["A1"], v["A2"]], color="#999999", lw=0.7, zorder=1)
            for a in ARCHS:
                vals = [r[key] for r in rows if r["arch"] == a and r["phase"] == ph]
                ax.scatter([xs[a]] * len(vals), vals, color=ARCH_COLOR[a], s=22, zorder=3, edgecolor="white", lw=0.5,
                           label=ARCH_NAME[a] if j == 0 else None)
                ax.hlines(statistics.median(vals), xs[a] - 0.25, xs[a] + 0.25, color="black", lw=1.3, zorder=4)
        ax.set_xticks([0, 0.8, 2, 2.8])
        ax.set_xticklabels(["A1\nplané", "A2\nplané", "A1\nthermique", "A2\nthermique"], fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].legend(loc="center left", fontsize=7)
    fig.tight_layout()
    save(fig, "g6_par_mission")


def fig_decomposition(summary: dict) -> None:
    parts = [("script", "script compagnon", "#7f7f7f"), ("mavsdk", "mavsdk_server", "#bcbd22"),
             ("xrce", "MicroXRCEAgent", "#9467bd")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    labels, pos = [], []
    for j, ph in enumerate(PHASES):
        for i, a in enumerate(ARCHS):
            labels.append(f"{a}\n{PHASE_NAME[ph]}")
            pos.append(j * 2.4 + i)
    for ax, (unit, title) in zip(axes, [("minstr", "Instructions (M/s)"), ("cpu", "CPU (% d'un cœur)"), ("rss", "RSS (Mo)")]):
        k = 0
        for j, ph in enumerate(PHASES):
            for a in ARCHS:
                bottom = 0.0
                for key, name, col in parts:
                    v = summary[(a, ph)][f"{key}_{unit}"]
                    ax.bar(pos[k], v, bottom=bottom, color=col, width=0.8, edgecolor="white", lw=0.5,
                           label=name if k == 1 else None)
                    bottom += v
                ax.text(pos[k], bottom, f"{bottom:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=7)
                k += 1
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.yaxis.set_major_formatter(COMMA)
        ax.margins(y=0.12)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "g6_decomposition")


def fig_robustesse(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    for a in ARCHS:
        sel = [r for r in rows if r["arch"] == a]
        x = [100 * r["foreign_share"] for r in sel]
        for ax, key in zip(axes, ("side_minstr", "side_cpu")):
            ax.scatter(x, [r[key] for r in sel], color=ARCH_COLOR[a], s=24, edgecolor="white", lw=0.5, label=ARCH_NAME[a])
    axes[0].set_ylabel("Côté compagnon (M instr./s)")
    axes[1].set_ylabel("Côté compagnon (% d'un cœur)")
    for ax in axes:
        ax.set_xlabel("Charge étrangère sur les CPU compagnon (%)")
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].legend(loc="center right", fontsize=7)
    fig.tight_layout()
    save(fig, "g6_robustesse")


def median_range(vals: list[float]) -> tuple[float, float, float]:
    return statistics.median(vals), min(vals), max(vals)


def main() -> int:
    data = {(a, r): load_run(a, r) for a in ARCHS for r in REPS}
    rows = [row for v in data.values() for row in v["rows"]]
    assert REPS and len(rows) == 4 * len(REPS) and all(r["valid"] for r in rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "g6_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    numeric = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ("rep",) and not isinstance(v, bool)]
    summary, sum_rows = {}, []
    for a in ARCHS:
        for ph in PHASES:
            sel = [r for r in rows if r["arch"] == a and r["phase"] == ph]
            srow = {"arch": a, "phase": ph, "n": len(sel)}
            agg = {}
            for k in numeric:
                med, lo, hi = median_range([r[k] for r in sel])
                srow[f"{k}.median"], srow[f"{k}.min"], srow[f"{k}.max"] = med, lo, hi
                agg[k] = med
            summary[(a, ph)] = agg
            sum_rows.append(srow)
    with (OUT / "g6_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    paired = []
    for ph in PHASES:
        for k in ("side_minstr", "side_cpu", "side_rss", "side_j_min", "script_minstr", "px4_minstr", "px4_cpu",
                  "duration_s"):
            d = [next(r[k] for r in rows if r["arch"] == "A2" and r["rep"] == rep and r["phase"] == ph)
                 - next(r[k] for r in rows if r["arch"] == "A1" and r["rep"] == rep and r["phase"] == ph) for rep in REPS]
            mean, sd = statistics.mean(d), statistics.stdev(d)
            half = student_t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
            a1 = [next(r[k] for r in rows if r["arch"] == "A1" and r["rep"] == rep and r["phase"] == ph) for rep in REPS]
            p = wilcoxon([x + y for x, y in zip(a1, d)], a1).pvalue if len(d) >= 5 else math.nan
            paired.append({"phase": ph, "metric": k, **{f"d_rep{rep}": v for rep, v in zip(REPS, d)},
                           "median": statistics.median(d), "min": min(d), "max": max(d), "mean": mean, "sd": sd,
                           "ci95_lo": mean - half, "ci95_hi": mean + half,
                           "n_positive": sum(v > 0 for v in d), "wilcoxon_p": p})
    with (OUT / "g6_paired.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)

    fig_chronologie(data, 1)
    fig_par_mission(rows)
    fig_decomposition(summary)
    fig_robustesse(rows)
    THESIS_FIG.mkdir(parents=True, exist_ok=True)
    for p in FIG.glob("g6_*.pdf"):
        shutil.copy2(p, THESIS_FIG / p.name)
    print(f"runs={len(rows) // 2} -> {OUT} ; figures copied to {THESIS_FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
