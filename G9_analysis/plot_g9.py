#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import binomtest, mannwhitneyu, t as student


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
PHASES = {"motorise": "Motorisé",
          "thermique": "Cercle thermique guidé",
          "remontee": "Remontée",
          "plane": "Plané à vitesse fixe"}
ARCH = {"offboard": ("Offboard", "#1f77b4", "s"), "hysoar": ("HySoar", "#d62728", "o")}
CONFIGS = ("Offboard", "HySoar plané", "HySoar thermique")
CONFIG_DISPLAY = {
    "Offboard": "Offboard",
    "HySoar plané": "HySoar, plané à vitesse fixe",
    "HySoar thermique": "HySoar, cercle thermique guidé",
}
CONFIG_LABELS = ("Offboard", "HySoar\nplané à\nvitesse fixe",
                 "HySoar\ncercle thermique\nguidé")
NAV = {4: (0, "AUTO_LOITER"), 3: (1, "AUTO_MISSION"), 14: (2, "OFFBOARD")}
PATTERNS = ("S1", "S2")
V3_DELAYS = (("first_detection_s", "Détection", "#e41a1c", "o"),
             ("first_recovery_thrust_s", "Commande de poussée", "#9467bd", "s"))
DWELLS = {10: "#1b9e77", 20: "#d95f02", 30: "#7570b3", 40: "#e7298a"}
V1_MODES = {"hysoar": {"MISSION": "motorise", "THERMAL": "thermique",
                       "POWERED_RECLIMB": "remontee", "GLIDE": "plane"},
            "offboard": {"OFFBOARD": "motorise", "OFFBOARD_THERMAL": "thermique",
                         "POWERED_RECLIMB": "remontee", "OFFBOARD_GLIDE": "plane"}}
PHASE_COLORS = {"motorise": "#fdd49e", "thermique": "#c7e9c0", "remontee": "#fdae6b",
                "plane": "#c6dbef"}
MODE_COLORS = {"auto_mission_pct": ("AUTO_MISSION (mission HySoar)", "#8c564b"),
               "auto_loiter_pct": ("AUTO_LOITER (maintien ou orbite)", "#bcbd22"),
               "offboard_pct": ("OFFBOARD (mission Offboard)", "#17becf")}
GUARD = 7.7


def number(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def mean_sd(x, digits=2):
    return f"{number(x.mean(), digits)} $\\pm$ {number(x.std(ddof=1), digits)}"


def median_iqr(x, digits=3):
    q1, median, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{number(median, digits)} [{number(q1, digits)}--{number(q3, digits)}]"


def loss_progress(v3, signals, gaps):
    rows = []
    complete = v3.loc[v3["window_complete"], ["run", "pattern", "config"]]
    for loss in gaps.merge(complete, on="run").itertuples():
        end = min(30, loss.resume_rx_s) if pd.notna(loss.resume_rx_s) else 30
        trace = signals[(signals["run"] == loss.run) & (signals["t_s"] >= loss.detected_s)
                        & (signals["t_s"] < end)]
        mission = trace["nav_state"] == (14 if loss.config == "Offboard" else 3)
        rows.append([loss.run, loss.pattern, loss.config, bool(mission.any())])
    return pd.DataFrame(rows, columns=["run", "pattern", "config", "progress"])


def proportion(k, n):
    ci = binomtest(k, n).proportion_ci(method="exact")
    return f"{k}/{n} [{number(100 * ci.low, 0)}--{number(100 * ci.high, 0)}]"


def axis_style(ax):
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(COMMA)


def save_fig(fig, folder, name):
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def dot_summary(ax, x, points, color, marker):
    points = np.sort(np.asarray(points))
    if not len(points):
        return
    jitter = np.linspace(-0.06, 0.06, len(points)) if len(points) > 1 else 0
    ax.scatter(x + jitter, points, s=22, marker=marker, color=color,
               edgecolor="white", lw=0.5, zorder=3)
    sd = points.std(ddof=1) if len(points) > 1 else None
    ax.errorbar(x, points.mean(), yerr=sd, fmt="_", ms=11, mew=1.3,
                capsize=3, color="black", zorder=4)


def plot_v1(v1, folder):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.7))
    labels = {"total_power_W": ("Puissance totale", "Puissance (W)"),
              "pi_power_W": ("Rail Raspberry Pi", "Puissance (W)"),
              "fc_power_W": ("Rail Pixhawk", "Puissance (W)"),
              "cpu_pile_complete_pct": ("Pile calculateur", "CPU (% d'un cœur)")}
    for panel, ax, (metric, (title, label)) in zip("abcd", axes.flat, labels.items()):
        axis_style(ax)
        ax.set_title(f"({panel}) {title}", loc="left")
        ax.set_ylabel(label)
        for i, phase in enumerate(PHASES):
            for dx, (arch, (_, color, marker)) in zip((-0.15, 0.15), ARCH.items()):
                points = v1.loc[(v1["arch"] == arch) & (v1["phase"] == phase), metric]
                dot_summary(ax, i + dx, points, color, marker)
        ax.set_xticks(range(len(PHASES)), PHASES.values())
        ax.set_xlim(-0.48, len(PHASES) - 0.52)
    handles = [plt.Line2D([], [], color=color, marker=marker, ls="", label=label)
               for label, color, marker in ARCH.values()]
    fig.legend(handles=handles, loc="upper center", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_fig(fig, folder, "g9_v1_avionique_cpu")


def plot_v2(v2, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    for panel, ax, metric, title in zip("ab", axes, ("watchdog_s", "thrust_delay_s"),
                                      ("Alerte du chien de garde", "Retour de la commande de poussée")):
        axis_style(ax)
        for _, run in v2.groupby("run"):
            ax.plot(run["dwell_s"], run[metric], color="#999999", lw=0.7, alpha=0.5)
        grouped = v2.groupby("dwell_s")[metric]
        med = grouped.median()
        ax.errorbar(med.index, med, yerr=[med - grouped.quantile(0.25),
                                        grouped.quantile(0.75) - med],
                    fmt="o", color=ARCH["hysoar"][1], capsize=4, zorder=3)
        if metric == "watchdog_s":
            ax.axhline(2, lw=1, ls="--", color="#595959", label="Seuil configuré")
            ax.legend(loc="best")
        ax.set_title(f"({panel}) {title}", loc="left")
        ax.set_ylabel("Délai depuis le dernier message (s)")
        ax.set_xlabel("Durée active préalable (s)")
        ax.set_xticks((10, 20, 30, 40))
    fig.tight_layout()
    save_fig(fig, folder, "g9_v2_delais")


def plot_v3_delays(complete, folder):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.5, 3.6))
    for ax, panel, pattern, title in zip(axes, "ab", PATTERNS, ("Perte totale", "Pertes par rafales")):
        axis_style(ax)
        for i, config in enumerate(CONFIGS):
            sel = complete[(complete["pattern"] == pattern) & (complete["config"] == config)]
            for offset, (metric, _, color, marker) in zip((-0.15, 0.15), V3_DELAYS):
                dot_summary(ax, i + offset, sel[metric].dropna(), color, marker)
        ax.set_title(f"({panel}) {pattern} : {title}", loc="left")
        ax.set_xticks(range(3), CONFIG_LABELS)
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel("Configuration")
    axes[0].set_ylabel("Délai depuis le dernier message (s)")
    handles = [plt.Line2D([], [], color=color, marker=marker, ls="", label=label)
               for _, label, color, marker in V3_DELAYS]
    fig.legend(handles=handles, loc="upper center", ncols=2)
    axes[0].set_ylim(0, 3.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_fig(fig, folder, "g9_v3_delais")


def plot_v3_timelines(complete, signals, gaps, folder):
    for pattern in PATTERNS:
        fig, axes = plt.subplots(5, 3, sharex=True, sharey="row", figsize=(10.5, 7.6),
                                 gridspec_kw={"height_ratios": [0.6, 1, 0.9, 1, 1]})
        for col, config in enumerate(CONFIGS):
            run = complete.loc[(complete["pattern"] == pattern) &
                               (complete["config"] == config), "run"].min()
            trace = signals[signals["run"] == run]
            losses = gaps[gaps["run"] == run]
            t = trace["t_s"]
            color = ARCH["offboard" if config == "Offboard" else "hysoar"][1]
            link_t, link_state = [-5], [1]
            for loss in losses.itertuples():
                link_t.append(loss.last_rx_s)
                link_state.append(0)
                if pd.notna(loss.resume_rx_s) and loss.resume_rx_s <= 30:
                    link_t.append(loss.resume_rx_s)
                    link_state.append(1)
            link_t.append(30)
            link_state.append(link_state[-1])
            for ax in axes[:, col]:
                axis_style(ax)
                ax.set_xlim(-5, 30)
                for loss in losses.itertuples():
                    end = min(30, loss.resume_rx_s) if pd.notna(loss.resume_rx_s) else 30
                    ax.axvspan(loss.last_rx_s, end, color="#bdbdbd", alpha=0.35, lw=0, zorder=0)
                    ax.axvline(loss.detected_s, ls=":", lw=0.8, color="#e41a1c", zorder=1)
            nav = trace["nav_state"].map({code: loc for code, (loc, _) in NAV.items()})
            axes[0, col].step(link_t, link_state, where="post", color="#333333", lw=1.1)
            axes[0, col].set_ylim(-0.25, 1.25)
            axes[0, col].set_yticks([0, 1], ["Absent", "Reçu"])
            axes[0, col].set_title(
                f"({'abc'[col]}) {CONFIG_DISPLAY[config]} — essai {run.rsplit('_', 1)[1]}",
                fontsize=8.5)
            axes[1, col].step(t, nav, where="post", color="#555555", lw=1.3)
            axes[1, col].set_yticks([loc for loc, _ in NAV.values()],
                                   [name for _, name in NAV.values()])
            axes[1, col].set_ylim(-0.35, 2.35)
            axes[2, col].plot(t, 100 * trace["thrust_cmd"], color="#e377c2", lw=0.9)
            axes[3, col].plot(t, trace["cas_m_s"], color=color, lw=1.0)
            axes[4, col].plot(t, trace["alt_local_m"], color="#2ca02c", lw=1.0)
            axes[4, col].set_xlabel("Temps relatif (s)")
        for row, label in enumerate(("Flux", "Mode PX4", "Commande (%)", "CAS (m/s)",
                                     "Altitude locale (m)")):
            axes[row, 0].set_ylabel(label)
        handles = [Patch(facecolor="#bdbdbd", alpha=0.35, label="Interruption du flux"),
                   plt.Line2D([], [], ls=":", color="#e41a1c", label="Détection")]
        fig.legend(handles=handles, loc="upper center", ncols=2)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        save_fig(fig, folder, f"g9_v3_chronologie_{pattern.lower()}")


def shade_phases(ax, trace, arch):
    phase = trace["mode"].map(V1_MODES[arch])
    block = (phase != phase.shift()).cumsum()
    for _, part in trace.groupby(block):
        name = phase.loc[part.index[0]]
        if isinstance(name, str):
            ax.axvspan(part["t_s"].iloc[0], part["t_s"].iloc[-1], lw=0, alpha=0.55,
                       color=PHASE_COLORS[name], zorder=0)


def plot_v1_timeline(trace, folder):
    fig, axes = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(10.5, 6.2))
    rows = (("total_power_W", "Puissance totale (W)"), ("pi_power_W", "Rail Raspberry Pi (W)"),
            ("cpu_pile_complete_pct", "CPU pile suivie (%)"))
    for col, arch in enumerate(("offboard", "hysoar")):
        run = trace.loc[trace["arch"] == arch, "run"].min()
        part = trace[trace["run"] == run]
        name, color, _ = ARCH[arch]
        for row, (metric, label) in enumerate(rows):
            ax = axes[row, col]
            axis_style(ax)
            shade_phases(ax, part, arch)
            ax.plot(part["t_s"], part[metric], color=color, lw=0.5, alpha=0.45)
            smooth = part[metric].rolling(10, center=True, min_periods=1).mean()
            ax.plot(part["t_s"], smooth, color=color, lw=1.2)
            axes[row, 0].set_ylabel(label)
        axes[0, col].set_title(f"({'ab'[col]}) {name} — essai {run.rsplit('_', 1)[1]}", loc="left")
        axes[-1, col].set_xlabel("Temps hôte depuis le lancement (s)")
    handles = [Patch(facecolor=PHASE_COLORS[k], alpha=0.55, label=v) for k, v in PHASES.items()]
    handles.append(plt.Line2D([], [], color="#555555", lw=1.2, label="Moyenne glissante (≈ 5 s)"))
    fig.legend(handles=handles, loc="upper center", ncols=5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_fig(fig, folder, "g9_v1_chronologie")


def plot_v2_timeline(trace, v2, folder):
    run = trace["run"].min()
    part = trace[trace["run"] == run]
    moving = part["cas_m_s"].ne(part["cas_m_s"].iloc[-1])
    part = part.loc[:moving[moving].index[-1]]
    cuts = v2[v2["run"] == run].sort_values("event")
    origin = cuts["last_command_px4_s"].min()
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(10.5, 7.2),
                             gridspec_kw={"height_ratios": [1, 0.6, 1, 1, 1]})
    for ax in axes:
        axis_style(ax)
        for cut in cuts.itertuples():
            start = cut.last_command_px4_s - origin
            ax.axvspan(start, start + 8, color="#bdbdbd", alpha=0.35, lw=0, zorder=0)
            ax.axvline(cut.detection_px4_s - origin, ls=":", lw=0.9, color="#e41a1c")
    axes[0].plot(part["t_s"], part["stream_age_s"], color="#333333", lw=0.9)
    axes[0].axhline(2, ls="--", lw=0.9, color="#595959")
    axes[0].set_ylabel("Âge du dernier\nmessage (s)")
    axes[0].set_ylim(0, 9)
    for cut in cuts.itertuples():
        axes[0].text(cut.last_command_px4_s - origin - 1, 8.1, f"{cut.dwell_s} s actifs",
                     ha="right", fontsize=7)
    axes[1].step(part["t_s"], part["soaring_mode"], where="post", color="#555555", lw=1.2)
    axes[1].set_yticks([0, 1], ["Aucun", "Plané"])
    axes[1].set_ylim(-0.3, 1.3)
    axes[1].set_ylabel("Mode effectif")
    axes[2].plot(part["t_s"], 100 * part["thrust_cmd"], color="#e377c2", lw=0.9)
    axes[2].set_ylabel("Commande (%)")
    axes[3].plot(part["t_s"], part["cas_m_s"], color=ARCH["hysoar"][1], lw=1.0)
    axes[3].axhline(GUARD, ls="--", lw=0.9, color="#595959")
    axes[3].set_ylabel("CAS (m/s)")
    axes[4].plot(part["t_s"], part["alt_local_m"], color="#2ca02c", lw=1.0)
    axes[4].set_ylabel("Altitude locale (m)")
    axes[4].set_xlabel("Temps PX4 depuis le dernier message avant la première coupure (s)")
    axes[0].set_title(f"G9-V2 — vol {run.rsplit('_', 1)[1]}", loc="left")
    handles = [Patch(facecolor="#bdbdbd", alpha=0.35, label="Silence DDS (8 s)"),
               plt.Line2D([], [], ls=":", color="#e41a1c", label="Alerte du chien de garde"),
               plt.Line2D([], [], ls="--", color="#595959",
                          label="Seuil 2 s (haut) ; garde 7,7 m/s (CAS)")]
    fig.legend(handles=handles, loc="upper center", ncols=3)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save_fig(fig, folder, "g9_v2_chronologie")


def plot_v2_flights(v2, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    flights = sorted(v2["run"].unique())
    ax = axes[0]
    axis_style(ax)
    for dx, (dwell, color) in zip((-0.24, -0.08, 0.08, 0.24), DWELLS.items()):
        sel = v2[v2["dwell_s"] == dwell].set_index("run").loc[flights]
        ax.scatter(np.arange(1, len(flights) + 1) + dx, sel["watchdog_s"], s=14, color=color,
                   label=f"{dwell} s", zorder=3)
    ax.axhline(2, ls="--", lw=0.9, color="#595959")
    ax.set_xticks(range(1, len(flights) + 1))
    ax.set_xlabel("Vol")
    ax.set_ylabel("Délai d'alerte (s)")
    ax.set_title("(a) Alerte par vol et durée active préalable", loc="left")
    ax.legend(title="Durée active", ncols=4, loc="upper right")
    ax.set_ylim(1.99, 2.07)
    ax = axes[1]
    axis_style(ax)
    ramp = 1000 * v2["ramp_after_watchdog_s"]
    ax.hist(ramp, bins=np.arange(125, 207.5, 5), color=ARCH["hysoar"][1], alpha=0.8,
            edgecolor="white")
    ax.axvline(ramp.median(), color="black", lw=1)
    ax.set_xlabel("Commande de poussée − alerte (ms)")
    ax.set_ylabel("Coupures")
    ax.set_title("(b) Écart alerte–commande", loc="left")
    ax.xaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    save_fig(fig, folder, "g9_v2_vols")


def plot_v3_summary(complete, folder):
    fig, (ax_modes, ax_mission) = plt.subplots(2, 1, sharex=True, figsize=(8.5, 5.7))
    cells = [(p, c) for p in PATTERNS for c in CONFIGS]
    x = np.arange(len(cells))
    wrapped = {"Offboard": "Offboard", "HySoar plané": "HySoar\nplané à\nvitesse fixe",
               "HySoar thermique": "HySoar\ncercle\nthermique guidé"}
    labels = [p + "\n" + wrapped[c] for p, c in cells]
    medians = complete.groupby(["pattern", "config"])[list(MODE_COLORS)].median()
    axis_style(ax_modes)
    bottom = np.zeros(len(cells))
    for metric, (name, color) in MODE_COLORS.items():
        values = np.array([medians.loc[cell, metric] for cell in cells])
        ax_modes.bar(x, values, bottom=bottom, color=color, width=0.65, label=name)
        bottom += values
    ax_modes.set_ylabel("Part de la fenêtre (%)")
    ax_modes.set_title("(a) Mode PX4 sur la fenêtre de 30 s (médiane)", loc="left")
    axis_style(ax_mission)
    for i, (pattern, config) in enumerate(cells):
        arch = "offboard" if config == "Offboard" else "hysoar"
        sel = complete[(complete["pattern"] == pattern) & (complete["config"] == config)]
        dot_summary(ax_mission, i, sel["waypoint_mode_pct"], ARCH[arch][1], ARCH[arch][2])
    ax_mission.set_title("(b) Suivi des points de passage sur 30 s", loc="left")
    ax_mission.set_ylabel("Part de la fenêtre en mission (%)")
    ax_mission.set_ylim(-5, 105)
    ax_mission.set_xticks(x, labels, fontsize=8)
    ax_mission.set_xlim(-0.55, len(cells) - 0.45)
    for ax in (ax_modes, ax_mission):
        ax.axvline(2.5, color="#999999", lw=0.8)
    fig.legend(*ax_modes.get_legend_handles_labels(), loc="lower center", ncols=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_fig(fig, folder, "g9_v3_synthese")


def write_longtable(folder, name, caption, alignment, headers, rows, groups):
    head = " & ".join(headers) + r" \\"
    lines = [
        "% Généré par analysis/plot_g9.py, ne pas modifier les chiffres à la main.",
        r"{\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\setlength{\LTcapwidth}{\textwidth}",
        rf"\begin{{longtable}}{{@{{}}{alignment}@{{}}}}", rf"\caption{{{caption}}}",
        rf"\label{{tab:{name}}}\\", r"\toprule", head, r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{len(headers)}}}{{c}}{{\textbf{{Tableau~\thetable{{}} (suite)}}}}\\",
        r"\toprule", head, r"\midrule", r"\endhead", r"\midrule",
        rf"\multicolumn{{{len(headers)}}}{{r}}{{\textit{{Suite à la page suivante}}}}\\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    previous = None
    for group, row in zip(groups, rows):
        if previous is not None and group != previous:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
        previous = group
    lines += [r"\end{longtable}", "}", ""]
    (folder / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def welch(a, b):
    diff = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = student.ppf(0.975, df) * np.sqrt(va + vb)
    return diff, diff - half, diff + half


def signed(x, digits):
    return ("+" if x >= 0 else r"\(-\)") + number(abs(x), digits)


def write_detail_tables(folder, v1, v2, v3, v2_trace, losses):
    rows = []
    for phase, label in PHASES.items():
        sel = v1[v1["phase"] == phase]
        for metric, name, digits in (("total_power_W", "Puissance totale (W)", 2),
                                     ("pi_power_W", "Rail Raspberry Pi (W)", 2),
                                     ("fc_power_W", "Rail Pixhawk (W)", 3),
                                     ("cpu_pile_complete_pct", r"CPU pile suivie (\%)", 1)):
            h = sel.loc[sel["arch"] == "hysoar", metric]
            o = sel.loc[sel["arch"] == "offboard", metric]
            diff, low, high = welch(h, o)
            p = mannwhitneyu(h, o, alternative="two-sided").pvalue
            rows.append([label, name, signed(diff, digits),
                         f"[{signed(low, digits)}~; {signed(high, digits)}]",
                         f"{int((h.values[:, None] > o.values[None, :]).sum())}/100",
                         f"{p:.2g}".replace(".", ",")])
    write_table(folder, "g9_v1_ecarts",
                r"V1 : écart HySoar \(-\) Offboard par phase. Différence des moyennes, "
                r"intervalle de confiance à 95~\% de Welch, nombre de couples (HySoar, Offboard) "
                r"où HySoar est supérieur sur les 100 possibles, et valeur \(p\) du test de "
                r"Mann-Whitney bilatéral (essais non appariés, \(n=10+10\)).",
                "llrrrr", ["Phase", "Grandeur", "Écart", "IC 95 \\%", "HySoar $>$", "$p$"], rows)

    rows = []
    for phase, label in PHASES.items():
        for arch, (name, _, _) in ARCH.items():
            sel = v1[(v1["phase"] == phase) & (v1["arch"] == arch)]
            alt = sel["entry_relative_altitude_m"].dropna()
            rows.append([label, name, mean_sd(sel["duration_s"]),
                         f"{number(sel['duration_s'].min())}--{number(sel['duration_s'].max())}",
                         mean_sd(alt) if len(alt) else "--"])
    write_table(folder, "g9_v1_validite",
                "V1 : durée des phases et altitude relative d'entrée, moyenne et écart-type "
                "des dix essais. Les phases sont délimitées par le journal de l'hôte.",
                "llrrr", ["Phase", "Architecture", "Durée (s)", "Étendue (s)",
                          "Altitude d'entrée (m)"], rows)

    rows = []
    cas = {}
    for run, part in v2_trace.groupby("run"):
        cuts = v2[v2["run"] == run]
        origin = cuts["last_command_px4_s"].min()
        cas[run] = min(part.loc[(part["t_s"] >= c - origin) & (part["t_s"] < c - origin + 8),
                                "cas_m_s"].min() for c in cuts["last_command_px4_s"])
    for i, (run, cuts) in enumerate(v2.groupby("run"), 1):
        cuts = cuts.set_index("dwell_s")
        rows.append([f"{i:02d}", *(number(cuts.loc[d, "watchdog_s"], 3) for d in DWELLS),
                     *(number(cuts.loc[d, "thrust_delay_s"], 3) for d in DWELLS),
                     number(cas[run])])
    write_table(folder, "g9_v2_vols",
                "V2 : délais par vol, en secondes depuis le dernier message reçu, pour "
                "chaque durée active préalable (10, 20, 30 et 40~s), et CAS minimale "
                "pendant les quatre silences de 8~s.",
                "c rrrr rrrr r",
                ["Vol", *(rf"\shortstack{{Alerte\\{d} s}}" for d in DWELLS),
                 *(rf"\shortstack{{Poussée\\{d} s}}" for d in DWELLS),
                 r"\shortstack{CAS min.\\silences (m/s)}"], rows)

    rows, groups = [], []
    order = {c: i for i, c in enumerate(CONFIGS)}
    data = v3.assign(o=v3["config"].map(order)).sort_values(["pattern", "o", "run"])
    progressed = losses.groupby("run")["progress"].agg(["sum", "size"])
    for r in data.itertuples():
        def opt(x, digits=2):
            return "--" if pd.isna(x) else number(x, digits)
        rows.append([r.pattern, CONFIG_DISPLAY[r.config], r.run.rsplit("_", 1)[1],
                     f"{r.detected_events}/{r.scheduled_events}",
                     opt(r.first_detection_s), opt(r.first_recovery_mode_s), opt(r.first_recovery_thrust_s),
                     number(r.auto_mission_pct, 0), number(r.auto_loiter_pct, 0),
                     number(r.offboard_pct, 0), str(r.mode_changes), number(r.cas_min_m_s),
                     number(r.roll_abs_max_deg, 1),
                     (f"{progressed.loc[r.run, 'sum']}/{progressed.loc[r.run, 'size']}"
                      if r.run in progressed.index else "--"),
                     "oui" if r.window_complete else rf"\textbf{{non}} ({number(r.window_s, 1)} s)"])
        groups.append((r.pattern, r.config))
    write_longtable(folder, "g9_v3_essais",
                    r"V3 : résultats par essai (\(n=60\)). Temps en secondes depuis le dernier "
                    r"message avant la première coupure. Parts de la fenêtre de 30~s en \%. "
                    r"«~Repli~» : entrée dans le mode visé (\texttt{AUTO\_LOITER} pour Offboard, "
                    r"\texttt{AUTO\_MISSION} pour HySoar), 0 si le mode n'est jamais quitté. "
                    r"«~Progr.~» : pertes pendant lesquelles l'avion est dans son mode de mission "
                    r"après la détection (\texttt{OFFBOARD} pour Offboard, \texttt{AUTO\_MISSION} "
                    r"pour HySoar), sur les pertes de la fenêtre complète.",
                    "l l c c rrr rrr c rr c l",
                    [r"\textbf{Motif}", r"\textbf{Configuration}", r"\textbf{Essai}",
                     r"\shortstack{Détec-\\tions}", r"\shortstack{Détec-\\tion (s)}",
                     r"\shortstack{Repli\\(s)}", r"\shortstack{Pous-\\sée (s)}",
                     r"\shortstack{MIS.\\(\%)}", r"\shortstack{LOIT.\\(\%)}",
                     r"\shortstack{OFFB.\\(\%)}", r"\shortstack{Chang.\\mode}",
                     r"\shortstack{CAS\\min.}", r"\shortstack{\(|\phi|_{\max}\)\\(\si{\degree})}",
                     r"\shortstack{Progr.\\(pertes)}", r"\shortstack{Fenêtre\\complète}"],
                    rows, groups)


def write_table(folder, name, caption, alignment, headers, rows):
    lines = [
        "% Généré par analysis/plot_g9.py, ne pas modifier les chiffres à la main.",
        r"\begin{table}[htbp]", r"\centering",
        rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}", r"\toprule",
        " & ".join(rf"\textbf{{{header}}}" for header in headers) + r" \\", r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]
    (folder / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def write_tables(folder, v1, v2, v3, losses):
    power_rows, cpu_rows = [], []
    for phase, label in PHASES.items():
        for arch, (name, _, _) in ARCH.items():
            group = v1[(v1["phase"] == phase) & (v1["arch"] == arch)]
            power_rows.append([label, name, *(mean_sd(group[k]) for k in
                                              ("pi_power_W", "fc_power_W", "total_power_W"))])
            cpu_rows.append([label, name, *(mean_sd(group[k], 1) for k in
                                            ("cpu_mission_pct", "cpu_mavsdk_pct", "cpu_xrce_pct",
                                             "cpu_pile_complete_pct"))])
    write_table(folder, "g9_v1_puissance",
                "V1 : puissance avionique par phase. Moyenne et écart-type des dix essais "
                "par architecture, en watts.", "llrrr",
                ["Phase", "Architecture", "Raspberry Pi", "Pixhawk", "Total"], power_rows)
    write_table(folder, "g9_v1_cpu",
                r"V1 : charge CPU par processus. Moyenne et écart-type des dix essais par "
                r"architecture, en pourcentage d'un cœur.", "llrrrr",
                ["Phase", "Architecture", "Script", "MAVSDK", "XRCE", "Pile suivie"], cpu_rows)

    delay_rows = [[str(d), str(len(g)), median_iqr(g["watchdog_s"]),
                   median_iqr(g["thrust_delay_s"])] for d, g in v2.groupby("dwell_s")]
    delay_rows.append(["Toutes", str(len(v2)), median_iqr(v2["watchdog_s"]),
                       median_iqr(v2["thrust_delay_s"])])
    write_table(folder, "g9_v2_statistiques",
                "V2 : délai depuis le dernier message reçu. Médiane [Q1--Q3] en secondes ; "
                "les quatre coupures d'un vol ne sont pas indépendantes.", "lrrr",
                ["Durée active (s)", "Coupures", "Alerte (s)", "Commande (s)"], delay_rows)

    outcomes, dynamics = [], []
    for pattern in PATTERNS:
        for config in CONFIGS:
            group = v3[(v3["pattern"] == pattern) & (v3["config"] == config)]
            full = group[group["window_complete"]]
            cell = losses[(losses["pattern"] == pattern) & (losses["config"] == config)]
            shown = CONFIG_DISPLAY[config]
            outcomes.append([pattern, shown, f"{len(full)}/{len(group)}",
                             f"{group['detected_events'].sum()}/{group['scheduled_events'].sum()}",
                             proportion(int(cell["progress"].sum()), len(cell)),
                             median_iqr(full["waypoint_mode_pct"], 1)])
            dynamics.append([pattern, shown, median_iqr(full["first_detection_s"], 2),
                             median_iqr(full["first_recovery_thrust_s"], 2),
                             number(full["cas_min_m_s"].min()),
                             number(full["roll_abs_max_deg"].max(), 1)])
    write_table(folder, "g9_v3_observations",
                r"V3 : couverture des journaux, détections et continuité de la mission. "
                r"Mode de mission : \texttt{OFFBOARD} pour Offboard, dont le compagnon suit la "
                r"mission, et \texttt{AUTO\_MISSION} pour HySoar. Progression : pertes des "
                r"fenêtres complètes pendant lesquelles l'avion est dans son mode de mission "
                r"après la détection, avec l'intervalle binomial exact à 95~\% (en \%). "
                r"Temps en mission : part de la fenêtre de 30~s passée dans ce mode, "
                r"médiane [Q1--Q3] en \%.",
                "llrrrr", ["Motif", "Configuration", "Fenêtres complètes", "Détections",
                           "Progression", "Temps en mission"], outcomes)
    missing_thrust = int(v3.loc[v3["window_complete"], "first_recovery_thrust_s"].isna().sum())
    write_table(folder, "g9_v3_diagnostics",
                "V3 : délais de la première interruption, médiane [Q1--Q3], et extrêmes "
                "de vitesse air calibrée (CAS) et de roulis absolu. Fenêtres complètes "
                "uniquement. Le délai de commande de poussée exclut les reprises "
                f"non observées avant le retour du flux ({missing_thrust} cas).",
                "llrrrr", ["Motif", "Configuration", "Détection (s)", "Poussée (s)",
                           "CAS min. (m/s)", "Roulis max." + r" ($^\circ$)"], dynamics)


def main(source, figures, tables):
    v1, v2, v3, signals, gaps, v1_trace, v2_trace = [
        pd.read_csv(source / f"{name}.csv") for name in
        ("v1_phases", "v2_coupures", "v3_fenetres", "v3_chronologies", "v3_coupures",
         "v1_chronologies", "v2_chronologies")
    ]
    if not (v1.groupby(["arch", "phase"]).size().eq(10).all() and len(v1) == 80
            and v2.groupby("run").size().eq(4).all() and len(v2) == 80
            and v3.groupby(["pattern", "config"]).size().eq(10).all() and len(v3) == 60):
        raise ValueError("Effectifs G9 inattendus : vérifier les archives avant publication.")
    if v2[["watchdog_s", "thrust_delay_s"]].isna().any().any():
        raise ValueError("Délai V2 manquant : adapter les dénominateurs avant publication.")
    v3["waypoint_mode_pct"] = v3["offboard_pct"].where(
        v3["config"].eq("Offboard"), v3["auto_mission_pct"])
    complete = v3[v3["window_complete"]]
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    plot_v1(v1, figures)
    plot_v1_timeline(v1_trace, figures)
    plot_v2(v2, figures)
    plot_v2_timeline(v2_trace, v2, figures)
    plot_v2_flights(v2, figures)
    plot_v3_delays(complete, figures)
    plot_v3_timelines(complete, signals, gaps, figures)
    losses = loss_progress(v3, signals, gaps)
    plot_v3_summary(complete, figures)
    write_tables(tables, v1, v2, v3, losses)
    write_detail_tables(tables, v1, v2, v3, v2_trace, losses)
    print(f"9 figures et 9 tableaux générés ; {len(complete)}/{len(v3)} fenêtres V3 complètes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CSV produits par analyze_g9.py")
    parser.add_argument("figures", type=Path, help="Dossier des figures du chapitre")
    parser.add_argument("tables", type=Path, help="Dossier des tableaux du chapitre")
    args = parser.parse_args()
    main(args.source, args.figures, args.tables)
