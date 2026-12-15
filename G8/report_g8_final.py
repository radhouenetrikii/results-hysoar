#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analyze_g8_final import (FIG, FMU_FR, OUT, PHASE_ABBR, PHASE_FR, R_EARTH, THR_MAX_PCT, dist_m, load_all,
                              r2_allen)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.3})

REGIME = {0: "Cr.", 1: "Pl.", 3: "Th.", 4: "Prép.", 5: "Réc."}
OUT_FR = {"exploité": "Exploité", "détecté": "Détecté", "détecté, ignoré": "Ignoré",
          "non détecté": "Non détecté"}


def fr(x, nd=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}".replace(".", "{,}")


def frp(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def miqr(s):
    s = pd.Series(s, dtype=float).dropna()
    if not len(s):
        return dict(n=0)
    return dict(med=float(s.median()), q1=float(s.quantile(.25)), q3=float(s.quantile(.75)),
                min=float(s.min()), max=float(s.max()), n=int(len(s)))


def frames(res):
    enc = pd.concat([R["enc"] for R in res if len(R["enc"])], ignore_index=True)
    ex_rows, it_rows, se_rows, run_rows = [], [], [], []
    for R in res:
        for j, e in enumerate(R["expls"], 1):
            ex_rows.append(dict(
                seed=R["seed"], k=j, gt=e["gt"], wi=e["wi"], t0=e["t0"], t1=e["t1"], dur=e["dur"],
                alt_in=e["alt_in"], alt_out=e["alt_out"], alt_max=e["alt_max"], reason=e["reason"],
                ph0=e["st0"]["phase"], w0=e["st0"]["wi_t"], age0=e["st0"]["age_ratio"],
                ph1=e["st1"]["phase"], w1=e["st1"]["wi_t"], died=e["died_inside"],
                fmu_entry=e["fmu_entry"], fmu_after=e["fmu_after"], forced=e.get("forced_mission", False),
                d_entry=e["d_entry"], d_final=e["d_final"], d_min=e["d_min"], n_iter=e["n_iter"],
                w_net=e["w_net"], w_air=e["w_air"], d_uav_med=e["d_uav_med"],
                lat_gt=float(R["gt"].set_index("id").loc[e["gt"]].lat),
                lon_gt=float(R["gt"].set_index("id").loc[e["gt"]].lon),
                lat_final=e["lat_final"], lon_final=e["lon_final"],
                det_climb=(e["det"] or {}).get("climb", np.nan), det_ve=(e["det"] or {}).get("ve", np.nan)))
            for i, (t, d, kind) in enumerate(e["center_err"]):
                it_rows.append(dict(seed=R["seed"], k=j, gt=e["gt"], iter=i, t=t, err=d, kind=kind))
        u = R["ulog"]
        for s in u["exits"]:
            se_rows.append(dict(seed=R["seed"], **s))
        e = R["enc"]
        exs = R["expls"]
        run_rows.append(dict(
            seed=R["seed"], n_simul=R["n_simul"], n_alive=R["n_alive_mission"],
            n_crossed=int(e['gt'].nunique()) if len(e) else 0,
            n_det=int(e[e.detected]['gt'].nunique()) if len(e) else 0,
            n_expl=len(exs), n_gt_expl=len({x["gt"] for x in exs}),
            n_ceiling=sum(x["reason"] == "plafond 500 m" for x in exs),
            n_drop=sum(x["reason"] == "perte de 30 m" for x in exs),
            n_latch=sum(x["reason"] == "sous-vitesse PX4" for x in exs),
            n_se=len(u["exits"]), n_se_th=sum(s["prev_phase"] == 3 for s in u["exits"]),
            n_se_gl=sum(s["prev_phase"] == 1 for s in u["exits"]),
            n_glide=u["entries"][1], n_thermal=u["entries"][3],
            dur_thermal=u["dur"][3], dur_glide=u["dur"][1], seq=u["seq_last"],
            seq_regress=u["seq_regress"], nav_leave=u["nav_leave"], t_stop=R["t_stop"],
            eas_glide_med=u["eas_glide_med"], guard_glide_med=u["guard_glide_med"],
            eas_therm_med=u["eas_therm_med"], guard_therm_med=u["guard_therm_med"],
            n_det_events=len(R["dets"]), n_skip=sum(d["skipped"] for d in R["dets"]),
            false_det=sum(1 for d in R["dets"] if d["gt"] is None or d["d_gt"] > 150),
            alt_max=float(R["track"].alt.max()),
        ))
    ex = pd.DataFrame(ex_rows)
    it = pd.DataFrame(it_rows)
    se = pd.DataFrame(se_rows)
    rr = pd.DataFrame(run_rows)
    bl = pd.DataFrame([b for R in res for b in R["blocks"]])
    return enc, ex, it, se, rr, bl


def candidate(enc):
    return enc["first"] & ~enc["busy"] & (enc.alt_min < 500) & ~enc.initial_climb


def available(enc):
    a = enc[candidate(enc) & (enc.reason != "poussée active")].copy()
    a["det"] = a.outcome.isin(["exploité", "détecté"])
    return a


def logistic_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)

    def nll(p):
        w50, s = p[0], math.exp(p[1])
        z = np.clip((x - w50) / s, -30, 30)
        pr = 1 / (1 + np.exp(-z))
        pr = np.clip(pr, 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))

    r = minimize(nll, [2.0, math.log(0.3)], method="Nelder-Mead")
    w50, s = r.x[0], math.exp(r.x[1])
    return w50, s, (lambda w: 1 / (1 + np.exp(-(np.asarray(w) - w50) / s)))


def _circle(ax, lat, lon, r, lat0, **kw):
    th = np.linspace(0, 2 * np.pi, 120)
    dlat = np.degrees(r * np.sin(th) / R_EARTH)
    dlon = np.degrees(r * np.cos(th) / (R_EARTH * math.cos(math.radians(lat0))))
    ax.plot(lon + dlon, lat + dlat, **kw)


def plot_map(R, path):
    tr, enc = R["track"], R["enc"]
    fig, ax = plt.subplots(figsize=(10, 7.4))
    pts = np.c_[tr.lon.values, tr.lat.values]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="jet", norm=plt.Normalize(0, 60), linewidths=1.3, zorder=2)
    lc.set_array(np.clip(tr.thr.values[:-1], 0, 60))
    ax.add_collection(lc)
    lat0 = tr.lat.mean()
    det_ids = set(enc[enc.detected]['gt']) if len(enc) else set()
    lon_lo, lon_hi = tr.lon.min(), tr.lon.max()
    lat_lo, lat_hi = tr.lat.min(), tr.lat.max()
    k_lab = 0
    labels = []
    for gid, grp in (enc.groupby("gt") if len(enc) else []):
        g = grp.iloc[0]
        if gid in det_ids:
            row = grp[grp.detected].iloc[0]
            color, ls, txt_c = "red", "-", "darkred"
            res_txt = OUT_FR[row.outcome].lower()
        else:
            row = grp.loc[grp.w_uav_max.idxmax()]
            color, ls, txt_c = "royalblue", "--", "navy"
            res_txt = "non détecté"
        r = float(r2_allen(row.alt))
        _circle(ax, g.lat, g.lon, r, lat0, color=color, ls=ls, lw=1.5, zorder=3)
        ax.plot(g.lon, g.lat, "+", color=color, ms=7, mew=1.4, zorder=3)
        label = (f"#{gid} t={row.t_in:.0f} s\n{PHASE_FR.get(row.phase, row.phase)}, "
                 f"$w_i(t)$={frp(row.wi_t, 2)} m/s\n$w_{{uav}}$={frp(row.w_uav_max, 2)} m/s, {res_txt}")
        fx = (g.lon - lon_lo) / (lon_hi - lon_lo)
        fy = (g.lat - lat_lo) / (lat_hi - lat_lo)
        dx = -125 if fx > 0.62 else 16 if fx < 0.38 else (16 if k_lab % 2 == 0 else -125)
        dy = -40 if fy > 0.7 else 14 if fy < 0.3 else (14 if k_lab % 2 == 0 else -40)
        labels.append((label, g.lon, g.lat, dx, dy, txt_c, color))
        k_lab += 1
    skip = [d for d in R["dets"] if d["skipped"]]
    acc = [d for d in R["dets"] if d["accepted"]]
    if skip:
        ax.scatter([d["lon"] for d in skip], [d["lat"] for d in skip], s=8, c="orange", alpha=0.6, zorder=4)
    if acc:
        ax.scatter([d["lon"] for d in acc], [d["lat"] for d in acc], s=55, c="orange", edgecolors="k", zorder=6)
    for e in R["expls"]:
        la = [c[1] for c in e["centers"]]
        lo = [c[2] for c in e["centers"]]
        ax.plot(lo, la, "-", color="magenta", lw=0.9, zorder=5)
        ax.scatter(lo[-1], la[-1], marker="x", s=45, c="magenta", zorder=7)
    ax.plot(tr.lon.iloc[0], tr.lat.iloc[0], "g^", ms=10, zorder=8)
    ax.plot(tr.lon.iloc[-1], tr.lat.iloc[-1], "ks", ms=7, zorder=8)
    handles = [
        Line2D([], [], color="red", lw=1.5, label=r"Thermique détecté ($r_2$ à l'altitude de passage)"),
        Line2D([], [], color="royalblue", lw=1.5, ls="--", label="Thermique survolé non détecté"),
        Line2D([], [], marker="o", ls="", mfc="orange", mec="k", ms=7, label="Détection acceptée"),
        Line2D([], [], marker="o", ls="", mfc="orange", mec="orange", ms=3, label="Détection ignorée (< 100 m d'un thermique exploité)"),
        Line2D([], [], color="magenta", marker="x", label="Centres de loiter successifs / final"),
        Line2D([], [], marker="^", color="g", ls="", ms=8, label="Départ"),
        Line2D([], [], marker="s", color="k", ls="", ms=6, label="Arrêt (seq 168)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=7.5)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.ticklabel_format(useOffset=False)
    ax.set_aspect(1.0 / math.cos(math.radians(lat0)))
    ax.autoscale()
    ax.margins(0.06)
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    placed = []
    for label, x, y, dx, dy, txt_c, color in labels:
        for k in range(12):
            yo = dy + (k + 1) // 2 * 46 * (1 if k % 2 else -1) * (1 if dy > 0 else -1)
            ann = ax.annotate(label, (x, y), xytext=(dx, yo), textcoords="offset points",
                              color=txt_c, fontsize=7.2, zorder=9,
                              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.88),
                              arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=2))
            bb = ann.get_window_extent(rnd).expanded(1.03, 1.08)
            if not any(bb.overlaps(o) for o in placed):
                break
            ann.remove()
        else:
            ann = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                              color=txt_c, fontsize=7.2, zorder=9,
                              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.88),
                              arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=2))
            bb = ann.get_window_extent(rnd)
        placed.append(bb)
    nexp = len(R["expls"])
    ax.set_title(f"Mission {R['seed']} : {R['n_alive_mission']} thermiques vivants pendant le vol, "
                 f"{enc['gt'].nunique() if len(enc) else 0} survolés, {len(det_ids)} détectés, {nexp} exploitation(s)",
                 fontsize=10)
    cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Poussée (%)")
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=150)
    plt.close(fig)


def plot_detection(av, enc, w50, s, pfun, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    col = {0: "tab:blue", 1: "tab:green"}
    rng = np.random.default_rng(3)
    for regime, lab in [(0, "croisière"), (1, "plané")]:
        sub = av[av.fmu == regime]
        if not len(sub):
            continue
        y = sub.det.astype(float) + rng.uniform(-0.04, 0.04, len(sub))
        axs[0].scatter(sub.w_uav_max, y, c=col[regime], s=28, alpha=0.8, label=f"survol en {lab}",
                       edgecolors="k", linewidths=0.4)
    ww = np.linspace(0, 5.5, 200)
    axs[0].plot(ww, pfun(ww), "k-", lw=1.4, label=f"logistique, $w_{{50}}$ = {frp(w50, 2)} m/s")
    bins = [0, 1, 1.5, 2, 2.5, 3, 6]
    for a, b in zip(bins[:-1], bins[1:]):
        sub = av[(av.w_uav_max >= a) & (av.w_uav_max < b)]
        if len(sub):
            axs[0].errorbar((a + min(b, 5.5)) / 2, sub.det.mean(), xerr=(min(b, 5.5) - a) / 2, fmt="s",
                            color="crimson", ms=5, capsize=2)
            dy = -14 if sub.det.mean() > 0.85 else 8
            axs[0].annotate(f"{int(sub.det.sum())}/{len(sub)}", ((a + min(b, 5.5)) / 2, sub.det.mean()),
                            xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7, color="crimson")
    axs[0].axvline(w50, color="gray", ls=":", lw=1)
    axs[0].set_xlabel(r"$w_{uav,\max}$ : ascendance d'Allen maximale à la position de l'avion avant détection (m/s)")
    axs[0].set_ylabel("Détecté (1) / non détecté (0)")
    axs[0].set_title("(a) Probabilité de détection d'un survol")
    axs[0].legend(fontsize=7, loc="center right")
    sub = enc[candidate(enc) & (enc.fmu == 0)]
    d = sub.outcome.isin(["exploité", "détecté", "détecté, ignoré"])
    axs[1].scatter(sub.w_uav_max[~d], sub.thr_in[~d], c="royalblue", s=26, label="non détecté", edgecolors="k",
                   linewidths=0.4)
    axs[1].scatter(sub.w_uav_max[d], sub.thr_in[d], c="red", s=34, marker="D", label="détecté", edgecolors="k",
                   linewidths=0.4)
    axs[1].axhline(THR_MAX_PCT, color="k", ls="--", lw=1,
                   label=f"seuil de poussée du détecteur ({frp(THR_MAX_PCT, 2 if THR_MAX_PCT < 1 else 0)} %)")
    axs[1].set_xlabel(r"$w_{uav,\max}$ (m/s)")
    axs[1].set_ylabel("Poussée à l'entrée du survol (%)")
    axs[1].set_title("(b) Survols en croisière : poussée à l'entrée")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=150)
    plt.close(fig)


def plot_centering(it, ex, bl, reg, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ok = ex[(ex.n_iter > 0)]
    for (seed, k), g in it.groupby(["seed", "k"]):
        if not ((ok.seed == seed) & (ok.k == k)).any():
            continue
        axs[0].plot(g.iter, g.err, "-o", ms=3, alpha=0.6)
    axs[0].axhline(15, color="g", ls=":", lw=1)
    axs[0].axhline(40, color="orange", ls=":", lw=1)
    axs[0].set_xlabel("Itération de centrage (0 = point de détection)")
    axs[0].set_ylabel("Écart centre de loiter – cœur vérité terrain (m)")
    axs[0].set_title(f"(a) Convergence du centrage ({len(ok)} exploitations avec recentrage)")
    sc = axs[1].scatter(bl.w_air, bl.climb, c=bl.d, cmap="viridis", s=14, alpha=0.8)
    xx = np.linspace(0, bl.w_air.max() * 1.05, 10)
    axs[1].plot(xx, reg["a"] * xx + reg["b"], "r-", lw=1.5,
                label=f"régression : pente {frp(reg['a'], 2)}, ordonnée {frp(reg['b'], 2)} m/s, RMS {frp(reg['rms'], 2)} m/s")
    axs[1].plot(xx, xx, "k--", lw=1, label="1:1")
    axs[1].set_xlabel(r"$w_{air}$ : ascendance d'Allen à la position de l'avion (moyenne sur 5 s, m/s)")
    axs[1].set_ylabel("Montée mesurée (m/s)")
    axs[1].set_title(f"(b) Montée mesurée en phase thermique ({len(bl)} blocs de 5 s)")
    axs[1].legend(fontsize=7, loc="upper left")
    cb = fig.colorbar(sc, ax=axs[1], fraction=0.04)
    cb.set_label("Distance médiane au cœur (m)")
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=150)
    plt.close(fig)


def plot_timeline(R, path):
    from analyze_g8_final import life
    tr, gt = R["track"], R["gt"]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    cmap = {"plafond 500 m": "tab:green", "perte de 30 m": "tab:orange", "sous-vitesse PX4": "tab:red"}
    axs[0].plot(tr.t, tr.alt, "k", lw=1)
    for e in R["expls"]:
        for a in axs:
            a.axvspan(e["t0"], e["t1"], color=cmap.get(e["reason"], "gray"), alpha=0.18)
        axs[0].annotate(f"#{e['gt']}", (e["t0"], e["alt_max"] + 8), fontsize=8)
    axs[0].axhline(500, color="r", ls="--", lw=1, label="Plafond compagnon 500 m")
    axs[0].axhline(200, color="b", ls=":", lw=1, label="Fin de plané 200 m")
    axs[0].set_ylabel("Altitude (m)")
    axs[0].legend(fontsize=7, loc="lower right")
    ids = sorted({e["gt"] for e in R["expls"]})
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for j, gid in enumerate(ids):
        g = gt[gt.id == gid].iloc[0]
        w = []
        for s in tr.sim.values:
            lf = life(g, s)
            w.append(np.nan if lf is None else g.wi * lf[0])
        axs[1].plot(tr.t, w, color=colors[j % 10], lw=1.5, label=f"#{gid} ($w_i$ = {frp(g.wi, 2)} m/s)")
    axs[1].set_ylabel(r"$w_i(t)$ du thermique (m/s)")
    axs[1].legend(fontsize=7, loc="upper left", ncol=2)
    axs[2].plot(tr.t, tr.thr, "tab:orange", lw=0.8)
    axs[2].set_ylabel("Poussée (%)")
    axs[2].set_xlabel("Temps depuis le décollage (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.3, label=f"sortie : {k}") for k, c in cmap.items()]
    axs[2].legend(handles=handles, fontsize=7, loc="upper right")
    axs[0].set_title(f"Mission {R['seed']} : exploitations et cycle de vie des thermiques exploités")
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=150)
    plt.close(fig)


def tex_runs(rr):
    L = [r"\begin{tabular}{@{}r c r r r r r r r r c@{}}", r"\toprule",
         r"\textbf{Mission} & \shortstack{\textbf{Th. vivants}\\\textbf{simult. / total}} & \textbf{Survolés} & "
         r"\textbf{Détectés} & \shortstack{\textbf{Thermiques}\\\textbf{exploités}} & \textbf{500~m} & "
         r"\shortstack{\textbf{Perte}\\\textbf{30~m}} & \shortstack{\textbf{Sous-}\\\textbf{vitesse}} & "
         r"\shortstack{\textbf{Temps}\\\textbf{thermique (s)}} & \shortstack{\textbf{Entrées}\\\textbf{en plané}} & "
         r"\shortstack{\textbf{Durée}\\\textbf{analysée (s)}} \\", r"\midrule"]
    for _, r in rr.iterrows():
        L.append(f"{r.seed} & {r.n_simul} / {r.n_alive} & {r.n_crossed} & {r.n_det} & {r.n_gt_expl} & "
                 f"{r.n_ceiling} & {r.n_drop} & {r.n_latch} & {fr(r.dur_thermal, 0)} & {r.n_glide} & "
                 f"{fr(r.t_stop, 0)} \\\\")
    L += [r"\midrule",
          f"Total & -- / {rr.n_alive.sum()} & {rr.n_crossed.sum()} & {rr.n_det.sum()} & {rr.n_gt_expl.sum()} & "
          f"{rr.n_ceiling.sum()} & {rr.n_drop.sum()} & {rr.n_latch.sum()} & {fr(rr.dur_thermal.sum(), 0)} & "
          f"{rr.n_glide.sum()} & {fr(rr.t_stop.sum(), 0)} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_encounters(enc):
    L = [r"{\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
         r"\begin{longtable}{@{}r r r r r l r r r l l p{0.24\linewidth}@{}}",
         r"\caption{G8, chaque survol d'un thermique vivant avant l'arrêt de la mission. $t$~: instant "
         r"d'entrée dans le rayon $r_2$~; $d_{\min}$~: plus courte distance au cœur pendant le survol~; phase et "
         r"$w_i(t)=w_i\,s(t)$~: phase du cycle de vie et intensité instantanée du thermique (à la première détection si le thermique est détecté, "
         r"au point le plus proche sinon)~; "
         r"$w_{uav}$~: ascendance d'Allen maximale à la position de l'avion avant la détection~; gaz~: poussée "
         r"minimale avant la détection~; régime~: "
         r"phase PX4 à l'entrée du survol (Cr.~croisière, Pl.~plané)~; dernière colonne~: cause de sortie pour un thermique exploité, raison de l'absence de détection sinon.}\label{tab:g8_survols}\\",
         ]
    head = (r"\toprule \textbf{Mis.} & \textbf{ID} & $\boldsymbol{t}$ (s) & \textbf{Alt.} & $\boldsymbol{d_{\min}}$ & "
            r"\textbf{Phase} & $\boldsymbol{w_i(t)}$ & $\boldsymbol{w_{uav}}$ & \textbf{Gaz} & \textbf{Rég.} & "
            r"\textbf{Résultat} & \textbf{Raison ou cause de sortie} \\ & & & (m) & (m) & & (m/s) & (m/s) & (\%) & & & \\ \midrule")
    L += [head + r"\endfirsthead", head + r"\endhead", r"\bottomrule\endfoot"]
    prev = None
    for _, r in enc.sort_values(["seed", "t_in"]).iterrows():
        if prev is not None and prev != r.seed:
            L.append(r"\midrule")
        prev = r.seed
        reason = r.reason.replace("%", r"\%").replace("> 500", r"$>$\,500").replace("< 100", r"$<$\,100")
        L.append(f"{r.seed} & \\#{r['gt']} & {fr(r.t_in, 0)} & {fr(r.alt, 0)} & {fr(r.d_min, 0)} & "
                 f"{PHASE_FR.get(r.phase, r.phase)} & {fr(r.wi_t, 2)} & {fr(r.w_uav_max, 2)} & {fr(r.thr_min, 0)} & "
                 f"{REGIME.get(r.fmu, r.fmu)} & {OUT_FR[r.outcome]} & {reason} \\\\")
    L += [r"\end{longtable}", "}"]
    return "\n".join(L)


def tex_expl(ex):
    L = [r"{\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
         r"\begin{longtable}{@{}r r r l l r r r r r l l@{}}",
         r"\caption{G8, les 22 exploitations. Entrée et sortie~: phase du cycle de vie et intensité instantanée "
         r"$w_i(t)$ du thermique exploité~; $w_{net}$~: montée nette (gain d'altitude divisé par la durée)~; "
         r"$w_{air}$~: ascendance d'Allen moyenne aux positions de l'avion pendant le loiter~; régime d'entrée et "
         r"phase PX4 qui suit la sortie (Cr., Pl., Th.).}\label{tab:g8_expl}\\"]
    head = (r"\toprule \textbf{Mis.} & \textbf{ID} & $\boldsymbol{w_i}$ & \textbf{Entrée} & \textbf{Sortie} & "
            r"\textbf{Alt.} & \textbf{Durée} & $\boldsymbol{w_{net}}$ & $\boldsymbol{w_{air}}$ & \textbf{Rég.} & "
            r"\textbf{Cause de sortie} & \textbf{Suite} \\ & & (m/s) & phase, $w_i(t)$ & phase, $w_i(t)$ & (m) & (s) & "
            r"(m/s) & (m/s) & & & \\ \midrule")
    L += [head + r"\endfirsthead", head + r"\endhead", r"\bottomrule\endfoot"]
    prev = None
    for _, r in ex.iterrows():
        if prev is not None and prev != r.seed:
            L.append(r"\midrule")
        prev = r.seed
        ph1 = "mort" if r.ph1 == "mort" else f"{PHASE_ABBR.get(r.ph1, r.ph1)} {fr(r.w1, 2)}"
        reason = r.reason + (r" (relance de mission)" if r.forced else "")
        L.append(f"{r.seed} & \\#{r['gt']} & {fr(r.wi, 2)} & {PHASE_ABBR.get(r.ph0)} {fr(r.w0, 2)} & {ph1} & "
                 f"{fr(r.alt_in, 0)}$\\to${fr(r.alt_out, 0)} & {fr(r.dur, 0)} & {fr(r.w_net, 2)} & {fr(r.w_air, 2)} & "
                 f"{REGIME.get(r.fmu_entry, r.fmu_entry)} & {reason} & {REGIME.get(r.fmu_after, '--')} \\\\")
    L += [r"\end{longtable}", "}"]
    return "\n".join(L)


def quality(r):
    if r.reason == "sous-vitesse PX4":
        return "Interrompue"
    if r.n_iter == 0:
        return "Sans recentrage"
    d = r.d_final
    return "Excellente" if d <= 15 else "Bonne" if d <= 30 else "Acceptable" if d <= 40 else "Faible"


def tex_centering(ex):
    L = [r"{\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{longtable}{@{}r r c c r r r l@{}}",
         r"\caption{G8, cœur vérité terrain et dernier centre de loiter commandé par l'UAV (22 exploitations). "
         r"Entrée~: écart du point de détection au cœur~; final~: écart du dernier centre commandé.}"
         r"\label{tab:g8_centrage}\\"]
    head = (r"\toprule \textbf{Mis.} & \textbf{ID} & \textbf{Cœur vérité terrain} & \textbf{Centre de loiter UAV} & "
            r"\shortstack{\textbf{Écart}\\\textbf{entrée (m)}} & \shortstack{\textbf{Écart}\\\textbf{final (m)}} & "
            r"\textbf{Itér.} & \textbf{Qualité} \\ \midrule")
    L += [head + r"\endfirsthead", head + r"\endhead", r"\bottomrule\endfoot"]
    prev = None
    for _, r in ex.iterrows():
        if prev is not None and prev != r.seed:
            L.append(r"\midrule")
        prev = r.seed
        L.append(f"{r.seed} & \\#{r['gt']} & ({r.lat_gt:.6f}, {r.lon_gt:.6f}) & ({r.lat_final:.6f}, {r.lon_final:.6f}) & "
                 f"{fr(r.d_entry)} & {fr(r.d_final)} & {r.n_iter} & {quality(r)} \\\\")
    L += [r"\end{longtable}", "}"]
    return "\n".join(L)


def tex_safety(se, res):
    L = [r"\begin{tabular}{@{}r r l r r r r l@{}}", r"\toprule",
         r"\textbf{Mission} & \textbf{$t$ ULog (s)} & \textbf{Phase quittée} & \shortstack{\textbf{Durée dans}\\"
         r"\textbf{la phase (s)}} & \textbf{Alt. (m)} & $\boldsymbol{V_{\mathrm{guard}}}$ (m/s) & "
         r"$\boldsymbol{V_{\min}}$ (m/s) & \textbf{Cause} \\", r"\midrule"]
    by = {R["seed"]: R for R in res}
    for _, s in se.iterrows():
        tr = by[s.seed]["track"]
        alt = float(np.interp(s.t, tr.sim.values, tr.alt.values))
        L.append(f"{int(s.seed)} & {fr(s.t, 1)} & {FMU_FR[s.prev_phase]} & {fr(s.t_in_phase, 1)} & {fr(alt, 0)} & "
                 f"{fr(s.guard, 2)} & {fr(s.eas_min, 2)} & {'sous-vitesse' if s.cause == 1 else s.cause} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    res = load_all()
    by = {R["seed"]: R for R in res}
    enc, ex, it, se, rr, bl = frames(res)
    ex["quality"] = ex.apply(quality, axis=1)
    for name, df in [("encounters", enc), ("exploitations", ex), ("centering_iterations", it),
                     ("safety_exits", se), ("runs", rr), ("climb_blocks", bl)]:
        df.to_csv(os.path.join(OUT, f"g8_{name}.csv"), index=False)

    av = available(enc)
    w50, s, pfun = logistic_fit(av.w_uav_max, av.det.astype(float))
    w90 = w50 + s * math.log(9)
    w10 = w50 - s * math.log(9)
    a, b = np.polyfit(bl.w_air, bl.climb, 1)
    rms = float(np.sqrt(np.mean((bl.climb - (a * bl.w_air + b)) ** 2)))
    reg = dict(a=float(a), b=float(b), rms=rms, n=len(bl), r=float(np.corrcoef(bl.w_air, bl.climb)[0, 1]),
               bias=float(np.mean(bl.climb - bl.w_air)))

    cen = ex[(ex.n_iter > 0)]
    summ = dict(
        n_runs=len(rr), n_alive=int(rr.n_alive.sum()), n_simul=rr.n_simul.tolist(),
        n_enc=len(enc), n_crossed=int(rr.n_crossed.sum()), n_det=int(rr.n_det.sum()),
        n_expl=len(ex), n_gt_expl=int(rr.n_gt_expl.sum()),
        reasons=ex.reason.value_counts().to_dict(), outcomes=enc.outcome.value_counts().to_dict(),
        miss_reasons=enc[enc.outcome == "non détecté"].reason.value_counts().to_dict(),
        enc_phase=enc.phase.value_counts().to_dict(),
        av_n=len(av), av_det=int(av.det.sum()), w50=w50, s=s, w10=w10, w90=w90,
        av_det_w=miqr(av[av.det].w_uav_max), av_miss_w=miqr(av[~av.det].w_uav_max),
        av_det_wi=miqr(av[av.det].wi_t), av_miss_wi=miqr(av[~av.det].wi_t),
        min_w_detected=float(av[av.det].w_uav_max.min()), max_w_missed=float(av[~av.det].w_uav_max.max()),
        thr_zero_w=miqr(enc[(enc.fmu == 0) & (enc.thr_min < THR_MAX_PCT)].w_uav_max),
        thr_on_w=miqr(enc[(enc.fmu == 0) & (enc.thr_min >= THR_MAX_PCT)].w_uav_max),
        det_dist=miqr([d["d_gt"] for R in res for d in R["dets"] if d["accepted"]]),
        false_det=int(rr.false_det.sum()), n_det_events=int(rr.n_det_events.sum()), n_skip=int(rr.n_skip.sum()),
        d_entry=miqr(cen.d_entry), d_final=miqr(cen.d_final), d_min=miqr(cen.d_min), n_iter=miqr(cen.n_iter),
        quality=ex.quality.value_counts().to_dict(),
        ceil=dict(dur=miqr(ex[ex.reason == "plafond 500 m"].dur), w_net=miqr(ex[ex.reason == "plafond 500 m"].w_net),
                  w_air=miqr(ex[ex.reason == "plafond 500 m"].w_air), alt_in=miqr(ex[ex.reason == "plafond 500 m"].alt_in)),
        drop=dict(w0=miqr(ex[ex.reason == "perte de 30 m"].w0), w1=miqr(ex[ex.reason == "perte de 30 m"].w1),
                  dur=miqr(ex[ex.reason == "perte de 30 m"].dur)),
        reg=reg, dur_thermal=miqr(rr.dur_thermal), dur_thermal_tot=float(rr.dur_thermal.sum()),
        n_se=len(se), se=se.to_dict("records"),
        n_glide=int(rr.n_glide.sum()), n_thermal=int(rr.n_thermal.sum()),
        eas_glide=miqr(rr.eas_glide_med), guard_glide=miqr(rr.guard_glide_med),
        eas_therm=miqr(rr.eas_therm_med), guard_therm=miqr(rr.guard_therm_med),
        nav_leave=int(rr.nav_leave.sum()), seq_regress=int(rr.seq_regress.sum()), alt_max=float(rr.alt_max.max()),
        wi_expl_entry=miqr(ex.w0), wi_expl_phase=ex.ph0.value_counts().to_dict(),
    )
    json.dump(summ, open(os.path.join(OUT, "g8_summary.json"), "w"), indent=1, default=str)

    for seed in [int(x) for x in os.environ.get("G8_MAP_SEEDS", "804,805,806,810").split(",")]:
        plot_map(by[seed], os.path.join(FIG, f"g8_map_seed{seed}"))
    plot_detection(av, enc, w50, s, pfun, os.path.join(FIG, "g8_detection"))
    plot_centering(it, ex, bl, reg, os.path.join(FIG, "g8_centering"))
    plot_timeline(by[int(os.environ.get("G8_TIMELINE_SEED", "806"))],
                  os.path.join(FIG, f"g8_timeline_seed{os.environ.get('G8_TIMELINE_SEED', '806')}"))

    for name, txt in [("runs", tex_runs(rr)), ("survols", tex_encounters(enc)), ("expl", tex_expl(ex)),
                      ("centrage", tex_centering(ex)), ("safety", tex_safety(se, res))]:
        open(os.path.join(OUT, f"g8_tab_{name}.tex"), "w").write("% generated by report_g8_final.py\n" + txt + "\n")

    print(json.dumps(summ, indent=1, default=str))
    print(rr.to_string())
    print(av[["seed", "gt", "t_in", "phase", "wi_t", "w_uav_max", "d_min", "thr_min", "fmu", "det", "reason"]]
          .sort_values("w_uav_max").round(2).to_string())


if __name__ == "__main__":
    main()
