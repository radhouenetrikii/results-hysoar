#!/usr/bin/env python3
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "G2"))
from allen_model import thermal_w

EXP = os.path.join(ROOT, "experiments", "G8")
RUNS = os.path.join(EXP, "runs")
OUT = os.path.join(EXP, "result")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

R_EARTH = 6371000.0
GEN_RADIUS_M = 70.0
ASSOC_MAX_M = 150.0
TARGET_ALT = 500.0

RE_TS = re.compile(r"^\[(?:INFO|WARN|ERROR)\] \[([\d.]+)\]")
RE_START = re.compile(r"Thermal START at t=([\d.]+)s, lat=([\d.]+), lon=([\d.]+), alt=([\d.]+)")
RE_CORE = re.compile(r"Thermal CORE .*climb=([-\d.]+)m/s, v_energy=([-\d.]+)m/s, throttle=([\d.]+)%")
RE_EXPL = re.compile(r"STARTING THERMAL EXPLOITATION at core lat=([\d.]+), lon=([\d.]+), alt=([\d.]+)m")
RE_SKIP = re.compile(r"SKIPPING THERMAL - Already exploited (\d+) m away")
RE_CIRC = re.compile(r"Circle analysis: max=([-\d.]+), avg=([-\d.]+) m/s, distribution: (\w+)")
RE_ITER = re.compile(r"Iter (\d+): max climb=([-\d.]+) m/s.*shift center by ([\d.]+) m.* to ([\d.]+),([\d.]+)")
RE_BACK = re.compile(r"AVERAGE DROPPED: .* One step back to ([\d.]+),([\d.]+)")
RE_FOUND = re.compile(r"Center found")
RE_TARGET = re.compile(r"TARGET ALTITUDE REACHED: ([\d.]+)m")
RE_LATCH = re.compile(r"FMU soaring latch \(underspeed\)")
RE_STILL = re.compile(r"THERMAL EXPLOITATION STILL ACTIVE: Gained ([\d.]+)m")


def dist_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = (lon2 - lon1) * np.cos(0.5 * (lat1 + lat2))
    y = lat2 - lat1
    return R_EARTH * np.hypot(x, y)


def r2_allen(z, zi=1250.0):
    zzi = np.clip(np.asarray(z, float) / zi, 1e-6, 1.0)
    return np.maximum(10.0, 0.102 * zzi ** (1 / 3) * (1 - 0.25 * zzi) * zi)


def w_core(z, zi, wi):
    return thermal_w(0.0, 0.0, float(z), 0.0, 0.0, zi, wi, 1.0, 1e9, False)[0]


def w_at(dist, z, zi, wi):
    return thermal_w(float(dist), 0.0, float(z), 0.0, 0.0, zi, wi, 1.0, 1e9, False)[0]


def last_block(path):
    lines = open(path, errors="replace").read().splitlines()
    idx = max(i for i, l in enumerate(lines) if l.startswith("--- start"))
    return lines[idx:]


def parse_log(path):
    lines = last_block(path)
    offs = []
    dets, expls, latches, still = [], [], [], []
    cur = None
    pending = None
    for l in lines:
        m = RE_TS.match(l)
        ts = float(m.group(1)) if m else None
        if (g := RE_START.search(l)):
            t, la, lo, al = map(float, g.groups())
            offs.append(ts - t)
            pending = dict(t=t, lat=la, lon=lo, alt=al, accepted=False, skip_m=None,
                           climb=float("nan"), ve=float("nan"), thr=float("nan"))
            dets.append(pending)
            continue
        if (g := RE_CORE.search(l)) and pending is not None:
            pending["climb"], pending["ve"], pending["thr"] = map(float, g.groups())
            continue
        if (g := RE_SKIP.search(l)) and pending is not None:
            pending["skip_m"] = float(g.group(1))
            pending = None
            continue
        if (g := RE_EXPL.search(l)):
            la, lo, al = map(float, g.groups())
            det = pending
            if pending is not None:
                pending["accepted"] = True
            pending = None
            cur = dict(ts0=ts, lat0=la, lon0=lo, alt0=al, centers=[(ts, la, lo, "entry")], det=det,
                       circles=[], found=False, ts1=None, alt1=None, reason=None)
            expls.append(cur)
            continue
        if cur is not None and cur["ts1"] is None:
            if (g := RE_CIRC.search(l)):
                cur["circles"].append((ts, float(g.group(1)), float(g.group(2)), g.group(3)))
            elif (g := RE_ITER.search(l)):
                cur["centers"].append((ts, float(g.group(4)), float(g.group(5)), "iter"))
            elif (g := RE_BACK.search(l)):
                cur["centers"].append((ts, float(g.group(1)), float(g.group(2)), "back"))
            elif RE_FOUND.search(l):
                cur["found"] = True
            elif (g := RE_TARGET.search(l)):
                cur["ts1"], cur["alt1"], cur["reason"] = ts, float(g.group(1)), "plafond 500 m"
        if RE_LATCH.search(l):
            latches.append(ts)
        if (g := RE_STILL.search(l)):
            still.append((ts, float(g.group(1))))
    off = float(np.median(offs)) if offs else 0.0
    for e in expls:
        e["t0"] = e["ts0"] - off
        e["t1"] = (e["ts1"] - off) if e["ts1"] else None
        e["centers"] = [(ts - off, la, lo, k) for ts, la, lo, k in e["centers"]]
        e["circles"] = [(ts - off, mx, av, ds) for ts, mx, av, ds in e["circles"]]
    return dets, expls, [ts - off for ts in latches], [(ts - off, g) for ts, g in still]


def load_track(run):
    tel = pd.read_csv(os.path.join(run, "telemetry_log_detection.csv"))
    tel.columns = ["t", "alt", "climb", "venergy", "thr", "aspd"]
    paths = sorted(glob.glob(os.path.join(run, "uav_path_3d_*.csv")), key=os.path.getmtime)
    p = pd.read_csv(paths[-1])
    n = min(len(tel), len(p))
    tr = tel.iloc[:n].copy()
    tr["lat"] = p["lat"].values[:n]
    tr["lon"] = p["lon"].values[:n]
    return tr


def parse_ulog(run):
    from pyulog import ULog
    u = ULog(os.path.realpath(os.path.join(run, "flight.ulg")),
             ["autosoaring_status", "autosoaring_control", "navigator_mission_item",
              "vehicle_status", "vehicle_local_position"], disable_str_exceptions=True)
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    t0 = u.start_timestamp
    st, ctl = d["autosoaring_status"], d["autosoaring_control"]
    ts = (st["timestamp"] - t0) / 1e6
    ph = st["fmu_soaring_phase"].astype(int)
    dur = {k: 0.0 for k in range(6)}
    for i in range(len(ph) - 1):
        dur[ph[i]] += ts[i + 1] - ts[i]
    entries = {k: int(np.sum((ph[1:] == k) & (ph[:-1] != k))) for k in range(6)}
    lp = d["vehicle_local_position"]
    alt = -lp["z"]
    tl = (lp["timestamp"] - t0) / 1e6
    alt_st = np.interp(ts, tl, alt)
    se_idx = np.flatnonzero(st["source"] == 3)
    exits = []
    for i in se_idx:
        w = (ts >= ts[i] - 3) & (ts <= ts[i] + 0.5)
        prev = int(ph[max(0, i - 1)])
        j = i - 1
        while j > 0 and ph[j] == prev:
            j -= 1
        exits.append(dict(t=float(ts[i]), cause=int(st["soaring_exit_cause"][i]),
                          guard=float(st["guard_eas_m_s"][i]),
                          eas=float(st["measured_eas_m_s"][i]),
                          eas_min=float(np.min(st["measured_eas_m_s"][w])),
                          prev_phase=prev, t_in_phase=float(ts[i] - ts[j + 1]),
                          alt=float(alt_st[i])))
    episodes = []
    ent = [i for i in range(1, len(ph)) if ph[i] == 3 and ph[i - 1] != 3]
    for i in ent:
        j = i
        while j < len(ph) and ph[j] == 3:
            j += 1
        nxt = int(ph[j]) if j < len(ph) else -1
        after = -1
        if nxt == 1:
            k = j
            while k < len(ph) and ph[k] == 1:
                k += 1
            after = int(ph[k]) if k < len(ph) else -1
        episodes.append(dict(t_in=float(ts[i]), t_out=float(ts[min(j, len(ts) - 1)]), nxt=nxt, after=after,
                             alt_out=float(alt_st[min(j, len(ts) - 1)])))
    soaring = (ph == 1) | (ph == 3)
    alt_min_soaring = float(alt_st[soaring].min()) if soaring.any() else float("nan")
    glide = ph == 1
    therm = ph == 3
    eas = st["measured_eas_m_s"]
    guard = st["guard_eas_m_s"]
    tctl = (ctl["timestamp"] - t0) / 1e6
    mode = ctl["soaring_mode"].astype(int)
    rad = ctl["loiter_radius_m"][mode == 3]
    nav = d["navigator_mission_item"]
    seq = nav["sequence_current"].astype(int)
    vs = d["vehicle_status"]
    tvs = (vs["timestamp"] - t0) / 1e6
    nst = vs["nav_state"].astype(int)
    arm = vs["arming_state"].astype(int) == 2
    after = np.flatnonzero(arm & (nst == 3))
    nav_leave = 0
    if len(after):
        k0 = after[0]
        seg = nst[k0:]
        nav_leave = int(np.sum((seg[1:] != 3) & (seg[:-1] == 3)))
    reach = np.flatnonzero(alt > 250)
    alt_min_after = float(alt[reach[0]:].min()) if len(reach) else float("nan")
    return dict(
        alt_min_soaring=alt_min_soaring, alt_max_soaring=float(alt_st[soaring].max()) if soaring.any() else float("nan"),
        dur_cruise=dur[0], dur_glide=dur[1], dur_thermal=dur[3], dur_prep=dur[4], dur_recov=dur[5],
        n_glide=entries[1], n_thermal=entries[3], n_recov=entries[5],
        safety_exits=exits, episodes=episodes,
        eas_glide_med=float(np.median(eas[glide])) if glide.any() else float("nan"),
        eas_glide_min=float(np.min(eas[glide])) if glide.any() else float("nan"),
        guard_glide_med=float(np.median(guard[glide])) if glide.any() else float("nan"),
        eas_therm_med=float(np.median(eas[therm])) if therm.any() else float("nan"),
        eas_therm_min=float(np.min(eas[therm])) if therm.any() else float("nan"),
        guard_therm_med=float(np.median(guard[therm])) if therm.any() else float("nan"),
        rad_min=float(rad.min()) if len(rad) else float("nan"),
        rad_max=float(rad.max()) if len(rad) else float("nan"),
        bank_max=float(np.max(np.abs(ctl["bank_angle_cmd"][mode == 3]))) if np.any(mode == 3) else float("nan"),
        seq_last=int(seq[-1]), seq_regress=bool(np.any(np.diff(seq) < 0)),
        nav_leave_mission=nav_leave,
        alt_max_local=float(alt.max()), alt_min_after_climb=alt_min_after,
        t_ulog_end=float(tl[-1]),
    )


def analyse_run(run):
    name = os.path.basename(run)
    seed = int(re.search(r"SEED_(\d+)", name).group(1))
    gt = pd.read_csv(os.path.join(run, "thermals.csv"))
    dets, expls, latches, still = parse_log(os.path.join(run, "thermal_detection.log"))
    tr = load_track(run)
    air = tr[tr.alt > 50]

    def nearest_gt(la, lo):
        d = dist_m(la, lo, gt.lat.values, gt.lon.values)
        k = int(np.argmin(d))
        return int(gt.id.iloc[k]), float(d[k])

    for d in dets:
        d["gt"], d["d_gt"] = nearest_gt(d["lat"], d["lon"])
    for e in expls:
        e["gt"], e["d_entry"] = nearest_gt(e["lat0"], e["lon0"])
        g = gt[gt.id == e["gt"]].iloc[0]
        e["center_err"] = [(t, float(dist_m(la, lo, g.lat, g.lon)), k) for t, la, lo, k in e["centers"]]
        e["d_final"] = e["center_err"][-1][1]
        e["d_min"] = min(c[1] for c in e["center_err"])
        e["n_iter"] = sum(1 for c in e["centers"] if c[3] != "entry")
        seg = tr[(tr.t >= e["t0"]) & (tr.t <= (e["t1"] if e["t1"] else e["t0"]))]
        dt = (seg.t.iloc[-1] - seg.t.iloc[0]) if len(seg) > 1 else float("nan")
        e["dur"] = dt
        e["alt_in"] = float(seg.alt.iloc[0]) if len(seg) else e["alt0"]
        e["alt_out"] = float(seg.alt.iloc[-1]) if len(seg) else float("nan")
        e["w_uav"] = (e["alt_out"] - e["alt_in"]) / dt if dt and dt > 5 else float("nan")
        zmid = 0.5 * (e["alt_in"] + e["alt_out"])
        e["w_core"] = w_core(zmid, float(g.zi), float(g.wi))
        if len(seg):
            dd = dist_m(seg.lat.values, seg.lon.values, g.lat, g.lon)
            e["w_air"] = float(np.mean([w_at(a, z, float(g.zi), float(g.wi)) for a, z in zip(dd, seg.alt.values)]))
            e["d_uav_med"] = float(np.median(dd))
        else:
            e["w_air"] = e["d_uav_med"] = float("nan")
        e["circ_avg_last"] = e["circles"][-1][2] if e["circles"] else float("nan")
        e["thr_med"] = float(seg.thr.median()) if len(seg) else float("nan")

    rows = []
    for _, g in gt.iterrows():
        dd = dist_m(air.lat.values, air.lon.values, g.lat, g.lon)
        r2 = r2_allen(air.alt.values, g.zi)
        inside = dd <= r2
        crossed = bool(inside.any())
        k = int(np.argmin(dd))
        gid = int(g.id)
        gdets = [d for d in dets if d["gt"] == gid and d["d_gt"] <= ASSOC_MAX_M]
        gexp = [e for e in expls if e["gt"] == gid]
        t_in = float(air.t.values[inside][0]) if crossed else float("nan")
        passes = 0
        if crossed:
            ins = inside.astype(int)
            passes = int(np.sum(np.diff(np.r_[0, ins]) == 1))
        reason_miss = ""
        if crossed and not gdets:
            sel = air[inside]
            busy = any(e["t0"] <= t <= (e["t1"] or e["t0"]) for t in sel.t.values for e in expls)
            above = bool((sel.alt > TARGET_ALT).all())
            thr_on = bool((sel.thr > 0.65).all())
            reason_miss = ("exploitation en cours" if busy else
                           "au-dessus de 500 m" if above else
                           "gaz actifs (> 0,65 %)" if thr_on else "seuils non atteints")
        rows.append(dict(seed=seed, gt=gid, lat=g.lat, lon=g.lon, crossed=crossed, passes=passes,
                         d_min=float(dd[k]), alt_at_dmin=float(air.alt.values[k]), t_first_in=t_in,
                         detected=bool(gdets), n_det_samples=len(gdets),
                         n_skip=sum(1 for d in gdets if d["skip_m"] is not None),
                         n_expl=len(gexp), miss_reason=reason_miss,
                         d_det_min=min((d["d_gt"] for d in gdets), default=float("nan"))))
    ul = parse_ulog(run)
    met = pd.read_csv(os.path.join(run, "metrics.csv")).iloc[-1].to_dict() if os.path.exists(
        os.path.join(run, "metrics.csv")) else {}
    return dict(seed=seed, name=name, gt=gt, dets=dets, expls=expls, latches=latches, still=still,
                track=tr, thermals=pd.DataFrame(rows), ulog=ul, metrics=met)


def quality(d, n_iter=1, ended=True, dur=100.0):
    if not ended:
        return "Interrompue"
    if n_iter == 0 and dur < 20 and d > 15:
        return "Non évaluable"
    if d <= 15:
        return "Excellente"
    if d <= 30:
        return "Bonne"
    if d <= 50:
        return "Acceptable"
    return "Faible"


def plot_map(ax, R, title=True, legend=True, cbar=True, fig=None):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    tr, gt = R["track"], R["gt"]
    pts = np.c_[tr.lon.values, tr.lat.values]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="jet", norm=plt.Normalize(0, 70), linewidths=1.3)
    lc.set_array(np.clip(tr.thr.values[:-1], 0, 70))
    ax.add_collection(lc)
    lat0 = gt.lat.mean()
    th = np.linspace(0, 2 * np.pi, 120)
    for _, g in gt.iterrows():
        dlat = np.degrees(GEN_RADIUS_M * np.sin(th) / R_EARTH)
        dlon = np.degrees(GEN_RADIUS_M * np.cos(th) / (R_EARTH * math.cos(math.radians(lat0))))
        ax.plot(g.lon + dlon, g.lat + dlat, "r--", lw=1.4)
        ax.plot(g.lon, g.lat, "r+", ms=7, mew=1.4)
        ax.annotate(f"#{int(g.id)}", (g.lon, g.lat), xytext=(14, 14), textcoords="offset points",
                    color="darkred", fontsize=9, weight="bold", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    acc = [d for d in R["dets"] if d["accepted"]]
    rej = [d for d in R["dets"] if not d["accepted"]]
    if rej:
        ax.scatter([d["lon"] for d in rej], [d["lat"] for d in rej], s=6, c="orange", alpha=0.5,
                   zorder=4, label="Détection ignorée (déjà exploité)")
    if acc:
        ax.scatter([d["lon"] for d in acc], [d["lat"] for d in acc], s=55, c="orange",
                   edgecolors="k", zorder=6, label="Détection → exploitation")
    for e in R["expls"]:
        la = [c[1] for c in e["centers"]]
        lo = [c[2] for c in e["centers"]]
        ax.plot(lo, la, "-", color="magenta", lw=0.8, zorder=5)
        ax.scatter(lo[-1], la[-1], marker="x", s=45, c="magenta", zorder=7)
    ax.scatter([], [], marker="x", c="magenta", label="Centre de loiter final")
    ax.plot(tr.lon.iloc[0], tr.lat.iloc[0], "g^", ms=10, zorder=8, label="Départ")
    ax.plot(tr.lon.iloc[-1], tr.lat.iloc[-1], "ks", ms=7, zorder=8,
            label=f"Arrêt seq 171 ({tr.alt.iloc[-1]:.0f} m)")
    ax.plot([], [], "r--", label=f"Thermique généré (R = {GEN_RADIUS_M:.0f} m)")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.ticklabel_format(useOffset=False)
    ax.set_aspect(1.0 / math.cos(math.radians(lat0)))
    ax.grid(alpha=0.3)
    ax.autoscale()
    if title:
        ax.set_title(f"Graine {R['seed']} — {len(gt)} thermiques, {len(R['expls'])} exploitations, "
                     f"{len(R['ulog']['safety_exits'])} sortie(s) de sécurité", fontsize=10)
    txt = []
    for e in R["expls"]:
        if e["t1"]:
            txt.append(f"#{e['gt']}: in {e['t0']:.0f} s, out {e['t1']:.0f} s ({e['alt_in']:.0f}→{e['alt_out']:.0f} m)")
        else:
            txt.append(f"#{e['gt']}: in {e['t0']:.0f} s, sortie de sécurité ({e['alt0']:.0f} m)")
    if txt:
        ax.text(0.01, 0.01, "\n".join(txt), transform=ax.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8, framealpha=0.9)
    if cbar and fig is not None:
        cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("Throttle (%)")
    return lc


PHASE_FR = {0: "Croisière", 1: "Plané", 3: "Thermique", 4: "Préparation", 5: "Récupération", -1: "fin"}


def fr(x, nd=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}".replace(".", "{,}")


def outcome(e):
    ep = e.get("ep")
    if ep is None:
        return "?", "?"
    if ep["nxt"] == 5:
        return "Th.\\,$\\to$\\,Réc.", "Interrompu"
    if ep["nxt"] == 1:
        if ep["after"] == 5:
            return "Th.\\,$\\to$\\,Pl.\\,$\\to$\\,Réc.", "Exploité"
        if ep["after"] in (3, 4):
            return "Th.\\,$\\to$\\,Pl.\\,$\\to$\\,Th.", "Exploité"
        return "Th.\\,$\\to$\\,Pl.\\,$\\to$\\,Cr.", "Exploité"
    if ep["nxt"] in (3, 4):
        return "Th.\\,$\\to$\\,Th.", "Exploité"
    return "Th.\\,$\\to$\\,Cr.", "Exploité"


def decision(e):
    d = e.get("det") or {}
    det = (f"montée {fr(d.get('climb'), 2)}, $V_e$ {fr(d.get('ve'), 2)}~m/s, gaz {fr(d.get('thr'), 0)}\\,\\%"
           if d else "détection")
    ep = e.get("ep") or {}
    if ep.get("nxt") == 5:
        return (f"{det}~; sous-vitesse après {fr(ep['t_out'] - ep['t_in'], 1)}~s "
                "en virage (garde 10,1~m/s), thermique marqué exploité")
    tail = "plafond compagnon 500~m"
    if ep.get("nxt") == 1 and ep.get("after") == 5:
        tail += "~; HOLD forcé en plané, sous-vitesse"
    elif ep.get("nxt") == 1 and ep.get("after") in (3, 4):
        tail += "~; plané puis nouveau thermique"
    elif ep.get("nxt") == 1:
        tail += "~; plané jusqu'à 200~m ou fin de liste"
    else:
        tail += "~; plané annulé (fin de liste), croisière"
    if e["n_iter"] == 0 and e["dur"] == e["dur"] and e["dur"] < 20:
        tail = f"entrée à {fr(e['alt_in'], 0)}~m, " + tail
    return f"{det}~; {tail}"


def write_tex(res, th, ex, se, rr):
    L = []
    L.append("% generated by analyze_g8_report.py")
    L.append(r"\begin{longtable}{@{}r r r l l l r r p{0.30\linewidth}@{}}")
    L.append(r"\caption{G8, devenir de chaque thermique généré (52 thermiques, 10 sessions). "
             r"$d_{\min}$~: plus courte distance horizontale entre la trajectoire et le cœur. "
             r"Détection~: écart minimal détection--cœur. $w_{uav}$~: montée nette pendant le loiter~; "
             r"$w_{core}$~: Allen au cœur à l'altitude moyenne du loiter (à l'altitude de passage pour un thermique non détecté). "
             r"Phases~: Th.~thermique, Pl.~plané, Réc.~récupération, Cr.~croisière.}\label{tab:g8_thermals}\\")
    head = (r"\toprule \textbf{Session} & \textbf{ID} & $\boldsymbol{d_{\min}}$ (m) & \textbf{Détection} & "
            r"\textbf{Phase PX4} & \textbf{Statut} & $\boldsymbol{w_{uav}}$ & $\boldsymbol{w_{core}}$ & "
            r"\textbf{Raison de décision} \\ & & & & & & (m/s) & (m/s) & \\ \midrule")
    L.append(head + r"\endfirsthead")
    L.append(head + r"\endhead")
    L.append(r"\bottomrule\endfoot")
    for R in res:
        tt = R["thermals"]
        for _, g in tt.iterrows():
            gid = int(g["gt"])
            es = [e for e in R["expls"] if e["gt"] == gid]
            det = f"oui ({fr(g.d_det_min, 0)}~m)" if g.detected else "non"
            if es:
                for j, e in enumerate(es):
                    det = f"oui ({fr(e['d_entry'], 0)}~m)"
                    ph, stt = outcome(e)
                    if j > 0:
                        stt = "Ré-exploité"
                    wu = e["w_uav"] if stt != "Interrompu" else float("nan")
                    wc = e["w_core"] if stt != "Interrompu" else w_core(e["alt_in"], 1250.0, 5.0)
                    L.append(f"{R['seed']} & \\#{gid} & {fr(g.d_min, 0)} & {det} & {ph} & {stt} & "
                             f"{fr(wu, 2)} & {fr(wc, 2)} & {decision(e)} \\\\")
            elif g.crossed:
                rsn = {"seuils non atteints": "passage en bordure, critères de détection non réunis",
                       "gaz actifs (> 0,65 %)": "passage en bordure avec gaz actifs ($>0{,}65$\\,\\%)",
                       "exploitation en cours": "détecteur inhibé (exploitation en cours)",
                       "au-dessus de 500 m": "détecteur inhibé au-dessus de 500~m"}.get(g.miss_reason, g.miss_reason)
                L.append(f"{R['seed']} & \\#{gid} & {fr(g.d_min, 0)} & {det} & Cr. & Non détecté & -- & "
                         f"{fr(w_core(g.alt_at_dmin, 1250.0, 5.0), 2)} & {rsn} à {fr(g.alt_at_dmin, 0)}~m \\\\")
            else:
                L.append(f"{R['seed']} & \\#{gid} & {fr(g.d_min, 0)} & {det} & -- & Non survolé & -- & -- & "
                         f"hors trajectoire ($d_{{\\min}}>r_2$) \\\\")
        L.append(r"\midrule")
    L[-1] = ""
    L.append(r"\end{longtable}")
    open(os.path.join(OUT, "g8_tab_thermals.tex"), "w").write("\n".join(L) + "\n")

    L = ["% generated by analyze_g8_report.py",
         r"\begin{longtable}{@{}r r c c r r r l@{}}",
         r"\caption{G8, centre du thermique généré et centre de loiter estimé par l'UAV "
         r"(38 exploitations). Entrée~: écart du premier centre (point de détection)~; "
         r"final~: écart du dernier centre commandé avant la sortie.}\label{tab:g8_centrage}\\"]
    head = (r"\toprule \textbf{Session} & \textbf{ID} & \textbf{Cœur vérité terrain} & "
            r"\textbf{Centre de loiter UAV} & \shortstack{\textbf{Écart}\\\textbf{entrée (m)}} & "
            r"\shortstack{\textbf{Écart de}\\\textbf{suivi (m)}} & \textbf{Itér.} & \textbf{Qualité} \\ \midrule")
    L += [head + r"\endfirsthead", head + r"\endhead", r"\bottomrule\endfoot"]
    prev = None
    for R in res:
        gt = R["gt"].set_index("id")
        for e in R["expls"]:
            row = ex[(ex.seed == R["seed"]) & (ex.t_in == e["t0"])].iloc[0]
            g = gt.loc[e["gt"]]
            if prev is not None and prev != R["seed"]:
                L.append(r"\midrule")
            prev = R["seed"]
            L.append(f"{R['seed']} & \\#{e['gt']} & ({g.lat:.6f}, {g.lon:.6f}) & "
                     f"({row.lat_final:.6f}, {row.lon_final:.6f}) & {fr(e['d_entry'])} & {fr(e['d_final'])} & "
                     f"{e['n_iter']} & {row.quality} \\\\")
    L.append(r"\end{longtable}")
    open(os.path.join(OUT, "g8_tab_centrage.tex"), "w").write("\n".join(L) + "\n")

    L = ["% generated by analyze_g8_report.py", r"\begin{tabular}{@{}r r r r r r c c r c@{}}", r"\toprule",
         r"\textbf{Session} & \textbf{Th.} & \textbf{Survolés} & \textbf{Détectés} & \textbf{Exploit.} & "
         r"\textbf{500~m} & \shortstack{\textbf{Sorties}\\\textbf{Th./Plané}} & \shortstack{\textbf{Temps}\\\textbf{thermique (s)}} & "
         r"\textbf{Seq final} & \textbf{Recul seq} \\", r"\midrule"]
    for R in res:
        r = rr[rr.seed == R["seed"]].iloc[0]
        sx = R["ulog"]["safety_exits"]
        nth = sum(1 for s in sx if s["prev_phase"] == 3)
        ngl = sum(1 for s in sx if s["prev_phase"] == 1)
        L.append(f"{R['seed']} & {r.n_gt} & {r.n_crossed} & {r.n_det} & {r.n_expl} & {r.n_target} & "
                 f"{nth}/{ngl} & {fr(r.dur_thermal, 0)} & {r.seq_last} & {'oui' if r.seq_regress else 'non'} \\\\")
    sx_all = [s for R in res for s in R["ulog"]["safety_exits"]]
    L += [r"\midrule",
          f"Total & {int(rr.n_gt.sum())} & {int(rr.n_crossed.sum())} & {int(rr.n_det.sum())} & "
          f"{int(rr.n_expl.sum())} & {int(rr.n_target.sum())} & "
          f"{sum(1 for s in sx_all if s['prev_phase'] == 3)}/{sum(1 for s in sx_all if s['prev_phase'] == 1)} & "
          f"{fr(rr.dur_thermal.sum(), 0)} & 10/10 $\\geq$171 & 0 \\\\",
          r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "g8_tab_runs.tex"), "w").write("\n".join(L) + "\n")

    L = ["% generated by analyze_g8_report.py", r"\begin{tabular}{@{}r r l r r r r l@{}}", r"\toprule",
         r"\textbf{Session} & \textbf{$t$ ULog (s)} & \textbf{Phase quittée} & \shortstack{\textbf{Durée dans}\\\textbf{la phase (s)}} & "
         r"\textbf{Alt. (m)} & $\boldsymbol{V_{\mathrm{guard}}}$ (m/s) & $\boldsymbol{V_{\min}}$ (m/s) & \textbf{Cause} \\",
         r"\midrule"]
    for R in res:
        for s in R["ulog"]["safety_exits"]:
            L.append(f"{R['seed']} & {fr(s['t'], 1)} & {PHASE_FR[s['prev_phase']]} & {fr(s['t_in_phase'], 1)} & "
                     f"{fr(s['alt'], 0)} & {fr(s['guard'], 2)} & {fr(s['eas_min'], 2)} & "
                     f"{'UNDERSPEED' if s['cause'] == 1 else s['cause']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "g8_tab_safety.tex"), "w").write("\n".join(L) + "\n")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import pickle
    cache = os.path.join(OUT, ".g8_cache.pkl")
    if os.environ.get("G8_CACHE") == "1" and os.path.exists(cache):
        res = pickle.load(open(cache, "rb"))
    else:
        runs = sorted(glob.glob(os.path.join(RUNS, "G8_SITL_SEED_*")))
        res = []
        for r in runs:
            print("analysing", os.path.basename(r), flush=True)
            res.append(analyse_run(r))
        pickle.dump(res, open(cache, "wb"))
    for R in res:
        eps = R["ulog"]["episodes"]
        same = len(eps) == len(R["expls"])
        for k, e in enumerate(R["expls"]):
            e["ep"] = eps[k] if same else None

    th = pd.concat([R["thermals"] for R in res], ignore_index=True)
    th.to_csv(os.path.join(OUT, "g8_thermals.csv"), index=False)

    ex_rows, it_rows, se_rows, run_rows = [], [], [], []
    for R in res:
        for j, e in enumerate(R["expls"], 1):
            ex_rows.append(dict(seed=R["seed"], k=j, gt=e["gt"], t_in=e["t0"], t_out=e["t1"], dur=e["dur"],
                                alt_in=e["alt_in"], alt_out=e["alt_out"], reason=e["reason"],
                                d_entry=e["d_entry"], d_final=e["d_final"], d_min=e["d_min"],
                                n_iter=e["n_iter"], found=e["found"], d_uav_med=e["d_uav_med"],
                                w_uav=e["w_uav"], w_core=e["w_core"], w_air=e["w_air"],
                                circ_avg_last=e["circ_avg_last"], thr_med=e["thr_med"],
                                lat_final=e["centers"][-1][1], lon_final=e["centers"][-1][2],
                                quality=quality(e["d_final"], e["n_iter"], bool(e["t1"]),
                                                e["dur"] if e["dur"] == e["dur"] else 0.0)))
            for i, (t, d, k) in enumerate(e["center_err"]):
                it_rows.append(dict(seed=R["seed"], k=j, gt=e["gt"], iter=i, t=t, err=d, kind=k))
        u = R["ulog"]
        for s in u["safety_exits"]:
            nxt = [e for e in R["expls"] if e["t1"] and e["t1"] <= s["t"] + 30]
            se_rows.append(dict(seed=R["seed"], **s))
        tt = R["thermals"]
        run_rows.append(dict(
            seed=R["seed"], n_gt=len(tt), n_crossed=int(tt.crossed.sum()),
            n_det=int((tt.crossed & tt.detected).sum()), n_det_any=int(tt.detected.sum()),
            n_expl=len(R["expls"]), n_gt_expl=int((tt.n_expl > 0).sum()),
            n_target=sum(1 for e in R["expls"] if e["reason"]),
            n_safety=len(u["safety_exits"]), n_latch_log=len(R["latches"]),
            n_glide=u["n_glide"], n_thermal=u["n_thermal"],
            dur_thermal=u["dur_thermal"], dur_glide=u["dur_glide"], dur_cruise=u["dur_cruise"],
            dur_prep=u["dur_prep"], dur_recov=u["dur_recov"],
            eas_glide_med=u["eas_glide_med"], eas_glide_min=u["eas_glide_min"],
            guard_glide_med=u["guard_glide_med"], eas_therm_med=u["eas_therm_med"],
            eas_therm_min=u["eas_therm_min"], guard_therm_med=u["guard_therm_med"],
            rad_min=u["rad_min"], rad_max=u["rad_max"], bank_max=u["bank_max"],
            seq_last=u["seq_last"], seq_regress=u["seq_regress"], nav_leave=u["nav_leave_mission"],
            alt_max=u["alt_max_local"], alt_min_after=u["alt_min_after_climb"],
            alt_max_track=float(R["track"].alt.max()),
            alt_min_soaring=u["alt_min_soaring"], alt_max_soaring=u["alt_max_soaring"],
            n_det_samples=len(R["dets"]), n_skip=sum(1 for d in R["dets"] if d["skip_m"] is not None),
            overshoot_max=max((g for _, g in R["still"]), default=0.0),
        ))
    ex = pd.DataFrame(ex_rows)
    it = pd.DataFrame(it_rows)
    se = pd.DataFrame(se_rows)
    rr = pd.DataFrame(run_rows)
    ex.to_csv(os.path.join(OUT, "g8_exploitations.csv"), index=False)
    it.to_csv(os.path.join(OUT, "g8_centering_iterations.csv"), index=False)
    se.to_csv(os.path.join(OUT, "g8_safety_exits.csv"), index=False)
    rr.to_csv(os.path.join(OUT, "g8_runs_summary.csv"), index=False)

    def miqr(s):
        s = pd.Series(s).dropna()
        return dict(med=float(s.median()), q1=float(s.quantile(.25)), q3=float(s.quantile(.75)),
                    min=float(s.min()), max=float(s.max()), n=int(len(s)))

    cr = th[th.crossed]
    summ = dict(
        n_runs=len(rr), n_gt=int(len(th)), n_crossed=int(len(cr)), n_det_crossed=int(cr.detected.sum()),
        n_miss=int((~cr.detected).sum()), miss=cr[~cr.detected][["seed", "gt", "d_min", "alt_at_dmin",
                                                                    "miss_reason"]].to_dict("records"),
        n_not_crossed=int((~th.crossed).sum()), n_det_not_crossed=int((~th.crossed & th.detected).sum()),
        n_expl=int(len(ex)), n_gt_expl=int((th.n_expl > 0).sum()),
        n_reexpl=int(len(ex) - (th.n_expl > 0).sum()),
        n_target=int(ex.reason.notna().sum()),
        n_safety=int(len(se)), n_glide=int(rr.n_glide.sum()), n_thermal=int(rr.n_thermal.sum()),
        false_det=int(sum(1 for R in res for d in R["dets"] if d["d_gt"] > ASSOC_MAX_M)),
        n_det_samples=int(rr.n_det_samples.sum()), n_skip=int(rr.n_skip.sum()),
        d_det=miqr([d["d_gt"] for R in res for d in R["dets"] if d["accepted"]]),
        d_entry=miqr(ex.d_entry), d_final=miqr(ex.d_final), d_min=miqr(ex.d_min),
        n_iter=miqr(ex.n_iter), dur=miqr(ex.dur), w_uav=miqr(ex.w_uav), w_core=miqr(ex.w_core),
        w_air=miqr(ex.w_air), ratio=miqr(ex.w_uav / ex.w_core), ratio_air=miqr(ex.w_air / ex.w_core),
        quality=ex.quality.value_counts().to_dict(),
        eas_glide_med=miqr(rr.eas_glide_med), guard_glide=miqr(rr.guard_glide_med),
        eas_therm_med=miqr(rr.eas_therm_med), eas_therm_min=miqr(rr.eas_therm_min),
        guard_therm=miqr(rr.guard_therm_med),
        rad=[float(rr.rad_min.min()), float(rr.rad_max.max())], bank_max=float(rr.bank_max.max()),
        se_eas_min=miqr(se.eas_min) if len(se) else None, se_guard=miqr(se.guard) if len(se) else None,
        alt_max=miqr(rr.alt_max), alt_min_after=miqr(rr.alt_min_after), seq_regress=int(rr.seq_regress.sum()),
        nav_leave=int(rr.nav_leave.sum()), dur_thermal=miqr(rr.dur_thermal), dur_glide=miqr(rr.dur_glide),
        alt_min_soaring=miqr(rr.alt_min_soaring), alt_max_soaring=miqr(rr.alt_max_soaring),
        se_t_in_phase=miqr(se.t_in_phase) if len(se) else None,
    )
    json.dump(summ, open(os.path.join(OUT, "g8_summary.json"), "w"), indent=2, default=str)

    by = {R["seed"]: R for R in res}
    chosen = [int(s) for s in os.environ.get("G8_MAP_SEEDS", "802,807,808,810").split(",")]
    for s in chosen:
        fig, ax = plt.subplots(figsize=(10, 7))
        plot_map(ax, by[s], fig=fig)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"g8_map_seed{s}.pdf"))
        fig.savefig(os.path.join(FIG, f"g8_map_seed{s}.png"), dpi=150)
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for (seed, k), g in it.groupby(["seed", "k"]):
        axs[0].plot(g.iter, g.err, "-o", ms=3, alpha=0.6)
    axs[0].axhline(15, color="g", ls=":", lw=1)
    axs[0].axhline(30, color="orange", ls=":", lw=1)
    axs[0].set_xlabel("Itération de centrage (0 = point d'entrée)")
    axs[0].set_ylabel("Écart centre loiter – cœur VT (m)")
    axs[0].set_title("(a) Convergence du centrage (%d exploitations)" % len(ex))
    axs[0].grid(alpha=.3)
    axs[1].scatter(ex.w_core, ex.w_uav, c="tab:blue", label=r"$w_{uav}$ (montée nette)")
    axs[1].scatter(ex.w_core, ex.w_air, c="tab:red", marker="s", label=r"$w_{air}$ (Allen le long du loiter)")
    lim = [0, max(ex.w_core.max(), ex.w_air.max()) * 1.1]
    axs[1].plot(lim, lim, "k--", lw=1, label="1:1")
    axs[1].set_xlabel(r"$w_{core}$ Allen au cœur (m/s)")
    axs[1].set_ylabel("Ascendance (m/s)")
    axs[1].set_title("(b) Ascendance exploitée vs cœur")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "g8_centering.pdf"))
    fig.savefig(os.path.join(FIG, "g8_centering.png"), dpi=150)
    plt.close(fig)

    s = int(os.environ.get("G8_TIMELINE_SEED", "808"))
    R = by[s]
    tr = R["track"]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axs[0].plot(tr.t, tr.alt, "k", lw=1)
    for e in R["expls"]:
        axs[0].axvspan(e["t0"], e["t1"] or e["t0"], color="tab:green", alpha=0.25)
    axs[0].axhline(500, color="r", ls="--", lw=1, label="Plafond compagnon 500 m")
    axs[0].axhline(200, color="b", ls=":", lw=1, label="Fin de plané 200 m")
    axs[0].axhline(100, color="brown", ls="--", lw=1, label="FW_ALT_MIN 100 m")
    axs[0].set_ylabel("Altitude (m)")
    axs[0].legend(fontsize=7, loc="lower right")
    axs[1].plot(tr.t, tr.aspd, "tab:blue", lw=0.8, label="Vitesse air (télémétrie compagnon)")
    axs[1].axhline(12, color="g", ls=":", lw=1, label="FW_GLIDE_AIRSPD 12")
    axs[1].axhline(8, color="r", ls="--", lw=1, label="FW_AIRSPD_STALL 8")
    for t in R["latches"]:
        for a in axs:
            a.axvline(t, color="r", lw=1.2, alpha=0.8)
    axs[1].set_ylabel("Vitesse (m/s)")
    axs[1].legend(fontsize=7, loc="lower right")
    axs[2].plot(tr.t, tr.thr, "tab:orange", lw=0.8)
    axs[2].set_ylabel("Throttle (%)")
    axs[2].set_xlabel("Temps depuis le départ (s)")
    axs[0].set_title(f"Graine {s}: exploitations (vert) et sorties de sécurité sous-vitesse (rouge)")
    for a in axs:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"g8_timeline_seed{s}.pdf"))
    fig.savefig(os.path.join(FIG, f"g8_timeline_seed{s}.png"), dpi=150)
    plt.close(fig)

    write_tex(res, th, ex, se, rr)
    print(json.dumps(summ, indent=1, default=str))
    print(rr.to_string())
    print(ex.round(2).to_string())
    print(th[th.crossed & ~th.detected].to_string())
    print(se.to_string())


if __name__ == "__main__":
    main()
