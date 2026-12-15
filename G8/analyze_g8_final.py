#!/usr/bin/env python3
from __future__ import annotations

import glob
import json
import math
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "G2"))
from allen_model import lifecycle_scale, thermal_w

EXP = os.path.join(ROOT, "experiments", "G8")
RUNS = os.environ.get("G8_RUNS", os.path.join(EXP, "runs"))
OUT = os.environ.get("G8_OUT", os.path.join(EXP, "result_final"))
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

R_EARTH = 6371000.0
STOP_SEQ = 168
ASSOC_M = 150.0
GAP_S = 3.0
TARGET_ALT = 500.0
THR_MAX_PCT = float(os.environ.get("G8_THR_MAX_PCT", "30"))

PHASE_FR = {"growing": "croissance", "stable": "palier", "fading": "déclin"}
PHASE_ABBR = {"growing": "cr.", "stable": "pal.", "fading": "décl."}
FMU_FR = {0: "Croisière", 1: "Plané", 2: "Recherche", 3: "Thermique", 4: "Préparation", 5: "Récupération"}

RE_TS = re.compile(r"^\[(?:INFO|WARN|ERROR)\] \[([\d.]+)\]")
RE_START = re.compile(r"Thermal START at t=([\d.]+)s, lat=([\d.]+), lon=([\d.]+), alt=([\d.]+)")
RE_CORE = re.compile(r"Thermal CORE lat.*climb=([-\d.]+)m/s, v_energy=([-\d.]+)m/s, throttle=([\d.]+)%")
RE_SKIP = re.compile(r"SKIPPING THERMAL - Already exploited (\d+) m away")
RE_EXPL = re.compile(r"STARTING THERMAL EXPLOITATION at core lat=([\d.]+), lon=([\d.]+), alt=([\d.]+)m")
RE_CIRC = re.compile(r"Circle analysis: max=([-\d.]+), avg=([-\d.]+) m/s, distribution: (\w+)")
RE_ITER = re.compile(r"Iter (\d+): max climb=([-\d.]+) m/s.*shift center by ([\d.]+) m.* to ([\d.]+),([\d.]+)")
RE_BACK = re.compile(r"AVERAGE DROPPED: .* One step back to ([\d.]+),([\d.]+)")
RE_TARGET = re.compile(r"TARGET ALTITUDE REACHED: ([\d.]+)m")
RE_PROG = re.compile(r"Mission progress: (\d+)/(\d+)")
EXIT_RULES = [
    (re.compile(r"TARGET ALTITUDE REACHED"), "plafond 500 m"),
    (re.compile(r"Thermal weakening"), "perte de 30 m"),
    (re.compile(r"EXITING THERMAL: 2 consecutive"), "deux cercles négatifs"),
    (re.compile(r"FMU soaring latch \(underspeed\)"), "sous-vitesse PX4"),
    (re.compile(r"Last survey point reached|Penultimate waypoint reached"), "fin de mission"),
]


def dist_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = (lon2 - lon1) * np.cos(0.5 * (lat1 + lat2))
    y = lat2 - lat1
    return R_EARTH * np.hypot(x, y)


def r2_allen(z, zi=1250.0):
    zzi = np.clip(np.asarray(z, float) / zi, 1e-6, 1.0)
    return np.maximum(10.0, 0.102 * zzi ** (1 / 3) * (1 - 0.25 * zzi) * zi)


def life(g, sim):
    if sim < g.birth_sim or sim >= g.death_sim:
        return None
    return lifecycle_scale(sim - g.birth_sim, g.lifetime, True)


def w_allen(g, dist, z, sim):
    r = thermal_w(float(dist), 0.0, float(z), 0.0, 0.0, float(g.zi), float(g.wi),
                  float(sim - g.birth_sim), float(g.lifetime), True)
    return 0.0 if r is None else float(r[0])


def w_core_z(g, z, sim):
    return w_allen(g, 0.0, z, sim)


def ts_of(line):
    m = RE_TS.match(line)
    return float(m.group(1)) if m else None


def last_block(path):
    lines = open(path, errors="replace").read().splitlines()
    idx = max((i for i, l in enumerate(lines) if l.startswith("--- start")), default=0)
    return lines[idx:]


def time_maps(run, lines):
    offs, air = [], None
    for l in lines:
        ts = ts_of(l)
        if ts is None:
            continue
        g = RE_START.search(l)
        if g:
            offs.append(ts - float(g.group(1)))
        if air is None and "Airborne at" in l:
            air = ts
    off = float(np.median(offs)) if offs else air + 0.1
    G = []
    for l in last_block(os.path.join(run, "thermal_generator.log")):
        ts = ts_of(l)
        m = re.search(r"sim_t=([\d.]+)", l)
        if ts is not None and m:
            G.append((ts, float(m.group(1))))
    G = np.array(G)
    w0 = G[0, 0]
    a, b = np.polyfit(G[:, 0] - w0, G[:, 1], 1)
    return off, (lambda t: a * (np.asarray(t, float) + off - w0) + b), dict(rtf=a, n_off=len(offs))


def parse_log(lines, off):
    w2t = lambda ts: ts - off
    dets, expls, latches, prog = [], [], [], []
    cur, pending = None, None
    for l in lines:
        ts = ts_of(l)
        if ts is None:
            continue
        t = w2t(ts)
        if (g := RE_PROG.search(l)):
            prog.append((t, int(g.group(1)), int(g.group(2))))
        if (g := RE_START.search(l)):
            tt, la, lo, al = map(float, g.groups())
            pending = dict(t=tt, lat=la, lon=lo, alt=al, accepted=False, skipped=False,
                           climb=np.nan, ve=np.nan, thr=np.nan)
            dets.append(pending)
            continue
        if (g := RE_CORE.search(l)) and pending is not None and np.isnan(pending["climb"]):
            pending["climb"], pending["ve"], pending["thr"] = map(float, g.groups())
            continue
        if RE_SKIP.search(l) and pending is not None:
            pending["skipped"] = True
            pending = None
            continue
        if (g := RE_EXPL.search(l)):
            la, lo, al = map(float, g.groups())
            if pending is not None:
                pending["accepted"] = True
            cur = dict(t0=t, lat0=la, lon0=lo, alt0=al, det=pending, centers=[(t, la, lo, "entry")],
                       circles=[], t1=None, reason=None)
            pending = None
            expls.append(cur)
            continue
        if RE_PROG.search(l) is None and "latch (underspeed)" in l:
            latches.append(t)
        if cur is not None and cur["t1"] is None:
            if (g := RE_CIRC.search(l)):
                cur["circles"].append((t, float(g.group(1)), float(g.group(2)), g.group(3)))
            elif (g := RE_ITER.search(l)):
                cur["centers"].append((t, float(g.group(4)), float(g.group(5)), "iter"))
            elif (g := RE_BACK.search(l)):
                cur["centers"].append((t, float(g.group(1)), float(g.group(2)), "back"))
            elif "Forced mission mode" in l:
                cur["forced_mission"] = True
            for rx, why in EXIT_RULES:
                if rx.search(l):
                    cur["t1"], cur["reason"] = t, why
                    break
    return dets, expls, latches, prog


def load_track(run):
    tel = pd.read_csv(os.path.join(run, "telemetry_log_detection.csv"))
    tel.columns = ["t", "alt", "climb", "ve", "thr", "aspd"]
    p = pd.read_csv(sorted(glob.glob(os.path.join(run, "uav_path_3d_*.csv")), key=os.path.getmtime)[-1])
    n = min(len(tel), len(p))
    tr = tel.iloc[:n].copy()
    tr["lat"] = p["lat"].values[:n]
    tr["lon"] = p["lon"].values[:n]
    return tr.reset_index(drop=True)


def parse_ulog(run, t_stop_sim):
    from pyulog import ULog
    u = ULog(os.path.realpath(os.path.join(run, "flight.ulg")),
             ["autosoaring_status", "navigator_mission_item", "vehicle_status"],
             disable_str_exceptions=True)
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    st = d["autosoaring_status"]
    ts = st["timestamp"] / 1e6
    keep = ts <= t_stop_sim
    ts = ts[keep]
    ph = st["fmu_soaring_phase"][keep].astype(int)
    src = st["source"][keep].astype(int)
    cause = st["soaring_exit_cause"][keep].astype(int)
    guard = st["guard_eas_m_s"][keep].astype(float)
    eas = st["measured_eas_m_s"][keep].astype(float)
    dur = {k: float(np.sum(np.diff(ts)[ph[:-1] == k])) for k in range(6)}
    entries = {k: int(np.sum((ph[1:] == k) & (ph[:-1] != k))) for k in range(6)}
    exits = []
    for i in np.flatnonzero(src == 3):
        if i and src[i - 1] == 3:
            continue
        prev = int(ph[max(0, i - 1)])
        j = i - 1
        while j > 0 and ph[j] == prev:
            j -= 1
        w = (ts >= ts[i] - 3) & (ts <= ts[i] + 0.5)
        exits.append(dict(t=float(ts[i]), cause=int(cause[i]), guard=float(guard[i]),
                          eas=float(eas[i]), eas_min=float(np.min(eas[w])), prev_phase=prev,
                          t_in_phase=float(ts[i] - ts[j + 1])))
    nav = d["navigator_mission_item"]
    tn = nav["timestamp"] / 1e6
    seq = nav["sequence_current"].astype(int)[tn <= t_stop_sim + 5]
    vs = d["vehicle_status"]
    tv = vs["timestamp"] / 1e6
    nst = vs["nav_state"].astype(int)[tv <= t_stop_sim]
    arm = vs["arming_state"].astype(int)[tv <= t_stop_sim] == 2
    k = np.flatnonzero(arm & (nst == 3))
    seg = nst[k[0]:] if len(k) else nst[:0]
    nav_leave = int(np.sum((seg[1:] != 3) & (seg[:-1] == 3)))
    glide, therm = ph == 1, ph == 3
    return dict(ts=ts, ph=ph, guard=guard, eas=eas, dur=dur, entries=entries, exits=exits,
                seq_last=int(seq.max()) if len(seq) else -1,
                seq_regress=bool(np.any(np.diff(seq) < 0)), nav_leave=nav_leave,
                eas_glide_med=float(np.median(eas[glide])) if glide.any() else np.nan,
                guard_glide_med=float(np.median(guard[glide])) if glide.any() else np.nan,
                eas_therm_med=float(np.median(eas[therm])) if therm.any() else np.nan,
                guard_therm_med=float(np.median(guard[therm])) if therm.any() else np.nan)


def fmu_phase_at(ul, sim):
    i = np.searchsorted(ul["ts"], sim, side="right") - 1
    return int(ul["ph"][max(0, min(i, len(ul["ph"]) - 1))])


def analyse_run(run):
    name = os.path.basename(run)
    seed = int(re.search(r"SEED_(\d+)", name).group(1))
    lines = last_block(os.path.join(run, "thermal_detection.log"))
    off, t2sim, tm = time_maps(run, lines)
    dets, expls, latches, prog = parse_log(lines, off)
    t_stop = next((t for t, c, _ in prog if c >= STOP_SEQ), prog[-1][0])
    tr = load_track(run)
    tr["sim"] = t2sim(tr.t.values)
    tr = tr[tr.t <= t_stop].reset_index(drop=True)
    gt = pd.read_csv(os.path.join(run, "thermals_gt_timeline.csv"))
    ul = parse_ulog(run, float(t2sim(t_stop)))
    air = tr[tr.alt > 50].reset_index(drop=True)
    t_level = float(tr.t[tr.alt >= 295].iloc[0])

    def assoc(la, lo, sim):
        best = (None, np.inf)
        for _, g in gt.iterrows():
            if life(g, sim) is None:
                continue
            d = float(dist_m(la, lo, g.lat, g.lon))
            if d < best[1]:
                best = (int(g.id), d)
        return best

    def thermal_state(gid, sim):
        g = gt[gt.id == gid].iloc[0]
        lf = life(g, sim)
        if lf is None:
            return dict(phase="mort", scale=0.0, wi_t=0.0, age_ratio=np.nan)
        return dict(phase=lf[1], scale=lf[0], wi_t=float(g.wi) * lf[0],
                    age_ratio=(sim - g.birth_sim) / g.lifetime)

    for d in dets:
        d["sim"] = float(t2sim(d["t"]))
        d["gt"], d["d_gt"] = assoc(d["lat"], d["lon"], d["sim"])
        if d["gt"] is not None and d["d_gt"] <= ASSOC_M:
            g = gt[gt.id == d["gt"]].iloc[0]
            d.update({f"st_{k}": v for k, v in thermal_state(d["gt"], d["sim"]).items()})
            d["w_uav"] = w_allen(g, d["d_gt"], d["alt"], d["sim"])
        d["fmu"] = fmu_phase_at(ul, d["sim"])
        d["after_stop"] = d["t"] > t_stop
    dets = [d for d in dets if not d["after_stop"]]
    expls = [e for e in expls if e["t0"] <= t_stop]

    for e in expls:
        if e["t1"] is None:
            e["t1"], e["reason"] = t_stop, "fin de mission"
        e["sim0"], e["sim1"] = float(t2sim(e["t0"])), float(t2sim(e["t1"]))
        e["gt"], e["d_entry"] = assoc(e["lat0"], e["lon0"], e["sim0"])
        g = gt[gt.id == e["gt"]].iloc[0]
        e["wi"] = float(g.wi)
        e["st0"] = thermal_state(e["gt"], e["sim0"])
        e["st1"] = thermal_state(e["gt"], e["sim1"])
        e["died_inside"] = bool(g.death_sim <= e["sim1"])
        e["center_err"] = [(t, float(dist_m(la, lo, g.lat, g.lon)), k) for t, la, lo, k in e["centers"]]
        e["d_final"] = e["center_err"][-1][1]
        e["d_min"] = min(c[1] for c in e["center_err"])
        e["n_iter"] = sum(1 for c in e["centers"] if c[3] != "entry")
        seg = tr[(tr.t >= e["t0"]) & (tr.t <= e["t1"])]
        e["dur"] = float(seg.t.iloc[-1] - seg.t.iloc[0]) if len(seg) > 1 else 0.0
        e["alt_in"] = float(seg.alt.iloc[0]) if len(seg) else e["alt0"]
        e["alt_out"] = float(seg.alt.iloc[-1]) if len(seg) else e["alt0"]
        e["alt_max"] = float(seg.alt.max()) if len(seg) else e["alt0"]
        e["w_net"] = (e["alt_out"] - e["alt_in"]) / e["dur"] if e["dur"] > 10 else np.nan
        if len(seg):
            dd = dist_m(seg.lat.values, seg.lon.values, g.lat, g.lon)
            e["w_air"] = float(np.mean([w_allen(g, a, z, s) for a, z, s in
                                        zip(dd, seg.alt.values, seg.sim.values)]))
            e["d_uav_med"] = float(np.median(dd))
        else:
            e["w_air"] = e["d_uav_med"] = np.nan
        e["fmu_entry"] = fmu_phase_at(ul, e["sim0"] - 1.0)
        e["latch"] = any(e["t0"] <= t <= e["t1"] + 1 for t in latches) or e["reason"] == "sous-vitesse PX4"
        after = ul["ph"][(ul["ts"] > e["sim1"] + 0.5) & (ul["ts"] < e["sim1"] + 8)]
        e["fmu_after"] = int(after[0]) if len(after) else -1
        e["lat_final"], e["lon_final"] = e["centers"][-1][1], e["centers"][-1][2]

    encounters = []
    for _, g in gt.iterrows():
        alive = (air.sim.values >= g.birth_sim) & (air.sim.values < g.death_sim)
        dd = dist_m(air.lat.values, air.lon.values, g.lat, g.lon)
        inside = alive & (dd <= r2_allen(air.alt.values, g.zi))
        idx = np.flatnonzero(inside)
        if not len(idx):
            continue
        groups, startk = [], 0
        for k in range(1, len(idx) + 1):
            if k == len(idx) or air.t.values[idx[k]] - air.t.values[idx[k - 1]] > GAP_S:
                groups.append(idx[startk:k])
                startk = k
        gid = int(g.id)
        gexp = [e for e in expls if e["gt"] == gid]
        merged = []
        for grp in groups:
            t_in, t_out = air.t.values[grp[0]], air.t.values[grp[-1]]
            host = next((e for e in gexp if e["t0"] - 5 <= t_out and t_in <= e["t1"] + 5), None)
            if merged and host is not None and merged[-1]["host"] is host:
                merged[-1]["idx"] = np.r_[merged[-1]["idx"], grp]
            else:
                merged.append(dict(idx=grp, host=host))
        for m in merged:
            grp = m["idx"]
            seg = air.iloc[grp]
            ddg = dd[grp]
            t_in, t_out = float(seg.t.values[0]), float(seg.t.values[-1])
            gdets = [d for d in dets if d.get("gt") == gid and d["d_gt"] <= ASSOC_M
                     and t_in - 3 <= d["t"] <= t_out + 3]
            if gdets:
                t_ref = min(d["t"] for d in gdets)
                pre = seg.t.values <= t_ref + 0.5
                if not pre.any():
                    pre[0] = True
            else:
                pre = np.ones(len(seg), bool)
            k = int(np.argmin(np.where(pre, ddg, np.inf)))
            sim_k = float(seg.sim.values[k]) if not gdets else float(t2sim(t_ref))
            st = thermal_state(gid, sim_k)
            w_uav = np.array([w_allen(g, a, z, s) for a, z, s in
                              zip(ddg[pre], seg.alt.values[pre], seg.sim.values[pre])])
            prior = [e for e in gexp if e["t1"] < t_in - 5]
            busy = [e for e in expls if e["gt"] != gid and e["t0"] <= t_out and t_in <= e["t1"]]
            fmu = fmu_phase_at(ul, float(seg.sim.values[0]))
            if m["host"] is not None:
                outcome, reason = "exploité", m["host"]["reason"]
            elif gdets and all(d["skipped"] for d in gdets):
                outcome, reason = "détecté, ignoré", "déjà exploité (< 100 m)"
            elif gdets:
                outcome, reason = "détecté", ""
            else:
                outcome = "non détecté"
                if t_out < t_level + 15:
                    reason = "fin de la montée initiale"
                elif busy:
                    reason = "détecteur inhibé (exploitation en cours)"
                elif seg.alt.min() > TARGET_ALT:
                    reason = "détecteur inhibé (> 500 m)"
                elif prior:
                    reason = "déjà exploité"
                elif seg.thr.values[0] >= THR_MAX_PCT:
                    reason = "poussée active"
                else:
                    reason = "critères non réunis"
            encounters.append(dict(
                seed=seed, gt=gid, wi=float(g.wi), lifetime=float(g.lifetime), t_in=t_in, t_out=t_out,
                sim=sim_k, dur=t_out - t_in, d_min=float(ddg.min()), d_ref=float(ddg[k]),
                alt=float(seg.alt.values[k]), alt_min=float(seg.alt.min()),
                phase=st["phase"], scale=st["scale"], wi_t=st["wi_t"], age_ratio=st["age_ratio"],
                w_uav_max=float(w_uav.max()), w_uav_mean=float(w_uav.mean()),
                w_core=w_core_z(g, float(seg.alt.values[k]), sim_k),
                thr_min=float(seg.thr.values[pre].min()), thr_med=float(seg.thr.median()),
                thr_in=float(seg.thr.values[0]),
                climb_max=float(seg.climb.values[pre].max()), fmu=fmu, detected=bool(gdets),
                det_t=min((d["t"] for d in gdets), default=np.nan),
                outcome=outcome, reason=reason, prior_expl=bool(prior), busy=bool(busy),
                first=not prior, initial_climb=bool(t_out < t_level + 15),
                lat=float(g.lat), lon=float(g.lon)))
    enc = pd.DataFrame(encounters).sort_values("t_in").reset_index(drop=True) if encounters else pd.DataFrame()

    blocks = []
    for e in expls:
        g = gt[gt.id == e["gt"]].iloc[0]
        seg = tr[(tr.t >= e["t0"]) & (tr.t <= e["t1"])]
        if len(seg) < 30:
            continue
        ph = np.array([fmu_phase_at(ul, s) for s in seg.sim.values])
        t0 = seg.t.values[0]
        for b0 in np.arange(t0, seg.t.values[-1] - 5, 5.0):
            msk = (seg.t.values >= b0) & (seg.t.values < b0 + 5) & (ph == 3)
            if msk.sum() < 20:
                continue
            s = seg[msk]
            dd = dist_m(s.lat.values, s.lon.values, g.lat, g.lon)
            w = np.mean([w_allen(g, a, z, si) for a, z, si in zip(dd, s.alt.values, s.sim.values)])
            climb = np.polyfit(s.t.values, s.alt.values, 1)[0]
            blocks.append(dict(seed=seed, gt=e["gt"], t=float(b0), w_air=float(w), climb=float(climb),
                               d=float(np.median(dd)), aspd=float(s.aspd.median())))

    sim0, sim1 = float(tr.sim.iloc[0]), float(tr.sim.iloc[-1])
    n_alive_mission = int(((gt.birth_sim < sim1) & (gt.death_sim > sim0)).sum())
    n_simul = int(((gt.birth_sim <= sim0) & (gt.death_sim > sim0)).sum())
    return dict(seed=seed, name=name, gt=gt, dets=dets, expls=expls, latches=latches, track=tr,
                enc=enc, ulog=ul, blocks=blocks, t_stop=t_stop, t2sim=t2sim, off=off, tm=tm,
                t_level=t_level, n_alive_mission=n_alive_mission, n_simul=n_simul,
                seq_reached=max(c for t, c, _n in prog if t <= t_stop + 1))


def load_all():
    cache = os.path.join(OUT, ".cache.pkl")
    if os.environ.get("G8_CACHE") == "1" and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    res = []
    for r in sorted(glob.glob(os.path.join(RUNS, "G8_SITL_SEED_*"))):
        print("analysing", os.path.basename(r), flush=True)
        R = analyse_run(r)
        R.pop("t2sim")
        res.append(R)
    pickle.dump(res, open(cache, "wb"))
    return res


if __name__ == "__main__":
    res = load_all()
    for R in res:
        e = R["enc"]
        print(R["seed"], "stop t", round(R["t_stop"], 1), "seq", R["seq_reached"], "n_enc", len(e),
              "n_expl", len(R["expls"]), "dets", len(R["dets"]))
        if len(e):
            print(e[["gt", "t_in", "dur", "d_min", "alt", "phase", "wi_t", "w_uav_max", "thr_min", "fmu",
                     "outcome", "reason"]].round(2).to_string())
