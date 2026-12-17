#!/usr/bin/env python3

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

import make_g2_results as g2

OUT = g2.OUT / "limits"
LIFE_S = 120.0


def attempts() -> list[dict]:
    rows = []
    for path in sorted((g2.RUNS / "_attempts").glob("G2_SITL_*")):
        status = (path / "run_status.txt").read_text().strip() if (path / "run_status.txt").exists() else ""
        cause = ""
        log = path / "process.log"
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                if line.startswith("runner error:"):
                    cause = line.split(":", 1)[1].strip()
                    break
                if line.startswith("Traceback"):
                    cause = "Traceback"
        rows.append({
            "attempt": path.name,
            "status": status.splitlines()[0] if status else "",
            "cause": cause,
            "flight_ulog": (path / "flight.ulg").exists(),
        })
    return rows


def flown_radius(runs: list[dict]) -> list[dict]:
    out = []
    for run in runs:
        meta = yaml.safe_load((run["path"] / "metadata.yaml").read_text())
        centre = {c["id"]: (float(c["east_m"]), float(c["north_m"])) for c in meta["columns"]}
        radius = {r["label"]: r for r in run["radius"]}
        traces = defaultdict(list)
        for row in g2.read_csv(run["path"] / "allen_trace.csv"):
            traces[row["window"]].append(row)
        for label, win in run["windows"].items():
            if win.get("kind") != "thermal":
                continue
            rad = radius.get(label, {})
            birth = g2.fnum(win.get("birth_sim_s"))
            applied = g2.fnum(rad.get("r_applied_m"))
            if birth is None or applied is None or label not in centre:
                continue
            rows = traces.get(label, [])
            age = np.array([g2.fnum(r["sim_t_s"], np.nan) - birth for r in rows], dtype=float)
            east = np.array([g2.fnum(r["east_m"], np.nan) for r in rows], dtype=float)
            north = np.array([g2.fnum(r["north_m"], np.nan) for r in rows], dtype=float)
            life = (age >= 0) & (age <= LIFE_S) & np.isfinite(east) & np.isfinite(north)
            if life.sum() < 10:
                continue
            d = np.hypot(east[life] - centre[label][0], north[life] - centre[label][1])
            out.append({
                "run": run["id"], "config": run["config"], "label": label,
                "maintained": g2.truth(rad.get("window_valid")),
                "orbit_lost": g2.truth(rad.get("orbit_lost")),
                "n_samples": int(life.sum()),
                "r_applied_m": applied,
                "d_mean_m": float(np.mean(d)),
                "d_median_m": float(np.median(d)),
                "d_p05_m": float(np.percentile(d, 5)),
                "d_p95_m": float(np.percentile(d, 95)),
                "d_mean_minus_applied_m": float(np.mean(d)) - applied,
            })
    return out


def per_mission_field(points: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for p in points:
        grouped[(p["config"], p["run"])].append(p)
    rows = []
    for (config, run), pts in sorted(grouped.items()):
        err = np.array([p["error"] for p in pts], dtype=float)
        rows.append({
            "config": config, "run": run, "n_segments": len(pts),
            "bias_m_s": float(np.mean(err)), "rmse_m_s": float(np.sqrt(np.mean(err ** 2))),
        })
    return rows


def bootstrap_conditioning(points: list[dict], n_boot=10000, seed=2200, min_sd=0.5) -> dict:
    grouped = defaultdict(list)
    for p in points:
        grouped[p["run"]].append(p)
    names = sorted(grouped)
    rng = np.random.default_rng(seed)
    sds, slopes_all, slopes_ok = [], [], []
    for _ in range(n_boot):
        selected = rng.choice(names, size=len(names), replace=True)
        x = np.array([p["w_allen"] for n in selected for p in grouped[n]], dtype=float)
        y = np.array([p["w_hat"] for n in selected for p in grouped[n]], dtype=float)
        sd = float(np.std(x))
        slope = float(np.polyfit(x, y, 1)[0])
        sds.append(sd)
        slopes_all.append(slope)
        if sd >= min_sd:
            slopes_ok.append(slope)
    return {
        "n_boot": n_boot,
        "sd_w_allen_min": float(np.min(sds)),
        "sd_w_allen_p01": float(np.percentile(sds, 1)),
        "sd_w_allen_median": float(np.median(sds)),
        "min_sd_threshold": min_sd,
        "n_below_threshold": int(sum(s < min_sd for s in sds)),
        "slope_ci_all": (float(np.percentile(slopes_all, 2.5)), float(np.percentile(slopes_all, 97.5))),
        "slope_ci_conditioned": (float(np.percentile(slopes_ok, 2.5)), float(np.percentile(slopes_ok, 97.5))),
    }


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def q(values, p):
    return float(np.percentile(np.asarray(values, dtype=float), p))


def main():
    runs = g2.load_runs()
    att = attempts()
    write("g2_attempts.csv", att)
    print(f"missions retenues {len(runs)} ; tentatives rejouées {len(att)} ; lancements {len(runs) + len(att)}")
    causes = defaultdict(int)
    for a in att:
        key = "px4_binary_sha256 mismatch" if "sha256 mismatch" in a["cause"] else a["cause"]
        causes[key] += 1
    print("  causes", dict(causes), "; avec ULog de vol", sum(a["flight_ulog"] for a in att))

    radius = flown_radius(runs)
    write("g2_flown_radius.csv", radius)
    kept = [r for r in radius if r["maintained"]]
    dev = [r["d_mean_minus_applied_m"] for r in kept]
    print(f"rayon volé, fenêtres maintenues n={len(kept)} : d_moy - r_transmis médiane {np.median(dev):+.3f} m "
          f"[Q1 {q(dev, 25):+.3f} ; Q3 {q(dev, 75):+.3f}] min {min(dev):+.3f} max {max(dev):+.3f}")
    spread = [r["d_p95_m"] - r["d_p05_m"] for r in kept]
    print(f"  étendue 5-95 % de la distance dans une fenêtre : médiane {np.median(spread):.2f} m, max {max(spread):.2f} m")
    summary_radius = []
    for config in g2.CONFIGS:
        sel = [r for r in kept if r["config"] == config]
        if not sel:
            continue
        d = [r["d_mean_minus_applied_m"] for r in sel]
        summary_radius.append({
            "config": config, "n_windows": len(sel),
            "r_applied_median_m": float(np.median([r["r_applied_m"] for r in sel])),
            "d_mean_median_m": float(np.median([r["d_mean_m"] for r in sel])),
            "dev_median_m": float(np.median(d)), "dev_q1_m": q(d, 25), "dev_q3_m": q(d, 75),
            "dev_min_m": float(min(d)), "dev_max_m": float(max(d)),
        })
        print(f"  {config:10s} n={len(sel):3d} écart médian {np.median(d):+.3f} m [{q(d, 25):+.3f} ; {q(d, 75):+.3f}]")
    write("g2_flown_radius_summary.csv", summary_radius)

    points = g2.field_points(runs)
    missions = per_mission_field(points)
    write("g2_field_per_mission.csv", missions)
    rmse = [m["rmse_m_s"] for m in missions]
    print(f"REQM par mission n={len(missions)} : médiane {np.median(rmse):.3f} [Q1 {q(rmse, 25):.3f} ; "
          f"Q3 {q(rmse, 75):.3f}] min {min(rmse):.3f} max {max(rmse):.3f} ; moyenne {np.mean(rmse):.3f}")
    summary_field = []
    for config in g2.CONFIGS:
        sel = [m for m in missions if m["config"] == config]
        if not sel:
            continue
        r = [m["rmse_m_s"] for m in sel]
        summary_field.append({
            "config": config, "n_missions": len(sel),
            "rmse_median_m_s": float(np.median(r)), "rmse_q1_m_s": q(r, 25), "rmse_q3_m_s": q(r, 75),
            "rmse_min_m_s": float(min(r)), "rmse_max_m_s": float(max(r)),
        })
        print(f"  {config:10s} missions={len(sel):2d} REQM médiane {np.median(r):.3f} [{q(r, 25):.3f} ; {q(r, 75):.3f}]")
    write("g2_field_per_mission_summary.csv", summary_field)

    cond = bootstrap_conditioning(points)
    print("bootstrap", cond)
    flat = {k: (f"{v[0]:.4f};{v[1]:.4f}" if isinstance(v, tuple) else v) for k, v in cond.items()}
    write("g2_bootstrap_conditioning.csv", [flat])


if __name__ == "__main__":
    main()
