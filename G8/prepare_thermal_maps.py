#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "g8_frozen.yaml"
ORIGIN_LAT = 47.397971057728974
ORIGIN_LON = 8.546163739800146
EARTH_RADIUS = 6371000.0
WI_FIXED_M_S = 5.0
ZI_FIXED_M = 1250.0


def haversine_xy(lat: float, lon: float):
    dlat = math.radians(lat - ORIGIN_LAT)
    dlon = math.radians(lon - ORIGIN_LON)
    lat1 = math.radians(ORIGIN_LAT)
    lat2 = math.radians(lat)
    x = EARTH_RADIUS * dlon * math.cos((lat1 + lat2) / 2)
    y = EARTH_RADIUS * dlat
    return x, y


def xy_to_latlon(x: float, y: float):
    lat = ORIGIN_LAT + math.degrees(y / EARTH_RADIUS)
    lon = ORIGIN_LON + math.degrees(x / (EARTH_RADIUS * math.cos(math.radians(ORIGIN_LAT))))
    return lat, lon


def distance_m(lat1, lon1, lat2, lon2):
    p1 = (math.radians(lat1), math.radians(lon1))
    p2 = (math.radians(lat2), math.radians(lon2))
    dlat = p2[0] - p1[0]
    dlon = p2[1] - p1[1]
    a = math.sin(dlat / 2) ** 2 + math.cos(p1[0]) * math.cos(p2[0]) * math.sin(dlon / 2) ** 2
    return EARTH_RADIUS * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def point_in_polygon(lat: float, lon: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        lat_i, lon_i = ring[i]
        lat_j, lon_j = ring[j]
        if ((lon_i > lon) != (lon_j > lon)) and (
            lat < (lat_j - lat_i) * (lon - lon_i) / (lon_j - lon_i + 1e-18) + lat_i
        ):
            inside = not inside
        j = i
    return inside


def load_geofence_polygon(plan_path: Path) -> list[tuple[float, float]]:
    data = json.loads(plan_path.read_text())
    polys = data.get("geoFence", {}).get("polygons") or []
    if not polys:
        raise RuntimeError(f"no geoFence polygons in {plan_path}")
    coords = polys[0]["polygon"]
    return [(float(lat), float(lon)) for lat, lon in coords]


def geofence_bbox(ring: list[tuple[float, float]]):
    lats = [p[0] for p in ring]
    lons = [p[1] for p in ring]
    return min(lats), min(lons), max(lats), max(lons)


def generate_map(cfg: dict, seed: int) -> list[dict]:
    tg = cfg["thermal_generator"]
    mission = cfg["mission"]
    fence_path = Path(mission.get("geofence_plan") or mission["plan"])
    ring = load_geofence_polygon(fence_path)
    lat_min, lon_min, lat_max, lon_max = geofence_bbox(ring)

    rng = random.Random(seed)
    n_min = int(tg.get("num_thermals_min", 3))
    n_max = int(tg.get("num_thermals_max", tg.get("num_thermals", 8)))
    if n_min > n_max:
        raise RuntimeError(f"num_thermals_min {n_min} > num_thermals_max {n_max}")
    n = rng.randint(n_min, n_max)
    min_d = float(tg["min_distance_between_thermals"])
    min_dead = float(tg.get("min_distance_to_dead_m", 0.0))
    life_lo, life_hi = tg["lifespan_range"]
    wi_lo, wi_hi = tg.get("w_star_range", [WI_FIXED_M_S, WI_FIXED_M_S])
    zi = float(tg.get("zi_fixed_m", ZI_FIXED_M))
    respawn = bool(tg.get("respawn", False))
    horizon = float(tg.get("timeline_horizon_s", 0.0))

    thermals: list[dict] = []

    def place(birth: float, death: float, tid: int, slot: int) -> dict:
        alive = [t for t in thermals if t["birth_rel"] < death and t["death_rel"] > birth]
        dead = [t for t in thermals if t["death_rel"] <= birth]
        for relax_dead in (False, True):
            for _ in range(12000):
                lat = rng.uniform(lat_min, lat_max)
                lon = rng.uniform(lon_min, lon_max)
                if not point_in_polygon(lat, lon, ring):
                    continue
                if any(distance_m(lat, lon, t["lat"], t["lon"]) < min_d for t in alive):
                    continue
                if not relax_dead and any(
                    distance_m(lat, lon, t["lat"], t["lon"]) < min_dead for t in dead
                ):
                    continue
                x, y = haversine_xy(lat, lon)
                return {"id": tid, "slot": slot, "lat": lat, "lon": lon, "x": x, "y": y,
                        "relaxed_dead": relax_dead}
        raise RuntimeError(f"seed={seed}: failed to place thermal id={tid} in geofence")

    next_id = 0
    for slot in range(n):
        life = rng.uniform(life_lo, life_hi)
        age0 = rng.uniform(0.0, life) if respawn else 0.0
        birth = -age0
        while True:
            death = birth + life
            t = place(birth, death, next_id, slot)
            t.update({"zi": zi, "wi": rng.uniform(float(wi_lo), float(wi_hi)),
                      "lifetime": life, "birth_rel": birth, "death_rel": death})
            thermals.append(t)
            next_id += 1
            if not respawn or death >= horizon:
                break
            birth = death
            life = rng.uniform(life_lo, life_hi)
    return thermals


def write_map(out_dir: Path, cfg: dict, seed: int, thermals: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "thermals.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["id", "slot", "lat", "lon", "x", "y", "zi", "wi", "lifetime",
                        "birth_rel", "death_rel", "relaxed_dead", "seed"],
        )
        w.writeheader()
        for t in thermals:
            row = dict(t)
            row["seed"] = seed
            w.writerow(row)

    tg = cfg["thermal_generator"]
    mission = cfg["mission"]
    wi_range = [float(v) for v in tg.get("w_star_range", [WI_FIXED_M_S, WI_FIXED_M_S])]
    zi = float(tg.get("zi_fixed_m", ZI_FIXED_M))
    n_alive = len({t["slot"] for t in thermals})
    thermal_cfg = {
        "qgc_plan_path": mission.get("geofence_plan", mission["plan"]),
        "mission_plan_path": mission["plan"],
        "geofence_plan_path": mission.get("geofence_plan", mission["plan"]),
        "num_thermals": n_alive,
        "num_thermals_timeline": len(thermals),
        "min_distance_between_thermals": tg["min_distance_between_thermals"],
        "zi_range": [zi, zi],
        "zi_fixed_m": zi,
        "w_star_range": wi_range,
        "lifecycle_enabled": bool(tg.get("lifecycle_enabled", False)),
        "respawn": bool(tg.get("respawn", False)),
        "lifespan_range": tg["lifespan_range"],
        "loiter_radius_m": float(mission.get("loiter_radius_m", 50.0)),
        "seed": seed,
        "precomputed_thermals_csv": str(csv_path.resolve()),
        "republish_period_s": 2.0,
    }
    (out_dir / "thermal_config.yaml").write_text(yaml.safe_dump(thermal_cfg, sort_keys=False))
    meta = {
        "seed": seed,
        "n_thermals_alive": n_alive,
        "n_thermals_timeline": len(thermals),
        "placement": "area2_geofence",
        "w_star_range": wi_range,
        "lifecycle_enabled": thermal_cfg["lifecycle_enabled"],
        "zi_fixed_m": zi,
        "loiter_radius_m": float(mission.get("loiter_radius_m", 50.0)),
        "generator": "prepare_thermal_maps.py",
        "px4_commit": cfg.get("px4_commit"),
        "autosoaring_app_commit": cfg.get("autosoaring_app_commit"),
    }
    (out_dir / "map_meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", type=Path, default=FROZEN)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.frozen.read_text())
    out_root = Path(cfg["paths"]["thermal_maps"])
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed] if args.seed is not None else list(cfg["thermal_generator"]["seeds"])
    per_seed = []
    for seed in seeds:
        thermals = generate_map(cfg, int(seed))
        out_dir = out_root / f"SEED_{int(seed)}"
        write_map(out_dir, cfg, int(seed), thermals)
        n_alive = len({t["slot"] for t in thermals})
        relaxed = sum(1 for t in thermals if t["relaxed_dead"])
        per_seed.append({"seed": int(seed), "n_thermals_alive": n_alive,
                         "n_thermals_timeline": len(thermals), "relaxed_dead": relaxed})
        print(f"OK seed={seed} alive={n_alive} timeline={len(thermals)} "
              f"relaxed_dead={relaxed} -> {out_dir}")
    (out_root / "index.yaml").write_text(
        yaml.safe_dump(
            {
                "n": len(seeds),
                "seeds": per_seed,
                "num_thermals_min": int(cfg["thermal_generator"].get("num_thermals_min", 3)),
                "num_thermals_max": int(cfg["thermal_generator"].get("num_thermals_max", 8)),
                "w_star_range": cfg["thermal_generator"].get("w_star_range"),
                "lifecycle_enabled": bool(cfg["thermal_generator"].get("lifecycle_enabled", False)),
                "lifespan_range": cfg["thermal_generator"].get("lifespan_range"),
                "zi_fixed_m": float(cfg["thermal_generator"].get("zi_fixed_m", ZI_FIXED_M)),
                "placement": "area2_geofence",
                "thermal_maps": str(out_root.resolve()),
            },
            sort_keys=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
