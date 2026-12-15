
from __future__ import annotations

import math

PLUGIN_ACTIVE_W = 1e-3


def lifecycle_scale(age_s: float, lifetime_s: float, enabled: bool = True) -> tuple[float, str] | None:
    if age_s < 0.0:
        return 0.0, "resting"
    if age_s > lifetime_s:
        return None
    if not enabled:
        return 1.0, "stable"
    ratio = age_s / lifetime_s
    if ratio < 0.25:
        return ratio / 0.25, "growing"
    if ratio < 0.75:
        return 1.0, "stable"
    return max(0.0, 1.0 - (ratio - 0.75) / 0.25), "fading"


def _radial_constants(r1r2: float) -> tuple[float, float, float, float]:
    if r1r2 < 0.1950:
        return 1.5352, 2.5826, -0.0113, 0.0008
    if r1r2 < 0.3050:
        return 1.5265, 3.6054, -0.0176, 0.0005
    if r1r2 < 0.4150:
        return 1.4866, 4.8354, -0.0320, 0.0001
    if r1r2 < 0.5250:
        return 1.2042, 7.7904, 0.0848, 0.0001
    if r1r2 < 0.6350:
        return 0.8816, 13.9720, 0.3404, 0.0001
    if r1r2 < 0.7450:
        return 0.7067, 23.9940, 0.5689, 0.0002
    return 0.6189, 42.7970, 0.7157, 0.0001


def thermal_w(
    x: float, y: float, z: float,
    tx: float, ty: float, zi: float, wi0: float,
    age_s: float, lifetime_s: float, lifecycle_enabled: bool = True,
) -> tuple[float, str] | None:
    life = lifecycle_scale(age_s, lifetime_s, lifecycle_enabled)
    if life is None:
        return None
    scale, phase = life
    if age_s < 0.0:
        return 0.0, phase
    wi = wi0 * scale
    if z < 0.0 or z > zi:
        return 0.0, phase
    zzi = z / zi
    dist = math.hypot(x - tx, y - ty)
    rbar = 0.102 * zzi ** (1.0 / 3.0) * (1.0 - 0.25 * zzi) * zi
    r2 = max(10.0, rbar)
    rr2 = dist / r2
    if rr2 > 2.0:
        return 0.0, phase
    r1r2 = (0.0011 * r2 + 0.14) if r2 < 600.0 else 0.8
    r1 = r1r2 * r2
    w_bar = wi * zzi ** (1.0 / 3.0) * (1.0 - 1.1 * zzi)
    w_peak = (3.0 * w_bar * (r2 ** 3 - r2 ** 2 * r1)) / (r2 ** 3 - r1 ** 3) if r2 > r1 else 0.0
    ka, kb, kc, kd = _radial_constants(r1r2)
    ws = 1.0 / (1.0 + abs(ka * (rr2 + kc)) ** kb) + kd * rr2
    ws = max(0.0, ws)
    w1 = (math.pi / 6.0) * math.sin(math.pi * rr2) if (dist > r1 and rr2 <= 2.0) else 0.0
    swd = 2.5 * (zzi - 0.5) if 0.5 < zzi < 0.9 else 0.0
    w_d = min(0.0, swd * w1) if 0.5 < zzi < 0.9 else 0.0
    return ws * w_peak + w_d, phase


def group_w(x: float, y: float, z: float, sim_t: float, columns: list[dict], zi: float,
            lifecycle_enabled: bool = True) -> tuple[float, str | None]:
    for col in columns:
        birth = col.get("birth_sim_s")
        if birth is None:
            continue
        result = thermal_w(
            x, y, z, float(col["east_m"]), float(col["north_m"]), zi, float(col["wi_m_s"]),
            sim_t - float(birth), float(col["lifetime_s"]), lifecycle_enabled,
        )
        if result is None:
            continue
        w, _phase = result
        if abs(w) > PLUGIN_ACTIVE_W:
            return w, str(col["id"])
    return 0.0, None
