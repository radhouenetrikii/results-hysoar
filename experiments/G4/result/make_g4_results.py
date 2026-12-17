
from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from pyulog import ULog

ROOT = Path("/home/radhouene/Documents/results_vf/experiments/G4")
RUNS = ROOT / "_archive_runs_20261009"
OUT = ROOT / "result"
FIG = OUT / "figures"
REPORT_FIG = Path(
    "/home/radhouene/Downloads/hysoar_vf/experiments_and_results/figures/g4"
)

STATES = ["glide", "thermal_weak", "exit_turn"]
STATE_TAG = {"glide": "GLIDE", "thermal_weak": "THERMAL", "exit_turn": "EXIT"}
STATE_FR = {
    "glide": "plané rectiligne",
    "thermal_weak": "loiter en plané",
    "exit_turn": "transition loiter–plané",
}
STATE_TITLE = {
    "glide": "plané\nrectiligne",
    "thermal_weak": "loiter\nen plané",
    "exit_turn": "transition\nloiter–plané",
}
RAMPS = ["R0", "R1", "R2"]
RAMP_S = {"R0": 0.0, "R1": 1.0, "R2": 2.0}
REPS = [1, 2, 3, 4, 5]
FLOOR_M = 100.0
STOP_SEQ = 66
WINDOW_S = 10.0
STABLE_REF_START_S = 8.0
STABLE_REF_END_S = 10.0
RAMP_FIG_END_S = 5.0
STABLE_REAL_START_S = 3.5
STABLE_REAL_END_S = 5.0
PWM_OUTPUT_MIN = 0.0
PWM_OUTPUT_MAX = 1600.0
STABLE_HOLD_S = 0.5
STABLE_REL_TOL = 0.05
STABLE_CMD_ABS_TOL = 0.02
STABLE_THR_PCT_ABS_TOL = 2.0

STATE_COLOR = {"glide": "#1f77b4", "thermal_weak": "#2ca02c", "exit_turn": "#9467bd"}
RAMP_COLOR = {"R0": "#1f77b4", "R1": "#ff7f0e", "R2": "#d62728"}
MODE_NAMES = {0: "OFF", 1: "plané", 3: "loiter"}

_TERM_DIR = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
for _name in (
    "texgyretermes-regular.otf",
    "texgyretermes-italic.otf",
    "texgyretermes-bold.otf",
    "texgyretermes-bolditalic.otf",
):
    _p = _TERM_DIR / _name
    if _p.is_file():
        font_manager.fontManager.addfont(str(_p))

FIG_WIDTH_IN = 6.25
_PT = 11.0

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "Times"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": _PT,
        "axes.titlesize": _PT,
        "axes.labelsize": _PT,
        "legend.fontsize": 0.85 * _PT,
        "xtick.labelsize": 0.9 * _PT,
        "ytick.labelsize": 0.9 * _PT,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.35,
    }
)


def run_dir(state: str, ramp: str, rep: int) -> Path:
    return RUNS / f"G4_SITL_{STATE_TAG[state]}_{ramp}_RUN_{rep:02d}"


def fnum(x, default=None):
    if x is None or x == "":
        return default
    try:
        return float(x)
    except ValueError:
        return default


def truth(x) -> bool:
    return str(x).lower() in ("true", "1", "yes")


def load_metrics(state: str, ramp: str, rep: int) -> dict:
    path = run_dir(state, ramp, rep) / "metrics.csv"
    row = next(csv.DictReader(path.open(encoding="utf-8")))
    row["rep"] = rep
    for key in (
        "fw_glide_ramp_t_s",
        "fw_soar_v_ent_m_s",
        "t_entry_s",
        "entry_alt_m",
        "t_floor_s",
        "t_mode_s",
        "t_thrust_s",
        "t_thrust_cmd_s",
        "t_recovery_s",
        "altitude_min_m",
        "floor_loss_m",
        "v_min_m_s",
        "pitch_max_deg",
        "roll_at_floor_deg",
        "seq_before",
        "seq_after",
        "nav_waypoints_advanced",
        "mode_changes",
    ):
        row[key] = fnum(row.get(key))
    if row.get("t_recovery_s") is None:
        row["t_recovery_s"] = row.get("t_thrust_cmd_s")
    row["valid"] = truth(row.get("valid"))
    row["success"] = truth(row.get("success", row.get("valid")))
    row["continuity"] = truth(row.get("continuity"))
    row["penultimate_reached"] = truth(row.get("penultimate_reached"))
    row["seq_regressed"] = truth(row.get("seq_regressed"))
    row["safety_exit_before_floor"] = truth(row.get("safety_exit_before_floor"))
    row["in_turn_at_floor"] = truth(row.get("in_turn_at_floor"))
    row["good_waypoint"] = row["continuity"] and not row["seq_regressed"]
    return row


def all_metrics() -> list[dict]:
    return [load_metrics(s, r, n) for s in STATES for r in RAMPS for n in REPS]


def cell(rows: list[dict], state: str, ramp: str) -> list[dict]:
    return [row for row in rows if row["state"] == state and row["ramp"] == ramp]


def med_iqr(vals) -> tuple[float | None, float | None, float | None]:
    v = np.array([x for x in vals if x is not None and math.isfinite(float(x))], dtype=float)
    if len(v) == 0:
        return None, None, None
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def has_floor(row: dict) -> bool:
    value = row.get("t_floor_s")
    return value is not None and math.isfinite(float(value))


def finite_vals(vals) -> list[float]:
    out = []
    for value in vals:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def bootstrap_median_ci(x: np.ndarray, n_boot: int = 20000, seed: int = 4100) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(seed)
    x = np.asarray([v for v in x if v is not None and math.isfinite(float(v))], dtype=float)
    if len(x) == 0:
        return None, None
    meds = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def fmt(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return f"{x:.{nd}f}"


def fr(x, nd=2) -> str:
    return fmt(x, nd).replace(".", ",")


def med_iqr_tex(vals, nd=2) -> str:
    m, q1, q3 = med_iqr(vals)
    if m is None:
        return "—"
    return f"{fr(m, nd)} [{fr(q1, nd)}--{fr(q3, nd)}]"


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


def pitch_deg(attitude: dict) -> np.ndarray:
    w, x, y, z = (attitude[f"q[{index}]"].astype(float) for index in range(4))
    return np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))


def ulog_file(run: Path) -> Path:
    real = next((p for p in run.glob("*.ulg") if not p.is_symlink()), None)
    return real if real is not None else run / "flight.ulg"


def topic(ulog: ULog, name: str) -> dict:
    matches = [data.data for data in ulog.data_list if data.name == name and data.multi_id == 0]
    if not matches:
        raise RuntimeError(f"ULog has no {name}")
    return matches[0]


def load_series(state: str, ramp: str, rep: int, metrics: dict) -> dict:
    run = run_dir(state, ramp, rep)
    ulog = ULog(
        str(ulog_file(run)),
        [
            "vehicle_local_position",
            "vehicle_thrust_setpoint",
            "airspeed_validated",
            "vehicle_attitude",
            "autosoaring_status",
            "mission_result",
        ],
    )
    local = topic(ulog, "vehicle_local_position")
    thrust = topic(ulog, "vehicle_thrust_setpoint")
    air = topic(ulog, "airspeed_validated")
    att = topic(ulog, "vehicle_attitude")
    soar = topic(ulog, "autosoaring_status")
    mission = topic(ulog, "mission_result")
    t0 = ulog.start_timestamp + int(metrics["t_floor_s"] * 1e6)

    def rel(ts):
        return (np.asarray(ts, dtype=np.int64) - t0) / 1e6

    return {
        "state": state,
        "ramp": ramp,
        "rep": rep,
        "metrics": metrics,
        "lp_t": rel(local["timestamp"]),
        "alt": -local["z"].astype(float),
        "thr_t": rel(thrust["timestamp"]),
        "thr": thrust["xyz[0]"].astype(float),
        "air_t": rel(air["timestamp"]),
        "cas": air["calibrated_airspeed_m_s"].astype(float),
        "att_t": rel(att["timestamp"]),
        "pitch": pitch_deg(att),
        "soar_t": rel(soar["timestamp"]),
        "effective": soar["soaring_mode_effective"].astype(int),
        "seq_t": rel(mission["timestamp"]),
        "seq": mission["seq_current"].astype(int),
        "t_mode": metrics["t_mode_s"],
        "t_rec": metrics["t_recovery_s"],
    }


def figure_chronology(rows: list[dict]):
    def hold(t, y, tmin, tmax):
        t = np.asarray(t, dtype=float)
        y = np.asarray(y)
        if not len(t):
            return t, y
        left = tmin if t[0] <= tmin else t[0]
        right = tmax if t[-1] >= tmax else t[-1]
        t = np.concatenate(([left], t, [right]))
        y = np.concatenate(([y[0]], y, [y[-1]]))
        m = (t >= tmin - 1e-6) & (t <= tmax + 1e-6)
        return t[m], y[m]

    series = []
    for state in STATES:
        row = next((item for item in cell(rows, state, "R2") if has_floor(item)), None)
        series.append(None if row is None else load_series(state, "R2", int(row["rep"]), row))
    tmin, tmax = -55.0, 35.0
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 8.6))
    gs = GridSpec(6, 3, figure=fig, hspace=0.22, wspace=0.16, height_ratios=[1.15, 0.85, 0.95, 0.95, 0.85, 0.9])
    fig.suptitle(
        "G4 — récupération au plancher, rampe nominale R2 = 2 s (RUN_01)\n"
        "A = franchissement de $h_{\\min}$ · B = mode effectif OFF · C = commande de poussée $>0{,}05$",
        fontsize=0.85 * _PT,
    )
    axes = [[fig.add_subplot(gs[i, j]) for i in range(6)] for j in range(3)]
    for j in range(3):
        for i in range(1, 6):
            axes[j][i].sharex(axes[j][0])
    for j, s in enumerate(series):
        a = axes[j]
        if s is None:
            a[0].set_title(STATE_TITLE[STATES[j]] + "\n(pas de plancher)")
            continue
        ev = [
            (0.0, "#ff7f0e", "A"),
            (s["t_mode"], "#e41a1c", "B"),
            (s["t_rec"], "#9467bd", "C"),
        ]
        m_alt = (s["lp_t"] >= tmin) & (s["lp_t"] <= tmax)
        a[0].plot(s["lp_t"][m_alt], s["alt"][m_alt], color="#2ca02c", lw=1.0)
        a[0].axhline(FLOOR_M, color="#555555", ls=":", lw=0.9)
        m_thr = (s["thr_t"] >= tmin) & (s["thr_t"] <= tmax)
        a[1].plot(s["thr_t"][m_thr], s["thr"][m_thr], color="#e377c2", lw=0.9)
        a[1].axhline(0.05, color="#999999", ls=":", lw=0.8)
        m_air = (s["air_t"] >= tmin) & (s["air_t"] <= tmax)
        a[2].plot(s["air_t"][m_air], s["cas"][m_air], color=STATE_COLOR[s["state"]], lw=1.0)
        a[2].axhline(10.0, color="#555555", ls=":", lw=0.8)
        m_att = (s["att_t"] >= tmin) & (s["att_t"] <= tmax)
        a[3].plot(s["att_t"][m_att], s["pitch"][m_att], color="#8c564b", lw=0.9)
        mt, my = hold(s["soar_t"], s["effective"], tmin, tmax)
        a[4].step(mt, my, where="post", color="#555555", lw=1.2)
        a[4].set_yticks([0, 1, 3])
        a[4].set_yticklabels(["OFF", "plané", "loiter"])
        a[4].set_ylim(-0.4, 3.6)
        if j > 0:
            a[4].tick_params(labelleft=False)
        qt, qy = hold(s["seq_t"], s["seq"], tmin, tmax)
        a[5].step(qt, qy, where="post", color="#8c564b", lw=1.1)
        s["_win"] = {
            "alt": s["alt"][m_alt],
            "thr": s["thr"][m_thr],
            "cas": s["cas"][m_air],
            "pitch": s["pitch"][m_att],
            "seq": qy,
        }
        for i, ax in enumerate(a):
            ax.set_xlim(tmin, tmax)
            marks(ax, ev, labels=(i == 0))
            if i < 5:
                ax.tick_params(labelbottom=False)
        a[0].set_title(STATE_TITLE[s["state"]])
        if j == 1:
            a[5].set_xlabel(r"$t=0$ : plancher (s)")
        if j == 0:
            for ax, lab in zip(
                a,
                [
                    "Altitude (m)",
                    "Commande\nde poussée",
                    "CAS (m/s)",
                    "Tangage (°)",
                    "Mode\neffectif",
                    "Waypoint",
                ],
            ):
                ax.set_ylabel(lab)
    present = [s for s in series if s is not None]
    if present:
        alt_lim = padded_ylim([v for s in present for v in s["_win"]["alt"]], include=(FLOOR_M,))
        thr_lim = padded_ylim([v for s in present for v in s["_win"]["thr"]], include=(0.0, 0.05), lower=-0.05)
        cas_lim = padded_ylim([v for s in present for v in s["_win"]["cas"]], include=(10.0,))
        pit_lim = padded_ylim([v for s in present for v in s["_win"]["pitch"]])
        seq_lim = padded_ylim([v for s in present for v in s["_win"]["seq"]], include=(0.0, float(STOP_SEQ)))
        for j, s in enumerate(series):
            if s is None:
                continue
            axes[j][0].set_ylim(*alt_lim)
            axes[j][1].set_ylim(*thr_lim)
            axes[j][2].set_ylim(*cas_lim)
            axes[j][3].set_ylim(*pit_lim)
            axes[j][5].set_ylim(*seq_lim)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.88, bottom=0.07)
    save(fig, "g4_chronologie")


_SERIES_LIGHT_CACHE: dict[tuple[str, str, int], dict] = {}


def load_series_light(state: str, ramp: str, rep: int, metrics: dict) -> dict:
    cache_key = (state, ramp, rep)

    if cache_key in _SERIES_LIGHT_CACHE:
        return _SERIES_LIGHT_CACHE[cache_key]

    run = run_dir(state, ramp, rep)
    ulog = ULog(
        str(ulog_file(run)),
        [
            "vehicle_thrust_setpoint",
            "actuator_outputs",
            "airspeed_validated",
            "vehicle_attitude",
        ],
    )
    thrust = topic(ulog, "vehicle_thrust_setpoint")
    outputs = topic(ulog, "actuator_outputs")
    air = topic(ulog, "airspeed_validated")
    att = topic(ulog, "vehicle_attitude")
    t0 = ulog.start_timestamp + int(metrics["t_floor_s"] * 1e6)

    def rel(ts):
        return (np.asarray(ts, dtype=np.int64) - t0) / 1e6

    pwm = np.nan_to_num(outputs["output[0]"].astype(float), nan=0.0)
    throttle_pct_real = np.clip(
        100.0 * (pwm - PWM_OUTPUT_MIN) / (PWM_OUTPUT_MAX - PWM_OUTPUT_MIN),
        0.0,
        100.0,
    )
    result = {
        "thr_t": rel(thrust["timestamp"]),
        "thr": np.nan_to_num(thrust["xyz[0]"].astype(float), nan=0.0),
        "pwm_t": rel(outputs["timestamp"]),
        "throttle_pct_real": throttle_pct_real,
        "air_t": rel(air["timestamp"]),
        "cas": air["calibrated_airspeed_m_s"].astype(float),
        "att_t": rel(att["timestamp"]),
        "pitch": pitch_deg(att),
    }
    _SERIES_LIGHT_CACHE[cache_key] = result
    return result


def stable_value_and_time(
    time_s: np.ndarray,
    values: np.ndarray,
    *,
    absolute_tolerance: float,
    ref_start: float = STABLE_REF_START_S,
    ref_end: float = STABLE_REF_END_S,
) -> tuple[float | None, float | None]:
    t = np.asarray(time_s, dtype=float)
    y = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    reference_mask = (
        (t >= ref_start)
        & (t <= ref_end)
        & np.isfinite(y)
    )

    if not np.any(reference_mask):
        return None, None

    stable_value = float(np.median(y[reference_mask]))
    tolerance = max(abs(stable_value) * STABLE_REL_TOL, absolute_tolerance)
    inside = (
        (t >= 0.0)
        & (t <= ref_end)
        & np.isfinite(y)
        & (np.abs(y - stable_value) <= tolerance)
    )
    interval_start = None
    previous_t = None

    for sample_t, sample_inside in zip(t, inside):
        if not sample_inside:
            interval_start = None
            previous_t = None
            continue

        if interval_start is None or (previous_t is not None and sample_t - previous_t > 0.25):
            interval_start = float(sample_t)

        previous_t = float(sample_t)

        if previous_t - interval_start >= STABLE_HOLD_S:
            return stable_value, interval_start

    return stable_value, None


def augment_propulsion_metrics(rows: list[dict]) -> None:
    for row in rows:
        if not has_floor(row):
            continue

        series = load_series_light(row["state"], row["ramp"], int(row["rep"]), row)
        cmd_stable, t_cmd_stable = stable_value_and_time(
            series["thr_t"], series["thr"], absolute_tolerance=STABLE_CMD_ABS_TOL
        )
        throttle_pct_stable, t_throttle_stable = stable_value_and_time(
            series["pwm_t"],
            series["throttle_pct_real"],
            absolute_tolerance=STABLE_THR_PCT_ABS_TOL,
            ref_start=STABLE_REAL_START_S,
            ref_end=STABLE_REAL_END_S,
        )
        row.update(
            {
                "thrust_cmd_stable": cmd_stable,
                "t_thrust_cmd_stable_s": t_cmd_stable,
                "throttle_pct_stable": throttle_pct_stable,
                "t_throttle_pct_stable_s": t_throttle_stable,
            }
        )


def _interp_on(grid: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    order = np.argsort(t)
    t, y = t[order], y[order]
    _, uniq = np.unique(t, return_index=True)
    t, y = t[uniq], y[uniq]
    out = np.full_like(grid, np.nan, dtype=float)
    inside = (grid >= t[0]) & (grid <= t[-1])
    out[inside] = np.interp(grid[inside], t, y)
    return out


def figure_courbes_rampes(rows: list[dict]):
    tmin, tmax = -0.4, RAMP_FIG_END_S
    grid = np.arange(tmin, tmax + 1e-9, 0.02)
    cache: dict[tuple, dict] = {}
    for state in STATES:
        for ramp in RAMPS:
            for rep in REPS:
                m = next(r for r in cell(rows, state, ramp) if r["rep"] == rep)
                if not has_floor(m):
                    cache[(state, ramp, rep)] = None
                    print(f"skip {STATE_TAG[state]} {ramp} RUN_{rep:02d} (no floor)", flush=True)
                    continue
                cache[(state, ramp, rep)] = load_series_light(state, ramp, rep, m)
                print(f"loaded {STATE_TAG[state]} {ramp} RUN_{rep:02d}", flush=True)

    fig, axes = plt.subplots(4, 3, figsize=(FIG_WIDTH_IN, 7.8), sharex=True)
    fig.suptitle(
        "G4 — courbes de rampe au plancher ($t=0$ : franchissement de $h_{\\min}$)\n"
        "Traits fins : 5 répétitions ; trait épais : médiane. "
        f"Gaz réel stable : médiane entre {STABLE_REAL_START_S:g} et {STABLE_REAL_END_S:g} s.",
        fontsize=0.85 * _PT,
    )
    ylabs = ["Commande\nde poussée", "Gaz réel (%)", "Tangage (°)", "CAS (m/s)"]
    keys = [
        ("thr_t", "thr"),
        ("pwm_t", "throttle_pct_real"),
        ("att_t", "pitch"),
        ("air_t", "cas"),
    ]
    collected = [[] for _ in keys]
    for j, state in enumerate(STATES):
        for i, (tk, yk) in enumerate(keys):
            ax = axes[i, j]
            for ramp in RAMPS:
                stacked = []
                for rep in REPS:
                    s = cache.get((state, ramp, rep))
                    if s is None:
                        continue
                    yi = _interp_on(grid, s[tk], s[yk])
                    stacked.append(yi)
                    collected[i].extend(yi[np.isfinite(yi)].tolist())
                    ax.plot(grid, yi, color=RAMP_COLOR[ramp], lw=0.7, alpha=0.28, zorder=2)
                if stacked:
                    med = np.nanmedian(np.vstack(stacked), axis=0)
                    ax.plot(grid, med, color=RAMP_COLOR[ramp], lw=1.7, zorder=4, label=f"{ramp} = {RAMP_S[ramp]:.0f} s")
            ax.axvline(0.0, color="#ff7f0e", ls="--", lw=0.9, zorder=3)
            if i == 1:
                ax.axvspan(
                    STABLE_REAL_START_S,
                    STABLE_REAL_END_S,
                    color="#777777",
                    alpha=0.08,
                    zorder=1,
                )
            if i == 0:
                ax.axhline(0.05, color="#999999", ls=":", lw=0.8)
                ax.axvline(1.0, color=RAMP_COLOR["R1"], ls=":", lw=0.8, alpha=0.8)
                ax.axvline(2.0, color=RAMP_COLOR["R2"], ls=":", lw=0.8, alpha=0.8)
            ax.set_xlim(tmin, tmax)
            if j == 0:
                ax.set_ylabel(ylabs[i])
            if i == 0:
                ax.set_title(STATE_TITLE[state])
            if i == 3:
                ax.set_xlabel(r"$t=0$ : plancher (s)")
            if i < 3:
                ax.tick_params(labelbottom=False)
        axes[0, 0].legend(loc="upper right", framealpha=0.92, ncol=1)
    thrust_lim = padded_ylim(collected[0], include=(0.0, 0.05), lower=-0.05)
    throttle_lim = padded_ylim(collected[1], include=(0.0,), lower=0.0, upper=100.0)
    pitch_lim = padded_ylim(collected[2])
    cas_lim = padded_ylim(collected[3], include=(10.0,))
    for j in range(3):
        axes[0, j].set_ylim(*thrust_lim)
        axes[1, j].set_ylim(*throttle_lim)
        axes[2, j].set_ylim(*pitch_lim)
        axes[3, j].set_ylim(*cas_lim)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.86, bottom=0.08, hspace=0.28, wspace=0.16)
    save(fig, "g4_courbes_rampes")


def figure_rampes(rows: list[dict]):
    specs = [
        ("t_recovery_s", r"Délai commande de poussée (s)"),
        ("floor_loss_m", r"Perte sous $h_{\min}$ (m)"),
        ("pitch_max_deg", r"Tangage max (°)"),
        ("v_min_m_s", r"$V_{\min}$ (m/s)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(FIG_WIDTH_IN, 3.5))
    rng = np.random.default_rng(4)
    for ax, (key, ylab) in zip(axes, specs):
        xt, xl = [], []
        for si, state in enumerate(STATES):
            for ri, ramp in enumerate(RAMPS):
                x = si * 4 + ri
                vals = np.array(finite_vals(row[key] for row in cell(rows, state, ramp)), dtype=float)
                if len(vals):
                    jit = rng.uniform(-0.12, 0.12, len(vals))
                    ax.scatter(
                        x + jit,
                        vals,
                        color=RAMP_COLOR[ramp],
                        s=22,
                        zorder=3,
                        edgecolor="white",
                        lw=0.5,
                    )
                    ax.hlines(np.median(vals), x - 0.32, x + 0.32, color="black", lw=1.4, zorder=4)
                xt.append(x)
                xl.append(f"{ramp}\n{STATE_FR[state].replace('transition ', '')}\nn={len(vals)}")
        ax.set_xticks(xt)
        ax.set_xticklabels(xl, fontsize=0.55 * _PT)
        ax.set_ylabel(ylab)
        extra = []
        if key == "v_min_m_s":
            extra.extend((8.0, 10.0))
        if key == "floor_loss_m":
            extra.append(0.0)
        all_vals = [row[key] for row in rows]
        ax.set_ylim(*padded_ylim(all_vals, include=extra, lower=0.0 if key != "pitch_max_deg" else None))
        if key == "v_min_m_s":
            ax.axhline(10.0, color="#555555", ls=":", lw=0.9)
            ax.axhline(8.0, color="#d62728", ls=":", lw=0.9)
        if key == "floor_loss_m":
            ax.axhline(0.0, color="#999999", ls=":", lw=0.7)
    axes[0].legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=RAMP_COLOR["R0"], label="R0 = 0 s"),
            plt.Line2D([], [], marker="o", ls="", color=RAMP_COLOR["R1"], label="R1 = 1 s"),
            plt.Line2D([], [], marker="o", ls="", color=RAMP_COLOR["R2"], label="R2 = 2 s"),
            plt.Line2D([], [], color="black", lw=1.4, label="médiane"),
        ],
        loc="upper left",
        fontsize=6.3,
        framealpha=0.92,
    )
    fig.suptitle(
        "G4 — points individuels. $n$ = effectif mesurable par cellule (sans plancher : exclus).",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "g4_rampes")


def write_csvs(rows: list[dict]) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = [
        "id",
        "state",
        "ramp",
        "rep",
        "valid",
        "success",
        "exclusion",
        "t_entry_s",
        "entry_alt_m",
        "t_floor_s",
        "t_mode_s",
        "t_thrust_cmd_s",
        "t_recovery_s",
        "thrust_cmd_stable",
        "t_thrust_cmd_stable_s",
        "throttle_pct_stable",
        "t_throttle_pct_stable_s",
        "altitude_min_m",
        "floor_loss_m",
        "v_min_m_s",
        "pitch_max_deg",
        "roll_at_floor_deg",
        "in_turn_at_floor",
        "seq_before",
        "seq_after",
        "nav_waypoints_advanced",
        "seq_regressed",
        "continuity",
        "penultimate_reached",
        "mode_changes",
        "good_waypoint",
        "fw_glide_ramp_t_s",
    ]
    with (OUT / "g4_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(cols)
        for row in rows:
            writer.writerow(
                [
                    (str(row[c]).lower() if isinstance(row.get(c), bool) else (fmt(row[c], 3) if isinstance(row.get(c), float) else row.get(c, "")))
                    for c in cols
                ]
            )
    summary = []
    for state in STATES:
        for ramp in RAMPS:
            rs = cell(rows, state, ramp)
            rec = {
                "state": state,
                "ramp": ramp,
                "n": len(rs),
                "valid": sum(r["valid"] for r in rs),
                "success": sum(r["success"] for r in rs),
                "continuity": sum(r["continuity"] for r in rs),
                "penultimate": sum(r["penultimate_reached"] for r in rs),
                "good_wp": sum(r["good_waypoint"] for r in rs),
            }
            rec["measurable"] = sum(has_floor(r) for r in rs)
            for key in (
                "t_recovery_s",
                "t_mode_s",
                "thrust_cmd_stable",
                "t_thrust_cmd_stable_s",
                "throttle_pct_stable",
                "t_throttle_pct_stable_s",
                "altitude_min_m",
                "floor_loss_m",
                "v_min_m_s",
                "pitch_max_deg",
            ):
                xs = [r[key] for r in rs]
                m, q1, q3 = med_iqr(xs)
                rec[key] = m
                rec[key + "_q1"] = q1
                rec[key + "_q3"] = q3
                lo, hi = bootstrap_median_ci(np.array(finite_vals(xs), dtype=float))
                rec[key + "_ci_lo"] = lo
                rec[key + "_ci_hi"] = hi
            summary.append(rec)
    with (OUT / "g4_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        for rec in summary:
            writer.writerow({k: (fmt(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})
    paired = []
    for state in STATES:
        for key in ("t_recovery_s", "floor_loss_m", "pitch_max_deg", "v_min_m_s"):
            r2s, r0s = cell(rows, state, "R2"), cell(rows, state, "R0")
            diffs = []
            for left, right in zip(r2s, r0s):
                a, b = left.get(key), right.get(key)
                if a is None or b is None:
                    continue
                if math.isfinite(float(a)) and math.isfinite(float(b)):
                    diffs.append(float(a) - float(b))
            if not diffs:
                continue
            d = np.array(diffs, dtype=float)
            lo, hi = bootstrap_median_ci(d)
            paired.append(
                {
                    "state": state,
                    "metric": key,
                    "n_pairs": len(d),
                    "median_R2_minus_R0": float(np.median(d)),
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    paired_fields = ["state", "metric", "n_pairs", "median_R2_minus_R0", "ci_lo", "ci_hi"]
    with (OUT / "g4_paired.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=paired_fields)
        writer.writeheader()
        for rec in paired:
            writer.writerow({k: (fmt(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})
    return summary


def copy_to_report():
    REPORT_FIG.mkdir(parents=True, exist_ok=True)
    for path in list(FIG.glob("g4_*.pdf")) + list(FIG.glob("g4_*.png")):
        shutil.copy2(path, REPORT_FIG / path.name)


def print_tables(rows: list[dict], summary: list[dict]):
    print("=== TABLEAU PRINCIPAL ===")
    print("État | Rampe | n mesurable | t_rec | alt min | Vmin | WP | mission")
    for rec in summary:
        rs = cell(rows, rec["state"], rec["ramp"])
        print(
            f"{STATE_FR[rec['state']]} | {rec['ramp']}={RAMP_S[rec['ramp']]:.0f}s | "
            f"{rec['measurable']}/{rec['n']} | "
            f"{med_iqr_tex([r['t_recovery_s'] for r in rs], 3)} | "
            f"{med_iqr_tex([r['altitude_min_m'] for r in rs], 2)} | "
            f"{med_iqr_tex([r['v_min_m_s'] for r in rs], 2)} | "
            f"{rec['good_wp']}/{rec['n']} | {rec['penultimate']}/{rec['n']}"
        )
    n_valid = sum(r["valid"] for r in rows)
    n_success = sum(r["success"] for r in rows)
    n_floor = sum(has_floor(r) for r in rows)
    print(f"n={len(rows)} valid={n_valid} success={n_success} measurable_floor={n_floor}")
    print("continuity", sum(r["continuity"] for r in rows), "penultimate", sum(r["penultimate_reached"] for r in rows))
    print("=== ROULIS AU PLANCHER (preuve de virage, pas l'état YAML) ===")
    for state in STATES:
        rs = [r for r in rows if r["state"] == state]
        print(
            STATE_FR[state],
            "roll",
            med_iqr_tex([r.get("roll_at_floor_deg") for r in rs], 1),
            "in_turn",
            sum(r.get("in_turn_at_floor") for r in rs),
            "/",
            len(rs),
        )
    print("=== PAIRED R2-R0 ===")
    for rec in csv.DictReader((OUT / "g4_paired.csv").open()):
        print(rec)
    print("=== RUNS ===")
    for row in rows:
        print(
            row["id"],
            "t_rec",
            fmt(row["t_recovery_s"], 3),
            "t_mode",
            fmt(row["t_mode_s"], 3),
            "alt",
            fmt(row["altitude_min_m"], 2),
            "vmin",
            fmt(row["v_min_m_s"], 2),
            "pitch",
            fmt(row["pitch_max_deg"], 1),
            "seq",
            (
                f"{int(row['seq_before'])}->{int(row['seq_after'])}"
                if (
                    row.get("seq_before") is not None
                    and row.get("seq_after") is not None
                    and math.isfinite(float(row["seq_before"]))
                    and math.isfinite(float(row["seq_after"]))
                )
                else "-"
            ),
        )


def verify_firmware_or_exit() -> None:
    import subprocess
    import sys

    verify = Path("/home/radhouene/Documents/results_vf/G4/verify_g4_firmware.py")
    verified = subprocess.run([sys.executable, str(verify)], capture_output=True, text=True)
    print(verified.stdout, flush=True)
    if verified.returncode:
        print(verified.stderr, flush=True)
        raise SystemExit(verified.returncode)


def main(copy_report: bool = False, verify_firmware: bool = True):
    if verify_firmware:
        verify_firmware_or_exit()

    rows = all_metrics()
    missing_floor = [r["id"] for r in rows if not has_floor(r)]
    invalid = [r["id"] for r in rows if not r["valid"]]
    print(f"valid={sum(r['valid'] for r in rows)}/{len(rows)} success={sum(r['success'] for r in rows)}/{len(rows)} "
          f"measurable_floor={len(rows) - len(missing_floor)}/{len(rows)}")
    if invalid:
        print("experimentally invalid (kept out of medians if no floor):", invalid)
    if missing_floor:
        print("no measurable floor:", missing_floor)
    augment_propulsion_metrics(rows)
    summary = write_csvs(rows)
    figure_chronology(rows)
    figure_courbes_rampes(rows)
    figure_rampes(rows)
    if copy_report:
        copy_to_report()
    print_tables(rows, summary)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--curves", action="store_true")
    parser.add_argument("--copy-report", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--skip-firmware-verify", action="store_true")
    args, _ = parser.parse_known_args()
    RUNS = args.runs_dir
    _SERIES_LIGHT_CACHE.clear()
    if args.curves:
        if not args.skip_firmware_verify:
            verify_firmware_or_exit()
        rows = all_metrics()
        augment_propulsion_metrics(rows)
        figure_courbes_rampes(rows)
        if args.copy_report:
            copy_to_report()
    else:
        main(
            copy_report=args.copy_report,
            verify_firmware=not args.skip_firmware_verify,
        )
