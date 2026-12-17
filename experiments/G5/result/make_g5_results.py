
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from pyulog import ULog

ROOT = Path("/home/radhouene/Documents/results_vf/experiments/G5")
RUNS = ROOT / "runs"
OUT = ROOT / "result"
DATA_OUT = OUT
FIG_OFFICIAL = OUT / "figures"
FIG_PROVISIONAL = OUT / "figures_provisional"
FIG = FIG_OFFICIAL
REPORT_FIG = Path(
    "/home/radhouene/Downloads/HySoar___architecture_hybride_pour_le_vol_à_voile_autonome_sécurisé_d_UAV_à_voilure_fixe_avec_requêtes_de_mode_d_un_ordinateur_de_bord_et_exécution_na(5)/Figures/g5"
)
G5 = Path("/home/radhouene/Documents/results_vf/G5")
PLAN = Path("/home/radhouene/Documents/results_vf/waypoints.plan")
sys.path.insert(0, str(G5))

ARCH_DATA = {"A1": "A1", "A2": "A3"}
ARCH_NAME = {"A1": "A1 Offboard", "A3": "A2 HySoar"}
ARCH_COLOR = {"A1": "#1f77b4", "A3": "#d62728"}
FAULTS = ["F1", "F2", "F3"]
FAULT_NAME = {"F1": "F1 perte totale 30 s", "F2": "F2 intermittence 6×(2,5+3,0) s", "F3": "F3 arrêt définitif"}
TRIPLETS = [1, 2, 3, 4, 5]

WINDOW_S = 60.0
PENULTIMATE_SEQ = 26
V_MIN_FLOOR = 11.0
ROLL_ABS_MAX = 55.0
PITCH_ABS_MAX = 20.0
ALT_WINDOW = (400.0, 520.0)
V_STALL = 8.0
V_GUARD = 8.8

NAV_MISSION = 3
NAV_LOITER = 4
NAV_OFFBOARD = 14
NAV_TAKEOFF = 17
NAV_NAMES = {2: "POSCTL", 3: "MISSION", 4: "HOLD", 5: "RTL", 14: "OFFBOARD", 17: "TAKEOFF", 18: "LAND"}
PHASE_GLIDE = 1
SOURCE_WATCHDOG = 1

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


def arch_tag(arch: str) -> str:
    return "A2" if arch == "A3" else arch


def run_dir(arch: str, fault: str, triplet: int) -> Path:
    data = "A1" if arch == "A1" else "A2"
    return RUNS / f"G5_SITL_{data}_{fault}_RUN_T{triplet:02d}"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ulog_path(run: Path) -> tuple[Path, str]:
    archived = run / "flight.ulg"
    note = "archived_flight.ulg"
    if archived.is_file():
        for line in (run / "metadata.yaml").read_text().splitlines():
            if line.startswith("ulog_source:"):
                src = Path(line.split(":", 1)[1].strip())
                if src.is_file() and src.resolve() != archived.resolve():
                    if file_sha256(archived) != file_sha256(src):
                        note = "archived_flight.ulg_differs_from_ulog_source"
                    else:
                        note = "archived_flight.ulg_matches_ulog_source"
                break
        return archived, note
    for line in (run / "metadata.yaml").read_text().splitlines():
        if line.startswith("ulog_source:"):
            p = Path(line.split(":", 1)[1].strip())
            if p.is_file():
                return p, "fallback_ulog_source"
    raise FileNotFoundError(f"no ULog for {run}")


def fnum(x, default=None):
    if x is None or x == "":
        return default
    try:
        v = float(x)
    except ValueError:
        return default
    return v if math.isfinite(v) else default


def is_finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))


def metadata(run: Path) -> dict:
    out = {}
    for line in (run / "metadata.yaml").read_text().splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def companion_events(run: Path) -> list[dict]:
    rows = list(csv.DictReader((run / "companion_events.csv").open()))
    for r in rows:
        r["t_us"] = int(round(float(r["t_s"]) * 1e6))
    return rows


def first_event(events: list[dict], name: str) -> int | None:
    return next((e["t_us"] for e in events if e["event"] == name), None)


def ll_to_ne(lat, lon, lat0, lon0):
    north = (np.asarray(lat) - lat0) * 111_320.0
    east = (np.asarray(lon) - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    return north, east


def nav_runs(t: np.ndarray, nav: np.ndarray) -> list[tuple[int, int]]:
    out = []
    for ti, v in zip(t, nav):
        if not out or out[-1][1] != int(v):
            out.append((int(ti), int(v)))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact_two_sided(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def bootstrap_median_ci(x: np.ndarray, n_boot: int = 20000, seed: int = 5100) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    meds = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


class Run:
    def __init__(self, arch: str, fault: str, triplet: int):
        self.arch, self.fault, self.triplet = arch, fault, triplet
        self.dir = run_dir(arch, fault, triplet)
        self.id = self.dir.name
        self.meta = metadata(self.dir)
        self.events = companion_events(self.dir)
        self.metrics = next(csv.DictReader((self.dir / "metrics.csv").open()))
        self.status = (self.dir / "run_status.txt").read_text().split()[0] if (self.dir / "run_status.txt").is_file() else ""
        ulg, self.ulog_note = ulog_path(self.dir)
        self.ulog_file = ulg
        self.ulog_sha256 = file_sha256(ulg)
        self.log = ULog(str(ulg))
        actual = self.meta.get("fault_time_actual_us", "").strip()
        requested = self.meta.get("fault_time_requested_us", "").strip()
        self.t_fault = int(actual or requested)
        self.t_restore = None
        if fault in ("F1", "F2"):
            self.t_restore = first_event(self.events, "fault_pattern_end")
        self.t_obs_start = self.t_restore if self.t_restore is not None else self.t_fault
        self.t_obs_end = self.t_obs_start + int(WINDOW_S * 1e6)
        self._load_series()
        self._analyze()

    def ds(self, name):
        try:
            return self.log.get_dataset(name).data
        except (KeyError, IndexError, ValueError):
            return None

    def rel(self, t):
        return (np.asarray(t, dtype=np.float64) - self.t_fault) / 1e6

    def _load_series(self):
        vs = self.ds("vehicle_status")
        self.nav_t = vs["timestamp"].astype(np.int64)
        self.nav = vs["nav_state"].astype(int)
        air = self.ds("airspeed_validated")
        self.air_t = air["timestamp"].astype(np.int64)
        self.cas = air["calibrated_airspeed_m_s"]
        lp = self.ds("vehicle_local_position")
        self.lp_t = lp["timestamp"].astype(np.int64)
        self.alt = -lp["z"]
        self.north, self.east = lp["x"], lp["y"]
        sp = self.ds("vehicle_thrust_setpoint")
        if sp is not None and np.isfinite(sp["xyz[0]"]).any():
            self.mot_t = sp["timestamp"].astype(np.int64)
            self.thr = sp["xyz[0]"]
        else:
            mot = self.ds("actuator_motors")
            self.mot_t = mot["timestamp"].astype(np.int64)
            self.thr = np.nan_to_num(mot["control[0]"], nan=0.0)
        if self.arch == "A1":
            link = self.ds("offboard_control_mode")
        else:
            link = self.ds("autosoaring_control")
        self.link_t = link["timestamp"].astype(np.int64) if link is not None else np.array([], dtype=np.int64)
        st = self.ds("autosoaring_status")
        if st is not None:
            self.st_t = st["timestamp"].astype(np.int64)
            self.st_phase = st["fmu_soaring_phase"].astype(int)
            self.st_src = st["source"].astype(int)
        else:
            self.st_t = np.array([], dtype=np.int64)
            self.st_phase = self.st_src = np.array([], dtype=int)
        mr = self.ds("mission_result")
        if mr is not None and self.arch == "A3":
            self.seq_t = mr["timestamp"].astype(np.int64)
            self.seq = mr["seq_current"].astype(int)
        else:
            self.seq_t, self.seq = self._a1_seq_from_setpoint()

    def _a1_seq_from_setpoint(self):
        from common.offboard_path import GlobalMission

        gp = self.ds("vehicle_global_position")
        t0 = first_event(self.events, "survey_started")
        if gp is None or t0 is None:
            return np.array([], dtype=np.int64), np.array([], dtype=int)
        t = gp["timestamp"].astype(np.int64)
        t_stop = self.t_fault if self.fault == "F3" else int(t[-1])
        keep = (t >= t0) & (t <= t_stop)
        t, lat, lon = t[keep][::5], gp["lat"][keep][::5], gp["lon"][keep][::5]
        mission = GlobalMission(MISSION_POINTS_FULL, capture_only=True)
        mission.index = 1
        mission.skip_passed(float(lat[0]), float(lon[0]))
        seq = np.empty(len(t), dtype=int)
        for i, (la, lo) in enumerate(zip(lat, lon)):
            seq[i] = mission.update(float(la), float(lo), stop_at_seq=PENULTIMATE_SEQ)[3]
        return t, seq

    def _analyze(self):
        m = self.metrics
        self.exclusion = (m.get("exclusion") or self.meta.get("exclusion_reason") or "").strip()
        if self.exclusion in ("", "null", "None"):
            self.exclusion = ""
        ended = any(
            e["event"] in (
                "mission_last_waypoint_reached",
                "global_mission_finished",
                "offboard_mission_abandoned",
                "observation_done",
            )
            for e in self.events
        )
        self.valid = m.get("valid") == "true" and self.status in ("COMPLETE", "")
        if not ended and self.status == "COMPLETE":
            self.exclusion = (self.exclusion + "; missing_end_event").strip("; ")

        self.t_detect = fnum(m["t_detect"])
        self.t_mode = fnum(m["t_mode"])
        self.t_thrust = fnum(m["t_thrust"])
        self.vmin_during = fnum(m.get("Vmin"))
        self.alt_loss_during = fnum(m.get("alt_loss"))
        self.roll_max_during = fnum(m.get("roll_max"))
        self.pitch_max_during = fnum(m.get("pitch_max"))
        self.vmin_obs60 = fnum(m.get("Vmin_obs"))
        self.alt_loss_obs60 = fnum(m.get("alt_loss_obs"))
        self.roll_max_obs60 = fnum(m.get("roll_max_obs"))
        self.pitch_max_obs60 = fnum(m.get("pitch_max_obs"))
        self.vmin60 = self.vmin_obs60
        self.alt_loss = self.alt_loss_obs60
        self.roll_max = self.roll_max_obs60
        self.pitch_max = self.pitch_max_obs60

        before = self.link_t[self.link_t <= self.t_fault]
        self.last_msg_gap = (self.t_fault - int(before[-1])) / 1e6 if len(before) else None
        self.t_detect_last = (
            None if self.t_detect is None or self.last_msg_gap is None else self.t_detect + self.last_msg_gap
        )

        t_end_fault = self.t_restore if self.t_restore else self.t_fault + int(WINDOW_S * 1e6)
        w = (self.air_t >= self.t_fault) & (self.air_t <= t_end_fault)
        self.vmin_fault = float(np.nanmin(self.cas[w])) if np.any(w) else float("nan")
        self.cas_fault = float(self.cas[np.argmin(np.abs(self.air_t - self.t_fault))])
        self.alt_fault = float(self.alt[np.argmin(np.abs(self.lp_t - self.t_fault))])
        w_during_alt = (self.lp_t >= self.t_fault) & (self.lp_t <= t_end_fault)
        self.alt_min_during = (
            float(np.min(self.alt[w_during_alt])) if np.any(w_during_alt) else float("nan")
        )
        self.alt_max_during = (
            float(np.max(self.alt[w_during_alt])) if np.any(w_during_alt) else float("nan")
        )
        w_obs = (self.lp_t >= self.t_obs_start) & (self.lp_t <= self.t_obs_end)
        self.alt_min_obs60 = float(np.min(self.alt[w_obs])) if np.any(w_obs) else float("nan")
        self.alt_max_obs60 = float(np.max(self.alt[w_obs])) if np.any(w_obs) else float("nan")
        self.alt_min60 = self.alt_min_obs60

        win = (self.nav_t >= self.t_fault) & (self.nav_t <= self.t_obs_end)
        runs = nav_runs(self.nav_t[win], self.nav[win])
        self.nav_sequence = [NAV_NAMES.get(v, str(v)) for _, v in runs]
        self.mode_changes = max(0, len(runs) - 1)

        glide_t = first_event(self.events, "glide_started") or (self.t_fault - 30_000_000)
        pre = (self.nav_t >= glide_t) & (self.nav_t < self.t_fault)
        self.false_mode_transitions = 0
        self.false_watchdog_samples = 0
        self.false_nav_departures = 0
        if self.arch == "A1":
            self.false_mode_transitions = int(np.sum(np.diff(np.r_[NAV_OFFBOARD, self.nav[pre]]) != 0))
        else:
            pre_st = (self.st_t >= glide_t) & (self.st_t < self.t_fault) & (self.st_src == SOURCE_WATCHDOG)
            self.false_watchdog_samples = int(np.sum(pre_st))
            self.false_nav_departures = int(np.sum(self.nav[pre] != NAV_MISSION))
        self.false_triggers = (
            self.false_mode_transitions
            if self.arch == "A1"
            else self.false_watchdog_samples
        )

        self.t_back = None
        if self.t_restore is not None and self.arch == "A1":
            silent_last = [e["t_us"] for e in self.events if e["event"] == "restored"]
            if silent_last:
                last_restored = silent_last[-1]
                hit2 = self.nav_t[(self.nav_t >= last_restored) & (self.nav == NAV_OFFBOARD)]
                self.t_back = (int(hit2[0]) - last_restored) / 1e6 if len(hit2) else None

        self.t_restored_events = [e["t_us"] for e in self.events if e["event"] == "restored"]
        self.t_silent_events = [e["t_us"] for e in self.events if e["event"] in ("silent", "killed")]

        self.penultimate_t = first_event(self.events, "mission_last_waypoint_reached")
        self.abandon_t = first_event(self.events, "offboard_mission_abandoned")
        self.abandoned = self.abandon_t is not None
        self.mission_done = self.penultimate_t is not None
        self.path_objective_reached = self.mission_done
        self.final_nav = NAV_NAMES.get(int(self.nav[-1]), str(int(self.nav[-1])))
        self.end_event = (
            "mission_last_waypoint_reached"
            if self.mission_done
            else ("offboard_mission_abandoned" if self.abandoned else "none")
        )
        obs = (self.nav_t >= self.t_fault + 5_000_000) & (self.nav_t <= self.t_obs_end)
        self.nav_after_fault = sorted({NAV_NAMES.get(int(v), str(int(v))) for v in self.nav[obs]})

        self.fallback = self.t_mode is not None
        self.thrust_ok = self.t_thrust is not None

        def _attitude_ok(roll, pitch):
            if is_finite(roll) and is_finite(pitch):
                return roll <= ROLL_ABS_MAX and pitch <= PITCH_ABS_MAX
            return None

        def _alt_in_band(alt_min, alt_max):
            if not (is_finite(alt_min) and is_finite(alt_max)):
                return None
            return ALT_WINDOW[0] <= alt_min and alt_max <= ALT_WINDOW[1]

        self.attitude_ok_during = _attitude_ok(self.roll_max_during, self.pitch_max_during)
        self.attitude_ok_obs60 = _attitude_ok(self.roll_max_obs60, self.pitch_max_obs60)
        self.attitude_ok = (
            True
            if self.attitude_ok_during is True and self.attitude_ok_obs60 is True
            else (
                False
                if self.attitude_ok_during is False or self.attitude_ok_obs60 is False
                else None
            )
        )
        self.alt_ok_during = _alt_in_band(self.alt_min_during, self.alt_max_during)
        self.alt_ok_obs60 = _alt_in_band(self.alt_min_obs60, self.alt_max_obs60)
        self.alt_ok = (
            True
            if self.alt_ok_during is True and self.alt_ok_obs60 is True
            else (
                False
                if self.alt_ok_during is False or self.alt_ok_obs60 is False
                else None
            )
        )
        self.vmin_during_ok = is_finite(self.vmin_during) and self.vmin_during >= V_MIN_FLOOR
        self.vmin_obs60_ok = is_finite(self.vmin_obs60) and self.vmin_obs60 >= V_MIN_FLOOR
        self.vmin60_ok = self.vmin_obs60_ok
        self.vfault_ok = is_finite(self.vmin_fault) and self.vmin_fault >= V_MIN_FLOOR
        self.safety_frozen = (
            self.fallback
            and self.thrust_ok
            and self.attitude_ok is True
            and self.alt_ok is True
            and self.vmin_during_ok
            and self.vmin_obs60_ok
        )
        self.vmin_obs_above_guard = is_finite(self.vmin_obs60) and self.vmin_obs60 > V_GUARD
        self.vmin_during_above_guard = is_finite(self.vmin_during) and self.vmin_during > V_GUARD
        self.guard_both = bool(self.vmin_during_above_guard and self.vmin_obs_above_guard)
        self.safety_ctrl = False

        if self.fault == "F3":
            self.continuity = self.mission_done and not self.abandoned
        elif self.arch == "A1":
            self.continuity = self.mission_done and self.t_back is not None
        else:
            self.continuity = self.mission_done and self.nav_sequence == ["MISSION"]
        self.t_to_penultimate = (self.penultimate_t - self.t_fault) / 1e6 if self.penultimate_t else None

        self.continuity_label = self._continuity_label()

    def _continuity_label(self) -> str:
        if self.continuity and self.t_to_penultimate is not None:
            return f"WP26 +{self.t_to_penultimate:.0f} s"
        parts = [f"mode={self.final_nav}", f"event={self.end_event}"]
        if self.abandoned:
            parts.append("abandon")
        elif not self.mission_done:
            parts.append("WP26 non atteint")
        return ", ".join(parts)


def load_runs() -> list[Run]:
    out = []
    for arch in ("A1", "A3"):
        for fault in FAULTS:
            for t in TRIPLETS:
                out.append(Run(arch, fault, t))
    return out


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
            x, y, letter, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
            fontweight="bold", color=color,
            bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=color, lw=0.8), zorder=4,
        )
        used.append((x, y))


def link_signal(r: Run, t_grid_s: np.ndarray) -> np.ndarray:
    period = 0.6 if r.arch == "A3" else 0.3
    lt = r.rel(r.link_t)
    idx = np.searchsorted(lt, t_grid_s, side="right") - 1
    ok = idx >= 0
    age = np.full(len(t_grid_s), np.inf)
    age[ok] = t_grid_s[ok] - lt[idx[ok]]
    out = (age <= period).astype(float)
    out[~ok] = np.nan
    return out


def shade_link_off(ax, r: Run, tmin, tmax):
    for s in r.t_silent_events:
        nxt = [x for x in r.t_restored_events if x > s]
        e = nxt[0] if nxt else None
        x0 = (s - r.t_fault) / 1e6
        x1 = (e - r.t_fault) / 1e6 if e else tmax
        ax.axvspan(max(x0, tmin), min(x1, tmax), color="#bdbdbd", alpha=0.35, zorder=0, lw=0)


def chronology(fault: str, triplet: int, runs: dict, tmin: float, tmax: float, name: str, title: str):
    pair = [runs[("A1", fault, triplet)], runs[("A3", fault, triplet)]]
    fig = plt.figure(figsize=(10.5, 9.6))
    gs = GridSpec(6, 2, figure=fig, hspace=0.12, wspace=0.10, height_ratios=[0.6, 1.0, 0.9, 1.0, 1.0, 0.9])
    fig.suptitle(title, fontsize=10)
    axes = [[fig.add_subplot(gs[i, j]) for i in range(6)] for j in range(2)]
    for j in range(2):
        for i in range(1, 6):
            axes[j][i].sharex(axes[j][0])
    for j, r in enumerate(pair):
        a = axes[j]
        grid = np.arange(tmin, tmax, 0.05)
        t_back_abs = None
        if r.t_back is not None:
            ref = r.t_restored_events[-1] if (r.arch == "A1" and r.t_restored_events) else r.t_restore
            t_back_abs = (ref - r.t_fault) / 1e6 + r.t_back
        restore_s = (r.t_restore - r.t_fault) / 1e6 if r.t_restore else None
        ev = [
            (0.0, "#ff7f0e", "A"),
            (r.t_detect, "#e41a1c", "B"),
            (r.t_thrust, "#9467bd", "C"),
            (restore_s, "#2ca02c", "D"),
        ]
        if r.penultimate_t and (r.penultimate_t - r.t_fault) / 1e6 < tmax:
            ev.append(((r.penultimate_t - r.t_fault) / 1e6, "#17becf", "E"))

        a[0].step(grid, link_signal(r, grid), where="post", color="#333333", lw=1.1)
        a[0].set_ylim(-0.2, 1.3)
        a[0].set_yticks([0, 1])
        a[0].set_yticklabels(["perdu", "OK"])

        nt = r.rel(r.nav_t)
        code = {NAV_MISSION: 2, NAV_OFFBOARD: 2, NAV_LOITER: 1, NAV_TAKEOFF: 0}
        y = np.array([code.get(int(v), 0) for v in r.nav])
        a[1].step(nt, y, where="post", color="#555555", lw=1.3, label="nav_state PX4")
        if r.arch == "A3" and len(r.st_t):
            st = r.rel(r.st_t)
            a[1].step(st, np.where(r.st_phase == PHASE_GLIDE, 3, 2) + 0.08, where="post", color=ARCH_COLOR["A3"],
                      lw=1.1, label="phase HySoar")
        if r.arch == "A1":
            g0 = (first_event(r.events, "glide_started") - r.t_fault) / 1e6
            off_t = r.rel(r.nav_t)
            glide_y = np.where((off_t >= g0) & (r.nav == NAV_OFFBOARD), 3.08, np.nan)
            a[1].plot(off_t, glide_y, color=ARCH_COLOR["A1"], lw=1.6, label="plané Offboard")
        a[1].set_yticks([1, 2, 3])
        a[1].set_yticklabels(["HOLD", "OFFBOARD" if r.arch == "A1" else "MISSION", "plané"])
        a[1].set_ylim(0.5, 3.6)
        a[1].legend(loc="lower right", fontsize=6.5, framealpha=0.9)

        a[2].plot(r.rel(r.mot_t), r.thr, color="#e377c2", lw=0.9)
        a[2].axhline(0.05, color="#999999", ls=":", lw=0.8)
        a[2].set_ylim(-0.05, 1.05)

        a[3].plot(r.rel(r.air_t), r.cas, color=ARCH_COLOR[r.arch], lw=1.0, label="CAS")
        a[3].axhline(V_GUARD, color="#d62728", ls=":", lw=0.9, label=r"$V_{\mathrm{guard}}$ 8,8 m/s")
        a[3].set_ylim(5.5, 16.5)
        a[3].legend(loc="upper right", fontsize=6.5, framealpha=0.9, ncol=3)

        a[4].plot(r.rel(r.lp_t), r.alt, color="#2ca02c", lw=1.0)
        a[4].axhline(ALT_WINDOW[0], color="#999999", ls=":", lw=0.8)
        a[4].axhline(ALT_WINDOW[1], color="#999999", ls=":", lw=0.8)
        a[4].set_ylim(280, 530)

        a[5].step(r.rel(r.seq_t), r.seq, where="post", color="#8c564b", lw=1.1)
        a[5].set_ylim(0, 28)
        a[5].text(
            0.01, 0.9,
            "progression reconstruite (non preuve)" if r.arch == "A1" else "mission_result.seq_current",
            transform=a[5].transAxes, fontsize=6.5, va="top", color="#8c564b",
        )
        t_log_end = (int(r.lp_t[-1]) - r.t_fault) / 1e6
        if r.abandoned and t_log_end < tmax:
            for ax in a[1:]:
                ax.axvspan(t_log_end, tmax, color="white", alpha=1.0, zorder=2, lw=0)
            a[3].text(
                (t_log_end + tmax) / 2, 13.0,
                f"fin d'essai\nmode={r.final_nav}\n{r.end_event}",
                ha="center", va="center", fontsize=7.5, color="#d62728", zorder=5,
            )

        for i, ax in enumerate(a):
            shade_link_off(ax, r, tmin, tmax)
            ax.set_xlim(tmin, tmax)
            marks(ax, ev, labels=(i == 0))
            if i < 5:
                ax.tick_params(labelbottom=False)
            if j == 1:
                ax.tick_params(labelleft=(i in (1,)))
        a[0].set_title(ARCH_NAME[r.arch] + f" — T{triplet:02d}")
        a[5].set_xlabel(r"$t=0$ : début de la faute (s)")
        if j == 0:
            for ax, lab in zip(a, ["Lien", "Mode", "Poussée", "CAS (m/s)", "Altitude (m)", "Waypoint"]):
                ax.set_ylabel(lab)
        else:
            for ax in a[2:]:
                ax.tick_params(labelleft=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.06)
    save(fig, name)


def figure_panorama(runs: dict):
    order = [(a, f, t) for f in FAULTS for a in ("A1", "A3") for t in TRIPLETS]
    n = len(order)
    fig, ax = plt.subplots(figsize=(10.5, 0.22 * n + 1.6))
    tmin, tmax = -32.0, 100.0
    colors = {"glide": "#9ecae1", "nominal": "#a1d99b", "hold": "#fc9272", "fallback": "#fdae6b"}
    for i, key in enumerate(order):
        r = runs[key]
        y = n - 1 - i
        grid = np.arange(tmin, tmax, 0.1)
        nav = r.nav[np.clip(np.searchsorted(r.nav_t, grid * 1e6 + r.t_fault, side="right") - 1, 0, None)]
        if r.arch == "A3" and len(r.st_t):
            ph = r.st_phase[np.clip(np.searchsorted(r.st_t, grid * 1e6 + r.t_fault, side="right") - 1, 0, None)]
        else:
            ph = None
        g0 = ((first_event(r.events, "glide_started") or r.t_fault) - r.t_fault) / 1e6
        state = []
        t_log_end = (int(r.nav_t[-1]) - r.t_fault) / 1e6
        for k, (tt, nv) in enumerate(zip(grid, nav)):
            if tt > t_log_end:
                s = "none"
            elif nv == NAV_LOITER:
                s = "hold"
            elif r.arch == "A1":
                s = "glide" if tt >= g0 else "nominal"
            else:
                if ph[k] == PHASE_GLIDE:
                    s = "glide"
                else:
                    off_link = any(
                        (sv - r.t_fault) / 1e6 <= tt < (([x for x in r.t_restored_events if x > sv] or [np.inf])[0] - r.t_fault) / 1e6
                        for sv in r.t_silent_events
                    )
                    s = "fallback" if off_link else "nominal"
            state.append(s)
        start = 0
        for k in range(1, len(grid) + 1):
            if k == len(grid) or state[k] != state[start]:
                if state[start] == "none":
                    start = k
                    continue
                ax.broken_barh([(grid[start], grid[k - 1] - grid[start] + 0.1)], (y - 0.38, 0.76),
                               facecolors=colors[state[start]], lw=0)
                start = k
        for s in r.t_silent_events:
            nxt = [x for x in r.t_restored_events if x > s]
            x0 = (s - r.t_fault) / 1e6
            x1 = (nxt[0] - r.t_fault) / 1e6 if nxt else tmax
            ax.plot([x0, min(x1, tmax)], [y - 0.42, y - 0.42], color="#333333", lw=1.6, solid_capstyle="butt")
        if r.t_thrust is not None:
            ax.plot(r.t_thrust, y, marker="|", color="#7b3294", ms=8, mew=1.6)
        if r.penultimate_t and (r.penultimate_t - r.t_fault) / 1e6 < tmax:
            ax.plot((r.penultimate_t - r.t_fault) / 1e6, y, marker="*", color="#08519c", ms=6)
        verdict = r.continuity_label
        ax.text(tmax + 1.0, y, verdict, va="center", fontsize=6.0, fontweight="bold",
                color="#2ca02c" if r.continuity else "#d62728")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{ARCH_NAME[a].split()[0]}-{f}-T{t:02d}" for a, f, t in reversed(order)], fontsize=6.5)
    for k in range(1, 6):
        ax.axhline(n - 5 * k - 0.5, color="#666666", lw=0.8 if k % 2 else 1.4)
    ax.set_xlim(tmin, tmax)
    ax.set_ylim(-0.7, n - 0.3)
    ax.text(tmax + 1.0, n - 0.1, "fin", fontsize=6.5, fontweight="bold", va="bottom")
    ax.set_xlabel(r"$t=0$ : début de la faute (s)")
    ax.grid(axis="y", visible=False)
    handles = [
        Patch(color=colors["glide"], label="plané (consigne compagnon)"),
        Patch(color=colors["fallback"], label="repli motorisé HySoar (AUTO_MISSION)"),
        Patch(color=colors["hold"], label="repli PX4 HOLD (failsafe Offboard)"),
        Patch(color=colors["nominal"], label="navigation motorisée (OFFBOARD / MISSION)"),
        plt.Line2D([], [], color="#333333", lw=1.6, label="lien coupé"),
        plt.Line2D([], [], color="#7b3294", marker="|", ls="", ms=8, mew=1.6, label="poussée > 0,05"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=6.8, framealpha=0.95)
    ax.set_title(f"G5 — panorama des {n} missions (5 triplets × 2 architectures × 3 fautes)")
    save(fig, "g5_all_runs")


def figure_delays(runs: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=False)
    specs = [
        ("t_detect", "t_detect_last", "Détection (s)", "a) Détection de la perte de lien"),
        ("t_thrust", None, "Poussée > 0,05 (s)", "b) Rétablissement de la poussée"),
    ]
    rng = np.random.default_rng(7)
    n_shown = []
    for ax, (k, k2, ylab, title) in zip(axes, specs):
        xt, xl = [], []
        for fi, f in enumerate(FAULTS):
            for ai, a in enumerate(("A1", "A3")):
                x = fi * 3 + ai
                rs = [runs[(a, f, t)] for t in TRIPLETS if runs[(a, f, t)].valid]
                vals = np.array(
                    [getattr(r, k) for r in rs if is_finite(getattr(r, k))],
                    dtype=float,
                )
                n_shown.append(len(vals))
                if len(vals) == 0:
                    xt.append(x)
                    xl.append(f"{arch_tag(a)}\n{f}\nn=0")
                    continue
                jit = rng.uniform(-0.12, 0.12, len(vals))
                ax.scatter(x + jit, vals, color=ARCH_COLOR[a], s=22, zorder=3, edgecolor="white", lw=0.5)
                ax.hlines(np.median(vals), x - 0.3, x + 0.3, color="black", lw=1.4, zorder=4)
                if k2:
                    v2 = np.array(
                        [getattr(r, k2) for r in rs if is_finite(getattr(r, k2))],
                        dtype=float,
                    )
                    if len(v2) == len(vals):
                        ax.scatter(
                            x + jit, v2,
                            facecolor="none", edgecolor=ARCH_COLOR[a], s=22, zorder=3, lw=0.9,
                        )
                xt.append(x)
                xl.append(f"{arch_tag(a)}\n{f}\nn={len(vals)}")
        ax.set_xticks(xt)
        ax.set_xticklabels(xl, fontsize=7.5)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_ylim(0, 2.4)
        if k == "t_detect":
            ax.axhline(1.0, color=ARCH_COLOR["A1"], ls=":", lw=0.9)
            ax.axhline(2.0, color=ARCH_COLOR["A3"], ls=":", lw=0.9)
            ax.text(-0.45, 1.03, "COM_OF_LOSS_T = 1 s", fontsize=6.5, color=ARCH_COLOR["A1"], ha="left", va="bottom")
            ax.text(-0.45, 2.06, "watchdog HySoar = 2 s", fontsize=6.5, color=ARCH_COLOR["A3"], ha="left", va="bottom")
            ax.legend(
                handles=[
                    plt.Line2D([], [], marker="o", ls="", color="#555555", label="depuis le début de la faute"),
                    plt.Line2D([], [], marker="o", ls="", mfc="none", color="#555555", label="depuis le dernier message reçu"),
                    plt.Line2D([], [], color="black", lw=1.4, label="médiane"),
                ],
                loc="lower left", fontsize=6.5, framealpha=0.92,
            )
    n_note = f"n par cellule = vols valides (effectifs affichés ; min={min(n_shown) if n_shown else 0})"
    fig.suptitle(f"G5 — délais de réaction PX4 (points individuels, {n_note})", fontsize=10)
    fig.tight_layout()
    save(fig, "g5_delais")


def figure_proportions(runs: dict):
    crit = [
        ("fallback", "Repli"),
        ("guard_both", "Indicateur\n" + r"$V>V_{\mathrm{guard}}$"),
        ("continuity", "Conti-\nnuité"),
        ("mission_done", "WP 26"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    w = 0.38
    for ax, f in zip(axes, FAULTS):
        notes = []
        for ai, a in enumerate(("A1", "A3")):
            rs = [runs[(a, f, t)] for t in TRIPLETS]
            valid_rs = [r for r in rs if r.valid]
            n = len(valid_rs)
            invalid = [r for r in rs if not r.valid]
            if invalid:
                notes.append(f"{arch_tag(a)}: {len(invalid)} invalide(s)")
            if n == 0:
                continue
            ks = []
            for c, _ in crit:
                if c == "mission_done":
                    ks.append(sum(bool(r.mission_done) for r in valid_rs))
                else:
                    ks.append(sum(getattr(r, c) is True for r in valid_rs))
            xs = np.arange(len(crit)) + (ai - 0.5) * w
            p = np.array(ks, dtype=float) / n
            lo = np.array([wilson(k, n)[0] for k in ks])
            hi = np.array([wilson(k, n)[1] for k in ks])
            ax.bar(xs, p, width=w, color=ARCH_COLOR[a], alpha=0.85, label=ARCH_NAME[a])
            ax.errorbar(xs, p, yerr=[p - lo, hi - p], fmt="none", ecolor="black", lw=0.8, capsize=2)
            for x, k in zip(xs, ks):
                ax.text(x, 1.06, f"{k}/{n}", ha="center", fontsize=6.3)
        ax.set_xticks(np.arange(len(crit)))
        ax.set_xticklabels([c[1] for c in crit], fontsize=7)
        ax.set_ylim(0, 1.15)
        title = FAULT_NAME[f]
        if notes:
            title += "\n(" + "; ".join(notes) + ")"
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("Proportion sur vols valides (IC Wilson 95 %)")
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.92)
    fig.suptitle(
        r"G5 — repli, indicateur $V>V_{\mathrm{guard}}$, continuité et WP 26",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "g5_proportions")


def figure_envelope(runs: dict):
    obs60_lab = "F1/F2 : après restauration ;\nF3 : après arrêt"
    specs = [
        ("cas_fault", "CAS au début\nde la faute (m/s)"),
        ("vmin_during", "Vmin pendant\nla faute (m/s)"),
        ("vmin_obs60", f"Vmin 60 s\n({obs60_lab}) (m/s)"),
        ("alt_loss_obs60", f"Perte d'altitude 60 s\n({obs60_lab}) (m)"),
        ("roll_max_obs60", f"|roulis| max 60 s\n({obs60_lab}) (°)"),
    ]
    fig, axes = plt.subplots(1, len(specs), figsize=(11.2, 3.6))
    for ax, (k, lab) in zip(axes, specs):
        panel_ns = []
        for fi, f in enumerate(FAULTS):
            pairs = []
            for t in TRIPLETS:
                a1, a3 = runs[("A1", f, t)], runs[("A3", f, t)]
                if not (a1.valid and a3.valid):
                    continue
                v1, v3 = getattr(a1, k), getattr(a3, k)
                if is_finite(v1) and is_finite(v3):
                    pairs.append((v1, v3))
            panel_ns.append(len(pairs))
            x0, x1 = fi - 0.18, fi + 0.18
            for v1, v3 in pairs:
                ax.plot([x0, x1], [v1, v3], color="#bbbbbb", lw=0.7, zorder=1)
            if pairs:
                a1v = [p[0] for p in pairs]
                a3v = [p[1] for p in pairs]
                ax.scatter([x0] * len(a1v), a1v, color=ARCH_COLOR["A1"], s=14, zorder=3)
                ax.scatter([x1] * len(a3v), a3v, color=ARCH_COLOR["A3"], s=14, zorder=3)
        if "vmin" in k or k == "cas_fault":
            ax.axhline(V_GUARD, color="#d62728", ls=":", lw=0.9)
            ax.set_ylim(5.5, 16.5)
        if k == "roll_max_obs60":
            ax.axhline(ROLL_ABS_MAX, color="#555555", ls=":", lw=0.9)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{f}\nn={n}" for f, n in zip(FAULTS, panel_ns)], fontsize=7)
        ax.set_title(lab, fontsize=7.5)
    axes[0].legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=ARCH_COLOR["A1"], label="A1"),
            plt.Line2D([], [], marker="o", ls="", color=ARCH_COLOR["A3"], label="A2"),
            plt.Line2D([], [], color="#d62728", ls=":", label=r"$V_{\mathrm{guard}}$ 8,8 m/s"),
        ],
        loc="lower left", fontsize=5.5,
    )
    fig.suptitle(
        "G5 — enveloppe (vols valides appariés) : pendant faute vs 60 s "
        "(F1/F2 : après restauration ; F3 : après arrêt)",
        fontsize=9.5,
    )
    fig.tight_layout()
    save(fig, "g5_enveloppe")


def figure_f3_map(runs: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, a in zip(axes, ("A1", "A3")):
        r = runs[(a, "F3", 1)]
        n, e = r.north, r.east
        rel = r.rel(r.lp_t)
        pts = MISSION_NE_LOCAL
        ax.plot([p[2] for p in pts], [p[1] for p in pts], "o--", color="#bbbbbb", ms=3, lw=0.7, label="mission")
        pre = (rel >= -30) & (rel < 0)
        post = (rel >= 0) & (rel <= WINDOW_S)
        late = rel > WINDOW_S
        ax.plot(e[rel < -30], n[rel < -30], color="#cccccc", lw=0.6)
        ax.plot(e[pre], n[pre], color="#6baed6", lw=1.4, label="plané pré-faute (30 s)")
        ax.plot(e[post], n[post], color=ARCH_COLOR[a], lw=1.4, label="0–60 s après l'arrêt")
        if np.any(late):
            ax.plot(e[late], n[late], color="#31a354", lw=1.0, label="> 60 s (suite mission)")
        i0 = int(np.argmin(np.abs(rel)))
        ax.plot(e[i0], n[i0], marker="X", color="black", ms=8, label="arrêt du compagnon")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("Est (m)")
        ax.set_ylabel("Nord (m)")
        end = r.continuity_label
        ax.set_title(f"{ARCH_NAME[a]} — F3 T01 → {end}", fontsize=8)
        ax.legend(loc="lower right", fontsize=6.5, framealpha=0.9)
    fig.suptitle("G5-F3 — trajectoire horizontale avant et après l'arrêt définitif du processus compagnon", fontsize=10)
    fig.tight_layout()
    save(fig, "g5_f3_trajectoires")


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def write_runs_csv(runs: list[Run]):
    cols = [
        "id", "arch", "fault", "triplet", "valid", "exclusion", "ulog_note", "ulog_sha256",
        "t_detect", "t_detect_last", "last_msg_gap", "t_thrust", "t_back",
        "cas_fault", "vmin_during", "vmin_obs60", "vmin_fault",
        "alt_fault", "alt_loss_during", "alt_loss_obs60",
        "alt_min_during", "alt_max_during", "alt_min_obs60", "alt_max_obs60",
        "roll_max_during", "pitch_max_during", "roll_max_obs60", "pitch_max_obs60",
        "mode_changes", "nav_sequence",
        "false_mode_transitions", "false_watchdog_samples", "false_nav_departures",
        "fallback", "thrust_ok",
        "attitude_ok_during", "attitude_ok_obs60", "attitude_ok",
        "alt_ok_during", "alt_ok_obs60", "alt_ok",
        "vmin_during_ok", "vmin_obs60_ok", "vmin_obs_above_guard", "safety_frozen",
        "continuity", "continuity_label", "mission_done", "path_objective_reached",
        "abandoned", "end_event", "t_to_penultimate", "final_nav",
    ]
    with (DATA_OUT / "g5_runs.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in runs:
            row = []
            for c in cols:
                v = getattr(r, c)
                if isinstance(v, bool):
                    v = str(v).lower()
                elif isinstance(v, float):
                    v = fmt(v, 3)
                elif isinstance(v, list):
                    v = ">".join(v)
                elif v is None:
                    v = ""
                row.append(v)
            w.writerow(row)


def med_iqr(vals):
    v = np.array([x for x in vals if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None, None, None
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def write_summary(runs: dict) -> list[dict]:
    rows = []
    for a in ("A1", "A3"):
        for f in FAULTS:
            rs = [runs[(a, f, t)] for t in TRIPLETS]
            valid_rs = [r for r in rs if r.valid]
            invalid = [r for r in rs if not r.valid]
            row = {
                "arch": a,
                "fault": f,
                "n_planned": len(rs),
                "n_valid": len(valid_rs),
                "synthesis_ok": len(invalid) == 0,
                "invalid_ids": ";".join(r.id for r in invalid),
                "invalid_exclusions": ";".join((r.exclusion or "unspecified") for r in invalid),
            }
            base = valid_rs
            for c in (
                "fallback", "safety_frozen", "continuity", "mission_done",
                "vmin_during_ok", "vmin_obs60_ok", "vmin_obs_above_guard",
                "attitude_ok_during", "attitude_ok_obs60", "attitude_ok",
                "alt_ok_during", "alt_ok_obs60", "alt_ok", "thrust_ok",
            ):
                row[c] = sum(getattr(r, c) is True for r in base)
            for c in (
                "t_detect", "t_detect_last", "t_thrust", "t_back",
                "vmin_during", "vmin_obs60", "vmin_fault", "cas_fault",
                "alt_loss_during", "alt_loss_obs60",
                "roll_max_during", "roll_max_obs60", "pitch_max_obs60",
                "mode_changes", "t_to_penultimate",
            ):
                m, q1, q3 = med_iqr([getattr(r, c) for r in base])
                row[c] = m
                row[c + "_q1"] = q1
                row[c + "_q3"] = q3
            if a == "A1":
                row["false_mode_transitions_sum"] = sum(r.false_mode_transitions for r in base)
                row["false_watchdog_samples_sum"] = ""
            else:
                row["false_mode_transitions_sum"] = ""
                row["false_watchdog_samples_sum"] = sum(r.false_watchdog_samples for r in base)
            rows.append(row)
    with (DATA_OUT / "g5_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (fmt(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def write_paired(runs: dict) -> list[dict]:
    out = []
    metric_keys = (
        "t_detect", "t_detect_last", "t_thrust",
        "vmin_during", "vmin_obs60", "vmin_fault",
        "alt_loss_obs60", "roll_max_obs60",
    )
    for f in FAULTS:
        for k in metric_keys:
            pairs = []
            for t in TRIPLETS:
                a1, a3 = runs[("A1", f, t)], runs[("A3", f, t)]
                if not (a1.valid and a3.valid):
                    continue
                v1, v3 = getattr(a1, k), getattr(a3, k)
                if is_finite(v1) and is_finite(v3):
                    pairs.append(v3 - v1)
            if not pairs:
                continue
            d = np.asarray(pairs, dtype=float)
            lo, hi = bootstrap_median_ci(d)
            out.append({
                "fault": f, "metric": k,
                "median_diff_A3_minus_A1": float(np.median(d)),
                "ci_lo": lo, "ci_hi": hi,
                "n_pos": int(np.sum(d > 0)), "n": len(d),
                "note": "bootstrap_median_ci_paired_valid_only",
            })
        n01 = n10 = 0
        n_pairs = 0
        for t in TRIPLETS:
            a1, a3 = runs[("A1", f, t)], runs[("A3", f, t)]
            if not (a1.valid and a3.valid):
                continue
            n_pairs += 1
            if a3.continuity and not a1.continuity:
                n01 += 1
            elif a1.continuity and not a3.continuity:
                n10 += 1
        out.append({
            "fault": f,
            "metric": "continuity_mcnemar_exact_p",
            "median_diff_A3_minus_A1": mcnemar_exact_two_sided(n01, n10),
            "ci_lo": "",
            "ci_hi": "",
            "n_pos": f"discordant A3-only={n01} A1-only={n10}",
            "n": n_pairs,
            "note": "exact_mcnemar_on_discordant_pairs",
        })
    with (DATA_OUT / "g5_paired.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow({k: (fmt(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return out


def copy_to_report():
    REPORT_FIG.mkdir(parents=True, exist_ok=True)
    for p in FIG.glob("g5_*.pdf"):
        shutil.copy2(p, REPORT_FIG / p.name)
    for p in FIG.glob("g5_*.png"):
        shutil.copy2(p, REPORT_FIG / p.name)


def synthesis_blocked_cells(runs: dict) -> list[dict]:
    blocked = []
    for a in ("A1", "A3"):
        for f in FAULTS:
            rs = [runs[(a, f, t)] for t in TRIPLETS]
            invalid = [r for r in rs if not r.valid]
            if invalid:
                blocked.append({
                    "arch": a,
                    "fault": f,
                    "invalid_ids": ";".join(r.id for r in invalid),
                    "invalid_exclusions": ";".join((r.exclusion or "unspecified") for r in invalid),
                })
    return blocked


def main(copy_report: bool = False, figures_only: bool = False) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    global MISSION_NE_LOCAL, FIG, DATA_OUT
    probe_path, _ = ulog_path(run_dir("A1", "F1", 1))
    probe = ULog(str(probe_path))
    lp = probe.get_dataset("vehicle_local_position").data
    lat0, lon0 = float(lp["ref_lat"][-1]), float(lp["ref_lon"][-1])
    MISSION_NE_LOCAL = []
    for s, la, lo in MISSION_POINTS:
        n, e = ll_to_ne(la, lo, lat0, lon0)
        MISSION_NE_LOCAL.append((s, float(n), float(e)))

    run_list = load_runs()
    runs = {(r.arch, r.fault, r.triplet): r for r in run_list}

    blocked = synthesis_blocked_cells(runs)
    official = len(blocked) == 0
    if official:
        DATA_OUT = OUT
        FIG = FIG_OFFICIAL
        out_tag = "OFFICIAL"
        DATA_OUT.mkdir(parents=True, exist_ok=True)
        for stale in (OUT / "SYNTHESIS_PROVISIONAL.txt",):
            if stale.is_file():
                stale.unlink()
        (OUT / "SYNTHESIS_OK.txt").write_text(
            f"OFFICIAL\nblocked_cells=0\n", encoding="utf-8",
        )
    else:
        DATA_OUT = OUT / "provisional"
        FIG = FIG_PROVISIONAL
        out_tag = "PROVISIONAL"
        DATA_OUT.mkdir(parents=True, exist_ok=True)
        for b in blocked:
            print(
                "SYNTHESIS_BLOCKED", b["arch"], b["fault"],
                b["invalid_ids"], b["invalid_exclusions"],
            )
        print(
            "official generation halted — writing provisional outputs to",
            DATA_OUT, "and", FIG,
            "(result/*.csv and figures/ untouched)",
        )
        (OUT / "SYNTHESIS_PROVISIONAL.txt").write_text(
            "PROVISIONAL\n"
            + "\n".join(
                f"{b['arch']}/{b['fault']}: {b['invalid_ids']} ({b['invalid_exclusions']})"
                for b in blocked
            )
            + "\n",
            encoding="utf-8",
        )
        if copy_report:
            print("refusing --copy-report while synthesis is blocked")
            copy_report = False

    if figures_only:
        print("figures only: official CSV and SYNTHESIS files left unchanged")
    else:
        write_runs_csv(run_list)
        summary = write_summary(runs)
        paired = write_paired(runs)

    title_suffix = "" if official else "\n[PROVISOIRE — synthèse bloquée : répétition invalide]"
    chronology("F1", 1, runs, -35.0, 100.0, "g5_f1_chronologie",
               "G5-F1 — perte totale du lien pendant 30 s (triplet T01)\n"
               "A = début de la faute · B = détection PX4 · C = poussée > 0,05 · D = rétablissement du lien · E = WP 26"
               + title_suffix)
    chronology("F2", 1, runs, -35.0, 100.0, "g5_f2_chronologie",
               "G5-F2 — intermittence 6 × (2,5 s silence + 3,0 s lien) (triplet T01)\n"
               "A = début de la faute · B = première détection · C = poussée > 0,05 · D = fin du motif · E = WP 26"
               + title_suffix)
    chronology("F3", 1, runs, -35.0, 150.0, "g5_f3_chronologie",
               "G5-F3 — arrêt définitif du processus compagnon (triplet T01)\n"
               "A = arrêt (SIGKILL) · B = détection PX4 · C = poussée > 0,05 · E = WP 26"
               + title_suffix)
    figure_panorama(runs)
    figure_delays(runs)
    figure_proportions(runs)
    figure_envelope(runs)
    figure_f3_map(runs)
    if copy_report:
        if not official:
            print("report copy refused (synthesis blocked)")
        else:
            copy_to_report()
            print("copied figures to", REPORT_FIG)
    else:
        print("report copy skipped (pass --copy-report to enable)")

    n_valid = sum(r.valid for r in run_list)
    print("valid", n_valid, "of", len(run_list), "status", out_tag)
    for r in run_list:
        if not r.valid:
            print("INVALID", r.id, r.exclusion or r.status)
    if not figures_only:
        for s in summary:
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
        for p in paired:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}))
    for r in run_list:
        print(
            r.id, ">".join(r.nav_sequence), "back", fmt(r.t_back),
            "ft_mode", r.false_mode_transitions, "ft_wd", r.false_watchdog_samples,
            "final", r.final_nav, "end", r.end_event,
            "t26", fmt(r.t_to_penultimate, 1), "gap", fmt(r.last_msg_gap, 3),
            "ulog", r.ulog_note,
            "safety_frozen", r.safety_frozen,
        )
    return 0 if official else 2


def _mission_points():
    from common.offboard_path import global_points
    from common.qgc_plan import load_mission_items

    return global_points(load_mission_items(PLAN, mission_altitude_m=500.0))


MISSION_POINTS_FULL: list[tuple[int, float, float, float]] = []
MISSION_POINTS: list[tuple[int, float, float]] = []
MISSION_NE_LOCAL: list[tuple[int, float, float]] = []

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copy-report",
        action="store_true",
        help="also copy g5_*.pdf/png into the thesis Figures/g5 folder",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw g5_*.pdf/png without rewriting the official CSV files",
    )
    args = parser.parse_args()
    MISSION_POINTS_FULL = _mission_points()
    MISSION_POINTS = [(s, la, lo) for s, la, lo, _ in MISSION_POINTS_FULL]
    raise SystemExit(main(copy_report=args.copy_report, figures_only=args.figures_only))
