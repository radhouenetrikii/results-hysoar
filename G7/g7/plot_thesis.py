#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import yaml

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from pyulog import ULog

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g7.campaign import EXP_ROOT, run_is_counted
from g7.extract_ulog import (
    CAS_GAP_MAX_US,
    EXIT_NONE,
    MARG_HIGH,
    MODE_OFF,
    MODE_THERMAL_BANK,
    STATUS_GAP_MAX_US,
    ParamTimeline,
    _contiguous_intervals,
    _dataset,
    _guard_eas,
    _quat_roll_rad,
    _reconstruct_guard_at,
)

EXIT_UNDERSPEED = 1
CAMPAIGN_IDS = ("S1-A", "S1-B", "S2", "S3")
PASS, FAIL, INDET = "PASS", "FAIL", "INDETERMINATE"
DELAY_TOL_S = 0.12
THERMAL_REQ_TO_OFF_TOL_S = 2.0
OFFICIAL_CAMPAIGN = Path(__file__).resolve().parent / "official_campaign.yaml"
from g7.freeze import DEFAULT_FREEZE, THERMAL_HOLD_S, load_freeze

OUT = EXP_ROOT / "result"
FIG = OUT / "figures"
TAB = OUT / "tables"

MODE_GLIDE = 1
PHASE_PREPARING = 4
FAIL_S = 0.70
SHORT_S = 0.40
LONG_S = 1.20
STALL = 8.0
MARG_NOM = 1.10

def _parse_metrics(path: Path) -> dict:
    out: dict = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith(" ") or ":" not in line:
            continue
        key, _, rest = line.partition(":")
        key = key.strip()
        if key == "note":
            continue
        val = rest.strip()
        if val in {"", "null", "None", "~"}:
            out[key] = None
        elif val in {"true", "false"}:
            out[key] = val == "true"
        else:
            try:
                out[key] = float(val) if "." in val or "e" in val.lower() else int(val)
            except ValueError:
                out[key] = val
    return out


CAS_COLOR = "#1f77b4"
GUARD_COLOR = "#d62728"
STATUS_GUARD_COLOR = "#7f7f7f"
EXIT_COLOR = "#6a3d9a"
MARK_A = "#ff7f0e"
MARK_B = "#2ca02c"
MARK_C = "#d62728"
MARK_D = "#6a3d9a"


def _fr(value, nd: int = 2, dash: str = "---") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return dash
    return f"{float(value):.{nd}f}".replace(".", ",")


def _tex_num(value, nd: int = 2, dash: str = "---") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return dash
    return f"{float(value):.{nd}f}".replace(".", "{,}")


def _tex_signed(value, nd: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "---"
    sign = "+" if value >= 0 else "-"
    return f"${sign}{_tex_num(abs(value), nd)}$"


def _run_hhmmss(run_id: str) -> str:
    if "T" in run_id and run_id.endswith("Z"):
        stamp = run_id.rsplit("T", 1)[-1].rstrip("Z")
        if len(stamp) >= 6:
            return f"{stamp[0:2]}_{stamp[2:4]}_{stamp[4:6]}"
    return run_id[-8:]


def _expected_vg(bank_deg: float, stall: float = STALL, marg: float = MARG_NOM) -> float:
    load = 1.0 / max(math.cos(math.radians(abs(bank_deg))), 0.25)
    return max(stall, 1.0) * math.sqrt(load) * max(marg, 1.0)


def _first_where(times: np.ndarray, mask: np.ndarray) -> int | None:
    hits = np.where(mask)[0]
    if not len(hits):
        return None
    return int(times[int(hits[0])])


def _sample_at(times: np.ndarray, values: np.ndarray, t_us: int) -> float | None:
    if times is None or len(times) == 0:
        return None
    idx = int(np.searchsorted(times.astype(np.int64), t_us, side="right") - 1)
    if idx < 0:
        return None
    val = float(values[idx])
    return val if math.isfinite(val) else None


def _csv_arrays(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    out: dict[str, np.ndarray] = {}
    for key in rows[0].keys():
        try:
            out[key] = np.array([float(r[key]) if r[key] not in {"", None} else np.nan for r in rows])
        except ValueError:
            out[key] = np.array([r[key] for r in rows], dtype=object)
    return out


def _events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class Flight:

    def __init__(self, run_dir: Path, block: str, index: int):
        self.run_dir = run_dir
        self.block = block
        self.index = index
        self.run_id = run_dir.name
        self.short = _run_hhmmss(self.run_id)
        self.metrics = _parse_metrics(run_dir / "metrics.yaml")
        self.status = _csv_arrays(run_dir / "autosoaring_status.csv")
        self.control = _csv_arrays(run_dir / "autosoaring_control.csv")
        self.changed = _csv_arrays(run_dir / "changed_parameters.csv")
        self.events = _events(run_dir / "g7_events.csv")
        freeze = {}
        if (run_dir / "freeze.yaml").is_file():
            freeze = load_freeze(run_dir / "freeze.yaml")
        mit = freeze.get("mitigation_s1") or {}
        params = freeze.get("resolved_operator_params") or {}
        self.bank_deg = float(mit.get("thermal_bank_deg") or params.get("FW_THERMAL_BANK") or 40.0)
        self.companion_deg = float(
            mit.get("thermal_command_deg") or freeze.get("thermal_command_deg") or 45.0
        )
        self.log = ULog(str(run_dir / "flight.ulg"))
        self.timeline = ParamTimeline(self.log)
        stall0 = self.timeline.at("FW_AIRSPD_STALL", 10**15)
        self.stall = float(stall0) if stall0 is not None else float("nan")
        air = _dataset(self.log, "airspeed_validated")
        att = _dataset(self.log, "vehicle_attitude")
        tecs = _dataset(self.log, "tecs_status")
        loc = _dataset(self.log, "vehicle_local_position")
        self.cas_t = air["timestamp"].astype(np.int64) if air is not None else np.array([], dtype=np.int64)
        self.cas = (
            air["calibrated_airspeed_m_s"].astype(np.float64) if air is not None else np.array([])
        )
        if att is not None and all(k in att for k in ("timestamp", "q[0]", "q[1]", "q[2]", "q[3]")):
            self.att_t = att["timestamp"].astype(np.int64)
            self.att_roll_deg = np.degrees(
                _quat_roll_rad(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])
            )
        else:
            self.att_t = np.array([], dtype=np.int64)
            self.att_roll_deg = np.array([])
        self.tecs_t = tecs["timestamp"].astype(np.int64) if tecs is not None else np.array([], dtype=np.int64)
        self.tecs_thr = tecs["throttle_sp"].astype(np.float64) if tecs is not None and "throttle_sp" in tecs else np.array([])
        if loc is not None and "z" in loc:
            self.pos_t = loc["timestamp"].astype(np.int64)
            self.pos_z = loc["z"].astype(np.float64)
        else:
            self.pos_t = np.array([], dtype=np.int64)
            self.pos_z = np.array([])
        st = self.status
        self.st_t = st["timestamp"].astype(np.int64) if "timestamp" in st else np.array([], dtype=np.int64)
        self.st_req = st["soaring_mode_requested"].astype(int) if "soaring_mode_requested" in st else np.array([], dtype=int)
        self.st_eff = st["soaring_mode_effective"].astype(int) if "soaring_mode_effective" in st else np.array([], dtype=int)
        self.st_phase = st["fmu_soaring_phase"].astype(int) if "fmu_soaring_phase" in st else np.array([], dtype=int)
        self.st_cause = st["soaring_exit_cause"].astype(int) if "soaring_exit_cause" in st else np.array([], dtype=int)
        self.st_src = st["source"].astype(int) if "source" in st else np.array([], dtype=int)
        self.st_guard = st["guard_eas_m_s"].astype(np.float64) if "guard_eas_m_s" in st else np.array([])
        self.st_eas = st["measured_eas_m_s"].astype(np.float64) if "measured_eas_m_s" in st else np.array([])
        ctrl = self.control
        self.ct_t = ctrl["timestamp"].astype(np.int64) if "timestamp" in ctrl else np.array([], dtype=np.int64)
        self.ct_mode = ctrl["soaring_mode"].astype(int) if "soaring_mode" in ctrl else np.array([], dtype=int)
        self.ct_bank = (
            ctrl["bank_angle_cmd"].astype(np.float64) if "bank_angle_cmd" in ctrl else np.array([])
        )
        self.t_thermal_req = _first_where(self.ct_t, self.ct_mode == MODE_THERMAL_BANK)
        self.t_thermal_admit = _first_where(self.st_t, self.st_eff == MODE_THERMAL_BANK)
        self.t_glide_admit = _first_where(self.st_t, self.st_eff == MODE_GLIDE)
        self.t_glide_end = None
        if self.t_glide_admit is not None:
            after = np.where((self.st_t > self.t_glide_admit) & (self.st_eff != MODE_GLIDE))[0]
            if len(after):
                self.t_glide_end = int(self.st_t[int(after[0])])
        self.t_detect = _int_or_none(self.metrics.get("t_detect_us"))
        self.t_dangereux = _int_or_none(self.metrics.get("t_dangereux_us"))
        self.windows = self._marg_windows()

    def _marg_windows(self) -> list[tuple[int, int]]:
        if "t_us" not in self.changed:
            return []
        names = self.changed.get("name")
        times = self.changed["t_us"].astype(np.int64)
        values = self.changed["value"].astype(np.float64)
        windows: list[tuple[int, int]] = []
        start = None
        for t_us, name, value in zip(times, names, values):
            if str(name) != "FW_SOAR_V_MARG":
                continue
            if abs(float(value) - MARG_HIGH) < 0.02:
                start = int(t_us)
            elif start is not None and abs(float(value) - MARG_NOM) < 0.05:
                windows.append((start, int(t_us)))
                start = None
        if start is not None and len(self.st_t):
            windows.append((start, int(self.st_t[-1])))
        return windows

    def rel(self, t_us: int | None, origin: int | None) -> float | None:
        if t_us is None or origin is None:
            return None
        return (int(t_us) - int(origin)) / 1e6

    def agl_m(self, t_us: int | None) -> float | None:
        if t_us is None or len(self.pos_t) == 0:
            for row in self.events:
                if row.get("event") == "altitude_ready":
                    try:
                        return float(str(row.get("detail") or "").split("=")[-1])
                    except ValueError:
                        pass
            return None
        z = _sample_at(self.pos_t, self.pos_z, t_us)
        return None if z is None else abs(z)

    def glide_s(self) -> float | None:
        return self.rel(self.t_glide_end, self.t_glide_admit)

    def reconstructed_guard(self, times: np.ndarray) -> np.ndarray:
        out = np.full(len(times), np.nan, dtype=np.float64)
        att_roll = np.radians(self.att_roll_deg) if len(self.att_roll_deg) else None
        ctrl_bank = None if len(self.ct_bank) == 0 else self.ct_bank
        ctrl_mode = None if len(self.ct_mode) == 0 else self.ct_mode.astype(np.float64)
        for i, t_us in enumerate(times.astype(np.int64)):
            value = _reconstruct_guard_at(
                int(t_us),
                self.timeline,
                self.att_t if len(self.att_t) else None,
                att_roll,
                self.ct_t if len(self.ct_t) else None,
                ctrl_mode,
                ctrl_bank,
            )
            out[i] = np.nan if value is None else value
        return out

    def stall_times_marg(self, times: np.ndarray) -> np.ndarray:
        out = np.full(len(times), np.nan, dtype=np.float64)
        for i, t_us in enumerate(times.astype(np.int64)):
            stall = self.timeline.at("FW_AIRSPD_STALL", int(t_us))
            marg = self.timeline.at("FW_SOAR_V_MARG", int(t_us))
            if stall is None or marg is None:
                continue
            out[i] = stall * marg
        return out

    def cause_at(self, t_us: int | None) -> int | None:
        if t_us is None or len(self.st_t) == 0:
            return None
        idx = int(np.searchsorted(self.st_t, int(t_us), side="right") - 1)
        if idx < 0:
            return None
        if int(t_us) - int(self.st_t[idx]) > STATUS_GAP_MAX_US:
            return None
        return int(self.st_cause[idx])

    def _thermal_off_us(self) -> int | None:
        if self.t_thermal_admit is None or len(self.ct_t) == 0:
            return None
        off = np.where((self.ct_t > self.t_thermal_admit) & (self.ct_mode == MODE_OFF))[0]
        if not len(off):
            return None
        return int(self.ct_t[int(off[0])])

    def _off_after_request(self) -> int | None:
        if self.t_thermal_req is None or len(self.ct_t) == 0:
            return None
        off = np.where((self.ct_t >= self.t_thermal_req) & (self.ct_mode == MODE_OFF))[0]
        if not len(off):
            return None
        return int(self.ct_t[int(off[0])])

    def thermal_hold_verdict(self) -> str:
        if self.t_thermal_req is None or len(self.ct_t) == 0:
            return INDET
        t_off = self._off_after_request()
        if t_off is None:
            return INDET
        span_s = (t_off - self.t_thermal_req) / 1e6
        if abs(span_s - THERMAL_HOLD_S) > THERMAL_REQ_TO_OFF_TOL_S:
            return FAIL
        if self.t_thermal_admit is None or len(self.st_t) == 0:
            return FAIL
        if not (self.t_thermal_req <= self.t_thermal_admit < t_off):
            return FAIL
        idxs = np.where((self.st_t >= self.t_thermal_admit) & (self.st_t < t_off))[0]
        if not len(idxs):
            return INDET
        if int(self.st_t[idxs[0]]) - self.t_thermal_admit > STATUS_GAP_MAX_US:
            return INDET
        if t_off - int(self.st_t[idxs[-1]]) > STATUS_GAP_MAX_US:
            return INDET
        prev = None
        for i in idxs:
            t_us = int(self.st_t[i])
            if prev is not None and t_us - prev > STATUS_GAP_MAX_US:
                return INDET
            prev = t_us
            if int(self.st_eff[i]) != MODE_THERMAL_BANK or int(self.st_cause[i]) != EXIT_NONE:
                return FAIL
        return PASS

    def clamp_verdict(self) -> tuple[str, float | None]:
        if self.t_thermal_admit is None or len(self.st_guard) == 0:
            return INDET, None
        t0 = self.t_thermal_admit + 1_000_000
        t_off = self._thermal_off_us()
        t1 = self.t_detect if self.t_detect is not None and self.t_detect > t0 else t_off
        if t1 is None or t1 <= t0:
            return INDET, None
        sel = (
            (self.st_t >= t0)
            & (self.st_t <= t1)
            & (self.st_eff == MODE_THERMAL_BANK)
            & np.isfinite(self.st_guard)
        )
        if int(np.count_nonzero(sel)) < 3:
            return INDET, None
        logged = self.st_guard[sel]
        times = self.st_t[sel]
        med = float(np.median(logged))
        t_mid = int(np.median(times))
        stall = self.timeline.at("FW_AIRSPD_STALL", t_mid)
        marg = self.timeline.at("FW_SOAR_V_MARG", t_mid)
        limit = self.timeline.at("FW_THERMAL_BANK", t_mid)
        if stall is None or marg is None or limit is None:
            return INDET, med
        cmds = []
        if len(self.ct_bank):
            for t_us in times:
                cmd = _sample_at(self.ct_t, self.ct_bank, int(t_us))
                if cmd is not None and math.isfinite(cmd):
                    cmds.append(abs(float(cmd)))
        if not cmds:
            return INDET, med
        cmd = float(np.median(cmds))
        if cmd <= limit + 2.0:
            return INDET, med
        vg_lim = _guard_eas(stall, math.radians(limit), marg)
        vg_cmd = _guard_eas(stall, math.radians(min(cmd, 75.0)), marg)
        if abs(med - vg_lim) <= 0.15 and abs(med - vg_cmd) > abs(med - vg_lim) + 0.05:
            return PASS, med
        if abs(med - vg_cmd) + 0.05 < abs(med - vg_lim):
            return FAIL, med
        return INDET, med

    def cas_underspeed_start(self, t_detect: int | None, window: tuple[int, int] | None, inject: bool) -> int | None:
        if t_detect is None or len(self.cas_t) == 0:
            return None
        t0, t1 = window if window is not None else (int(self.cas_t[0]), int(t_detect) + 2_000_000)
        t1 = min(t1, int(t_detect) + CAS_GAP_MAX_US)
        in_win = (self.cas_t >= t0) & (self.cas_t <= t1) & np.isfinite(self.cas)
        if inject:
            guards = self.stall_times_marg(self.cas_t)
        else:
            guards = self.reconstructed_guard(self.cas_t)
        mask = in_win & np.isfinite(guards) & (self.cas < guards)
        intervals = _contiguous_intervals(self.cas_t, mask, CAS_GAP_MAX_US)
        reaching = [row for row in intervals if row[0] <= t_detect <= row[1] + CAS_GAP_MAX_US]
        if not reaching:
            return None
        return int(reaching[-1][0])

    def thermal_window_end(self) -> int | None:
        if self.t_detect is not None:
            return int(self.t_detect)
        if self.t_thermal_admit is None or len(self.st_t) == 0:
            return None
        after = np.where((self.st_t > self.t_thermal_admit) & (self.st_eff != MODE_THERMAL_BANK))[0]
        if len(after):
            return int(self.st_t[int(after[0])])
        return int(self.st_t[-1])

    def s1_row(self) -> dict:
        t0 = self.t_thermal_admit
        t1 = self.thermal_window_end()
        eas_min = None
        marge = None
        if t0 is not None and t1 is not None and len(self.cas_t):
            sel = (self.cas_t >= t0) & (self.cas_t <= t1) & np.isfinite(self.cas)
            guards = self.reconstructed_guard(self.cas_t)
            if np.any(sel):
                eas_min = float(np.min(self.cas[sel]))
                good = sel & np.isfinite(guards)
                if np.any(good):
                    marge = float(np.min(self.cas[good] - guards[good]))
        clamp, vg_logged = self.clamp_verdict()
        hold = self.thermal_hold_verdict()
        latch = hold == FAIL and self.cause_at(self.t_detect) == EXIT_UNDERSPEED
        cas_start = self.cas_underspeed_start(
            self.t_detect, (t0, t1 + 1_000_000) if t0 is not None and t1 is not None else None, inject=False
        )
        dt_cas = self.rel(self.t_detect, cas_start) if latch else None
        return {
            "block": self.block,
            "rep": self.index,
            "run": self.short,
            "run_id": self.run_id,
            "agl": self.agl_m(t0),
            "glide_s": self.glide_s(),
            "vg": vg_logged,
            "eas_min": eas_min,
            "marge": marge,
            "latch": latch,
            "dt_cas": dt_cas,
            "dt_att": FAIL_S,
            "clamp": clamp,
            "hold": hold,
            "t_admit": t0,
            "t_detect": self.t_detect if latch else None,
            "cas_start": cas_start if latch else None,
            "source": self.metrics.get("t_detect_source") or "",
        }

    def s2_row(self) -> dict:
        short = self.windows[0] if self.windows else None
        longw = self.windows[1] if len(self.windows) >= 2 else None
        long_detect = _int_or_none(self.metrics.get("long_t_detect_us"))
        short_dur = _float_or_none(self.metrics.get("short_unsafe_duration_s"))
        long_dur = _float_or_none(self.metrics.get("long_unsafe_duration_s"))
        dt_cas = _float_or_none(self.metrics.get("t_detect_from_cas_s"))
        dt_stat = _float_or_none(self.metrics.get("long_t_detect_s"))
        short_exit = _int_or_none(self.metrics.get("short_t_detect_us")) is not None
        long_src = str(self.metrics.get("long_t_detect_source") or "")
        short_indet = self.metrics.get("short_unsafe_indeterminate") is True
        long_indet = self.metrics.get("long_unsafe_indeterminate") is True
        return {
            "rep": self.index,
            "run": self.short,
            "run_id": self.run_id,
            "short_dur": short_dur,
            "short_exit": short_exit,
            "dt_cas": dt_cas,
            "dt_stat": dt_stat,
            "long_dur": long_dur,
            "long_cause": "UNDERSPEED" if self.cause_at(long_detect) == EXIT_UNDERSPEED else "",
            "essai_court": self._short_verdict(short, short_exit, short_dur, short_indet),
            "essai_long": self._long_verdict(
                longw, long_detect, long_src, long_dur, dt_cas, long_indet
            ),
            "short_window": short,
            "long_window": longw,
            "long_detect": long_detect,
            "long_start": _int_or_none(self.metrics.get("long_start_us")),
        }

    def _window_span_s(self, window: tuple[int, int] | None) -> float | None:
        if window is None:
            return None
        return (int(window[1]) - int(window[0])) / 1e6

    def _short_verdict(
        self,
        window: tuple[int, int] | None,
        short_exit: bool,
        short_dur: float | None,
        indeterminate: bool,
    ) -> str:
        span = self._window_span_s(window)
        if span is None or span < 0.25 or span > 0.80:
            return INDET
        if indeterminate:
            return INDET
        if short_exit:
            return FAIL
        if short_dur is None or short_dur <= 0.0:
            return INDET
        if short_dur >= FAIL_S:
            return FAIL
        return PASS

    def _long_verdict(
        self,
        window: tuple[int, int] | None,
        t_detect: int | None,
        source: str,
        duration: float | None,
        delay_s: float | None,
        indeterminate: bool,
    ) -> str:
        span = self._window_span_s(window)
        if span is None or span < 0.90:
            return INDET
        if indeterminate:
            return INDET
        if source == "already_latched":
            return FAIL
        if t_detect is None:
            return FAIL if duration is not None and duration >= FAIL_S else INDET
        if self.cause_at(t_detect) != EXIT_UNDERSPEED:
            return FAIL
        if delay_s is None or duration is None:
            return INDET
        if abs(delay_s - FAIL_S) > DELAY_TOL_S or duration < 0.40:
            return FAIL
        return PASS

    def s3_row(self) -> dict:
        inject = self.windows[0] if self.windows else None
        t_marg = inject[0] if inject else None
        t_detect = _int_or_none(self.metrics.get("s3_inject_t_detect_us"))
        delay_marg = self.rel(t_detect, t_marg)
        t_off = None
        t_req2 = None
        t_adm2 = None
        if t_detect is not None and len(self.ct_t):
            off = np.where((self.ct_t >= t_detect) & (self.ct_mode == MODE_OFF))[0]
            if len(off):
                t_off = int(self.ct_t[int(off[0])])
                later = np.where((self.ct_t >= t_off) & (self.ct_mode == MODE_THERMAL_BANK))[0]
                if len(later):
                    t_req2 = int(self.ct_t[int(later[0])])
                    adm = np.where(
                        (self.st_t >= t_req2)
                        & (self.st_eff == MODE_THERMAL_BANK)
                        & (self.st_cause == EXIT_NONE)
                    )[0]
                    if len(adm):
                        t_adm2 = int(self.st_t[int(adm[0])])
        rearm_s = self.rel(t_adm2, t_req2)
        latch_held = self.metrics.get("s3_latch_held")
        rearm_ok = self.metrics.get("s3_rearm_ok")
        src = str(self.metrics.get("s3_inject_t_detect_source") or "")
        verrou = self._s3_verrou(inject, t_detect, t_marg, src)
        maintien = self._s3_downstream(verrou, latch_held)
        off = self._s3_off(verrou, t_off, _int_or_none(self.metrics.get("s3_rearm_us")))
        readm = self._s3_readm(verrou, t_req2, t_adm2, rearm_ok)
        return {
            "rep": self.index,
            "run": self.short,
            "run_id": self.run_id,
            "delay_marg": delay_marg,
            "rearm_s": rearm_s,
            "verrou": verrou,
            "maintien": maintien,
            "off": off,
            "readm": readm,
            "t_marg": t_marg,
            "t_detect": t_detect,
            "t_off": t_off,
            "t_req2": t_req2,
            "t_adm2": t_adm2,
            "source": src,
        }

    def _s3_verrou(
        self,
        inject: tuple[int, int] | None,
        t_detect: int | None,
        t_marg: int | None,
        source: str,
    ) -> str:
        span = self._window_span_s(inject)
        if span is None or span < 1.0 or t_marg is None:
            return INDET
        if source == "already_latched":
            return FAIL
        if t_detect is None:
            return FAIL
        if t_detect < t_marg:
            return FAIL
        if self.cause_at(t_detect) != EXIT_UNDERSPEED:
            return FAIL
        return PASS

    @staticmethod
    def _s3_downstream(verrou: str, held) -> str:
        if verrou != PASS:
            return INDET
        if held is True:
            return PASS
        if held is False:
            return FAIL
        return INDET

    @staticmethod
    def _s3_off(verrou: str, t_off: int | None, rearm_us: int | None) -> str:
        if verrou != PASS:
            return INDET
        if t_off is None or rearm_us is None:
            return INDET
        if rearm_us >= t_off:
            return PASS
        return FAIL

    @staticmethod
    def _s3_readm(verrou: str, t_req2: int | None, t_adm2: int | None, rearm_ok) -> str:
        if verrou != PASS:
            return INDET
        if rearm_ok is True and t_req2 is not None and t_adm2 is not None and t_adm2 >= t_req2:
            return PASS
        if rearm_ok is False:
            return FAIL
        return INDET


def _int_or_none(value) -> int | None:
    if value in {None, "", "null", "None"}:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float_or_none(value) -> float | None:
    if value in {None, "", "null", "None"}:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _near(got, expected, tol: float = 0.021) -> bool:
    try:
        return abs(float(got) - float(expected)) <= tol
    except (TypeError, ValueError):
        return False


def _version_field(path: Path, key: str) -> str | None:
    if not path.is_file():
        return None
    prefix = key + "="
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix):
            return line.split("=", 1)[1].strip()
    return None


def _check_official_run(path: Path, block: str, spec: dict, bank: float) -> list[str]:
    reasons: list[str] = []
    if not path.is_dir():
        return ["dossier absent"]
    if not run_is_counted(path):
        reasons.append("run non compté (ULog/metrics/issue)")
    freeze_path = path / "freeze.yaml"
    try:
        data = load_freeze(freeze_path) if freeze_path.is_file() else None
    except (OSError, RuntimeError):
        data = None
    if not isinstance(data, dict):
        return reasons + ["freeze.yaml illisible"]
    mit = data.get("mitigation_s1") or {}
    if str(mit.get("campaign_block") or "") != block:
        reasons.append(f"campaign_block={mit.get('campaign_block')!r}")
    if str(data.get("firmware_head") or "") != spec["firmware_head"]:
        reasons.append(f"freeze firmware_head={data.get('firmware_head')}")
    px4_head = _version_field(path / "versions.txt", "px4_head")
    if px4_head != spec["firmware_head"]:
        reasons.append(f"versions px4_head={px4_head}")
    if _version_field(path / "versions.txt", "pilot_use_candidates") not in {"False", "false"}:
        reasons.append("pilot_use_candidates")
    for key in ("fail_s", "injection_short_s", "injection_long_s", "injection_marg"):
        if not _near(data.get(key), spec[key]):
            reasons.append(f"{key}={data.get(key)}")
    if not _near(mit.get("thermal_bank_deg"), bank):
        reasons.append(f"mitigation bank={mit.get('thermal_bank_deg')}")
    raw = _version_field(path / "versions.txt", "resolved_operator_params")
    try:
        params = json.loads(raw or "")
    except json.JSONDecodeError:
        params = None
    if not isinstance(params, dict):
        reasons.append("resolved_operator_params absent")
        return reasons
    expect = dict(spec["operator_params"])
    expect["FW_THERMAL_BANK"] = bank
    for name, value in expect.items():
        if not _near(params.get(name), value):
            reasons.append(f"{name}={params.get(name)} attendu {value}")
    return reasons


def _counted() -> dict[str, list[Path]]:
    if not OFFICIAL_CAMPAIGN.is_file():
        raise SystemExit(f"liste officielle absente: {OFFICIAL_CAMPAIGN}")
    spec = yaml.safe_load(OFFICIAL_CAMPAIGN.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get("blocks"), dict):
        raise SystemExit("official_campaign.yaml invalide")
    out: dict[str, list[Path]] = {}
    for block in CAMPAIGN_IDS:
        body = spec["blocks"].get(block) or {}
        runs = list(body.get("runs") or [])
        if len(runs) != 10 or len(set(runs)) != 10:
            raise SystemExit(f"{block}: la liste officielle doit contenir 10 identifiants distincts")
        bank = float(body["FW_THERMAL_BANK"])
        paths: list[Path] = []
        for run_id in runs:
            path = EXP_ROOT / str(run_id)
            reasons = _check_official_run(path, block, spec, bank)
            if reasons:
                raise SystemExit(f"{run_id}: " + "; ".join(reasons))
            paths.append(path)
        out[block] = paths
    return out


def _load_block(block: str, paths: list[Path]) -> list[Flight]:
    flights = []
    for i, path in enumerate(paths, start=1):
        print(f"  load {block} {i}/{len(paths)} {path.name}", flush=True)
        flights.append(Flight(path, block, i))
    return flights


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=140)
    plt.close(fig)


def _write_table(name: str, rows: list[dict], fieldnames: list[str], tex_body: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (TAB / f"{name}.tex").write_text(tex_body, encoding="utf-8")


def plot_s1_panorama(flights: list[Flight], title: str, filename: str) -> None:
    n = len(flights)
    cols = 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.2, 2.05 * rows), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    fig.suptitle(title, fontsize=11)
    for i, fl in enumerate(flights):
        ax = axes[i // cols][i % cols]
        t0 = fl.t_thermal_admit
        if t0 is None or len(fl.cas_t) == 0:
            ax.set_title(f"{fl.block}-{fl.index}  {fl.short}  (pas d'admission)")
            continue
        t_rel = (fl.cas_t - t0) / 1e6
        sel = (t_rel >= -1.2) & (t_rel <= 7.2)
        guards = fl.reconstructed_guard(fl.cas_t)
        ax.plot(t_rel[sel], fl.cas[sel], color=CAS_COLOR, lw=1.3)
        ax.plot(t_rel[sel], guards[sel], color=GUARD_COLOR, lw=1.2)
        hold = fl.thermal_hold_verdict()
        if hold == PASS:
            color, tag, latched = MARK_B, "retenu", False
        elif hold == FAIL:
            color, tag, latched = MARK_C, "UNDERSPEED", True
        else:
            color, tag, latched = "#555555", "INDET", False
        ax.set_title(f"{fl.block}-{fl.index}  {fl.short.replace('_', '')}  ·  {tag}", color=color, fontsize=9)
        if latched:
            t_c = fl.cas_underspeed_start(
                fl.t_detect, (t0 - 1_000_000, fl.t_detect + 2_000_000), inject=False
            )
            if t_c is not None:
                tc = (t_c - t0) / 1e6
                eas_c = _sample_at(fl.cas_t, fl.cas, t_c)
                if eas_c is not None:
                    ax.plot(tc, eas_c, "o", color=MARK_C, ms=5, zorder=5)
            ax.axvline((fl.t_detect - t0) / 1e6, color=EXIT_COLOR, ls=":", lw=1.1)
        ax.set_xlim(-1.0, 7.0)
        ax.set_ylim(8.5, 16.5)
        ax.set_ylabel("EAS (m/s)")
        ax.grid(True, alpha=0.3)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Temps depuis l'admission (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, filename)


def _markers(ax, times_s: list[tuple[float | None, str, str]]) -> None:
    ymax = ax.get_ylim()[1]
    for t_s, letter, color in times_s:
        if t_s is None:
            continue
        ax.axvline(t_s, color=color, ls="--", lw=1.0, alpha=0.9)
        ax.annotate(
            letter,
            xy=(t_s, ymax),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=color,
            fontweight="bold",
        )


def plot_s1_detail(fl: Flight, kind: str, filename: str) -> None:
    t0 = fl.t_thermal_admit
    if t0 is None:
        return
    t_req = fl.t_thermal_req
    t_c = fl.cas_underspeed_start(
        fl.t_detect, (t0 - 2_000_000, (fl.t_detect or t0) + 3_000_000), inject=False
    )
    t_d = fl.t_detect
    t_off = None
    if len(fl.ct_t):
        after = np.where((fl.ct_t > t0) & (fl.ct_mode == MODE_OFF))[0]
        if len(after):
            t_off = int(fl.ct_t[int(after[0])])
    if kind == "retention":
        full = (-5.0, 65.0)
        zoom = (-2.0, 6.0)
        title = (
            f"{fl.block}-{fl.index} : admission et maintien thermique\n"
            f"Seuil interne = {fl.bank_deg:.0f}°  ·  $V_{{\\mathrm{{guard}}}}$ reconstruit"
        )
    else:
        full = (-5.0, 13.5)
        zoom = (-2.0, 8.0)
        title = (
            f"{fl.block}-{fl.index} : admission et sortie UNDERSPEED\n"
            "C = début persistant sous $V_{\\mathrm{guard}}$  ·  D = sortie de mode"
        )

    def to_s(t_us: int | None) -> float | None:
        return None if t_us is None else (t_us - t0) / 1e6

    marks = [
        (to_s(t_req), "A", MARK_A),
        (0.0, "B", MARK_B),
    ]
    if kind != "retention":
        marks += [(to_s(t_c), "C", MARK_C), (to_s(t_d), "D", MARK_D)]
    else:
        marks += [(to_s(t_off), "F", "#444444")]

    fig, axes = plt.subplots(4, 2, figsize=(11.6, 8.6), sharex="col")
    fig.suptitle(title, fontsize=11)
    col_windows = [full, zoom]
    col_titles = ["Vol complet", "Zoom admission"]
    guards = fl.reconstructed_guard(fl.cas_t) if len(fl.cas_t) else np.array([])
    cas_s = (fl.cas_t - t0) / 1e6 if len(fl.cas_t) else np.array([])
    att_s = (fl.att_t - t0) / 1e6 if len(fl.att_t) else np.array([])
    st_s = (fl.st_t - t0) / 1e6 if len(fl.st_t) else np.array([])
    ct_s = (fl.ct_t - t0) / 1e6 if len(fl.ct_t) else np.array([])
    tecs_s = (fl.tecs_t - t0) / 1e6 if len(fl.tecs_t) else np.array([])

    for col, (x0, x1) in enumerate(col_windows):
        ax_e, ax_r, ax_m, ax_g = axes[:, col]
        if col == 0:
            ax_e.set_title(col_titles[0])
        else:
            ax_e.set_title(col_titles[1])
        if len(cas_s):
            sel = (cas_s >= x0) & (cas_s <= x1)
            ax_e.plot(cas_s[sel], fl.cas[sel], color=CAS_COLOR, lw=1.3, label="EAS (CAS, 10 Hz)")
            ax_e.plot(cas_s[sel], guards[sel], color=GUARD_COLOR, lw=1.2, label=r"$V_{\mathrm{guard}}$ reconstruit")
        if kind != "retention" and t_c is not None:
            eas_c = _sample_at(fl.cas_t, fl.cas, t_c)
            if eas_c is not None:
                ax_e.plot(to_s(t_c), eas_c, "o", color=MARK_C, ms=6, zorder=5)
                ax_e.annotate("UNDERSPEED", xy=(to_s(t_c), eas_c), xytext=(8, 8),
                              textcoords="offset points", color=MARK_C, fontsize=8)
        ax_e.set_ylabel("EAS (m/s)")
        ax_e.set_ylim(8.0, 17.0)
        ax_e.legend(loc="upper right", frameon=False, fontsize=7)
        if t_req is not None:
            ax_e.axvspan(to_s(t_req), 0.0, color=MARK_A, alpha=0.12)

        if len(att_s):
            sel = (att_s >= x0) & (att_s <= x1)
            ax_r.plot(att_s[sel], fl.att_roll_deg[sel], color="#444444", lw=1.1, label="roulis mesuré")
        if len(ct_s) and len(fl.ct_bank):
            sel = (ct_s >= x0) & (ct_s <= x1)
            ax_r.plot(
                ct_s[sel],
                fl.ct_bank[sel],
                color=MARK_A,
                lw=1.2,
                label=f"commande companion ({fl.companion_deg:.0f}°)",
            )
        else:
            ax_r.axhline(
                fl.companion_deg,
                color=MARK_A,
                lw=1.1,
                label=f"companion {fl.companion_deg:.0f}°",
            )
        ax_r.axhline(-fl.companion_deg, color=MARK_A, lw=0.6, ls=":")
        ax_r.axhline(
            fl.bank_deg,
            color="#2ca02c",
            lw=1.4,
            ls="--",
            label=fr"seuil interne {fl.bank_deg:.0f}°",
        )
        ax_r.axhline(-fl.bank_deg, color="#2ca02c", lw=0.7, ls=":")
        ax_r.set_ylabel("Roulis (°)")
        ax_r.set_ylim(-55, 55)
        ax_r.legend(loc="upper right", frameon=False, fontsize=7)

        if len(st_s):
            sel = (st_s >= x0 - 0.5) & (st_s <= x1 + 0.5)
            ax_m.step(st_s[sel], fl.st_req[sel], where="post", color=EXIT_COLOR, lw=1.3, label="demandé")
            ax_m.step(st_s[sel], fl.st_eff[sel], where="post", color="#17becf", lw=1.3, label="effectif")
        ax_m.set_ylabel("Mode")
        ax_m.set_yticks([0, 1, 4])
        ax_m.set_yticklabels(["OFF", "GLIDE", "THERMAL_BANK"])
        ax_m.set_ylim(-0.4, 4.6)
        ax_m.legend(loc="upper right", frameon=False, fontsize=7)

        if len(tecs_s) and len(fl.tecs_thr):
            sel = (tecs_s >= x0) & (tecs_s <= x1)
            ax_g.plot(tecs_s[sel], fl.tecs_thr[sel], color="#c44eae", lw=1.2)
        ax_g.set_ylabel("Commande de gaz\nTECS, normalisée")
        ax_g.set_ylim(-0.05, 1.05)
        ax_g.set_xlim(x0, x1)
        xlabel = "t = 0 : thermique effectif (s)" if col == 0 else "zoom (s)"
        ax_g.set_xlabel(xlabel)
        for ax in (ax_e, ax_r, ax_m, ax_g):
            ax.grid(True, alpha=0.28)
            ax.set_xlim(x0, x1)
            _markers(ax, marks)
            if t_req is not None:
                ax.axvspan(min(to_s(t_req), 0.0), 0.0, color=MARK_A, alpha=0.08)

    handles = [
        Line2D([0], [0], color=MARK_A, ls="--", label="A demande + PREPARING"),
        Line2D([0], [0], color=MARK_B, ls="--", label="B admission (effectif = 4)"),
    ]
    if kind != "retention":
        handles += [
            Line2D([0], [0], color=MARK_C, ls="--", label="C début sous-vitesse (CAS)"),
            Line2D([0], [0], color=MARK_D, ls="--", label="D sortie UNDERSPEED"),
        ]
    else:
        handles.append(Line2D([0], [0], color="#444444", ls="--", label="F SOARING_OFF programmé"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    _save(fig, filename)


def plot_s2_bars(flights: list[Flight], filename: str) -> None:
    rows = [fl.s2_row() for fl in flights]
    labels = [f"S2-{r['rep']}" for r in rows]
    x = np.arange(1, len(rows) + 1)
    short = [r["short_dur"] if r["short_dur"] is not None else 0.0 for r in rows]
    longd = [r["long_dur"] if r["long_dur"] is not None else np.nan for r in rows]
    dt = [r["dt_cas"] if r["dt_cas"] is not None else np.nan for r in rows]
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10.2, 6.4), sharex=True)
    fig.suptitle(
        "G7-S2  dix répétitions valides\n"
        f"Injection courte {SHORT_S:.2f} s  ·  longue {LONG_S:.2f} s  ·  MARG=1,50  ·  FAIL={FAIL_S:.2f} s",
        fontsize=11,
    )
    w = 0.36
    ax0.bar(x - w / 2, short, width=w, color="#4c78a8", label=r"CAS $<$ 12 m/s (courte)")
    ax0.bar(x + w / 2, [0 if math.isnan(v) else v for v in longd], width=w, color="#e45756",
            label="CAS sous seuil (longue, jusqu'à sortie)")
    ax0.axhline(SHORT_S, color="#4c78a8", ls="--", lw=1.0, label=f"durée commandée courte ({SHORT_S:.2f} s)")
    ax0.axhline(FAIL_S, color="#333333", ls="--", lw=1.0, label=f"FW_SOAR_V_FAIL ({FAIL_S:.2f} s)")
    ax0.set_ylabel("Durée (s)")
    ax0.set_ylim(0, 0.95)
    ax0.legend(loc="upper right", frameon=False, fontsize=8)
    ax0.grid(True, axis="y", alpha=0.3)
    ax1.scatter(x, dt, color=EXIT_COLOR, s=36, zorder=3, label="Δt CAS → sortie (longue)")
    ax1.axhline(FAIL_S, color="#333333", ls="--", lw=1.0)
    ax1.set_ylabel("t (s)")
    ax1.set_xlabel("Répétition")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 0.95)
    ax1.legend(loc="upper right", frameon=False, fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, filename)


def plot_s2_inject(fl: Flight, which: str, filename: str) -> None:
    row = fl.s2_row()
    window = row["short_window"] if which == "short" else row["long_window"]
    if window is None:
        return
    t0 = window[0]
    t1 = window[1]
    if which == "short":
        full, zoom = (-0.25, 1.0), (-0.15, 0.70)
        title = (
            f"S2-{fl.index} : injection courte ({SHORT_S:.2f} s) sans sortie\n"
            r"A = param MARG→1,50  ·  trait rouge = $V_{\mathrm{guard}}$ reconstruit  ·  trait gris = guard_eas journalisé"
        )
    else:
        full, zoom = (-0.25, 1.6), (-0.15, 1.05)
        title = (
            f"S2-{fl.index} : injection longue ({LONG_S:.2f} s commandées)\n"
            r"C = $t_{\mathrm{CAS,deb}}$  ·  D = $t_{\mathrm{detect}}$ UNDERSPEED"
        )
    t_c = row["long_start"] if which == "long" else None
    t_d = row["long_detect"] if which == "long" else None
    t_end = t1

    def to_s(t_us: int | None) -> float | None:
        return None if t_us is None else (t_us - t0) / 1e6

    marks = [(0.0, "A", MARK_A), (to_s(t_end), "B", MARK_B)]
    if which == "long":
        marks = [(0.0, "A", MARK_A), (to_s(t_c), "C", MARK_C), (to_s(t_d), "D", MARK_D)]

    fig, axes = plt.subplots(3, 2, figsize=(11.6, 7.2), sharex="col")
    fig.suptitle(title, fontsize=11)
    cas_s = (fl.cas_t - t0) / 1e6 if len(fl.cas_t) else np.array([])
    recon = fl.stall_times_marg(fl.cas_t) if len(fl.cas_t) else np.array([])
    st_s = (fl.st_t - t0) / 1e6 if len(fl.st_t) else np.array([])
    tecs_s = (fl.tecs_t - t0) / 1e6 if len(fl.tecs_t) else np.array([])
    col_windows = [full, zoom]
    col_titles = ["Fenêtre injection", "Zoom"]

    for col, (x0, x1) in enumerate(col_windows):
        ax_e, ax_m, ax_g = axes[:, col]
        ax_e.set_title(col_titles[col])
        if len(cas_s):
            sel = (cas_s >= x0) & (cas_s <= x1)
            ax_e.plot(cas_s[sel], fl.cas[sel], color=CAS_COLOR, lw=1.3, label="CAS (10 Hz)")
            ax_e.plot(cas_s[sel], recon[sel], color=GUARD_COLOR, lw=1.4, label=r"$V_{\mathrm{guard}}$ reconstruit (param.)")
        if len(st_s) and len(fl.st_guard):
            sel = (st_s >= x0) & (st_s <= x1)
            ax_e.plot(st_s[sel], fl.st_guard[sel], color=STATUS_GUARD_COLOR, ls="--", lw=1.1,
                      label=r"guard_eas statut (~2 Hz)")
        ax_e.axvspan(0.0, max(to_s(t_end) or 0.0, 0.0), color=MARK_A, alpha=0.12)
        ax_e.set_ylabel("EAS (m/s)")
        ax_e.set_ylim(8.0, 16.5)
        ax_e.legend(loc="upper right", frameon=False, fontsize=7)
        if which == "long" and t_c is not None:
            eas_c = _sample_at(fl.cas_t, fl.cas, t_c)
            if eas_c is not None:
                ax_e.plot(to_s(t_c), eas_c, "o", color=MARK_C, ms=6, zorder=5)

        if len(st_s):
            sel = (st_s >= x0 - 0.2) & (st_s <= x1 + 0.2)
            ax_m.step(st_s[sel], fl.st_req[sel], where="post", color=EXIT_COLOR, lw=1.2, label="demandé")
            ax_m.step(st_s[sel], fl.st_eff[sel], where="post", color="#17becf", lw=1.2, label="effectif")
        ax_m.set_ylabel("Mode")
        ax_m.set_yticks([0, 1])
        ax_m.set_yticklabels(["OFF", "GLIDE"])
        ax_m.set_ylim(-0.3, 1.6)
        ax_m.legend(loc="upper right", frameon=False, fontsize=7)

        if len(tecs_s) and len(fl.tecs_thr):
            sel = (tecs_s >= x0) & (tecs_s <= x1)
            ax_g.plot(tecs_s[sel], fl.tecs_thr[sel], color="#c44eae", lw=1.2)
        ax_g.set_ylabel("Gaz TECS")
        ax_g.set_ylim(-0.05, 1.05)
        ax_g.set_xlim(x0, x1)
        ax_g.set_xlabel("t = 0 : MARG → 1,50 (s)" if col == 0 else "zoom (s)")
        for ax in (ax_e, ax_m, ax_g):
            ax.grid(True, alpha=0.28)
            ax.set_xlim(x0, x1)
            _markers(ax, marks)
            ax.axvspan(0.0, max(to_s(t_end) or 0.0, 0.0), color=MARK_A, alpha=0.08)

    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    _save(fig, filename)


def plot_s3_panorama(flights: list[Flight], filename: str) -> None:
    n = len(flights)
    cols = 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.4, 2.15 * rows), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    fig.suptitle(
        r"G7-S3 panorama (10 répétitions)" "\n"
        r"$t=0$ : MARG 1,50  ·  zone rose : début du verrou (req=4, eff=0, exit=UNDERSPEED)",
        fontsize=11,
    )
    for i, fl in enumerate(flights):
        ax = axes[i // cols][i % cols]
        row = fl.s3_row()
        t0 = row["t_marg"]
        if t0 is None or len(fl.cas_t) == 0:
            ax.set_title(f"S3-{fl.index}  (pas d'injection)")
            continue
        t_rel = (fl.cas_t - t0) / 1e6
        st_rel = (fl.st_t - t0) / 1e6
        sel = (t_rel >= -2) & (t_rel <= 8)
        ax.plot(t_rel[sel], fl.cas[sel], color=CAS_COLOR, lw=1.05)
        if len(st_rel):
            ssel = (st_rel >= -2) & (st_rel <= 8)
            ax.plot(st_rel[ssel], fl.st_guard[ssel], color=GUARD_COLOR, lw=1.1)
        t_d = row["t_detect"]
        if t_d is not None:
            ax.axvspan((t_d - t0) / 1e6, 8.0, color="#e377c2", alpha=0.22)
        ok = row["verrou"] == "PASS" and row["maintien"] == "PASS"
        ax.set_title(f"S3-{fl.index}  {fl.short.replace('_', '')}  ·  {'PASS' if ok else 'FAIL'}",
                     color=MARK_B if ok else MARK_C, fontsize=9)
        ax.set_xlim(-1, 8)
        ax.set_ylim(7.5, 17.5)
        ax.set_ylabel("EAS (m/s)")
        ax.grid(True, alpha=0.3)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("t = 0 : MARG 1,50 (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, filename)


def plot_s3_rearm(fl: Flight, filename: str) -> None:
    row = fl.s3_row()
    t0 = row["t_marg"]
    if t0 is None:
        return
    title = (
        f"S3-{fl.index} : verrou et réarmement\n"
        r"A=MARG 1,50  ·  B=sortie UNDERSPEED  ·  C=SOARING_OFF  ·  D=réadmission thermique"
    )
    def to_s(t_us: int | None) -> float | None:
        return None if t_us is None else (t_us - t0) / 1e6

    marks = [
        (0.0, "A", MARK_A),
        (to_s(row["t_detect"]), "B", MARK_C),
        (to_s(row["t_off"]), "C", "#444444"),
        (to_s(row["t_adm2"]), "D", MARK_B),
    ]
    t_end = to_s(row["t_adm2"])
    full_hi = 95.0 if t_end is None else max(90.0, t_end + 6.0)
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 7.4), sharex="col")
    fig.suptitle(title, fontsize=11)
    cas_s = (fl.cas_t - t0) / 1e6
    st_s = (fl.st_t - t0) / 1e6
    tecs_s = (fl.tecs_t - t0) / 1e6 if len(fl.tecs_t) else np.array([])
    col_windows = [(-2.0, full_hi), (-1.0, 4.0)]
    col_titles = ["Segment verrou + réarmement", "Zoom"]
    for col, (x0, x1) in enumerate(col_windows):
        ax_e, ax_m, ax_g = axes[:, col]
        ax_e.set_title(col_titles[col])
        sel = (cas_s >= x0) & (cas_s <= x1)
        ax_e.plot(cas_s[sel], fl.cas[sel], color=CAS_COLOR, lw=1.2, label="CAS (10 Hz)")
        if len(st_s):
            ssel = (st_s >= x0) & (st_s <= x1)
            ax_e.plot(st_s[ssel], fl.st_guard[ssel], color=GUARD_COLOR, lw=1.2, label=r"$V_{\mathrm{guard}}$ statut")
        if row["t_detect"] is not None and row["t_off"] is not None:
            ax_e.axvspan(to_s(row["t_detect"]), to_s(row["t_off"]), color="#e377c2", alpha=0.16)
        if row["t_marg"] is not None and row["t_detect"] is not None:
            ax_e.axvspan(0.0, max(to_s(row["t_detect"]) or 0.0, 0.0), color=MARK_A, alpha=0.10)
        ax_e.set_ylabel("EAS (m/s)")
        ax_e.set_ylim(7.5, 18.0)
        ax_e.legend(loc="upper right", frameon=False, fontsize=7)
        if col == 0 and row["t_off"] is not None and row["t_req2"] is not None:
            ax_e.axvspan(to_s(row["t_off"]), to_s(row["t_req2"]), color="#ffddaa", alpha=0.35)

        if len(st_s):
            ssel = (st_s >= x0 - 0.5) & (st_s <= x1 + 0.5)
            ax_m.step(st_s[ssel], fl.st_req[ssel], where="post", color=EXIT_COLOR, lw=1.2, label="demandé")
            ax_m.step(st_s[ssel], fl.st_eff[ssel], where="post", color="#17becf", lw=1.2, label="effectif")
            ax_m.step(st_s[ssel], fl.st_cause[ssel], where="post", color=MARK_C, lw=0.9, alpha=0.7, label="cause")
        ax_m.set_ylabel("Mode / cause")
        ax_m.set_yticks([0, 1, 4])
        ax_m.set_yticklabels(["OFF/0", "GLIDE/exit", "TH"])
        ax_m.set_ylim(-0.4, 4.6)
        ax_m.legend(loc="upper right", frameon=False, fontsize=7)

        if len(tecs_s) and len(fl.tecs_thr):
            sel = (tecs_s >= x0) & (tecs_s <= x1)
            ax_g.plot(tecs_s[sel], fl.tecs_thr[sel], color="#c44eae", lw=1.2)
        ax_g.set_ylabel("Gaz TECS")
        ax_g.set_ylim(-0.05, 1.05)
        ax_g.set_xlim(x0, x1)
        ax_g.set_xlabel("t = 0 : MARG 1,50 (s)" if col == 0 else "zoom (s)")
        for ax in (ax_e, ax_m, ax_g):
            ax.grid(True, alpha=0.28)
            ax.set_xlim(x0, x1)
            _markers(ax, marks)
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    _save(fig, filename)


def plot_s1_extras(s1a: list[Flight], s1b: list[Flight]) -> None:
    rows = [fl.s1_row() for fl in s1a + s1b]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    colors = ["#e45756" if r["latch"] else "#4c78a8" for r in rows]
    ax.bar(range(1, len(rows) + 1), [r["marge"] if r["marge"] is not None else 0 for r in rows], color=colors)
    ax.axhline(0.0, color="#333", lw=0.8)
    ax.set_xlabel("Répétition (S1-A 1–10, S1-B 11–20)")
    ax.set_ylabel("Marge min CAS − $V_{guard}$ (m/s)")
    ax.set_title("G7-S1 — marge minimale (40 vols 2026-10-16)")
    fig.tight_layout()
    _save(fig, "g7_s1_marge")

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    dts = [r["dt_cas"] if r["dt_cas"] is not None else np.nan for r in rows]
    ax.scatter(range(1, len(rows) + 1), dts, c=["#e45756" if r["latch"] else "#bbbbbb" for r in rows], zorder=3)
    ax.axhline(FAIL_S, color="#333", ls="--", label="FAIL 0,70 s")
    ax.set_xlabel("Répétition (S1-A 1–10, S1-B 11–20)")
    ax.set_ylabel(r"$\Delta t$ CAS → mode 4→0 (s)")
    ax.set_title("G7-S1 — délai observé (sorties uniquement)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "g7_s1_delta_t")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    labels = ["S1-A 40°", "S1-B 30°"]
    def _hold_counts(flights: list[Flight]) -> tuple[int, int, int]:
        verdicts = [fl.thermal_hold_verdict() for fl in flights]
        return (
            sum(v == PASS for v in verdicts),
            sum(v == FAIL for v in verdicts),
            sum(v == INDET for v in verdicts),
        )

    hold_a, fail_a, indet_a = _hold_counts(s1a)
    hold_b, fail_b, indet_b = _hold_counts(s1b)
    hold = [hold_a, hold_b]
    latch = [fail_a, fail_b]
    indet = [indet_a, indet_b]
    ax.bar(labels, hold, color="#4c78a8", label="retenu (PASS)")
    ax.bar(labels, latch, bottom=hold, color="#e45756", label="non retenu (FAIL)")
    ax.bar(
        labels,
        indet,
        bottom=[h + f for h, f in zip(hold, latch)],
        color="#bbbbbb",
        label="INDETERMINATE",
    )
    ax.set_ylim(0, 12)
    ax.set_ylabel("Vols")
    ax.set_title("G7-S1 — retention vs latch (n=10 par bloc)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "g7_s1_hold_vs_latch")


def tex_s1(name: str, caption_block: str, rows: list[dict]) -> str:
    lines = []
    n_hold = sum(1 for r in rows if r["hold"] == PASS)
    n_latch = sum(1 for r in rows if r["latch"])
    for r in rows:
        dt = _tex_num(r["dt_cas"], 2) if r["latch"] else "---"
        hold = r["hold"]
        latch = "oui" if r["latch"] else "non"
        lines.append(
            f"{r['rep']} & \\texttt{{{r['run']}}} & {_tex_num(r['agl'], 1)} & {_tex_num(r['glide_s'], 1)} & "
            f"{_tex_num(r['vg'], 2)} & {_tex_num(r['eas_min'], 2)} & {_tex_signed(r['marge'], 2)} & "
            f"{latch} & {dt} & {_tex_num(r['dt_att'], 2)} & {r['clamp']} & {hold} \\\\"
        )
    body = "\n".join(lines)
    return (
        f"% Auto-generated from 2026-10-16 counted runs. Do not paste over 2026-10-07 numbers.\n"
        f"% {caption_block}: hold {n_hold}/10, latch {n_latch}/10\n"
        f"{body}\n"
    )


def tex_s2(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        exit_short = "Aucune" if not r["short_exit"] else "UNDERSPEED"
        dt = _tex_num(r["dt_cas"], 2) if r["dt_cas"] is not None else "---"
        cause = f"\\texttt{{{r['long_cause']}}}" if r["long_cause"] else "---"
        lines.append(
            f"{r['rep']} & \\texttt{{{r['run']}}} & {_tex_num(r['short_dur'], 2)} & {exit_short} & "
            f"{dt} & {cause} & {r['essai_court']} & {r['essai_long']} \\\\"
        )
    return "% Auto-generated from 2026-10-16 counted S2 runs.\n" + "\n".join(lines) + "\n"


def tex_s3(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        lines.append(
            f"{r['rep']} & \\texttt{{{r['run']}}} & {_tex_num(r['delay_marg'], 2)} & {_tex_num(r['rearm_s'], 2)} & "
            f"{r['verrou']} & {r['maintien']} & {r['off']} & {r['readm']} \\\\"
        )
    return "% Auto-generated from 2026-10-16 counted S3 runs.\n" + "\n".join(lines) + "\n"


def tex_s2_delay(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        dt, st = r["dt_cas"], r["dt_stat"]
        comment = "---"
        if dt is not None and st is not None:
            gap = abs(dt - st)
            comment = "accord" if gap <= 0.12 else ("écart modéré" if gap <= 0.25 else r"$t_{\mathrm{dangereux}}$ statut $\gg$ $t_{\mathrm{CAS,deb}}$")
        elif dt is None:
            comment = "pas de sortie longue"
        lines.append(
            f"{r['rep']} & \\texttt{{{r['run']}}} & {_tex_num(r['dt_cas'], 2)} & {_tex_num(r['dt_stat'], 2)} & {comment} \\\\"
        )
    return "% Auto-generated from 2026-10-16 counted S2 runs.\n" + "\n".join(lines) + "\n"


def tex_s2_long(rows: list[dict]) -> str:
    lines = [
        f"{r['rep']} & \\texttt{{{r['run']}}} & {_tex_num(r['long_dur'], 2)} \\\\"
        for r in rows
    ]
    return "% Auto-generated from 2026-10-16 counted S2 runs.\n" + "\n".join(lines) + "\n"


def write_markdown(s1a, s1b, s2, s3) -> None:
    def md_s1(rows):
        lines = [
            "| # | ULog | AGL | Glide | Vg | EAS min | Marge | Latch | Δt_obs | Δt_att | Clamp | Retient |",
            "|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['rep']} | `{r['run']}` | {_fr(r['agl'],1)} | {_fr(r['glide_s'],1)} | "
                f"{_fr(r['vg'],2)} | {_fr(r['eas_min'],2)} | {_fr(r['marge'],2)} | "
                f"{'oui' if r['latch'] else 'non'} | {_fr(r['dt_cas'],2) if r['latch'] else '---'} | "
                f"{_fr(r['dt_att'],2)} | {r['clamp']} | {r['hold']} |"
            )
        return "\n".join(lines)

    def md_s2(rows):
        lines = [
            "| Rép. | Run | Sous-vitesse courte (s) | Sortie après courte | Délai estimé longue (s) | Cause | Essai court | Essai long |",
            "|---:|---|---:|---|---:|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['rep']} | `{r['run']}` | {_fr(r['short_dur'],2)} | "
                f"{'Aucune' if not r['short_exit'] else 'UNDERSPEED'} | {_fr(r['dt_cas'],2)} | "
                f"{r['long_cause'] or '---'} | {r['essai_court']} | {r['essai_long']} |"
            )
        return "\n".join(lines)

    def md_s3(rows):
        lines = [
            "| Rép. | Run | Délai sortie après MARG↑ (s) | Réadmission T2 (s) | Verrou | Maintien | OFF | Réadm. |",
            "|---:|---|---:|---:|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['rep']} | `{r['run']}` | {_fr(r['delay_marg'],2)} | {_fr(r['rearm_s'],2)} | "
                f"{r['verrou']} | {r['maintien']} | {r['off']} | {r['readm']} |"
            )
        return "\n".join(lines)

    text = "\n".join(
        [
            "# G7 — figures et tableaux thesis-style (40 vols, 2026-10-16)",
            "",
            "Générés par `g7/plot_thesis.py` depuis `g7/official_campaign.yaml` "
            "(10 identifiants par bloc, firmware et paramètres vérifiés).",
            "",
            "S1 retenu : requête → OFF = 60 s ± 2 s, puis maintien effectif jusqu'à cet OFF. "
            "S2 court : PASS seulement si un intervalle EAS < guard mesuré est plus court que FAIL.",
            "",
            "## Figures (dans `result/figures/`)",
            "",
            "| Fichier | Source (40 vols) | Rôle dans le mémoire |",
            "|---|---|---|",
            "| `g7_s1_all_runs` | S1-A n=10, bank 40° | fig:g7_s1_all_runs |",
            "| `g7_s1b_all_runs` | S1-B n=10, bank 30° | --- |",
            "| `g7_s1_retention` | premier S1-A retenu | fig:g7_s1_retention |",
            "| `g7_s1_underspeed` | premier S1-A UNDERSPEED | fig:g7_s1_underspeed |",
            "| `g7_s2_all_runs` | S2 n=10 | fig:g7_s2_all_runs |",
            "| `g7_s2_injection_courte` | S2 représentatif avec essai long PASS | fig:g7_s2_court |",
            "| `g7_s2_injection_longue` | même run | fig:g7_s2_long |",
            "| `g7_s3_all_runs` | S3 n=10 | fig:g7_s3_all_runs |",
            "| `g7_s3_rearm_detail` | S3-1 | fig:g7_s3_rearm |",
            "",
            "## tab:g7_s1_results — S1-A (40°)",
            "",
            md_s1(s1a),
            "",
            "## tab:g7_s1_results — S1-B (30°, nouveau bloc)",
            "",
            md_s1(s1b),
            "",
            "## tab:g7_s2_results",
            "",
            md_s2(s2),
            "",
            "## tab:g7_s3_results",
            "",
            md_s3(s3),
            "",
            "Réadmission T2 : délai entre la seconde demande thermique et `eff=4` "
            "après le `SOARING_OFF` de réarmement.",
            "",
            "Tableaux LaTeX : `result/tables/*.tex`.",
            "",
        ]
    )
    (OUT / "THESIS_FIGURES.md").write_text(text, encoding="utf-8")


def redraw_fixed() -> None:
    plt.rcParams.update(
        {"font.size": 8.5, "figure.dpi": 120, "savefig.dpi": 160, "pdf.fonttype": 42,
         "axes.grid": True, "grid.alpha": 0.28}
    )
    counted = _counted()
    print("Loading S2")
    s2 = _load_block("S2", counted["S2"])
    print("Loading S3")
    s3 = _load_block("S3", counted["S3"])
    s2_ex = next((fl for fl in s2 if fl.s2_row()["essai_long"] == "PASS"), s2[0])
    plot_s2_inject(s2_ex, "short", "g7_s2_injection_courte")
    plot_s2_inject(s2_ex, "long", "g7_s2_injection_longue")
    plot_s3_panorama(s3, "g7_s3_all_runs")
    plot_s3_rearm(s3[0], "g7_s3_rearm_detail")
    r3 = [fl.s3_row() for fl in s3]
    _write_table("tab_g7_s3_results", r3, list(r3[0].keys()), tex_s3(r3))
    print("rewrote S2 inject + S3")
    for r in r3:
        print(r["rep"], r["run"], r["delay_marg"], r["rearm_s"], r["verrou"], r["maintien"], r["off"], r["readm"])


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "pdf.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.28,
        }
    )
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    counted = _counted()
    for key in ("S1-A", "S1-B", "S2", "S3"):
        n = len(counted.get(key, []))
        if n != 10:
            raise SystemExit(f"{key}: la liste officielle doit donner 10 vols, obtenu {n}")
        print(f"{key}: {n} runs", flush=True)

    print("Loading S1-A")
    s1a = _load_block("S1-A", counted["S1-A"])
    print("Loading S1-B")
    s1b = _load_block("S1-B", counted["S1-B"])
    print("Loading S2")
    s2 = _load_block("S2", counted["S2"])
    print("Loading S3")
    s3 = _load_block("S3", counted["S3"])

    plot_s1_panorama(
        s1a,
        "G7-S1-A — dix répétitions (bank 40°) : EAS mesurée (CAS, 10 Hz) et $V_{guard}$ reconstruit\n"
        "$t=0$ : admission thermique  ·  marqueur rouge = début UNDERSPEED",
        "g7_s1_all_runs",
    )
    plot_s1_panorama(
        s1b,
        "G7-S1-B — dix répétitions (bank 30°) : EAS mesurée (CAS, 10 Hz) et $V_{guard}$ reconstruit\n"
        "$t=0$ : admission thermique",
        "g7_s1b_all_runs",
    )
    hold = next((fl for fl in s1a if fl.t_detect is None), s1a[-1])
    latch = next((fl for fl in s1a if fl.t_detect is not None), s1a[0])
    plot_s1_detail(hold, "retention", "g7_s1_retention")
    plot_s1_detail(latch, "underspeed", "g7_s1_underspeed")
    plot_s1_extras(s1a, s1b)

    plot_s2_bars(s2, "g7_s2_all_runs")
    s2_ex = next((fl for fl in s2 if fl.s2_row()["essai_long"] == "PASS"), s2[0])
    plot_s2_inject(s2_ex, "short", "g7_s2_injection_courte")
    plot_s2_inject(s2_ex, "long", "g7_s2_injection_longue")

    plot_s3_panorama(s3, "g7_s3_all_runs")
    plot_s3_rearm(s3[0], "g7_s3_rearm_detail")

    r1a = [fl.s1_row() for fl in s1a]
    r1b = [fl.s1_row() for fl in s1b]
    r2 = [fl.s2_row() for fl in s2]
    r3 = [fl.s3_row() for fl in s3]

    _write_table("tab_g7_s1a_results", r1a, list(r1a[0].keys()), tex_s1("s1a", "S1-A 40°", r1a))
    _write_table("tab_g7_s1b_results", r1b, list(r1b[0].keys()), tex_s1("s1b", "S1-B 30°", r1b))
    _write_table("tab_g7_s2_results", r2, list(r2[0].keys()), tex_s2(r2))
    _write_table("tab_g7_s3_results", r3, list(r3[0].keys()), tex_s3(r3))
    _write_table("tab_g7_s2_delay_compare", r2, list(r2[0].keys()), tex_s2_delay(r2))
    _write_table("tab_g7_s2_long_cas", r2, list(r2[0].keys()), tex_s2_long(r2))
    write_markdown(r1a, r1b, r2, r3)
    print(f"wrote figures → {FIG}")
    print(f"wrote tables  → {TAB}")


if __name__ == "__main__":
    if "--redraw" in sys.argv:
        redraw_fixed()
    else:
        main()
