#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
G5_ROOT = ROOT.parent / "G5"
sys.path.insert(0, str(G5_ROOT))

from common.event_log import EventLog
from common.mission_index import (
    penultimate_geo_waypoint,
    penultimate_mission_end_detail,
    penultimate_mission_seq,
    write_mission_uploaded_csv,
)
from common.qgc_plan import load_mission_items

FROZEN = ROOT / "g2_frozen.yaml"
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
AUTO_ROOTS = (Path("/home/radhouene/autosoaring"), Path("/home/radhouene/autosoaring_app"))
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
PX4_BINARY = PX4_ROOT / "build/px4_sitl_default/bin/px4"
GZ_MSGS = PX4_ROOT / "Tools/simulation/gz/GZ_Msgs/python"
LIFTDRAG_SO = PX4_ROOT / "Tools/simulation/gz/GZ_Plugins/liftdrag_advanced/build/libLiftDragAdvanced1.so"
LIFTDRAG_SRC = PX4_ROOT / "Tools/simulation/gz/GZ_Plugins/liftdrag_advanced/main.cc"
DEFAULT_EXPERIMENTS = ROOT.parent / "experiments" / "G2_v2"
STATUS_MAX_AGE_S = 1.5
MAVLINK_URL = "udpin://0.0.0.0:14540"
BAG_TOPICS = ["/fmu/in/autosoaring_control", "/fmu/out/autosoaring_status"]
NAN = float("nan")
G = 9.80665

MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_DO_LAND_START = 189

SOARING_OFF = 0
SOARING_THERMAL_LOITER = 3

PHASE_SEARCHING = 2
PHASE_THERMAL = 3

END_EVENT = "mission_last_waypoint_reached"

ORIGIN_LAT = 47.397971057728974
ORIGIN_LON = 8.546163739800146
EARTH_RADIUS_M = 6371000.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_frozen(path: Path = FROZEN) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def haversine_xy(lat: float, lon: float) -> tuple[float, float]:
    dlat = math.radians(lat - ORIGIN_LAT)
    dlon = math.radians(lon - ORIGIN_LON)
    lat1 = math.radians(ORIGIN_LAT)
    lat2 = math.radians(lat)
    east = EARTH_RADIUS_M * dlon * math.cos((lat1 + lat2) / 2.0)
    north = EARTH_RADIUS_M * dlat
    return east, north


def r_min_m(eas_m_s: float, bank_deg: float) -> float:
    return float(eas_m_s) ** 2 / (G * math.tan(math.radians(float(bank_deg))))


def v_guard_m_s(stall_eas: float, bank_deg: float, marg: float) -> float:
    bank = min(abs(float(bank_deg)), 75.0)
    return float(stall_eas) * math.sqrt(1.0 / math.cos(math.radians(bank))) * float(marg)


def loaded_liftdrag() -> list[str]:
    pids = subprocess.run(["pgrep", "-f", "gz sim"], capture_output=True, text=True).stdout.split()
    found = set()
    for pid in pids:
        try:
            maps = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in maps.splitlines():
            if line.endswith("libLiftDragAdvanced1.so"):
                found.add(os.path.realpath(line.split(maxsplit=5)[-1]))
    return sorted(found)


def lifecycle_enabled_in_sdf() -> bool:
    sdf = PX4_ROOT / "Tools/simulation/gz/models/advanced_plane/model.sdf"
    text = sdf.read_text(encoding="utf-8") if sdf.is_file() else ""
    return "<thermal_lifecycle_enabled>true</thermal_lifecycle_enabled>" in text


def thermal_phase(phase: int | None) -> bool:
    return phase in (PHASE_SEARCHING, PHASE_THERMAL)


def experiments_root(cfg: dict) -> Path:
    path = (cfg.get("campaign") or {}).get("experiments_root")
    return Path(path) if path else DEFAULT_EXPERIMENTS


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()


FIRMWARE_IDENTITY_KEYS = (
    "px4_commit",
    "has_fw_soar_v_ent",
    "px4_binary_sha256",
    "liftdrag_main_cc_sha256",
    "liftdrag_so_sha256",
    "gazebo_advanced_plane_sdf_sha256",
    "allen_model_py_sha256",
    "allen_plugin_fn_sha256",
)


def verify_firmware_identity(cfg: dict) -> None:
    ident = cfg.get("firmware_identity") or {}
    if cfg.get("firmware_identity_required", True) and not ident:
        raise RuntimeError("g2_frozen.yaml must define firmware_identity for G2 v2")
    if not ident:
        return
    for key in FIRMWARE_IDENTITY_KEYS:
        if key not in ident or ident[key] in (None, ""):
            raise RuntimeError(f"firmware_identity.{key} is required but missing")
    expected_commit = ident.get("px4_commit")
    head = subprocess.run(
        ["git", "-C", str(PX4_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if expected_commit and head and not head.startswith(str(expected_commit)[:7]):
        raise RuntimeError(f"PX4 HEAD {head} != frozen px4_commit {expected_commit}")
    if ident.get("require_clean_px4_tree"):
        dirty = subprocess.run(
            ["git", "-C", str(PX4_ROOT), "status", "--porcelain=v1", "--", "src", "msg"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if dirty:
            raise RuntimeError("PX4 src/msg tree is dirty; commit or rebuild before counted runs")
    checks = {
        "px4_binary_sha256": PX4_BINARY,
        "liftdrag_main_cc_sha256": LIFTDRAG_SRC,
        "liftdrag_so_sha256": LIFTDRAG_SO,
        "gazebo_advanced_plane_sdf_sha256": PX4_ROOT / "Tools/simulation/gz/models/advanced_plane/model.sdf",
        "allen_model_py_sha256": ROOT / "allen_model.py",
    }
    fn_marker = ROOT / "tools" / ".allen_plugin_fn_sha256"
    if ident.get("allen_plugin_fn_sha256") and fn_marker.is_file():
        got_fn = fn_marker.read_text(encoding="utf-8").strip()
        if got_fn != ident["allen_plugin_fn_sha256"]:
            raise RuntimeError(
                f"allen_plugin_fn_sha256 mismatch: run sync_allen_probe_from_plugin.py ({got_fn})"
            )
    for key, path in checks.items():
        want = ident.get(key)
        if not want:
            continue
        got = sha256_file(path)
        if got != want:
            raise RuntimeError(f"{key} mismatch: got {got} expected {want}")


def thermal_admitted(link) -> bool:
    with link.lock:
        if link.status_wall_time is None:
            return False
        if time.time() - link.status_wall_time > STATUS_MAX_AGE_S:
            return False
        if link.effective_mode != SOARING_THERMAL_LOITER:
            return False
        return thermal_phase(link.phase)


async def hold_thermal_admitted(
    link,
    duration_s: float,
    mission_stop: asyncio.Event | None,
    sim_time_fn,
) -> bool:
    if duration_s <= 0:
        return thermal_admitted(link)
    t0 = sim_time_fn()
    if t0 is None:
        return False
    deadline = t0 + duration_s
    while True:
        if mission_stop is not None and mission_stop.is_set():
            return False
        if not thermal_admitted(link):
            return False
        now = sim_time_fn()
        if now is None:
            return False
        if now >= deadline:
            return True
        await asyncio.sleep(0.05)


def interpolate_leg(item_a, item_b, fraction: float) -> tuple[float, float]:
    lat = (item_a.x + fraction * (item_b.x - item_a.x)) / 1e7
    lon = (item_a.y + fraction * (item_b.y - item_a.y)) / 1e7
    return lat, lon


class Tee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log.flush()


class GazeboUpdraft:

    def __init__(self, zi_m: float, lifetime_s: float, period_s: float, log_path: Path) -> None:
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        os.environ.setdefault("GZ_IP", "127.0.0.1")
        sys.path.insert(0, str(GZ_MSGS))
        import gz.transport13 as gz
        import thermal_msg_pb2
        from gz.msgs10.clock_pb2 import Clock

        self._pb2 = thermal_msg_pb2
        self._zi = zi_m
        self._life_s = lifetime_s
        self._period_s = period_s
        self._sim_t: float | None = None
        self._columns: list[dict] = []
        self._lock = threading.Lock()
        self._log = log_path.open("w", encoding="utf-8")
        self._log.write("utc_ns,sim_t_s,gz_id,id,x_m,y_m,zi_m,wi_m_s,lifetime_s,birth_time_s,age_s\n")
        self._clock = gz.Node()
        if not self._clock.subscribe(Clock, "/world/default/clock", self._on_clock):
            raise RuntimeError("could not subscribe to /world/default/clock")
        self._node = gz.Node()
        self._pub = self._node.advertise("/world/default/thermal_updrafts", thermal_msg_pb2.ThermalGroup)
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop:
            self._publish()
            time.sleep(self._period_s)

    def _on_clock(self, msg) -> None:
        t = float(msg.sim.sec) + float(msg.sim.nsec) * 1e-9
        with self._lock:
            self._sim_t = t

    def wait_clock(self, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            with self._lock:
                if self._sim_t is not None:
                    return True
            time.sleep(0.1)
        return False

    def sim_time(self) -> float | None:
        with self._lock:
            return self._sim_t

    def set_columns(self, columns: list[dict]) -> None:
        with self._lock:
            self._columns = [dict(col, birth_sim_s=None, retired=False) for col in columns]

    def retire(self, column_id: str) -> None:
        with self._lock:
            for col in self._columns:
                if col["id"] == column_id:
                    col["retired"] = True
        self._publish()

    def give_birth(self, column_id: str, delay_s: float) -> float:
        with self._lock:
            if self._sim_t is None:
                raise RuntimeError("no Gazebo sim time for the thermal birth")
            birth = self._sim_t + delay_s
            for col in self._columns:
                if col["id"] == column_id:
                    if col["birth_sim_s"] is not None:
                        raise RuntimeError(f"{column_id} already born")
                    col["birth_sim_s"] = birth
                    break
            else:
                raise KeyError(column_id)
        self._publish()
        return birth

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=3.0)
        self._log.close()

    def _publish(self) -> None:
        msg = self._pb2.ThermalGroup()
        with self._lock:
            ever_born = any(col["birth_sim_s"] is not None for col in self._columns)
            born = [col for col in self._columns if col["birth_sim_s"] is not None and not col["retired"]]
            if not ever_born or self._sim_t is None:
                return
            sim_t = self._sim_t
            rows = []
            for col in born:
                thermal = msg.thermals.add()
                thermal.id = int(col["gz_id"])
                thermal.x = float(col["east_m"])
                thermal.y = float(col["north_m"])
                thermal.zi = self._zi
                thermal.wi = float(col["wi_m_s"])
                thermal.lifetime = self._life_s
                thermal.birth_time = float(col["birth_sim_s"])
                rows.append(
                    f"{time.time_ns()},{sim_t:.3f},{thermal.id},{col['id']},"
                    f"{thermal.x:.2f},{thermal.y:.2f},{self._zi:.1f},{thermal.wi:.2f},"
                    f"{self._life_s:.0f},{thermal.birth_time:.3f},{sim_t - thermal.birth_time:.3f}\n"
                )
            self._pub.publish(msg)
            if not self._log.closed:
                self._log.writelines(rows)
                self._log.flush()


def make_link():
    import rclpy
    from px4_msgs.msg import AutosoaringControl, AutosoaringStatus
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    in_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )
    out_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    class SoaringLink(Node):
        def __init__(self) -> None:
            super().__init__("g2_soaring_link")
            self.pub = self.create_publisher(AutosoaringControl, "/fmu/in/autosoaring_control", in_qos)
            self.create_subscription(AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, out_qos)
            self.lock = threading.Lock()
            self.mode = SOARING_OFF
            self.airspeed = NAN
            self.radius = NAN
            self.bank = NAN
            self.loiter_lat = 0.0
            self.loiter_lon = 0.0
            self.active = False
            self.alt_rel_m = None
            self.alt_amsl_m = None
            self.ref_alt_m = None
            self.lat = None
            self.lon = None
            self.down_m_s = None
            self.airspeed_m_s = None
            self.seq = None
            self.mission_total = None
            self.effective_mode = None
            self.phase = None
            self.exit_cause = None
            self.status_timestamp_us = None
            self.status_wall_time = None
            self.requested_mode = None
            self.guard_eas = None
            self.samples: list[dict] = []
            self.create_timer(0.5, self._republish)

        def note_position(self, relative_m, absolute_m, lat, lon) -> None:
            self.alt_rel_m = relative_m
            self.alt_amsl_m = absolute_m
            self.ref_alt_m = absolute_m - relative_m
            self.lat = lat
            self.lon = lon
            self._sample()

        def note_velocity(self, down_m_s: float) -> None:
            self.down_m_s = down_m_s

        def note_airspeed(self, airspeed_m_s: float) -> None:
            if math.isfinite(airspeed_m_s):
                self.airspeed_m_s = airspeed_m_s

        def _on_status(self, msg) -> None:
            with self.lock:
                self.status_timestamp_us = int(msg.timestamp)
                self.status_wall_time = time.time()
                self.effective_mode = int(msg.soaring_mode_effective)
                self.phase = int(msg.fmu_soaring_phase)
                self.exit_cause = int(msg.soaring_exit_cause)
                if hasattr(msg, "soaring_mode_requested"):
                    self.requested_mode = int(msg.soaring_mode_requested)
                if hasattr(msg, "guard_eas_m_s"):
                    self.guard_eas = float(msg.guard_eas_m_s)
            self._sample()

        def _sample(self) -> None:
            with self.lock:
                self.samples.append(
                    {
                        "t": time.time(),
                        "alt_rel_m": self.alt_rel_m,
                        "alt_amsl_m": self.alt_amsl_m,
                        "down_m_s": self.down_m_s,
                        "airspeed_m_s": self.airspeed_m_s,
                        "requested_mode": self.mode,
                        "effective_mode": self.effective_mode,
                        "fmu_phase": self.phase,
                        "exit_cause": self.exit_cause,
                        "guard_eas_m_s": self.guard_eas,
                        "mission_seq": self.seq,
                    }
                )

        def snapshot(self) -> list[dict]:
            with self.lock:
                return list(self.samples)

        def command(
            self,
            mode: int,
            airspeed: float = NAN,
            radius: float = NAN,
            bank: float = NAN,
            lat: float = 0.0,
            lon: float = 0.0,
        ) -> None:
            with self.lock:
                self.mode = mode
                self.airspeed = airspeed
                self.radius = radius
                self.bank = bank
                self.loiter_lat = lat
                self.loiter_lon = lon
                self.active = True
                self._publish_locked()

        def _republish(self) -> None:
            with self.lock:
                if self.active:
                    self._publish_locked()

        def _publish_locked(self) -> None:
            msg = AutosoaringControl()
            msg.timestamp = int(time.time() * 1_000_000)
            msg.soaring_mode = self.mode
            msg.loiter_radius_m = self.radius
            msg.loiter_lat = float(self.loiter_lat)
            msg.loiter_lon = float(self.loiter_lon)
            msg.airspeed_cmd = self.airspeed
            msg.bank_angle_cmd = self.bank
            msg.loiter_clockwise = True
            msg.soaring_phase = 0
            self.pub.publish(msg)

    return SoaringLink()


def free_grpc_port() -> int:
    for port in range(50061, 50120):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port for mavsdk_server")


async def wait_params_ready(drone, probe: str = "FW_AIRSPD_TRIM", timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    last_exc: Exception | None = None
    while time.time() < deadline:
        try:
            await asyncio.wait_for(drone.param.get_param_float(probe), timeout=15.0)
            return
        except Exception as exc:
            last_exc = exc
            await asyncio.sleep(2.0)
    raise RuntimeError(f"PX4 param interface not ready ({probe}): {last_exc}") from last_exc


async def set_checked(drone, name: str, value: float, retries: int = 5) -> float:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            await asyncio.wait_for(drone.param.set_param_float(name, float(value)), timeout=30.0)
            got = await asyncio.wait_for(drone.param.get_param_float(name), timeout=30.0)
            if abs(got - value) > 0.02:
                raise RuntimeError(f"{name} readback {got} != {value}")
            return got
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{name} failed after {retries} attempts: {last_exc}") from last_exc


async def wait_for(predicate, timeout_s: float, stop: asyncio.Event | None = None) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        if stop is not None and stop.is_set():
            return False
        await asyncio.sleep(0.1)
    return False


class Experiment:
    def __init__(self, cfg: dict, config_key: str, rep: int | None, pilot_alias: str | None = None):
        self.cfg = cfg
        self.config_key = config_key
        self.rep = rep
        self.pilot_alias = pilot_alias
        self.config = dict(cfg["configs"][config_key])
        tag = self.config["tag"]
        root = experiments_root(cfg)
        if rep is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            alias = (pilot_alias or tag).upper()
            self.id = f"G2_SITL_P_{alias}_{stamp}"
            self.dir = root / self.id
        else:
            self.id = f"G2_SITL_{tag}_RUN_{rep:02d}"
            self.dir = root / "runs" / self.id
        self.events_path = self.dir / "companion_events.csv"
        self.events: EventLog | None = None
        self.start_epoch = time.time()
        self.meta: dict = {}
        self.summary: dict = {}
        self.link = None
        self.updraft: GazeboUpdraft | None = None
        self._bag: subprocess.Popen | None = None
        eas = float(self.config["eas_m_s"])
        bank = float(self.config["bank_deg"])
        self.r_min = r_min_m(eas, bank)
        self.r_cmd = float(self.config["radius_factor"]) * self.r_min
        stall = float(cfg["params"]["FW_AIRSPD_STALL"])
        marg = float(cfg["params"]["FW_SOAR_V_MARG"])
        self.v_guard = v_guard_m_s(stall, bank, marg)

    def t(self) -> float:
        return time.time() - self.start_epoch

    def event(self, name: str, detail: str = "") -> None:
        print(f"[event] {name} {detail}".rstrip(), flush=True)
        if self.events is not None:
            self.events.write(self.t(), name, detail)

    def prepare_dir(self, force: bool) -> bool:
        if self.dir.exists():
            if run_is_complete(self.dir) and not force:
                print(f"{self.id} is already exploitable; skipping (use --force to redo)")
                return False
            attempts = self.dir.parent / "_attempts"
            attempts.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            moved = attempts / f"{self.id}_{stamp}"
            shutil.move(str(self.dir), moved)
            print(f"previous attempt moved to {moved}")
        self.dir.mkdir(parents=True, exist_ok=True)
        log = (self.dir / "process.log").open("a", encoding="utf-8")
        sys.stdout = Tee(sys.__stdout__, log)
        sys.stderr = Tee(sys.__stderr__, log)
        self.events = EventLog(self.events_path)
        return True

    def write_meta(self) -> None:
        (self.dir / "metadata.yaml").write_text(yaml.safe_dump(self.meta, sort_keys=False), encoding="utf-8")

    def write_versions(self) -> None:
        def run(cmd: list[str]) -> str:
            out = subprocess.run(cmd, capture_output=True, text=True)
            return (out.stdout or out.stderr).strip()

        diff = subprocess.run(
            ["git", "-C", str(PX4_ROOT), "diff", "HEAD", "--", "src", "msg"],
            capture_output=True, text=True,
        ).stdout
        untracked = run(["git", "-C", str(PX4_ROOT), "ls-files", "--others", "--exclude-standard", "--", "src", "msg"])
        untracked_files = [line for line in untracked.splitlines() if line]
        bundle = hashlib.sha256(diff.encode())
        for name in untracked_files:
            path = PX4_ROOT / name
            if path.is_file():
                bundle.update(name.encode())
                bundle.update(path.read_bytes())
        with (self.dir / "px4_working_tree.diff").open("w", encoding="utf-8") as handle:
            handle.write(diff)
            for name in untracked_files:
                path = PX4_ROOT / name
                if path.is_file():
                    handle.write(f"\n### untracked {name}\n")
                    handle.write(path.read_text(encoding="utf-8", errors="replace"))
        binary_sha = hashlib.sha256(PX4_BINARY.read_bytes()).hexdigest() if PX4_BINARY.is_file() else "missing"
        binary_mtime = (
            datetime.fromtimestamp(PX4_BINARY.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
            if PX4_BINARY.is_file() else "missing"
        )
        lines = [
            f"experiment_id={self.id}",
            f"started_utc={utc_now()}",
            f"ROS_DISTRO={os.environ.get('ROS_DISTRO', '')}",
            f"MicroXRCEAgent={shutil.which('MicroXRCEAgent') or 'missing'}",
            f"gz_sim={run(['gz', 'sim', '--versions']).replace(chr(10), ';')}",
            f"px4_head={run(['git', '-C', str(PX4_ROOT), 'rev-parse', 'HEAD'])}",
            f"px4_dirty={run(['git', '-C', str(PX4_ROOT), 'status', '--porcelain=v1', '--', 'src', 'msg']).replace(chr(10), ';')}",
            f"px4_src_diff_sha256={bundle.hexdigest()}",
            f"px4_binary_sha256={binary_sha}",
            f"px4_binary_mtime_utc={binary_mtime}",
        ]
        for repo in AUTO_ROOTS:
            head = run(["git", "-C", str(repo), "rev-parse", "HEAD"]) if repo.is_dir() else "missing"
            lines.append(f"{repo.name}_head={head}")
        (self.dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        def sha(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"

        loaded = loaded_liftdrag()
        with (self.dir / "versions.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"liftdrag_advanced_main_cc_sha256={sha(LIFTDRAG_SRC)}\n")
            handle.write(f"liftdrag_expected_so={LIFTDRAG_SO} sha256={sha(LIFTDRAG_SO)}\n")
            for path in loaded:
                handle.write(f"liftdrag_loaded_so={path} sha256={sha(Path(path))}\n")
        shutil.copy2(FROZEN, self.dir / "g2_frozen.yaml")
        shutil.copy2(ROOT / "allen_model.py", self.dir / "allen_model.py")
        shutil.copy2(self.cfg["mission"]["plan"], self.dir / "waypoints.plan")

    @staticmethod
    def px4_running() -> bool:
        return subprocess.run(["pgrep", "-x", "px4"], capture_output=True).returncode == 0

    def wait_px4(self, timeout_s: float = 600.0) -> None:
        deadline = time.monotonic() + timeout_s
        told = False
        while not self.px4_running():
            if not told:
                print("waiting for PX4 SITL (make px4_sitl gz_advanced_plane)", flush=True)
                told = True
            if time.monotonic() > deadline:
                raise RuntimeError("PX4 SITL not running")
            time.sleep(1.0)
        if told:
            time.sleep(10.0)
        if subprocess.run(["pgrep", "-f", "MicroXRCEAgent"], capture_output=True).returncode != 0:
            print("WARNING: MicroXRCEAgent not seen in process list", flush=True)

    def start_bag(self) -> None:
        log = (self.dir / "rosbag.log").open("a", encoding="utf-8")
        self._bag = subprocess.Popen(
            ["ros2", "bag", "record", "-o", str(self.dir / "rosbag"), *BAG_TOPICS],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def stop_bag(self) -> None:
        if self._bag is None:
            return
        try:
            os.killpg(self._bag.pid, signal.SIGINT)
            self._bag.wait(timeout=15)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(self._bag.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._bag = None

    def stop_sitl(self) -> None:
        if not self.px4_running():
            return
        try:
            print("stopping PX4 SITL and Gazebo (SIGINT)", flush=True)
        except BrokenPipeError:
            pass
        subprocess.run(["pkill", "-INT", "-x", "px4"], check=False)
        deadline = time.monotonic() + 20.0
        while self.px4_running() and time.monotonic() < deadline:
            time.sleep(0.2)
        if self.px4_running():
            subprocess.run(["pkill", "-TERM", "-x", "px4"], check=False)
            time.sleep(1.0)
        subprocess.run(["pkill", "-INT", "-f", "gz sim"], check=False)
        time.sleep(2.0)

    def save_trace(self) -> None:
        if self.link is None:
            return
        samples = self.link.snapshot()
        header = (
            "t_s,alt_rel_m,alt_amsl_m,down_m_s,airspeed_m_s,"
            "requested_mode,effective_mode,fmu_phase,exit_cause,guard_eas_m_s,mission_seq"
        )
        rows = [header]
        for sample in samples:
            rows.append(
                f"{sample['t'] - self.start_epoch:.3f},{sample['alt_rel_m']},{sample['alt_amsl_m']},"
                f"{sample['down_m_s']},{sample['airspeed_m_s']},"
                f"{sample['requested_mode']},{sample['effective_mode']},{sample['fmu_phase']},"
                f"{sample['exit_cause']},{sample['guard_eas_m_s']},{sample['mission_seq']}"
            )
        tmp = self.dir / "trace.csv.tmp"
        tmp.write_text("\n".join(rows) + "\n", encoding="utf-8")
        tmp.replace(self.dir / "trace.csv")
        print(f"trace.csv saved ({len(samples)} rows)", flush=True)

    def _build_columns(self, raw_items) -> list[dict]:
        by_seq = {item.seq: item for item in raw_items}
        columns = []
        for index, spec in enumerate(self.cfg["thermals"], start=1):
            start = by_seq[int(spec["from_seq"])]
            end = by_seq[int(spec["to_seq"])]
            if start.command != MAV_CMD_NAV_WAYPOINT or end.command != MAV_CMD_NAV_WAYPOINT:
                raise RuntimeError(f"thermal {spec['id']} is not between two NAV_WAYPOINT items")
            lat, lon = interpolate_leg(start, end, float(spec["fraction"]))
            east, north = haversine_xy(lat, lon)
            columns.append(
                {
                    "id": spec["id"],
                    "gz_id": index,
                    "wi_m_s": float(spec["wi_m_s"]),
                    "lifetime_s": float(self.cfg["thermal_model"]["lifetime_s"]),
                    "from_seq": int(spec["from_seq"]),
                    "to_seq": int(spec["to_seq"]),
                    "fraction": float(spec["fraction"]),
                    "lat": lat,
                    "lon": lon,
                    "east_m": east,
                    "north_m": north,
                }
            )
        return columns

    async def fly(self) -> None:
        import rclpy
        from mavsdk import System

        mission_cfg = self.cfg["mission"]
        seq_cfg = self.cfg["sequence"]
        thermal_model = self.cfg["thermal_model"]
        mission_alt_m = float(mission_cfg["mission_altitude_m"])
        ceiling_m = float(mission_cfg["ceiling_m"])
        hyst_m = float(mission_cfg["hyst_m"])
        floor_m = float(mission_cfg["floor_m"])
        trigger_distance_m = float(mission_cfg["entry_trigger_distance_m"])
        eas = float(self.config["eas_m_s"])
        bank = float(self.config["bank_deg"])

        plan = Path(mission_cfg["plan"])
        raw_items = load_mission_items(plan, mission_altitude_m=mission_alt_m)
        mission_csv = self.dir / "mission_uploaded.csv"
        write_mission_uploaded_csv(raw_items, mission_csv)
        stop_seq = penultimate_mission_seq(mission_csv)
        stop_geo = penultimate_geo_waypoint(mission_csv)
        if stop_seq != int(mission_cfg["stop_at_penultimate_seq"]):
            raise RuntimeError(f"penultimate seq {stop_seq} != frozen {mission_cfg['stop_at_penultimate_seq']}")
        takeoff_seq = next(item.seq for item in raw_items if item.command == MAV_CMD_NAV_TAKEOFF)
        nav_sequences = [item.seq for item in raw_items if item.command == MAV_CMD_NAV_WAYPOINT]
        first_nav_seq = next(seq for seq in nav_sequences if seq > takeoff_seq)
        landing_start_seq = next(item.seq for item in raw_items if item.command == MAV_CMD_DO_LAND_START)
        if landing_start_seq != int(mission_cfg["landing_start_seq"]):
            raise RuntimeError(f"DO_LAND_START seq {landing_start_seq} != frozen {mission_cfg['landing_start_seq']}")
        columns = self._build_columns(raw_items)
        if not lifecycle_enabled_in_sdf():
            raise RuntimeError("advanced_plane model.sdf has thermal_lifecycle_enabled != true; G2 needs it")
        loaded = loaded_liftdrag()
        if loaded != [os.path.realpath(LIFTDRAG_SO)]:
            raise RuntimeError(
                f"Gazebo loaded {loaded or 'no'} libLiftDragAdvanced1.so, expected {LIFTDRAG_SO}. "
                "model.sdf must name it by absolute path (~/.gz/sim/plugins is searched first)."
            )
        ref_cfg = self.cfg["reference"]
        orbit_cfg = self.cfg["orbit_zero"]
        r_orbit_zero = max(self.r_cmd, r_min_m(float(orbit_cfg["radius_speed_m_s"]), bank))
        self.r_orbit_zero = r_orbit_zero

        self.meta.update(
            {
                "experiment_id": self.id,
                "group": "G2",
                "environment": "SITL",
                "pilot_run": self.rep is None,
                "pilot_alias": self.pilot_alias,
                "config": self.config_key,
                "tag": self.config["tag"],
                "eas_m_s": eas,
                "bank_deg": bank,
                "radius_factor": float(self.config["radius_factor"]),
                "r_min_m": self.r_min,
                "r_cmd_m": self.r_cmd,
                "v_guard_m_s": self.v_guard,
                "repetition": self.rep,
                "seed": None if self.rep is None else self.cfg["campaign"]["seeds"].get(self.rep),
                "frozen": bool(self.cfg.get("frozen")),
                "plan": str(plan),
                "mission_altitude_m": mission_alt_m,
                "ceiling_m": ceiling_m,
                "hyst_m": hyst_m,
                "floor_m": floor_m,
                "stop_at_penultimate_seq": stop_seq,
                "landing_start_seq": landing_start_seq,
                "entry_trigger_distance_m": trigger_distance_m,
                "columns": columns,
                "thermal_model": dict(thermal_model),
                "lifecycle_enabled_in_model_sdf": lifecycle_enabled_in_sdf(),
                "liftdrag_loaded_so": loaded,
                "reference": dict(ref_cfg),
                "orbit_zero": dict(orbit_cfg),
                "r_orbit_zero_cmd_m": r_orbit_zero,
                "sequence": dict(seq_cfg),
                "started_utc": utc_now(),
            }
        )
        self.write_meta()

        self.updraft = GazeboUpdraft(
            float(thermal_model["zi_m"]),
            float(thermal_model["lifetime_s"]),
            float(thermal_model["publish_period_s"]),
            self.dir / "thermal.csv",
        )
        if not self.updraft.wait_clock(60.0):
            raise TimeoutError("Gazebo sim clock not received on /world/default/clock")

        grpc_port = free_grpc_port()
        print(f"connecting to {MAVLINK_URL} via mavsdk port {grpc_port}", flush=True)
        drone = System(port=grpc_port)
        await drone.connect(system_address=MAVLINK_URL)

        async def wait_connected() -> None:
            async for conn in drone.core.connection_state():
                if conn.is_connected:
                    return

        await asyncio.wait_for(wait_connected(), timeout=30.0)
        print("MAVSDK connected", flush=True)

        rclpy.init()
        link = make_link()
        self.link = link
        threading.Thread(target=lambda: rclpy.spin(link), daemon=True).start()
        px4_lines: list[str] = []
        in_air_box = {"in_air": None}

        async def track_position() -> None:
            async for pos in drone.telemetry.position():
                link.note_position(
                    float(pos.relative_altitude_m), float(pos.absolute_altitude_m),
                    float(pos.latitude_deg), float(pos.longitude_deg),
                )

        async def track_velocity() -> None:
            async for pv in drone.telemetry.position_velocity_ned():
                link.note_velocity(float(pv.velocity.down_m_s))

        async def track_airspeed() -> None:
            async for metrics in drone.telemetry.fixedwing_metrics():
                link.note_airspeed(float(metrics.airspeed_m_s))

        async def track_mission() -> None:
            async for progress in drone.mission_raw.mission_progress():
                link.seq = int(progress.current)
                link.mission_total = int(progress.total)

        async def track_status() -> None:
            async for status in drone.telemetry.status_text():
                px4_lines.append(str(status.text))
                print(f"PX4: {status.text}", flush=True)

        async def track_in_air() -> None:
            async for value in drone.telemetry.in_air():
                in_air_box["in_air"] = bool(value)

        for coro in (track_position(), track_velocity(), track_airspeed(),
                     track_mission(), track_status(), track_in_air()):
            asyncio.create_task(coro)

        def recent() -> str:
            return " | ".join(px4_lines[-6:]) if px4_lines else "no PX4 status text"

        async def wait_health() -> None:
            async for health in drone.telemetry.health():
                if health.is_global_position_ok and health.is_home_position_ok:
                    return

        await asyncio.wait_for(wait_health(), timeout=60.0)
        if not await wait_for(lambda: link.ref_alt_m is not None and in_air_box["in_air"] is not None, 30.0):
            raise RuntimeError("no global altitude reference or in_air state")
        if in_air_box["in_air"]:
            raise RuntimeError("vehicle already in air: restart PX4 SITL before each run")

        await wait_params_ready(drone)
        print("PX4 param interface ready", flush=True)

        if self.rep is not None:
            verify_firmware_identity(self.cfg)

        params = dict(self.cfg["params"])
        params["FW_ALT_MIN"] = link.ref_alt_m + floor_m
        params["FW_ALT_MAX"] = link.ref_alt_m + ceiling_m
        params["FW_ALT_HYST"] = hyst_m
        applied = {}
        for name, value in params.items():
            applied[name] = await set_checked(drone, name, float(value))
            self.event("param", f"{name}={applied[name]}")
        self.meta["ref_alt_amsl_m"] = link.ref_alt_m
        self.meta["params_applied"] = applied
        self.write_meta()

        self.updraft.set_columns(columns)
        self.event(
            "thermals_planned",
            " ".join(f"{c['id']}={c['wi_m_s']:.1f}" for c in columns) + " (none born yet)",
        )

        print(
            f"uploading {len(raw_items)} items at {mission_alt_m:.0f} m "
            f"({self.config_key} V={eas:.2f} φ={bank:.1f} r_cmd={self.r_cmd:.2f} r_min={self.r_min:.2f})",
            flush=True,
        )
        await drone.mission_raw.upload_mission(raw_items)
        await drone.mission.set_return_to_launch_after_mission(False)
        self.event("mission_uploaded", f"items={len(raw_items)} stop_seq={stop_seq}")
        await drone.mission_raw.set_current_mission_item(0)
        if not await wait_for(lambda: link.seq is not None and link.seq <= takeoff_seq, 10.0):
            raise RuntimeError(f"mission start index did not reset to takeoff; seq={link.seq}")
        self.event("mission_start_index_reset", f"seq={link.seq}")
        try:
            await drone.action.arm()
        except Exception as exc:
            raise RuntimeError(f"arm failed: {exc}. PX4: {recent()}") from exc
        self.event("armed")
        try:
            await drone.mission.start_mission()
        except Exception as exc:
            raise RuntimeError(f"mission start failed: {exc}. PX4: {recent()}") from exc
        self.event("mission_started")
        link.command(SOARING_OFF)

        mission_stop = asyncio.Event()

        async def watch_penultimate() -> None:
            while link.seq is None or not (first_nav_seq <= link.seq < stop_seq):
                await asyncio.sleep(0.2)
            while True:
                seq = -1 if link.seq is None else link.seq
                detail = penultimate_mission_end_detail(seq, link.lat, link.lon, stop_seq, stop_geo)
                if detail is not None:
                    self.event(END_EVENT, detail)
                    mission_stop.set()
                    return
                await asyncio.sleep(0.2)

        if not await wait_for(lambda: link.alt_rel_m is not None and link.alt_rel_m >= 15.0, 180.0):
            raise TimeoutError(f"still on the ground. PX4: {recent()}")
        self.event("airborne", f"alt_rel_m={link.alt_rel_m:.1f}")
        asyncio.create_task(watch_penultimate())
        if not await wait_for(lambda: link.seq is not None and link.seq >= first_nav_seq, 600.0):
            raise TimeoutError(f"NAV_TAKEOFF did not finish; seq={link.seq}")
        self.event("takeoff_done", f"seq={link.seq} alt_rel_m={link.alt_rel_m:.1f}")

        self.summary.update(
            {
                "config": self.config_key,
                "eas_m_s": eas,
                "bank_deg": bank,
                "r_min_m": self.r_min,
                "r_cmd_m": self.r_cmd,
                "v_guard_m_s": self.v_guard,
                "outcome": "interrupted",
                "windows": [],
            }
        )

        start_alt = mission_alt_m - float(seq_cfg["orbit_zero_start_alt_tolerance_m"])
        if not await wait_for(lambda: link.alt_rel_m is not None and link.alt_rel_m >= start_alt,
                              float(seq_cfg["climb_timeout_s"]), mission_stop):
            raise TimeoutError(f"mission altitude not reached for orbit 0; alt_rel_m={link.alt_rel_m}")
        await self._orbit_zero(link, "O0_PRE", seq_cfg, mission_stop, eas, bank)

        for column in columns:
            if mission_stop.is_set():
                break
            await self._fly_thermal_leg(
                link, column, seq_cfg, trigger_distance_m, mission_stop, eas, bank
            )

        if not mission_stop.is_set():
            await self._orbit_zero(link, "O0_POST", seq_cfg, mission_stop, eas, bank)

        print(f"mission continues; stop at the penultimate item (seq {stop_seq})", flush=True)
        if not await wait_for(mission_stop.is_set, float(seq_cfg["finish_timeout_s"])):
            self.event("penultimate_timeout", f"alt_rel_m={link.alt_rel_m} seq={link.seq}")
        self.summary["final_mission_seq"] = link.seq
        self.summary["mission_total"] = link.mission_total
        self.summary["final_alt_rel_m"] = link.alt_rel_m
        self.summary["outcome"] = "flown"

    async def _fly_thermal_leg(self, link, column, seq_cfg, trigger_distance_m, mission_stop, eas, bank) -> None:
        entry_seq = int(column["to_seq"])
        approach_timeout = float(seq_cfg["approach_timeout_s"])

        def column_distance() -> float:
            if link.lat is None or link.lon is None:
                return math.inf
            east, north = haversine_xy(link.lat, link.lon)
            return math.hypot(east - column["east_m"], north - column["north_m"])

        if not await wait_for(
            lambda: link.seq is not None and link.seq >= entry_seq, approach_timeout, mission_stop
        ):
            self.event("thermal_leg_missed", f"{column['id']} seq={link.seq}")
            self.summary.setdefault("missed", []).append({"id": column["id"], "outcome": "leg_missed"})
            return
        reached = await wait_for(
            lambda: link.seq != entry_seq or column_distance() <= trigger_distance_m,
            approach_timeout,
            mission_stop,
        )
        if not reached or link.seq != entry_seq:
            self.event("thermal_not_reached", f"{column['id']} seq={link.seq} dist={column_distance():.1f}")
            self.summary.setdefault("missed", []).append({"id": column["id"], "outcome": "not_reached"})
            return

        model = self.cfg["thermal_model"]
        ref = self.cfg["reference"]
        record = await self._request_orbit(
            link, column["id"], "thermal", seq_cfg, mission_stop, eas, bank, self.r_cmd,
            lat=column["lat"], lon=column["lon"], extra={"wi_m_s": column["wi_m_s"],
                                                         "column_distance_m": column_distance()},
        )
        if record["admitted"]:
            pre_birth_s = float(ref["capture_settle_s"]) + float(ref["baseline_s"])
            sim_now = self.updraft.sim_time
            if not await hold_thermal_admitted(link, pre_birth_s, mission_stop, sim_now):
                record["admitted"] = False
                record["window_valid"] = False
                record["admit_failure"] = "admission_not_held_pre_birth"
                self.event(
                    "thermal_pre_birth_hold_failed",
                    f"{column['id']} need_continuous_admit_s={pre_birth_s:.1f}",
                )
        if record["admitted"]:
            birth = self.updraft.give_birth(column["id"], 0.0)
            record["birth_sim_s"] = birth
            record["pre_birth_completed_sim_s"] = birth
            self.event(
                "thermal_birth",
                f"{column['id']} birth_sim_s={birth:.3f} wi={column['wi_m_s']:.1f} delay_after_hold=0",
            )
            end_sim = (birth + float(model["lifetime_s"])
                       + float(ref["expiry_settle_s"]) + float(ref["baseline_s"]))
            await self._hold(link, record, end_sim, mission_stop)
            if record["safety_exit_cause"]:
                self.updraft.retire(column["id"])
                self.event("thermal_retired", f"{column['id']} after safety exit")
            record["end_sim_s"] = self.updraft.sim_time()
        await self._release(link, record, seq_cfg, mission_stop)

    async def _orbit_zero(self, link, label, seq_cfg, mission_stop, eas, bank) -> None:
        orbit = self.cfg["orbit_zero"]
        min_eas = float(orbit["min_entry_eas_m_s"])
        fast = await wait_for(
            lambda: link.airspeed_m_s is not None and link.airspeed_m_s >= min_eas,
            float(orbit["entry_speed_timeout_s"]), mission_stop,
        )
        if not fast:
            self.event("orbit_zero_entry_speed_timeout", f"{label} eas={link.airspeed_m_s}")
        record = await self._request_orbit(link, label, "orbit_zero", seq_cfg, mission_stop, eas, bank,
                                           self.r_orbit_zero)
        if record["admitted"]:
            sim_t = self.updraft.sim_time()
            await self._hold(link, record, sim_t + float(orbit["settle_s"]) + float(orbit["duration_s"]),
                             mission_stop)
            record["end_sim_s"] = self.updraft.sim_time()
        await self._release(link, record, seq_cfg, mission_stop)

    async def _hold(self, link, record: dict, target_sim_s: float, mission_stop) -> None:
        def done() -> bool:
            now = self.updraft.sim_time()
            return bool(link.exit_cause) or (now is not None and now >= target_sim_s)

        await wait_for(done, 3600.0, mission_stop)
        if link.exit_cause:
            record["safety_exit_cause"] = int(link.exit_cause)
            record["safety_exit_sim_s"] = self.updraft.sim_time()
            record["window_valid"] = False
            self.event("safety_exit", f"{record['label']} cause={link.exit_cause} "
                                      f"eas={link.airspeed_m_s} guard={link.guard_eas} seq={link.seq}")

    async def _request_orbit(self, link, label, kind, seq_cfg, mission_stop, eas, bank, radius,
                             lat: float = 0.0, lon: float = 0.0, extra: dict | None = None) -> dict:
        sim_request = self.updraft.sim_time()
        link.command(SOARING_THERMAL_LOITER, airspeed=eas, radius=radius, bank=bank, lat=lat, lon=lon)
        self.event(
            "orbit_request",
            f"{label} kind={kind} seq={link.seq} alt_rel_m={link.alt_rel_m} eas={link.airspeed_m_s} "
            f"sim_s={sim_request} V={eas:.3f} bank={bank:.1f} r_cmd={radius:.2f} r_min={self.r_min:.2f}",
        )
        admitted = await wait_for(
            lambda: thermal_admitted(link) or bool(link.exit_cause),
            float(seq_cfg["admit_timeout_s"]),
            mission_stop,
        )
        admitted = bool(admitted and thermal_admitted(link))
        sim_admit = self.updraft.sim_time() if admitted else None
        record = {
            "label": label,
            "kind": kind,
            "sim_request_s": sim_request,
            "sim_admit_s": sim_admit,
            "admit_delay_s": None if sim_admit is None else sim_admit - sim_request,
            "admitted": admitted,
            "exit_cause": link.exit_cause,
            "alt_rel_m_at_admit": link.alt_rel_m,
            "birth_sim_s": None,
            "end_sim_s": None,
            "pin_lat": lat if lat else link.lat,
            "pin_lon": lon if lon else link.lon,
            "r_cmd_m": radius,
            "eas_at_request_m_s": link.airspeed_m_s,
            "safety_exit_cause": None,
            "safety_exit_sim_s": None,
            "window_valid": admitted,
        }
        record.update(extra or {})
        self.event("orbit_admitted" if admitted else "orbit_not_admitted",
                   f"{label} phase={link.phase} exit={link.exit_cause} delay_s={record['admit_delay_s']}")
        return record

    async def _release(self, link, record, seq_cfg, mission_stop) -> None:
        link.command(SOARING_OFF)
        record["sim_off_s"] = self.updraft.sim_time()
        self.event("soaring_off_sent", f"{record['label']} seq={link.seq} alt_rel_m={link.alt_rel_m}")
        self.summary["windows"].append(record)
        self.write_windows()
        await wait_for(mission_stop.is_set, float(seq_cfg["off_motorized_s"]))

    def write_windows(self) -> None:
        fields = ["label", "kind", "wi_m_s", "sim_request_s", "sim_admit_s", "admit_delay_s", "admitted",
                  "exit_cause", "alt_rel_m_at_admit", "birth_sim_s", "end_sim_s", "sim_off_s",
                  "pin_lat", "pin_lon", "column_distance_m", "r_cmd_m", "eas_at_request_m_s",
                  "safety_exit_cause", "safety_exit_sim_s", "window_valid"]
        with (self.dir / "windows.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.summary["windows"])

    def run_flight(self) -> int:
        try:
            asyncio.run(self.fly())
            return 0
        finally:
            if self.updraft is not None:
                self.updraft.stop()
            self.save_trace()
            try:
                import rclpy

                if self.link is not None:
                    self.link.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass

    def collect_ulog(self) -> Path | None:
        from pyulog import ULog

        min_alt = float(self.cfg["mission"]["mission_altitude_m"]) - 50.0
        candidates = sorted(
            (p for p in LOG_ROOT.rglob("*.ulg") if p.stat().st_mtime >= self.start_epoch),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            try:
                ulog = ULog(str(path), ["vehicle_local_position"])
                local = next(d.data for d in ulog.data_list if d.name == "vehicle_local_position" and d.multi_id == 0)
                max_alt = float((-local["z"]).max())
            except Exception as exc:
                print(f"skip {path}: {exc}", flush=True)
                continue
            if max_alt < min_alt:
                print(f"skip {path}: max altitude {max_alt:.1f} m, not this flight", flush=True)
                continue
            target = self.dir / path.name
            shutil.copy2(path, target)
            flight = self.dir / "flight.ulg"
            if flight.is_symlink() or flight.exists():
                flight.unlink()
            flight.symlink_to(path.name)
            (self.dir / "ulog_path.txt").write_text(f"ulog={path}\nmax_alt_m={max_alt:.1f}\n", encoding="utf-8")
            print(f"ulog={path} (max altitude {max_alt:.1f} m)", flush=True)
            return target
        print("no ULog of this flight was written", flush=True)
        return None

    def extract(self, ulog: Path) -> None:
        cmd = [
            sys.executable, str(ROOT / "extract_g2_ulog.py"),
            "--ulog", str(ulog), "--out-dir", str(self.dir), "--frozen", str(FROZEN),
        ]
        print(f"[extract] {' '.join(cmd)}", flush=True)
        out = subprocess.run(cmd, capture_output=True, text=True)
        print(out.stdout + out.stderr, flush=True)

    def finalize(self, code: int, reason: str) -> None:
        self.summary.update({"exit_code": code, "reason": reason, "penultimate_reached": mission_ended(self.events_path)})
        try:
            (self.dir / "summary.json").write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        try:
            self.stop_sitl()
        except Exception as exc:
            try:
                print(f"stop_sitl failed: {exc}", flush=True)
            except BrokenPipeError:
                pass
        try:
            self.stop_bag()
        except Exception:
            pass
        try:
            ulog = self.collect_ulog()
            if ulog is not None:
                self.extract(ulog)
        except Exception as exc:
            try:
                print(f"ulog collect/extract failed: {exc}", flush=True)
            except BrokenPipeError:
                pass
        verdict = "COMPLETE" if run_is_complete(self.dir) else "INCOMPLETE"
        try:
            (self.dir / "run_status.txt").write_text(f"{verdict} reason={reason} code={code}\n", encoding="utf-8")
        except OSError:
            pass
        try:
            print(f"RESULT {self.id}: {verdict} finished_utc={utc_now()}", flush=True)
        except BrokenPipeError:
            pass


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mission_ended(path: Path) -> bool:
    return any(row.get("event") == END_EVENT for row in read_events(path))


def experiment_status(exp: Path) -> str:
    metrics = exp / "metrics.csv"
    if not metrics.is_file():
        return "infrastructure"
    rows = list(csv.DictReader(metrics.open(encoding="utf-8")))
    if not rows:
        return "infrastructure"
    if rows[0].get("valid", "").lower() != "true":
        return "experimental_invalid"
    if rows[0].get("success", "").lower() == "true":
        return "operational_success"
    return "operational_failure"


def run_is_complete(exp: Path) -> bool:
    return experiment_status(exp) in ("operational_success", "operational_failure")


MAIN_CONFIGS = ("T1", "T2", "T3", "T4", "T5", "T6")
BOUNDARY_CONFIGS = (
    "B_UNDER_R", "B_EXACT_R", "B_OVER_R",
    "B_UNDER_V", "B_EXACT_V", "B_OVER_V",
)
MAIN_ORDER = (
    ("T1", "T2", "T3", "T4", "T5", "T6"),
    ("T3", "T1", "T5", "T2", "T6", "T4"),
    ("T6", "T4", "T2", "T5", "T1", "T3"),
    ("T2", "T5", "T6", "T1", "T4", "T3"),
    ("T5", "T3", "T1", "T6", "T2", "T4"),
    ("T4", "T6", "T2", "T3", "T1", "T5"),
    ("T1", "T4", "T6", "T2", "T5", "T3"),
    ("T3", "T6", "T4", "T5", "T1", "T2"),
    ("T6", "T2", "T1", "T4", "T3", "T5"),
    ("T4", "T1", "T5", "T3", "T6", "T2"),
)


def campaign_jobs(cfg: dict) -> list[dict]:
    campaign = cfg.get("campaign") or {}
    n_rep = int(campaign.get("repetitions") or 1)
    known = set(cfg.get("configs") or {})
    jobs: list[dict] = []
    seen: set[tuple[int, str]] = set()

    def add(rep: int, config: str) -> None:
        if config not in known or rep < 1 or rep > n_rep:
            return
        key = (rep, config)
        if key in seen:
            return
        seen.add(key)
        jobs.append({"rep": rep, "config": config})

    for row in campaign.get("order") or []:
        add(int(row["rep"]), str(row["config"]))
    for rep in range(1, n_rep + 1):
        for config in MAIN_ORDER[(rep - 1) % len(MAIN_ORDER)]:
            add(rep, config)
    for rep in range(1, n_rep + 1):
        for config in BOUNDARY_CONFIGS:
            add(rep, config)
    for rep in range(1, n_rep + 1):
        for config in known:
            add(rep, config)
    return jobs


def resolve_choice(cfg: dict, choice: str) -> tuple[str, str | None]:
    pilots = cfg.get("pilots") or {}
    if choice in pilots:
        return str(pilots[choice]), choice
    if choice in cfg["configs"]:
        return choice, None
    raise SystemExit(f"unknown G2 config '{choice}'. Use a pilot alias or a config key.")


def main() -> int:
    cfg = load_frozen()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choices = sorted(set(cfg["configs"]) | set(cfg.get("pilots") or {}))
    parser.add_argument("config", choices=choices, help="pilot alias (clamp|exact|open) or T1..T6 / B_*")
    parser.add_argument("--rep", type=int, choices=range(1, int(cfg["campaign"]["repetitions"]) + 1),
                        help="counted run RUN_01.. ; omit for a pilot run")
    parser.add_argument("--force", action="store_true", help="redo a run that is already complete")
    args = parser.parse_args()
    config_key, pilot_alias = resolve_choice(cfg, args.config)
    if args.rep is not None:
        if not cfg.get("frozen"):
            print("g2_frozen.yaml is not frozen: counted runs are refused. Run pilots, then set frozen: true.")
            return 2
        if pilot_alias is not None:
            print("pilot aliases cannot be used with --rep. Use T1..T6 or B_*.")
            return 2

    exp = Experiment(cfg, config_key, args.rep, pilot_alias=pilot_alias)
    if not exp.prepare_dir(args.force):
        return 0
    print(
        f"experiment_id={exp.id} config={config_key} V={exp.config['eas_m_s']} "
        f"bank={exp.config['bank_deg']} r_cmd={exp.r_cmd:.2f} r_min={exp.r_min:.2f} started_utc={utc_now()}"
    )
    subprocess.run(["pkill", "-9", "-f", "mavsdk_server"], check=False)
    time.sleep(0.5)

    def on_signal(signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    code, reason = 1, "error"
    try:
        exp.wait_px4()
        exp.write_versions()
        exp.start_bag()
        code = exp.run_flight()
        reason = "normal"
    except KeyboardInterrupt:
        code, reason = 130, "interrupted"
    except Exception as exc:
        print(f"runner error: {exc}", flush=True)
        exp.summary["error"] = str(exc)
    finally:
        exp.finalize(code, reason)
    return 0 if run_is_complete(exp.dir) else (code or 3)


if __name__ == "__main__":
    exit_code = main()
    subprocess.run(["pkill", "-9", "-f", "mavsdk_server"], check=False)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
