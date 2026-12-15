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
from extract_g3_ulog import fw_soar_v_ent_required
from verify_g3_firmware import firmware_identity_mismatches

FROZEN = ROOT / "g3_frozen.yaml"
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
AUTO_ROOTS = (Path("/home/radhouene/autosoaring"), Path("/home/radhouene/autosoaring_app"))
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
PX4_BINARY = PX4_ROOT / "build/px4_sitl_default/bin/px4"
GZ_MSGS = PX4_ROOT / "Tools/simulation/gz/GZ_Msgs/python"
EXPERIMENTS = ROOT.parent / "experiments" / "G3"
MAVLINK_URL = "udpin://0.0.0.0:14540"
BAG_TOPICS = ["/fmu/in/autosoaring_control", "/fmu/out/autosoaring_status"]
NAN = float("nan")

MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_DO_LAND_START = 189

SOARING_OFF = 0
SOARING_GLIDE_FIXED = 1
SOARING_THERMAL_LOITER = 3

PHASE_GLIDING = 1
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


def thermal_phase(phase: int | None) -> bool:
    return phase in (PHASE_SEARCHING, PHASE_THERMAL)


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
        self._pinned = False
        self._x = 0.0
        self._y = 0.0
        self._wi = 0.0
        self._lock = threading.Lock()
        self._log = log_path.open("w", encoding="utf-8")
        self._log.write("utc_ns,sim_t_s,id,x_m,y_m,zi_m,wi_m_s,lifetime_s,birth_time_s\n")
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
            with self._lock:
                pinned = self._pinned
            if pinned:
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

    def pin(self, lat: float, lon: float, wi_m_s: float) -> tuple[float, float]:
        east, north = haversine_xy(lat, lon)
        with self._lock:
            self._x = east
            self._y = north
            self._wi = wi_m_s
            self._pinned = True
        self._publish()
        return east, north

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=3.0)
        self._log.close()

    def _publish(self) -> None:
        msg = self._pb2.ThermalGroup()
        with self._lock:
            if not (self._pinned and self._sim_t is not None):
                return
            sim_t = self._sim_t
            thermal = msg.thermals.add()
            thermal.id = 1
            thermal.x = self._x
            thermal.y = self._y
            thermal.zi = self._zi
            thermal.wi = self._wi
            thermal.lifetime = self._life_s
            thermal.birth_time = sim_t - 0.5 * self._life_s
            self._pub.publish(msg)
            if not self._log.closed:
                self._log.write(
                    f"{time.time_ns()},{sim_t:.3f},1,{self._x:.2f},{self._y:.2f},{self._zi:.1f},"
                    f"{self._wi:.2f},{self._life_s:.0f},{thermal.birth_time:.3f}\n"
                )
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
            super().__init__("g3_soaring_link")
            self.pub = self.create_publisher(AutosoaringControl, "/fmu/in/autosoaring_control", in_qos)
            self.create_subscription(AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, out_qos)
            self.lock = threading.Lock()
            self.mode = SOARING_OFF
            self.airspeed = NAN
            self.radius = NAN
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
            self.status_t = None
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

        def status_fresh(self, max_age_s: float = 1.5) -> bool:
            return self.status_t is not None and (time.time() - self.status_t) < max_age_s

        def admitted(self, mode: int) -> bool:
            return self.effective_mode == mode and thermal_phase(self.phase) and self.status_fresh()

        def _on_status(self, msg) -> None:
            self.effective_mode = int(msg.soaring_mode_effective)
            self.phase = int(msg.fmu_soaring_phase)
            self.exit_cause = int(msg.soaring_exit_cause)
            self.status_t = time.time()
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
                        "mission_seq": self.seq,
                    }
                )

        def snapshot(self) -> list[dict]:
            with self.lock:
                return list(self.samples)

        def command(self, mode: int, airspeed: float = NAN, radius: float = NAN) -> None:
            with self.lock:
                self.mode = mode
                self.airspeed = airspeed
                self.radius = radius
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
            msg.loiter_lat = 0.0
            msg.loiter_lon = 0.0
            msg.airspeed_cmd = self.airspeed
            msg.bank_angle_cmd = NAN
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
    def __init__(self, cfg: dict, strength: str, rep: int | None):
        self.cfg = cfg
        self.strength = strength
        self.rep = rep
        self.wi_m_s = float(cfg["strengths"][strength]["wi_m_s"])
        tag = cfg["strengths"][strength]["tag"]
        if rep is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.id = f"G3_SITL_{tag}_PILOT_{stamp}"
            self.dir = EXPERIMENTS / self.id
        else:
            self.id = f"G3_SITL_{tag}_RUN_{rep:02d}"
            self.dir = EXPERIMENTS / "runs" / self.id
        self.events_path = self.dir / "companion_events.csv"
        self.events: EventLog | None = None
        self.start_epoch = time.time()
        self.meta: dict = {}
        self.summary: dict = {}
        self.link = None
        self.updraft: GazeboUpdraft | None = None
        self._bag: subprocess.Popen | None = None

    def t(self) -> float:
        return time.time() - self.start_epoch

    def event(self, name: str, detail: str = "") -> None:
        print(f"[event] {name} {detail}".rstrip(), flush=True)
        if self.events is not None:
            self.events.write(self.t(), name, detail)


    def prepare_dir(self, force: bool) -> bool:
        if self.dir.exists():
            if run_is_complete(self.dir) and not force:
                print(f"{self.id} is already exploitable (valid experiment); skipping (use --force to redo)")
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
        diff_sha = bundle.hexdigest()
        tree_diff_sha = hashlib.sha256((self.dir / "px4_working_tree.diff").read_bytes()).hexdigest()
        px4_head = run(["git", "-C", str(PX4_ROOT), "rev-parse", "HEAD"])
        ident = self.cfg.get("firmware_identity") or {}
        got = {
            "px4_commit": px4_head,
            "px4_src_diff_sha256": diff_sha,
            "px4_binary_sha256": binary_sha,
            "px4_working_tree_diff_sha256": tree_diff_sha,
        }
        problems = firmware_identity_mismatches(ident, got)
        identity_match = not problems
        for problem in problems:
            print(f"WARNING: {problem}", flush=True)
        self.meta["firmware_identity_match"] = identity_match
        lines = [
            f"experiment_id={self.id}",
            f"started_utc={utc_now()}",
            f"ROS_DISTRO={os.environ.get('ROS_DISTRO', '')}",
            f"MicroXRCEAgent={shutil.which('MicroXRCEAgent') or 'missing'}",
            f"gz_sim={run(['gz', 'sim', '--versions']).replace(chr(10), ';')}",
            f"px4_head={px4_head}",
            f"px4_dirty={run(['git', '-C', str(PX4_ROOT), 'status', '--porcelain=v1', '--', 'src', 'msg']).replace(chr(10), ';')}",
            f"px4_src_diff_sha256={diff_sha}",
            f"px4_binary_sha256={binary_sha}",
            f"px4_working_tree_diff_sha256={tree_diff_sha}",
            f"px4_binary_mtime_utc={binary_mtime}",
            f"firmware_identity_match={str(identity_match).lower()}",
        ]
        for repo in AUTO_ROOTS:
            head = run(["git", "-C", str(repo), "rev-parse", "HEAD"]) if repo.is_dir() else "missing"
            lines.append(f"{repo.name}_head={head}")
        (self.dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        shutil.copy2(FROZEN, self.dir / "g3_frozen.yaml")
        shutil.copy2(self.cfg["mission"]["plan"], self.dir / "waypoints.plan")
        if problems and self.rep is not None:
            raise RuntimeError(
                "firmware identity differs from freeze; not arming: " + "; ".join(problems)
            )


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
            "requested_mode,effective_mode,fmu_phase,exit_cause,mission_seq"
        )
        rows = [header]
        for sample in samples:
            rows.append(
                f"{sample['t'] - self.start_epoch:.3f},{sample['alt_rel_m']},{sample['alt_amsl_m']},"
                f"{sample['down_m_s']},{sample['airspeed_m_s']},"
                f"{sample['requested_mode']},{sample['effective_mode']},{sample['fmu_phase']},"
                f"{sample['exit_cause']},{sample['mission_seq']}"
            )
        tmp = self.dir / "trace.csv.tmp"
        tmp.write_text("\n".join(rows) + "\n", encoding="utf-8")
        tmp.replace(self.dir / "trace.csv")
        print(f"trace.csv saved ({len(samples)} rows)", flush=True)


    async def fly(self) -> None:
        import rclpy
        from mavsdk import System

        mission_cfg = self.cfg["mission"]
        seq_cfg = self.cfg["sequence"]
        thermal_cfg = self.cfg["thermal"]
        mission_alt_m = float(mission_cfg["mission_altitude_m"])
        ceiling_m = float(mission_cfg["ceiling_m"])
        hyst_m = float(mission_cfg["hyst_m"])
        floor_m = float(mission_cfg["floor_m"])
        hyst_floor_m = ceiling_m - hyst_m
        radius = float(seq_cfg["loiter_radius_m"])
        glide_airspeed = float(seq_cfg["glide_airspeed_m_s"])
        thermal_glide_airspeed = float(seq_cfg["thermal_airspeed_glide_m_s"])

        def publish_thermal(climb_phase: bool) -> None:
            if climb_phase:
                link.command(SOARING_THERMAL_LOITER, radius=radius)
            else:
                link.command(SOARING_THERMAL_LOITER, thermal_glide_airspeed, radius)

        if ceiling_m <= mission_alt_m:
            raise ValueError(f"ceiling {ceiling_m:.0f} m must be above the mission altitude {mission_alt_m:.0f} m")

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
        leg = mission_cfg["thermal_leg"]
        by_seq = {item.seq: item for item in raw_items}
        leg_from, leg_to = by_seq[int(leg["from_seq"])], by_seq[int(leg["to_seq"])]
        if leg_from.command != MAV_CMD_NAV_WAYPOINT or leg_to.command != MAV_CMD_NAV_WAYPOINT:
            raise RuntimeError(f"thermal leg {leg} is not between two NAV_WAYPOINT items")
        fraction = float(leg["fraction"])
        thermal_lat = (leg_from.x + fraction * (leg_to.x - leg_from.x)) / 1e7
        thermal_lon = (leg_from.y + fraction * (leg_to.y - leg_from.y)) / 1e7
        entry_trigger_seq = int(leg["to_seq"])
        trigger_distance_m = float(mission_cfg["entry_trigger_distance_m"])
        landing_start_seq = next(item.seq for item in raw_items if item.command == MAV_CMD_DO_LAND_START)
        if landing_start_seq != int(mission_cfg["landing_start_seq"]):
            raise RuntimeError(f"DO_LAND_START seq {landing_start_seq} != frozen {mission_cfg['landing_start_seq']}")

        self.meta.update(
            {
                "experiment_id": self.id,
                "group": "G3",
                "environment": "SITL",
                "pilot_run": self.rep is None,
                "strength": self.strength,
                "wi_m_s": self.wi_m_s,
                "repetition": self.rep,
                "seed": None if self.rep is None else self.cfg["campaign"]["seeds"][self.rep],
                "frozen": bool(self.cfg.get("frozen")),
                "plan": str(plan),
                "mission_altitude_m": mission_alt_m,
                "ceiling_m": ceiling_m,
                "hyst_m": hyst_m,
                "hyst_floor_m": hyst_floor_m,
                "floor_m": floor_m,
                "stop_at_penultimate_seq": stop_seq,
                "thermal_leg": dict(leg),
                "entry_trigger_seq": entry_trigger_seq,
                "entry_trigger_distance_m": trigger_distance_m,
                "landing_start_seq": landing_start_seq,
                "thermal": dict(thermal_cfg),
                "thermal_lat": thermal_lat,
                "thermal_lon": thermal_lon,
                "sequence": dict(seq_cfg),
                "dds_fault": False,
                "started_utc": utc_now(),
            }
        )
        self.write_meta()

        self.updraft = GazeboUpdraft(
            float(thermal_cfg["zi_m"]), float(thermal_cfg["lifetime_s"]),
            float(thermal_cfg["publish_period_s"]), self.dir / "thermal.csv",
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

        params = dict(self.cfg["params"])
        params["FW_ALT_MIN"] = link.ref_alt_m + floor_m
        params["FW_ALT_MAX"] = link.ref_alt_m + ceiling_m
        params["FW_ALT_HYST"] = hyst_m
        has_v_ent = fw_soar_v_ent_required(self.cfg)
        if has_v_ent:
            if "FW_SOAR_V_ENT" not in params:
                raise RuntimeError("has_fw_soar_v_ent is true but params.FW_SOAR_V_ENT is not frozen")
        else:
            params.pop("FW_SOAR_V_ENT", None)
        applied = {}
        for name, value in params.items():
            applied[name] = await set_checked(drone, name, float(value))
            self.event("param", f"{name}={applied[name]}")
        self.meta["ref_alt_amsl_m"] = link.ref_alt_m
        self.meta["params_applied"] = applied
        self.write_meta()

        east, north = self.updraft.pin(thermal_lat, thermal_lon, self.wi_m_s)
        self.meta["thermal_east_m"] = east
        self.meta["thermal_north_m"] = north
        self.write_meta()
        self.event("thermal_pinned", f"lat={thermal_lat:.7f} lon={thermal_lon:.7f} wi_m_s={self.wi_m_s:.1f}")

        print(f"uploading {len(raw_items)} items at {mission_alt_m:.0f} m "
              f"({self.strength}, wi={self.wi_m_s:.1f} m/s, ceiling={ceiling_m:.0f} m)", flush=True)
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

        climb_timeout = float(seq_cfg["climb_timeout_s"])
        col_east, col_north = haversine_xy(thermal_lat, thermal_lon)

        def column_distance() -> float:
            if link.lat is None or link.lon is None:
                return math.inf
            east, north = haversine_xy(link.lat, link.lon)
            return math.hypot(east - col_east, north - col_north)

        if not await wait_for(lambda: link.seq is not None and link.seq >= entry_trigger_seq, climb_timeout):
            raise TimeoutError(f"did not reach the thermal leg towards seq {entry_trigger_seq}; seq={link.seq}")
        if not await wait_for(lambda: link.seq != entry_trigger_seq or column_distance() <= trigger_distance_m,
                              climb_timeout):
            raise TimeoutError(f"never within {trigger_distance_m:.0f} m of the column; seq={link.seq}")
        if link.seq != entry_trigger_seq:
            raise RuntimeError(f"left the thermal leg (seq {link.seq}) before passing over the column")
        start_alt = mission_alt_m - float(seq_cfg["start_altitude_tolerance_m"])
        if link.alt_rel_m is None or link.alt_rel_m < start_alt:
            raise RuntimeError(f"altitude {link.alt_rel_m} m below the registered start {start_alt:.0f} m")

        publish_thermal(climb_phase=True)
        self.event("thermal_request",
                   f"seq={link.seq} alt_rel_m={link.alt_rel_m:.1f} column_distance_m={column_distance():.1f}")
        self.summary.update({"strength": self.strength, "wi_m_s": self.wi_m_s, "ceiling_m": ceiling_m,
                             "hyst_m": hyst_m, "outcome": "interrupted", "ceiling_crossed": False,
                             "entry_seq": link.seq, "entry_alt_rel_m": link.alt_rel_m})
        first_admitted = await wait_for(
            lambda: link.admitted(SOARING_THERMAL_LOITER) or bool(link.exit_cause),
            float(seq_cfg["admit_timeout_s"]),
            mission_stop,
        )
        if link.exit_cause and not link.admitted(SOARING_THERMAL_LOITER):
            self.summary["outcome"] = "safety_exit_before_ceiling"
            self.event("safety_exit_before_admission",
                       f"exit_cause={link.exit_cause} alt_rel_m={link.alt_rel_m}")
            link.command(SOARING_OFF)
            self.event("soaring_off_sent", f"seq={link.seq}")
            first_admitted = False
        elif not first_admitted:
            raise TimeoutError(
                f"soaring admission timeout mode={SOARING_THERMAL_LOITER} "
                f"effective={link.effective_mode} phase={link.phase}"
            )
        else:
            self.event(
                "thermal_admitted",
                f"mode={link.effective_mode} phase={link.phase} alt_rel_m={link.alt_rel_m:.1f}",
            )

        if first_admitted:
            crossed = await wait_for(
                lambda: (link.alt_rel_m is not None and link.alt_rel_m >= ceiling_m) or bool(link.exit_cause),
                float(seq_cfg["observe_timeout_s"]), mission_stop,
            )
        else:
            crossed = False

        if not first_admitted:
            pass
        elif link.exit_cause and not (link.alt_rel_m is not None and link.alt_rel_m >= ceiling_m):
            self.summary["outcome"] = "safety_exit_before_ceiling"
            self.event("safety_exit_before_ceiling", f"exit_cause={link.exit_cause} alt_rel_m={link.alt_rel_m}")
            link.command(SOARING_OFF)
            self.event("soaring_off_sent", f"seq={link.seq}")
        elif not crossed:
            self.summary["outcome"] = "ceiling_not_reached"
            self.event("ceiling_not_reached", f"alt_rel_m={link.alt_rel_m} timeout_s={seq_cfg['observe_timeout_s']}")
            link.command(SOARING_GLIDE_FIXED, glide_airspeed)
            self.event("glide_to_landing", f"alt_rel_m={link.alt_rel_m}")
        else:
            climb = None if link.down_m_s is None else -link.down_m_s
            self.summary.update({"ceiling_crossed": True, "alt_at_cross_m": link.alt_rel_m,
                                 "climb_at_cross_m_s": climb, "seq_at_cross": link.seq})
            self.event("ceiling_crossed", f"alt_rel_m={link.alt_rel_m:.1f} climb_m_s={climb} phase={link.phase}")
            publish_thermal(climb_phase=False)
            self.event(
                "thermal_airspeed_glide",
                f"airspeed_cmd_m_s={thermal_glide_airspeed:.1f} same_mode=THERMAL_LOITER",
            )

            forced_glide = await wait_for(lambda: link.phase == PHASE_GLIDING,
                                          float(seq_cfg["forced_glide_timeout_s"]))
            self.summary["forced_glide"] = forced_glide
            self.event("forced_glide" if forced_glide else "forced_glide_missing",
                       f"alt_rel_m={link.alt_rel_m:.1f} phase={link.phase}")

            same_reentry = 0
            was_glide = link.phase == PHASE_GLIDING
            below_since = None
            below_ok = False
            hold_s = float(seq_cfg["same_request_hold_s"])
            hold_deadline = time.time() + float(seq_cfg["descent_timeout_s"])
            while time.time() < hold_deadline and not mission_stop.is_set():
                if was_glide and thermal_phase(link.phase):
                    same_reentry += 1
                    self.event("same_request_reentry",
                               f"count={same_reentry} alt_rel_m={link.alt_rel_m} phase={link.phase}")
                    was_glide = False
                elif link.phase == PHASE_GLIDING:
                    was_glide = True
                if link.alt_rel_m is not None and link.alt_rel_m < hyst_floor_m:
                    if below_since is None:
                        below_since = time.time()
                        self.event("below_hysteresis", f"alt_rel_m={link.alt_rel_m:.1f} band_m={hyst_floor_m:.1f}")
                    if time.time() - below_since >= hold_s and link.phase == PHASE_GLIDING:
                        below_ok = True
                        break
                else:
                    below_since = None
                await asyncio.sleep(0.1)
            self.summary.update({"same_request_reentry": same_reentry, "below_hyst_seen": below_since is not None,
                                 "same_request_held_below_hyst": below_ok, "seq_at_hysteresis": link.seq})

            link.command(SOARING_GLIDE_FIXED, glide_airspeed)
            self.event("glide_gap_start", f"hold_s={seq_cfg['glide_gap_s']} alt_rel_m={link.alt_rel_m}")
            await asyncio.sleep(float(seq_cfg["glide_gap_s"]))
            publish_thermal(climb_phase=False)
            self.event("new_thermal_request", f"alt_rel_m={link.alt_rel_m} phase={link.phase}")
            admitted = await wait_for(
                lambda: (
                    link.admitted(SOARING_THERMAL_LOITER)
                    and link.alt_rel_m is not None
                    and link.alt_rel_m < ceiling_m
                ),
                float(seq_cfg["admit_timeout_s"]),
            )
            self.summary.update({"new_request_admitted": admitted, "alt_at_admit_m": link.alt_rel_m,
                                 "phase_at_admit": link.phase, "effective_at_admit": link.effective_mode})
            self.event("new_request_admitted" if admitted else "new_request_not_admitted",
                       f"alt_rel_m={link.alt_rel_m} phase={link.phase} effective={link.effective_mode}")
            if admitted:
                await wait_for(mission_stop.is_set, float(seq_cfg["second_thermal_s"]))
            link.command(SOARING_GLIDE_FIXED, glide_airspeed)
            self.event("second_thermal_exit", f"alt_rel_m={link.alt_rel_m} phase={link.phase}")
            self.summary["outcome"] = "crossed"

        print(f"mission continues; stop at the penultimate item (seq {stop_seq})", flush=True)
        if not await wait_for(mission_stop.is_set, float(seq_cfg["finish_timeout_s"])):
            self.event("penultimate_timeout", f"alt_rel_m={link.alt_rel_m} seq={link.seq}")
        self.summary["final_mission_seq"] = link.seq
        self.summary["mission_total"] = link.mission_total
        self.summary["final_alt_rel_m"] = link.alt_rel_m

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
            sys.executable, str(ROOT / "extract_g3_ulog.py"),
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
        ulog = None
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
    with metrics.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return "infrastructure"
    if rows[0].get("valid", "").lower() != "true":
        return "experimental_invalid"
    if rows[0].get("success", "").lower() == "true":
        return "operational_success"
    return "operational_failure"


def run_is_complete(exp: Path) -> bool:
    return experiment_status(exp) in ("operational_success", "operational_failure")


def main() -> int:
    cfg = load_frozen()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strength", choices=sorted(cfg["strengths"]))
    parser.add_argument("--rep", type=int, choices=range(1, int(cfg["campaign"]["repetitions"]) + 1),
                        help="counted run RUN_01..RUN_05; omit for a pilot run")
    parser.add_argument("--force", action="store_true", help="redo a run that is already complete")
    args = parser.parse_args()
    if args.rep is not None and not cfg.get("frozen"):
        print("g3_frozen.yaml is not frozen: counted runs are refused. Run pilots, then set frozen: true.")
        return 2

    exp = Experiment(cfg, args.strength, args.rep)
    if not exp.prepare_dir(args.force):
        return 0
    print(f"experiment_id={exp.id} strength={exp.strength} wi={exp.wi_m_s} m/s started_utc={utc_now()}")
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
