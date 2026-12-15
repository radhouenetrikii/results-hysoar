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

FROZEN = ROOT / "g1_frozen.yaml"
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
AUTO_ROOTS = (Path("/home/radhouene/autosoaring"), Path("/home/radhouene/autosoaring_app"))
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
PX4_BINARY = PX4_ROOT / "build/px4_sitl_default/bin/px4"
EXPERIMENTS = ROOT.parent / "experiments" / "G1"
MAVLINK_URL = "udpin://0.0.0.0:14540"
BAG_TOPICS = ["/fmu/in/autosoaring_control", "/fmu/out/autosoaring_status"]
NAN = float("nan")

MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_DO_LAND_START = 189

SOARING_OFF = 0
SOARING_GLIDE_FIXED = 1
SOURCE_SAFETY_EXIT = 3
PHASE_RECOVERY = 5

END_EVENT = "g1_sequence_complete"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_frozen(path: Path = FROZEN) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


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
            super().__init__("g1_soaring_link")
            self.pub = self.create_publisher(AutosoaringControl, "/fmu/in/autosoaring_control", in_qos)
            self.create_subscription(
                AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, out_qos
            )
            self.lock = threading.Lock()
            self.mode = SOARING_OFF
            self.airspeed = NAN
            self.active = False
            self.label = "init"
            self.alt_rel_m = None
            self.ref_alt_m = None
            self.lat = None
            self.lon = None
            self.seq = None
            self.mission_total = None
            self.eas = None
            self.roll_deg = None
            self.pitch_deg = None
            self.sink_m_s = None
            self.effective_mode = None
            self.phase = None
            self.exit_cause = None
            self.source = None
            self.guard_eas = None
            self.measured_eas = None
            self.safety_exits = 0
            self.samples: list[dict] = []
            self.create_timer(0.5, self._republish)

        def note_position(self, relative_m, absolute_m, lat, lon) -> None:
            self.alt_rel_m = relative_m
            self.ref_alt_m = absolute_m - relative_m
            self.lat = lat
            self.lon = lon
            self._sample()

        def _on_status(self, msg) -> None:
            self.effective_mode = int(msg.soaring_mode_effective)
            self.phase = int(msg.fmu_soaring_phase)
            self.exit_cause = int(msg.soaring_exit_cause)
            self.source = int(msg.source)
            self.guard_eas = float(msg.guard_eas_m_s)
            self.measured_eas = float(msg.measured_eas_m_s)
            if self.source == SOURCE_SAFETY_EXIT:
                self.safety_exits += 1
            self._sample()

        def safety_exit_seen(self) -> bool:
            return self.safety_exits > 0 or (self.exit_cause or 0) != 0 or self.phase == PHASE_RECOVERY

        def _sample(self) -> None:
            with self.lock:
                self.samples.append(
                    {
                        "t": time.time(),
                        "label": self.label,
                        "alt_rel_m": self.alt_rel_m,
                        "eas_m_s": self.eas,
                        "roll_deg": self.roll_deg,
                        "pitch_deg": self.pitch_deg,
                        "sink_m_s": self.sink_m_s,
                        "requested_mode": self.mode,
                        "airspeed_cmd": self.airspeed,
                        "effective_mode": self.effective_mode,
                        "fmu_phase": self.phase,
                        "exit_cause": self.exit_cause,
                        "source": self.source,
                        "guard_eas_m_s": self.guard_eas,
                        "measured_eas_m_s": self.measured_eas,
                        "mission_seq": self.seq,
                    }
                )

        def snapshot(self) -> list[dict]:
            with self.lock:
                return list(self.samples)

        def command(self, mode: int, airspeed: float = NAN, label: str | None = None) -> None:
            with self.lock:
                self.mode = mode
                self.airspeed = airspeed
                self.active = True
                if label is not None:
                    self.label = label
                self._publish_locked()

        def _republish(self) -> None:
            with self.lock:
                if self.active:
                    self._publish_locked()

        def _publish_locked(self) -> None:
            msg = AutosoaringControl()
            msg.timestamp = 0
            msg.soaring_mode = self.mode
            msg.loiter_radius_m = NAN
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


async def wait_held(predicate, hold_s: float, timeout_s: float, stop: asyncio.Event | None = None) -> bool:
    deadline = time.time() + timeout_s
    since = None
    while time.time() < deadline:
        if stop is not None and stop.is_set():
            return False
        if predicate():
            since = since or time.time()
            if time.time() - since >= hold_s:
                return True
        else:
            since = None
        await asyncio.sleep(0.1)
    return False


def finite(value) -> bool:
    return value is not None and math.isfinite(float(value))


def fmt(value, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}" if finite(value) else "nan"


class Experiment:
    def __init__(self, cfg: dict, ramp: str, rep: int | None):
        self.cfg = cfg
        self.ramp = ramp
        self.rep = rep
        self.ramp_s = float(cfg["ramps"][ramp])
        if rep is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.id = f"G1_SITL_{ramp}_PILOT_{stamp}"
            self.dir = EXPERIMENTS / self.id
        else:
            self.id = f"G1_SITL_{ramp}_RUN_{rep:02d}"
            self.dir = EXPERIMENTS / "runs" / self.id
        self.events_path = self.dir / "companion_events.csv"
        self.events: EventLog | None = None
        self.start_epoch = time.time()
        self.meta: dict = {}
        self.summary: dict = {}
        self.link = None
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
                print(f"{self.id} is already complete and valid; skipping (use --force to redo)")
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
            f"gz={run(['gz', 'sim', '--version']) if shutil.which('gz') else 'missing'}",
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
        shutil.copy2(FROZEN, self.dir / "g1_frozen.yaml")
        shutil.copy2(self.cfg["mission"]["plan"], self.dir / "mission.plan")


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
            print(
                "WARNING: MicroXRCEAgent not seen in process list; "
                "assuming it is already running as configured for the campaign",
                flush=True,
            )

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
        print("stopping PX4 SITL and Gazebo (SIGINT)", flush=True)
        subprocess.run(["pkill", "-INT", "-x", "px4"], check=False)
        deadline = time.monotonic() + 20.0
        while self.px4_running() and time.monotonic() < deadline:
            time.sleep(0.2)
        subprocess.run(["pkill", "-INT", "-f", "gz sim"], check=False)
        time.sleep(2.0)


    def save_trace(self) -> None:
        if self.link is None:
            return
        samples = self.link.snapshot()
        fields = [
            "label", "alt_rel_m", "eas_m_s", "roll_deg", "pitch_deg", "sink_m_s",
            "requested_mode", "airspeed_cmd", "effective_mode", "fmu_phase", "exit_cause",
            "source", "guard_eas_m_s", "measured_eas_m_s", "mission_seq",
        ]
        tmp = self.dir / "trace.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["t_s", *fields])
            for sample in samples:
                writer.writerow([f"{sample['t'] - self.start_epoch:.3f}", *(sample[name] for name in fields)])
        tmp.replace(self.dir / "trace.csv")
        print(f"trace.csv saved ({len(samples)} rows)", flush=True)


    async def fly(self) -> None:
        import rclpy
        from mavsdk import System

        mission_cfg = self.cfg["mission"]
        low_cfg = self.cfg["low_speed"]
        std_cfg = self.cfg["standard_condition"]
        ramp_cfg = self.cfg["ramp_event"]
        params_cfg = self.cfg["params"]
        trim = float(params_cfg["FW_AIRSPD_TRIM"])
        plan = Path(mission_cfg["plan"])
        mission_alt_m = float(mission_cfg["mission_altitude_m"])
        floor_m = float(mission_cfg["floor_m"])
        ceiling_m = float(mission_cfg["ceiling_m"])

        raw_items = load_mission_items(plan, mission_altitude_m=mission_alt_m)
        mission_csv = self.dir / "mission_uploaded.csv"
        write_mission_uploaded_csv(raw_items, mission_csv)
        if not any(item.command == MAV_CMD_DO_LAND_START for item in raw_items):
            raise RuntimeError(
                f"{plan} has no landing pattern: PX4 FW rejects the mission "
                "(same requirement as G2–G4 / waypoints1.plan)"
            )
        takeoff_seq = next(item.seq for item in raw_items if item.command == MAV_CMD_NAV_TAKEOFF)
        nav_sequences = [item.seq for item in raw_items if item.command == MAV_CMD_NAV_WAYPOINT]
        first_nav_seq = next(seq for seq in nav_sequences if seq > takeoff_seq)
        last_nav_seq = nav_sequences[-1]
        stop_seq = penultimate_mission_seq(mission_csv)
        stop_geo = penultimate_geo_waypoint(mission_csv)
        if stop_seq != int(mission_cfg["stop_at_penultimate_seq"]):
            raise RuntimeError(f"penultimate seq {stop_seq} != frozen {mission_cfg['stop_at_penultimate_seq']}")

        self.meta.update(
            {
                "experiment_id": self.id,
                "group": "G1",
                "architecture": "hysoar",
                "environment": "SITL",
                "pilot_run": self.rep is None,
                "ramp_id": self.ramp,
                "fw_glide_ramp_t_s": self.ramp_s,
                "repetition": self.rep,
                "seed": None if self.rep is None else self.cfg["campaign"]["seeds"][self.rep],
                "frozen": bool(self.cfg.get("frozen")),
                "px4_commit": self.cfg.get("px4_commit"),
                "scenario": "glide_steps_low_speed_then_ramp_exit",
                "plan": str(plan),
                "mission_altitude_m": mission_alt_m,
                "altitude_min_m": floor_m,
                "altitude_max_m": ceiling_m,
                "low_speed_steps": low_cfg["steps"],
                "ramp_event_airspeed_m_s": float(ramp_cfg["airspeed_m_s"]),
                "watchdog_s": 2.0,
                "dds_fault": False,
                "thermal_field": False,
                "nav_sequences": nav_sequences,
                "stop_at_penultimate_seq": stop_seq,
                "started_utc": utc_now(),
            }
        )
        self.write_meta()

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

        for setter in ("set_rate_position", "set_rate_attitude_euler", "set_rate_fixedwing_metrics",
                       "set_rate_velocity_ned"):
            try:
                await asyncio.wait_for(getattr(drone.telemetry, setter)(10.0), timeout=5.0)
            except Exception as exc:
                print(f"{setter} not applied: {exc}", flush=True)

        async def track_position() -> None:
            async for pos in drone.telemetry.position():
                link.note_position(
                    float(pos.relative_altitude_m), float(pos.absolute_altitude_m),
                    float(pos.latitude_deg), float(pos.longitude_deg),
                )

        async def track_attitude() -> None:
            async for att in drone.telemetry.attitude_euler():
                link.roll_deg = float(att.roll_deg)
                link.pitch_deg = float(att.pitch_deg)

        async def track_metrics() -> None:
            async for metrics in drone.telemetry.fixedwing_metrics():
                link.eas = float(metrics.airspeed_m_s)

        async def track_velocity() -> None:
            async for vel in drone.telemetry.velocity_ned():
                link.sink_m_s = float(vel.down_m_s)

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

        for coro in (track_position(), track_attitude(), track_metrics(), track_velocity(),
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

        params = dict(params_cfg)
        params["FW_ALT_MIN"] = link.ref_alt_m + floor_m
        params["FW_ALT_MAX"] = link.ref_alt_m + ceiling_m
        params["FW_GLIDE_RAMP_T"] = self.ramp_s
        applied = {}
        for name, value in params.items():
            applied[name] = await set_checked(drone, name, float(value))
            self.event("param", f"{name}={applied[name]}")
        self.meta["ref_alt_amsl_m"] = link.ref_alt_m
        self.meta["params_applied"] = applied
        self.write_meta()

        print(f"uploading {len(raw_items)} items at {mission_alt_m:.0f} m", flush=True)
        await drone.mission_raw.upload_mission(raw_items)
        await drone.mission.set_return_to_launch_after_mission(False)
        self.event("mission_uploaded", f"items={len(raw_items)} last_nav_seq={last_nav_seq} stop_seq={stop_seq}")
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
        link.command(SOARING_OFF, label="powered_climb")

        stop = asyncio.Event()

        async def watch_penultimate() -> None:
            while link.seq is None or not (first_nav_seq <= link.seq < stop_seq):
                await asyncio.sleep(0.2)
            while not stop.is_set():
                seq = -1 if link.seq is None else link.seq
                detail = penultimate_mission_end_detail(seq, link.lat, link.lon, stop_seq, stop_geo)
                if detail is not None:
                    self.event("mission_too_short", detail)
                    stop.set()
                    return
                await asyncio.sleep(0.2)

        asyncio.create_task(watch_penultimate())

        def powered_stable() -> bool:
            return (
                finite(link.alt_rel_m) and link.alt_rel_m >= float(mission_cfg["start_altitude_m"])
                and finite(link.eas) and abs(link.eas - trim) <= float(mission_cfg["trim_band_m_s"])
            )

        if not await wait_for(lambda: link.alt_rel_m is not None and link.alt_rel_m >= 15.0, 180.0):
            raise TimeoutError(f"still on the ground. PX4: {recent()}")
        self.event("airborne", f"alt_rel_m={fmt(link.alt_rel_m, 1)}")
        if not await wait_for(lambda: link.seq is not None and link.seq >= first_nav_seq,
                              float(mission_cfg["climb_timeout_s"]), stop):
            raise TimeoutError(f"NAV_TAKEOFF did not finish; seq={link.seq} alt={link.alt_rel_m}")
        self.event("takeoff_done", f"seq={link.seq} alt_rel_m={fmt(link.alt_rel_m, 1)}")
        if not await wait_held(powered_stable, float(mission_cfg["powered_settle_s"]),
                               float(mission_cfg["climb_timeout_s"]), stop):
            raise TimeoutError(f"powered settle not reached; alt={link.alt_rel_m} eas={link.eas}")
        self.event("powered_stable", f"alt_rel_m={fmt(link.alt_rel_m, 1)} eas={fmt(link.eas, 2)} seq={link.seq}")

        abort = low_cfg["abort"]
        reason = "hold_timeout"
        trigger_step = None
        below_since = None
        for step in low_cfg["steps"]:
            name = step["name"]
            link.command(SOARING_GLIDE_FIXED, float(step["airspeed_m_s"]), label=name)
            self.event("step_start", f"name={name} airspeed_cmd={step['airspeed_m_s']} "
                                     f"alt_rel_m={fmt(link.alt_rel_m, 1)} eas={fmt(link.eas, 2)}")
            step_end = time.time() + float(step["hold_s"])
            while time.time() < step_end and not stop.is_set():
                if link.safety_exit_seen():
                    reason = f"px4_safety_exit:cause={link.exit_cause}"
                elif finite(link.eas) and link.eas < float(abort["eas_below_m_s"]):
                    below_since = below_since or time.time()
                    if time.time() - below_since >= float(abort["eas_below_hold_s"]):
                        reason = "abort:eas_below"
                else:
                    below_since = None
                if reason == "hold_timeout":
                    if finite(link.roll_deg) and abs(link.roll_deg) > float(abort["roll_abs_max_deg"]):
                        reason = "abort:roll"
                    elif finite(link.pitch_deg) and not (
                        float(abort["pitch_min_deg"]) <= link.pitch_deg <= float(abort["pitch_max_deg"])
                    ):
                        reason = "abort:pitch"
                    elif finite(link.sink_m_s) and link.sink_m_s > float(abort["sink_max_m_s"]):
                        reason = "abort:sink"
                    elif finite(link.alt_rel_m) and link.alt_rel_m < float(abort["altitude_min_m"]):
                        reason = "abort:altitude"
                if reason != "hold_timeout":
                    trigger_step = name
                    break
                await asyncio.sleep(0.05)
            self.event("step_end", f"name={name} eas={fmt(link.eas, 2)} effective={link.effective_mode} "
                                   f"phase={link.phase} guard={link.guard_eas}")
            if trigger_step is not None or stop.is_set():
                break
        if trigger_step is None:
            trigger_step = low_cfg["steps"][-1]["name"]
        link.command(SOARING_OFF, label="low_speed_recovery")
        self.event("low_speed_end", f"reason={reason} step={trigger_step} alt_rel_m={fmt(link.alt_rel_m, 1)} "
                                    f"eas={fmt(link.eas, 2)} seq={link.seq}")
        self.summary["low_speed_reason"] = reason
        self.summary["low_speed_trigger_step"] = trigger_step
        self.summary["low_speed_seq"] = link.seq

        def standard_ok() -> bool:
            return (
                finite(link.alt_rel_m) and link.alt_rel_m >= float(std_cfg["altitude_min_m"])
                and finite(link.eas) and abs(link.eas - trim) <= float(mission_cfg["trim_band_m_s"])
                and link.effective_mode in (None, SOARING_OFF)
            )

        if await wait_held(standard_ok, float(std_cfg["hold_s"]), float(std_cfg["timeout_s"]), stop):
            self.event("standard_condition", f"alt_rel_m={fmt(link.alt_rel_m, 1)} eas={fmt(link.eas, 2)} seq={link.seq}")
        else:
            self.event("standard_condition_timeout", f"alt_rel_m={link.alt_rel_m} eas={link.eas}")
        if stop.is_set():
            return

        safety_before = link.safety_exits
        target = float(ramp_cfg["airspeed_m_s"])
        bands = ramp_cfg["bands"]
        link.command(SOARING_GLIDE_FIXED, target, label="ramp_setup")
        self.event("ramp_setup_start", f"airspeed_cmd={target} alt_rel_m={fmt(link.alt_rel_m, 1)}")

        def in_band() -> bool:
            return (
                link.effective_mode == SOARING_GLIDE_FIXED
                and finite(link.eas) and abs(link.eas - target) <= float(bands["eas_abs_err_max_m_s"])
                and finite(link.roll_deg) and abs(link.roll_deg) <= float(bands["roll_abs_max_deg"])
            )

        exit_reason = "timeout"
        since = None
        deadline = time.time() + float(ramp_cfg["timeout_s"])
        while time.time() < deadline and not stop.is_set():
            if link.safety_exits > safety_before:
                exit_reason = "safety_exit"
                break
            if in_band():
                since = since or time.time()
                if time.time() - since >= float(ramp_cfg["stable_s"]):
                    exit_reason = "stable"
                    break
            else:
                since = None
            await asyncio.sleep(0.05)
        if stop.is_set():
            return
        exit_seq = link.seq
        link.command(SOARING_OFF, label="ramp_exit")
        self.event("ramp_exit", f"reason={exit_reason} ramp={self.ramp} ramp_s={self.ramp_s} "
                                f"alt_rel_m={fmt(link.alt_rel_m, 1)} eas={fmt(link.eas, 2)} "
                                f"pitch_deg={fmt(link.pitch_deg, 2)} seq={exit_seq}")
        self.summary["ramp_exit_reason"] = exit_reason
        self.summary["ramp_exit_seq"] = exit_seq

        await asyncio.sleep(float(ramp_cfg["post_exit_s"]))
        link.label = "post_exit"
        following = [seq for seq in nav_sequences if seq > (exit_seq or -1)]
        target_seq = following[0] if following else None
        if target_seq is not None and await wait_for(
            lambda: link.seq is not None and link.seq >= target_seq, float(ramp_cfg["continuity_timeout_s"]), stop
        ):
            self.event("mission_continuity", f"seq={link.seq} target={target_seq}")
        if stop.is_set():
            return
        self.event(END_EVENT, f"seq={link.seq} alt_rel_m={fmt(link.alt_rel_m, 1)}")
        self.summary["final_mission_seq"] = link.seq
        self.summary["final_alt_rel_m"] = link.alt_rel_m

    def run_flight(self) -> int:
        try:
            asyncio.run(self.fly())
            return 0
        finally:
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

        min_alt = float(self.cfg["mission"]["start_altitude_m"]) - 100.0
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
            sys.executable, str(ROOT / "extract_g1_ulog.py"),
            "--ulog", str(ulog), "--out-dir", str(self.dir), "--run-id", self.id,
            "--ramp", self.ramp, "--frozen", str(FROZEN),
            "--mission-csv", str(self.dir / "mission_uploaded.csv"),
        ]
        print(f"[extract] {' '.join(cmd)}", flush=True)
        out = subprocess.run(cmd, capture_output=True, text=True)
        print(out.stdout + out.stderr, flush=True)

    def finalize(self, code: int, reason: str) -> None:
        self.summary.update({"exit_code": code, "reason": reason, "sequence_complete": sequence_complete(self.events_path)})
        (self.dir / "summary.json").write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
        self.stop_sitl()
        self.stop_bag()
        ulog = self.collect_ulog()
        if ulog is not None:
            self.extract(ulog)
        self.update_meta_outcome()
        verdict = "COMPLETE" if run_is_complete(self.dir) else "INCOMPLETE"
        (self.dir / "run_status.txt").write_text(f"{verdict} reason={reason} code={code}\n", encoding="utf-8")
        print(f"RESULT {self.id}: {verdict} finished_utc={utc_now()}", flush=True)

    def update_meta_outcome(self) -> None:
        row = read_metrics(self.dir)
        self.meta.update(
            {
                "finished_utc": utc_now(),
                "mission_completed": sequence_complete(self.events_path),
                "recovery_criteria_satisfied": {
                    "low_speed": row.get("ls_recovery_success"),
                    "ramp_exit": row.get("ramp_recovery_success"),
                },
                "mission_continuity": row.get("ramp_mission_resumed"),
                "valid_run": row.get("valid", "false").lower() == "true",
                "exclusion_reason": row.get("exclusion") or None,
            }
        )
        self.write_meta()


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_metrics(exp: Path) -> dict:
    metrics = exp / "metrics.csv"
    if not metrics.is_file():
        return {}
    rows = list(csv.DictReader(metrics.open(encoding="utf-8")))
    return rows[0] if rows else {}


def sequence_complete(path: Path) -> bool:
    return any(row.get("event") == END_EVENT for row in read_events(path))


def run_is_complete(exp: Path) -> bool:
    if not sequence_complete(exp / "companion_events.csv"):
        return False
    return read_metrics(exp).get("valid", "").lower() == "true"


def main() -> int:
    cfg = load_frozen()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ramp", choices=sorted(cfg["ramps"]), type=str.upper)
    parser.add_argument("--rep", type=int, choices=range(1, int(cfg["campaign"]["repetitions"]) + 1),
                        help="counted run RUN_01..RUN_05; omit for a pilot run")
    parser.add_argument("--force", action="store_true", help="redo a run that is already complete")
    args = parser.parse_args()

    if args.rep is not None and not cfg.get("frozen"):
        print("g1_frozen.yaml is not frozen: counted runs need frozen: true (run a pilot first)")
        return 2
    exp = Experiment(cfg, args.ramp, args.rep)
    if not exp.prepare_dir(args.force):
        return 0
    print(f"experiment_id={exp.id} ramp={exp.ramp} ({exp.ramp_s} s) started_utc={utc_now()}")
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
