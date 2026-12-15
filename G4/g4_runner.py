#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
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
from extract_g4_ulog import fw_soar_v_ent_required
from verify_g4_firmware import firmware_identity_mismatches

FROZEN = ROOT / "g4_frozen.yaml"
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
AUTO_ROOTS = (Path("/home/radhouene/autosoaring"), Path("/home/radhouene/autosoaring_app"))
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
PX4_BINARY = PX4_ROOT / "build/px4_sitl_default/bin/px4"
EXPERIMENTS = ROOT.parent / "experiments" / "G4"
MAVLINK_URL = "udpin://0.0.0.0:14540"
BAG_TOPICS = ["/fmu/in/autosoaring_control", "/fmu/out/autosoaring_status"]
NAN = float("nan")

MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_NAV_WAYPOINT = 16
MAV_CMD_DO_LAND_START = 189

SOARING_OFF = 0
SOARING_GLIDE_FIXED = 1
SOARING_THERMAL_LOITER = 3

END_EVENT = "mission_last_waypoint_reached"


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
            super().__init__("g4_soaring_link")
            self.pub = self.create_publisher(AutosoaringControl, "/fmu/in/autosoaring_control", in_qos)
            self.create_subscription(
                AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, out_qos
            )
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
            self.seq = None
            self.mission_total = None
            self.effective_mode = None
            self.requested_echo = None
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

        def _on_status(self, msg) -> None:
            self.effective_mode = int(msg.soaring_mode_effective)
            self.requested_echo = int(msg.soaring_mode_requested)
            self.phase = int(msg.fmu_soaring_phase)
            self.exit_cause = int(msg.soaring_exit_cause)
            self.status_t = time.time()
            self._sample()

        def status_fresh(self, max_age_s: float = 1.5) -> bool:
            return self.status_t is not None and (time.time() - self.status_t) < max_age_s

        def admitted(self, mode: int) -> bool:
            return self.effective_mode == mode and self.phase in (1, 2, 3) and self.status_fresh()

        def _sample(self) -> None:
            with self.lock:
                self.samples.append(
                    {
                        "t": time.time(),
                        "alt_rel_m": self.alt_rel_m,
                        "alt_amsl_m": self.alt_amsl_m,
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
        await asyncio.sleep(0.2)
    return False


def navigation_target_after(nav_sequences: list[int], current_seq: int | None, count: int) -> int | None:
    current = -1 if current_seq is None else current_seq
    following = [seq for seq in nav_sequences if seq > current]
    return following[count - 1] if len(following) >= count else None


class Experiment:
    def __init__(self, cfg: dict, state: str, ramp: str, rep: int | None):
        self.cfg = cfg
        self.state = state
        self.ramp = ramp
        self.rep = rep
        self.ramp_s = float(cfg["ramps"][ramp])
        tag = cfg["states"][state]["tag"]
        if rep is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.id = f"G4_SITL_{tag}_{ramp}_PILOT_{stamp}"
            self.dir = EXPERIMENTS / self.id
        else:
            self.id = f"G4_SITL_{tag}_{ramp}_RUN_{rep:02d}"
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
        shutil.copy2(FROZEN, self.dir / "g4_frozen.yaml")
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
        header = "t_s,alt_rel_m,alt_amsl_m,requested_mode,effective_mode,fmu_phase,exit_cause,mission_seq"
        rows = [header]
        for sample in samples:
            rows.append(
                f"{sample['t'] - self.start_epoch:.3f},{sample['alt_rel_m']},{sample['alt_amsl_m']},"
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
        state_cfg = self.cfg["states"][self.state]
        floor_m = float(mission_cfg["floor_m"])
        ceiling_m = float(mission_cfg["ceiling_m"])
        plan = Path(mission_cfg["plan"])
        survey_alt_m = float(mission_cfg["survey_altitude_m"])

        raw_items = load_mission_items(plan, mission_altitude_m=survey_alt_m)
        mission_csv = self.dir / "mission_uploaded.csv"
        write_mission_uploaded_csv(raw_items, mission_csv)
        stop_seq = penultimate_mission_seq(mission_csv)
        stop_geo = penultimate_geo_waypoint(mission_csv)
        if stop_seq != int(mission_cfg["stop_at_penultimate_seq"]):
            raise RuntimeError(f"penultimate seq {stop_seq} != frozen {mission_cfg['stop_at_penultimate_seq']}")
        takeoff_seq = next(item.seq for item in raw_items if item.command == MAV_CMD_NAV_TAKEOFF)
        nav_sequences = [item.seq for item in raw_items if item.command == MAV_CMD_NAV_WAYPOINT]
        first_nav_seq = next(seq for seq in nav_sequences if seq > takeoff_seq)
        entry_waypoint_seq = int(mission_cfg["entry_mission_seq"])
        entry_trigger_seq = navigation_target_after(nav_sequences, entry_waypoint_seq, 1)
        if entry_trigger_seq is None:
            raise RuntimeError(f"no navigation waypoint after mission seq {entry_waypoint_seq}")

        self.meta.update(
            {
                "experiment_id": self.id,
                "group": "G4",
                "environment": "SITL",
                "pilot_run": self.rep is None,
                "state": self.state,
                "ramp": self.ramp,
                "fw_glide_ramp_t_s": self.ramp_s,
                "repetition": self.rep,
                "seed": None if self.rep is None else self.cfg["campaign"]["seeds"][self.rep],
                "frozen": bool(self.cfg.get("frozen")),
                "plan": str(plan),
                "survey_altitude_m": survey_alt_m,
                "floor_m": floor_m,
                "ceiling_m": ceiling_m,
                "entry_mission_seq": entry_waypoint_seq,
                "entry_trigger_seq": entry_trigger_seq,
                "stop_at_penultimate_seq": stop_seq,
                "nav_sequences": nav_sequences,
                "state_config": state_cfg,
                "dds_fault": False,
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

        async def track_position() -> None:
            async for pos in drone.telemetry.position():
                link.note_position(
                    float(pos.relative_altitude_m), float(pos.absolute_altitude_m),
                    float(pos.latitude_deg), float(pos.longitude_deg),
                )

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

        for coro in (track_position(), track_mission(), track_status(), track_in_air()):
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

        floor_param = link.ref_alt_m + floor_m
        ceiling_param = link.ref_alt_m + ceiling_m
        params = dict(self.cfg["params"])
        params["FW_ALT_MIN"] = floor_param
        params["FW_ALT_MAX"] = ceiling_param
        params["FW_GLIDE_RAMP_T"] = self.ramp_s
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

        print(f"uploading {len(raw_items)} items at {survey_alt_m:.0f} m", flush=True)
        await drone.mission_raw.upload_mission(raw_items)
        await drone.mission.set_return_to_launch_after_mission(False)
        self.event("mission_uploaded", f"items={len(raw_items)} stop_seq={stop_seq}")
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

        stop = asyncio.Event()

        async def watch_penultimate() -> None:
            while link.seq is None or not (first_nav_seq <= link.seq < stop_seq):
                await asyncio.sleep(0.2)
            while True:
                seq = -1 if link.seq is None else link.seq
                detail = penultimate_mission_end_detail(seq, link.lat, link.lon, stop_seq, stop_geo)
                if detail is not None:
                    self.event(END_EVENT, detail)
                    stop.set()
                    return
                await asyncio.sleep(0.2)

        asyncio.create_task(watch_penultimate())

        if not await wait_for(lambda: link.alt_rel_m is not None and link.alt_rel_m >= 15.0, 180.0):
            raise TimeoutError(f"still on the ground. PX4: {recent()}")
        self.event("airborne", f"alt_rel_m={link.alt_rel_m:.1f}")
        if not await wait_for(lambda: link.seq is not None and link.seq >= first_nav_seq, 600.0):
            raise TimeoutError(f"NAV_TAKEOFF did not finish; seq={link.seq}")
        self.event("takeoff_done", f"seq={link.seq} alt_rel_m={link.alt_rel_m:.1f}")
        await asyncio.sleep(1.0)

        if not await wait_for(lambda: link.seq is not None and link.seq >= entry_trigger_seq, 900.0, stop):
            raise TimeoutError(f"did not pass WP seq {entry_waypoint_seq}; seq={link.seq}")
        entry_seq = link.seq
        self.summary["entry_seq_observed"] = entry_seq
        self.summary["entry_alt_rel_m"] = link.alt_rel_m

        airspeed = float(state_cfg.get("airspeed_m_s", NAN))
        radius = float(state_cfg.get("loiter_radius_m", NAN))
        request_mode = SOARING_GLIDE_FIXED if self.state == "glide" else SOARING_THERMAL_LOITER
        if self.state == "glide":
            link.command(SOARING_GLIDE_FIXED, airspeed)
        else:
            link.command(SOARING_THERMAL_LOITER, radius=radius)
        self.event("soaring_requested", f"state={self.state} seq={entry_seq} alt_rel_m={link.alt_rel_m:.1f}")
        if not await wait_for(lambda: link.admitted(request_mode), 30.0, stop):
            raise TimeoutError(
                f"soaring admission timeout mode={request_mode} "
                f"effective={link.effective_mode} phase={link.phase}"
            )
        self.event(
            "soaring_admitted",
            f"mode={link.effective_mode} phase={link.phase} alt_rel_m={link.alt_rel_m:.1f}",
        )

        if self.state == "exit_turn":
            exit_alt = float(state_cfg["exit_altitude_m"])
            await wait_for(lambda: link.alt_rel_m is not None and link.alt_rel_m <= exit_alt, 900.0, stop)
            if not stop.is_set():
                link.command(SOARING_GLIDE_FIXED, airspeed)
                self.event("thermal_exit", f"alt_rel_m={link.alt_rel_m:.1f}")
                if await wait_for(lambda: link.admitted(SOARING_GLIDE_FIXED), 30.0, stop):
                    self.event(
                        "glide_admitted",
                        f"phase={link.phase} alt_rel_m={link.alt_rel_m:.1f}",
                    )
                else:
                    self.event(
                        "glide_not_admitted",
                        f"effective={link.effective_mode} phase={link.phase} "
                        f"exit_cause={link.exit_cause} alt_rel_m={link.alt_rel_m}",
                    )

        floor_t = None
        mode_off_t = None
        last_soaring_t = time.time()
        deadline = time.time() + 900.0
        while time.time() < deadline and not stop.is_set():
            if link.effective_mode not in (None, SOARING_OFF):
                last_soaring_t = time.time()
            still_recent = (time.time() - last_soaring_t) <= 1.0
            if (
                floor_t is None
                and still_recent
                and link.alt_rel_m is not None
                and link.alt_rel_m <= floor_m
            ):
                floor_t = time.time()
                self.event(
                    "floor_crossed",
                    f"alt_rel_m={link.alt_rel_m:.1f} seq={link.seq} "
                    f"effective={link.effective_mode} phase={link.phase}",
                )
            if floor_t is None and not still_recent:
                self.event(
                    "soaring_ended_before_floor",
                    f"exit_cause={link.exit_cause} alt_rel_m={link.alt_rel_m} seq={link.seq}",
                )
                break
            if floor_t is not None and link.effective_mode == SOARING_OFF:
                mode_off_t = time.time()
                self.event(
                    "effective_off",
                    f"dt_s={mode_off_t - floor_t:.2f} seq={link.seq} "
                    f"exit_cause={link.exit_cause} phase={link.phase}",
                )
                break
            await asyncio.sleep(0.1)
        self.summary["floor_crossed"] = floor_t is not None
        self.summary["t_mode_s"] = None if floor_t is None or mode_off_t is None else round(mode_off_t - floor_t, 3)

        recovery_seq = link.seq
        self.summary["recovery_seq_observed"] = recovery_seq
        if mode_off_t is not None and not stop.is_set():
            await asyncio.sleep(float(mission_cfg["post_recovery_s"]))
        link.command(SOARING_OFF)
        self.event("soaring_off_sent", f"seq={link.seq}")

        target_seq = navigation_target_after(nav_sequences, recovery_seq, int(mission_cfg["waypoints_after_recovery"]))
        self.summary["continuity_target_seq"] = target_seq
        if target_seq is not None and not stop.is_set():
            if await wait_for(lambda: link.seq is not None and link.seq >= target_seq, 900.0, stop):
                self.event("mission_continuity", f"seq={link.seq} target={target_seq}")

        if not await wait_for(stop.is_set, 1800.0):
            self.event("invalid", "mission_finish_timeout")
        self.summary["final_mission_seq"] = link.seq
        self.summary["mission_total"] = link.mission_total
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

        floor_m = float(self.cfg["mission"]["floor_m"])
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
            if max_alt < floor_m + 20.0:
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
            sys.executable, str(ROOT / "extract_g4_ulog.py"),
            "--ulog", str(ulog), "--out-dir", str(self.dir), "--run-id", self.id,
            "--state", self.state, "--ramp", self.ramp, "--frozen", str(FROZEN),
            "--mission-csv", str(self.dir / "mission_uploaded.csv"),
        ]
        print(f"[extract] {' '.join(cmd)}", flush=True)
        out = subprocess.run(cmd, capture_output=True, text=True)
        print(out.stdout + out.stderr, flush=True)

    def finalize(self, code: int, reason: str) -> None:
        self.summary.update({"exit_code": code, "reason": reason, "penultimate_reached": mission_ended(self.events_path)})
        (self.dir / "summary.json").write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
        self.stop_sitl()
        self.stop_bag()
        ulog = self.collect_ulog()
        if ulog is not None:
            self.extract(ulog)
        status = experiment_status(self.dir)
        verdict = "COMPLETE" if run_is_complete(self.dir) else "INCOMPLETE"
        (self.dir / "run_status.txt").write_text(
            f"{verdict} status={status} reason={reason} code={code}\n", encoding="utf-8"
        )
        print(f"RESULT {self.id}: {verdict} finished_utc={utc_now()}", flush=True)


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


def main() -> int:
    cfg = load_frozen()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("state", choices=sorted(cfg["states"]))
    parser.add_argument("ramp", choices=sorted(cfg["ramps"]), type=str.upper)
    parser.add_argument("--rep", type=int, choices=range(1, int(cfg["campaign"]["repetitions"]) + 1),
                        help="counted run RUN_01..RUN_05; omit for a pilot run")
    parser.add_argument("--force", action="store_true", help="redo a run that is already complete")
    args = parser.parse_args()

    exp = Experiment(cfg, args.state, args.ramp, args.rep)
    if not exp.prepare_dir(args.force):
        return 0
    print(f"experiment_id={exp.id} state={exp.state} ramp={exp.ramp} ({exp.ramp_s} s) started_utc={utc_now()}")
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
