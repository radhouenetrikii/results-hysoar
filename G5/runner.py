#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.channel_state import read_state
from common.event_log import EventLog
from common.mission_index import (
    penultimate_geo_waypoint,
    penultimate_mission_end_detail,
    penultimate_mission_seq,
)

PLAN = Path("/home/radhouene/Documents/results_vf/waypoints.plan")
PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
EXPERIMENTS = ROOT.parent / "experiments" / "G5"
MAVLINK_URL = "udpin://0.0.0.0:14540"
OBSERVATION_S = 60.0
FINISH_TIMEOUT_S = 3600.0
END_EVENTS = (
    "mission_last_waypoint_reached",
    "global_mission_finished",
    "landing_mode_reached",
    "mission_finished_disarmed",
    "offboard_mission_abandoned",
)
EXTRACT_ARCH = {"A1": "offboard", "A2": "hysoar"}
BAG_TOPICS = {
    "A1": ["/fmu/out/autosoaring_status"],
    "A2": ["/fmu/in/autosoaring_control", "/fmu/out/autosoaring_status"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def event_time(path: Path, name: str) -> float | None:
    for row in read_events(path):
        if row.get("event") == name:
            return float(row["t_s"])
    return None


_PX4_MAIN_MODES = {1: "MANUAL", 2: "ALTCTL", 3: "POSCTL", 5: "ACRO", 6: "OFFBOARD", 7: "STABILIZED"}
_PX4_AUTO_SUB_MODES = {1: "READY", 2: "TAKEOFF", 3: "HOLD", 4: "MISSION", 5: "RTL", 6: "LAND"}


def px4_mode_name(custom_mode: int) -> str:
    main = (custom_mode >> 16) & 0xFF
    sub = (custom_mode >> 24) & 0xFF
    if main == 4:
        return _PX4_AUTO_SUB_MODES.get(sub, f"AUTO_{sub}")
    return _PX4_MAIN_MODES.get(main, f"MAIN_{main}")


def px4_flight_mode(timeout_s: float = 5.0) -> str:
    from pymavlink import mavutil

    mav = mavutil.mavlink_connection(MAVLINK_URL.replace("udpin://", "udpin:"), source_system=247)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            msg = mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if msg is not None and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4:
                return px4_mode_name(int(msg.custom_mode))
        return "unknown"
    finally:
        mav.close()


def mission_ended(path: Path) -> bool:
    return any(row.get("event") in END_EVENTS for row in read_events(path))


def run_is_complete(exp: Path) -> bool:
    metrics = exp / "metrics.csv"
    if not metrics.is_file() or not mission_ended(exp / "companion_events.csv"):
        return False
    rows = list(csv.DictReader(metrics.open(encoding="utf-8")))
    return bool(rows) and rows[0].get("valid") == "true"


def sim_clock(anchor_s: float):
    try:
        from autosoaring_pkg import sim_time

        sim_time.start()
        deadline = time.monotonic() + 5.0
        while not sim_time.gz_ready() and time.monotonic() < deadline:
            time.sleep(0.1)
        if sim_time.gz_ready():
            return sim_time.now
    except Exception:
        pass
    origin = time.monotonic()
    return lambda: anchor_s + (time.monotonic() - origin)


class Experiment:
    def __init__(self, arch: str, fault: str, triplet: int | None):
        self.arch = arch
        self.fault = fault
        self.triplet = triplet
        if triplet is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.id = f"G5_SITL_{arch}_{fault}_PILOT_{stamp}"
            self.dir = EXPERIMENTS / self.id
        else:
            self.id = f"G5_SITL_{arch}_{fault}_RUN_T{triplet:02d}"
            self.dir = EXPERIMENTS / "runs" / self.id
        self.events_path = self.dir / "companion_events.csv"
        self.start_epoch = time.time()
        self._log = None
        self._bag: subprocess.Popen | None = None


    def open_log(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._log = (self.dir / "process.log").open("a", encoding="utf-8")

    def say(self, text: str) -> None:
        print(text, flush=True)
        if self._log is not None:
            self._log.write(text + "\n")
            self._log.flush()


    def child(self, name: str, cmd: list[str]) -> int:
        self.say(f"[{name}] {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        assert proc.stdout is not None

        def forward() -> None:
            for line in proc.stdout:
                self.say(f"[{name}] {line.rstrip()}")

        reader = threading.Thread(target=forward, daemon=True)
        reader.start()
        code = proc.wait()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        reader.join(timeout=5.0)
        self.say(f"[{name}] exit={code}")
        return code

    @staticmethod
    def kill_stale() -> None:
        for pattern in ("mavsdk_server", "G5/a1/pilot.py", "G5/a2/pilot.py", "G5/common/start_mission.py"):
            subprocess.run(["pkill", "-9", "-f", pattern], check=False)
        time.sleep(0.5)

    def wait_px4(self, timeout_s: float = 600.0) -> None:
        deadline = time.monotonic() + timeout_s
        told = False
        while subprocess.run(["pgrep", "-x", "px4"], capture_output=True).returncode != 0:
            if not told:
                self.say("waiting for PX4 SITL (start it with make px4_sitl gz_advanced_plane)")
                told = True
            if time.monotonic() > deadline:
                raise RuntimeError("PX4 SITL not running")
            time.sleep(1.0)
        if told:
            time.sleep(10.0)
        if self.arch == "A2" and subprocess.run(
            ["pgrep", "-f", "MicroXRCEAgent"], capture_output=True
        ).returncode != 0:
            raise RuntimeError("A2 needs MicroXRCEAgent udp4 -p 8888 running")

    def start_bag(self) -> None:
        self._bag = subprocess.Popen(
            ["ros2", "bag", "record", "-o", str(self.dir / "rosbag"), *BAG_TOPICS[self.arch]],
            cwd=ROOT,
            stdout=self._log,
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

    def stop_px4(self) -> None:
        self.say("stopping PX4 SITL (SIGINT)")
        subprocess.run(["pkill", "-INT", "-x", "px4"], check=False)
        time.sleep(3.0)


    def pilot_cmd(self, *extra: str) -> list[str]:
        pilot_flag = ["--pilot-run"] if self.triplet is None else ["--no-pilot-run"]
        if self.arch == "A1":
            return [
                sys.executable, str(ROOT / "a1/pilot.py"), "--plan", str(PLAN),
                "--run-dir", str(self.dir), "--altitude-max", "700", "--fault", self.fault,
                *pilot_flag, *extra,
            ]
        return [
            sys.executable, str(ROOT / "a2/pilot.py"), "--run-dir", str(self.dir),
            "--fault", self.fault, *pilot_flag, *extra,
        ]

    def finish_after_f3(self) -> None:
        killed_t = event_time(self.events_path, "killed")
        if killed_t is None:
            raise RuntimeError("F3 exit without a 'killed' event")
        now = sim_clock(killed_t)
        self.say(f"F3: observing {OBSERVATION_S:.0f} s from t={killed_t:.1f}")
        while now() < killed_t + OBSERVATION_S:
            time.sleep(0.2)
        events = EventLog(self.events_path)
        t_s = now()
        events.write(t_s, "fault_pattern_end", "F3 runner")
        if self.arch == "A2":
            events.write(t_s, "observation_done", "60s after F3; PX4 mission continues (watchdog already OFF)")
            self.wait_penultimate_a2(now)
        else:
            mode = px4_flight_mode()
            state = read_state(self.dir / "channel_state.json") or {}
            seq = state.get("mission_index", -1)
            events.write(t_s, "observation_done", f"60s after F3 mode={mode} seq={seq}")
            events.write(t_s, "offboard_mission_abandoned", f"F3 publisher never restarted mode={mode} seq={seq}")
            self.say(f"A1 F3: mission abandoned (no publisher), PX4 mode={mode} seq={seq}")

    def wait_penultimate_a2(self, now) -> None:
        from pymavlink import mavutil

        csv_path = self.dir / "mission_uploaded.csv"
        stop_seq = penultimate_mission_seq(csv_path)
        stop_geo = penultimate_geo_waypoint(csv_path)
        mav = mavutil.mavlink_connection(MAVLINK_URL.replace("udpin://", "udpin:"), source_system=247)
        seq, lat, lon = -1, None, None
        start = time.monotonic()
        last_report = 0.0
        while time.monotonic() - start < FINISH_TIMEOUT_S:
            msg = mav.recv_match(type=["MISSION_CURRENT", "GLOBAL_POSITION_INT"], blocking=True, timeout=1.0)
            if msg is None:
                continue
            if msg.get_type() == "MISSION_CURRENT":
                seq = int(msg.seq)
            else:
                lat, lon = msg.lat / 1.0e7, msg.lon / 1.0e7
            if time.monotonic() - last_report > 10.0:
                self.say(f"A2 finishing: seq={seq} stop_at={stop_seq}")
                last_report = time.monotonic()
            detail = penultimate_mission_end_detail(seq, lat, lon, stop_seq, stop_geo)
            if detail is not None:
                EventLog(self.events_path).write(now(), "mission_last_waypoint_reached", detail)
                mav.close()
                return
        mav.close()
        EventLog(self.events_path).write(now(), "invalid", "mission_finish_timeout")

    def collect_ulog(self) -> None:
        candidates = [p for p in LOG_ROOT.rglob("*.ulg") if p.stat().st_mtime >= self.start_epoch]
        if not candidates:
            self.say("no ULog written during this run")
            return
        newest = max(candidates, key=lambda p: p.stat().st_mtime)
        target = self.dir / newest.name
        shutil.copy2(newest, target)
        flight = self.dir / "flight.ulg"
        if flight.is_symlink() or flight.exists():
            flight.unlink()
        flight.symlink_to(newest.name)
        (self.dir / "ulog_path.txt").write_text(f"ulog={newest}\n", encoding="utf-8")
        self.say(f"ulog={newest}")
        cmd = [
            sys.executable, str(ROOT / "common/extract_ulog.py"),
            "--ulg", str(target), "--run-dir", str(self.dir), "--experiment-id", self.id,
            "--architecture", EXTRACT_ARCH[self.arch], "--fault", self.fault,
        ]
        if self.triplet is None:
            cmd.append("--pilot")
        else:
            cmd += ["--triplet", str(self.triplet), "--seed", str(5100 + self.triplet),
                    "--architecture-order", self.arch]
        self.child("extract", cmd)

    def write_versions(self) -> None:
        lines = [f"ROS_DISTRO={os.environ.get('ROS_DISTRO', '')}"]
        for name, root in (
            ("px4", PX4_ROOT),
            ("autosoaring", Path("/home/radhouene/autosoaring")),
            ("g5", ROOT),
        ):
            head = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True, text=True,
            )
            dirty = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True, text=True,
            )
            commit = head.stdout.strip() or "unknown"
            porcelain = dirty.stdout.strip()
            lines.append(f"{name}_commit={commit}")
            lines.append(f"{name}_tree={'dirty' if porcelain else 'clean'}")
            if porcelain:
                for row in porcelain.splitlines()[:40]:
                    lines.append(f"{name}_change={row}")
                diff = subprocess.run(
                    ["git", "-C", str(root), "diff", "HEAD"],
                    capture_output=True, text=True,
                )
                cached = subprocess.run(
                    ["git", "-C", str(root), "diff", "--cached"],
                    capture_output=True, text=True,
                )
                patch: list[str] = []
                if diff.stdout.strip():
                    patch.append(f"# git diff HEAD ({name})\n{diff.stdout}")
                if cached.stdout.strip():
                    patch.append(f"# git diff --cached ({name})\n{cached.stdout}")
                untracked_n = 0
                untracked_skip = 0
                for row in porcelain.splitlines():
                    if not row.startswith("??"):
                        continue
                    rel = row[3:].strip()
                    if not rel or rel.endswith("/"):
                        continue
                    full = root / rel
                    if not full.is_file():
                        continue
                    try:
                        size = full.stat().st_size
                    except OSError:
                        continue
                    if size > 512_000:
                        untracked_skip += 1
                        patch.append(
                            f"# untracked skipped ({name}): {rel} size_bytes={size}\n"
                        )
                        continue
                    ut = subprocess.run(
                        [
                            "git", "-C", str(root), "diff", "--no-index", "--",
                            "/dev/null", rel,
                        ],
                        capture_output=True, text=True,
                    )
                    body = ut.stdout or ut.stderr
                    if body.strip():
                        patch.append(f"# untracked ({name}): {rel}\n{body}")
                        untracked_n += 1
                if patch:
                    diff_name = f"versions_{name}.diff"
                    (self.dir / diff_name).write_text("\n".join(patch), encoding="utf-8")
                    lines.append(f"{name}_diff_file={diff_name}")
                    lines.append(f"{name}_diff_bytes={sum(len(p) for p in patch)}")
                    lines.append(f"{name}_untracked_archived={untracked_n}")
                    if untracked_skip:
                        lines.append(f"{name}_untracked_skipped_large={untracked_skip}")
                else:
                    lines.append(f"{name}_diff_file=")
                    lines.append(
                        f"{name}_diff_note=porcelain_dirty_but_no_diff_content"
                    )
        (self.dir / "versions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
        self.open_log()
        return True

    def run(self) -> int:
        self.say(f"experiment_id={self.id} architecture={self.arch} fault={self.fault} started_utc={utc_now()}")
        self.kill_stale()
        self.wait_px4()
        self.write_versions()
        self.start_bag()
        if self.arch == "A2":
            code = self.child("start", [
                sys.executable, str(ROOT / "common/start_mission.py"), "--plan", str(PLAN),
                "--mission-altitude", "500", "--altitude-max", "700",
                "--effective-mission-output", str(self.dir / "mission_uploaded.csv"),
            ])
            if code != 0:
                self.say("mission start failed")
                return code
            time.sleep(1.0)
        code = self.child("pilot", self.pilot_cmd())
        if self.fault == "F3" and code == -signal.SIGKILL:
            self.finish_after_f3()
        elif code != 0:
            self.say(f"pilot failed (exit={code})")
        return 0 if mission_ended(self.events_path) else 3

    def finalize(self, code: int, reason: str) -> None:
        if mission_ended(self.events_path):
            self.say("flight complete: penultimate WP reached")
        else:
            self.say(f"flight INCOMPLETE ({reason}, code={code})")
        self.kill_stale()
        self.stop_px4()
        self.stop_bag()
        self.collect_ulog()
        verdict = "COMPLETE" if run_is_complete(self.dir) else "INCOMPLETE"
        (self.dir / "run_status.txt").write_text(f"{verdict} reason={reason} code={code}\n", encoding="utf-8")
        self.say(f"RESULT {self.id}: {verdict} finished_utc={utc_now()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arch", choices=("A1", "A2"), type=str.upper)
    parser.add_argument("fault", choices=("F1", "F2", "F3"), type=str.upper)
    parser.add_argument("--triplet", type=int, choices=range(1, 6), help="campaign run T01..T05; omit for a pilot run")
    parser.add_argument("--force", action="store_true", help="redo a run that is already complete")
    args = parser.parse_args()

    exp = Experiment(args.arch, args.fault, args.triplet)
    if not exp.prepare_dir(args.force):
        return 0

    def on_signal(signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_signal)
    code, reason = 1, "error"
    try:
        code = exp.run()
        reason = "normal"
    except KeyboardInterrupt:
        code, reason = 130, "interrupted"
    except Exception as exc:
        exp.say(f"runner error: {exc}")
    finally:
        exp.finalize(code, reason)
    return 0 if run_is_complete(exp.dir) else (code or 3)


if __name__ == "__main__":
    sys.exit(main())
