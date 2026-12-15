#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from g6_common import en_from_latlon, load_frozen, read_events
from g6_host import allowed_cpus, host_state, perf_events, pin_all_tasks, top_processes
from g6_windows import analyze_run, write_run_outputs
from perf_counters import PerfAttach
from resource_monitor import ResourceMonitor, find_pids

PX4_ROOT = Path("/home/radhouene/Pictures/PX4-Autopilot")
LOG_ROOT = PX4_ROOT / "build/px4_sitl_default/rootfs/log"
GZ_MSGS = PX4_ROOT / "Tools/simulation/gz/GZ_Msgs/python"
PX4_BINARY = PX4_ROOT / "build/px4_sitl_default/bin/px4"
COMPANION = {"A1": ROOT / "a1_offboard.py", "A2": ROOT / "a2_hysoar.py"}
DDS_TOPICS = PX4_ROOT / "src/modules/uxrce_dds_client/dds_topics.yaml"


def dds_profile() -> str:
    installed = DDS_TOPICS.read_bytes()
    for f in sorted((ROOT / "dds").glob("dds_topics_*.yaml")):
        if f.read_bytes() == installed:
            return f.stem.removeprefix("dds_topics_")
    return "unknown"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GazeboUpdraft:

    def __init__(self, zi: float, wi: float, lifetime: float, period: float, log_path: Path):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        os.environ.setdefault("GZ_IP", "127.0.0.1")
        sys.path.insert(0, str(GZ_MSGS))
        import gz.transport13 as gz
        import thermal_msg_pb2

        self._pb2 = thermal_msg_pb2
        self.zi, self.wi, self.lifetime, self.period = zi, wi, lifetime, period
        self._col = None
        self._lock = threading.Lock()
        self._log = log_path.open("w", encoding="utf-8")
        self._log.write("wall_s,x_east_m,y_north_m,zi_m,wi_m_s,birth_time_s,lifetime_s\n")
        self._node = gz.Node()
        self._pub = self._node.advertise("/world/default/thermal_updrafts", thermal_msg_pb2.ThermalGroup)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def spawn(self, east: float, north: float) -> None:
        with self._lock:
            self._col = (east, north)
        self._publish()

    def _loop(self) -> None:
        while not self._stop.wait(self.period):
            self._publish()

    def _publish(self) -> None:
        with self._lock:
            if self._col is None:
                return
            east, north = self._col
        msg = self._pb2.ThermalGroup()
        th = msg.thermals.add()
        th.id = 1
        th.x, th.y = east, north
        th.zi, th.wi = self.zi, self.wi
        th.lifetime, th.birth_time = self.lifetime, -0.5 * self.lifetime
        self._pub.publish(msg)
        if not self._log.closed:
            self._log.write(
                f"{time.time():.3f},{east:.2f},{north:.2f},{self.zi},{self.wi},{-0.5 * self.lifetime},{self.lifetime}\n"
            )
            self._log.flush()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)
        self._log.close()


class Run:
    def __init__(self, arch: str, rep: int | None, cfg: dict):
        self.arch, self.rep, self.cfg = arch, rep, cfg
        exp = Path(cfg["paths"]["experiments"])
        if rep is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.id = f"G6_SITL_{arch}_PILOT_{stamp}"
            self.dir = exp / "pilots" / self.id
        else:
            self.id = f"G6_SITL_{arch}_RUN_{rep:02d}"
            self.dir = exp / "runs" / self.id
        self.start_epoch = time.time()
        self.procs: list[subprocess.Popen] = []
        self.log = None

    def say(self, text: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        if self.log:
            self.log.write(line + "\n")
            self.log.flush()

    def prepare(self, force: bool) -> bool:
        if self.dir.exists():
            if (self.dir / "run_status.txt").is_file() and "VALID" == (self.dir / "run_status.txt").read_text().split()[0] and not force:
                print(f"skip valid {self.id}")
                return False
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            dest = self.dir.parent / "_attempts" / f"{self.id}_{stamp}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(self.dir), dest)
        self.dir.mkdir(parents=True)
        self.log = (self.dir / "process.log").open("a", encoding="utf-8")
        shutil.copy2(ROOT / "g6_frozen.yaml", self.dir / "g6_frozen.yaml")
        head = subprocess.run(["git", "-C", str(PX4_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        meta = {
            "group": "G6", "id": self.id, "architecture": self.arch, "rep": self.rep,
            "pilot": self.rep is None, "started_utc": utc_now(), "px4_head": head,
            "px4_binary_mtime": datetime.fromtimestamp(PX4_BINARY.stat().st_mtime).isoformat(),
            "cpu_model": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
            "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
            if Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").is_file() else "",
            "loadavg_start": Path("/proc/loadavg").read_text().strip(),
            "dds_profile": dds_profile(),
            "dds_topics_sha256": hashlib.sha256(DDS_TOPICS.read_bytes()).hexdigest(),
        }
        (self.dir / "metadata.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        return True

    def child(self, name: str, cmd: list[str], cpus: list[int] | None = None) -> subprocess.Popen:
        self.say(f"[{name}] start: {' '.join(cmd)}" + (f" cpus={cpus}" if cpus else ""))
        out = (self.dir / f"{name}.log").open("w", encoding="utf-8")
        pre = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=pre)
        self.procs.append(p)
        return p

    def setup_host(self) -> None:
        h = self.cfg["host"]
        pin_all_tasks(os.getpid(), h["harness_cpus"])
        for pid in find_pids({"px4", "gz_sim"}):
            pin_all_tasks(pid, h["sim_cpus"])
        agent_cpus = h["companion_cpus"] if self.arch == "A2" else h["harness_cpus"]
        for pid in find_pids({"xrce_agent"}):
            pin_all_tasks(pid, agent_cpus)
        state = host_state(self.cfg)
        state["top_processes_at_start"] = top_processes()
        (self.dir / "host_state.yaml").write_text(yaml.safe_dump(state, sort_keys=False, allow_unicode=True))
        for p in state["problems"]:
            self.say(f"host: {p}")
        if not state["prepared"] and self.rep is not None and h.get("require_prepared", True):
            raise RuntimeError("host not prepared for a counted run (sudo ./prepare_host.sh)")
        installed, wanted = dds_profile(), h.get("dds_profile")
        self.say(f"DDS topic list: {installed}")
        if wanted and installed != wanted and self.rep is not None:
            raise RuntimeError(f"DDS topic list is {installed}, campaign expects {wanted} (./set_dds_topics.sh {wanted})")
        self.perf = None
        if state["perf_event_paranoid"] <= 2 and shutil.which("perf"):
            self.perf = PerfAttach(self.dir, perf_events(self.cfg), h["harness_cpus"])
        else:
            self.say("WARNING: perf counters unavailable (perf_event_paranoid > 2); CPU time only")

    def attach_perf(self) -> None:
        if not self.perf:
            return
        pids = find_pids(set(self.cfg["host"]["perf_keys"]))
        if "mavsdk_server" not in pids.values():
            pids = {p: k for p, k in pids.items() if k not in ("a1_companion", "a2_companion")}
        for pid, key in self.perf.attach(pids):
            self.say(f"perf attached {key} pid={pid} cpus={allowed_cpus(pid)}")

    @staticmethod
    def kill_stale() -> None:
        for pat in ("G6/a1_offboard.py", "G6/a2_hysoar.py", "G6/start_mission.py", "mavsdk_server"):
            subprocess.run(["pkill", "-9", "-f", pat], check=False)
        time.sleep(0.5)

    def check_env(self) -> None:
        if subprocess.run(["pgrep", "-x", "px4"], capture_output=True).returncode != 0:
            raise RuntimeError("PX4 SITL not running")
        if self.arch == "A2" and subprocess.run(
            ["pgrep", "-f", "MicroXRCEAgent"], capture_output=True
        ).returncode != 0:
            raise RuntimeError("A2 needs MicroXRCEAgent udp4 -p 8888; A1 Offboard does not")

    def execute(self) -> str:
        cfg, m, th = self.cfg, self.cfg["mission"], self.cfg["thermal"]
        meas = cfg["measurement"]
        self.say(f"experiment {self.id} arch={self.arch} utc={utc_now()}")
        self.kill_stale()
        self.check_env()
        self.setup_host()
        mon = ResourceMonitor(
            self.dir / "resource_samples.csv", meas["sample_hz"], meas["rapl_package"], meas["rapl_core"],
            watch_cpus=cfg["host"]["companion_cpus"],
        )
        if not mon.rapl_ok:
            self.say("WARNING: RAPL energy counters not readable (sudo chmod o+r .../energy_uj)")
            if self.rep is not None and cfg["campaign"].get("require_rapl", True):
                raise RuntimeError("RAPL required for counted runs")
        mon.start()
        self.monitor = mon
        self.updraft = GazeboUpdraft(th["zi_m"], th["wi_m_s"], th["lifetime_s"], th["publish_period_s"], self.dir / "thermal.csv")

        start = self.child("start_mission", [sys.executable, str(ROOT / "start_mission.py"), "--run-dir", str(self.dir)])
        if start.wait(timeout=400) != 0:
            raise RuntimeError(f"start_mission exit={start.returncode}")
        subprocess.run(["pkill", "-9", "-f", "mavsdk_server"], check=False)
        time.sleep(1.0)

        comp = self.child(
            "companion", [sys.executable, str(COMPANION[self.arch]), "--run-dir", str(self.dir)],
            cpus=cfg["host"]["companion_cpus"],
        )
        events_path = self.dir / "companion_events.csv"
        spawned = False
        last_report = 0.0
        deadline = time.monotonic() + float(m["run_timeout_s"])
        while time.monotonic() < deadline:
            self.attach_perf()
            events = read_events(events_path)
            names = [e["event"] for e in events]
            if not spawned and "thermal_request" in names:
                req = next(e for e in events if e["event"] == "thermal_request")
                kv = dict(x.split("=") for x in req["detail"].split())
                east, north = en_from_latlon(float(kv["lat"]), float(kv["lon"]), m["home_lat"], m["home_lon"])
                self.updraft.spawn(east, north)
                spawned = True
                self.say(f"Allen column spawned at E={east:.1f} N={north:.1f} m (zi={th['zi_m']}, wi={th['wi_m_s']})")
            if time.monotonic() - last_report > 30.0 and events:
                last = events[-1]
                self.say(f"last event: {last['event']} alt={last['alt_m']}")
                last_report = time.monotonic()
            if comp.poll() is not None:
                self.say(f"companion exit={comp.returncode}")
                return "done" if comp.returncode == 0 else f"companion_exit_{comp.returncode}"
            time.sleep(1.0)
        return "run_timeout"

    def finalize(self, reason: str) -> int:
        for p in self.procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if getattr(self, "perf", None):
            self.perf.stop()
        self.kill_stale()
        if getattr(self, "monitor", None):
            self.monitor.stop()
        if getattr(self, "updraft", None):
            self.updraft.stop()
        self.say("stopping PX4 SITL (SIGINT)")
        subprocess.run(["pkill", "-INT", "-x", "px4"], check=False)
        time.sleep(4.0)
        ulogs = [p for p in LOG_ROOT.rglob("*.ulg") if p.stat().st_mtime >= self.start_epoch]
        if ulogs:
            newest = max(ulogs, key=lambda p: p.stat().st_mtime)
            shutil.copy2(newest, self.dir / newest.name)
            link = self.dir / "flight.ulg"
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(newest.name)
            self.say(f"ulog={newest.name}")
        result = analyze_run(self.dir, self.arch, self.cfg)
        result["runner_reason"] = reason
        if reason != "done":
            result["valid"] = False
            result["reasons"].append(reason)
        write_run_outputs(self.dir, result)
        verdict = "VALID" if result["valid"] else "INVALID"
        (self.dir / "run_status.txt").write_text(f"{verdict} reason={reason} {';'.join(result['reasons'])}\n")
        for phase, w in result["phases"].items():
            cs = w["companion_side"]
            self.say(
                f"{phase}: {w['duration_s']:.0f} s, companion {cs['cpu_pct_one_core']:.2f} %core "
                f"{cs['minstr_per_s']:.1f} Minstr/s {cs['energy_attr_j']:.1f} J, "
                f"px4 {w['px4']['cpu_pct_one_core']:.2f} %core {w['px4']['minstr_per_s']:.1f} Minstr/s, "
                f"foreign on companion CPUs {100 * w['foreign_share']:.1f} %, pkg {w['rapl_pkg_mean_w']:.1f} W"
            )
        self.say(f"RESULT {self.id}: {verdict} ({reason}) finished_utc={utc_now()}")
        return 0 if result["valid"] else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arch", choices=("A1", "A2"), type=str.upper)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_frozen()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    run = Run(args.arch, args.rep, cfg)
    if not run.prepare(args.force):
        return 0
    reason = "error"
    try:
        reason = run.execute()
    except KeyboardInterrupt:
        reason = "interrupted"
    except Exception as exc:
        run.say(f"runner error: {exc!r}")
        reason = f"error:{type(exc).__name__}"
    return run.finalize(reason)


if __name__ == "__main__":
    raise SystemExit(main())
