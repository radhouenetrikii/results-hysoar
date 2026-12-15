
from __future__ import annotations

import csv
import os
import threading
import time
from pathlib import Path

CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")

PROCESS_KEYS = (
    "px4",
    "gz_sim",
    "xrce_agent",
    "mavsdk_server",
    "a1_companion",
    "a2_companion",
    "g6_runner",
)


def classify(comm: str, cmdline: str) -> str | None:
    if comm == "px4" or "px4_sitl_default/bin/px4" in cmdline:
        return "px4"
    if "gz sim" in cmdline or comm.startswith("gz") and "sim" in cmdline:
        return "gz_sim"
    if comm.startswith("MicroXRCEAgent") or "MicroXRCEAgent" in cmdline:
        return "xrce_agent"
    if comm.startswith("mavsdk_server") or "mavsdk_server" in cmdline:
        return "mavsdk_server"
    if "G6/a1_offboard.py" in cmdline:
        return "a1_companion"
    if "G6/a2_hysoar.py" in cmdline:
        return "a2_companion"
    if "G6/runner.py" in cmdline:
        return "g6_runner"
    return None


def _read(path: str) -> str | None:
    try:
        with open(path, "rb") as fh:
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return None


def _pid_cpu_rss(pid: int) -> tuple[float, int] | None:
    stat = _read(f"/proc/{pid}/stat")
    if stat is None:
        return None
    fields = stat[stat.rfind(")") + 2 :].split()
    utime, stime = int(fields[11]), int(fields[12])
    rss_pages = int(fields[21])
    return (utime + stime) / CLK_TCK, rss_pages * PAGE


def find_pids(keys) -> dict[int, str]:
    out = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        comm = (_read(f"/proc/{name}/comm") or "").strip()
        cmd = (_read(f"/proc/{name}/cmdline") or "").replace("\x00", " ")
        key = classify(comm, cmd)
        if key in keys:
            out[int(name)] = key
    return out


def _busy_total(fields: list[str]) -> tuple[float, float]:
    vals = [int(v) for v in fields[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    total = sum(vals[:8])
    return (total - idle) / CLK_TCK, total / CLK_TCK


def _system_busy_s(watch: frozenset[int] = frozenset()) -> tuple[float, float, float]:
    lines = (_read("/proc/stat") or "").splitlines()
    busy, total = _busy_total(lines[0].split())
    watched = 0.0
    for line in lines[1:]:
        f = line.split()
        if not f or not f[0].startswith("cpu"):
            break
        if int(f[0][3:]) in watch:
            watched += _busy_total(f)[0]
    return busy, total, watched


class Rapl:
    def __init__(self, zone: str):
        self.zone = Path(zone)
        self._last: int | None = None
        try:
            self.max_uj = int((self.zone / "max_energy_range_uj").read_text())
            int((self.zone / "energy_uj").read_text())
            self.ok = True
        except (OSError, ValueError):
            self.max_uj = 0
            self.ok = False

    def delta_j(self) -> float:
        if not self.ok:
            return float("nan")
        try:
            now = int((self.zone / "energy_uj").read_text())
        except (OSError, ValueError):
            return float("nan")
        if self._last is None:
            self._last = now
            return 0.0
        d = now - self._last
        if d < 0:
            d += self.max_uj
        self._last = now
        return d / 1e6


class ResourceMonitor:
    def __init__(self, out_csv: Path, hz: float, rapl_pkg: str, rapl_core: str, watch_cpus=()):
        self.out_csv = out_csv
        self.period = 1.0 / hz
        self.watch = frozenset(int(c) for c in watch_cpus)
        self.pkg = Rapl(rapl_pkg)
        self.core = Rapl(rapl_core)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._pid_key: dict[int, str | None] = {}
        self._pid_cpu: dict[int, float] = {}

    @property
    def rapl_ok(self) -> bool:
        return self.pkg.ok

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _scan(self) -> dict[str, list[float]]:
        out = {k: [0.0, 0.0] for k in PROCESS_KEYS}
        alive = set()
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            alive.add(pid)
            if pid not in self._pid_key:
                comm = (_read(f"/proc/{pid}/comm") or "").strip()
                cmd = (_read(f"/proc/{pid}/cmdline") or "").replace("\x00", " ")
                self._pid_key[pid] = classify(comm, cmd)
            key = self._pid_key[pid]
            if key is None:
                continue
            got = _pid_cpu_rss(pid)
            if got is None:
                continue
            cpu, rss = got
            prev = self._pid_cpu.get(pid)
            out[key][0] += cpu - prev if prev is not None else cpu
            out[key][1] += rss
            self._pid_cpu[pid] = cpu
        for pid in list(self._pid_key):
            if pid not in alive:
                self._pid_key.pop(pid, None)
                self._pid_cpu.pop(pid, None)
        return out

    def _loop(self) -> None:
        self._scan()
        self.pkg.delta_j()
        self.core.delta_j()
        busy0, total0, watch0 = _system_busy_s(self.watch)
        fields = ["wall_s", "sys_busy_cpu_s", "sys_total_cpu_s", "comp_cpus_busy_s", "rapl_pkg_j", "rapl_core_j"]
        for k in PROCESS_KEYS:
            fields += [f"{k}_cpu_s", f"{k}_rss_b"]
        with self.out_csv.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(fields)
            next_t = time.monotonic() + self.period
            while not self._stop.is_set():
                delay = next_t - time.monotonic()
                if delay > 0 and self._stop.wait(delay):
                    break
                next_t += self.period
                procs = self._scan()
                busy, total, watch = _system_busy_s(self.watch)
                row = [
                    f"{time.time():.3f}",
                    f"{busy - busy0:.3f}",
                    f"{total - total0:.3f}",
                    f"{watch - watch0:.3f}",
                    f"{self.pkg.delta_j():.6f}",
                    f"{self.core.delta_j():.6f}",
                ]
                busy0, total0, watch0 = busy, total, watch
                for k in PROCESS_KEYS:
                    row += [f"{procs[k][0]:.4f}", f"{int(procs[k][1])}"]
                w.writerow(row)
                fh.flush()
