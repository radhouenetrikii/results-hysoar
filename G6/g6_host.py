#!/usr/bin/env python3

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from g6_common import load_frozen

CPU_SYS = Path("/sys/devices/system/cpu")


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def pin_all_tasks(pid: int, cpus: list[int]) -> bool:
    ok = False
    try:
        tids = [int(t) for t in os.listdir(f"/proc/{pid}/task")]
    except OSError:
        return False
    for tid in tids:
        try:
            os.sched_setaffinity(tid, cpus)
            ok = True
        except OSError:
            pass
    return ok


def allowed_cpus(pid: int) -> str:
    for line in _read(Path(f"/proc/{pid}/status")).splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split(":", 1)[1].strip()
    return ""


def perf_paranoid() -> int:
    try:
        return int(_read(Path("/proc/sys/kernel/perf_event_paranoid")))
    except ValueError:
        return 99


def perf_events(cfg: dict) -> list[str]:
    events = list(cfg["host"]["perf_events"])
    if perf_paranoid() >= 2:
        events = [e for e in events if not e.endswith(":k")]
    return events


def host_state(cfg: dict) -> dict:
    h = cfg["host"]
    freq = int(h["companion_freq_khz"])
    cpus = {}
    for c in h["companion_cpus"]:
        d = CPU_SYS / f"cpu{c}" / "cpufreq"
        cpus[c] = {
            "governor": _read(d / "scaling_governor"),
            "min_khz": int(_read(d / "scaling_min_freq") or 0),
            "max_khz": int(_read(d / "scaling_max_freq") or 0),
            "cur_khz": int(_read(d / "scaling_cur_freq") or 0),
        }
    paranoid = perf_paranoid()
    rapl = os.access(Path(cfg["measurement"]["rapl_package"]) / "energy_uj", os.R_OK)
    perf_bin = subprocess.run(["which", "perf"], capture_output=True, text=True).stdout.strip()
    problems = []
    for c, s in cpus.items():
        if s["governor"] != "performance" or s["min_khz"] != freq or s["max_khz"] != freq:
            problems.append(f"cpu{c} not locked at {freq} kHz ({s['governor']} {s['min_khz']}-{s['max_khz']})")
    if not perf_bin:
        problems.append("perf not installed")
    if paranoid > 1:
        problems.append(f"perf_event_paranoid={paranoid} (need <= 1)")
    if not rapl:
        problems.append("RAPL energy_uj not readable")
    return {
        "prepared": not problems,
        "problems": problems,
        "companion_cpus": cpus,
        "perf_event_paranoid": paranoid,
        "perf_events": perf_events(cfg),
        "rapl_readable": rapl,
        "no_turbo": _read(CPU_SYS / "intel_pstate/no_turbo"),
        "loadavg": _read(Path("/proc/loadavg")),
    }


def top_processes(n: int = 12) -> list[str]:
    return subprocess.run(
        ["ps", "-eo", "pid,pcpu,rss,comm", "--sort=-pcpu"], capture_output=True, text=True
    ).stdout.splitlines()[: n + 1]


def main() -> int:
    s = host_state(load_frozen())
    for c, v in s["companion_cpus"].items():
        print(f"cpu{c}: {v['governor']} {v['min_khz']}-{v['max_khz']} kHz (now {v['cur_khz']})")
    print(f"perf_event_paranoid={s['perf_event_paranoid']} events={','.join(s['perf_events'])}")
    print(f"rapl_readable={s['rapl_readable']} no_turbo={s['no_turbo']}")
    if s["prepared"]:
        print("host prepared")
        return 0
    for p in s["problems"]:
        print(f"NOT PREPARED: {p}")
    print("run: sudo ./prepare_host.sh")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
