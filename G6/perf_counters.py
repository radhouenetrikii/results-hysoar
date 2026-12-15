
from __future__ import annotations

import csv
import math
import os
import signal
import subprocess
import time
from pathlib import Path

INDEX = "perf_index.csv"
CHILD_SAFE_COLUMN = "child_safe"


class PerfAttach:
    def __init__(self, run_dir: Path, events: list[str], cpus: list[int]):
        self.run_dir = run_dir
        self.events = events
        self.cpus = cpus
        self.procs: dict[int, subprocess.Popen] = {}
        self._index = (run_dir / INDEX).open("w", newline="")
        self._w = csv.writer(self._index)
        self._w.writerow(["key", "pid", "start_wall", "file", CHILD_SAFE_COLUMN])

    def attach(self, pid_keys: dict[int, str]) -> list[tuple[int, str]]:
        new = []
        for pid, key in pid_keys.items():
            if pid in self.procs:
                continue
            out = self.run_dir / f"perf_{pid}.csv"
            cmd = ["perf", "stat", "-x", ",", "-I", "1000", "-e", ",".join(self.events), "-p", str(pid), "-o", str(out)]
            start = time.time()
            self.procs[pid] = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                preexec_fn=lambda: os.sched_setaffinity(0, self.cpus),
            )
            self._w.writerow([key, pid, f"{start:.3f}", out.name, 1])
            self._index.flush()
            new.append((pid, key))
        return new

    def stop(self) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p in self.procs.values():
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                p.kill()
        self._index.close()


def _event_name(raw: str) -> str:
    raw = raw.strip()
    if "/" in raw:
        parts = raw.split("/")
        name, mod = parts[1], parts[2] if len(parts) > 2 else ""
        return f"{name}:{mod}" if mod else name
    return raw


def _value(raw: str) -> float:
    raw = raw.strip()
    if raw.startswith("<not counted>"):
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return math.nan


def inherited_children(run_dir: Path) -> dict[str, str]:
    idx = run_dir / INDEX
    if not idx.is_file():
        return {}
    with idx.open() as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        if CHILD_SAFE_COLUMN in (reader.fieldnames or []):
            return {}
    start = {}
    for ent in rows:
        start[ent["key"]] = min(start.get(ent["key"], math.inf), float(ent["start_wall"]))
    out = {}
    for script in ("a1_companion", "a2_companion"):
        if script in start and start.get("mavsdk_server", -math.inf) > start[script]:
            out[script] = "mavsdk_server"
    return out


def parse(run_dir: Path) -> list[dict]:
    rows = []
    idx = run_dir / INDEX
    if not idx.is_file():
        return rows
    with idx.open() as fh:
        for ent in csv.DictReader(fh):
            path = run_dir / ent["file"]
            if not path.is_file():
                continue
            start = float(ent["start_wall"])
            for line in path.read_text().splitlines():
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                f = line.split(",")
                if len(f) < 4:
                    continue
                try:
                    t = float(f[0])
                except ValueError:
                    continue
                try:
                    pct = float(f[5]) if len(f) > 5 and f[5] else 100.0
                except ValueError:
                    pct = math.nan
                if f[1].strip().startswith("<not counted>"):
                    pct = math.nan
                rows.append({
                    "key": ent["key"], "wall": start + t, "event": _event_name(f[3]),
                    "value": _value(f[1]), "pct_enabled": pct,
                })
    return rows
