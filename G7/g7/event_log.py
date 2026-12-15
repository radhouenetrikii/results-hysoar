
from __future__ import annotations

import csv
import fcntl
import time
from pathlib import Path


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                csv.writer(handle).writerow(["elapsed_s", "utc_ns", "event", "detail"])
                fcntl.flock(handle, fcntl.LOCK_UN)

    def write(self, t_s: float, event: str, detail: str = "") -> None:
        with self.path.open("a", newline="") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            csv.writer(handle).writerow(
                [f"{t_s:.3f}", str(time.time_ns()), event, detail]
            )
            fcntl.flock(handle, fcntl.LOCK_UN)
