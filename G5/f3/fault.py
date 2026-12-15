
from __future__ import annotations

import os
import signal


class F3:
    name = "F3"
    kills_process = True

    def __init__(self):
        self.fault_time_s: float | None = None

    def arm(self, fault_time_s: float) -> None:
        self.fault_time_s = float(fault_time_s)

    def allows_publish(self, t_s: float) -> bool:
        return self.fault_time_s is None or t_s < self.fault_time_s

    def phase(self, t_s: float) -> str:
        if self.fault_time_s is None:
            return "prefault"
        if t_s < self.fault_time_s:
            return "armed"
        return "killed"

    def observation_start_s(self) -> float | None:
        return self.fault_time_s

    def kill_now(self) -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    def config_yaml(self) -> str:
        return "fault: F3\nprocess_killed: decision_process\nrestart: never\nobservation_s: 60\n"
