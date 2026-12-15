
from __future__ import annotations


class F0:
    name = "F0"
    kills_process = False

    def __init__(self):
        self.silence_s = 0.0
        self.fault_time_s: float | None = None

    def arm(self, fault_time_s: float) -> None:
        self.fault_time_s = float(fault_time_s)

    def allows_publish(self, t_s: float) -> bool:
        return True

    def phase(self, t_s: float) -> str:
        if self.fault_time_s is None:
            return "prefault"
        return "nominal"

    def observation_start_s(self) -> float | None:
        return self.fault_time_s

    def config_yaml(self) -> str:
        return "fault: F0\nsilence_s: 0\nobservation_s: 60\n"
