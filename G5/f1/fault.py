
from __future__ import annotations


class F1:
    name = "F1"
    kills_process = False

    def __init__(self, silence_s: float = 30.0):
        if silence_s <= 0.0:
            raise ValueError("silence_s must be positive")
        self.silence_s = float(silence_s)
        self.fault_time_s: float | None = None

    def arm(self, fault_time_s: float) -> None:
        self.fault_time_s = float(fault_time_s)

    def allows_publish(self, t_s: float) -> bool:
        if self.fault_time_s is None:
            return True
        return not (self.fault_time_s <= t_s < self.fault_time_s + self.silence_s)

    def phase(self, t_s: float) -> str:
        if self.fault_time_s is None:
            return "prefault"
        if t_s < self.fault_time_s:
            return "armed"
        if t_s < self.fault_time_s + self.silence_s:
            return "silent"
        return "restored"

    def observation_start_s(self) -> float | None:
        if self.fault_time_s is None:
            return None
        return self.fault_time_s + self.silence_s

    def config_yaml(self) -> str:
        return f"fault: F1\nsilence_s: {self.silence_s:g}\nobservation_s: 60\n"
