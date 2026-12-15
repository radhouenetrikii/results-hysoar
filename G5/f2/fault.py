
from __future__ import annotations


class F2:
    name = "F2"
    kills_process = False

    def __init__(self, cycles: int = 6, silence_s: float = 2.5, restored_s: float = 3.0):
        if cycles <= 0 or silence_s <= 0.0 or restored_s <= 0.0:
            raise ValueError("cycles, silence_s and restored_s must be positive")
        self.cycles = int(cycles)
        self.silence_s = float(silence_s)
        self.restored_s = float(restored_s)
        self.fault_time_s: float | None = None

    @property
    def period_s(self) -> float:
        return self.silence_s + self.restored_s

    @property
    def duration_s(self) -> float:
        return self.cycles * self.period_s

    def arm(self, fault_time_s: float) -> None:
        self.fault_time_s = float(fault_time_s)

    def _in_silence(self, t_s: float) -> bool:
        elapsed = t_s - self.fault_time_s
        if elapsed < 0.0 or elapsed >= self.duration_s:
            return False
        return (elapsed % self.period_s) < self.silence_s

    def allows_publish(self, t_s: float) -> bool:
        if self.fault_time_s is None:
            return True
        return not self._in_silence(t_s)

    def phase(self, t_s: float) -> str:
        if self.fault_time_s is None:
            return "prefault"
        if t_s < self.fault_time_s:
            return "armed"
        return "silent" if self._in_silence(t_s) else "restored"

    def observation_start_s(self) -> float | None:
        if self.fault_time_s is None:
            return None
        return self.fault_time_s + self.duration_s

    def config_yaml(self) -> str:
        return (
            "fault: F2\n"
            f"cycles: {self.cycles}\nsilence_s: {self.silence_s:g}\nrestored_s: {self.restored_s:g}\n"
            f"pattern_s: {self.duration_s:g}\nobservation_s: 60\n"
        )
