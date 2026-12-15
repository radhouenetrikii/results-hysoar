
from __future__ import annotations


class GlideTrigger:
    def __init__(
        self,
        target_altitude_m: float = 500.0,
        tolerance_m: float = 20.0,
        watch_limit_s: float = 600.0,
    ):
        if tolerance_m < 0.0:
            raise ValueError("tolerance_m must be non-negative")
        self.target_altitude_m = float(target_altitude_m)
        self.alt_min_m = self.target_altitude_m - float(tolerance_m)
        self.alt_max_m = self.target_altitude_m + float(tolerance_m)
        self.watch_limit_s = float(watch_limit_s)
        self.started_at_s: float | None = None
        self._watch_started_s: float | None = None

    def update(self, t_s: float, altitude_m: float) -> str:
        if self.started_at_s is not None:
            return "gliding"
        if self._watch_started_s is None:
            self._watch_started_s = t_s
        if t_s - self._watch_started_s > self.watch_limit_s:
            return "altitude_not_reached"
        if self.target_altitude_m <= altitude_m <= self.alt_max_m:
            self.started_at_s = t_s
            return "gliding"
        return "waiting"
