
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PrefaultDecision:
    stable: bool
    fault_time_s: float | None
    reason: str


class PrefaultGate:
    def __init__(
        self,
        target_airspeed_m_s: float = 12.0,
        airspeed_tolerance_m_s: float = 0.5,
        alt_min_m: float = 220.0,
        alt_max_m: float = 280.0,
        hold_s: float = 10.0,
        fault_delay_s: float = 15.0,
        watch_limit_s: float = 180.0,
        check_altitude: bool = True,
    ):
        self.target_airspeed_m_s = target_airspeed_m_s
        self.airspeed_tolerance_m_s = airspeed_tolerance_m_s
        self.alt_min_m = alt_min_m
        self.alt_max_m = alt_max_m
        self.check_altitude = check_altitude
        self.hold_s = hold_s
        self.fault_delay_s = fault_delay_s
        self.watch_limit_s = watch_limit_s
        self._watch_started_s: float | None = None
        self._stable_since_s: float | None = None
        self._fault_time_s: float | None = None

    def in_band(self, altitude_m: float, airspeed_m_s: float) -> bool:
        speed_ok = abs(airspeed_m_s - self.target_airspeed_m_s) <= self.airspeed_tolerance_m_s
        if not self.check_altitude:
            return speed_ok
        alt_ok = self.alt_min_m <= altitude_m <= self.alt_max_m
        return speed_ok and alt_ok

    def update(self, t_s: float, altitude_m: float, airspeed_m_s: float) -> PrefaultDecision:
        if self._fault_time_s is not None:
            return PrefaultDecision(True, self._fault_time_s, "stable")
        if self._watch_started_s is None:
            self._watch_started_s = t_s
        if t_s - self._watch_started_s > self.watch_limit_s:
            return PrefaultDecision(False, None, "prefault_state_not_reached")

        if not self.in_band(altitude_m, airspeed_m_s):
            self._stable_since_s = None
            return PrefaultDecision(False, None, "waiting_for_band")

        if self._stable_since_s is None:
            self._stable_since_s = t_s
        if t_s - self._stable_since_s < self.hold_s:
            return PrefaultDecision(False, None, "holding_band")

        self._fault_time_s = t_s + self.fault_delay_s
        return PrefaultDecision(True, self._fault_time_s, "stable")
