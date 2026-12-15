
from __future__ import annotations

import math
import threading
import time
from typing import Optional

from px4_msgs.msg import AutosoaringControl, AutosoaringStatus
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

_NAN = float("nan")

STATUS_MAX_AGE_S = 1.5

PX4_OUT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)
PX4_IN_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


class SoaringBridge:
    def __init__(self, node: Node):
        self._node = node
        self._pub = node.create_publisher(
            AutosoaringControl, "/fmu/in/autosoaring_control", PX4_IN_QOS
        )
        self._lock = threading.Lock()
        self._soaring_mode = AutosoaringControl.SOARING_OFF
        self._loiter_radius_m = _NAN
        self._loiter_lat = _NAN
        self._loiter_lon = _NAN
        self._airspeed_cmd = _NAN
        self._bank_angle_cmd = _NAN
        self._loiter_clockwise = True
        self.status: Optional[AutosoaringStatus] = None
        self._status_recv_mono: float | None = None
        self._status_msg_ts: int | None = None
        self._sub = node.create_subscription(
            AutosoaringStatus, "/fmu/out/autosoaring_status", self._on_status, PX4_OUT_QOS
        )
        self._timer = node.create_timer(0.5, self._republish)

    def _on_status(self, msg: AutosoaringStatus) -> None:
        self.status = msg
        self._status_recv_mono = time.monotonic()
        self._status_msg_ts = int(msg.timestamp)

    def status_age_s(self) -> float | None:
        if self._status_recv_mono is None:
            return None
        return time.monotonic() - self._status_recv_mono

    def status_fresh(self, max_age_s: float = STATUS_MAX_AGE_S) -> bool:
        age = self.status_age_s()
        return age is not None and age <= max_age_s

    def _build_msg(self) -> AutosoaringControl:
        msg = AutosoaringControl()
        msg.timestamp = int(time.time() * 1_000_000)
        msg.soaring_mode = self._soaring_mode
        msg.loiter_radius_m = self._loiter_radius_m
        msg.loiter_lat = self._loiter_lat
        msg.loiter_lon = self._loiter_lon
        msg.airspeed_cmd = self._airspeed_cmd
        msg.bank_angle_cmd = self._bank_angle_cmd
        msg.loiter_clockwise = self._loiter_clockwise
        return msg

    def _republish(self) -> None:
        with self._lock:
            self._pub.publish(self._build_msg())

    def set_off(self) -> None:
        with self._lock:
            self._soaring_mode = AutosoaringControl.SOARING_OFF
            self._loiter_radius_m = _NAN
            self._loiter_lat = _NAN
            self._loiter_lon = _NAN
            self._airspeed_cmd = _NAN
            self._bank_angle_cmd = _NAN
            self._pub.publish(self._build_msg())

    def set_glide_fixed(self) -> None:
        with self._lock:
            self._soaring_mode = AutosoaringControl.SOARING_GLIDE_FIXED
            self._loiter_radius_m = _NAN
            self._loiter_lat = _NAN
            self._loiter_lon = _NAN
            self._airspeed_cmd = _NAN
            self._bank_angle_cmd = _NAN
            self._pub.publish(self._build_msg())

    def set_thermal_bank(self, lat: float, lon: float, bank_deg: float) -> None:
        with self._lock:
            self._soaring_mode = AutosoaringControl.SOARING_THERMAL_BANK
            self._loiter_radius_m = _NAN
            self._loiter_lat = float(lat)
            self._loiter_lon = float(lon)
            self._bank_angle_cmd = float(bank_deg)
            self._airspeed_cmd = _NAN
            self._loiter_clockwise = True
            self._pub.publish(self._build_msg())

    def snapshot(self) -> str:
        status = self.status
        if status is None:
            return "status=none"
        age = self.status_age_s()
        age_s = f"age={age:.2f}s" if age is not None else "age=?"
        base = (
            f"src={status.source} req={status.soaring_mode_requested} "
            f"eff={status.soaring_mode_effective} phase={status.fmu_soaring_phase} "
            f"exit={status.soaring_exit_cause} {age_s}"
        )
        if math.isfinite(status.guard_eas_m_s) and math.isfinite(status.measured_eas_m_s):
            return f"{base} guard={status.guard_eas_m_s:.2f} eas={status.measured_eas_m_s:.2f}"
        return base
