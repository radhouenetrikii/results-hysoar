
from __future__ import annotations

import asyncio
import logging
import math
import socket
import threading

from mavsdk import System


def free_grpc_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


async def connect_system(url: str) -> System:
    port = free_grpc_port()
    drone = System(port=port)
    await drone.connect(system_address=url)
    async for state in drone.core.connection_state():
        if state.is_connected:
            break
    return drone

_log = logging.getLogger(__name__)


class MavlinkState:
    def __init__(self, url: str, *, start_delay_s: float = 0.0):
        self.altitude_m = None
        self.airspeed = None
        self.mission_current = -1
        self.latitude_deg = None
        self.longitude_deg = None
        self.armed = False
        self.flight_mode = None
        self.connected = False
        self._url = url
        self._start_delay_s = start_delay_s
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.run(self._listen_forever())

    async def _listen_forever(self) -> None:
        if self._start_delay_s > 0.0:
            await asyncio.sleep(self._start_delay_s)
        backoff_s = 1.0
        while True:
            try:
                await self._listen_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                _log.warning("MAVSDK telemetry lost (%s); retry in %.1fs", exc, backoff_s)
                await asyncio.sleep(backoff_s)
                backoff_s = min(backoff_s * 1.5, 10.0)

    async def _listen_once(self) -> None:
        drone = await connect_system(self._url)
        async for state in drone.core.connection_state():
            if state.is_connected:
                break
        self.connected = True
        backoff_s = 1.0
        _log.info("MAVSDK connected on %s", self._url)

        async def follow_position() -> None:
            async for position in drone.telemetry.position():
                self.altitude_m = float(position.relative_altitude_m)
                self.latitude_deg = float(position.latitude_deg)
                self.longitude_deg = float(position.longitude_deg)

        async def follow_airspeed() -> None:
            async for metrics in drone.telemetry.fixedwing_metrics():
                speed = float(metrics.airspeed_m_s)
                if math.isfinite(speed):
                    self.airspeed = speed

        async def follow_mission_raw() -> None:
            async for progress in drone.mission_raw.mission_progress():
                self.mission_current = int(progress.current)

        async def follow_armed() -> None:
            async for armed in drone.telemetry.armed():
                self.armed = bool(armed)

        async def follow_mode() -> None:
            async for mode in drone.telemetry.flight_mode():
                self.flight_mode = mode

        await asyncio.gather(
            follow_position(),
            follow_airspeed(),
            follow_mission_raw(),
            follow_armed(),
            follow_mode(),
        )
