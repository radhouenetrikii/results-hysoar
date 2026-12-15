
from __future__ import annotations

import csv
import math
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "g6_frozen.yaml"
EARTH_RADIUS_M = 6371000.0
G = 9.80665


def load_frozen(path: Path = FROZEN) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class EventWriter:

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        new = not path.is_file()
        self._fh = path.open("a", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        if new:
            self._w.writerow(["wall_s", "event", "alt_m", "detail"])
            self._fh.flush()

    def write(self, event: str, alt_m: float | None = None, detail: str = "") -> None:
        with self._lock:
            self._w.writerow(
                [f"{time.time():.3f}", event, "" if alt_m is None else f"{alt_m:.2f}", detail]
            )
            self._fh.flush()


def read_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def en_from_latlon(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    north = math.radians(lat - lat0) * EARTH_RADIUS_M
    east = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians((lat + lat0) / 2.0))
    return east, north


def latlon_from_en(east: float, north: float, lat0: float, lon0: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(north / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(east / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
    return lat, lon


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def circuit_latlon(cfg: dict) -> list[tuple[float, float]]:
    m = cfg["mission"]
    return [latlon_from_en(e, n, m["home_lat"], m["home_lon"]) for e, n in m["circuit_en_m"]]


class Telemetry:

    def __init__(self, url: str = "udpin://0.0.0.0:14540"):
        self.url = url
        self.lat = self.lon = self.rel_alt = None
        self.airspeed = None
        self.vn = self.ve = 0.0
        self.heading_deg = 0.0
        self.flight_mode = None
        self.stamp = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import asyncio

        asyncio.run(self._main())

    async def _main(self) -> None:
        import asyncio
        import socket

        from mavsdk import System

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        drone = System(port=port)
        await drone.connect(system_address=self.url)
        async for state in drone.core.connection_state():
            if state.is_connected:
                break

        async def position():
            async for p in drone.telemetry.position():
                self.lat, self.lon = float(p.latitude_deg), float(p.longitude_deg)
                self.rel_alt = float(p.relative_altitude_m)
                self.stamp = time.monotonic()

        async def metrics():
            async for fm in drone.telemetry.fixedwing_metrics():
                if math.isfinite(fm.airspeed_m_s):
                    self.airspeed = float(fm.airspeed_m_s)

        async def velocity():
            async for v in drone.telemetry.velocity_ned():
                self.vn, self.ve = float(v.north_m_s), float(v.east_m_s)

        async def heading():
            async for h in drone.telemetry.heading():
                self.heading_deg = float(h.heading_deg)

        async def mode():
            async for fm in drone.telemetry.flight_mode():
                self.flight_mode = str(fm)

        await asyncio.gather(position(), metrics(), velocity(), heading(), mode())

    def ready(self) -> bool:
        return self.rel_alt is not None and self.airspeed is not None

    def track_deg(self) -> float:
        if math.hypot(self.vn, self.ve) > 3.0:
            return math.degrees(math.atan2(self.ve, self.vn)) % 360.0
        return self.heading_deg
