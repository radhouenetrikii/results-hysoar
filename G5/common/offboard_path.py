
from __future__ import annotations

import math

NAV_WAYPOINT = 16
NAV_LAND = 21
NAV_TAKEOFF = 22
NAV_LOITER_TO_ALT = 31
_NAV_COMMANDS = (NAV_WAYPOINT, NAV_LAND, NAV_TAKEOFF, NAV_LOITER_TO_ALT)
_MIN_TANGENT_LEG_M = 150.0


def horizontal_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_m = 6378137.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_m * math.asin(math.sqrt(a))


def offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    dlat = north_m / 111320.0
    cos_lat = math.cos(math.radians(lat))
    dlon = east_m / (111320.0 * cos_lat) if abs(cos_lat) > 1e-6 else 0.0
    return lat + dlat, lon + dlon


def orbit_carrot(
    center_lat: float,
    center_lon: float,
    lat: float,
    lon: float,
    radius_m: float = 120.0,
    lead_deg: float = 45.0,
) -> tuple[float, float, float]:
    north_m, east_m, _ = to_ned(lat, lon, 0.0, center_lat, center_lon)
    angle_rad = math.atan2(east_m, north_m) + math.radians(lead_deg)
    carrot_lat, carrot_lon = offset_latlon(
        center_lat, center_lon, radius_m * math.cos(angle_rad), radius_m * math.sin(angle_rad)
    )
    course_deg = (math.degrees(angle_rad) + 90.0) % 360.0
    return carrot_lat, carrot_lon, course_deg


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    east = math.sin(dlambda) * math.cos(phi2)
    north = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return math.degrees(math.atan2(east, north)) % 360.0


def wrap_deg(error_deg: float) -> float:
    return (error_deg + 180.0) % 360.0 - 180.0


def to_ned(lat: float, lon: float, altitude_up_m: float, home_lat: float, home_lon: float) -> tuple[float, float, float]:
    north_m = horizontal_m(home_lat, home_lon, lat, home_lon)
    if lat < home_lat:
        north_m = -north_m
    east_m = horizontal_m(home_lat, home_lon, home_lat, lon)
    if lon < home_lon:
        east_m = -east_m
    return north_m, east_m, -float(altitude_up_m)


def ned_points_in_px4_frame(
    items,
    here_lat: float,
    here_lon: float,
    here_alt_up_m: float,
    here_north_m: float,
    here_east_m: float,
    here_down_m: float,
) -> list[tuple[int, float, float, float]]:
    points: list[tuple[int, float, float, float]] = []
    for item in items:
        if int(item.command) not in _NAV_COMMANDS:
            continue
        lat = float(item.x) / 1.0e7
        lon = float(item.y) / 1.0e7
        if lat == 0.0 and lon == 0.0:
            continue
        north_offset_m, east_offset_m, _ = to_ned(lat, lon, float(item.z), here_lat, here_lon)
        down_m = here_down_m - (float(item.z) - here_alt_up_m)
        points.append(
            (
                int(item.seq),
                here_north_m + north_offset_m,
                here_east_m + east_offset_m,
                down_m,
            )
        )
    return points


def ned_points(items, home_lat: float, home_lon: float) -> list[tuple[int, float, float, float]]:
    points: list[tuple[int, float, float, float]] = []
    for item in items:
        if int(item.command) not in _NAV_COMMANDS:
            continue
        lat = float(item.x) / 1.0e7
        lon = float(item.y) / 1.0e7
        if lat == 0.0 and lon == 0.0:
            continue
        north_m, east_m, down_m = to_ned(lat, lon, float(item.z), home_lat, home_lon)
        points.append((int(item.seq), north_m, east_m, down_m))
    return points


class NedMission:

    def __init__(
        self,
        points: list[tuple[int, float, float, float]],
        lead_m: float = 120.0,
        capture_m: float = 80.0,
    ):
        if not points:
            raise ValueError("mission has no horizontal waypoints")
        self.points = points
        self.lead_m = lead_m
        self.capture_m = capture_m
        self.index = 0

    @property
    def finished(self) -> bool:
        return self.index >= len(self.points)

    def update(self, north_m: float, east_m: float) -> tuple[float, float, float, int, float]:
        seq, north, east, down = self.points[min(self.index, len(self.points) - 1)]
        distance_m = math.hypot(north - north_m, east - east_m)
        if distance_m > self.lead_m:
            return north, east, down, seq, distance_m
        while self.index < len(self.points) - 1 and self._passed(north_m, east_m):
            self.index += 1
        if self.finished:
            _, north, east, down = self.points[-1]
            return north, east, down, -1, 0.0
        seq, north, east, down = self.points[self.index]
        distance_m = math.hypot(north - north_m, east - east_m)
        return north, east, down, seq, distance_m

    def _passed(self, north_m: float, east_m: float) -> bool:
        _, north, east, _ = self.points[self.index]
        if math.hypot(north - north_m, east - east_m) <= self.capture_m:
            return True
        if self.index + 1 >= len(self.points):
            return False
        _, next_north, next_east, _ = self.points[self.index + 1]
        along_north = next_north - north
        along_east = next_east - east
        length_m = math.hypot(along_north, along_east)
        if length_m < 1.0:
            return True
        progress_m = ((north_m - north) * along_north + (east_m - east) * along_east) / length_m
        cross_m = abs((north_m - north) * -along_east + (east_m - east) * along_north) / length_m
        return progress_m >= length_m and cross_m <= 40.0

    def path_velocity(self, speed_m_s: float, north_m: float, east_m: float) -> tuple[float, float, float]:
        if self.index <= 0:
            north = self.points[0][1] - north_m
            east = self.points[0][2] - east_m
        else:
            north = self.points[self.index][1] - self.points[self.index - 1][1]
            east = self.points[self.index][2] - self.points[self.index - 1][2]
        length_m = math.hypot(north, east)
        if length_m < 1.0:
            return speed_m_s, 0.0, 0.0
        return speed_m_s * north / length_m, speed_m_s * east / length_m, 0.0


def global_points(items) -> list[tuple[int, float, float, float]]:
    points: list[tuple[int, float, float, float]] = []
    for item in items:
        if int(item.command) not in _NAV_COMMANDS:
            continue
        lat = float(item.x) / 1.0e7
        lon = float(item.y) / 1.0e7
        if lat == 0.0 and lon == 0.0:
            continue
        points.append((int(item.seq), lat, lon, float(item.z)))
    return points


class GlobalMission:

    def __init__(
        self,
        points: list[tuple[int, float, float, float]],
        lead_m: float = 90.0,
        capture_m: float = 75.0,
        capture_only: bool = True,
    ):
        if not points:
            raise ValueError("mission has no horizontal waypoints")
        self.points = points
        self.lead_m = lead_m
        self.capture_m = capture_m
        self.capture_only = capture_only
        self.index = 0

    @property
    def finished(self) -> bool:
        return self.index >= len(self.points)

    def skip_passed(self, lat: float, lon: float) -> None:
        while self.index < len(self.points) - 1 and self._passed(lat, lon):
            self.index += 1

    def update(
        self,
        lat: float,
        lon: float,
        stop_at_seq: int | None = None,
    ) -> tuple[float, float, float, int, float]:
        seq, point_lat, point_lon, alt_m = self.points[min(self.index, len(self.points) - 1)]
        distance_m = horizontal_m(lat, lon, point_lat, point_lon)
        if distance_m > self.lead_m:
            return point_lat, point_lon, alt_m, seq, distance_m
        while self.index < len(self.points) - 1 and self._passed(lat, lon):
            next_seq = self.points[self.index + 1][0]
            if stop_at_seq is not None and next_seq > stop_at_seq:
                break
            self.index += 1
        if self.finished:
            _, point_lat, point_lon, alt_m = self.points[-1]
            return point_lat, point_lon, alt_m, -1, 0.0
        seq, point_lat, point_lon, alt_m = self.points[self.index]
        return point_lat, point_lon, alt_m, seq, horizontal_m(lat, lon, point_lat, point_lon)

    def course_and_cross_track(self, lat: float, lon: float) -> tuple[float, float]:
        current = self.points[min(self.index, len(self.points) - 1)]
        course_deg = bearing_deg(lat, lon, current[1], current[2])
        if not (0 < self.index < len(self.points)):
            return course_deg, 0.0
        previous = self.points[self.index - 1]
        leg_m = horizontal_m(previous[1], previous[2], current[1], current[2])
        leg_deg = bearing_deg(previous[1], previous[2], current[1], current[2])
        if leg_m < _MIN_TANGENT_LEG_M or abs(wrap_deg(leg_deg - course_deg)) >= 60.0:
            return course_deg, 0.0
        north_leg, east_leg, _ = to_ned(current[1], current[2], 0.0, previous[1], previous[2])
        north_ac, east_ac, _ = to_ned(lat, lon, 0.0, previous[1], previous[2])
        length_m = math.hypot(north_leg, east_leg)
        if length_m < 1.0:
            return leg_deg, 0.0
        cross_m = (east_ac * north_leg - north_ac * east_leg) / length_m
        return leg_deg, cross_m

    def path_velocity(self, speed_m_s: float, lat: float, lon: float) -> tuple[float, float, float]:
        course_deg, _cross_m = self.course_and_cross_track(lat, lon)
        course_rad = math.radians(course_deg)
        return speed_m_s * math.cos(course_rad), speed_m_s * math.sin(course_rad), 0.0

    def first_outbound_target(self) -> tuple[float, float, float, int]:
        if len(self.points) >= 2:
            seq, lat, lon, alt_m = self.points[1]
            return lat, lon, alt_m, seq
        seq, lat, lon, alt_m = self.points[0]
        return lat, lon, alt_m, seq

    def first_leg_velocity(self, speed_m_s: float) -> tuple[float, float, float]:
        if len(self.points) < 2:
            return speed_m_s, 0.0, 0.0
        start = self.points[0]
        end = self.points[1]
        course_deg = bearing_deg(start[1], start[2], end[1], end[2])
        course_rad = math.radians(course_deg)
        return speed_m_s * math.cos(course_rad), speed_m_s * math.sin(course_rad), 0.0

    def _passed(self, lat: float, lon: float) -> bool:
        _, point_lat, point_lon, _ = self.points[self.index]
        if horizontal_m(lat, lon, point_lat, point_lon) <= self.capture_m:
            return True
        if self.index + 1 >= len(self.points):
            return False
        _, next_lat, next_lon, _ = self.points[self.index + 1]
        north_m, east_m, _ = to_ned(lat, lon, 0.0, point_lat, point_lon)
        next_north_m, next_east_m, _ = to_ned(next_lat, next_lon, 0.0, point_lat, point_lon)
        length_m = math.hypot(next_north_m, next_east_m)
        if length_m < 1.0:
            return True
        progress_m = (north_m * next_north_m + east_m * next_east_m) / length_m
        cross_m = abs(north_m * -next_east_m + east_m * next_north_m) / length_m
        return progress_m >= length_m and cross_m <= 40.0


def climb_alt_m(mission_alt_m: float, altitude_m: float, lead_m: float = 15.0) -> float:
    return min(mission_alt_m, altitude_m + lead_m)


def climb_down_m(mission_down_m: float, altitude_m: float, lead_m: float = 15.0) -> float:
    return max(mission_down_m, -(altitude_m + lead_m))


def nav_points(items) -> list[tuple[int, float, float]]:
    points: list[tuple[int, float, float]] = []
    for item in items:
        if int(item.command) not in _NAV_COMMANDS:
            continue
        lat = float(item.x) / 1.0e7
        lon = float(item.y) / 1.0e7
        if lat == 0.0 and lon == 0.0:
            continue
        points.append((int(item.seq), lat, lon))
    return points


class PathGuide:

    def __init__(
        self,
        points: list[tuple[int, float, float]],
        start_seq: int,
        acceptance_m: float = 50.0,
        lookahead_m: float = 120.0,
        bank_limit_deg: float = 25.0,
    ):
        if not points:
            raise ValueError("mission has no horizontal waypoints")
        self.points = points
        self.acceptance_m = acceptance_m
        self.lookahead_m = lookahead_m
        self.bank_limit_deg = bank_limit_deg
        self.index = 0
        for index, point in enumerate(points):
            if point[0] >= start_seq:
                self.index = index
                break
        else:
            self.index = len(points)
        self._bearing_deg = 0.0

    @property
    def finished(self) -> bool:
        return self.index >= len(self.points)

    def update(self, lat: float, lon: float, heading_deg: float) -> tuple[float, float, int, float]:
        while self.index < len(self.points):
            _, waypoint_lat, waypoint_lon = self.points[self.index]
            if horizontal_m(lat, lon, waypoint_lat, waypoint_lon) > self.acceptance_m:
                break
            self.index += 1
        if self.finished:
            return self._bearing_deg, 0.0, -1, 0.0

        aim = self.index
        while aim + 1 < len(self.points):
            _, waypoint_lat, waypoint_lon = self.points[aim]
            if horizontal_m(lat, lon, waypoint_lat, waypoint_lon) >= self.lookahead_m:
                break
            aim += 1
        seq, waypoint_lat, waypoint_lon = self.points[aim]
        distance_m = horizontal_m(lat, lon, waypoint_lat, waypoint_lon)
        self._bearing_deg = bearing_deg(lat, lon, waypoint_lat, waypoint_lon)
        heading_error_deg = wrap_deg(self._bearing_deg - heading_deg)
        roll_deg = max(-self.bank_limit_deg, min(self.bank_limit_deg, 1.2 * heading_error_deg))
        return self._bearing_deg, roll_deg, seq, distance_m
