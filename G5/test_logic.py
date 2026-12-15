#!/usr/bin/env python3

from pathlib import Path

from common.faults import make_fault
from f1.fault import F1
from f2.fault import F2
from f3.fault import F3
from common.glide_trigger import GlideTrigger
from common.prefault import PrefaultGate
from common.offboard_path import (
    GlobalMission,
    NedMission,
    PathGuide,
    bearing_deg,
    climb_alt_m,
    climb_down_m,
    horizontal_m,
    orbit_carrot,
    to_ned,
)
from common.landing_stop import companion_events_request_sitl_stop
from common.mission_index import (
    last_survey_waypoint,
    mission_seq_reached,
    penultimate_geo_waypoint,
    penultimate_mission_seq,
)
from common.qgc_plan import (
    MAV_CMD_DO_CHANGE_SPEED,
    MAV_CMD_NAV_LAND,
    MAV_CMD_NAV_TAKEOFF,
    MAV_CMD_NAV_WAYPOINT,
    load_mission_items,
)


def test_fault_channel():
    channel = F1(30.0)
    channel.arm(100.0)
    assert channel.allows_publish(99.9)
    assert not channel.allows_publish(100.0)
    assert not channel.allows_publish(129.9)
    assert channel.allows_publish(130.0)
    assert channel.phase(90.0) == "armed"
    assert channel.phase(110.0) == "silent"
    assert channel.phase(130.0) == "restored"


def test_fault_f1_observation_starts_after_30_s():
    fault = F1()
    fault.arm(100.0)
    assert fault.observation_start_s() == 130.0
    assert not fault.kills_process


def test_fault_f2_six_bursts():
    fault = F2()
    fault.arm(100.0)
    assert fault.duration_s == 33.0
    assert fault.observation_start_s() == 133.0
    assert fault.phase(100.0) == "silent" and not fault.allows_publish(100.0)
    assert fault.phase(102.4) == "silent"
    assert fault.phase(102.5) == "restored" and fault.allows_publish(102.5)
    assert fault.phase(105.4) == "restored"
    assert fault.phase(127.5) == "silent"
    assert fault.phase(130.0) == "restored"
    assert fault.phase(200.0) == "restored" and fault.allows_publish(200.0)
    edges = 0
    last = fault.phase(99.9)
    t_s = 100.0
    while t_s < 140.0:
        phase = fault.phase(t_s)
        if last == "silent" and phase == "restored":
            edges += 1
        last = phase
        t_s = round(t_s + 0.05, 2)
    assert edges == 6


def test_fault_f3_never_restores():
    fault = F3()
    fault.arm(100.0)
    assert fault.kills_process
    assert fault.phase(99.0) == "armed"
    assert fault.phase(100.0) == "killed"
    assert not fault.allows_publish(10_000.0)
    assert fault.observation_start_s() == 100.0
    assert [make_fault(name).name for name in ("F1", "f2", "F3")] == ["F1", "F2", "F3"]


def test_prefault_requires_ten_seconds():
    gate = PrefaultGate(fault_delay_s=15.0, hold_s=10.0)
    early = gate.update(0.0, 250.0, 12.0)
    assert early.fault_time_s is None
    still = gate.update(9.0, 250.0, 12.0)
    assert still.fault_time_s is None
    ready = gate.update(10.0, 250.0, 12.0)
    assert ready.fault_time_s == 25.0


def test_prefault_resets_when_the_band_is_left():
    gate = PrefaultGate()
    gate.update(0.0, 250.0, 12.0)
    left = gate.update(5.0, 100.0, 12.0)
    assert left.reason == "waiting_for_band"
    gate.update(6.0, 250.0, 12.0)
    ready = gate.update(16.0, 250.0, 12.0)
    assert ready.fault_time_s == 31.0


def test_prefault_glide_allows_normal_altitude_loss():
    gate = PrefaultGate(
        hold_s=10.0,
        fault_delay_s=0.0,
        check_altitude=False,
    )
    gate.update(0.0, 500.0, 12.0)
    gate.update(5.0, 490.0, 12.0)
    ready = gate.update(10.0, 475.0, 12.0)
    assert ready.fault_time_s == 10.0


def test_glide_starts_inside_480_520_and_stays_latched():
    trigger = GlideTrigger()
    assert trigger.update(0.0, 479.9) == "waiting"
    assert trigger.update(5.0, 499.9) == "waiting"
    assert trigger.update(10.0, 500.0) == "gliding"
    assert trigger.update(20.0, 300.0) == "gliding"
    assert trigger.started_at_s == 10.0


def test_glide_rejects_the_edges_outside_the_window():
    trigger = GlideTrigger()
    assert trigger.update(0.0, 520.1) == "waiting"
    assert trigger.started_at_s is None


def test_glide_timeout_before_500_m():
    trigger = GlideTrigger(watch_limit_s=600.0)
    trigger.update(0.0, 100.0)
    assert trigger.update(601.0, 100.0) == "altitude_not_reached"


def test_waypoints_plan_has_takeoff_survey_and_landing():
    items = load_mission_items(mission_altitude_m=500.0)
    commands = [item.command for item in items]
    assert MAV_CMD_NAV_TAKEOFF in commands
    takeoff_at = commands.index(MAV_CMD_NAV_TAKEOFF)
    assert commands[takeoff_at + 1] == MAV_CMD_DO_CHANGE_SPEED
    assert items[takeoff_at + 1].param2 == 15.0
    waypoints = [item for item in items if item.command == MAV_CMD_NAV_WAYPOINT]
    assert len(waypoints) == 16
    assert all(item.z == 500.0 for item in waypoints)
    assert items[takeoff_at].z == 500.0
    assert commands[-1] == MAV_CMD_NAV_LAND
    assert [item.seq for item in items] == list(range(len(items)))


def test_offboard_glide_turns_toward_the_next_waypoint():
    guide = PathGuide([(5, 47.398, 8.548)], start_seq=5)
    yaw_deg, roll_deg, seq, distance_m = guide.update(47.398, 8.546, 0.0)
    assert seq == 5
    assert distance_m > 50.0
    assert yaw_deg == bearing_deg(47.398, 8.546, 47.398, 8.548)
    assert roll_deg > 0.0

    close = PathGuide([(5, 47.398, 8.546164)], start_seq=5, acceptance_m=50.0)
    yaw_deg, roll_deg, seq, distance_m = close.update(47.398, 8.546164, 90.0)
    assert seq == -1
    assert roll_deg == 0.0
    assert distance_m == 0.0


def test_plan_waypoints_become_local_ned():
    north_m, east_m, down_m = to_ned(47.399, 8.546164, 500.0, 47.398, 8.546164)
    assert north_m > 100.0
    assert abs(east_m) < 5.0
    assert down_m == -500.0
    mission = NedMission([(1, 0.0, 0.0, -40.0), (2, 200.0, 0.0, -500.0)])
    north, east, down, seq, distance = mission.update(0.0, 0.0)
    assert seq == 2
    assert north == 200.0
    assert down == -500.0
    assert distance == 200.0

    survey = NedMission(
        [
            (3, 672.0, -267.0, -500.0),
            (5, 662.0, -267.0, -500.0),
            (7, 50.0, -267.0, -500.0),
        ]
    )
    north, east, down, seq, distance = survey.update(500.0, -267.0)
    assert seq == 3
    assert north == 672.0
    assert survey.update(480.0, -267.0)[3] == 3
    assert survey.update(590.0, -267.0)[3] == 7
    assert survey.update(400.0, -267.0) == (50.0, -267.0, -500.0, 7, 350.0)
    velocity_n, velocity_e, velocity_d = survey.path_velocity(15.0, 400.0, -267.0)
    assert velocity_n < 0.0
    assert abs(velocity_e) < 1.0
    assert velocity_d == 0.0
    assert climb_down_m(-500.0, 40.0) == -55.0
    assert climb_down_m(-500.0, 490.0) == -500.0


def test_orbit_carrot_stays_on_circle_and_turns_clockwise():
    center_lat, center_lon = 47.3987, 8.5462
    carrot_lat, carrot_lon, course_deg = orbit_carrot(center_lat, center_lon, 47.4167, 8.5462)
    assert abs(horizontal_m(center_lat, center_lon, carrot_lat, carrot_lon) - 120.0) < 1.0
    assert 90.0 < course_deg < 180.0
    assert carrot_lon > center_lon


def test_short_turn_leg_points_at_waypoint_not_away():
    mission = GlobalMission(
        [
            (3, 47.404025, 8.545812, 500.0),
            (5, 47.403935, 8.545812, 500.0),
            (7, 47.399013, 8.545812, 500.0),
        ]
    )
    mission.index = 1
    velocity_n, _velocity_e, _ = mission.path_velocity(15.0, 47.4012, 8.545812)
    assert velocity_n > 14.0
    mission.index = 2
    velocity_n, velocity_e, _ = mission.path_velocity(15.0, 47.4030, 8.54590)
    assert velocity_n < -14.9 and abs(velocity_e) < 0.1


def test_global_mission_does_not_advance_past_penultimate():
    mission = GlobalMission(
        [
            (22, 47.404, 8.548, 500.0),
            (26, 47.401, 8.551, 10.0),
            (27, 47.398, 8.546, 0.0),
        ],
        capture_m=75.0,
        lead_m=90.0,
    )
    mission.index = 0
    _lat, _lon, alt_m, seq, _ = mission.update(47.404, 8.548, stop_at_seq=26)
    assert seq == 26
    assert alt_m == 10.0
    _lat, _lon, alt_m, seq, _ = mission.update(47.401, 8.551, stop_at_seq=26)
    assert seq == 26
    assert mission.points[mission.index][0] == 26


def test_skip_passed_advances_takeoff_wp_already_behind():
    mission = GlobalMission(
        [
            (1, 47.3987, 8.5462, 500.0),
            (3, 47.4040, 8.5458, 500.0),
            (7, 47.3990, 8.5458, 500.0),
        ],
        capture_m=75.0,
        lead_m=90.0,
    )
    mission.skip_passed(47.4045, 8.5458)
    assert mission.points[mission.index][0] in (3, 7)


def test_global_mission_capture_only_does_not_fly_by_early():
    mission = GlobalMission(
        [
            (3, 47.404, 8.543, 500.0),
            (7, 47.398, 8.543, 500.0),
        ],
        capture_only=True,
        capture_m=75.0,
        lead_m=90.0,
    )
    _lat, _lon, _alt, seq, _ = mission.update(47.401, 8.543)
    assert seq == 3
    mission.index = 0
    mission.index = 0
    _lat, _lon, _alt, seq, _dist = mission.update(47.404, 8.543)
    assert mission.index == 1
    assert seq == 7


def test_global_position_points_north_until_the_corner():
    mission = GlobalMission(
        [
            (3, 47.404, 8.543, 500.0),
            (7, 47.398, 8.543, 500.0),
        ]
    )
    lat, lon, alt_m, seq, _distance = mission.update(47.400, 8.543)
    assert seq == 3
    assert lat == 47.404
    assert lon == 8.543
    assert alt_m == 500.0
    velocity_n, velocity_e, velocity_d = mission.path_velocity(15.0, 47.400, 8.543)
    assert velocity_n > 0.0
    assert abs(velocity_e) < 1.0
    assert velocity_d == 0.0
    assert climb_alt_m(500.0, 40.0) == 55.0
    assert climb_alt_m(500.0, 495.0) == 500.0


def test_prefault_timeout():
    gate = PrefaultGate(watch_limit_s=180.0)
    gate.update(0.0, 50.0, 20.0)
    decision = gate.update(181.0, 50.0, 20.0)
    assert decision.reason == "prefault_state_not_reached"


def test_penultimate_mission_seq_from_plan_export():
    plan = Path("/home/radhouene/Documents/results_vf/waypoints.plan")
    items = load_mission_items(plan, mission_altitude_m=500.0)
    import csv
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mission_uploaded.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "seq", "frame", "command", "current", "autocontinue",
                    "param1", "param2", "param3", "param4", "x", "y", "z",
                ]
            )
            for item in items:
                writer.writerow(
                    [
                        item.seq, item.frame, item.command, item.current,
                        item.autocontinue, item.param1, item.param2, item.param3,
                        item.param4, item.x, item.y, item.z,
                    ]
                )
        penultimate = penultimate_mission_seq(path)
        assert penultimate == int(items[-2].seq)
        assert not mission_seq_reached(-1, penultimate)
        assert not mission_seq_reached(penultimate - 1, penultimate)
        assert mission_seq_reached(penultimate, penultimate)
        geo_seq, _, _ = penultimate_geo_waypoint(path)
        assert geo_seq == int(items[-2].seq)
        survey_seq, _, _ = last_survey_waypoint(path)
        assert survey_seq == int([it for it in items if it.command == MAV_CMD_NAV_WAYPOINT][-1].seq)


def test_sitl_stop_events():
    from pathlib import Path
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "companion_events.csv"
        assert not companion_events_request_sitl_stop(path)
        path.write_text("t,event,detail\n1.0,pilot_start,x\n", encoding="utf-8")
        assert not companion_events_request_sitl_stop(path)
        path.write_text("t,event,detail\n1.0,mission_last_waypoint_reached,seq=10\n", encoding="utf-8")
        assert companion_events_request_sitl_stop(path)


def test_glide_admission_requires_fresh_status():
    from common.soaring_admission import glide_admission_from_status

    bad = glide_admission_from_status(
        fmu_soaring_phase=1,
        soaring_mode_effective=1,
        soaring_exit_cause=0,
        status_age_s=None,
    )
    assert not bad.ok
    stale = glide_admission_from_status(
        fmu_soaring_phase=1,
        soaring_mode_effective=1,
        soaring_exit_cause=0,
        status_age_s=3.0,
    )
    assert not stale.ok


def test_glide_admission_rejects_latch_and_wrong_phase():
    from common.soaring_admission import glide_admission_from_status

    latched = glide_admission_from_status(
        fmu_soaring_phase=1,
        soaring_mode_effective=1,
        soaring_exit_cause=1,
        status_age_s=0.2,
    )
    assert not latched.ok
    cruise = glide_admission_from_status(
        fmu_soaring_phase=0,
        soaring_mode_effective=1,
        soaring_exit_cause=0,
        status_age_s=0.2,
    )
    assert not cruise.ok
    ok = glide_admission_from_status(
        fmu_soaring_phase=1,
        soaring_mode_effective=1,
        soaring_exit_cause=0,
        status_age_s=0.2,
    )
    assert ok.ok


def _dense_prefault_times(t_fault: int, n: int = 10):
    import numpy as np

    return np.linspace(t_fault - 4_800_000, t_fault - 100_000, n, dtype=np.int64)


def test_extract_prefault_hysoar_and_offboard():
    import numpy as np
    from common.extract_ulog import _prefault_hysoar_ok, _prefault_offboard_ok

    t0 = 1_000_000_000
    ts = _dense_prefault_times(t0)
    ones = np.ones(len(ts), dtype=np.int64)
    zeros = np.zeros(len(ts), dtype=np.int64)
    status = {
        "timestamp": ts,
        "fmu_soaring_phase": ones.copy(),
        "soaring_exit_cause": zeros.copy(),
        "soaring_mode_effective": ones.copy(),
    }
    ok, detail = _prefault_hysoar_ok(status, t0)
    assert ok, detail

    sparse = {
        "timestamp": np.array([t0 - 4_000_000], dtype=np.int64),
        "fmu_soaring_phase": np.array([1]),
        "soaring_exit_cause": np.array([0]),
        "soaring_mode_effective": np.array([1]),
    }
    ok, detail = _prefault_hysoar_ok(sparse, t0)
    assert not ok and "prefault_coverage" in detail

    status["fmu_soaring_phase"] = ones.copy()
    status["fmu_soaring_phase"][len(ts) // 2] = 0
    ok, _ = _prefault_hysoar_ok(status, t0)
    assert not ok

    nav_t = _dense_prefault_times(t0)
    ok, detail = _prefault_offboard_ok(np.full(len(nav_t), 14), nav_t, t0)
    assert ok, detail
    bad_nav = np.full(len(nav_t), 14)
    bad_nav[-1] = 4
    ok, _ = _prefault_offboard_ok(bad_nav, nav_t, t0)
    assert not ok


def test_extract_series_coverage_rejects_gaps_and_stale_end():
    import numpy as np
    from common.extract_ulog import PREFAULT_CHECK_US, PREFAULT_MAX_AGE_US, PREFAULT_MAX_GAP_US, PREFAULT_MIN_SAMPLES, _series_coverage

    t1 = 10_000_000
    t0 = t1 - PREFAULT_CHECK_US
    dense = np.linspace(t0 + 100_000, t1 - 100_000, 8, dtype=np.int64)
    ok, _ = _series_coverage(
        dense, t0, t1, max_gap_us=PREFAULT_MAX_GAP_US, max_age_at_end_us=PREFAULT_MAX_AGE_US, min_samples=PREFAULT_MIN_SAMPLES
    )
    assert ok

    gappy = np.array([t0 + 100_000, t0 + 2_200_000, t1 - 100_000], dtype=np.int64)
    ok, detail = _series_coverage(
        gappy, t0, t1, max_gap_us=PREFAULT_MAX_GAP_US, max_age_at_end_us=PREFAULT_MAX_AGE_US, min_samples=PREFAULT_MIN_SAMPLES
    )
    assert not ok and "max_gap" in detail

    stale = np.linspace(t0 + 100_000, t1 - 2_500_000, 6, dtype=np.int64)
    ok, detail = _series_coverage(
        stale, t0, t1, max_gap_us=PREFAULT_MAX_GAP_US, max_age_at_end_us=PREFAULT_MAX_AGE_US, min_samples=PREFAULT_MIN_SAMPLES
    )
    assert not ok and "stale_last_sample" in detail


def test_extract_thrust_hold_rejects_sample_gaps():
    import numpy as np
    from common.extract_ulog import THRUST_HOLD_US, _held_start

    t0 = 0
    ts = np.array([t0, t0 + 2_000_000], dtype=np.int64)
    vals = np.array([0.3, 0.3])
    assert _held_start(ts, vals, t0, t0 + 5_000_000) is None

    step = 100_000
    n = THRUST_HOLD_US // step + 2
    dense_t = np.arange(n, dtype=np.int64) * step
    dense_v = np.full(n, 0.4)
    assert _held_start(dense_t, dense_v, 0, int(dense_t[-1])) is not None


def test_extract_fault_silence_matching_and_f2_cycles():
    import numpy as np
    from common.extract_ulog import _silence_intervals, _verify_fault_in_ulog

    events = [
        (1_000_000, "silent", ""),
        (31_000_000, "restored", ""),
        (91_000_000, "fault_pattern_end", ""),
    ]
    pub = np.concatenate(
        [
            np.arange(0, 1_000_000, 100_000, dtype=np.int64),
            np.arange(31_000_000, 40_000_000, 100_000, dtype=np.int64),
        ]
    )
    ok, detail, actual, requested, durs = _verify_fault_in_ulog("offboard", "F1", events, pub)
    assert ok, detail
    assert actual is not None
    assert len(requested) == 1
    assert len(durs) == 1 and durs[0] >= 29.0

    short_pub = np.concatenate(
        [
            np.arange(0, 1_000_000, 100_000, dtype=np.int64),
            np.arange(3_000_000, 40_000_000, 100_000, dtype=np.int64),
        ]
    )
    ok, detail, *_ = _verify_fault_in_ulog("offboard", "F1", events, short_pub)
    assert not ok, detail

    ok, detail, *_ = _verify_fault_in_ulog(
        "offboard", "F1", events, np.arange(0, 40_000_000, 100_000, dtype=np.int64)
    )
    assert not ok

    f2_events = []
    f2_chunks = []
    short_chunks = []
    for i in range(6):
        start = 1_000_000 + i * 5_500_000
        f2_events.append((start, "silent", ""))
        f2_events.append((start + 2_500_000, "restored", ""))
        f2_chunks.append(np.arange(start - 200_000, start, 100_000, dtype=np.int64))
        f2_chunks.append(np.arange(start + 2_500_000, start + 5_000_000, 100_000, dtype=np.int64))
        short_chunks.append(np.arange(start - 200_000, start, 100_000, dtype=np.int64))
        short_chunks.append(np.arange(start + 1_600_000, start + 5_000_000, 100_000, dtype=np.int64))
    intervals = _silence_intervals(f2_events, "F2")
    assert len(intervals) == 6
    f2_pub = np.concatenate(f2_chunks)
    ok, detail, _, _, durs = _verify_fault_in_ulog("hysoar", "F2", f2_events, f2_pub)
    assert ok, detail
    assert len(durs) == 6
    assert all(d >= 2.0 for d in durs), durs
    assert "durations_s=" in detail

    ok, detail, *_ = _verify_fault_in_ulog(
        "hysoar", "F2", f2_events, np.concatenate(short_chunks)
    )
    assert not ok, detail
    assert "need_protection_us=2000000" in detail

    ok, detail, *_ = _verify_fault_in_ulog("hysoar", "F2", f2_events[:2], f2_pub)
    assert not ok and "f2_cycle_count" in detail


def test_extract_f3_accepts_terminal_silence_without_resume():
    import numpy as np
    from common.extract_ulog import _verify_fault_in_ulog

    killed = 10_000_000
    events = [(killed, "killed", "")]
    pub = np.arange(0, killed, 100_000, dtype=np.int64)
    log_end = killed + 60_000_000
    ok, detail, actual, _, durs = _verify_fault_in_ulog(
        "offboard", "F3", events, pub, log_end_us=log_end
    )
    assert ok, detail
    assert actual is not None
    assert durs and durs[0] >= 60.0

    resumed = np.concatenate(
        [
            np.arange(0, killed, 100_000, dtype=np.int64),
            np.arange(12_000_000, 70_000_000, 100_000, dtype=np.int64),
        ]
    )
    ok, detail, *_ = _verify_fault_in_ulog(
        "offboard", "F3", events, resumed, log_end_us=70_000_000
    )
    assert not ok and "publications_after_kill" in detail, detail

    ok, detail, *_ = _verify_fault_in_ulog(
        "offboard", "F3", events, pub, log_end_us=None
    )
    assert not ok, detail


def test_path_objective_excludes_abandon():
    from common.extract_ulog import ABANDON_EVENTS, PATH_REACHED_EVENTS

    assert "offboard_mission_abandoned" in ABANDON_EVENTS
    assert "offboard_mission_abandoned" not in PATH_REACHED_EVENTS
    assert "mission_last_waypoint_reached" in PATH_REACHED_EVENTS


def test_offboard_ready_requires_mode_and_fresh_telemetry():
    import time
    from common.offboard_flight import TELEMETRY_MAX_AGE_S, _offboard_ready

    now = time.monotonic()
    latest = {
        "flight_mode": "OFFBOARD",
        "position": object(),
        "metrics": object(),
        "position_recv_mono": now,
        "metrics_recv_mono": now,
        "flight_mode_recv_mono": now,
    }
    ok, detail = _offboard_ready(latest)
    assert ok, detail

    latest["flight_mode"] = "HOLD"
    ok, detail = _offboard_ready(latest)
    assert not ok and "mode=" in detail

    latest["flight_mode"] = "OFFBOARD"
    latest["position_recv_mono"] = now - TELEMETRY_MAX_AGE_S - 1.0
    ok, detail = _offboard_ready(latest)
    assert not ok and "stale_position" in detail


if __name__ == "__main__":
    import sys

    tests = [(name, obj) for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            failed.append((name, exc))
            print(f"FAIL {name}: {exc}")
    if failed:
        print(f"{len(failed)}/{len(tests)} failed")
        sys.exit(1)
    print(f"ok {len(tests)} tests")
