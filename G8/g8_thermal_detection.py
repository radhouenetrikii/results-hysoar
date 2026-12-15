#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import tempfile
import threading
import types
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

NODE = Path("/home/radhouene/autosoaring_app/src/autosoaring_pkg/autosoaring_pkg/thermal_detection_node.py")
G5 = Path("/home/radhouene/Documents/results_vf/G5")
PLAN = Path("/home/radhouene/Documents/results_vf/waypoints1.plan")
MISSION_ALT_M = 350.0
STOP_AT_SEQ = 66
LOITER_RADIUS_M = 40.0
THERMAL_BANK_DEG = 35.0
THERMAL_AIRSPEED_M_S = 16.0
NAV_LOITER_RAD_M = 40.0

sys.path.insert(0, str(NODE.parent))
sys.path.insert(0, str(G5))


def _stub_matplotlib() -> None:
    mpl = types.ModuleType("matplotlib")
    mpl.use = lambda *a, **k: None
    pyplot = types.ModuleType("matplotlib.pyplot")

    def _noop(*_a, **_k):
        return None

    class _Fig:
        def savefig(self, *_a, **_k):
            return None

    pyplot.figure = lambda *a, **k: _Fig()
    for name in (
        "subplot",
        "plot",
        "title",
        "xlabel",
        "ylabel",
        "legend",
        "grid",
        "tight_layout",
        "show",
        "savefig",
        "close",
    ):
        setattr(pyplot, name, _noop)
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = pyplot


def _patch_publish(mod) -> None:
    from px4_msgs.msg import AutosoaringControl

    SOARING_OFF = 0
    SOARING_GLIDE_FIXED = 1
    SOARING_THERMAL_LOITER = 3

    def _make_publish(loiter_r: float, bank_deg: float, eas_mps: float):
        def publish_soaring_cmd(
            glide: bool,
            thermal: bool,
            loiter_radius: float = 0.0,
            loiter_lat: float = 0.0,
            loiter_lon: float = 0.0,
        ):
            soaring_pub = mod.soaring_pub
            ros_node = mod.ros_node
            if soaring_pub is None or ros_node is None:
                return
            msg = AutosoaringControl()
            msg.timestamp = ros_node.get_clock().now().nanoseconds // 1000
            if thermal:
                msg.soaring_mode = SOARING_THERMAL_LOITER
                msg.loiter_radius_m = float(loiter_r)
                msg.loiter_lat = float(loiter_lat)
                msg.loiter_lon = float(loiter_lon)
                msg.airspeed_cmd = float(eas_mps)
                msg.bank_angle_cmd = float(bank_deg)
                msg.loiter_clockwise = True
                msg.soaring_phase = 4
            elif glide:
                msg.soaring_mode = SOARING_GLIDE_FIXED
                msg.loiter_radius_m = 0.0
                msg.loiter_lat = 0.0
                msg.loiter_lon = 0.0
                msg.airspeed_cmd = float(eas_mps)
                msg.bank_angle_cmd = float("nan")
                msg.loiter_clockwise = True
                msg.soaring_phase = 1
            else:
                msg.soaring_mode = SOARING_OFF
                msg.loiter_radius_m = 0.0
                msg.loiter_lat = 0.0
                msg.loiter_lon = 0.0
                msg.airspeed_cmd = float("nan")
                msg.bank_angle_cmd = float("nan")
                msg.loiter_clockwise = True
                msg.soaring_phase = 0
            soaring_pub.publish(msg)

        return publish_soaring_cmd

    mod._g8_make_publish = _make_publish


def _patch_thermal_entry(mod, loiter_r: float) -> None:
    orig = mod.start_thermal_exploitation

    async def start_thermal_exploitation(drone, lat, lon, alt, node):
        global_ns = mod
        thermal_key = f"{lat:.3f},{lon:.3f}"
        if thermal_key in global_ns.exploited_thermals:
            node.get_logger().info(f" SKIPPING THERMAL - Already exploited near {thermal_key}")
            return False

        if global_ns.glide_mode_active or global_ns.altitude_monitor_active:
            node.get_logger().info(" RESETTING GLIDE MODE: New thermal detected during glide")
            global_ns.glide_mode_active = False
            global_ns.altitude_monitor_active = False
            global_ns.glide_start_altitude = None
            global_ns.glide_start_time = None

        node.get_logger().info(
            f" STARTING THERMAL EXPLOITATION (HySoar, no pause) at "
            f"core lat={lat:.6f}, lon={lon:.6f}, alt={alt:.1f}m r={loiter_r:.0f}m"
        )
        global_ns.exploited_thermals.add(thermal_key)
        global_ns.exploiting_thermal = True
        global_ns.thermal_center_lat = lat
        global_ns.thermal_center_lon = lon
        global_ns.thermal_center_alt = alt
        global_ns.orbit_altitude = alt

        try:
            global_ns.publish_soaring_cmd(glide=False, thermal=False)
            await asyncio.sleep(0.3)
            global_ns.publish_soaring_cmd(
                glide=False,
                thermal=True,
                loiter_radius=loiter_r,
                loiter_lat=lat,
                loiter_lon=lon,
            )
            node.get_logger().info(
                f"    uORB: THERMAL_LOITER lat={lat:.5f} lon={lon:.5f} r={loiter_r:.0f}m "
                f"(no pause_mission — avoids Powered HOLD @ NAV_LOITER_RAD)"
            )
        except Exception as e:
            node.get_logger().warn(f"    Could not publish thermal soaring: {e}")

        global_ns.start_thermal_centering(lat, lon, node)
        return True

    mod._g8_orig_start_thermal_exploitation = orig
    mod.start_thermal_exploitation = start_thermal_exploitation


def main() -> None:
    _stub_matplotlib()
    from common.mission_index import (
        penultimate_geo_waypoint,
        penultimate_mission_end_detail,
        penultimate_mission_seq,
        write_mission_uploaded_csv,
    )
    from common.qgc_plan import load_mission_items

    spec = importlib.util.spec_from_file_location("thermal_detection_node_g8", NODE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {NODE}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _patch_publish(mod)

    async def run_wrapper():
        import rclpy
        import yaml
        from example_interfaces.srv import Trigger
        from mavsdk import System
        from px4_msgs.msg import AutosoaringControl
        from std_msgs.msg import Float32, Float32MultiArray, String

        frozen = Path(__file__).resolve().parent / "g8_frozen.yaml"
        loiter_r = LOITER_RADIUS_M
        bank_deg = THERMAL_BANK_DEG
        eas_mps = THERMAL_AIRSPEED_M_S
        if frozen.is_file():
            try:
                cfg = yaml.safe_load(frozen.read_text())
                loiter_r = float(cfg["mission"].get("loiter_radius_m", loiter_r))
                bank_deg = float(cfg["mission"].get("thermal_bank_deg", bank_deg))
                eas_mps = float(cfg["mission"].get("thermal_airspeed_m_s", eas_mps))
            except Exception:
                pass

        mod.publish_soaring_cmd = mod._g8_make_publish(loiter_r, bank_deg, eas_mps)
        _patch_thermal_entry(mod, loiter_r)
        if hasattr(mod, "orbit_radius"):
            mod.orbit_radius = float(loiter_r)
        if hasattr(mod, "circle_radius"):
            mod.circle_radius = float(loiter_r)
        print(
            f"-- G8 loiter_radius_m={loiter_r} bank={bank_deg} eas={eas_mps} "
            f"(no pause_mission on thermal)",
            flush=True,
        )

        raw_items = load_mission_items(PLAN, mission_altitude_m=MISSION_ALT_M)
        mission_csv = Path(tempfile.gettempdir()) / "g8_mission_uploaded.csv"
        write_mission_uploaded_csv(raw_items, mission_csv)
        stop_seq = penultimate_mission_seq(mission_csv)
        stop_geo = penultimate_geo_waypoint(mission_csv)
        if stop_seq != STOP_AT_SEQ:
            print(
                f"WARNING: penultimate seq {stop_seq} != frozen {STOP_AT_SEQ}; using {stop_seq}",
                flush=True,
            )

        rclpy.init()
        mod.ros_node = rclpy.create_node("thermal_detection_node")
        mod.alt_pub = mod.ros_node.create_publisher(Float32, "/uav/altitude", 10)
        mod.airspeed_pub = mod.ros_node.create_publisher(Float32, "/uav/airspeed", 10)
        mod.throttle_pub = mod.ros_node.create_publisher(Float32, "/uav/throttle", 10)
        mod.detection_pub = mod.ros_node.create_publisher(String, "/thermal_detected", 10)
        mod.pos_pub = mod.ros_node.create_publisher(Float32MultiArray, "/uav/position", 10)
        mod.soaring_pub = mod.ros_node.create_publisher(
            AutosoaringControl, "/fmu/in/autosoaring_control", 10
        )

        def _soaring_watchdog():
            mod.publish_soaring_cmd(
                glide=mod.glide_mode_active and not mod.exploiting_thermal,
                thermal=mod.exploiting_thermal,
                loiter_radius=loiter_r if mod.exploiting_thermal else 0.0,
                loiter_lat=mod.thermal_center_lat
                if (mod.exploiting_thermal and mod.thermal_center_lat is not None)
                else 0.0,
                loiter_lon=mod.thermal_center_lon
                if (mod.exploiting_thermal and mod.thermal_center_lon is not None)
                else 0.0,
            )

        mod.ros_node.create_timer(0.5, _soaring_watchdog)
        mod.battery_service = mod.ros_node.create_service(
            Trigger,
            "/start_battery_system",
            lambda request, response: Trigger.Response(success=True),
        )
        threading.Thread(target=mod.ros_spin_thread, args=(mod.ros_node,), daemon=True).start()

        drone = System()
        await drone.connect(system_address="udp://:14540")
        mod.ros_node.get_logger().info("-- Connecting...")
        async for state in drone.core.connection_state():
            if state.is_connected:
                mod.ros_node.get_logger().info("-- Connected")
                break
        async for health in drone.telemetry.health():
            if health.is_global_position_ok and health.is_home_position_ok:
                mod.ros_node.get_logger().info("-- Position OK")
                break

        try:
            await drone.param.set_param_float("NAV_LOITER_RAD", float(NAV_LOITER_RAD_M))
            print(f"-- set NAV_LOITER_RAD={NAV_LOITER_RAD_M}", flush=True)
        except Exception as exc:
            print(f"-- NAV_LOITER_RAD set failed: {exc}", flush=True)

        asyncio.create_task(mod.pos_reader(drone.telemetry.position()))
        asyncio.create_task(mod.vel_reader(drone.telemetry.velocity_ned()))
        asyncio.create_task(mod.met_reader(drone.telemetry.fixedwing_metrics()))

        try:
            mod.original_mission = await drone.mission.download_mission()
        except Exception:
            mod.original_mission = None

        mod.ros_node.get_logger().info(
            f"Uploading G8 mission {PLAN} (stop at penultimate seq {stop_seq})..."
        )
        await drone.mission_raw.clear_mission()
        await drone.mission_raw.upload_mission(raw_items)
        await drone.mission.set_return_to_launch_after_mission(False)
        await drone.mission_raw.set_current_mission_item(0)
        print(f"-- G8 mission_raw uploaded {len(raw_items)} items; stop_seq={stop_seq}", flush=True)

        mod.load_mission_waypoints(str(PLAN))
        mod.ros_node.get_logger().info(
            f"Loaded {len(mod.mission_waypoints)} waypoints for altitude monitoring"
        )

        box = {"seq": None, "lat": None, "lon": None, "armed_cruise": False}

        async def track_mission():
            async for prog in drone.mission_raw.mission_progress():
                box["seq"] = int(prog.current)
                if box["seq"] is not None and 3 <= box["seq"] < stop_seq:
                    box["armed_cruise"] = True
                mod.ros_node.get_logger().info(
                    f"Mission raw progress: {prog.current}/{prog.total}"
                )

        async def track_pos():
            async for pos in drone.telemetry.position():
                box["lat"] = float(pos.latitude_deg)
                box["lon"] = float(pos.longitude_deg)
                mod.latest_pos = pos

        async def anti_powered_hold():
            while True:
                try:
                    async for fm in drone.telemetry.flight_mode():
                        mode = str(fm)
                        if "HOLD" in mode and mod.exploiting_thermal:
                            mod.ros_node.get_logger().warn(
                                "HOLD while thermalling — resuming mission; republish THERMAL_LOITER"
                            )
                            try:
                                await drone.mission.start_mission()
                            except Exception:
                                pass
                            if mod.thermal_center_lat is not None:
                                mod.publish_soaring_cmd(
                                    False,
                                    True,
                                    loiter_r,
                                    mod.thermal_center_lat,
                                    mod.thermal_center_lon,
                                )
                        break
                except Exception:
                    pass
                await asyncio.sleep(2.0)

        asyncio.create_task(track_mission())
        asyncio.create_task(track_pos())
        asyncio.create_task(anti_powered_hold())

        mod.ros_node.get_logger().info("Arming...")
        await drone.action.arm()
        await asyncio.sleep(2)
        mod.ros_node.get_logger().info("Starting mission (fixed-wing runway takeoff)...")
        await drone.mission.start_mission()

        mod.ros_node.get_logger().info("Waiting for airborne (alt > 10m)...")
        while not mod.latest_pos or mod.latest_pos.relative_altitude_m < 10:
            await asyncio.sleep(0.5)
        mod.ros_node.get_logger().info(
            f"Airborne at {mod.latest_pos.relative_altitude_m:.1f}m"
        )

        task_det = asyncio.create_task(
            mod.detect_thermal(
                drone,
                mod.alt_pub,
                mod.airspeed_pub,
                mod.throttle_pub,
                mod.detection_pub,
                mod.pos_pub,
                mod.ros_node,
            )
        )
        task_monitor = asyncio.create_task(
            mod.monitor_thermal_exploitation_loop(drone, mod.ros_node)
        )

        detail = None
        while True:
            if box["armed_cruise"]:
                detail = penultimate_mission_end_detail(
                    -1 if box["seq"] is None else int(box["seq"]),
                    box["lat"],
                    box["lon"],
                    stop_seq,
                    stop_geo,
                )
                if detail is not None:
                    break
            await asyncio.sleep(0.2)

        mod.ros_node.get_logger().info(f"Penultimate reached: {detail}")
        print(f"PENULTIMATE {detail}", flush=True)
        try:
            mod.publish_soaring_cmd(False, False)
        except Exception:
            pass
        try:
            await drone.mission.pause_mission()
        except Exception:
            pass
        await asyncio.sleep(2.0)

        task_det.cancel()
        task_monitor.cancel()
        await asyncio.sleep(0.5)
        print("Finished at penultimate (no landing).", flush=True)
        try:
            mod.save_log()
            mod.plot_telemetry_data()
        except Exception as exc:
            print(f"save/plot skipped: {exc}", flush=True)
        try:
            mod.ros_node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

    asyncio.run(run_wrapper())


if __name__ == "__main__":
    main()
