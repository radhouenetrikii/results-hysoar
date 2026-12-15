#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
import threading
import time
from pathlib import Path

import yaml

try:
    import gz.transport13 as gz
    import thermal_msg_pb2
    from gz.msgs10.clock_pb2 import Clock
except Exception as exc:
    raise SystemExit(f"Gazebo transport unavailable: {exc}") from exc

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class G8ThermalGenerator(Node):
    def __init__(self, config_file: str):
        super().__init__("g8_thermal_generator")
        with open(config_file, "r") as f:
            cfg = yaml.safe_load(f)
        self.seed = int(cfg.get("seed", 0))
        self.period_s = float(cfg.get("republish_period_s", 2.0))
        self.get_logger().info(f"G8 thermal generator seed={self.seed} period={self.period_s}s")
        pre = cfg.get("precomputed_thermals_csv")
        if not pre or not Path(pre).is_file():
            raise FileNotFoundError(f"precomputed_thermals_csv missing: {pre}")
        self.thermals = self._load_csv(Path(pre))
        self._birth_locked = False
        self.get_logger().info(f"Loaded {len(self.thermals)} precomputed thermals from {pre}")

        self.ros_pub = self.create_publisher(Float32MultiArray, "/generated_thermals", 10)
        self._sim_t: float | None = None
        self._lock = threading.Lock()
        self._stop = False

        self._clock_node = gz.Node()
        if not self._clock_node.subscribe(Clock, "/world/default/clock", self._on_clock):
            self.get_logger().warning("could not subscribe to /world/default/clock")
        self._gz_node = gz.Node()
        self._gz_pub = self._gz_node.advertise("/world/default/thermal_updrafts", thermal_msg_pb2.ThermalGroup)
        time.sleep(1.0)

        deadline = time.time() + 30.0
        while self._sim_t is None and time.time() < deadline:
            time.sleep(0.1)
        if self._sim_t is None:
            self.get_logger().warning("no sim clock yet; publishing with birth_time=0")

        self._publish()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        while rclpy.ok() and not self._stop:
            rclpy.spin_once(self, timeout_sec=0.1)
            time.sleep(0.1)

    def _on_clock(self, msg) -> None:
        t = float(msg.sim.sec) + float(msg.sim.nsec) * 1e-9
        with self._lock:
            self._sim_t = t

    def _load_csv(self, path: Path):
        rows = []
        with path.open() as fh:
            for r in csv.DictReader(fh):
                rows.append(
                    {
                        "id": int(float(r["id"])),
                        "lat": float(r["lat"]),
                        "lon": float(r["lon"]),
                        "x": float(r["x"]),
                        "y": float(r["y"]),
                        "zi": float(r["zi"]),
                        "wi": float(r["wi"]),
                        "lifetime": float(r["lifetime"]),
                        "birth_rel": float(r.get("birth_rel") or 0.0),
                        "birth_time": 0.0,
                    }
                )
        return rows

    def _lock_birth(self, sim_t: float) -> None:
        if self._birth_locked:
            return
        for t in self.thermals:
            t["birth_time"] = float(sim_t) + t["birth_rel"]
        self._birth_locked = True
        with open("thermals_gt_timeline.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t0_sim", "id", "lat", "lon", "x", "y", "zi", "wi", "lifetime",
                        "birth_sim", "death_sim"])
            for t in self.thermals:
                w.writerow([f"{sim_t:.3f}", t["id"], t["lat"], t["lon"], t["x"], t["y"], t["zi"],
                            t["wi"], t["lifetime"], f"{t['birth_time']:.3f}",
                            f"{t['birth_time'] + t['lifetime']:.3f}"])
        self.get_logger().info(f"t0_sim={sim_t:.3f}; timeline written to thermals_gt_timeline.csv")

    def _publish(self) -> None:
        msg = thermal_msg_pb2.ThermalGroup()
        ros_msg = Float32MultiArray()
        with self._lock:
            sim_t = self._sim_t if self._sim_t is not None else 0.0
        self._lock_birth(sim_t)
        alive = [t for t in self.thermals
                 if t["birth_time"] <= sim_t < t["birth_time"] + t["lifetime"]]
        for t in alive:
            m = msg.thermals.add()
            m.id = t["id"]
            m.x = t["x"]
            m.y = t["y"]
            m.zi = t["zi"]
            m.wi = t["wi"]
            m.lifetime = t["lifetime"]
            m.birth_time = float(t["birth_time"])
            ros_msg.data.extend([float(t["id"]), float(t["lon"]), float(t["lat"])])
        self._gz_pub.publish(msg)
        self.ros_pub.publish(ros_msg)
        self.get_logger().info(
            f"Published {len(alive)} thermals ids={[t['id'] for t in alive]} "
            f"(seed={self.seed}, sim_t={sim_t:.1f})"
        )

    def _loop(self) -> None:
        while not self._stop and rclpy.ok():
            self._publish()
            time.sleep(self.period_s)

    def destroy_node(self):
        self._stop = True
        self._thread.join(timeout=3.0)
        super().destroy_node()


def main(args=None):
    if len(sys.argv) < 2:
        print("Usage: g8_thermal_generator.py path_to_thermal_config.yaml")
        return 2
    rclpy.init(args=args)
    node = None
    try:
        node = G8ThermalGenerator(sys.argv[1])
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
