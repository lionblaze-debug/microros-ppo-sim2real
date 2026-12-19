"""ROS2 real-sensor 40D adapter and frozen PPO inference; motion disabled by default."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from algorithm_v23.deployment.ros_observation_pipeline import DEFAULT_CONFIG, ROSObservationPipeline
from algorithm_v22.deployment.observation_adapter import normalized_twist


ROOT = Path(__file__).resolve().parents[2]


def run(args):
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CompressedImage, Imu, LaserScan
    from std_msgs.msg import Bool, Float32MultiArray, Int32, String
    from rclpy.qos import qos_profile_sensor_data

    class SensorFusionPolicyNode(Node):
        def __init__(self):
            super().__init__("micro_ros_ppo_v23_sensor_fusion")
            config = json.loads(Path(args.config).read_text(encoding="utf-8"))
            if config.get("hardware_lock_sha256") != args.hardware_lock_sha256:
                raise RuntimeError("deployment observation config hardware lock mismatch")
            self.pipeline = ROSObservationPipeline(args.config)
            self.actor = torch.jit.load(str(args.actor), map_location="cpu").eval()
            self.enable_motion = bool(args.enable_motion)
            self.emergency = True
            self.motion_calibrated = self._validate_calibration(args.calibration_file, args.hardware_lock_sha256)
            if self.enable_motion and not self.motion_calibrated:
                raise RuntimeError("motion requires an approved calibration manifest matching the locked hardware hash")
            self.linear_cap = float(args.supervised_linear_cap_mps)
            self.angular_cap = float(args.supervised_angular_cap_radps)
            if self.enable_motion and (self.linear_cap <= 0 or self.angular_cap <= 0):
                raise RuntimeError("motion limits must be positive measured values")
            self.timeouts = dict(scan=float(args.scan_timeout_s), odom=float(args.odom_timeout_s),
                imu=float(args.imu_timeout_s), camera=float(args.camera_timeout_s))
            self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
            self.obs_pub = self.create_publisher(Float32MultiArray, "/micro_ros_ppo/observation40", 10)
            self.status_pub = self.create_publisher(String, "/micro_ros_ppo/v23_status", 10)
            self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
            self.create_subscription(CompressedImage, "/espRos/esp32camera", self.on_camera, qos_profile_sensor_data)
            self.create_subscription(Odometry, "/odom_raw", self.on_odom, qos_profile_sensor_data)
            self.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
            self.create_subscription(Int32, "/servo_s1", lambda msg: self.pipeline.ingest_servo_command(0, msg.data), 10)
            self.create_subscription(Int32, "/servo_s2", lambda msg: self.pipeline.ingest_servo_command(1, msg.data), 10)
            self.create_subscription(Bool, "/micro_ros_ppo/emergency_stop", self.on_emergency, 10)
            self.create_timer(0.02, self.gimbal_tick)
            self.create_timer(0.05, self.control_tick)
            self.get_logger().warning("v2.3 sensor fusion/PPO node ready; physical motion is disabled by default")

        @staticmethod
        def _validate_calibration(path, expected_hash):
            if not path or not Path(path).is_file():
                return False
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            required = ("camera_intrinsics", "camera_gimbal_extrinsics", "laser_extrinsics",
                        "clock_offsets", "wheel_scale", "braking_response", "watchdog_tested",
                        "emergency_stop_tested")
            return bool(data.get("approved") is True and data.get("hardware_lock_sha256") == expected_hash
                        and all(data.get(key) for key in required))

        def _ros_now(self):
            return self.get_clock().now().nanoseconds

        def _ingest(self, label, callback, msg):
            try:
                callback(msg, self._ros_now())
            except Exception as exc:
                self.pipeline.sensor_errors[label] = str(exc)
                self.get_logger().warning(f"{label} input rejected: {exc}")

        def on_scan(self, msg): self._ingest("scan", self.pipeline.ingest_scan, msg)
        def on_camera(self, msg): self._ingest("camera", self.pipeline.ingest_compressed_camera, msg)
        def on_odom(self, msg): self._ingest("odom", self.pipeline.ingest_odometry, msg)
        def on_imu(self, msg): self._ingest("imu", self.pipeline.ingest_imu, msg)

        def on_emergency(self, msg):
            self.emergency = bool(msg.data)

        def gimbal_tick(self):
            self.pipeline.gimbal_tick()

        def control_tick(self):
            monotonic_now = time.monotonic()
            command = Twist()
            try:
                raw, diagnostics = self.pipeline.build_observation(monotonic_now)
                observation_msg = Float32MultiArray()
                observation_msg.data = raw.tolist()
                self.obs_pub.publish(observation_msg)
                tensor = torch.from_numpy(raw.copy()).reshape(1, 40)
                with torch.no_grad():
                    action = self.actor(tensor)[0].cpu().numpy()
                linear, angular = normalized_twist(action)
                ages = [diagnostics["scan_age_s"], diagnostics["odom_age_s"],
                        diagnostics["imu_age_s"], diagnostics["camera_stream_age_s"]]
                ready = all(age is not None and age <= self.timeouts[name]
                    for age, name in zip(ages, ("scan", "odom", "imu", "camera")))
                if self.enable_motion and self.motion_calibrated and ready and not self.emergency:
                    linear = float(np.clip(linear, -self.linear_cap, self.linear_cap))
                    angular = float(np.clip(angular, -self.angular_cap, self.angular_cap))
                    command.linear.x, command.angular.z = linear, angular
                else:
                    linear, angular = 0.0, 0.0
                self.pipeline.set_last_command(linear, angular)
                self.cmd_pub.publish(command)
                packet = dict(motion_enabled=self.enable_motion, command_published=[linear, angular],
                    emergency_stop=self.emergency, sensor_ready=ready, diagnostics=diagnostics)
                status = String(); status.data = json.dumps(packet, ensure_ascii=False, allow_nan=False)
                self.status_pub.publish(status)
            except Exception as exc:
                self.pipeline.set_last_command(0.0, 0.0)
                self.cmd_pub.publish(command)
                self.get_logger().error(f"40D observation/control tick failed; zero command published: {exc}")

    rclpy.init(args=args.ros_args)
    node = SensorFusionPolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.pipeline.set_last_command(0.0, 0.0)
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware-lock-sha256", default="a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959")
    parser.add_argument("--calibration-file", type=Path, default=ROOT / "algorithm_v23" / "deployment" / "real_calibration_pending.json")
    parser.add_argument("--enable-motion", action="store_true", default=False)
    parser.add_argument("--supervised-linear-cap-mps", type=float, default=0.0)
    parser.add_argument("--supervised-angular-cap-radps", type=float, default=0.0)
    parser.add_argument("--scan-timeout-s", type=float, default=0.25)
    parser.add_argument("--odom-timeout-s", type=float, default=0.15)
    parser.add_argument("--imu-timeout-s", type=float, default=0.15)
    parser.add_argument("--camera-timeout-s", type=float, default=0.22)
    args, ros_args = parser.parse_known_args()
    args.ros_args = ros_args
    run(args)


if __name__ == "__main__":
    main()

