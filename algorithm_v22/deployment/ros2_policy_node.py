"""ROS2 deployment boundary. Motion stays disabled unless explicitly calibrated and enabled."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from algorithm_v22.deployment.observation_adapter import validate_observation, normalized_twist


def run(args):
    # ROS imports stay lazy so the package can be inspected in the training environment.
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, Float32MultiArray

    class PolicyNode(Node):
        def __init__(self):
            super().__init__("sacurr_ppo_policy")
            self.motion_enabled = bool(args.enable_motion)
            self.calibrated = bool(args.hardware_calibrated)
            self.speed_cap = float(args.supervised_speed_cap_mps)
            self.angular_cap = float(args.supervised_angular_cap_radps)
            if self.motion_enabled and (not self.calibrated or self.speed_cap <= 0.0 or self.angular_cap <= 0.0):
                raise RuntimeError("Motion requires calibration plus positive measured linear and angular caps")
            self.obs_timeout = float(args.observation_timeout_s)
            self.sensor_timeout = float(args.sensor_timeout_s)
            self.actor = torch.jit.load(str(args.actor), map_location="cpu").eval()
            self.last_obs = self.last_scan = self.last_odom = None
            self.emergency = True
            self.obs_sub = self.create_subscription(Float32MultiArray,
                "/micro_ros_ppo/observation40", self.on_observation, 10)
            self.scan_sub = self.create_subscription(LaserScan, "/scan", self.on_scan, 10)
            self.odom_sub = self.create_subscription(Odometry, "/odom_raw", self.on_odom, 10)
            self.stop_sub = self.create_subscription(Bool, "/micro_ros_ppo/emergency_stop",
                self.on_emergency, 10)
            self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
            self.timer = self.create_timer(0.05, self.control_tick)
            self.get_logger().warning("PPO policy node started; command output remains stopped by default")

        def on_observation(self, msg):
            try:
                self.last_obs = (validate_observation(msg.data), time.monotonic())
            except ValueError as exc:
                self.get_logger().error(str(exc))
                self.last_obs = None

        def on_scan(self, msg):
            self.last_scan = time.monotonic()

        def on_odom(self, msg):
            self.last_odom = time.monotonic()

        def on_emergency(self, msg):
            self.emergency = bool(msg.data)

        def control_tick(self):
            cmd = Twist()
            now = time.monotonic()
            ready = (self.last_obs is not None and self.last_scan is not None and self.last_odom is not None
                and now - self.last_obs[1] <= self.obs_timeout
                and now - self.last_scan <= self.sensor_timeout
                and now - self.last_odom <= self.sensor_timeout
                and not self.emergency)
            if ready and self.motion_enabled and self.calibrated:
                with torch.no_grad():
                    action = self.actor(torch.from_numpy(self.last_obs[0]).reshape(1, 40))[0].numpy()
                linear, angular = normalized_twist(action)
                if abs(linear) > self.speed_cap:
                    linear = float(np.sign(linear) * self.speed_cap)
                if abs(angular) > self.angular_cap:
                    angular = float(np.sign(angular) * self.angular_cap)
                cmd.linear.x, cmd.angular.z = linear, angular
            self.cmd_pub.publish(cmd)

    rclpy.init(args=args.ros_args)
    node = PolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--enable-motion", action="store_true", default=False)
    parser.add_argument("--hardware-calibrated", action="store_true", default=False)
    parser.add_argument("--supervised-speed-cap-mps", type=float, default=0.0)
    parser.add_argument("--supervised-angular-cap-radps", type=float, default=0.0)
    parser.add_argument("--observation-timeout-s", type=float, default=0.15)
    parser.add_argument("--sensor-timeout-s", type=float, default=0.25)
    args, ros_args = parser.parse_known_args()
    args.ros_args = ros_args
    run(args)


if __name__ == "__main__":
    main()
