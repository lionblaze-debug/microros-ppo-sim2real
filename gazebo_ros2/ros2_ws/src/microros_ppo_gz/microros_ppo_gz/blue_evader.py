"""Blue-target evader for the Stage-2 moving-target Gazebo Classic scene.

Drives the kinematic blue target through libgazebo_ros_planar_move.so by publishing
``/blue/cmd_vel`` at 20 Hz.  The policy is a deterministic seeded waypoint evader
(same structure as the training evader ``envs/evader.py``): goals inside the arena are
sampled with clearance from the walls/obstacles, biased away from the red robot, and
followed with a heading cost that also keeps >= 0.20 m clearance along 0.20/0.38 m
look-ahead probes.  Speeds stay inside the training target-speed range (0.15-0.26 m/s).

Truth poses come from ``/gazebo/model_states`` (libgazebo_ros_state.so in the world
file); the node never reads the policy's target estimate, so the evader and the
policy are independent.

    ros2 run microros_ppo_gz blue_evader --ros-args -p speed_scale:=0.8
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

default_obstacles = [(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)]


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BlueEvader(Node):
    def __init__(self) -> None:
        super().__init__("blue_evader")
        self.declare_parameter("cmd_topic", "/blue/cmd_vel")
        self.declare_parameter("model_states_topic", "/gazebo/model_states")
        self.declare_parameter("red_model_name", "microros_red")
        self.declare_parameter("blue_model_name", "blue_target")
        self.declare_parameter("control_hz", 20.0)
        self.declare_parameter("speed_min", 0.16)
        self.declare_parameter("speed_max", 0.24)
        self.declare_parameter("speed_scale", 1.0)
        self.declare_parameter("omega_max", 2.5)
        self.declare_parameter("arena_half", 2.43)
        self.declare_parameter("goal_hold_min_s", 2.2)
        self.declare_parameter("goal_hold_max_s", 4.0)
        self.declare_parameter("escape_radius_m", 1.15)
        self.declare_parameter("pause_s", 0.0)
        self.declare_parameter("seed", 20261227)
        self.declare_parameter("start_delay_s", 0.0)
        self.declare_parameter("obstacle0_x", default_obstacles[0][0])
        self.declare_parameter("obstacle0_y", default_obstacles[0][1])
        self.declare_parameter("obstacle1_x", default_obstacles[1][0])
        self.declare_parameter("obstacle1_y", default_obstacles[1][1])
        self.declare_parameter("obstacle2_x", default_obstacles[2][0])
        self.declare_parameter("obstacle2_y", default_obstacles[2][1])
        p = self.p = {name: self.get_parameter(name).value for name in (
            "cmd_topic", "model_states_topic", "red_model_name", "blue_model_name", "control_hz",
            "speed_min", "speed_max", "speed_scale", "omega_max", "arena_half",
            "goal_hold_min_s", "goal_hold_max_s", "escape_radius_m", "pause_s", "seed", "start_delay_s",
            "obstacle0_x", "obstacle0_y", "obstacle1_x", "obstacle1_y", "obstacle2_x", "obstacle2_y")}
        self.half = float(p["arena_half"])
        self.obstacles = [(0.23, (p[f"obstacle{i}_x"], p[f"obstacle{i}_y"])) for i in range(3)]
        self.rng = np.random.default_rng(int(p["seed"]))
        self.red_xy = None
        self.blue_xy = None
        self.blue_yaw = 0.0
        self.last_blue_xy = None
        self.started_at = None
        self.goal = None
        self.goal_until = -1.0
        self.pause_until = None
        self.speed = 0.5 * (float(p["speed_min"]) + float(p["speed_max"]))
        self.cmd_pub = self.create_publisher(Twist, p["cmd_topic"], 10)
        self.create_subscription(ModelStates, p["model_states_topic"], self.on_states, 10)
        self.create_timer(1.0 / float(p["control_hz"]), self.on_tick)
        self.get_logger().info(
            f"blue_evader ready: {p['cmd_topic']} @ {p['control_hz']:.0f} Hz, speed "
            f"{p['speed_min']:.2f}-{p['speed_max']:.2f} x {p['speed_scale']:.2f} m/s, omega_max {p['omega_max']:.2f}")

    # ------------------------------------------------------------------ ros
    def on_states(self, msg: ModelStates) -> None:
        names = list(msg.name)
        for key, name in (("red", self.params_key("red_model_name")), ("blue", self.params_key("blue_model_name"))):
            if name not in names:
                continue
            pose = msg.pose[names.index(name)]
            if key == "red":
                self.red_xy = np.array([pose.position.x, pose.position.y], dtype=np.float64)
            else:
                xy = np.array([pose.position.x, pose.position.y], dtype=np.float64)
                # /reset_world teleports the target back to its spawn pose: drop the old goal
                if self.last_blue_xy is not None and np.linalg.norm(xy - self.last_blue_xy) > 0.30:
                    self.goal = None
                    self.goal_until = -1.0
                    self.pause_until = None
                self.last_blue_xy = xy
                self.blue_xy = xy
                self.blue_yaw = quat_yaw(pose.orientation)

    def params_key(self, key: str) -> str:
        return str(self.p[key])

    # ------------------------------------------------------------------ geometry
    def clearances(self, points: np.ndarray) -> np.ndarray:
        """Distance to arena walls and obstacle boxes (same metric as envs/evader.py)."""
        gap = self.half - np.max(np.abs(points), axis=-1)
        for half_extent, centre in self.obstacles:
            delta = np.abs(points - np.asarray(centre, dtype=np.float64)) - half_extent
            box = (np.linalg.norm(np.maximum(delta, 0.0), axis=-1)
                   + np.minimum(np.max(delta, axis=-1), 0.0))
            gap = np.minimum(gap, box)
        return gap

    def choose_goal(self, now: float) -> None:
        p = self.p
        span = self.half - 0.42
        candidates = self.rng.uniform(-span, span, size=(96, 2))
        to_self = np.linalg.norm(candidates - self.blue_xy, axis=-1)
        to_red = np.linalg.norm(candidates - self.red_xy, axis=-1)
        valid = (self.clearances(candidates) > 0.44) & (to_self > 0.50) & (to_self < 2.4)
        if not valid.any():
            valid = self.clearances(candidates) > 0.34
        candidates, to_self, to_red = candidates[valid], to_self[valid], to_red[valid]
        # away from the red robot, not too far for the current heading, and not closer
        # than a short sprint (keeps the chase alive instead of running into a corner)
        bearing = np.arctan2(candidates[:, 1] - self.blue_xy[1], candidates[:, 0] - self.blue_xy[0])
        heading_cost = np.abs(wrap(bearing - self.blue_yaw))
        score = 1.15 * to_red - 0.50 * to_self - 0.45 * heading_cost
        # if the red robot is close, prefer goals that require leaving the area quickly
        if float(np.linalg.norm(self.red_xy - self.blue_xy)) < float(p["escape_radius_m"]):
            score = 1.6 * to_red - 0.35 * to_self - 0.30 * heading_cost
        order = int(np.argmax(score))
        self.goal = candidates[order].copy()
        self.speed = float(self.rng.uniform(p["speed_min"], p["speed_max"])) * float(p["speed_scale"])
        self.goal_until = now + float(self.rng.uniform(p["goal_hold_min_s"], p["goal_hold_max_s"]))

    # ------------------------------------------------------------------ control
    def on_tick(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.started_at is None:
            self.started_at = now
        if self.red_xy is None or self.blue_xy is None:
            self.publish(0.0, 0.0)
            return
        if now - self.started_at < float(self.p["start_delay_s"]):
            self.publish(0.0, 0.0)
            return
        pause_s = float(self.p["pause_s"])
        if self.pause_until is not None:
            if now < self.pause_until:
                self.publish(0.0, 0.0)
                return
            self.pause_until = None
            self.goal = None
        dist_red = float(np.linalg.norm(self.red_xy - self.blue_xy))
        reached = self.goal is not None and np.linalg.norm(self.goal - self.blue_xy) < 0.26
        expired = self.goal is not None and now >= self.goal_until
        if self.goal is not None and (reached or expired or np.linalg.norm(self.goal - self.red_xy) < 0.65):
            if pause_s > 0.0:
                # short stop between legs: a stop-and-go patrolling target rather than a
                # pure sprinter (the L6 checkpoint is a static-target specialist)
                self.goal = None
                self.pause_until = now + pause_s
                self.publish(0.0, 0.0)
                return
            self.goal = None
        if self.goal is None:
            self.choose_goal(now)
        v, omega = self.command(now, dist_red)
        self.publish(v, omega)

    def command(self, now: float, dist_red: float):
        desired = math.atan2(self.goal[1] - self.blue_xy[1], self.goal[0] - self.blue_xy[0])
        headings = self.blue_yaw + np.linspace(-math.pi, math.pi, 25)
        forward = np.stack([np.cos(headings), np.sin(headings)], axis=-1)
        probes = self.blue_xy + forward[:, None, :] * np.array([0.20, 0.38])[None, :, None]
        gap = self.clearances(probes).min(axis=1)
        cost = (np.abs(wrap(headings - desired)) + 0.22 * np.abs(wrap(headings - self.blue_yaw))
                + 25.0 * np.maximum(0.20 - gap, 0.0))
        # do not drive into the pursuer when it is right in front
        if dist_red < 0.42:
            toward_red = math.atan2(self.red_xy[1] - self.blue_xy[1], self.red_xy[0] - self.blue_xy[0])
            cost += 1.5 * np.maximum(0.0, np.cos(headings - toward_red)) ** 2
        turn = float(wrap(headings[int(np.argmin(cost))] - self.blue_yaw))
        v = self.speed * max(0.0, math.cos(turn)) ** 2
        omega = float(np.clip(4.0 * turn, -float(self.p["omega_max"]), float(self.p["omega_max"])))
        return v, omega

    def publish(self, v: float, omega: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(omega)
        self.cmd_pub.publish(msg)


def main(argv=None) -> None:
    rclpy.init(args=argv)
    node = None
    try:
        node = BlueEvader()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
