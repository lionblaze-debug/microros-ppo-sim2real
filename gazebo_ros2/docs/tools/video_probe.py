#!/usr/bin/env python3
"""Record sim-time-keyed telemetry and camera frames from a Stage-2 closed-loop run.

Run inside the Ubuntu VM (ROS 2 Humble) alongside the launch:

    /usr/bin/python3 video_probe.py --out ~/diag/s2/video_run1 --duration 90 \
        --overhead-topic /shot/image --onboard-topic /red/image

Subscribes:
  /micro_ros_ppo/status        JSON status @ ~20 Hz (action, cmd, obs_diag, hold, outcome)
  /micro_ros_ppo/observation40 40-D observation
  /micro_ros_ppo/outcome       episode outcome JSON
  /gazebo/model_states         true model poses (red + blue) for the referee/overlay
  <overhead-topic>             overhead camera image (sensor_msgs/Image, rgb8)
  <onboard-topic>              onboard camera image (sensor_msgs/Image, rgb8)

Outputs (all keyed by simulation time, seconds):
  telemetry.jsonl   one row per status message: {"t", "status", "obs", "red", "blue"}
  frames.jsonl      one row per saved frame: {"kind": "overhead"|"onboard", "stamp", "file"}
  overhead/*.jpg    overhead camera frames (1024x1024)
  onboard/*.jpg     onboard camera frames (320x206)
  outcome.json      last /micro_ros_ppo/outcome payload
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String


def decode_image(msg) -> np.ndarray:
    w, h = int(msg.width), int(msg.height)
    step = int(msg.step) or w * 3
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    arr = buf[: step * h].reshape(h, step)[:, : w * 3].reshape(h, w, 3)
    if msg.encoding.lower() == "rgb8":
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr)


def quat_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class VideoProbe(Node):
    def __init__(self, args) -> None:
        super().__init__("video_probe")
        self.args = args
        self.out = args.out
        for sub in ("overhead", "onboard"):
            os.makedirs(os.path.join(self.out, sub), exist_ok=True)
        self.telemetry = open(os.path.join(self.out, "telemetry.jsonl"), "w", encoding="utf-8")
        self.frames = open(os.path.join(self.out, "frames.jsonl"), "w", encoding="utf-8")
        self.last_status = None
        self.obs = None
        self.red = None
        self.blue = None
        self.frame_counts = {"overhead": 0, "onboard": 0, "status": 0}
        self.start_wall = time.time()
        self.shutting_down = False
        self.finished = False
        self.create_subscription(String, args.status_topic, self.on_status, 100)
        self.create_subscription(String, args.outcome_topic, self.on_outcome, 20)
        self.create_subscription(Float32MultiArray, args.obs_topic, self.on_obs, 20)
        self.create_subscription(ModelStates, args.model_states_topic, self.on_states, 10)
        self.create_subscription(Image, args.overhead_topic, self.on_overhead, qos_profile_sensor_data)
        self.create_subscription(Image, args.onboard_topic, self.on_onboard, qos_profile_sensor_data)
        self.create_timer(1.0, self.on_report)
        self.get_logger().info(f"video_probe ready -> {self.out} (duration {args.duration} s)")

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def stamp_of(msg) -> float:
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9

    def write_jsonl(self, stream, payload) -> None:
        if stream.closed:
            return
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()

    # ------------------------------------------------------------------ callbacks
    def on_status(self, msg: String) -> None:
        try:
            st = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            return
        self.last_status = st
        self.frame_counts["status"] += 1
        self.write_jsonl(self.telemetry, {"t": st.get("t"), "status": st, "obs": self.obs,
                                          "red": self.red, "blue": self.blue})

    def on_outcome(self, msg: String) -> None:
        self.write_jsonl(self.telemetry, {"t": self.now(), "outcome_raw": msg.data})
        with open(os.path.join(self.out, "outcome.json"), "w", encoding="utf-8") as handle:
            handle.write(msg.data)
        self.get_logger().info("OUTCOME " + msg.data[:180])

    def on_obs(self, msg: Float32MultiArray) -> None:
        self.obs = [round(float(x), 4) for x in msg.data]

    def on_states(self, msg: ModelStates) -> None:
        names = list(msg.name)
        for key, model in (("red", self.args.red_model), ("blue", self.args.blue_model)):
            if model not in names:
                continue
            pose = msg.pose[names.index(model)]
            values = [round(pose.position.x, 4), round(pose.position.y, 4), round(quat_yaw(pose.orientation), 4)]
            if key == "red":
                self.red = values
            else:
                self.blue = values

    def save_frame(self, kind: str, image: np.ndarray, stamp: float) -> None:
        if not self.args.save_images:
            return
        name = f"{kind}/{int(round(stamp * 1000))}.jpg"
        cv2.imwrite(os.path.join(self.out, name), image, [cv2.IMWRITE_JPEG_QUALITY, int(self.args.jpeg_quality)])
        self.write_jsonl(self.frames, {"kind": kind, "stamp": round(float(stamp), 4), "file": name})
        self.frame_counts[kind] += 1

    def on_overhead(self, msg: Image) -> None:
        try:
            self.save_frame("overhead", decode_image(msg), self.stamp_of(msg))
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"overhead decode failed: {exc}")

    def on_onboard(self, msg: Image) -> None:
        try:
            self.save_frame("onboard", decode_image(msg), self.stamp_of(msg))
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"onboard decode failed: {exc}")

    def on_report(self) -> None:
        if not self.args.duration > 0 or self.shutting_down:
            return
        if time.time() - self.start_wall >= self.args.duration:
            self.shutting_down = True
            self.finished = True
            self.get_logger().info(f"duration reached; saved {self.frame_counts}")
            self.close_logs()

    def close_logs(self) -> None:
        for stream in (self.telemetry, self.frames):
            if not stream.closed:
                stream.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.expanduser("~/diag/s2/video_run"))
    parser.add_argument("--duration", type=float, default=60.0, help="wall seconds to record (<=0: until Ctrl-C)")
    parser.add_argument("--overhead-topic", default="/shot/image")
    parser.add_argument("--onboard-topic", default="/red/image")
    parser.add_argument("--status-topic", default="/micro_ros_ppo/status")
    parser.add_argument("--outcome-topic", default="/micro_ros_ppo/outcome")
    parser.add_argument("--obs-topic", default="/micro_ros_ppo/observation40")
    parser.add_argument("--model-states-topic", default="/gazebo/model_states")
    parser.add_argument("--red-model", default="microros_red")
    parser.add_argument("--blue-model", default="blue_target")
    parser.add_argument("--jpeg-quality", type=int, default=88)
    parser.add_argument("--no-images", dest="save_images", action="store_false")
    parser.set_defaults(save_images=True)
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = None
    try:
        node = VideoProbe(args)
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close_logs()
            try:
                node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
