#!/usr/bin/env python3
"""Record key scene frames (overhead + onboard camera) during a closed-loop run."""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String

OUTDIR = sys.argv[1]
MAX_EPISODES_SAVED = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MAX_SECONDS = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0
os.makedirs(OUTDIR, exist_ok=True)

HSV_LO = np.array([90, 75, 40], np.uint8)
HSV_HI = np.array([137, 255, 255], np.uint8)


def decode(msg):
    w, h = int(msg.width), int(msg.height)
    row = int(msg.step) or w * 3
    buf = np.frombuffer(bytes(msg.data), np.uint8)
    arr = buf[: row * h].reshape(h, row)[:, : w * 3].reshape(h, w, 3)
    if msg.encoding.lower() == "rgb8":
        arr = arr[..., ::-1]
    return np.ascontiguousarray(arr)


def annotate_onboard(img, meta):
    out = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LO, HSV_HI)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) >= 4.0:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(out, (x * 2 - 1, y * 2 - 1), ((x + w) * 2 + 1, (y + h) * 2 + 1),
                          (0, 220, 0), 2)
    cv2.putText(out, "t=%.2fs  d=%.2fm  hold=%.2fs" % (meta["t"], meta["d"], meta["hold"]),
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "gimbal pan=%+.2f tilt=%+.2f rad" % (meta["pan"], meta["tilt"]),
                (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class Shot(Node):
    def __init__(self):
        super().__init__("shot_probe")
        self.overhead = None
        self.onboard = None
        self.obs = None
        self.status = None
        self.outcomes = []
        self.saved_episodes = 0
        self.episode = 0
        self.last_t = None
        self.tags = set()
        self.done = False
        self.n = {"overhead": 0, "onboard": 0, "status": 0}
        self.create_subscription(Image, "/shot/image", self.on_overhead, qos_profile_sensor_data)
        self.create_subscription(Image, "/red/image", self.on_onboard, qos_profile_sensor_data)
        self.create_subscription(Float32MultiArray, "/micro_ros_ppo/observation40", self.on_obs, 20)
        self.create_subscription(String, "/micro_ros_ppo/status", self.on_status, 100)
        self.create_subscription(String, "/micro_ros_ppo/outcome", self.on_outcome, 20)

    def on_overhead(self, m):
        try:
            self.overhead = (time.time(), decode(m))
            self.n["overhead"] += 1
        except Exception:
            pass

    def on_onboard(self, m):
        try:
            self.onboard = (time.time(), decode(m))
            self.n["onboard"] += 1
        except Exception:
            pass

    def on_obs(self, m):
        self.obs = [round(float(x), 4) for x in m.data]

    def save(self, tag):
        if tag in self.tags or self.overhead is None or self.onboard is None or self.status is None:
            return
        st = self.status
        od = st.get("obs_diag", {})
        meta = dict(tag=tag, t=st.get("t"), d=round(math.hypot(od.get("target_dx", 0.0),
                                                               od.get("target_dy", 0.0)), 3),
                    hold=st.get("hold_s"), pan=(st.get("gimbal") or [0, 0])[0],
                    tilt=(st.get("gimbal") or [0, 0])[1], action=st.get("action"),
                    v=od.get("measured_v"), w=od.get("measured_omega"),
                    camera_valid=od.get("camera_valid"), camera_age=od.get("camera_age"),
                    fusion_valid=od.get("fusion_valid"), fusion_age=od.get("fusion_age"),
                    obs40=self.obs)
        cv2.imwrite(os.path.join(OUTDIR, tag + "_overhead.png"), self.overhead[1])
        cv2.imwrite(os.path.join(OUTDIR, tag + "_onboard.png"),
                    annotate_onboard(self.onboard[1], meta))
        with open(os.path.join(OUTDIR, tag + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        self.tags.add(tag)
        print("saved", tag, "t=%.2f d=%.3f hold=%.2f" % (st.get("t", -1), meta["d"], meta["hold"] or 0.0),
              flush=True)

    def on_outcome(self, m):
        try:
            payload = json.loads(m.data)
        except Exception:
            payload = {"raw": m.data}
        self.outcomes.append(payload)
        print("OUTCOME", payload.get("episode"), payload.get("outcome"), payload.get("elapsed_s"),
              payload.get("min_distance_m") if "min_distance_m" in payload else "", flush=True)
        if self.episode <= MAX_EPISODES_SAVED:
            self.save("ep%d_05_outcome_%s" % (self.episode, payload.get("outcome")))
        if len(self.outcomes) >= MAX_EPISODES_SAVED:
            self.done = True

    def on_status(self, m):
        try:
            st = json.loads(m.data)
        except Exception:
            return
        self.n["status"] += 1
        self.status = st
        t = st.get("t")
        if t is None:
            return
        if self.last_t is not None and t < self.last_t - 1.0:
            self.episode += 1
            print("--- episode", self.episode + 1, flush=True)
        self.last_t = t
        ep = max(self.episode, 1)
        if ep > MAX_EPISODES_SAVED:
            return
        od = st.get("obs_diag", {})
        d = math.hypot(od.get("target_dx", 0.0), od.get("target_dy", 0.0))
        p = "ep%d_" % ep
        if t >= 0.15:
            self.save(p + "01_start")
        if d <= 0.90 and d > 0.0:
            self.save(p + "02_approach")
        if d <= 0.45 and d > 0.0:
            self.save(p + "03_near")
        if d <= 0.315 and d > 0.0 and (st.get("hold_s") or 0.0) >= 0.12:
            self.save(p + "04_capture_pre")


def main():
    rclpy.init()
    n = Shot()
    t0 = time.time()
    while time.time() - t0 < MAX_SECONDS and not n.done:
        rclpy.spin_once(n, timeout_sec=0.05)
    summary = dict(counts=n.n, episodes_seen=n.episode + 1, outcomes=n.outcomes,
                   saved=sorted(n.tags), episode_timeout=n.done)
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("done in %.1fs" % (time.time() - t0), "counts", n.n, "saved", sorted(n.tags), flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
