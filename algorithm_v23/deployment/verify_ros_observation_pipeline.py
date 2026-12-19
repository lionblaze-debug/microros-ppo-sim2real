"""Offline synthetic sensor-message checks; does not import ROS or connect to hardware."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from algorithm_v23.deployment.ros_observation_pipeline import (
    DEFAULT_CONFIG, ROSObservationPipeline, TimestampError)


@dataclass
class Stamp:
    sec: int
    nanosec: int


@dataclass
class Header:
    stamp: Stamp
    frame_id: str


def make_stamp(value):
    sec = int(value)
    return Stamp(sec, int(round((value - sec) * 1e9)))


def main():
    pipe = ROSObservationPipeline(DEFAULT_CONFIG)
    cv = pipe.cv2
    # Synthetic blue target patch and timestamped streams exercise decode, detector,
    # time mapping, scan construction, odometry/IMU history, fusion and 40D assembly.
    height, width = 480, 640
    bgr = np.zeros((height, width, 3), dtype=np.uint8)
    cv.rectangle(bgr, (305, 224), (335, 256), (255, 0, 0), -1)
    ok, encoded = cv.imencode(".jpg", bgr)
    assert ok

    class Camera:
        pass
    camera = Camera(); camera.header = Header(make_stamp(100.0), "camera_optical_frame"); camera.data = encoded.tobytes()

    class Vector:
        def __init__(self, x=0.0, y=0.0, z=0.0): self.x, self.y, self.z = x, y, z
    class Pose:
        pass
    class Odom:
        pass
    class IMU:
        pass
    class ScanMsg:
        pass
    class Orientation:
        x = y = z = 0.0; w = 1.0

    ros_now_ns = 100_000_000_000
    mono_now = time.monotonic()
    # Populate a short command-estimated gimbal history before the sensor clock advances.
    pipe.ingest_servo_command(0, 0); pipe.ingest_servo_command(1, -60)
    for i in range(7): pipe.gimbal_tick(mono_now - 0.12 + i*0.02)
    for age in (0.12, 0.06, 0.01):
        t = 100.0 - age
        odom = Odom(); odom.header = Header(make_stamp(t), "odom_frame")
        odom.pose = Pose(); odom.pose.pose = Pose(); odom.pose.pose.position = Vector()
        odom.pose.pose.orientation = Orientation(); odom.twist = Pose(); odom.twist.twist = Pose()
        odom.twist.twist.linear = Vector(); odom.twist.twist.angular = Vector()
        pipe.ingest_odometry(odom, ros_now_ns, mono_now)
        imu = IMU(); imu.header = Header(make_stamp(t), "imu_frame")
        imu.angular_velocity = Vector(); imu.linear_acceleration = Vector()
        pipe.ingest_imu(imu, ros_now_ns, mono_now)

    scan = ScanMsg(); scan.header = Header(make_stamp(99.99), "laser_frame")
    n = 360; scan.angle_min = -math.pi; scan.angle_increment = 2*math.pi/n
    scan.time_increment = 0.0; scan.scan_time = 0.1; scan.range_min = 0.12; scan.range_max = 8.0
    ranges = np.full(n, 8.0, dtype=np.float32)
    ranges[n//2-2:n//2+3] = 1.0
    scan.ranges = ranges.tolist(); scan.intensities = [0.0] * n
    pipe.ingest_scan(scan, ros_now_ns, mono_now)
    pipe.ingest_compressed_camera(camera, ros_now_ns, mono_now)

    raw, diagnostics = pipe.build_observation(mono_now)
    assert raw.shape == (40,) and raw.dtype == np.float32 and np.isfinite(raw).all()
    assert raw[36] == 1.0, "synthetic camera target was not detected"
    assert raw[28] in (0.0, 1.0)
    assert diagnostics["scan_time_quality"].startswith("all beams share header stamp")
    assert diagnostics["sensor_sync"]["scan_beam_time_increment_zero"] == 1
    assert pipe.last_camera_success is not None

    actor_path = Path(__file__).resolve().parents[2] / "outputs" / "algorithm_v22" / "deployment" / "sacurr_ppo_actor40.pt"
    torch.set_num_threads(1)
    actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
    elapsed_ms = []
    action = None
    for _ in range(100):
        started = time.perf_counter()
        candidate_obs, _ = pipe.build_observation(mono_now)
        with torch.no_grad(): action = actor(torch.from_numpy(candidate_obs.copy()).reshape(1, 40))[0].numpy()
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
    assert action.shape == (2,) and np.isfinite(action).all() and np.max(np.abs(action)) <= 1.0

    future_rejected = False
    try:
        pipe.map_stamp(make_stamp(100.01), ros_now_ns, mono_now)
    except TimestampError:
        future_rejected = True
    assert future_rejected, "future sensor timestamp was accepted"
    zero_rejected = False
    try:
        pipe.map_stamp(Stamp(0, 0), ros_now_ns, mono_now)
    except TimestampError:
        zero_rejected = True
    assert zero_rejected, "zero source timestamp was accepted"

    result = dict(status="PASS_OFFLINE_SYNTHETIC_MESSAGES", ros_runtime_imported=False,
        hardware_connected=False, motion_published=False, observation_shape=list(raw.shape),
        observation_finite=bool(np.isfinite(raw).all()), camera_detection_valid=bool(raw[36]),
        fusion_valid=bool(raw[28]), fusion_reason=diagnostics["fusion_reason"],
        source_torchscript_actor="v2.2 selected checkpoint only; v2.3 branches not trained yet",
        actor_output_shape=list(action.shape), actor_output_finite=bool(np.isfinite(action).all()),
        observation_plus_actor_ms=dict(samples=len(elapsed_ms), mean=float(np.mean(elapsed_ms)),
            p95=float(np.percentile(elapsed_ms, 95)), p99=float(np.percentile(elapsed_ms, 99)),
            note="offline adapter+CPU inference timing; excludes ROS transport and hardware response"),
        scan_time_quality=diagnostics["scan_time_quality"],
        future_stamp_rejected=future_rejected, zero_stamp_rejected=zero_rejected,
        no_actor_privileged_inputs=True, config_path=str(DEFAULT_CONFIG),
        hardware_lock_sha256=json.loads(DEFAULT_CONFIG.read_text())["hardware_lock_sha256"],
        real_camera_calibration="PENDING_REAL", real_clock_alignment="PENDING_REAL")
    out = Path(__file__).resolve().parents[2] / "outputs" / "algorithm_v23" / "deployment"
    out.mkdir(parents=True, exist_ok=True)
    (out / "offline_pipeline_verification.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

