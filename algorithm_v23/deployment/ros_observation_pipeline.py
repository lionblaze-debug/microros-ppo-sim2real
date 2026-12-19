"""ROS-independent adapter from timestamped real sensor samples to the locked 40D input.

The CAD extrinsics and the color threshold below remain provisional until measured on the
assembled robot. This module never reads simulator state or publishes actuator commands.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from deployment.observation_adapter import observation as assemble_observation
from algorithm_v22.deployment.observation_adapter import validate_observation
from hardware_v11.clock import Packet, PoseHistory, Scheduler
from hardware_v11.control import Gimbal
from hardware_v11.fusion import CameraChain, Fusion, deskew, z_rotation
from hardware_v11.model import TIMING, robot_model
from hardware_v11.radar import RotatingLidar, Sweep
from hardware_v11.vision import ImageDetection
from sensors.lidar import Scan, rotation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "algorithm_v23" / "deployment" / "ros_observation_config.json"


class TimestampError(ValueError):
    pass


def ros_stamp_seconds(stamp):
    sec = int(stamp.sec)
    nanosec = int(stamp.nanosec)
    if sec < 0 or not 0 <= nanosec < 1_000_000_000:
        raise TimestampError("invalid ROS header stamp")
    value = sec + nanosec * 1e-9
    if value <= 0.0:
        raise TimestampError("zero ROS header stamp has no source-time provenance")
    return value


def quaternion_yaw(q):
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    values = np.asarray([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not np.all(np.isfinite(values)) or norm < 1e-8:
        raise ValueError("invalid odometry quaternion")
    x, y, z, w = values / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class ROSObservationPipeline:
    """Build 40D observations from arrived ROS samples on a monotonic local time axis."""

    def __init__(self, config_path=DEFAULT_CONFIG, cv2_module=None):
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.hw = json.loads((ROOT / "hardware_v11" / "configs" / "sensor_timing.yaml").read_text())
        self.cv2 = cv2_module or self._load_cv2()
        self.model, _ = robot_model(self.hw)
        self.chain = CameraChain(self.model.body("jq1_Link").pos.copy(),
            self.model.body("jq2_Link").pos.copy(), self.model.site("optics").pos.copy(),
            self.model.joint("pan").axis.copy(), self.model.joint("tilt").axis.copy())
        self.radar_origin = self.model.body("radar_Link").pos.copy() + self.model.site("lidar").pos
        self.scheduler = Scheduler(np.random.default_rng(0))
        self.poses = PoseHistory(self.scheduler, self.hw["fusion"]["pose_prediction_s"])
        self.gimbal = Gimbal(self.hw["servo"], "manual")
        self.lidar = RotatingLidar(self.hw["lidar"])
        self.fusion = Fusion(self.hw["fusion"], self.chain, self.poses, self.gimbal,
                             self.lidar, self.radar_origin)
        self.last_pose = np.zeros(3, dtype=np.float64)
        self.measured_twist = np.zeros(2, dtype=np.float64)
        self.last_command = np.zeros(2, dtype=np.float64)
        self.last_camera_success = None
        self.last_camera_message = None
        self.last_scan_message = None
        self.last_odom_message = None
        self.last_imu_message = None
        self.sensor_sample_times = {}
        self.scan_view = None
        self.scan_packet = None
        self.camera_packet = None
        self.gimbal_last_tick = None
        self.sync_stats = dict(timestamp_rejections=0, future_stamp_rejections=0,
            zero_stamp_rejections=0, scan_beam_time_increment_zero=0, camera_decode_failures=0,
            camera_detections=0, camera_misses=0, scans=0, odometry=0, imu=0,
            out_of_order_packets=0, last_camera_scan_skew_s=None, last_scan_time_quality="unknown")
        self.sensor_errors = {}
        self.latest_detection = None
        self.current_time = None
        self.stream_clock_offset = None

    @staticmethod
    def _load_cv2():
        import sys
        vendor = str(ROOT / "hardware_v11" / "vendor")
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
        import cv2
        return cv2

    @staticmethod
    def _stamp_parts(ros_now_ns):
        return int(ros_now_ns) * 1e-9

    def map_stamp(self, header_stamp, ros_now_ns, monotonic_now=None):
        """Translate same-ROS-clock header times; reject future/zero stamps, never use future data."""
        monotonic_now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        ros_now = self._stamp_parts(ros_now_ns)
        try:
            source = ros_stamp_seconds(header_stamp)
        except TimestampError:
            self.sync_stats["zero_stamp_rejections"] += 1
            self.sync_stats["timestamp_rejections"] += 1
            raise
        age = ros_now - source
        if age < -0.002:
            self.sync_stats["future_stamp_rejections"] += 1
            self.sync_stats["timestamp_rejections"] += 1
            raise TimestampError(f"sensor header is {abs(age):.6f}s in the future")
        if age > float(self.config["max_input_age_s"]):
            self.sync_stats["timestamp_rejections"] += 1
            raise TimestampError(f"sensor sample is stale ({age:.3f}s)")
        # Clamp sub-2ms clock quantization to receipt time; this prevents future data use.
        age = max(0.0, age)
        self.stream_clock_offset = monotonic_now - ros_now
        return monotonic_now - age, age

    def _enqueue(self, channel, source_time, now, data, frame, valid=True):
        self.scheduler.enqueue(channel, source_time, now, data,
            {"transport_s": 0.0, "process_s": 0.0, "jitter_s": 0.0, "drop": 0.0}, frame,
            valid=bool(valid))
        before = self.scheduler.late
        self.scheduler.advance(now)
        if self.scheduler.late > before:
            self.sync_stats["out_of_order_packets"] += self.scheduler.late - before

    def ingest_odometry(self, msg, ros_now_ns, monotonic_now=None):
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        sample, _ = self.map_stamp(msg.header.stamp, ros_now_ns, now)
        p, twist = msg.pose.pose.position, msg.twist.twist
        yaw = quaternion_yaw(msg.pose.pose.orientation)
        values = np.asarray([p.x, p.y, yaw, twist.linear.x, twist.angular.z], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("odometry contains NaN/Inf")
        self._enqueue("odom", sample, now, values, msg.header.frame_id or "odom_frame")
        self.last_odom_message = now
        self.sensor_sample_times["odom"] = sample
        self.sync_stats["odometry"] += 1
        self.sensor_errors.pop("odom", None)

    def ingest_imu(self, msg, ros_now_ns, monotonic_now=None):
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        sample, _ = self.map_stamp(msg.header.stamp, ros_now_ns, now)
        gyro, accel = msg.angular_velocity, msg.linear_acceleration
        values = np.asarray([gyro.x, gyro.y, gyro.z, accel.x, accel.y, accel.z], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("IMU contains NaN/Inf")
        self._enqueue("imu", sample, now, values, msg.header.frame_id or "imu_frame")
        self.last_imu_message = now
        self.sensor_sample_times["imu"] = sample
        self.sync_stats["imu"] += 1
        self.sensor_errors.pop("imu", None)

    def ingest_scan(self, msg, ros_now_ns, monotonic_now=None):
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        start, _ = self.map_stamp(msg.header.stamp, ros_now_ns, now)
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        if ranges.ndim != 1 or len(ranges) == 0 or not np.isfinite(msg.angle_min) or not np.isfinite(msg.angle_increment):
            raise ValueError("LaserScan geometry is invalid")
        increment_time = float(msg.time_increment)
        if not np.isfinite(increment_time) or increment_time < 0.0:
            raise ValueError("LaserScan time_increment must be finite and nonnegative")
        if increment_time == 0.0:
            self.sync_stats["scan_beam_time_increment_zero"] += 1
            self.sync_stats["last_scan_time_quality"] = "all beams share header stamp; no per-ray compensation claimed"
            timestamps = np.full(len(ranges), start, dtype=np.float64)
        else:
            timestamps = start + np.arange(len(ranges), dtype=np.float64) * increment_time
            if timestamps[-1] > now + 1e-9:
                self.sync_stats["future_stamp_rejections"] += 1
                raise TimestampError("LaserScan per-beam timestamps extend beyond arrival time")
            self.sync_stats["last_scan_time_quality"] = "per-beam timestamps from LaserScan.time_increment"
        angles = float(msg.angle_min) + np.arange(len(ranges), dtype=np.float64) * float(msg.angle_increment)
        rmin, rmax = float(msg.range_min), float(msg.range_max)
        valid = np.isfinite(ranges) & (ranges >= max(0.03, rmin)) & (ranges <= min(12.0, rmax))
        ranges = np.where(valid, ranges, np.inf)
        intensities = np.asarray(getattr(msg, "intensities", []), dtype=np.float64)
        if intensities.shape != ranges.shape:
            intensities = np.zeros_like(ranges)
        frame = Sweep(timestamps=timestamps, geometry_timestamps=timestamps.copy(), angles=angles,
                      ranges=ranges, intensities=intensities, end=float(timestamps[-1]))
        self._enqueue("scan", start, now, frame, msg.header.frame_id or "laser_frame")
        self.last_scan_message = now
        self.sensor_sample_times["scan"] = float(timestamps[-1])
        self.sync_stats["scans"] += 1
        self.sensor_errors.pop("scan", None)

    def detect_camera_target(self, bgr):
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            self.sync_stats["camera_decode_failures"] += 1
            return None
        height, width = bgr.shape[:2]
        hsv = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2HSV)
        detector = self.config["camera_detector"]
        mask = self.cv2.inRange(hsv, np.asarray(detector["hsv_low"], dtype=np.uint8),
                               np.asarray(detector["hsv_high"], dtype=np.uint8))
        contours, _ = self.cv2.findContours(mask, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self.sync_stats["camera_misses"] += 1
            return None
        contour = max(contours, key=self.cv2.contourArea)
        if float(self.cv2.contourArea(contour)) < float(detector["minimum_area_px"]):
            self.sync_stats["camera_misses"] += 1
            return None
        x, y, w, h = self.cv2.boundingRect(contour)
        focal = height / (2.0 * math.tan(math.radians(float(self.config["camera_vfov_deg"])) / 2.0))
        detection = ImageDetection((width / 2.0 - (x + w / 2.0)) / focal,
            (height / 2.0 - (y + h / 2.0)) / focal, w / focal, h / focal,
            (float(x), float(y), float(x + w), float(y + h)))
        self.sync_stats["camera_detections"] += 1
        return detection

    def ingest_compressed_camera(self, msg, ros_now_ns, monotonic_now=None):
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        sample, _ = self.map_stamp(msg.header.stamp, ros_now_ns, now)
        data = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = self.cv2.imdecode(data, self.cv2.IMREAD_COLOR)
        detection = self.detect_camera_target(bgr)
        self.latest_detection = detection
        self._enqueue("camera", sample, now, detection, msg.header.frame_id or "camera_optical_frame",
                      valid=detection is not None)
        self.last_camera_message = now
        self.sensor_sample_times["camera"] = sample
        if detection is not None:
            self.last_camera_success = sample
        self.sensor_errors.pop("camera", None)

    def ingest_servo_command(self, axis, degrees):
        axis = int(axis)
        if axis not in (0, 1):
            raise ValueError("servo axis must be 0 (S1) or 1 (S2)")
        self.gimbal.manual_cmd[axis] = int(np.clip(int(degrees),
            self.hw["servo"]["command_limits_deg"][axis][0],
            self.hw["servo"]["command_limits_deg"][axis][1]))

    def gimbal_tick(self, monotonic_now=None):
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        dt = 0.02 if self.gimbal_last_tick is None else max(0.0, now - self.gimbal_last_tick)
        self.gimbal_last_tick = now
        self.gimbal.step(now, dt)
        self.gimbal.update(now, None)
        self.scheduler.advance(now)

    def set_last_command(self, linear_mps, angular_radps):
        values = np.asarray([linear_mps, angular_radps], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite command")
        self.last_command[:] = values

    def build_observation(self, monotonic_now=None):
        now = time.monotonic() if monotonic_now is None else float(monotonic_now)
        self.scheduler.advance(now)
        pose_rows, pose_valid = self.poses.at(now)
        if pose_valid[0]:
            self.last_pose = pose_rows[0]
        odom = self.scheduler.current("odom", 0.15)
        imu = self.scheduler.current("imu", 0.15)
        self.measured_twist = np.asarray([
            odom.data[3] if odom is not None else 0.0,
            imu.data[2] if imu is not None else (odom.data[4] if odom is not None else 0.0)], dtype=np.float64)

        camera = self.scheduler.current("camera", self.hw["fusion"]["max_camera_age_s"])
        scans = [packet for packet in self.scheduler.history.get("scan", ())
                 if packet.valid and now - packet.data.end <= self.hw["fusion"]["max_scan_age_s"]]
        latest_scan = self.scheduler.latest.get("scan")
        self.scan_packet = latest_scan if latest_scan and latest_scan.valid else None
        self.scan_view = None
        if scans and pose_valid[0] and latest_scan is not None and latest_scan.valid:
            frame = scans[-1].data
            points, valid = deskew(frame, self.lidar, self.radar_origin, self.poses)
            xy = (points - self.last_pose[:2]) @ rotation(self.last_pose[2])
            angles = np.arctan2(xy[:, 1], xy[:, 0])
            ranges = np.where(valid, np.linalg.norm(xy, axis=1), np.inf)
            self.scan_view = Scan(frame.end, np.zeros(2), angles, ranges,
                self.last_pose.copy(), min(12.0, float(getattr(frame, "range_max", 12.0))))
        self.fusion.update(camera, scans, now)
        target = self.fusion.observation(now, self.last_pose, self.measured_twist)
        camera_geometry = self.fusion.camera_geometry(camera) if camera is not None else None
        if camera_geometry is None or not pose_valid[0]:
            camera_features = [0.0, 0.0, 0.0]
        else:
            bearing = camera_geometry[1] - self.last_pose[2]
            camera_features = [math.sin(bearing), math.cos(bearing), 1.0]
        if self.last_camera_success is None:
            camera_age = float(self.hw["fusion"]["max_camera_age_s"])
        else:
            camera_age = float(np.clip(now - self.last_camera_success,
                0.0, self.hw["fusion"]["max_camera_age_s"]))
        base = assemble_observation(self.scan_view, target, self.measured_twist, self.last_command)
        raw = np.concatenate([base, np.asarray(camera_features, dtype=np.float32),
            np.asarray([camera_age], dtype=np.float32), self.gimbal.estimated.astype(np.float32)])
        raw = validate_observation(raw)
        self.current_time = now
        scan_age = (None if "scan" not in self.sensor_sample_times else
                    float(now - self.sensor_sample_times["scan"]))
        camera_sample = None if camera is None else float(camera.sample_timestamp)
        camera_scan_skew = (None if camera_sample is None or self.fusion.skew is None
                             else float(self.fusion.skew))
        self.sync_stats["last_camera_scan_skew_s"] = camera_scan_skew
        return raw, dict(pose_valid=bool(pose_valid[0]),
            odom_age_s=None if "odom" not in self.sensor_sample_times else now-self.sensor_sample_times["odom"],
            odom_arrival_age_s=None if self.last_odom_message is None else now-self.last_odom_message,
            imu_age_s=None if "imu" not in self.sensor_sample_times else now-self.sensor_sample_times["imu"],
            imu_arrival_age_s=None if self.last_imu_message is None else now-self.last_imu_message,
            scan_age_s=scan_age, scan_arrival_age_s=None if self.last_scan_message is None else now-self.last_scan_message,
            camera_stream_age_s=None if "camera" not in self.sensor_sample_times else now-self.sensor_sample_times["camera"],
            camera_arrival_age_s=None if self.last_camera_message is None else now-self.last_camera_message,
            camera_detection_age_s=camera_age, camera_detection_valid=bool(camera_features[2]),
            fusion_valid=bool(raw[28]), fusion_age_s=float(raw[29]),
            fusion_reason=str(self.fusion.reason), scan_time_quality=self.sync_stats["last_scan_time_quality"],
            sensor_sync=self.sync_stats.copy(), sensor_errors=self.sensor_errors.copy())

