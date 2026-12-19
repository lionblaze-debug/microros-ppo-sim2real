"""Pure sensor-to-policy 40D contract used by offline ROS2 integration.

This module deliberately does not infer a target from simulator state.  The
caller must provide a target estimate produced from timestamped camera/LiDAR
measurements, and angles/ranges already transformed into the current base
frame using the deployment TF and odometry history.
"""
from __future__ import annotations

import math
import numpy as np


OBSERVATION_DIM = 40
SECTOR_COUNT = 24
SECTOR_MAX_M = 12.0
TARGET_AGE_MAX_S = 0.55
CAMERA_AGE_MAX_S = 0.22


def assemble_observation(*, scan_angles_base, scan_ranges_m, scan_range_min_m,
                         scan_range_max_m, target_state, measured_twist,
                         last_command, camera_bearing_base_rad,
                         camera_valid, camera_age_s, gimbal_angles_rad):
    """Assemble the locked hardware_v11 raw observation in its exact order.

    ``target_state`` is ``[dx, dy, dvx, dvy, fusion_valid, target_age_s]`` in
    the current base frame.  ``measured_twist`` is ``[odom_v_mps,
    imu_omega_radps]``.  ``scan_angles_base`` and ``camera_bearing_base_rad``
    must already use the hardware_v11 base_link x-forward/y-left convention.
    Missing target state is represented by zero target motion, fusion invalid,
    and maximum target age.  Camera validity remains an independent feature.
    """
    angles = np.asarray(scan_angles_base, dtype=np.float64)
    ranges = np.asarray(scan_ranges_m, dtype=np.float64)
    if angles.ndim != 1 or ranges.shape != angles.shape:
        raise ValueError("scan angles and ranges must be equal-length one-dimensional arrays")
    if not np.isfinite(scan_range_min_m) or not np.isfinite(scan_range_max_m) \
            or scan_range_min_m < 0 or scan_range_max_m <= scan_range_min_m:
        raise ValueError("invalid LaserScan range limits")

    # The training contract uses 12 m for an empty/unseen sector.  A firmware
    # LaserScan may advertise a shorter usable return range; do not encode its
    # invalid sentinel as a nearer obstacle.
    sectors = np.full(SECTOR_COUNT, SECTOR_MAX_M, dtype=np.float32)
    if len(angles):
        indices = ((np.mod(angles + math.pi, 2 * math.pi)) * SECTOR_COUNT / (2 * math.pi)).astype(int)
        indices = np.clip(indices, 0, SECTOR_COUNT - 1)
        valid = np.isfinite(angles) & np.isfinite(ranges) \
            & (ranges >= float(scan_range_min_m)) & (ranges <= float(scan_range_max_m))
        if valid.any():
            np.minimum.at(sectors, indices[valid], np.minimum(ranges[valid], SECTOR_MAX_M))

    if target_state is None:
        target = np.asarray([0, 0, 0, 0, 0, TARGET_AGE_MAX_S], dtype=np.float32)
    else:
        target = np.asarray(target_state, dtype=np.float32)
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            raise ValueError("target_state must contain six finite fusion features")
        target[4] = float(target[4] >= 0.5)
        target[5] = np.clip(target[5], 0.0, TARGET_AGE_MAX_S)
        if target[5] >= TARGET_AGE_MAX_S:
            target[:4] = 0.0
            target[4] = 0.0

    twist = np.asarray(measured_twist, dtype=np.float32)
    command = np.asarray(last_command, dtype=np.float32)
    gimbal = np.asarray(gimbal_angles_rad, dtype=np.float32)
    if twist.shape != (2,) or command.shape != (2,) or gimbal.shape != (2,):
        raise ValueError("twist, command and gimbal values must each have shape (2,)")
    if not all(np.all(np.isfinite(x)) for x in (twist, command, gimbal)):
        raise ValueError("twist, command or gimbal contains NaN/Inf")

    cam_valid = bool(camera_valid and camera_bearing_base_rad is not None
                     and np.isfinite(camera_bearing_base_rad))
    if cam_valid:
        bearing = float(camera_bearing_base_rad)
        camera = np.asarray([math.sin(bearing), math.cos(bearing), 1.0,
                             np.clip(float(camera_age_s), 0.0, CAMERA_AGE_MAX_S)], dtype=np.float32)
    else:
        camera = np.asarray([0.0, 0.0, 0.0, CAMERA_AGE_MAX_S], dtype=np.float32)

    obs = np.concatenate((sectors, target, twist, command, camera,
                          np.clip(gimbal, -math.pi, math.pi))).astype(np.float32)
    if obs.shape != (OBSERVATION_DIM,) or not np.all(np.isfinite(obs)):
        raise RuntimeError("assembled observation violates the locked 40D finite contract")
    # Match the original hardware_v11 feature bounds without altering the
    # normalized actor interface or inventing values for absent sensors.
    low = np.asarray([0.0] * 24 + [-12, -12, -40, -40, 0, 0, -2, -12,
                    -0.48, -3, -1, -1, 0, 0, -math.pi, -math.pi], dtype=np.float32)
    high = np.asarray([12.0] * 24 + [12, 12, 40, 40, 1, TARGET_AGE_MAX_S, 2, 12,
                     0.48, 3, 1, 1, 1, CAMERA_AGE_MAX_S, math.pi, math.pi], dtype=np.float32)
    return np.clip(obs, low, high)


def sensor_watchdog_ready(*, scan_age_s, odom_age_s, imu_age_s,
                          max_scan_age_s=0.25, max_odom_age_s=0.15,
                          max_imu_age_s=0.15):
    """Return false for missing, stale, negative-age or non-finite sensor data."""
    ages = np.asarray([scan_age_s, odom_age_s, imu_age_s], dtype=np.float64)
    limits = np.asarray([max_scan_age_s, max_odom_age_s, max_imu_age_s], dtype=np.float64)
    return bool(np.all(np.isfinite(ages)) and np.all(ages >= 0.0) and np.all(ages <= limits))
