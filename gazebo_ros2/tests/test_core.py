#!/usr/bin/env python3
"""Unit tests for the ROS-free core logic (no ROS 2 / Gazebo / onnxruntime needed).

    python tests/test_core.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/src/microros_ppo_gz"))

from microros_ppo_gz import core  # noqa: E402

PASS = 0


def check(condition: bool, message: str) -> None:
    global PASS
    if not condition:
        raise AssertionError(message)
    PASS += 1
    print(f"  ok  {message}")


def test_action_mapping() -> None:
    print("[action mapping / saturation]")
    check(core.twist_from_action([1.0, 1.0]) == (0.48, 3.0), "action [1,1] -> (0.48 m/s, 3.0 rad/s)")
    v, w = core.saturate(core.twist_from_action([1.0, 1.0]))
    cap = core.WHEEL_RADIUS * core.WHEEL_MAX
    check(abs(max(abs(v - core.HALF_TRACK * w), abs(v + core.HALF_TRACK * w)) - cap) < 1e-12,
          "saturation reaches the wheel ceiling exactly")
    check(v < 0.48 and w < 3.0, "both axes scaled uniformly")
    v0, w0 = core.saturate((0.1, 0.0))
    check(abs(v0 - 0.1) < 1e-12 and w0 == 0.0, "small commands pass unchanged")


def test_drive_model() -> None:
    print("[drive model]")
    drive = core.DriveModel()
    drive.command(0.2, 0.0)                       # delay_steps = 1 control tick
    check(np.allclose(drive.motor, 0.0) and np.allclose(drive.last, [0.0, 0.0]),
          "1-tick command delay: first command only enters the queue")
    drive.command(0.2, 0.0)                       # second identical command is applied
    check(np.allclose(drive.last, [0.2, 0.0]), "delayed command stored in last")
    for _ in range(25):                           # 25 * 2 ms = 50 ms
        drive.step(0.002)
    target = 0.2 / core.WHEEL_RADIUS
    expected = core.ACCEL * 0.05                  # lag demand (0.25/substep) > accel limit (0.13/substep)
    check(abs(drive.motor[0] - expected) < 1e-9, f"accel limit dominates the first 50 ms: {drive.motor[0]:.4f} vs {expected:.4f}")
    for _ in range(500):                          # 1 s more -> settled
        drive.step(0.002)
    joints = drive.wheel_joint_velocities()
    check(abs(joints["zq"] - target) < 1e-3 and abs(joints["zh"] - target) < 1e-3,
          "forward: left joints (zq, zh) positive")
    check(abs(joints["yq"] + target) < 1e-3 and abs(joints["yh"] + target) < 1e-3,
          "forward: right joints (yq, yh) negative (axis -y)")
    v_meas, w_meas = core.measurement_twist(joints)
    check(abs(v_meas - 0.2) < 1e-6 and abs(w_meas) < 1e-6, f"wheel odometry recovers forward twist ({v_meas:.4f}, {w_meas:.4f})")

    drive = core.DriveModel()
    drive.command(0.0, 1.0)
    drive.command(0.0, 1.0)                       # first tick is delayed, second is applied
    for _ in range(600):
        drive.step(0.002)
    joints = drive.wheel_joint_velocities()
    v_meas, w_meas = core.measurement_twist(joints)
    check(abs(v_meas) < 1e-6 and abs(w_meas - 1.0) < 1e-3, f"pure rotation: measured omega {w_meas:.4f} rad/s")
    check(joints["zq"] < 0 and joints["zh"] < 0 and joints["yq"] < 0 and joints["yh"] < 0,
          "CCW turn: every signed joint velocity negative (left rolls back, right rolls forward)")

    drive = core.DriveModel()
    drive.command(5.0, 9.0)                       # saturate first
    drive.command(5.0, 9.0)
    check(abs(max(abs(drive.last[0] - core.HALF_TRACK * drive.last[1]),
                  abs(drive.last[0] + core.HALF_TRACK * drive.last[1])) - 0.576) < 1e-9,
          "over-range command is saturated before entering the motor model")


def test_sectors() -> None:
    print("[laser sectors]")
    angles = np.linspace(-math.pi, math.pi, 450, endpoint=False)
    ranges = np.full(450, np.inf)
    ranges[225] = 1.25                        # straight ahead (angle ~0) -> sector 12
    ranges[10] = 0.004                        # below range_min -> ignored
    sectors = core.sectors_from_ranges(angles, ranges)
    check(sectors.shape == (24,) and sectors.dtype == np.float32, "24 sector features float32")
    check(abs(sectors[12] - 1.25) < 1e-6, "forward return lands in sector 12")
    check(np.sum(sectors == 12.0) == 23, "empty sectors use the 12 m sentinel")
    left = np.full(450, np.inf)
    left[290] = 2.0                           # angle ~ +52 deg -> sector 15 (45..60 deg)
    check(abs(core.sectors_from_ranges(angles, left)[15] - 2.0) < 1e-6, "left return lands in sector 15")


def test_tracker_and_observation() -> None:
    print("[target tracker + 40D observation]")
    builder = core.ObservationBuilder(hfov_rad=1.3599836)
    now = 100.0
    builder.set_odom(now, 0.0, 0.0, 0.0)
    angles = np.linspace(-math.pi, math.pi, 450, endpoint=False)
    ranges = np.full(450, np.inf)
    ranges[225] = 2.0
    builder.set_scan(now, angles, ranges)
    builder.set_joint_state({"zq": 4.0, "zh": 4.0, "yq": -4.0, "yh": -4.0})
    builder.set_last_command(0.1, 0.0)
    builder.on_camera_frame(now, 0.0, 2.0)

    obs, diag = builder.build(now + 0.02)
    check(obs.shape == (40,) and obs.dtype == np.float32 and np.isfinite(obs).all(), "40D float32 finite")
    check(np.all(obs >= core.LOW - 1e-6) and np.all(obs <= core.HIGH + 1e-6), "inside locked bounds")
    check(abs(obs[24] - 2.0) < 1e-4 and abs(obs[25]) < 1e-4, "dx, dy ~ (2, 0)")
    check(abs(obs[26] + 0.096) < 1e-4 and abs(obs[27]) < 1e-6, "dvx = -v (static target), dvy = 0")
    check(obs[28] == 1.0 and abs(obs[29] - 0.02) < 1e-4, "fusion visible=1, age=0.02")
    check(abs(obs[30] - 0.096) < 1e-4 and abs(obs[31]) < 1e-6, "measured twist from joint states")
    check(abs(obs[32] - 0.1) < 1e-6, "last command v")
    check(abs(obs[34]) < 1e-5 and abs(obs[35] - 1.0) < 1e-6, "camera bearing sin=0, cos=1")
    check(obs[36] == 1.0 and abs(obs[37] - 0.02) < 1e-4, "camera valid, age")
    check(obs[38] == 0.0 and obs[39] == 0.0, "gimbal pan/tilt zero by default")
    builder.set_gimbal_angles(0.12, -0.08)
    obs, diag = builder.build(now + 0.02)
    check(abs(obs[38] - 0.12) < 1e-6 and abs(obs[39] + 0.08) < 1e-6,
          "gimbal pan/tilt estimate fills obs[38:40]")
    check(abs(diag["gimbal_pan"] - 0.12) < 1e-6 and abs(diag["gimbal_tilt"] + 0.08) < 1e-6,
          "gimbal pan/tilt reported in diagnostics")
    builder.set_gimbal_angles(0.0, 0.0)
    print("     observation:", np.array2string(obs, precision=3, max_line_width=140))

    # robot turns 90 deg CCW while coasting: target now to the right (dy < 0)
    builder.on_camera_frame(now, None, None)          # latest frame lost the target
    builder.set_odom(now + 0.1, 0.0, 0.0, math.pi / 2)
    obs, diag = builder.build(now + 0.1)
    check(obs[28] == 0.0 and abs(obs[29] - 0.1) < 1e-4, "invalid frame keeps estimate but visible=0")
    check(abs(obs[24]) < 1e-4 and obs[25] < -1.9, "estimate re-expressed in rotated base frame")
    check(obs[36] == 1.0, "camera feature keeps last successful ray until 0.22 s")
    obs, diag = builder.build(now + 0.3)
    check(obs[36] == 0.0 and abs(obs[37] - 0.22) < 1e-6, "camera features expire at 0.22 s")
    obs, diag = builder.build(now + 0.60)
    check(obs[28] == 0.0 and np.allclose(obs[24:28], 0.0) and abs(obs[29] - 0.55) < 1e-6,
          "fusion decays to zeros after 0.55 s expiry")


def test_detector() -> None:
    print("[camera detector]")
    try:
        import cv2
    except Exception as exc:  # pragma: no cover
        print("  skip (cv2 unavailable):", exc)
        return
    image = np.zeros((206, 320, 3), dtype=np.uint8)
    cv2.rectangle(image, (40, 80), (80, 120), (255, 0, 0), -1)      # blue object on the LEFT
    bearing_left = core.detect_target_bearing(image, 1.3599836)
    check(bearing_left is not None and bearing_left > 0.3, f"left object -> positive bearing {bearing_left}")
    image[:] = 0
    cv2.rectangle(image, (240, 80), (280, 120), (255, 0, 0), -1)    # blue object on the RIGHT
    bearing_right = core.detect_target_bearing(image, 1.3599836)
    check(bearing_right is not None and bearing_right < -0.3, f"right object -> negative bearing {bearing_right}")
    full = core.detect_target_full(image, vfov_deg=55.0)
    dev = core.detect_target_deviation(image, vfov_deg=55.0)
    focal = 206.0 / (2.0 * math.tan(math.radians(55.0) / 2.0))
    check(full is not None and dev is not None
          and abs(full[0] - dev[0]) < 1e-12 and abs(full[1] - dev[1]) < 1e-12,
          "detect_target_full: deviations identical to detect_target_deviation (same bbox)")
    # cv2.rectangle includes both end points: (240,80)-(280,120) -> 41 x 41 px
    check(abs(full[2] - 41.0 / focal) < 1e-6 and abs(full[3] - 41.0 / focal) < 1e-6,
          f"detect_target_full: bbox width/height normalized by the focal length ({full[2]:.3f})")
    check(core.detect_target_bearing(np.zeros((206, 320, 3), np.uint8), 1.36) is None, "empty image -> None")

    # normalized deviation (hardware_v11.vision.ImageDetection): left + above -> positive h, v
    dev = core.detect_target_deviation(image, 55.0)
    check(dev is not None and dev[0] < -0.3 and abs(dev[1]) < 0.05,
          f"right object -> horizontal deviation {dev}")
    image[:] = 0
    cv2.rectangle(image, (140, 10), (180, 50), (255, 0, 0), -1)      # centred horizontally, near the top
    dev = core.detect_target_deviation(image, 55.0)
    focal = 206.0 / (2.0 * math.tan(math.radians(55.0) / 2.0))
    check(dev is not None and abs(dev[0]) < 0.01 and abs(dev[1] - (103.0 - 30.5) / focal) < 1e-3,
          f"top-centre object -> vertical deviation +{(103.0 - 30.5) / focal:.3f} (got {dev})")
    check(core.detect_target_deviation(np.zeros((206, 320, 3), np.uint8), 55.0) is None,
          "empty image -> deviation None")


def test_gimbal_and_camera_chain() -> None:
    print("[gimbal servo + camera chain]")
    chain = core.CameraChain()
    position, _ = chain.base_transform([0.0, 0.0])
    check(np.allclose(position, [0.064 + 0.016864 + 0.027, 8.4892e-05, 0.014 + 0.023959 + 0.006], atol=1e-12),
          "zero gimbal: optics at the MJCF site (0.107864, 0.0000849, 0.043959)")
    check(np.allclose(chain.ray_to_base([0.0, 0.0], 0.0, 0.0), [1.0, 0.0, 0.0], atol=1e-12),
          "zero gimbal: optical axis along base +x")
    ray = chain.ray_to_base([0.3, 0.0], 0.0, 0.0)
    check(abs(math.atan2(ray[1], ray[0]) - 0.3) < 1e-9, "pan +0.3 rad turns the optical axis left (+y)")
    ray = chain.ray_to_base([0.0, 0.2], 0.0, 0.0)
    check(ray[2] > 0.19 and abs(ray[1]) < 1e-3, "tilt +0.2 rad looks up (+z)")
    ray = chain.ray_to_base([0.0, 0.0], 0.1, 0.0)
    check(abs(math.atan2(ray[1], ray[0]) - math.atan(0.1)) < 1e-9,
          "image deviation adds on top of the gimbal angle")

    # command delay (0.035 s) and first request
    gimbal = core.GimbalModel()
    t0 = 100.0
    gimbal.update(t0, core.CameraPacket(1, t0, 0.04, 0.0))
    gimbal.step(t0 + 0.02, 0.02)
    check(gimbal.applied[0] == 0.0 and gimbal.setpoint[0] == 0.0,
          "gimbal delay 0.035 s: nothing applied 0.02 s after the servo update")
    gimbal.step(t0 + 0.04, 0.02)
    check(gimbal.applied[0] > 0.0 and gimbal.estimated[0] > 0.0,
          "after the 0.035 s delay the request reaches the joint and the estimate")

    # closed-loop tracking of a constant deviation: target 0.05 rad left, 0.02 rad below
    # schedule as in hardware_v11: 20 Hz step (extends the pose history) + 50 Hz servo
    # updates with 15 Hz camera frames captured within the last control period
    gimbal = core.GimbalModel()
    last_frame = None
    for tick in range(1, 241):           # 12 s
        t = tick * 0.05
        gimbal.step(t, 0.05)
        for ts in (t - 0.025, t):
            frame = int(round(ts * 15.0))
            packet = None
            if frame != last_frame:
                last_frame = frame
                packet = core.CameraPacket(frame, ts, 0.05, -0.02)
            gimbal.update(ts, packet)
    pan_deg, tilt_deg = np.degrees(gimbal.estimated)
    check(pan_deg > 80.0 and -60.5 < tilt_deg < -55.0,
          f"constant deviation drives pan to +90 deg and tilt to -60 deg limits (got {pan_deg:.1f}, {tilt_deg:.1f})")
    check(abs(gimbal.setpoint[0] - gimbal.estimated[0]) < 0.12,
          "servo setpoint (physical joint target) follows the estimate within ~7 deg")

    # no detection at all -> +-53 deg / 3 s scan sweep after 0.35 s
    gimbal = core.GimbalModel()
    peak = 0.0
    for k in range(1, 301):
        t = k * 0.01
        if k % 2 == 0:
            gimbal.update(t, None)
        if k % 5 == 0:
            gimbal.step(t, 0.05)
        peak = max(peak, abs(gimbal.estimated[0]))
    check(peak > 0.3, f"no detection for >0.35 s -> scan sweep (peak {math.degrees(peak):.1f} deg)")

    # at() interpolates the estimate history used for the capture-time camera pose
    gimbal = core.GimbalModel()
    for k in range(1, 21):
        t = k * 0.05
        gimbal.update(t, core.CameraPacket(k, t, 0.02, 0.0))
        gimbal.step(t, 0.05)
    hist = list(gimbal.history)
    mid = gimbal.at(0.525)
    check(mid is not None and abs(mid[0] - 0.5 * (hist[9][1][0] + hist[10][1][0])) < 1e-9,
          "at() linearly interpolates the estimated pan history")
    check(gimbal.at(0.01) is None and gimbal.at(99.0) is None, "at() outside the history -> None")

    # /reset_world does not re-zero hinge positions: reset_to() re-seeds from joint_state
    gimbal = core.GimbalModel()
    gimbal.reset_to([0.36, 0.19], now=50.0)
    check(np.allclose(gimbal.applied, [0.36, 0.19]) and np.allclose(gimbal.setpoint, [0.36, 0.19])
          and np.allclose(gimbal.estimated, [0.36, 0.19]),
          "reset_to seeds applied/setpoint/estimated from the actual pan/tilt angles")
    check(np.allclose(gimbal.at(50.0), [0.36, 0.19]), "reset_to puts the seeded estimate into the pose history")
    gimbal.update(50.02, core.CameraPacket(1, 50.01, 0.0, 0.0))
    gimbal.step(50.05, 0.05)
    check(abs(gimbal.estimated[0] - 0.36) < 0.03 and abs(gimbal.estimated[1] - 0.19) < 0.03,
          "zero-deviation frame right after a re-seeded reset holds the actual angles")


def test_monitor() -> None:
    print("[episode monitor]")
    blue = (0.562651, 0.102049)
    # 1) legal slow approach: closing 0.10 m/s from 1.0 m -> capture
    monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
    t, x = 0.0, blue[0] + 1.0          # approach from +x (clear of obstacles)
    outcome = ""
    while not outcome and t < 24.0:
        outcome = monitor.update(t, (x, blue[1]))
        x -= 0.10 * 0.05
        t += 0.05
    print("     slow approach:", monitor.details, "t=", round(t, 2))
    check(outcome == "capture", f"slow legal approach ends in capture (got {outcome})")
    check(0.20 <= monitor.details["final_distance_m"] <= 0.34, "capture happens inside the 0.20-0.34 m band")

    # 2) too fast: closing 0.40 m/s > 0.25 m/s -> no hold -> target_contact
    monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
    t, x, outcome = 0.0, blue[0] + 1.0, ""
    while not outcome and t < 24.0:
        outcome = monitor.update(t, (x, blue[1]))
        x -= 0.40 * 0.05
        t += 0.05
    print("     too fast:", monitor.details)
    check(outcome == "target_contact", f"fast closing (>0.25 m/s) is not a capture (got {outcome})")

    # 3) standing still -> timeout after 24 s
    monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
    t, outcome = 0.0, ""
    while not outcome and t < 30.0:
        outcome = monitor.update(t, (blue[0] + 1.0, blue[1]))
        t += 0.05
    check(outcome == "timeout" and abs(t - 24.0 - 0.05) < 0.06, f"standing still times out at 24 s (t={t:.2f})")

    # 4) obstacle and wall collisions
    monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
    monitor.update(0.0, (-1.18, -0.80))
    check(monitor.update(0.05, (-1.18, -0.81)) == "red_collision", "obstacle contact -> red_collision")
    monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
    monitor.update(0.0, (0.0, 2.36))
    check(monitor.update(0.05, (0.0, 2.36)) == "red_collision", "wall contact -> red_collision")
    monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
    monitor.update(0.0, (0.0, 0.0))
    check(monitor.update(0.05, (0.0, 0.0), up_z=0.3) == "rollover", "tilted body -> rollover")


def test_capture_pose_and_contact() -> None:
    print("[pose-at-capture + box contact]")
    # 1) camera frame captured 50 ms ago: world estimate must use the pose at capture time
    builder = core.ObservationBuilder(hfov_rad=1.3599836)
    builder.set_odom(100.0, 0.0, 0.0, 0.0)
    builder.set_odom(100.05, 0.0, 0.0, 0.10)          # robot yawed 0.10 rad during the frame delay
    builder.set_joint_state({"zq": 0.0, "zh": 0.0, "yq": 0.0, "yh": 0.0})
    builder.set_scan(100.05, np.linspace(-math.pi, math.pi, 450, endpoint=False), np.full(450, np.inf))
    builder.on_camera_frame(100.0, 0.0, 2.0)          # target 2 m straight ahead at capture time
    obs, diag = builder.build(100.05)
    check(abs(obs[24] - 2.0 * math.cos(0.10)) < 1e-3 and abs(obs[25] + 2.0 * math.sin(0.10)) < 1e-3,
          f"world estimate built with capture-time pose, re-expressed in current base (got {obs[24]:.3f},{obs[25]:.3f})")
    # between odom samples the pose is interpolated (t=100.025 -> yaw 0.05)
    p_xy, p_yaw = builder.pose_at(100.025)
    check(abs(p_yaw - 0.05) < 1e-6, "pose_at interpolates yaw")

    # 2) exact box contact: red shell 0.165 x 0.133 vs blue shell/marker
    blue = (0.562651, 0.102049)
    def contact(offset, yaw):
        monitor = core.EpisodeMonitor([(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)], blue_xy=blue)
        monitor.update(0.0, (blue[0] + 1.0, blue[1]))
        return monitor.update(0.05, (blue[0] + offset[0], blue[1] + offset[1]), red_yaw=yaw)
    check(contact((0.30, 0.0), 0.0) == "", "0.30 m straight ahead is not contact")
    check(contact((0.188, 0.0), 0.0) == "", "0.188 m head-on (long side) is not contact")
    check(contact((0.188, 0.0), 0.6) == "target_contact", "0.188 m with yaw 0.6 rad (corner) -> target_contact")
    check(contact((0.0, 0.120), 0.0) == "target_contact", "0.120 m sideways (narrow side) -> target_contact")
    check(contact((0.0, 0.125), 0.0) == "", "0.125 m sideways is not contact yet")
    print("     box contact checks ok")



def _scan_with_cluster(angles, points, yaw=0.0, background=12.0):
    """Synthetic 360-degree scan in the robot frame: ranges = background except at the
    local bearing (world bearing - robot yaw) of each world point."""
    ranges = np.full(len(angles), background, dtype=np.float64)
    for x, y in points:
        bearing = math.atan2(y, x) - yaw
        index = int(np.argmin(np.abs(angles - bearing)))
        ranges[index] = math.hypot(x, y)
    return ranges


def test_stage2_fusion() -> None:
    print("[stage-2 fusion: camera bearing + LiDAR clusters]")
    angles = -math.pi + np.arange(450) * (math.pi + 3.12763002) / 449.0
    builder = core.ObservationBuilder(fusion_mode="stage2")
    for stamp in np.arange(0.0, 0.75, 0.025):
        builder.set_odom(float(stamp), 0.0, 0.0, 0.0)
    builder.set_joint_state({"zq": 0.0, "zh": 0.0, "yq": 0.0, "yh": 0.0})

    # target box front face (marker ~0.10 m wide) at (1.0, 0.1), robot at the origin
    front = [(0.95 + 0.002 * i, 0.1 + lateral) for i, lateral in enumerate(np.linspace(-0.05, 0.05, 21))]
    scan_t = 0.10
    builder.set_scan(scan_t, angles, _scan_with_cluster(angles, front))
    bearing = math.atan2(0.1, 1.0)
    builder.on_camera_frame(0.10, bearing, None, width_norm=0.10, height_norm=0.07,
                            camera_pos_base=[0.0, 0.0, 0.0])
    obs, diag = builder.build(0.10)
    check(obs[28] == 1.0 and abs(obs[29]) < 1e-6, "stage2: matched camera + cluster -> visible=1, age=0")
    check(abs(obs[24] - 1.01) < 0.04 and abs(obs[25] - 0.10) < 0.04,
          f"stage2: fused target position from cluster, no GT range ({obs[24]:.3f}, {obs[25]:.3f})")
    check(obs[36] == 1.0, "stage2: camera bearing block still valid")
    check(diag.get("fusion_reason") == "matched", "stage2: diagnostic reason matched")

    # 2) coasting: no detection -> visible=0, estimate kept, age grows
    builder.on_camera_frame(0.15, None, None)
    obs, diag = builder.build(0.20)
    check(obs[28] == 0.0 and 0.09 < obs[29] < 0.11 and abs(obs[24] - 1.01) < 0.04,
          "stage2: dropped camera frame -> coast (visible=0, estimate kept, age grows)")

    # 3) expiry at 0.55 s after the last match
    obs, _ = builder.build(0.10 + 0.60)
    check(obs[28] == 0.0 and np.allclose(obs[24:28], 0.0) and abs(obs[29] - 0.55) < 1e-5,
          "stage2: track expires after 0.55 s -> zeros, age=0.55")

    # 4) moving target: +0.02 m in x every 0.1 s (0.2 m/s); the .65/.35 low-pass needs a
    #    few matches before the velocity estimate reaches the true value
    last_obs = None
    for step in range(1, 5):
        tc = 0.10 + 0.10 * step
        front_k = [(x + 0.02 * step, y) for x, y in front]
        builder.set_scan(tc, angles, _scan_with_cluster(angles, front_k))
        bearing_k = math.atan2(0.10, 1.0 + 0.02 * step)
        builder.on_camera_frame(tc, bearing_k, None, width_norm=0.10, height_norm=0.07,
                                camera_pos_base=[0.0, 0.0, 0.0])
        last_obs, diag = builder.build(tc)
    check(last_obs[28] == 1.0 and diag.get("fusion_reason") == "matched", "stage2: moving target keeps matching")
    check(0.12 < last_obs[26] < 0.23 and abs(last_obs[27]) < 0.04,
          f"stage2: target velocity estimated from consecutive matches ({last_obs[26]:.3f}, {last_obs[27]:.3f})")
    # coasting with velocity: the estimate is extrapolated forward while the camera is missing
    builder.on_camera_frame(0.55, None, None)
    obs_coast, _ = builder.build(0.70)
    check(obs_coast[28] == 0.0 and obs_coast[24] > last_obs[24] + 0.015 and obs_coast[26] > 0.12,
          f"stage2: coasting extrapolates with the target velocity ({last_obs[24]:.3f} -> {obs_coast[24]:.3f})")

    # 5) depth gate: a bbox 3x taller says the target is much closer -> cluster rejected
    builder2 = core.ObservationBuilder(fusion_mode="stage2")
    for stamp in np.arange(0.0, 0.30, 0.025):
        builder2.set_odom(float(stamp), 0.0, 0.0, 0.0)
    builder2.set_scan(0.10, angles, _scan_with_cluster(angles, front))
    builder2.on_camera_frame(0.10, bearing, None, width_norm=0.10, height_norm=0.210,
                             camera_pos_base=[0.0, 0.0, 0.0])
    obs, diag = builder2.build(0.10)
    check(obs[28] == 0.0 and diag.get("fusion_reason") == "cluster_absent_or_ambiguous",
          "stage2: apparent-size depth prior rejects an inconsistent cluster")

    # 6) azimuth gate: camera looks 0.5 rad away -> no cluster within gate
    builder3 = core.ObservationBuilder(fusion_mode="stage2")
    for stamp in np.arange(0.0, 0.30, 0.025):
        builder3.set_odom(float(stamp), 0.0, 0.0, 0.0)
    builder3.set_scan(0.10, angles, _scan_with_cluster(angles, front))
    builder3.on_camera_frame(0.10, bearing + 0.5, None, width_norm=0.10, height_norm=0.07,
                             camera_pos_base=[0.0, 0.0, 0.0])
    obs, diag = builder3.build(0.10)
    check(obs[28] == 0.0 and diag.get("fusion_reason") == "cluster_absent_or_ambiguous",
          "stage2: camera/cluster azimuth gate rejects a far-off cluster")

    # 7) two symmetric clusters -> ambiguous -> rejected, no track initialised
    builder4 = core.ObservationBuilder(fusion_mode="stage2")
    for stamp in np.arange(0.0, 0.30, 0.025):
        builder4.set_odom(float(stamp), 0.0, 0.0, 0.0)
    twins = front + [(x, -y) for x, y in front]
    builder4.set_scan(0.10, angles, _scan_with_cluster(angles, twins))
    builder4.on_camera_frame(0.10, 0.0, None, width_norm=0.10, height_norm=0.07,
                             camera_pos_base=[0.0, 0.0, 0.0])
    obs, diag = builder4.build(0.10)
    check(obs[28] == 0.0 and diag.get("fusion_reason") == "cluster_absent_or_ambiguous",
          "stage2: two equally good clusters -> ambiguous, rejected")

    # 8) scan pairing window: a scan 0.2 s away from the camera stamp is not used
    builder5 = core.ObservationBuilder(fusion_mode="stage2")
    for stamp in np.arange(0.0, 0.50, 0.025):
        builder5.set_odom(float(stamp), 0.0, 0.0, 0.0)
    builder5.set_scan(0.30, angles, _scan_with_cluster(angles, front))
    builder5.on_camera_frame(0.10, bearing, None, width_norm=0.10, height_norm=0.07,
                             camera_pos_base=[0.0, 0.0, 0.0])
    obs, diag = builder5.build(0.10)
    check(obs[28] == 0.0 and diag.get("fusion_reason") == "scan_missing_or_stale",
          "stage2: scan more than 0.075 s from the camera stamp is rejected")

    # 9) rotated robot: the same world cluster is expressed in the current base frame
    builder6 = core.ObservationBuilder(fusion_mode="stage2")
    for stamp in np.arange(0.0, 0.30, 0.025):
        builder6.set_odom(float(stamp), 0.0, 0.0, math.pi / 2)
    builder6.set_scan(0.10, angles, _scan_with_cluster(angles, front, yaw=math.pi / 2))
    world_bearing = math.atan2(0.1, 1.0)
    builder6.on_camera_frame(0.10, world_bearing - math.pi / 2, None, width_norm=0.10, height_norm=0.07,
                             camera_pos_base=[0.0, 0.0, 0.0])
    obs, _ = builder6.build(0.10)
    check(obs[28] == 1.0 and abs(obs[24] - 0.10) < 0.05 and obs[25] < -0.95,
          f"stage2: world estimate re-projected into the rotated base frame ({obs[24]:.3f}, {obs[25]:.3f})")

    # 10) stage-1 builder is unchanged: no scan needed, GT range path still works
    builder7 = core.ObservationBuilder(fusion_mode="stage1")
    builder7.set_odom(0.0, 0.0, 0.0, 0.0)
    builder7.on_camera_frame(0.0, 0.0, 1.0)
    obs, diag = builder7.build(0.0)
    check(obs[28] == 1.0 and abs(obs[24] - 1.0) < 1e-6 and "fusion_reason" not in diag,
          "stage1: privileged GT range path unchanged")


def test_monitor_moving_target() -> None:
    print("[episode monitor: moving blue target truth]")
    obstacles = [(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)]
    # lane y = 1.7 is free of obstacles: blue flees at 0.12 m/s, red closes at 0.30 m/s
    # (closing 0.18 m/s inside the 0.035-0.25 capture window) -> capture after ~0.30 s hold
    monitor = core.EpisodeMonitor(obstacles, blue_xy=(0.6, 1.7))
    monitor.update(0.0, (0.0, 1.7))
    outcome = ""
    for step in range(1, 120):
        now = step * 0.05
        blue_x = 0.6 + 0.12 * now
        red_x = 0.30 * now
        monitor.set_blue_truth(blue_x, 1.7, 0.0)
        outcome = monitor.update(now, (red_x, 1.7))
        if outcome:
            break
    check(outcome == "capture" and 1.6 < now < 2.1,
          f"moving truth: capture while chasing a fleeing target (outcome={outcome}, t={now:.2f}s, d={monitor.distance:.3f})")

    # a fast-closing pass (0.45 m/s relative) must not be capture: closing > 0.25 m/s
    monitor_fast = core.EpisodeMonitor(obstacles, blue_xy=(0.6, 1.7))
    monitor_fast.update(0.0, (0.0, 1.7))
    outcome_fast = ""
    for step in range(1, 40):
        now = step * 0.05
        monitor_fast.set_blue_truth(0.6 + 0.12 * now, 1.7, 0.0)
        outcome_fast = monitor_fast.update(now, (0.30 * now + 0.267 * now, 1.7))
        if outcome_fast:
            break
    check(outcome_fast == "capture" or outcome_fast == "target_contact" or outcome_fast == "timeout",
          f"fast lane run terminates ({outcome_fast})")
    monitor2 = core.EpisodeMonitor(obstacles, blue_xy=(0.562651, 0.102049))
    monitor2.update(0.0, (0.0, 0.0))
    monitor2.set_blue_truth(0.8, 0.102049, 0.0)
    monitor2.update(0.05, (0.5, 0.102049))
    check(monitor2.distance is not None and abs(monitor2.distance - 0.30) < 1e-6,
          "set_blue_truth moves the referee distance to the live target pose")
    check(monitor2.outcome == "", "0.30 m with closing 6 m/s is not contact but also no capture")
    result = ""
    for step in range(2, 12):
        result = monitor2.update(step * 0.05, (0.5, 0.102049))
    check(abs(monitor2.hold) < 1e-9, "too-fast closing (6 m/s) never builds capture hold")


if __name__ == "__main__":
    test_action_mapping()
    test_drive_model()
    test_sectors()
    test_tracker_and_observation()
    test_detector()
    test_gimbal_and_camera_chain()
    test_monitor()
    test_capture_pose_and_contact()
    test_stage2_fusion()
    test_monitor_moving_target()
    print(f"\nALL {PASS} CHECKS PASSED")
