"""ROS-free core logic for the Gazebo + ONNX closed-loop verification.

Everything in this module is plain NumPy (OpenCV only inside the image detector)
so it can be unit-tested on any machine without ROS 2 / Gazebo:

* DriveModel        - faithful copy of envs/drive.py (saturation, 1-tick delay,
                      first-order wheel lag, accel/brake limits, wheel ceiling)
* sectors_from_ranges / measurement_twist - LaserScan -> 24 sector features
* TargetTracker     - Stage-1 tracker: stationary blue target, camera bearing + GT range
* FusionTracker     - Stage-2 tracker: camera bearing + LiDAR point clusters
                      (port of hardware_v11.fusion.Fusion; non-privileged range, moving target)
* ObservationBuilder- assembles the locked 40-dim hardware_v11 observation (stage1 / stage2)
* EpisodeMonitor    - capture / collision / timeout rules from envs/pursuit_env.py
* detect_target_deviation / detect_target_bearing / detect_target_full - HSV blob detector
                      matching hardware_v11 fast vision (normalized deviation + bbox size)
* CameraChain       - 2-axis gimbal camera geometry (hardware_v11.model.CameraChain)
* GimbalModel       - hardware_v11.control.Gimbal("track") replica (obs[38:40])
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

OBS_DIM = 40
SECTOR_COUNT = 24
SECTOR_MAX_M = 12.0
TARGET_AGE_MAX_S = 0.55
CAMERA_AGE_MAX_S = 0.22

# --- Stage-2 fusion constants (hardware_v11/configs/sensor_timing.yaml + fusion.py) --------
FUSION_SCAN_SLOP_S = 0.075      # Gazebo LaserScan is instantaneous: |t_scan - t_cam| pairing window
FUSION_CLUSTER_MIN_M = 0.012    # candidate cluster width (target marker is ~0.10-0.17 m wide)
FUSION_CLUSTER_MAX_M = 0.29
FUSION_SEGMENT_GAP_M = 0.11     # range discontinuity that splits one scan into clusters
FUSION_SCALE_DEPTH_M = 0.070    # marker height: apparent-size depth prior = 0.070 / bbox_h_norm
FUSION_MIN_HEIGHT_NORM = 0.008
FUSION_DEPTH_RATIO = (0.38, 2.0)  # cluster depth must lie in this multiple of the prior
FUSION_AZ_MIN_RAD = 0.050       # camera/cluster azimuth gate = max(0.050, 0.6 * bbox_w_norm)
FUSION_SCORE_SCALE_MIN = 0.06
FUSION_SCORE_MARGIN = 0.12      # reject ambiguous scans (second-best within 0.12 of the best)
FUSION_TARGET_RADIUS_M = 0.06   # cluster centre = surface + 0.06 m along the gated bearing
FUSION_MAX_TARGET_SPEED = 0.60  # m/s, estimated target velocity clip
FUSION_MIN_DEPTH_M = 0.02
FUSION_VELOCITY_DT_S = 0.025    # minimum dt before a new match updates the target velocity

# locked physical constants (configs/action_spec.json, envs/drive.py)
V_MAX = 0.48
OMEGA_MAX = 3.0
WHEEL_RADIUS = 0.024
HALF_TRACK = 0.115
WHEEL_MAX = 24.0
ACCEL = 65.0
BRAKE = 95.0
TAU = 0.065
DELAY_STEPS = 1
BIAS = 1.0

# joint order used by envs: ("zq", "zh", "yq", "yh") -> signs (+1, +1, -1, -1)
JOINT_ORDER = ("zq", "zh", "yq", "yh")
JOINT_SIGNS = np.array([1.0, 1.0, -1.0, -1.0])

# 40D observation bounds (hardware_v11/configs/observation_spec.json)
LOW = np.array([0.0] * 24 + [-12.0, -12.0, -40.0, -40.0, 0.0, 0.0, -2.0, -12.0, -0.48, -3.0,
                             -1.0, -1.0, 0.0, 0.0, -math.pi, -math.pi], dtype=np.float32)
HIGH = np.array([12.0] * 24 + [12.0, 12.0, 40.0, 40.0, 1.0, TARGET_AGE_MAX_S, 2.0, 12.0, 0.48, 3.0,
                              1.0, 1.0, 1.0, CAMERA_AGE_MAX_S, math.pi, math.pi], dtype=np.float32)

# --- evaluation geometry (approximations of the MuJoCo contact pairs) -------
ARENA_HALF = 2.43
RED_RADIUS = 0.083            # red_shell half-x (inscribed-ish, used for walls/obstacles only)
# real collision footprint of the red shell box (models/microros_red/model.sdf):
#   size 0.1651 x 0.1330, centre offset (+0.00195, 0) in the base frame
RED_BOX_HALF = (0.08255, 0.0665)
RED_BOX_OFFSET = (0.00195, 0.0)
# blue target colliders (models/blue_target/model.sdf): shell + marker (both collide)
BLUE_BOX_HALVES = ((0.087, 0.056), (0.045, 0.05))
CAPTURE_MIN_M = 0.20
CAPTURE_MAX_M = 0.34
CAPTURE_HOLD_S = 0.30
CAPTURE_MAX_CLOSING_MPS = 0.25
CAPTURE_MIN_PROGRESS_MPS = 0.035
EPISODE_SECONDS = 24.0


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


# --------------------------------------------------------------------------- #
# action -> wheel velocities
# --------------------------------------------------------------------------- #
def twist_from_action(action) -> tuple[float, float]:
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
    return float(a[0] * V_MAX), float(a[1] * OMEGA_MAX)


def saturate(command) -> np.ndarray:
    """Uniform scale so |v +/- half_track*omega| <= radius*wheel_max (deployment.action_adapter)."""
    v, omega = float(command[0]), float(command[1])
    differential = omega * HALF_TRACK
    peak = max(abs(v - differential), abs(v + differential))
    return np.asarray([v, omega]) / max(1.0, peak / (WHEEL_RADIUS * WHEEL_MAX))


class DriveModel:
    """Software replica of envs/drive.py (red car only).

    Times are consistent with the MuJoCo model: the drive is stepped every
    physics substep (2 ms) and accepts one new command per control tick (50 ms).
    Wheel velocities are expressed in the *joint* sign convention used by the
    MJCF/SDF axes: zq, zh (+y axis) = left side, yq, yh (-y axis) = right side.
    """

    def __init__(self, bias: float = BIAS):
        self.bias = float(bias)
        self.reset()

    def reset(self) -> None:
        self.queue = deque(np.zeros(2) for _ in range(DELAY_STEPS))
        self.last = np.zeros(2)       # delayed, saturated (v, omega) command
        self.target = np.zeros(4)     # wheel speed targets in "physical" sign (left,left,right,right)
        self.motor = np.zeros(4)

    def command(self, v: float, omega: float) -> None:
        """One control tick: apply saturation, 1-tick delay and update wheel targets."""
        self.queue.append(saturate([v, omega]))
        self.last = np.asarray(self.queue.popleft(), dtype=np.float64)
        v_d, omega_d = self.last
        differential = HALF_TRACK * omega_d
        # order (zq, zh, yq, yh): indices 0,1 = left (+y), 2,3 = right (-y)
        self.target = np.repeat([v_d - differential, v_d + differential], 2) / WHEEL_RADIUS

    def step(self, dt: float = 0.002) -> None:
        """Advance the first-order wheel-lag model by one physics substep."""
        error = self.target - self.motor
        limit = np.where(self.motor * error < 0, BRAKE, ACCEL)
        change = error * -math.expm1(-dt / TAU)
        self.motor = self.motor + np.clip(change, -limit * dt, limit * dt)

    def wheel_joint_velocities(self) -> dict:
        """Signed joint velocities (rad/s) in MJCF/SDF axis convention, by joint name."""
        motor = np.clip(self.motor * self.bias, -WHEEL_MAX, WHEEL_MAX)
        signed = JOINT_SIGNS * motor       # (zq, zh, yq, yh)
        return {name: float(signed[index]) for index, name in enumerate(JOINT_ORDER)}

    def physical_wheel_speeds(self) -> tuple[float, float]:
        """(left, right) forward wheel speeds in rad/s (positive = roll forward)."""
        motor = np.clip(self.motor * self.bias, -WHEEL_MAX, WHEEL_MAX)
        return float(motor[0]), float(motor[2])


# --------------------------------------------------------------------------- #
# LaserScan -> sector features / measured twist
# --------------------------------------------------------------------------- #
def sectors_from_ranges(angles, ranges, range_min: float = 0.03, range_max: float = 12.0) -> np.ndarray:
    """Minimum valid range per 15-degree sector, centred at -180 deg, x-forward frame."""
    angles = np.asarray(angles, dtype=np.float64)
    ranges = np.asarray(ranges, dtype=np.float64)
    sectors = np.full(SECTOR_COUNT, SECTOR_MAX_M, dtype=np.float32)
    valid = np.isfinite(angles) & np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
    if valid.any():
        indices = np.floor(((np.mod(angles[valid] + math.pi, 2 * math.pi)) * SECTOR_COUNT) / (2 * math.pi)).astype(int)
        indices = np.clip(indices, 0, SECTOR_COUNT - 1)
        np.minimum.at(sectors, indices, np.minimum(ranges[valid], SECTOR_MAX_M).astype(np.float32))
    return sectors


def measurement_twist(joint_velocities: dict) -> tuple[float, float]:
    """Wheel-odometry body twist (v m/s, omega rad/s) from JointState velocity fields.

    Missing joints fall back to zero. Joint signs: zq, zh about +y (left side),
    yq, yh about -y (right side).
    """
    def vel(name: str) -> float:
        value = joint_velocities.get(name, 0.0)
        return float(value) if value is not None and math.isfinite(value) else 0.0

    left = 0.5 * (vel("zq") + vel("zh"))
    right = -0.5 * (vel("yq") + vel("yh"))
    v = WHEEL_RADIUS * 0.5 * (left + right)
    omega = WHEEL_RADIUS * (right - left) / (2.0 * HALF_TRACK)
    return v, omega


# --------------------------------------------------------------------------- #
# pan/tilt tracking gimbal + camera chain (hardware_v11.control.Gimbal "track")
# --------------------------------------------------------------------------- #
GIMBAL_JOINT_NAMES = ("pan", "tilt")
# hardware_v11/configs/sensor_timing.yaml -> "servo"
GIMBAL_ZERO_CMD_DEG = np.array([0.0, -60.0])
GIMBAL_COMMAND_LIMITS_DEG = np.array([[-90.0, 90.0], [-90.0, 20.0]])
GIMBAL_TRAVEL_DEG = np.array([[-90.0, 90.0], [-60.0, 30.0]])
GIMBAL_CMD_TO_JOINT_SIGN = np.array([1.0, -1.0])
GIMBAL_SPEED_DEG_S = 125.0
GIMBAL_TAU_S = 0.090
GIMBAL_ESTIMATED_TAU_S = 0.105
GIMBAL_DEADBAND_DEG = 0.6
GIMBAL_BACKLASH_DEG = 0.8
GIMBAL_DELAY_S = 0.035
GIMBAL_KP_DEG = 45.0
GIMBAL_KD_DEG = 0.4
GIMBAL_SCAN_DEG = 53.0
GIMBAL_SCAN_PERIOD_S = 3.0
GIMBAL_JOINT_SPEED_RAD_S = math.radians(GIMBAL_SPEED_DEG_S)
# L6 spawn sample gimbal state (rollout_audit.json / hardware_v11 spawn): pan, tilt (rad)
GIMBAL_SPAWN_RAD = np.array([-0.007530603549132903, -0.03510065285126908])


def slew(current, target, dt: float, tau: float, max_speed: float):
    """hardware_v11.control.slew: first-order approach with a speed ceiling."""
    return current + np.clip((target - current) * -math.expm1(-dt / tau),
                             -dt * max_speed, dt * max_speed)


def _axis_rotation(axis, theta: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    wedge = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(theta) * wedge + (1.0 - math.cos(theta)) * (wedge @ wedge)


class CameraChain:
    """2-axis gimbal camera geometry (hardware_v11.model.CameraChain, MJCF values).

    pan   : base_link -> jq1_Link at (0.064, 0, 0.014), axis +z
    tilt  : jq1_Link  -> jq2_Link at (0.016864, 8.4892e-05, 0.023959), axis ~ -y
    optics: jq2_Link  -> camera at (0.027, 0, 0.006); optical axis = link +x, up = +z
            (SDF <sensor type="camera"> sits on jq2_Link with zero rotation, same frame)
    """

    PAN_ORIGIN = np.array([0.064, 0.0, 0.014])
    TILT_ORIGIN = np.array([0.016864, 8.4892e-05, 0.023959])
    OPTICS = np.array([0.027, 0.0, 0.006])
    PAN_AXIS = np.array([0.0, 0.0, 1.0])
    TILT_AXIS = np.array([0.0037845, -0.99999, 0.0])

    def base_transform(self, angles):
        """Return (optics position, rotation matrix) in the base frame for [pan, tilt]."""
        pan = _axis_rotation(self.PAN_AXIS, float(angles[0]))
        tilt = pan @ _axis_rotation(self.TILT_AXIS, float(angles[1]))
        position = self.PAN_ORIGIN + pan @ self.TILT_ORIGIN + tilt @ self.OPTICS
        return position, tilt

    def ray_to_base(self, angles, horizontal: float, vertical: float) -> np.ndarray:
        """Unit optical ray in the base frame for normalized image deviations."""
        _, tilt = self.base_transform(angles)
        ray = tilt @ np.array([1.0, float(horizontal), float(vertical)], dtype=np.float64)
        return ray / np.linalg.norm(ray)


class CameraPacket:
    """One successful camera detection as seen by the gimbal controller.

    ``width`` / ``height`` are the detection bbox size normalized by the focal length
    (pixels / f, the same units as hardware_v11.vision.ImageDetection); the Stage-2
    fusion uses them for the apparent-size depth prior and the azimuth gate.
    """

    __slots__ = ("sequence_id", "sample_timestamp", "horizontal", "vertical", "width", "height")

    def __init__(self, sequence_id: int, sample_timestamp: float, horizontal: float, vertical: float,
                 width: float = 0.0, height: float = 0.0):
        self.sequence_id = int(sequence_id)
        self.sample_timestamp = float(sample_timestamp)
        self.horizontal = float(horizontal)
        self.vertical = float(vertical)
        self.width = float(width)
        self.height = float(height)


class GimbalModel:
    """hardware_v11.control.Gimbal in "track" mode (2-axis camera gimbal).

    Mirrors the training-timing pipeline:
      * ``update(now, packet)`` at the servo rate (50 Hz) with the latest valid
        detection (or ``None`` when stale / nothing detected); the same
        sequence_id is ignored twice, and after 0.35 s without a detection the
        gimbal falls back to the +-53 deg / 3 s scan sweep;
      * ``step(now, dt)`` once per policy tick (20 Hz) with the policy dt:
        delay -> deadband/backlash -> slew-limited setpoint/estimated.

    ``estimated`` is the 2D [pan, tilt] (rad, joint space) that goes into
    obs[38:40]; ``setpoint`` is the position target the Gazebo joints follow.
    """

    def __init__(self) -> None:
        self.zero = GIMBAL_ZERO_CMD_DEG.copy()
        self.limits = GIMBAL_COMMAND_LIMITS_DEG.copy()
        self.travel = GIMBAL_TRAVEL_DEG.copy()
        self.sign = GIMBAL_CMD_TO_JOINT_SIGN.copy()
        self.speed = math.radians(GIMBAL_SPEED_DEG_S)
        self.reset()

    def reset(self) -> None:
        self.pending = deque()
        self.request = self.zero.copy()
        self.applied = np.zeros(2)
        self.setpoint = np.zeros(2)
        self.estimated = np.zeros(2)
        self.backlash_center = np.zeros(2)
        self.previous = None
        self.last_detection = None
        self.history = deque(maxlen=350)

    def reset_to(self, angles, now: float | None = None) -> None:
        """Reset to known physical joint angles (e.g. after /reset_world).

        Gazebo Classic's /reset_world puts links back at the spawn pose but does
        not re-zero hinge positions, so the pan/tilt joints keep their last angles
        between episodes. Seeding applied/setpoint/estimated/backlash from the
        actual joint state (instead of zero) keeps the camera pose used for the
        image bearing and obs[38:40] consistent with the simulator.
        """
        self.reset()
        a = np.asarray(angles, dtype=np.float64).reshape(2)
        self.applied = a.copy()
        self.setpoint = a.copy()
        self.estimated = a.copy()
        self.backlash_center = a.copy()
        self.request = self.zero + self.sign * np.degrees(a)
        if now is not None:
            self.history.append((float(now), self.estimated.copy()))

    def update(self, now: float, packet) -> None:
        now = float(now)
        if packet is not None and packet.sequence_id != self.last_detection:
            deviation = np.array([packet.horizontal, packet.vertical], dtype=np.float64)
            derivative = np.zeros(2)
            if self.previous is not None:
                dt = float(packet.sample_timestamp) - self.previous[0]
                if 0.0 < dt < 0.25:
                    derivative = (deviation - self.previous[1]) / dt
            captured = self.at(packet.sample_timestamp)
            if captured is not None:
                anchor = np.degrees(captured)
                correction = GIMBAL_KP_DEG * deviation + GIMBAL_KD_DEG * derivative
                self.request = self.zero + self.sign * (anchor + correction)
            self.previous = (float(packet.sample_timestamp), deviation)
            self.last_detection = packet.sequence_id
        elif packet is None and now > 0.35 and (self.previous is None or now - self.previous[0] > 0.35):
            self.request = self.zero + np.array(
                [GIMBAL_SCAN_DEG * math.sin(2.0 * math.pi * now / GIMBAL_SCAN_PERIOD_S), 0.0])
        self.request = np.clip(self.request, self.limits[:, 0], self.limits[:, 1])
        angles = np.clip((np.rint(self.request) - self.zero) * self.sign,
                         self.travel[:, 0], self.travel[:, 1])
        self.pending.append((now + GIMBAL_DELAY_S, np.radians(angles)))

    def step(self, now: float, dt: float) -> None:
        now, dt = float(now), float(dt)
        while self.pending and self.pending[0][0] <= now + 1e-10:
            self.applied = self.pending.popleft()[1]
        dead = math.radians(GIMBAL_DEADBAND_DEG)
        backlash = math.radians(GIMBAL_BACKLASH_DEG) / 2.0
        requested = np.where(np.abs(self.applied - self.backlash_center) > dead,
                             self.applied, self.backlash_center)
        self.backlash_center = np.clip(self.backlash_center,
                                       requested - backlash, requested + backlash)
        self.setpoint = slew(self.setpoint, self.backlash_center, dt, GIMBAL_TAU_S, self.speed)
        self.estimated = slew(self.estimated, self.applied, dt, GIMBAL_ESTIMATED_TAU_S, self.speed)
        self.history.append((now, self.estimated.copy()))

    def at(self, stamp: float):
        """Interpolated estimated [pan, tilt] at a past timestamp (None if outside history)."""
        if not self.history:
            return np.zeros(2)
        t = np.array([sample[0] for sample in self.history])
        a = np.array([sample[1] for sample in self.history])
        stamp = float(stamp)
        if stamp < t[0] - 1e-9 or stamp > t[-1] + 1e-9:
            return None
        return np.array([np.interp(stamp, t, a[:, 0]), np.interp(stamp, t, a[:, 1])])


# --------------------------------------------------------------------------- #
# camera detector
# --------------------------------------------------------------------------- #
def _detect_target_box(image_bgr, hsv_low=(90, 75, 40), hsv_high=(137, 255, 255),
                       min_area_px: float = 4.0):
    """Largest blue blob as (x, y, w, h) bounding box, or None (hardware_v11 fast vision)."""
    import cv2

    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        return None
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.asarray(hsv_low, np.uint8), np.asarray(hsv_high, np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(contour)) < float(min_area_px):
        return None
    return tuple(int(v) for v in cv2.boundingRect(contour))


def detect_target_deviation(image_bgr, vfov_deg: float = 55.0, hsv_low=(90, 75, 40),
                            hsv_high=(137, 255, 255), min_area_px: float = 4.0):
    """Normalized pixel deviation of the target (hardware_v11.vision.ImageDetection).

    Returns ``(horizontal, vertical)`` or ``None`` when the target is not visible:
      horizontal = (W/2 - cx) / f   > 0 when the target is LEFT of the image centre
      vertical   = (H/2 - cy) / f   > 0 when the target is ABOVE the image centre
      f = H / (2 tan(vfov/2))       (the same focal length in pixels for both axes)
    These are exactly the numbers the training gimbal controller consumes and the
    components of the optical ray [1, horizontal, vertical].
    """
    box = _detect_target_box(image_bgr, hsv_low=hsv_low, hsv_high=hsv_high, min_area_px=min_area_px)
    if box is None:
        return None
    height, width = image_bgr.shape[:2]
    x, y, w, h = box
    focal = height / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))
    return ((width / 2.0 - (x + w / 2.0)) / focal,
            (height / 2.0 - (y + h / 2.0)) / focal)


def detect_target_full(image_bgr, vfov_deg: float = 55.0, hsv_low=(90, 75, 40),
                       hsv_high=(137, 255, 255), min_area_px: float = 4.0):
    """Detector output with bbox size: ``(horizontal, vertical, width_norm, height_norm)``.

    horizontal / vertical are the normalized pixel deviations of detect_target_deviation;
    width_norm = w_px / f and height_norm = h_px / f use the same focal length
    f = H / (2 tan(VFOV/2)), matching hardware_v11.vision.ImageDetection.width/height.
    Returns None when no blue blob passes the HSV band / min area.
    """
    box = _detect_target_box(image_bgr, hsv_low=hsv_low, hsv_high=hsv_high, min_area_px=min_area_px)
    if box is None:
        return None
    height, width = image_bgr.shape[:2]
    x, y, w, h = box
    focal = height / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))
    return ((width / 2.0 - (x + w / 2.0)) / focal,
            (height / 2.0 - (y + h / 2.0)) / focal,
            float(w) / focal,
            float(h) / focal)


def detect_target_bearing(image_bgr, hfov_rad: float, hsv_low=(90, 75, 40), hsv_high=(137, 255, 255),
                          min_area_px: float = 4.0):
    """Return target bearing in the camera frame (rad, +left), or None if not detected.

    Equivalent to atan(horizontal) of detect_target_deviation for a camera whose
    optical axis is the base +x axis (fixed camera, no gimbal pan).
    """
    import cv2

    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        return None
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.asarray(hsv_low, np.uint8), np.asarray(hsv_high, np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(contour)) < float(min_area_px):
        return None
    moments = cv2.moments(contour)
    if moments["m00"] <= 0:
        return None
    cx = moments["m10"] / moments["m00"]
    fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
    return math.atan2(width / 2.0 - cx, fx)      # +bearing = left of image centre


# --------------------------------------------------------------------------- #
# target tracking (fusion-like, stationary blue target)
# --------------------------------------------------------------------------- #
class TargetTracker:
    """Replicates hardware_v11.fusion.Fusion semantics for a stationary target.

    * Every camera frame either re-locks the target (valid=True) or marks the
      last frame invalid (valid=False) while keeping the previous estimate.
    * The published fusion state survives up to TARGET_AGE_MAX_S (0.55 s) after
      the last successful detection, then decays to zeros / age 0.55.
    * Position is kept in the world frame and re-expressed in the current base
      frame on every observation (accounts for robot motion while coasting).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.world_xy = None
        self.timestamp = None
        self.valid = False

    def on_camera_frame(self, capture_time: float, red_xy, red_yaw: float, measured_xy) -> None:
        if measured_xy is None:
            self.valid = False
            return
        world = np.asarray(red_xy, dtype=np.float64) + rotation(red_yaw) @ np.asarray(measured_xy, dtype=np.float64)
        self.world_xy = world
        self.timestamp = float(capture_time)
        self.valid = True

    def features(self, now: float, red_xy, red_yaw: float, v: float, omega: float) -> np.ndarray:
        if self.world_xy is None or self.timestamp is None:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, TARGET_AGE_MAX_S], dtype=np.float32)
        age = float(now - self.timestamp)
        if age >= TARGET_AGE_MAX_S or age < 0.0:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, TARGET_AGE_MAX_S], dtype=np.float32)
        rel = rotation(red_yaw).T @ (self.world_xy - np.asarray(red_xy, dtype=np.float64))
        # d(rel)/dt for a stationary target: -R(-yaw) * v_robot_at_target
        dvx = -v + omega * rel[1]
        dvy = -omega * rel[0]
        return np.array([rel[0], rel[1], dvx, dvy, float(self.valid), age], dtype=np.float32)


class FusionTracker:
    """Stage-2 non-privileged tracker: camera bearing + LiDAR point clusters.

    Port of hardware_v11.fusion.Fusion (L6 static target) extended to a moving target:
      * every camera detection is paired with the closest 360-degree scan
        (|t_scan - t_cam| <= FUSION_SCAN_SLOP_S);
      * scan points are rotated/translated to the world with the base pose at the scan
        stamp, split into contiguous clusters (gap > 0.11 m), and gated by
        - cluster width 0.012-0.29 m,
        - camera/cluster azimuth error <= max(0.050, 0.6 * bbox_width_norm),
        - cluster depth inside 0.38x-2x the apparent-size depth prior 0.070 / bbox_height_norm;
      * the best unique cluster (second-best must be >= 0.12 score behind) yields the
        target position; consecutive matches estimate the target velocity
        (clipped to 0.60 m/s, low-pass .65/.35); ambiguous scans are rejected;
      * with no fresh match the last estimate coasts for <= 0.55 s (valid=0, age grows).
    """

    def __init__(self, max_target_speed: float = FUSION_MAX_TARGET_SPEED) -> None:
        self.max_target_speed = float(max_target_speed)
        self.reset()

    def reset(self) -> None:
        self.position = None
        self.velocity = np.zeros(2, dtype=np.float64)
        self.timestamp = None
        self.valid = False
        self.pair = None
        self.reason = "waiting"
        self.last_debug = {}

    def update(self, tc: float, bearing_world: float, origin_world, width_norm: float,
               height_norm: float, scan, pose_at) -> None:
        """Fuse one camera detection with the paired scan.

        tc               : camera capture time (s)
        bearing_world    : target azimuth from the captured optical ray (rad, world frame)
        origin_world     : camera optical centre on the ground plane (world xy, m)
        width_norm/height_norm : detection bbox size normalized by the focal length
        scan             : ``(stamp, angles_rad, ranges_m)`` or None
        pose_at(stamp)   : -> ``(np.array([x, y]), yaw)`` at a past timestamp (or None)
        """
        if scan is None:
            self.valid = False
            self.reason = "scan_missing_or_stale"
            self.last_debug = {"why": "no_scan_in_window"}
            return
        scan_stamp, angles, ranges = scan
        scan_stamp = float(scan_stamp)
        if abs(scan_stamp - float(tc)) > FUSION_SCAN_SLOP_S:
            self.valid = False
            self.reason = "scan_missing_or_stale"
            self.last_debug = {"why": "scan_too_far", "gap": round(scan_stamp - float(tc), 4)}
            return
        pair = (round(float(tc), 6), round(scan_stamp, 6))
        if pair == self.pair:
            return                                   # this (camera frame, scan) was already fused
        pose_scan = pose_at(scan_stamp)
        if pose_scan is None:
            self.valid = False
            self.reason = "pose_missing"
            return
        self.pair = pair
        self.valid = False
        xy_scan, yaw_scan = pose_scan
        debug = {"tc": round(float(tc), 4), "scan": round(scan_stamp, 4)}
        self.last_debug = debug
        angles = np.asarray(angles, dtype=np.float64)
        ranges = np.asarray(ranges, dtype=np.float64)
        valid = np.isfinite(angles) & np.isfinite(ranges) & (ranges >= 0.03) & (ranges <= 12.0)
        index = np.flatnonzero(valid)
        debug["n_valid"] = int(index.size)
        if index.size < 2:
            self.reason = "point_time_or_no_range"
            return
        local = np.column_stack([ranges[index] * np.cos(angles[index]),
                                 ranges[index] * np.sin(angles[index])])
        cos_s, sin_s = math.cos(yaw_scan), math.sin(yaw_scan)
        world = np.column_stack([xy_scan[0] + cos_s * local[:, 0] - sin_s * local[:, 1],
                                 xy_scan[1] + sin_s * local[:, 0] + cos_s * local[:, 1]])
        # contiguous clusters: break where consecutive scan points jump > 0.11 m
        gaps = np.linalg.norm(np.diff(world, axis=0), axis=1) > FUSION_SEGMENT_GAP_M
        segments = np.split(np.arange(index.size), np.flatnonzero(gaps) + 1)
        # a 360-degree sweep wraps: merge the last and first cluster when both ends are valid
        if (len(segments) > 1 and valid[0] and valid[-1]
                and np.linalg.norm(world[0] - world[-1]) < FUSION_SEGMENT_GAP_M):
            segments = [np.r_[segments[-1], segments[0]], *segments[1:-1]]

        scale_depth = FUSION_SCALE_DEPTH_M / max(float(height_norm), FUSION_MIN_HEIGHT_NORM)
        debug["scale"] = round(scale_depth, 3)
        debug["n_seg"] = int(len(segments))
        origin = np.asarray(origin_world, dtype=np.float64).reshape(2)
        debug["origin"] = [round(float(origin[0]), 3), round(float(origin[1]), 3)]
        debug["bearing"] = round(float(bearing_world), 3)
        prior = (self.position is not None and self.timestamp is not None
                 and 0.0 <= float(tc) - self.timestamp < TARGET_AGE_MAX_S)
        delta = scan_stamp - float(tc)
        candidates = []
        notes = []
        for member in segments:
            if member.size < 2:
                continue
            points = world[member]
            width = float(np.linalg.norm(np.ptp(points, axis=0)))
            if not (FUSION_CLUSTER_MIN_M < width < FUSION_CLUSTER_MAX_M):
                continue
            note = {"w": round(width, 3)}
            aligned = points - self.velocity * delta if prior else points
            surface = np.median(aligned, axis=0)
            vector = surface - origin
            depth = float(np.linalg.norm(vector))
            if depth < FUSION_MIN_DEPTH_M:
                continue
            offset = wrap(math.atan2(vector[1], vector[0]) - float(bearing_world))
            azimuth_error = abs(offset)
            note.update(depth=round(depth, 3), az=round(azimuth_error, 3),
                        az_at=round(math.atan2(vector[1], vector[0]), 3))
            notes.append(note)
            if azimuth_error > max(FUSION_AZ_MIN_RAD, float(width_norm) * 0.6):
                note["rej"] = "az"
                continue
            if not (FUSION_DEPTH_RATIO[0] * scale_depth <= depth <= FUSION_DEPTH_RATIO[1] * scale_depth):
                note["rej"] = "depth"
                continue
            angle = float(bearing_world) + 0.25 * offset
            centre = origin + (depth + FUSION_TARGET_RADIUS_M) * np.array([math.cos(angle), math.sin(angle)])
            score = (azimuth_error / max(FUSION_SCORE_SCALE_MIN, float(width_norm))
                     + 0.6 * abs(math.log(depth / scale_depth)))
            if prior:
                predicted = (self.position + self.velocity * (float(tc) - self.timestamp))
                score += min(1.0, float(np.linalg.norm(centre - predicted))) * 0.6
            candidates.append((score, centre))
        candidates.sort(key=lambda item: item[0])
        debug["notes"] = notes[:8]
        debug["cand"] = len(candidates)
        if not candidates or (len(candidates) > 1
                              and candidates[1][0] - candidates[0][0] < FUSION_SCORE_MARGIN):
            self.reason = "cluster_absent_or_ambiguous"
            return
        position = candidates[0][1]
        dt = float(tc) - self.timestamp if self.timestamp is not None else 0.0
        if prior and dt > FUSION_VELOCITY_DT_S:
            velocity = (position - self.position) / dt
            speed = float(np.linalg.norm(velocity))
            if speed > 1e-9:
                velocity = velocity * min(1.0, self.max_target_speed / speed)
            self.velocity = 0.65 * self.velocity + 0.35 * velocity
        elif not prior:
            self.velocity[:] = 0.0
        if self.position is None or dt >= 0.0:
            self.position = np.asarray(position, dtype=np.float64)
            self.timestamp = float(tc)
        self.valid = True
        self.reason = "matched"

    def camera_missing(self) -> None:
        """No usable camera detection this cycle: the track coasts (valid=0)."""
        self.valid = False
        self.reason = "camera_missing_or_stale"

    def features(self, now: float, red_xy, red_yaw: float, v: float, omega: float) -> np.ndarray:
        """obs[24:30]: target dx, dy, dvx, dvy in the base frame, valid bit, age."""
        if self.position is None or self.timestamp is None or red_xy is None:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, TARGET_AGE_MAX_S], dtype=np.float32)
        age = float(now - self.timestamp)
        if age >= TARGET_AGE_MAX_S or age < 0.0:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, TARGET_AGE_MAX_S], dtype=np.float32)
        inv = rotation(red_yaw).T
        world_rel = self.position + self.velocity * age - np.asarray(red_xy, dtype=np.float64)
        rel = inv @ world_rel
        dv = inv @ self.velocity - np.array([v, 0.0]) - omega * np.array([-rel[1], rel[0]])
        return np.array([rel[0], rel[1], dv[0], dv[1], float(self.valid), age], dtype=np.float32)


# --------------------------------------------------------------------------- #
# observation builder
# --------------------------------------------------------------------------- #
class ObservationBuilder:
    """Holds the latest sensor products and builds the 40D hardware_v11 vector.

    ``fusion_mode="stage1"`` reproduces the privileged baseline (target range from the
    ground-truth target position); ``"stage2"`` uses :class:`FusionTracker` (camera
    bearing + LiDAR point clusters) and never sees the true target position.
    """

    def __init__(self, hfov_rad: float = 1.3599836, fusion_mode: str = "stage1") -> None:
        self.hfov = float(hfov_rad)
        mode = str(fusion_mode).strip().lower()
        if mode not in ("stage1", "stage2"):
            raise ValueError(f"unknown fusion_mode: {fusion_mode!r}")
        self.fusion_mode = mode
        self.tracker = TargetTracker()
        self.fusion = FusionTracker()
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        self.fusion.reset()
        self.scan_time = None
        self.sector_features = np.full(SECTOR_COUNT, SECTOR_MAX_M, dtype=np.float32)
        self.scan_stamp = None
        self.scan_history = deque(maxlen=12)   # [(stamp, angles, ranges)] for Stage-2 pairing
        self.pending_camera = None             # Stage-2 camera detection awaiting its scan
        self.red_xy = None            # latest ground-truth base position (world)
        self.red_yaw = 0.0
        self.red_stamp = None
        self.odom_history = []        # [(stamp, x, y, yaw)] for pose-at-capture lookup
        self.measured = np.zeros(2)   # [v, omega]
        self.last_command = np.zeros(2)
        self.gimbal = np.zeros(2, dtype=np.float32)   # [pan, tilt] estimated (rad), obs[38:40]
        self.camera_bearing_world = None
        self.camera_success_time = None

    # -- inputs ------------------------------------------------------------
    def set_scan(self, stamp: float, angles, ranges) -> None:
        angles = np.asarray(angles, dtype=np.float64)
        ranges = np.asarray(ranges, dtype=np.float64)
        self.sector_features = sectors_from_ranges(angles, ranges)
        self.scan_stamp = float(stamp)
        self.scan_history.append((float(stamp), angles, ranges))

    def set_odom(self, stamp: float, x: float, y: float, yaw: float) -> None:
        stamp = float(stamp)
        self.red_xy = np.array([x, y], dtype=np.float64)
        self.red_yaw = float(yaw)
        self.red_stamp = stamp
        self.odom_history.append((stamp, float(x), float(y), float(yaw)))
        # keep the buffer short and chronological (odom is 40 Hz; 1 s is plenty)
        while len(self.odom_history) > 80 or (len(self.odom_history) > 2
                                              and stamp - self.odom_history[0][0] > 1.0):
            self.odom_history.pop(0)

    def pose_at(self, stamp: float):
        """Base pose (xy, yaw) at a past timestamp, interpolated from odom history.

        A camera frame is captured up to ~70 ms before it reaches the callback; the
        robot's rotation during that delay must be taken from the pose at the capture
        time, not from the latest odom sample, otherwise the reconstructed target
        position is rotated by omega * age (up to ~10 deg during hard turns).
        Returns (np.array([x, y]), yaw) or None if no pose is known yet.
        """
        if not self.odom_history:
            if self.red_xy is None:
                return None
            return self.red_xy, self.red_yaw
        stamp = float(stamp)
        first, last = self.odom_history[0], self.odom_history[-1]
        if stamp <= first[0]:
            return np.array([first[1], first[2]], dtype=np.float64), first[3]
        if stamp >= last[0]:
            return np.array([last[1], last[2]], dtype=np.float64), last[3]
        for index in range(1, len(self.odom_history)):
            t0, x0, y0, yaw0 = self.odom_history[index - 1]
            t1, x1, y1, yaw1 = self.odom_history[index]
            if t0 <= stamp <= t1 and t1 > t0:
                u = (stamp - t0) / (t1 - t0)
                dyaw = wrap(yaw1 - yaw0)
                return (np.array([(1.0 - u) * x0 + u * x1, (1.0 - u) * y0 + u * y1], dtype=np.float64),
                        yaw0 + u * dyaw)
        return self.red_xy, self.red_yaw

    def set_joint_state(self, joint_velocities: dict) -> None:
        self.measured = np.asarray(measurement_twist(joint_velocities), dtype=np.float64)

    def on_camera_frame(self, capture_time: float, bearing_or_none, range_m_or_none,
                        width_norm: float = 0.0, height_norm: float = 0.0,
                        camera_pos_base=None) -> None:
        """Result of one decoded camera frame.

        bearing_or_none : target bearing in the base frame at capture time (rad, +left)
                          from the image detector, or None when nothing was detected.
        range_m_or_none : Stage-1 only: distance to the target at capture time, from the
                          ground-truth target position (privileged). Ignored in Stage-2.
        width_norm, height_norm : Stage-2: detection bbox size normalized by the focal
                          length (pixels / f), as in hardware_v11.vision.ImageDetection.
        camera_pos_base : camera optical centre in the base frame (from CameraChain), or
                          None to use the base origin.

        Stage-1 expresses the measurement in the world with the base pose at the capture
        timestamp (training-consistent); Stage-2 stores the pending detection and fuses
        it with the closest LiDAR scan (FusionTracker.update) -- no target range is used.
        """
        pose = self.pose_at(capture_time)
        if pose is None:
            return
        red_xy, red_yaw = pose
        if self.fusion_mode == "stage2":
            if bearing_or_none is None:
                self.tracker.on_camera_frame(capture_time, red_xy, red_yaw, None)
                self.pending_camera = None
                self.fusion.camera_missing()
                return
            bearing = float(bearing_or_none)
            self.camera_bearing_world = float(red_yaw) + bearing
            self.camera_success_time = float(capture_time)
            camera_offset = (np.zeros(2) if camera_pos_base is None
                             else np.asarray(camera_pos_base, dtype=np.float64).reshape(-1)[:2])
            origin_world = np.asarray(red_xy, dtype=np.float64) + rotation(red_yaw) @ camera_offset
            self.pending_camera = dict(capture_time=float(capture_time), bearing=bearing,
                                       bearing_world=self.camera_bearing_world,
                                       origin_world=origin_world,
                                       width_norm=float(width_norm), height_norm=float(height_norm))
            self._run_fusion()
            return
        if bearing_or_none is None or range_m_or_none is None:
            self.tracker.on_camera_frame(capture_time, red_xy, red_yaw, None)
            return
        bearing = float(bearing_or_none)
        measured_xy = float(range_m_or_none) * np.array([math.cos(bearing), math.sin(bearing)])
        self.camera_bearing_world = float(red_yaw) + bearing
        self.camera_success_time = float(capture_time)
        self.tracker.on_camera_frame(capture_time, red_xy, red_yaw, measured_xy)

    def _run_fusion(self) -> None:
        """Stage-2: pair the pending camera detection with the closest scan and fuse."""
        pending = self.pending_camera
        if self.fusion_mode != "stage2" or pending is None:
            return
        tc = pending["capture_time"]
        best = None
        best_gap = FUSION_SCAN_SLOP_S + 1e-9
        for stamp, angles, ranges in self.scan_history:
            gap = abs(float(stamp) - tc)
            if gap <= best_gap:
                best, best_gap = (float(stamp), angles, ranges), gap
        self.fusion.update(tc, pending["bearing_world"], pending["origin_world"],
                           pending["width_norm"], pending["height_norm"], best, self.pose_at)

    def set_last_command(self, v: float, omega: float) -> None:
        self.last_command[:] = [v, omega]

    def set_gimbal_angles(self, pan: float, tilt: float) -> None:
        """Gimbal estimate [pan, tilt] (rad) that goes into obs[38:40] (hardware_v11.estimated)."""
        self.gimbal[:] = (float(pan), float(tilt))

    # -- output ------------------------------------------------------------
    def fresh(self, now: float, max_scan_age: float = 0.30, max_pose_age: float = 0.30) -> bool:
        if self.scan_stamp is None or self.red_stamp is None:
            return False
        return (now - self.scan_stamp) <= max_scan_age and (now - self.red_stamp) <= max_pose_age

    def build(self, now: float):
        v, omega = float(self.measured[0]), float(self.measured[1])
        if self.fusion_mode == "stage2":
            self._run_fusion()                      # retry pairing if the scan arrived late
            target = self.fusion.features(now, self.red_xy, self.red_yaw, v, omega)
        else:
            target = self.tracker.features(now, self.red_xy, self.red_yaw, v, omega)

        gimbal = self.gimbal.copy()                  # pan/tilt estimate from the gimbal model
        if self.camera_success_time is None:
            camera = np.array([0.0, 0.0, 0.0, CAMERA_AGE_MAX_S], dtype=np.float32)
        else:
            age = float(np.clip(now - self.camera_success_time, 0.0, CAMERA_AGE_MAX_S))
            if age < CAMERA_AGE_MAX_S:
                bearing_base = self.camera_bearing_world - self.red_yaw
                camera = np.array([math.sin(bearing_base), math.cos(bearing_base), 1.0, age], dtype=np.float32)
            else:
                camera = np.array([0.0, 0.0, 0.0, CAMERA_AGE_MAX_S], dtype=np.float32)

        obs = np.concatenate([
            self.sector_features.astype(np.float32), target, self.measured.astype(np.float32),
            self.last_command.astype(np.float32), camera, gimbal,
        ]).astype(np.float32)
        obs = np.clip(obs, LOW, HIGH)
        diag = dict(fusion_valid=float(target[4]), fusion_age=float(target[5]),
                    target_dx=float(target[0]), target_dy=float(target[1]),
                    camera_valid=float(camera[2]), camera_age=float(camera[3]),
                    measured_v=v, measured_omega=omega,
                    gimbal_pan=float(gimbal[0]), gimbal_tilt=float(gimbal[1]))
        if self.fusion_mode == "stage2":
            diag["fusion_mode"] = "stage2"
            diag["fusion_reason"] = self.fusion.reason
            diag["target_velocity"] = [round(float(self.fusion.velocity[0]), 3),
                                       round(float(self.fusion.velocity[1]), 3)]
            diag["fusion_debug"] = self.fusion.last_debug
        return obs, diag


# --------------------------------------------------------------------------- #
# episode monitor (capture / collision / timeout, geometric approximation)
# --------------------------------------------------------------------------- #
class EpisodeMonitor:
    """Capture / collision / timeout referee.

    The blue-target pose used here is simulation *truth* (adjudication only, never fed
    to the policy). Static Stage-1 runs use the configured ``blue_xy`` with yaw 0;
    moving-target runs call :meth:`set_blue_truth` with the live model pose.
    """

    def __init__(self, obstacles, blue_xy=(0.562651, 0.102049), blue_half=(0.087, 0.056),
                 arena_half: float = ARENA_HALF, episode_seconds: float = EPISODE_SECONDS,
                 control_dt: float = 0.05):
        self.obstacles = [(float(x), float(y), 0.23, 0.23) for x, y in obstacles]
        self.blue_spawn = np.asarray(blue_xy, dtype=np.float64)
        self.blue_xy = np.asarray(blue_xy, dtype=np.float64)
        self.blue_yaw = 0.0
        self.blue_half = np.asarray(blue_half, dtype=np.float64)
        self.arena_half = float(arena_half)
        self.episode_seconds = float(episode_seconds)
        self.dt = float(control_dt)
        self.reset()

    def set_blue_truth(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Live blue-target pose from simulation truth (referee only)."""
        self.blue_xy = np.array([float(x), float(y)], dtype=np.float64)
        self.blue_yaw = float(yaw)

    def reset(self) -> None:
        self.blue_xy = self.blue_spawn.copy()
        self.blue_yaw = 0.0
        self.started = None
        self.hold = 0.0
        self.distance = None
        self.min_distance = float("inf")
        self.outcome = ""
        self.details = {}

    @staticmethod
    def _point_to_box(point, center, half) -> float:
        delta = np.abs(np.asarray(point) - np.asarray(center)) - np.asarray(half)
        outside = float(np.linalg.norm(np.maximum(delta, 0.0)))
        return outside + min(float(np.max(delta)), 0.0)

    def _red_contacts_obstacle(self, red_xy) -> bool:
        for cx, cy, hx, hy in self.obstacles:
            if self._point_to_box(red_xy, (cx, cy), (hx + RED_RADIUS, hy + RED_RADIUS)) <= 0.0:
                return True
        return False

    def _red_hits_wall(self, red_xy) -> bool:
        return bool(np.max(np.abs(red_xy)) > self.arena_half - RED_RADIUS)

    @staticmethod
    def _obb_overlap(c1, h1, yaw1: float, c2, h2, yaw2: float) -> bool:
        """2-D separating-axis test between two oriented rectangles (centres, half extents)."""
        c1 = np.asarray(c1, dtype=np.float64)
        c2 = np.asarray(c2, dtype=np.float64)
        a1 = np.array([math.cos(yaw1), math.sin(yaw1)])
        b1 = np.array([-math.sin(yaw1), math.cos(yaw1)])
        a2 = np.array([math.cos(yaw2), math.sin(yaw2)])
        b2 = np.array([-math.sin(yaw2), math.cos(yaw2)])
        delta = c2 - c1
        for axis in (a1, b1, a2, b2):
            r1 = h1[0] * abs(float(axis @ a1)) + h1[1] * abs(float(axis @ b1))
            r2 = h2[0] * abs(float(axis @ a2)) + h2[1] * abs(float(axis @ b2))
            if abs(float(delta @ axis)) > r1 + r2:
                return False
        return True

    def _red_contacts_blue(self, red_xy, red_yaw: float = 0.0) -> bool:
        """Exact box-box contact (red shell OBB with yaw vs blue shell/marker boxes).

        The old circle approximation (radius = half-x 0.083) missed the red box corners
        (circumradius 0.106) and the 0.133 m width, so the car pushing/sliding against
        the blue target at ~0.19 m was never flagged as target_contact.
        """
        red_xy = np.asarray(red_xy, dtype=np.float64)
        centre = red_xy + rotation(red_yaw) @ np.asarray(RED_BOX_OFFSET, dtype=np.float64)
        for half in BLUE_BOX_HALVES:
            if self._obb_overlap(centre, RED_BOX_HALF, red_yaw, self.blue_xy, half, self.blue_yaw):
                return True
        return False

    def update(self, now: float, red_xy, up_z: float = 1.0, red_yaw: float = 0.0):
        """Call once per control tick. Returns outcome string ('' while running)."""
        red_xy = np.asarray(red_xy, dtype=np.float64)
        if self.started is None:
            self.started = now
            self.distance = float(np.linalg.norm(self.blue_xy - red_xy))
            self.min_distance = self.distance
            return ""
        if self.outcome:
            return self.outcome
        distance = float(np.linalg.norm(self.blue_xy - red_xy))
        closing = (self.distance - distance) / self.dt
        progress_rate = closing          # stationary blue: progress == distance decrease
        self.distance = distance
        self.min_distance = min(self.min_distance, distance)
        close = (CAPTURE_MIN_M <= distance <= CAPTURE_MAX_M
                 and closing <= CAPTURE_MAX_CLOSING_MPS and progress_rate > CAPTURE_MIN_PROGRESS_MPS)
        self.hold = self.hold + self.dt if close else 0.0
        elapsed = now - self.started

        if up_z < 0.55:
            self.outcome = "rollover"
        elif max(abs(red_xy[0]), abs(red_xy[1])) > self.arena_half:
            self.outcome = "red_out"
        elif self._red_contacts_blue(red_xy, red_yaw):
            self.outcome = "target_contact"
        elif self._red_contacts_obstacle(red_xy) or self._red_hits_wall(red_xy):
            self.outcome = "red_collision"
        elif self.hold + 1e-9 >= CAPTURE_HOLD_S:
            self.outcome = "capture"
        elif elapsed >= self.episode_seconds - 1e-9:
            self.outcome = "timeout"
        if self.outcome:
            self.details = dict(outcome=self.outcome, elapsed_s=round(elapsed, 3),
                                min_distance_m=round(self.min_distance, 4),
                                final_distance_m=round(distance, 4))
        return self.outcome
