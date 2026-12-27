"""ROS 2 closed-loop policy node for the Gazebo Classic 11 L6 pursuit scene (ROS 2 Humble).

Data flow (Stage 1 - ground-truth assisted fusion), all topics produced by the
Gazebo Classic plugins configured in models/microros_red/model.sdf:

    /red/scan         (LaserScan, libgazebo_ros_ray_sensor.so, 10 Hz)   -> 24 sector features
    /red/image        (Image rgb8, libgazebo_ros_camera.so, 15 Hz)      -> HSV detector -> detection packet
                                                                           (normalized horizontal/vertical deviation)
    /red/ground_truth (Odometry, libgazebo_ros_p3d.so, 40 Hz)           -> base pose (and target range for the tracker)
    /red/joint_state  (JointState, libgazebo_ros_joint_state_publisher) -> measured wheel twist (v, omega)
    /red/ctrl/<j>     (Float64 x4)  <- wheel joint velocity targets (zq, zh, yq, yh)
                                        applied by libmicroros_ppo_gz_joint_velocity.so
    /red/ctrl/{pan,tilt} (Float64 x2) <- gimbal joint velocity targets (tracking camera)

    40D raw observation -> actor40.onnx (onnxruntime) -> action[2] -> (0.48*a0, 3.0*a1)
    -> uniform saturation -> DriveModel (1-tick delay, accel/brake, torque lag) -> wheel targets

The policy was trained with a 2-axis tracking camera gimbal (hardware_v11 "track"
mode, obs[38:40] = gimbal pan/tilt estimate): the camera on jq1_Link/jq2_Link
pans/tilts to keep the target centred. This node ports that controller
(core.GimbalModel, 50 Hz update / 20 Hz step), publishes the joint trajectory to
the Gazebo pan/tilt joints and converts the image deviation into a base-frame
bearing through the same camera chain (core.CameraChain). Set the parameter
gimbal_mode:="fixed" to reproduce the earlier fixed-camera baseline (gimbal
commands stay 0 and obs[38:40] = 0).

Episode reset between runs uses the gazebo_ros_init service /reset_world
(std_srvs/Empty -> World::ResetEntities(MODEL); simulation time keeps running).
The launch file passes config/gazebo_params.yaml to gzserver so /clock ticks at
500 Hz (the gazebo_ros_init default of 10 Hz would throttle every sim-time timer).
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, LaserScan
from std_msgs.msg import Float32MultiArray, Float64, String
from std_srvs.srv import Empty

from . import core

JOINTS = ("zq", "zh", "yq", "yh")


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def up_z_from_quaternion(q) -> float:
    return 1.0 - 2.0 * (q.x * q.x + q.y * q.y)


class PolicyNode(Node):
    def __init__(self) -> None:
        super().__init__("microros_ppo_gz_policy")
        self._declare_parameters()
        p = self.params = {name: self.get_parameter(name).value for name in self._parameter_names()}

        self.hfov = 2.0 * math.atan(p["camera_width"] / p["camera_height"]
                                   * math.tan(math.radians(p["camera_vfov_deg"]) / 2.0))
        self.blue_xy = np.array([p["blue_x"], p["blue_y"]], dtype=np.float64)
        self.obstacles = [(p["obstacle0_x"], p["obstacle0_y"]), (p["obstacle1_x"], p["obstacle1_y"]),
                          (p["obstacle2_x"], p["obstacle2_y"])]

        onnx_model = Path(p["onnx_model"]).expanduser().resolve()
        if not onnx_model.is_file():
            raise FileNotFoundError(f"ONNX model not found: {onnx_model}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_model), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.get_logger().info(f"ONNX actor loaded: {onnx_model} input={self.input_name}")

        self.fusion_mode = str(p["fusion_mode"]).strip().lower()
        if self.fusion_mode not in ("stage1", "stage2"):
            raise ValueError(f"unknown fusion_mode: {self.fusion_mode!r}")
        self.obs = core.ObservationBuilder(hfov_rad=self.hfov, fusion_mode=self.fusion_mode)
        self.drive = core.DriveModel()
        self.control_dt = 1.0 / float(p["control_hz"])
        self.servo_dt = 1.0 / float(p["servo_hz"])
        self.gimbal_mode = str(p["gimbal_mode"]).strip().lower()
        self.chain = core.CameraChain()
        self.gimbal = core.GimbalModel()
        self.monitor = core.EpisodeMonitor(self.obstacles, blue_xy=self.blue_xy,
                                           episode_seconds=p["episode_seconds"],
                                           control_dt=self.control_dt)
        self.running = False
        self.episode_done = False
        self.episodes = 0
        self.last_motor_sim = None
        self.last_warn = 0.0
        self.joint_velocities = {}
        self.gimbal_pos = {name: 0.0 for name in core.GIMBAL_JOINT_NAMES}
        # measured pan/tilt joint angles (encoders): the Stage-2 camera geometry uses the
        # real joint angle at the capture stamp instead of the gimbal model estimate,
        # because the physical joints lag the commanded setpoint while tracking a moving target
        self.gimbal_pos_history = deque(maxlen=600)
        self.camera_angle_source = "estimated"
        self.last_status = {}
        self.images_seen = 0
        self.last_image_sim = None
        self._detection = None            # latest valid core.CameraPacket (pan/tilt controller input)
        self._detection_stamp = -1e9
        self._gimbal_ref = np.zeros(2)    # last joint-angle reference published to Gazebo
        self._gimbal_seg = None           # (t_start, p0, p1, duration) ramp of the current control tick
        self._stow_until = -1.0           # keep ramping the gimbal to the spawn pose until this sim time
        self._reset_pending_at = None     # deferred /reset_world request (after the gimbal stowed)
        self._reset_future = None
        self._awaiting_reset = False
        self._reset_deadline = 0.0

        self.wheel_pubs = {name: self.create_publisher(Float64, f"/red/ctrl/{name}", 10) for name in JOINTS}
        self.gimbal_pubs = ({name: self.create_publisher(Float64, f"/red/ctrl/{name}", 10)
                             for name in core.GIMBAL_JOINT_NAMES}
                            if self.gimbal_mode == "track" else {})
        self.obs_pub = self.create_publisher(Float32MultiArray, "/micro_ros_ppo/observation40", 10)
        self.status_pub = self.create_publisher(String, "/micro_ros_ppo/status", 10)
        self.outcome_pub = self.create_publisher(String, "/micro_ros_ppo/outcome", 10)
        # gazebo_ros_init (loaded by gazebo_ros' gzserver.launch.py) offers /reset_world
        self.reset_service = p["reset_world_service"]
        self.reset_client = self.create_client(Empty, self.reset_service)

        self.create_subscription(LaserScan, p["scan_topic"], self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Image, p["image_topic"], self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, p["odom_topic"], self.on_odom, qos_profile_sensor_data)
        self.create_subscription(JointState, p["joint_state_topic"], self.on_joint_state,
                                 qos_profile_sensor_data)
        # gazebo_ros_state (loaded from the world file) publishes true model poses; the
        # monitor uses the blue-target pose as referee truth only (never as policy input)
        self.blue_truth = None
        self.create_subscription(ModelStates, p["model_states_topic"], self.on_model_states, 10)

        self.create_timer(1.0 / p["control_hz"], self.on_control_tick)
        self.create_timer(1.0 / p["motor_hz"], self.on_motor_tick)
        if self.gimbal_mode == "track":
            self.create_timer(self.servo_dt, self.on_servo_tick)
        self.get_logger().info(
            f"policy node ready: obs 40D -> ONNX -> wheels @ {p['control_hz']:.0f} Hz control / "
            f"{p['motor_hz']:.0f} Hz motor, episode {p['episode_seconds']:.1f} s, auto_reset={p['auto_reset']}, "
            f"gimbal_mode={self.gimbal_mode}, fusion_mode={self.fusion_mode}")

    # ------------------------------------------------------------------ params
    @staticmethod
    def _default_onnx_path() -> str:
        """Installed share/onnx first, then the source tree (gazebo_ros2/onnx)."""
        here = Path(__file__).resolve()
        candidates = []
        try:
            from ament_index_python.packages import get_package_share_directory
            candidates.append(Path(get_package_share_directory("microros_ppo_gz")) / "onnx" / "actor40.onnx")
        except Exception:  # noqa: BLE001  (plain python run outside a sourced workspace)
            pass
        candidates.append(here.parents[3] / "onnx" / "actor40.onnx")
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return str(candidates[-1])

    @staticmethod
    def _parameter_names():
        return (
            "onnx_model", "scan_topic", "image_topic", "odom_topic", "joint_state_topic",
            "control_hz", "motor_hz", "episode_seconds", "auto_reset", "max_episodes",
            "publish_observation", "camera_width", "camera_height", "camera_vfov_deg",
            "blue_x", "blue_y",
            "obstacle0_x", "obstacle0_y", "obstacle1_x", "obstacle1_y", "obstacle2_x", "obstacle2_y",
            "hsv_low_h", "hsv_low_s", "hsv_low_v", "hsv_high_h", "hsv_high_s", "hsv_high_v",
            "min_area_px", "reset_command_timeout_s", "reset_world_service", "flip_rgb_to_bgr",
            "gimbal_mode", "servo_hz", "fusion_mode", "model_states_topic", "blue_model_name",
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter("onnx_model", self._default_onnx_path())
        self.declare_parameter("scan_topic", "/red/scan")
        self.declare_parameter("image_topic", "/red/image")
        self.declare_parameter("odom_topic", "/red/ground_truth")
        self.declare_parameter("joint_state_topic", "/red/joint_state")
        self.declare_parameter("control_hz", 20.0)
        self.declare_parameter("motor_hz", 100.0)
        self.declare_parameter("episode_seconds", 24.0)
        self.declare_parameter("auto_reset", False)
        self.declare_parameter("max_episodes", 1)
        self.declare_parameter("publish_observation", True)
        self.declare_parameter("camera_width", 320)
        self.declare_parameter("camera_height", 206)
        self.declare_parameter("camera_vfov_deg", 55.0)
        self.declare_parameter("blue_x", 0.5626508136391164)
        self.declare_parameter("blue_y", 0.10204923139010136)
        self.declare_parameter("obstacle0_x", -1.18)
        self.declare_parameter("obstacle0_y", -1.12)
        self.declare_parameter("obstacle1_x", -0.49)
        self.declare_parameter("obstacle1_y", 0.0)
        self.declare_parameter("obstacle2_x", 1.15)
        self.declare_parameter("obstacle2_y", -1.08)
        self.declare_parameter("hsv_low_h", 90)
        self.declare_parameter("hsv_low_s", 75)
        self.declare_parameter("hsv_low_v", 40)
        self.declare_parameter("hsv_high_h", 137)
        self.declare_parameter("hsv_high_s", 255)
        self.declare_parameter("hsv_high_v", 255)
        self.declare_parameter("min_area_px", 4.0)
        self.declare_parameter("reset_command_timeout_s", 8.0)
        self.declare_parameter("reset_world_service", "/reset_world")
        self.declare_parameter("flip_rgb_to_bgr", True)
        # "track" = hardware_v11 training configuration (2-axis gimbal follows the
        # target, obs[38:40] = pan/tilt estimate); "fixed" = old fixed-camera baseline.
        self.declare_parameter("gimbal_mode", "track")
        self.declare_parameter("servo_hz", 50.0)
        # "stage2" = non-privileged: camera bearing + LiDAR point-cluster range (moving target
        # supported); "stage1" = privileged baseline: target range from the known blue pose.
        self.declare_parameter("fusion_mode", "stage2")
        self.declare_parameter("model_states_topic", "/gazebo/model_states")
        self.declare_parameter("blue_model_name", "blue_target")

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def stamp_seconds(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def warn_throttled(self, text: str, period: float = 1.0) -> None:
        now = time.monotonic()
        if now - self.last_warn >= period:
            self.last_warn = now
            self.get_logger().warning(text)

    def camera_alive(self, now: float, max_age: float = 0.5) -> bool:
        """True once /red/image is streaming (rendering + camera plugin up).

        The policy must not enter closed loop with an empty camera stream: with
        camera_valid=0 and the fusion target never initialised the observation's
        target/camera block is all zeros, and the trained policy reacts by
        rotating in place looking for the target (and then keeps losing it).
        """
        return self.last_image_sim is not None and (now - self.last_image_sim) <= max_age

    # ------------------------------------------------------------------ callbacks
    def on_model_states(self, msg: ModelStates) -> None:
        try:
            index = list(msg.name).index(self.params["blue_model_name"])
        except ValueError:
            return
        pose = msg.pose[index]
        q = pose.orientation
        self.blue_truth = (float(pose.position.x), float(pose.position.y), yaw_from_quaternion(q))
        self.monitor.set_blue_truth(*self.blue_truth)

    def on_scan(self, msg: LaserScan) -> None:
        stamp = self.stamp_seconds(msg.header.stamp)
        if stamp <= 0.0:
            stamp = self.now()
        angles = float(msg.angle_min) + np.arange(len(msg.ranges), dtype=np.float64) * float(msg.angle_increment)
        self.obs.set_scan(stamp, angles, msg.ranges)

    def on_odom(self, msg: Odometry) -> None:
        stamp = self.stamp_seconds(msg.header.stamp)
        if stamp <= 0.0:
            stamp = self.now()
        pose = msg.pose.pose
        self.obs.set_odom(stamp, pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation))
        self.up_z = up_z_from_quaternion(pose.orientation)

    def on_joint_state(self, msg: JointState) -> None:
        names = list(msg.name)
        values = list(msg.velocity)
        gimbal_updated = False
        for index, name in enumerate(names):
            if name in JOINTS:
                self.joint_velocities[name] = values[index] if index < len(values) else 0.0
            elif name in core.GIMBAL_JOINT_NAMES and index < len(msg.position):
                self.gimbal_pos[name] = float(msg.position[index])
                gimbal_updated = True
        if self.joint_velocities:
            self.obs.set_joint_state(self.joint_velocities)
        if gimbal_updated:
            stamp = self.stamp_seconds(msg.header.stamp)
            if stamp <= 0.0:
                stamp = self.now()
            angles = (float(self.gimbal_pos["pan"]), float(self.gimbal_pos["tilt"]))
            if self.gimbal_pos_history and stamp < self.gimbal_pos_history[-1][0] - 1e-6:
                # non-monotonic (reset): start a fresh history
                self.gimbal_pos_history.clear()
            self.gimbal_pos_history.append((stamp, angles))

    def camera_angles_at(self, stamp: float):
        """Measured [pan, tilt] at a past stamp (linear interpolation), or None."""
        history = self.gimbal_pos_history
        if not history:
            return None
        if stamp <= history[0][0]:
            return np.array(history[0][1], dtype=np.float64)
        if stamp >= history[-1][0]:
            return np.array(history[-1][1], dtype=np.float64)
        for index in range(1, len(history)):
            t0, a0 = history[index - 1]
            t1, a1 = history[index]
            if t0 <= stamp <= t1 and t1 > t0:
                u = (stamp - t0) / (t1 - t0)
                return np.array([a0[0] + u * (a1[0] - a0[0]), a0[1] + u * (a1[1] - a0[1])], dtype=np.float64)
        return np.array(history[-1][1], dtype=np.float64)

    def on_image(self, msg: Image) -> None:
        if msg.encoding.lower() not in ("rgb8", "bgr8"):
            return
        width, height = int(msg.width), int(msg.height)
        row = int(msg.step) or width * 3
        buffer = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        if buffer.size < row * height:
            return
        encoding = msg.encoding.lower()
        self.images_seen += 1
        self.last_image_sim = self.now()
        image = buffer[: row * height].reshape(height, row)[:, : width * 3].reshape(height, width, 3)
        if encoding == "rgb8" and self.params["flip_rgb_to_bgr"]:
            image = image[..., ::-1]                       # RGB -> BGR for OpenCV
        image = np.ascontiguousarray(image)
        detection = core.detect_target_full(
            image, vfov_deg=self.params["camera_vfov_deg"],
            hsv_low=(self.params["hsv_low_h"], self.params["hsv_low_s"], self.params["hsv_low_v"]),
            hsv_high=(self.params["hsv_high_h"], self.params["hsv_high_s"], self.params["hsv_high_v"]),
            min_area_px=self.params["min_area_px"])
        stamp = self.stamp_seconds(msg.header.stamp)
        if stamp <= 0.0:
            stamp = self.now()
        self._detection_stamp = stamp
        if detection is None:
            self._detection = None
            bearing = None
            camera_pos_base = None
        else:
            horizontal, vertical, width_norm, height_norm = detection
            self._detection = core.CameraPacket(self.images_seen, stamp, horizontal, vertical,
                                                width_norm, height_norm)
            if self.gimbal_mode == "track":
                # image deviation is relative to the camera optical axis: compose the
                # camera pose at capture time with the ray to get the base bearing.
                # Stage-2 uses the measured pan/tilt joint angles at the capture stamp
                # (encoder truth, like a real robot); fall back to the gimbal model
                # estimate when no joint state covers the stamp.
                angles = self.camera_angles_at(stamp) if self.fusion_mode == "stage2" else None
                if angles is not None:
                    self.camera_angle_source = "measured"
                else:
                    self.camera_angle_source = "estimated"
                    angles = self.gimbal.at(stamp)
                    if angles is None:
                        angles = self.gimbal.estimated
                ray = self.chain.ray_to_base(angles, horizontal, vertical)
                bearing = math.atan2(ray[1], ray[0])
                camera_pos_base = self.chain.base_transform(angles)[0]
            else:
                bearing = math.atan2(horizontal, 1.0)
                camera_pos_base = self.chain.base_transform(np.zeros(2))[0]
        if self.fusion_mode == "stage2":
            # Stage-2: no target range here; the camera bearing + bbox size are fused with
            # the LiDAR clusters inside ObservationBuilder (hardware_v11.fusion logic).
            self.obs.on_camera_frame(
                stamp, bearing, None,
                width_norm=(detection[2] if detection is not None else 0.0),
                height_norm=(detection[3] if detection is not None else 0.0),
                camera_pos_base=camera_pos_base)
        else:
            range_m = None
            pose = self.obs.pose_at(stamp)      # base pose at capture time (odom history)
            if pose is not None:
                range_m = float(np.linalg.norm(self.blue_xy - pose[0]))
            self.obs.on_camera_frame(stamp, bearing, range_m)

    # ------------------------------------------------------------------ timers
    def on_servo_tick(self) -> None:
        """50 Hz gimbal controller input (hardware_v11 servo rate): image deviation -> request."""
        if self.episode_done or not self.running:
            return
        now = self.now()
        fresh = (self._detection is not None
                 and (now - self._detection_stamp) <= core.CAMERA_AGE_MAX_S)
        if fresh and self.gimbal.history and self._detection_stamp > self.gimbal.history[-1][0] + 1e-9:
            # The controller anchors its request on gimbal.at(sample_timestamp). Frames
            # captured after the last 20 Hz step are not in the history yet; hold them
            # one control tick (the next step extends the history) instead of dropping
            # them, which is what the training stack's ~60 ms camera transport delay
            # guarantees implicitly.
            fresh = False
        self.gimbal.update(now, self._detection if fresh else None)

    def on_control_tick(self) -> None:
        if self.episode_done:
            if self._reset_pending_at is not None:
                if self.now() >= self._reset_pending_at:
                    self._reset_pending_at = None
                    if self.request_reset():
                        self.get_logger().info(
                            f"episode {self.episodes} done; {self.reset_service} requested")
                    else:
                        self._awaiting_reset = False
                        self.get_logger().error("world reset request failed; stopping (auto_reset aborted)")
            elif (self._awaiting_reset and self._reset_future is not None
                  and time.monotonic() > self._reset_deadline):
                self._awaiting_reset = False
                self.get_logger().error(
                    f"world reset via {self.reset_service} timed out; stopping (auto_reset aborted)")
            return
        now = self.now()
        if not self.obs.fresh(now, max_scan_age=0.30, max_pose_age=0.30):
            self.drive.command(0.0, 0.0)
            self.warn_throttled("waiting for fresh /red/scan and /red/ground_truth ...")
            return
        if not self.camera_alive(now):
            self.drive.command(0.0, 0.0)
            self.warn_throttled("waiting for fresh /red/image (camera pipeline / rendering not ready) ...")
            return
        if not self.running:
            self.running = True
            self.get_logger().info("sensors fresh -> closed-loop control started")

        if self.gimbal_mode == "track":
            # 20 Hz gimbal step (delay/deadband/backlash/slew), then obs[38:40] = estimated;
            # the new setpoint is the joint target to reach during the next control period
            previous_setpoint = self.gimbal.setpoint.copy()
            self.gimbal.step(now, self.control_dt)
            self._gimbal_seg = (now, previous_setpoint, self.gimbal.setpoint.copy(), self.control_dt)
            self.obs.set_gimbal_angles(float(self.gimbal.estimated[0]), float(self.gimbal.estimated[1]))

        obs, diag = self.obs.build(now)
        action = self.session.run(["action"], {self.input_name: obs.reshape(1, core.OBS_DIM)})[0][0]
        v_cmd, omega_cmd = core.twist_from_action(action)
        self.drive.command(v_cmd, omega_cmd)              # delay_driven: applied from next tick on
        self.obs.set_last_command(float(self.drive.last[0]), float(self.drive.last[1]))

        up_z = float(getattr(self, "up_z", 1.0))
        outcome = self.monitor.update(now, self.obs.red_xy, up_z, red_yaw=self.obs.red_yaw)
        self.last_status = dict(
            t=round(now, 3), action=[round(float(action[0]), 4), round(float(action[1]), 4)],
            cmd_v=round(v_cmd, 4), cmd_omega=round(omega_cmd, 4),
            applied_v=round(float(self.drive.last[0]), 4), applied_omega=round(float(self.drive.last[1]), 4),
            wheel_left=round(self.drive.physical_wheel_speeds()[0], 3),
            wheel_right=round(self.drive.physical_wheel_speeds()[1], 3),
            obs_diag={k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                      for k, v in diag.items()},
            min_distance_m=round(self.monitor.min_distance, 4) if self.monitor.min_distance < 1e9 else None,
            distance_m=round(self.monitor.distance, 4) if self.monitor.distance is not None else None,
            hold_s=round(self.monitor.hold, 3),
            gimbal=[round(float(self.gimbal.estimated[0]), 4), round(float(self.gimbal.estimated[1]), 4)],
            outcome=outcome)
        if self.params["publish_observation"]:
            self.obs_pub.publish(Float32MultiArray(data=[float(x) for x in obs]))
        self.status_pub.publish(String(data=json.dumps(self.last_status, ensure_ascii=False)))
        if outcome:
            self.finish(now, outcome)

    def on_motor_tick(self) -> None:
        now_sim = self.now()
        if self.last_motor_sim is None:
            self.last_motor_sim = now_sim
            return
        dt = now_sim - self.last_motor_sim
        self.last_motor_sim = now_sim
        steps = int(np.clip(round(dt / 0.002), 0, 50))
        active = self.running and not self.episode_done
        if active:
            red_stamp = -1e9 if self.obs.red_stamp is None else self.obs.red_stamp
            scan_stamp = -1e9 if self.obs.scan_stamp is None else self.obs.scan_stamp
            stale = ((now_sim - red_stamp) > 0.30 or (now_sim - scan_stamp) > 0.30
                     or not self.camera_alive(now_sim))
            if stale:
                self.warn_throttled("sensor watchdog: stale scan/odom/camera -> zero wheel command")
                self.drive.command(0.0, 0.0)
                for joint in JOINTS:
                    self.wheel_pubs[joint].publish(Float64(data=0.0))
                self._publish_gimbal(now_sim, dt, False)
                return
            for _ in range(steps):
                self.drive.step(0.002)
            velocities = self.drive.wheel_joint_velocities()
        else:
            velocities = {joint: 0.0 for joint in JOINTS}
        for joint in JOINTS:
            self.wheel_pubs[joint].publish(Float64(data=velocities[joint]))
        self._publish_gimbal(now_sim, dt, active)

    def _current_gimbal_pos(self) -> np.ndarray:
        return np.array([self.gimbal_pos["pan"], self.gimbal_pos["tilt"]], dtype=np.float64)

    def _publish_gimbal(self, now_sim: float, dt: float, active: bool) -> None:
        """Stream pan/tilt joint velocities that follow gimbal.setpoint.

        The setpoint is refreshed once per control tick; between ticks the joint
        reference ramps linearly from the previous to the new setpoint, and the
        velocity sent to the ODE velocity motor is slew-limited at 125 deg/s
        (hardware_v11 servo speed). The motor tick is 100 Hz, so the ramp step is
        far below the joint velocity limit.
        """
        if not self.gimbal_pubs:
            return
        if not (active or now_sim <= self._stow_until) or self._gimbal_seg is None:
            # hold the joints: keep the velocity reference equal to the measured joint
            # angle, otherwise the first motor tick of the next episode would see a
            # stale reference and command a max-speed kick (residual angles after reset)
            self._gimbal_ref[:] = self._current_gimbal_pos()
            for pub in self.gimbal_pubs.values():
                pub.publish(Float64(data=0.0))
            return
        start, p0, p1, duration = self._gimbal_seg
        u = float(np.clip((now_sim - start) / max(float(duration), 1e-6), 0.0, 1.0))
        target = p0 + (p1 - p0) * u
        dt = max(float(dt), 1e-3)
        limit = core.GIMBAL_JOINT_SPEED_RAD_S * dt
        delta = np.clip(target - self._gimbal_ref, -limit, limit)
        self._gimbal_ref = self._gimbal_ref + delta
        velocity = delta / dt
        for index, name in enumerate(core.GIMBAL_JOINT_NAMES):
            self.gimbal_pubs[name].publish(Float64(data=float(velocity[index])))

    # ------------------------------------------------------------------ episode handling
    def finish(self, now: float, outcome: str) -> None:
        self.episode_done = True
        self.running = False
        self.episodes += 1
        self.last_status["outcome"] = outcome
        payload = dict(episode=self.episodes, **self.monitor.details, sim_time=round(now, 3))
        self.outcome_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self.status_pub.publish(String(data=json.dumps(self.last_status, ensure_ascii=False)))
        self.get_logger().info("EPISODE RESULT " + json.dumps(payload, ensure_ascii=False))
        for joint in JOINTS:
            self.wheel_pubs[joint].publish(Float64(data=0.0))
        self.gimbal.reset()
        self._detection = None
        self._detection_stamp = -1e9
        self.obs.set_gimbal_angles(float(core.GIMBAL_SPAWN_RAD[0]), float(core.GIMBAL_SPAWN_RAD[1]))
        # /reset_world does not re-zero the hinge joints, so pan/tilt would keep their
        # last episode angles (up to +-1.5 rad) as the next episode's start pose.
        # Ramp them back to the training spawn pose first, then request the reset.
        if self.gimbal_pubs:
            stow = 0.80                                  # >= max travel / 125 deg/s
            p0 = self._current_gimbal_pos()              # ramp from the measured joint angle
            self._gimbal_ref[:] = p0
            self._gimbal_seg = (now, p0, core.GIMBAL_SPAWN_RAD.copy(), stow)
            self._stow_until = now + stow + 0.05
        if self.params["auto_reset"] and self.episodes < int(self.params["max_episodes"]):
            self._awaiting_reset = True
            if self.gimbal_pubs:
                self._reset_pending_at = now + 0.85
                self.get_logger().info(
                    f"episode {self.episodes} done ({outcome}); stowing gimbal, "
                    f"{self.reset_service} requested in 0.85 s")
            elif self.request_reset():
                self.get_logger().info(
                    f"episode {self.episodes} done ({outcome}); {self.reset_service} requested")
            else:
                self._awaiting_reset = False
                self.get_logger().error("world reset request failed; stopping (auto_reset aborted)")
        else:
            self.get_logger().info("episode finished; node keeps publishing zero wheel velocities (Ctrl-C to exit)")

    def request_reset(self) -> bool:
        """Ask gazebo_ros_init to reset all models (/reset_world, std_srvs/Empty).

        Non-blocking: _on_world_reset re-arms the node once Gazebo answers.
        """
        if not self.reset_client.wait_for_service(timeout_sec=0.5):
            self.get_logger().error(
                f"service {self.reset_service} not available (is libgazebo_ros_init.so loaded?)")
            return False
        self._reset_future = self.reset_client.call_async(Empty.Request())
        self._reset_deadline = time.monotonic() + float(self.params["reset_command_timeout_s"])
        self._reset_future.add_done_callback(self._on_world_reset)
        return True

    def _on_world_reset(self, future) -> None:
        if not self._awaiting_reset:          # already timed out / not requested any more
            return
        try:
            future.result()
        except Exception as exc:  # noqa: BLE001
            self._awaiting_reset = False
            self.get_logger().error(f"world reset failed ({exc}); stopping (auto_reset aborted)")
            return
        self.obs.reset()
        self.drive.reset()
        self.monitor.reset()
        # /reset_world (World::ResetEntities(MODEL)) restores link poses but does not
        # re-zero hinge positions, so the pan/tilt joints keep their last angles.
        # Re-seed the gimbal model and the joint reference from the real joint state.
        angles = np.array([self.gimbal_pos["pan"], self.gimbal_pos["tilt"]], dtype=np.float64)
        if self.gimbal_mode == "track":
            self.gimbal.reset_to(angles, now=self.now())
        else:
            self.gimbal.reset()
        self._gimbal_ref[:] = angles
        self._gimbal_seg = None
        self._stow_until = -1.0
        self._reset_pending_at = None
        self._detection = None
        self._detection_stamp = -1e9
        self.joint_velocities = {}
        self.gimbal_pos_history.clear()
        self.last_status = {}
        self.running = False
        self.episode_done = False
        self._awaiting_reset = False
        self.get_logger().info(
            f"world reset ok -> episode {self.episodes + 1} armed (waiting for fresh sensors)")


def main(argv=None) -> None:
    rclpy.init(args=argv)
    node = None
    try:
        node = PolicyNode()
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
