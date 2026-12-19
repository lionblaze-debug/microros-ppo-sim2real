"""Progressive task sampler over the locked hardware_v11 simulation."""
import math
import os

import gymnasium as gym
import mujoco
import numpy as np

from algorithm_v18.env import Stage1Env
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256
from envs.pursuit_env import PursuitEnv


STAGES = {
    0: dict(name="static_near_visible", obstacles=0, stationary=True, speed_scale=0.0,
            distance=(0.365, 0.62), visible_probability=1.0),
    1: dict(name="static_medium_visible", obstacles=0, stationary=True, speed_scale=0.0,
            distance=(0.70, 2.15), visible_probability=1.0),
    2: dict(name="static_random_visibility", obstacles=0, stationary=True, speed_scale=0.0,
            distance=(0.70, 2.60), visible_probability=0.50),
    3: dict(name="dynamic_low_speed", obstacles=0, stationary=False, speed_scale=0.45,
            distance=(0.82, 2.80), visible_probability=0.50),
    4: dict(name="dynamic_full_speed_empty", obstacles=0, stationary=False, speed_scale=1.0,
            distance=(0.82, 3.20), visible_probability=0.50),
    5: dict(name="dynamic_single_obstacle", obstacles=1, stationary=False, speed_scale=1.0,
            distance=(0.82, 3.20), visible_probability=0.50),
    6: dict(name="dynamic_multiple_obstacles", obstacles=3, stationary=False, speed_scale=1.0,
            distance=(0.82, 3.40), visible_probability=0.50),
    7: dict(name="dynamic_full_six_obstacles", obstacles=6, stationary=False, speed_scale=1.0,
            distance=(0.82, 3.40), visible_probability=0.50),
}

OBSTACLE_CELLS = np.array([[-1.18, -1.12], [0., -1.03], [1.15, -1.08],
                           [-1.13, 1.08], [0., .84], [1.15, 1.08]])


class DisplaySampleMixin:
    on_display_sample = None

    def sample(self):
        super().sample()
        if self.tick and self.on_display_sample is not None:
            self.on_display_sample(self)


class ProgressivePPOEnv(DisplaySampleMixin, Stage1Env):
    """Stage-specific spawn/task randomization; actor inputs remain the real 40D sensor vector."""
    def __init__(self, *, worker_id=0, fixed_stage=None, **kwargs):
        super().__init__(**kwargs)
        self.worker_id = int(worker_id)
        self.fixed_stage = None if fixed_stage is None else int(fixed_stage)
        # The inherited Stage1 constructor chooses level 1 for its own visible-reset
        # convenience. v1.9 performs its own spawn and uses the six-obstacle map key 4.
        self.level = 4
        self.current_stage = 0 if self.fixed_stage is None else self.fixed_stage
        self.history_stages = []
        self.current_fraction = 1.0
        self.lesson_stage = self.current_stage
        self.lesson = dict(STAGES[self.lesson_stage])
        self.spawn_record = {}

    def set_curriculum(self, current_stage, history_stages=None, current_fraction=0.8):
        current_stage = int(current_stage)
        history_stages = [] if history_stages is None else sorted(set(map(int, history_stages)))
        if current_stage not in STAGES or any(s >= current_stage or s not in STAGES for s in history_stages):
            raise ValueError(f"Invalid current/history curriculum: {current_stage}/{history_stages}")
        if not 0.0 < float(current_fraction) <= 1.0:
            raise ValueError("current_fraction must be in (0, 1]")
        self.current_stage, self.history_stages = current_stage, history_stages
        self.current_fraction = float(current_fraction)
        return dict(worker_id=self.worker_id, current_stage=current_stage,
                    history_stages=history_stages, current_fraction=self.current_fraction)

    def map(self):
        # Only the training map's obstacle count changes. Geometry, physical constants and
        # the final six-obstacle map layout are inherited unchanged from PursuitEnv.map().
        self.cfg["levels"]["4"] = int(self.lesson["obstacles"])
        return PursuitEnv.map(self)

    def _choose_lesson(self, seed):
        rng = np.random.default_rng(int(seed) ^ 0x19A73D) if seed is not None else self.np_random
        if self.fixed_stage is not None:
            chosen = self.fixed_stage
        elif self.history_stages and rng.random() >= self.current_fraction:
            chosen = int(rng.choice(self.history_stages))
        else:
            chosen = self.current_stage
        self.lesson_stage = chosen
        self.lesson = dict(STAGES[chosen])
        stationary_mode = os.environ.get("PROJECT_AUTONOMY_TARGET_STATIONARY", "0").strip().lower()
        if stationary_mode not in ("0", "1", "false", "true", "no", "yes"):
            raise ValueError("PROJECT_AUTONOMY_TARGET_STATIONARY must be a boolean flag")
        if stationary_mode in ("1", "true", "yes") and chosen >= 3:
            self.lesson = dict(self.lesson, stationary=True, speed_scale=0.0,
                               name=f"{self.lesson['name']}_stationary_target")
        return rng

    def audited_curriculum(self):
        return dict(worker_id=self.worker_id, current_stage=self.current_stage,
                    history_stages=list(self.history_stages), current_fraction=self.current_fraction,
                    lesson_stage=self.lesson_stage, lesson_name=self.lesson["name"],
                    obstacle_count=int(self.lesson["obstacles"]),
                    target_stationary=bool(self.lesson["stationary"]),
                    blue_speed_scale=float(self.lesson["speed_scale"]),
                    initial_visible=bool(self.spawn_record.get("initial_visible", False)),
                    spawn_distance_m=float(self.spawn_record.get("distance_m", 0.)),
                    red_xy=self.spawn_record.get("red_xy"), blue_xy=self.spawn_record.get("blue_xy"))

    def _camera_geometry(self):
        optical = self.data.site_xmat[self.optics].reshape(3, 3)
        offset = self.data.geom_xpos[self.marker] - self.data.site_xpos[self.optics]
        local = offset @ optical
        vfov = np.radians(self.hw["camera"]["vfov_deg"])
        hfov = 2 * np.arctan(self.hw["camera"]["width"] / self.hw["camera"]["height"]
                             * np.tan(vfov / 2))
        horizontal = float(np.arctan2(local[1], local[0]))
        vertical = float(np.arctan2(local[2], local[0]))
        return bool(local[0] > 0 and abs(horizontal) <= hfov / 2
                    and abs(vertical) <= vfov / 2
                    and np.linalg.norm(offset) <= self.hw["camera"]["range"])

    def _select_spawn(self, rng, requested_visible):
        lo, hi = self.lesson["distance"]
        distance = float(rng.uniform(lo, hi))
        direction = float(rng.uniform(-np.pi, np.pi))
        geometry = [(self.data.mocap_pos[slot, :2].copy(),
                     float(self.model.geom_size[geom][0]), float(self.model.geom_size[geom][1]))
                    for index, (geom, slot) in enumerate(zip(self.obstacles, self.obstacle_slots))
                    if self.model.geom_contype[geom] != 0]

        def clearance(point):
            value = self.cfg["arena_half"] - float(np.max(np.abs(point)))
            for center, half_x, half_y in geometry:
                delta = np.abs(point-center)-np.array([half_x, half_y])
                outside = float(np.linalg.norm(np.maximum(delta, 0.0)))
                signed_distance = outside + min(float(np.max(delta)), 0.0)
                value = min(value, signed_distance)
            return value

        red = blue = None
        for _ in range(5000):
            candidate = rng.uniform(-self.cfg["arena_half"]+.42,
                                    self.cfg["arena_half"]-.42, size=2)
            theta = direction
            target = candidate + distance*np.array([np.cos(theta), np.sin(theta)])
            if clearance(candidate) > .34 and clearance(target) > .34:
                red, blue = candidate, target
                break
        if red is None:
            raise RuntimeError(f"Could not sample legal spawn for stage {self.lesson_stage}")

        bearing = math.atan2(blue[1]-red[1], blue[0]-red[0])
        pan = float(rng.uniform(-.11, .11))
        tilt = float(rng.uniform(-.06, .06))
        offset = float(rng.uniform(-.13, .13))
        yaw = bearing + offset
        self.data.qpos[self.red_q:self.red_q+2] = red
        self.data.qpos[self.blue_q:self.blue_q+2] = blue
        self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        blue_yaw = float(rng.uniform(-np.pi, np.pi))
        self.data.qpos[self.blue_q+3:self.blue_q+7] = [np.cos(blue_yaw/2), 0., 0., np.sin(blue_yaw/2)]
        self.data.qvel[:] = 0.
        # Preserve the hardware's motion response. Initial wheel speed is a task-state draw.
        initial_v = float(rng.uniform(-.08, .12))
        self.data.qvel[self.red_v:self.red_v+2] = initial_v*np.array([np.cos(yaw), np.sin(yaw)])
        self.data.qvel[self.red_v+5] = float(rng.uniform(-.06, .06))
        self.data.qpos[self.servo_joint] = [pan, tilt]
        self.gimbal.applied = np.array([pan, tilt], dtype=float)
        self.gimbal.setpoint = self.gimbal.applied.copy()
        self.gimbal.estimated = self.gimbal.applied.copy()
        self.gimbal.backlash_center = self.gimbal.applied.copy()
        mujoco.mj_forward(self.model, self.data)

        if requested_visible:
            # Set only the initial physical pose so the target lies in camera FOV.
            for _ in range(8):
                if self._camera_geometry():
                    break
                yaw = bearing + float(rng.uniform(-.04, .04))
                self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
                mujoco.mj_forward(self.model, self.data)
            if not self._camera_geometry():
                pan = 0.
                self.data.qpos[self.servo_joint[0]] = pan
                self.gimbal.applied[0] = self.gimbal.setpoint[0] = self.gimbal.estimated[0] = pan
                self.gimbal.backlash_center[0] = pan
                yaw = bearing
                self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
                mujoco.mj_forward(self.model, self.data)
            if not self._camera_geometry():
                raise RuntimeError("Visible spawn rejected by actual camera geometry")
        else:
            # Place the target outside the camera FOV while preserving a legal, random pose.
            vfov = np.radians(self.hw["camera"]["vfov_deg"])
            hfov = 2*np.arctan(self.hw["camera"]["width"]/self.hw["camera"]["height"]
                               * np.tan(vfov/2))
            half_fov = hfov/2
            for sign in (1., -1.):
                yaw = bearing - sign*(half_fov+.32)
                self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
                mujoco.mj_forward(self.model, self.data)
                if not self._camera_geometry():
                    break
            if self._camera_geometry():
                raise RuntimeError("Hidden spawn unexpectedly lies inside camera geometry")
        return dict(red=red, blue=blue, distance=distance, bearing=bearing,
                    yaw=float(yaw), pan=float(self.gimbal.applied[0]), tilt=float(self.gimbal.applied[1]))

    def reset(self, *, seed=None, options=None):
        self.level = 4
        # SafetyMixin.reset is normally reached through DiagnosticEnv.reset. The direct
        # base reset below intentionally bypasses that fixed-task wrapper, so mirror only
        # its per-episode counter initialization (the shield itself remains disabled).
        self.interventions = 0
        self.last_result = None
        chooser = self._choose_lesson(seed)
        # DiagnosticEnv performs the locked scene/config reset and sensor queue reset.
        obs, info = PursuitEnv.reset(self, seed=seed, options=options)
        probability = float(self.lesson["visible_probability"])
        visible = bool(chooser.random() < probability)
        spawn = self._select_spawn(chooser, visible)
        self.configure()
        pan_tilt = np.asarray([spawn["pan"], spawn["tilt"]], dtype=float)
        self.gimbal.applied = pan_tilt.copy()
        self.gimbal.setpoint = pan_tilt.copy()
        self.gimbal.estimated = pan_tilt.copy()
        self.gimbal.backlash_center = pan_tilt.copy()
        if self.lesson["stationary"]:
            self.evader.command = lambda *_: np.zeros(2)
        else:
            original = self.evader.command
            scale = float(self.lesson["speed_scale"])
            self.evader.command = lambda *args: np.asarray(original(*args), dtype=float) * np.array([scale, 1.])
        mujoco.mj_forward(self.model, self.data)
        self.sample()
        # Let real delayed sensor packets arrive under the chosen initial pose.
        for _ in range(3):
            obs, _, terminated, truncated, _ = super(Stage1Env, self).step(np.zeros(2, np.float32))
            if terminated or truncated:
                raise RuntimeError("Sensor warm-up unexpectedly terminated the episode")
        obs = self.observe()
        active = int(np.count_nonzero(self.model.geom_contype[self.obstacles]))
        if active != int(self.lesson["obstacles"]):
            raise RuntimeError(f"worker {self.worker_id} stage {self.lesson_stage}: expected "
                               f"{self.lesson['obstacles']} obstacles, observed {active}")
        actual_visible = bool(obs[36])
        if visible and not self._camera_geometry():
            raise RuntimeError("Spawn visible condition drifted during sensor initialization")
        self.spawn_record = dict(worker_id=self.worker_id, lesson_stage=self.lesson_stage,
            lesson_name=self.lesson["name"], current_stage=self.current_stage,
            history_stages=list(self.history_stages), obstacle_count=active,
            target_stationary=bool(self.lesson["stationary"]), blue_speed_scale=float(self.lesson["speed_scale"]),
            initial_visible=visible, initial_camera_valid=actual_visible,
            initial_fusion_valid=bool(obs[28]), distance_m=float(spawn["distance"]),
            red_xy=np.asarray(spawn["red"]).tolist(), blue_xy=np.asarray(spawn["blue"]).tolist(),
            yaw_rad=float(spawn["yaw"]), gimbal_pan_rad=float(spawn["pan"]),
            gimbal_tilt_rad=float(spawn["tilt"]), initial_linear_mps=float(obs[30]),
            initial_yaw_rps=float(obs[31]),
            obstacle_shape_policy="square_prism_v2.7",
            obstacle_shape_policy_sha256=OBSTACLE_SHAPE_POLICY_SHA256,
            scene_xml_sha256=SCENE_SHA256)
        return obs, dict(info, algorithm_v19=self.audited_curriculum(), spawn_record=self.spawn_record)

    def step(self, action):
        if self.lesson["stationary"]:
            self.no_translation = self.stuck = 0.
        obs, reward, terminated, truncated, info = super(Stage1Env, self).step(action)
        info["algorithm_v19"] = dict(worker_id=self.worker_id, current_stage=self.current_stage,
            lesson_stage=self.lesson_stage, obstacle_count=int(self.lesson["obstacles"]),
            target_stationary=bool(self.lesson["stationary"]),
            blue_speed_scale=float(self.lesson["speed_scale"]))
        return obs, reward, terminated, truncated, info
