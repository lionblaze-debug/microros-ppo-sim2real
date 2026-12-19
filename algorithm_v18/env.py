"""Stage-1 static-target scenes with the locked v1.1 sensor/action interface."""
import numpy as np
import mujoco

from algorithm_v14.env import ExperimentEnv
from algorithm_v15.env import DiagnosticEnv
from algorithm_v16.env import CaptureAwareEnv


def condition_for_seed(seed, *, jitter=True):
    """Balanced, deterministic visible-target reset conditions, unique by seed block."""
    seed = int(seed)
    index = (seed - 809001) % 64
    rng = np.random.default_rng(seed)
    distances = (.70, 1.15, 1.65, 2.15)
    directions = np.arange(8, dtype=float) * (np.pi / 4.)
    distance=float(distances[index % 4]+rng.uniform(-.035,.035)) if jitter else float(distances[index % 4])
    direction=float(directions[(index // 4) % 8]+rng.uniform(-.10,.10)) if jitter else float(directions[(index // 4) % 8])
    return dict(index=index, distance_m=distance,
        target_direction_rad=direction,
        red_yaw_offset_rad=float(rng.uniform(-.28, .28)),
        gimbal_pan_rad=float(rng.uniform(-.09, .09)),
        gimbal_tilt_rad=float(rng.uniform(-.05, .05)),
        initial_speed_mps=(0., .10, -.10, .20)[(index // 16) % 4],
        initial_yaw_rate_rps=(0., .08, -.08, 0.)[(index // 16) % 4])


class Stage1Env(CaptureAwareEnv):
    """Static target, zero obstacles; all policy inputs come from real sensors."""
    def __init__(self, *, jitter_spawn=True, **kwargs):
        self.jitter_spawn=bool(jitter_spawn)
        super().__init__(perception="real", reward_arm="original",
                         initial_visibility="visible", **kwargs)

    def camera_geometry(self):
        optical = self.data.site_xmat[self.optics].reshape(3, 3)
        offset = self.data.geom_xpos[self.marker] - self.data.site_xpos[self.optics]
        local = offset @ optical
        vfov = np.radians(self.hw["camera"]["vfov_deg"])
        hfov = 2 * np.arctan(self.hw["camera"]["width"] / self.hw["camera"]["height"]
                             * np.tan(vfov / 2))
        horizontal = float(np.arctan2(local[1], local[0]))
        vertical = float(np.arctan2(local[2], local[0]))
        return dict(horizontal_rad=horizontal, vertical_rad=vertical,
            distance_m=float(np.linalg.norm(offset)),
            geometrically_visible=bool(local[0] > 0 and abs(horizontal) <= hfov/2
                and abs(vertical) <= vfov/2
                and np.linalg.norm(offset) <= self.hw["camera"]["range"]))

    def reset(self, *, seed=None, options=None):
        # Bypass CaptureAwareEnv's visibility warm-up so the controlled spawn can
        # be installed before its first camera/IMU/odometry samples are captured.
        obs, info = DiagnosticEnv.reset(self, seed=seed, options=options)
        if seed is None:
            seed = int(self.np_random.integers(809001, 899001))
        condition = condition_for_seed(seed,jitter=self.jitter_spawn)
        direction, distance = condition["target_direction_rad"], condition["distance_m"]
        self.data.qpos[self.red_q:self.red_q+2] = [0., 0.]
        self.data.qpos[self.blue_q:self.blue_q+2] = distance*np.array([np.cos(direction),np.sin(direction)])
        yaw = direction + condition["red_yaw_offset_rad"]
        self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        self.data.qvel[:] = 0.
        red_v = condition["initial_speed_mps"]
        self.data.qvel[self.red_v:self.red_v+2] = red_v*np.array([np.cos(yaw),np.sin(yaw)])
        self.data.qvel[self.red_v+5] = condition["initial_yaw_rate_rps"]
        self.configure()
        self.evader.command = lambda *_: np.zeros(2)
        pan_tilt = np.asarray([condition["gimbal_pan_rad"],condition["gimbal_tilt_rad"]])
        self.data.qpos[self.servo_joint] = pan_tilt
        self.gimbal.applied = pan_tilt.copy()
        self.gimbal.setpoint = pan_tilt.copy()
        self.gimbal.estimated = pan_tilt.copy()
        self.gimbal.backlash_center = pan_tilt.copy()
        mujoco.mj_forward(self.model, self.data)
        geometry = self.camera_geometry()
        if not geometry["geometrically_visible"]:
            raise RuntimeError(f"Stage-1 initial target not visible: {condition}, {geometry}")
        self.sample()
        for _ in range(3):
            obs, _, terminated, truncated, _ = DiagnosticEnv.step(self, np.zeros(2,np.float32))
            if terminated or truncated:
                raise RuntimeError("Stage-1 sensor warm-up ended an episode")
        obs = self.observe()
        active = int(np.count_nonzero(self.model.geom_contype[self.obstacles]))
        if active != 0:
            raise RuntimeError(f"Stage 1 must have zero obstacles, found {active}")
        self.spawn_record = dict(condition, camera_geometry=geometry,
            initial_camera_valid=bool(obs[36]), initial_fusion_valid=bool(obs[28]),
            level=int(self.level), obstacle_count=active,
            measured_initial_linear_mps=float(obs[30]), measured_initial_yaw_rps=float(obs[31]))
        return obs, dict(info, v18_condition=self.spawn_record)

    def step(self, action):
        self.no_translation = self.stuck = 0.
        return super().step(action)


def new_scene_env():
    return Stage1Env()

