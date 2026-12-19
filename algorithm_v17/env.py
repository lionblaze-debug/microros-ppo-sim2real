"""New static-empty development conditions and near-closure reward ablation."""
import mujoco
import numpy as np

from algorithm_v15.env import DiagnosticEnv
from algorithm_v16.env import CaptureAwareEnv
from algorithm_v16.env import OUT as V16_OUT

OUT = V16_OUT.parent / "algorithm_v17"
DEV_SEEDS = tuple(range(798001, 798065))
TRAIN_SEEDS = (799001, 799101)
GAMMA = .99


def condition_for_seed(seed):
    """64 balanced static-target conditions with target always geometrically visible."""
    index = (int(seed) - DEV_SEEDS[0]) % len(DEV_SEEDS)
    distance = (.70, 1.15, 1.65, 2.15)[index % 4]
    direction = (index // 4) % 4 * (np.pi / 2)
    yaw_offset = (-.24, .24)[(index // 16) % 2]
    pan = (-.10, .10)[(index // 32) % 2]
    tilt = (-.06, .06)[(index // 8) % 2]
    return dict(index=index, distance_m=distance, target_direction_rad=direction,
        red_yaw_offset_rad=yaw_offset, gimbal_pan_rad=pan, gimbal_tilt_rad=tilt)


class StaticConditionedEnv(CaptureAwareEnv):
    """Stationary target, no obstacles; balanced visible target initial conditions."""
    def __init__(self, **kwargs):
        super().__init__(perception="real", reward_arm="original",
                         initial_visibility="random", **kwargs)

    def _camera_visibility(self):
        optical = self.data.site_xmat[self.optics].reshape(3, 3)
        offset = self.data.geom_xpos[self.marker] - self.data.site_xpos[self.optics]
        camera = offset @ optical
        vfov = np.radians(self.hw["camera"]["vfov_deg"])
        hfov = 2 * np.arctan(self.hw["camera"]["width"] / self.hw["camera"]["height"]
                             * np.tan(vfov / 2))
        horizontal = float(np.arctan2(camera[1], camera[0]))
        vertical = float(np.arctan2(camera[2], camera[0]))
        distance = float(np.linalg.norm(offset))
        return dict(horizontal_rad=horizontal, vertical_rad=vertical, distance_m=distance,
            geometrically_visible=bool(camera[0] > 0 and abs(horizontal) <= hfov/2
                and abs(vertical) <= vfov/2 and distance <= self.hw["camera"]["range"]))

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        condition = condition_for_seed(seed if seed is not None else int(self.np_random.integers(DEV_SEEDS[0], DEV_SEEDS[-1]+1)))
        self.evader.command = lambda *_: np.zeros(2)
        direction = condition["target_direction_rad"]
        distance = condition["distance_m"]
        self.data.qpos[self.red_q:self.red_q+2] = [0., 0.]
        self.data.qpos[self.blue_q:self.blue_q+2] = distance*np.array([np.cos(direction),np.sin(direction)])
        yaw = direction + condition["red_yaw_offset_rad"]
        self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        self.data.qvel[:] = 0.
        self.configure()
        self.evader.command = lambda *_: np.zeros(2)
        pan_tilt = np.asarray([condition["gimbal_pan_rad"],condition["gimbal_tilt_rad"]])
        self.data.qpos[self.servo_joint] = pan_tilt
        self.gimbal.applied = pan_tilt.copy()
        self.gimbal.setpoint = pan_tilt.copy()
        self.gimbal.estimated = pan_tilt.copy()
        self.gimbal.backlash_center = pan_tilt.copy()
        mujoco.mj_forward(self.model,self.data)
        visibility = self._camera_visibility()
        if not visibility["geometrically_visible"]:
            raise RuntimeError(f"New v1.7 dev condition is outside camera FOV: {condition}, {visibility}")
        self.sample()
        for _ in range(3):
            observation, _, terminated, truncated, _ = DiagnosticEnv.step(self,np.zeros(2,np.float32))
            if terminated or truncated:
                raise RuntimeError("Sensor warm-up ended a v1.7 development episode")
        observation = self.observe()
        self.spawn_record = dict(condition, camera_geometry=visibility,
            initial_camera_valid=bool(observation[36]), initial_fusion_valid=bool(observation[28]),
            level=int(self.level),obstacle_count=int(self.spawn_record["count"]))
        return observation,dict(info, v17_condition=self.spawn_record)

    def step(self, action):
        self.no_translation = self.stuck = 0.
        return super().step(action)


class ClosingSpeedRewardEnv(CaptureAwareEnv):
    """Preserve original progress and add only a local radial-closure speed cost."""
    def __init__(self, *, k_close=8.0, onset_m=0.90, **kwargs):
        # These semantics are fixed for the ablation; accept the common
        # constructor kwargs from the baseline factory without duplicate args.
        kwargs.pop("perception", None)
        kwargs.pop("reward_arm", None)
        initial_visibility = kwargs.pop("initial_visibility", "visible")
        super().__init__(perception="real", reward_arm="original",
                         initial_visibility=initial_visibility, **kwargs)
        self.k_close=float(k_close)
        self.closing_limit=float(self.base_config["capture_max_closing_mps"])
        self.onset_m=float(onset_m)

    def step(self,action):
        red_before=self.data.xpos[self.red_body,:2].copy()
        blue_before=self.data.xpos[self.blue_body,:2].copy()
        d_before=float(np.linalg.norm(blue_before-red_before))
        obs,reward,terminated,truncated,info=super().step(action)
        d_after=float(info["distance"])
        closing=(d_before-d_after)/self.cfg["control_dt"]
        width=max(1e-6,self.onset_m-self.distance_max_m)
        weight=float(np.clip((self.onset_m-d_after)/width,0.,1.))
        excess=max(0.,closing-self.closing_limit)
        penalty=-self.k_close*weight*excess*excess
        terms=dict(info["reward_terms"])
        terms["near_close_speed"]=float(penalty)
        info["reward_terms_original"]=dict(info["reward_terms"])
        info["reward_terms"]=terms
        info["radial_closing_mps_v17"]=float(closing)
        info["close_speed_weight_v17"]=weight
        info["near_close_speed_penalty_v17"]=float(penalty)
        return obs,float(reward+penalty),terminated,truncated,info
