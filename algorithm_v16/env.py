"""Capture-aware reward and perception ablations on the frozen v1.5 task."""
import mujoco
import numpy as np

from algorithm_v14.train import PARAMS
from algorithm_v15.env import DiagnosticEnv, OUT as V15_OUT
from sensors.lidar import rotation

OUT = V15_OUT.parent / "algorithm_v16"
CAPTURE_MIN_M = 0.20


def distance_error(distance, minimum, maximum):
    return max(distance - maximum, minimum - distance, 0.0)


def distance_potential(distance, minimum, maximum):
    return -distance_error(distance, minimum, maximum)


class CaptureAwareEnv(DiagnosticEnv):
    def __init__(self, *, perception="real", reward_arm="original",
                 initial_visibility="visible", **kwargs):
        level = 1 if initial_visibility == "visible" else 4
        super().__init__("static_empty", **kwargs)
        if perception not in ("real", "ideal"):
            raise ValueError(f"Unknown perception treatment: {perception}")
        if reward_arm not in ("original", "window_potential"):
            raise ValueError(f"Unknown reward arm: {reward_arm}")
        if initial_visibility not in ("visible", "random"):
            raise ValueError(f"Unknown initial visibility treatment: {initial_visibility}")
        self.perception = perception
        self.reward_arm = reward_arm
        self.initial_visibility = initial_visibility
        self.level = level
        self.distance_min_m = CAPTURE_MIN_M
        self.distance_max_m = float(self.base_config["capture_center_m"])
        self.gamma = float(PARAMS["gamma"])

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.evader.command = lambda *_: np.zeros(2)
        if self.initial_visibility == "visible":
            red = self.data.qpos[self.red_q:self.red_q + 2]
            blue = self.data.qpos[self.blue_q:self.blue_q + 2]
            bearing = float(np.arctan2(*(blue - red)[::-1]))
            self.data.qpos[self.red_q + 3:self.red_q + 7] = [
                np.cos(bearing / 2), 0.0, 0.0, np.sin(bearing / 2)]
            mujoco.mj_forward(self.model, self.data)
            self.spawn_record["relative_heading"] = 0.0
            # Reinitialize the timestamped sensors at the same physical spawn pose.
            self.configure()
            self.evader.command = lambda *_: np.zeros(2)
            self.sample()
            # Let delayed, timestamped camera packets arrive before the first policy action.
            for _ in range(3):
                obs, _, terminated, truncated, _ = DiagnosticEnv.step(self, np.zeros(2))
                if terminated or truncated:
                    raise RuntimeError("Visible-target sensor warm-up ended the diagnostic episode")
            obs = self.observe()
        self.spawn_record["initial_camera_valid"] = bool(obs[36])
        optical = self.data.site_xmat[self.optics].reshape(3, 3)
        offset = self.data.geom_xpos[self.marker] - self.data.site_xpos[self.optics]
        target_camera = offset @ optical
        vfov = np.radians(self.hw["camera"]["vfov_deg"])
        hfov = 2 * np.arctan(self.hw["camera"]["width"] / self.hw["camera"]["height"]
                             * np.tan(vfov / 2))
        self.spawn_record["initial_camera_horizontal_angle_rad"] = float(
            np.arctan2(target_camera[1], target_camera[0]))
        self.spawn_record["initial_camera_vertical_angle_rad"] = float(
            np.arctan2(target_camera[2], target_camera[0]))
        self.spawn_record["initial_camera_geometry_visible"] = bool(
            target_camera[0] > 0
            and abs(self.spawn_record["initial_camera_horizontal_angle_rad"]) <= hfov / 2
            and abs(self.spawn_record["initial_camera_vertical_angle_rad"]) <= vfov / 2
            and np.linalg.norm(offset) <= self.hw["camera"]["range"])
        if self.perception == "ideal":
            obs = self._ideal_target_fields(obs)
        self.initial_camera_valid = bool(obs[36])
        return obs, info

    def _ideal_target_fields(self, observation):
        """Replace only target-relative state, validity, and age for diagnosis."""
        red = self.data.xpos[self.red_body][:2]
        blue = self.data.xpos[self.blue_body][:2]
        yaw = self.yaw(self.data.xmat[self.red_body])
        body_rotation = rotation(yaw)
        relative = body_rotation.T @ (blue - red)
        red_velocity = self.data.qvel[self.red_v:self.red_v + 2]
        blue_dof = self.model.joint("blue_root").dofadr.item()
        blue_velocity = self.data.qvel[blue_dof:blue_dof + 2]
        omega = self.data.qvel[self.red_v + 5]
        relative_velocity = (body_rotation.T @ (blue_velocity - red_velocity)
                             - omega * np.array([-relative[1], relative[0]]))
        result = observation.copy()
        result[24:30] = np.r_[relative, relative_velocity, 1.0, 0.0]
        return result

    def observe(self):
        result = super().observe()
        if self.perception == "ideal":
            result = self._ideal_target_fields(result)
        return result

    def step(self, action):
        red_before = self.data.xpos[self.red_body][:2].copy()
        blue_before = self.data.xpos[self.blue_body][:2].copy()
        distance_before = float(np.linalg.norm(blue_before - red_before))
        result = super().step(action)
        obs, reward, terminated, truncated, info = result
        terms = dict(info["reward_terms"])
        original_terms = dict(terms)
        if self.reward_arm == "window_potential":
            before = distance_potential(distance_before, self.distance_min_m, self.distance_max_m)
            after = distance_potential(info["distance"], self.distance_min_m, self.distance_max_m)
            # Terminal states are absorbing with zero potential.
            if terminated:
                after = 0.0
            terms["progress"] = self.cfg["reward"]["progress"] * (self.gamma * after - before)
            info["window_potential_progress"] = float(terms["progress"])
        info["reward_terms"] = terms
        info["reward_terms_original"] = original_terms
        info["reward_original"] = float(sum(original_terms.values()))
        info["reward_progress_original"] = float(original_terms["progress"])
        reward = float(sum(terms.values()))
        if self.perception == "ideal":
            obs = self._ideal_target_fields(obs)
        return obs, reward, terminated, truncated, info


