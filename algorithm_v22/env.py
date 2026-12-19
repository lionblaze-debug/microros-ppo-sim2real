"""Reset-boundary hard-case sampling on top of the locked v2.0 task environment."""
from __future__ import annotations

import copy

import numpy as np

from algorithm_v20.env import AlgorithmV20Env


# The third sampled worker follows observed failure frequencies: close approaches and
# obstacle approaches receive twice the reset frequency of wall/search profiles.
HARD_PROFILES = ("capture_approach", "obstacle_approach", "capture_approach",
                 "obstacle_approach", "wall_turn", "search_reacquire")


class SACurrPPOEnv(AlgorithmV20Env):
    """Adds auditable sampling distributions; physics, sensors and Actor inputs are untouched."""

    def __init__(self, *, hard_resampling=False, **kwargs):
        self.hard_resampling = bool(hard_resampling)
        self.v22_episode = 0
        self.hard_profile = "standard"
        self.hard_profile_satisfied = True
        self.hard_profile_attempts = 0
        super().__init__(**kwargs)

    def set_fixed_stage(self, stage):
        """Change only the next reset's lesson. The current episode is left intact."""
        stage = int(stage)
        if stage not in (0, 1, 2, 3, 4, 5, 6, 7):
            raise ValueError(f"Unknown SACurr-PPO stage {stage}")
        self.fixed_stage = stage
        self.current_stage = stage
        return dict(worker_id=self.worker_id, next_reset_stage=stage,
                    current_episode_stage=int(self.lesson_stage))

    def _choose_lesson(self, seed):
        rng = super()._choose_lesson(seed)
        self.hard_profile = "standard"
        if self.hard_resampling and self.lesson_stage == 7:
            self.hard_profile = HARD_PROFILES[(self.v22_episode - 1) % len(HARD_PROFILES)]
            if self.hard_profile == "search_reacquire":
                self.lesson["visible_probability"] = 0.0
        return rng

    def _wall_clearance(self, point):
        point = np.asarray(point, dtype=float)
        return float(self.cfg["arena_half"] - np.max(np.abs(point)))

    def _obstacle_clearance(self, point):
        point = np.asarray(point, dtype=float)
        value = None
        for index, (geom, slot) in enumerate(zip(self.obstacles, self.obstacle_slots)):
            if self.model.geom_contype[geom] == 0:
                continue
            center = self.data.mocap_pos[slot, :2]
            radius = (float(np.linalg.norm(self.model.geom_size[geom][:2])) if index % 2 == 0
                      else float(self.model.geom_size[geom][0]))
            distance = float(np.linalg.norm(point - center) - radius)
            value = distance if value is None else min(value, distance)
        return value

    def _clearance(self, point):
        obstacle = self._obstacle_clearance(point)
        return self._wall_clearance(point) if obstacle is None else min(self._wall_clearance(point), obstacle)

    @staticmethod
    def _heading_alignment(point, yaw, target):
        delta = np.asarray(target, dtype=float) - np.asarray(point, dtype=float)
        norm = float(np.linalg.norm(delta))
        if norm < 1e-9:
            return -1.0
        heading = np.array([np.cos(float(yaw)), np.sin(float(yaw))])
        return float(np.dot(heading, delta / norm))

    def _nearest_obstacle_target(self, point):
        best = None
        for index, (geom, slot) in enumerate(zip(self.obstacles, self.obstacle_slots)):
            if self.model.geom_contype[geom] == 0:
                continue
            center = self.data.mocap_pos[slot, :2].copy()
            radius = (float(np.linalg.norm(self.model.geom_size[geom][:2]) if index % 2 == 0
                           else self.model.geom_size[geom][0]))
            clearance = float(np.linalg.norm(np.asarray(point) - center) - radius)
            if best is None or clearance < best[0]:
                best = (clearance, center)
        return best

    def _nearest_wall_target(self, point):
        point = np.asarray(point, dtype=float)
        distances = np.array([self.cfg["arena_half"] - point[0],
                              self.cfg["arena_half"] + point[0],
                              self.cfg["arena_half"] - point[1],
                              self.cfg["arena_half"] + point[1]])
        targets = np.array([[self.cfg["arena_half"], point[1]],
                            [-self.cfg["arena_half"], point[1]],
                            [point[0], self.cfg["arena_half"]],
                            [point[0], -self.cfg["arena_half"]]])
        return float(np.min(distances)), targets[int(np.argmin(distances))]

    def _profile_matches(self, spawn, requested_visible):
        red_clearance = self._clearance(spawn["red"])
        blue_clearance = self._clearance(spawn["blue"])
        if self.hard_profile == "capture_approach":
            return 0.82 <= spawn["distance"] <= 1.25
        if self.hard_profile == "wall_turn":
            wall_clearance, wall_target = self._nearest_wall_target(spawn["red"])
            facing_wall = self._heading_alignment(spawn["red"], spawn["yaw"], wall_target)
            return (0.34 < wall_clearance <= 0.90 and spawn["distance"] <= 2.2
                    and facing_wall >= 0.50)
        if self.hard_profile == "obstacle_approach":
            nearest = self._nearest_obstacle_target(spawn["red"])
            if nearest is None:
                return False
            obstacle_clearance, obstacle_target = nearest
            facing_obstacle = self._heading_alignment(spawn["red"], spawn["yaw"], obstacle_target)
            return 0.34 < obstacle_clearance <= 0.72 and facing_obstacle >= 0.50
        if self.hard_profile == "search_reacquire":
            return not requested_visible and not self._camera_geometry()
        return True

    def _select_spawn(self, rng, requested_visible):
        if self.hard_profile == "standard" or self.lesson_stage != 7:
            spawn = super()._select_spawn(rng, requested_visible)
            self.hard_profile_satisfied, self.hard_profile_attempts = True, 1
            return spawn

        if self.hard_profile == "capture_approach":
            # A strict subset of the original Level-7 initial-distance distribution.
            self.lesson = dict(self.lesson)
            self.lesson["distance"] = (0.82, 1.25)

        spawn = None
        self.hard_profile_satisfied = False
        self.hard_profile_attempts = 0
        for attempt in range(64):
            candidate = super()._select_spawn(rng, requested_visible)
            spawn = candidate
            self.hard_profile_attempts = attempt + 1
            if self._profile_matches(candidate, requested_visible):
                self.hard_profile_satisfied = True
                break
        spawn["hard_profile"] = self.hard_profile
        spawn["hard_profile_satisfied"] = self.hard_profile_satisfied
        spawn["hard_profile_attempts"] = self.hard_profile_attempts
        spawn["red_wall_obstacle_clearance_m"] = self._clearance(spawn["red"])
        spawn["blue_wall_obstacle_clearance_m"] = self._clearance(spawn["blue"])
        return spawn

    def reset(self, *, seed=None, options=None):
        self.v22_episode += 1
        observation, info = super().reset(seed=seed, options=options)
        if self.spawn_record:
            red = self.spawn_record.get("red_xy")
            blue = self.spawn_record.get("blue_xy")
            self.spawn_record.update(hard_profile=self.hard_profile,
                hard_profile_satisfied=bool(self.hard_profile_satisfied),
                hard_profile_attempts=int(self.hard_profile_attempts),
                red_clearance_m=self._clearance(red) if red is not None else None,
                blue_clearance_m=self._clearance(blue) if blue is not None else None,
                red_wall_clearance_m=self._wall_clearance(red) if red is not None else None,
                blue_wall_clearance_m=self._wall_clearance(blue) if blue is not None else None,
                red_obstacle_clearance_m=self._obstacle_clearance(red) if red is not None else None,
                blue_obstacle_clearance_m=self._obstacle_clearance(blue) if blue is not None else None)
        info["sacurr_v22"] = self._v22_telemetry(include_spawn=True)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        info["sacurr_v22"] = self._v22_telemetry(
            include_spawn=bool(info.get("algorithm_v20", {}).get("spawn_record")))
        return observation, reward, terminated, truncated, info

    def _v22_telemetry(self, *, include_spawn):
        return dict(worker_id=self.worker_id, episode_serial=int(self.v22_episode),
            configured_next_reset_stage=int(self.fixed_stage),
            active_stage=int(self.lesson_stage), hard_resampling=self.hard_resampling,
            hard_profile=self.hard_profile,
            hard_profile_satisfied=bool(self.hard_profile_satisfied),
            hard_profile_attempts=int(self.hard_profile_attempts),
            obstacle_count=int(self.lesson["obstacles"]),
            blue_speed_scale=float(self.lesson["speed_scale"]),
            spawn_record=copy.deepcopy(self.spawn_record) if include_spawn else None)

    def rng_snapshot(self):
        packet = super().rng_snapshot()
        packet.update(v22_episode=int(self.v22_episode), hard_profile=self.hard_profile,
                      hard_profile_satisfied=bool(self.hard_profile_satisfied),
                      hard_profile_attempts=int(self.hard_profile_attempts))
        return packet

    def restore_rng_snapshot(self, packet):
        state = packet.get("rng_state")
        if state is not None and self.np_random is not None:
            self.np_random.bit_generator.state = copy.deepcopy(state)
        self.v22_episode = int(packet.get("v22_episode", self.v22_episode))
        self.hard_profile = str(packet.get("hard_profile", self.hard_profile))
        self.hard_profile_satisfied = bool(packet.get("hard_profile_satisfied", self.hard_profile_satisfied))
        self.hard_profile_attempts = int(packet.get("hard_profile_attempts", self.hard_profile_attempts))
        return dict(worker_id=self.worker_id, restored_rng=state is not None,
                    reset_state_not_restored=True)
