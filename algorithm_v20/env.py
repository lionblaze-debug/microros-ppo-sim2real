"""v2.0 telemetry-only wrapper around the locked v1.9 curriculum environment."""
from copy import deepcopy

from algorithm_v19.env import ProgressivePPOEnv, STAGES


class AlgorithmV20Env(ProgressivePPOEnv):
    """Adds auditable reset and reward telemetry; never changes the actor observation."""

    def __init__(self, **kwargs):
        self.episode_serial = 0
        self.continuous_distance_upper = None
        self._spawn_pending = False
        super().__init__(**kwargs)

    def set_continuous_distance_upper(self, upper):
        upper = float(upper)
        low0, high0 = STAGES[0]["distance"]
        low1, high1 = STAGES[1]["distance"]
        if not (high0 <= upper <= high1):
            raise ValueError(f"Continuous distance upper must be in [{high0}, {high1}], got {upper}")
        self.continuous_distance_upper = upper
        return dict(worker_id=self.worker_id, upper_m=upper)

    def _choose_lesson(self, seed):
        rng = super()._choose_lesson(seed)
        if self.continuous_distance_upper is not None and self.lesson_stage == 1:
            self.lesson = dict(self.lesson)
            self.lesson["distance"] = (float(STAGES[0]["distance"][0]),
                                       float(self.continuous_distance_upper))
        return rng

    def audited_curriculum(self):
        packet = super().audited_curriculum()
        packet["continuous_distance_upper_m"] = self.continuous_distance_upper
        packet["active_distance_range_m"] = list(self.lesson["distance"])
        packet["episode_serial"] = self.episode_serial
        return packet

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.episode_serial += 1
        self._spawn_pending = True
        info["algorithm_v20"] = self._telemetry()
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        info["algorithm_v20"] = self._telemetry(reward_terms=info.get("reward_terms", {}),
                                                 include_spawn=self._spawn_pending)
        self._spawn_pending = False
        return observation, reward, terminated, truncated, info

    def _telemetry(self, reward_terms=None, include_spawn=True):
        # This dictionary is diagnostic-only and is never concatenated into obs.
        return dict(worker_id=self.worker_id, episode_serial=self.episode_serial,
                    current_stage=self.current_stage, lesson_stage=self.lesson_stage,
                    history_stages=list(self.history_stages), current_fraction=self.current_fraction,
                    obstacle_count=int(self.lesson["obstacles"]),
                    distance_range_m=list(self.lesson["distance"]),
                    continuous_distance_upper_m=self.continuous_distance_upper,
                    spawn_record=deepcopy(self.spawn_record) if include_spawn else None,
                    reward_terms=dict(reward_terms or {}))

    def rng_snapshot(self):
        bitgen = getattr(getattr(self, "np_random", None), "bit_generator", None)
        return dict(worker_id=self.worker_id, episode_serial=self.episode_serial,
                    rng_state=deepcopy(bitgen.state) if bitgen is not None else None,
                    lesson_stage=self.lesson_stage, current_stage=self.current_stage,
                    continuous_distance_upper_m=self.continuous_distance_upper,
                    mujoco_time=float(self.data.time))
