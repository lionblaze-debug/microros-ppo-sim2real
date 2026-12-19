"""Strict boundary validator for the hardware_v11 40D sensor-fusion observation."""
from __future__ import annotations

import numpy as np


OBSERVATION_DIM = 40


def validate_observation(values):
    obs = np.asarray(values, dtype=np.float32)
    if obs.shape != (OBSERVATION_DIM,):
        raise ValueError(f"Expected hardware_v11 observation shape (40,), got {obs.shape}")
    if not np.all(np.isfinite(obs)):
        raise ValueError("Observation contains NaN or Inf")
    if obs[28] not in (0.0, 1.0) or obs[36] not in (0.0, 1.0):
        raise ValueError("Fusion and camera validity features must be binary")
    if not 0.0 <= obs[29] <= 0.55 or not 0.0 <= obs[37] <= 0.22:
        raise ValueError("Observation age fields are outside the locked hardware_v11 ranges")
    return obs


def normalized_twist(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise ValueError("PPO action must be two finite normalized values")
    action = np.clip(action, -1.0, 1.0)
    return float(action[0] * 0.48), float(action[1] * 3.0)
