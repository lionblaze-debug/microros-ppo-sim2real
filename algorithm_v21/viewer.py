"""Live 60 FPS Viewer entry point for algorithm_v21 pure-PPO checkpoints."""
import json
from pathlib import Path

import numpy as np

from algorithm_v12.diagnose import freeze
from algorithm_v20 import viewer as base
from algorithm_v20.env import AlgorithmV20Env

ORIGINAL_OVERLAY = base.overlay


class AlgorithmV21Env(AlgorithmV20Env):
    """Adds display-only radial-closing telemetry; it never changes actor input."""
    def step(self, action):
        before = float(np.linalg.norm(self.data.xpos[self.blue_body, :2] - self.data.xpos[self.red_body, :2]))
        obs, reward, terminated, truncated, info = super().step(action)
        after = float(info["distance"])
        info["v21_display_radial_closing_mps"] = (before - after) / float(self.cfg["control_dt"])
        return obs, reward, terminated, truncated, info


def make_norm_env(stage):
    from stable_baselines3.common.vec_env import DummyVecEnv
    return DummyVecEnv([lambda: AlgorithmV21Env(fixed_stage=int(stage))])


def validate_metadata(folder):
    folder = Path(folder)
    for filename in ("model.zip", "vecnormalize.pkl", "metadata.json"):
        if not (folder / filename).is_file():
            raise FileNotFoundError(f"Missing paired checkpoint file: {folder / filename}")
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    version = metadata.get("algorithm_version")
    dims_ok = ((metadata.get("observation_shape") == [40] and metadata.get("action_shape") == [2])
               if version == "algorithm_v19" else
               (metadata.get("obs_dim") == 40 and metadata.get("action_dim") == 2))
    if version not in ("algorithm_v19", "algorithm_v20", "algorithm_v21") or not dims_ok:
        raise ValueError("Viewer accepts only a 40D/2D pure-PPO v1.9/v2.0/v2.1 checkpoint")
    if metadata.get("safety_shield", False) or metadata.get("teacher_used", False) \
            or metadata.get("bc_used", False) or metadata.get("bc_initialized", False):
        raise ValueError("Viewer rejects shielded, teacher, or BC-initialized checkpoints")
    if metadata.get("hardware_lock_sha256") != freeze():
        raise ValueError("Checkpoint hardware lock does not match this workspace")
    return metadata


def overlay(env, laser, fps, state):
    panels = ORIGINAL_OVERLAY(env, laser, fps, state)
    if not panels:
        return panels
    scale, pos, labels, values = panels[0]
    closing = state["info"].get("v21_display_radial_closing_mps")
    closing_text = "n/a" if closing is None else f"{closing:+.3f} m/s"
    panels[0] = (scale, pos, labels + "\nRadial closing (diagnostic)", values + "\n" + closing_text)
    return panels


def main():
    # Reuse the maintained hardware Viewer, replacing only the checkpoint validator,
    # environment constructor and diagnostic overlay. PPO still owns all base actions.
    base.AlgorithmV20Env = AlgorithmV21Env
    base.make_norm_env = make_norm_env
    base.validate_metadata = validate_metadata
    base.overlay = overlay
    base.main()


if __name__ == "__main__":
    main()
