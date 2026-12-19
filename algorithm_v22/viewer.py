"""Live 60 FPS diagnostic MuJoCo Viewer for paired SACurr-PPO checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

from algorithm_v20 import viewer as base
from algorithm_v22.env import SACurrPPOEnv
from algorithm_v22.train_sacurr import EXPECTED_HARDWARE_SHA, OUT, sha


def validate_metadata(folder):
    folder = Path(folder)
    for filename in ("model.zip", "vecnormalize.pkl", "metadata.json"):
        if not (folder / filename).is_file():
            raise FileNotFoundError(f"Missing paired checkpoint file: {folder / filename}")
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("algorithm_version") != "algorithm_v22" \
            or metadata.get("obs_dim") != 40 or metadata.get("action_dim") != 2:
        raise ValueError("Viewer accepts paired SACurr-PPO 40D/2D checkpoints only")
    if metadata.get("hardware_lock_sha256") != EXPECTED_HARDWARE_SHA:
        raise ValueError("Checkpoint hardware lock differs from the v2.2 lock")
    if metadata.get("safety_shield", False) or metadata.get("bc_used", False) \
            or metadata.get("teacher_used", False) or metadata.get("actor_privileged_state", False):
        raise ValueError("Viewer rejects shields, BC, teachers, and privileged actor inputs")
    return metadata


def make_norm_env(stage):
    from stable_baselines3.common.vec_env import DummyVecEnv
    return DummyVecEnv([lambda: SACurrPPOEnv(fixed_stage=int(stage))])


def main():
    if sha(OUT / "final_hardware_lock.json") != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("v2.2 hardware lock SHA mismatch")
    base.AlgorithmV20Env = SACurrPPOEnv
    base.make_norm_env = make_norm_env
    base.validate_metadata = validate_metadata
    base.main()


if __name__ == "__main__":
    main()
