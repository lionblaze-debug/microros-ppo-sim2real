from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v22.env import SACurrPPOEnv
from algorithm_v22.train_sacurr import EXPECTED_HARDWARE_SHA, HARDWARE_LOCK, SOURCE, same_state, sha


def main():
    if sha(HARDWARE_LOCK) != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("hardware lock SHA mismatch")
    env = DummyVecEnv([lambda: SACurrPPOEnv(worker_id=3, fixed_stage=7, hard_resampling=True)])
    norm = VecNormalize.load(str(SOURCE / "vecnormalize.pkl"), env)
    model = PPO.load(str(SOURCE / "model.zip"), env=norm, device="cpu")
    with (SOURCE / "optimizer_state.pkl").open("rb") as stream:
        optimizer = pickle.load(stream)
    result = dict(hardware_lock_sha256=sha(HARDWARE_LOCK),
        source_checkpoint_sha256=sha(SOURCE / "model.zip"),
        source_vecnormalize_sha256=sha(SOURCE / "vecnormalize.pkl"),
        optimizer_sidecar_sha256=sha(SOURCE / "optimizer_state.pkl"),
        optimizer_archive_matches_sidecar=same_state(model.policy.optimizer.state_dict(), optimizer),
        source_step=int(model.num_timesteps), observation_shape=list(model.observation_space.shape),
        action_shape=list(model.action_space.shape), seed_scenarios=[])
    for i in range(16):
        obs, info = env.envs[0].reset(seed=2_220_500 + i)
        spawn = dict(env.envs[0].spawn_record)
        packet = dict(info.get("sacurr_v22", {}))
        result["seed_scenarios"].append(dict(seed=2_220_500 + i,
            profile=packet.get("hard_profile"), satisfied=spawn.get("hard_profile_satisfied"),
            attempts=spawn.get("hard_profile_attempts"), distance_m=spawn.get("distance_m"),
            red_clearance_m=spawn.get("red_clearance_m"),
            red_wall_clearance_m=spawn.get("red_wall_clearance_m"),
            blue_wall_clearance_m=spawn.get("blue_wall_clearance_m"),
            red_obstacle_clearance_m=spawn.get("red_obstacle_clearance_m"),
            blue_obstacle_clearance_m=spawn.get("blue_obstacle_clearance_m"),
            camera_valid=bool(obs[36]), obstacles=spawn.get("obstacle_count")))
    norm.close()
    out = Path("outputs/algorithm_v22/preflight.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "seed_scenarios"}, indent=2))
    for row in result["seed_scenarios"]:
        print(json.dumps(row))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
