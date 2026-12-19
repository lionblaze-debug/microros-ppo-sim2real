"""Replays historical collision seeds and persists MuJoCo contact geom pairs."""
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

from algorithm_v21.collision_diag import ROOT, SOURCE, make_norm
from algorithm_v20.env import AlgorithmV20Env
from deployment.action_adapter import twist


def replay(seed, model, norm):
    env = AlgorithmV20Env(fixed_stage=1)
    try:
        obs, _ = env.reset(seed=int(seed))
        final_action = None
        final_reward = None
        final_info = None
        while True:
            normalized = norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
            action, _ = model.predict(normalized, deterministic=True)
            final_action = np.asarray(action, dtype=np.float32).reshape(-1)[:2].copy()
            obs, final_reward, terminated, truncated, final_info = env.step(final_action)
            if terminated or truncated:
                break
        pairs = []
        for index in range(env.data.ncon):
            contact = env.data.contact[index]
            if contact.dist > 0 or env.floor in contact.geom:
                continue
            geoms = [int(value) for value in contact.geom]
            pairs.append(dict(
                geoms=[mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, geom) for geom in geoms],
                bodies=[mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY,
                                          int(env.model.geom_bodyid[geom])) for geom in geoms],
                penetration_m=float(-contact.dist), position_m=np.asarray(contact.pos, dtype=float).tolist()))
        red_v = env.data.qvel[env.red_v:env.red_v + 2]
        red_yaw = env.yaw(env.data.xmat[env.red_body])
        measured_v = float(np.dot(red_v, [np.cos(red_yaw), np.sin(red_yaw)]))
        red = env.data.qpos[env.red_q:env.red_q + 2]
        blue = env.data.qpos[env.blue_q:env.blue_q + 2]
        clipped = np.clip(final_action, env.action_space.low, env.action_space.high)
        return dict(seed=int(seed), stage=1, obstacle_count=int(env.lesson["obstacles"]),
            outcome=str(final_info.get("outcome", "")), target_center_distance_m=float(np.linalg.norm(blue-red)),
            red_xy_m=red.astype(float).tolist(), blue_xy_m=blue.astype(float).tolist(),
            red_forward_speed_mps=measured_v,
            nearest_lidar_sector_m=float(np.min(obs[:24])), camera_valid=bool(obs[36] >= .5),
            fresh_fusion_valid=bool(obs[28] >= .5), target_estimate_age_s=float(obs[29]),
            ppo_raw_action=final_action.astype(float).tolist(), clipped_action=clipped.astype(float).tolist(),
            requested_twist=twist(clipped, env.cfg["red"]).tolist(), reward=float(final_reward),
            contacts=pairs, interpret_as_diagnostic_only=True)
    finally:
        env.close()


def main():
    torch.set_num_threads(1)
    norm = make_norm(1)
    model = PPO.load(SOURCE / "model.zip", device="cpu")
    try:
        rows = [replay(seed, model, norm) for seed in (1_481_011, 1_481_039)]
    finally:
        norm.close()
    path = ROOT / "outputs" / "algorithm_v21" / "collision_diagnosis" / "contact_geom_replay.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(source_checkpoint=str(SOURCE), source_split="historical confirmation; replay only",
        final_holdout_used=False, tuning_or_selection_allowed=False, events=rows),
        indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"saved": str(path), "events": [{"seed": row["seed"], "outcome": row["outcome"],
        "contacts": [pair["geoms"] for pair in row["contacts"]]} for row in rows]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
