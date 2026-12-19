"""Forensic deterministic L5 evaluation and replayable action probes.

All intervention branches are offline diagnostics only. They never enter PPO
rollouts or modify the saved policy / environment configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from deployment.action_adapter import twist, saturate
from project_autonomy.frozen_candidate_screen import LOCK_SHA, ci


ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def evaluate_one(model, norm, seed: int, stage: int, intervention=None):
    env = ProgressivePPOEnv(fixed_stage=int(stage))
    try:
        obs, _ = env.reset(seed=int(seed))
        spawn = dict(env.spawn_record)
        rows, total_return = [], 0.0
        tick = 0
        intervention_meta = None
        while True:
            normalized = norm.normalize_obs(np.asarray(obs, dtype=np.float32))
            tensor = torch.as_tensor(normalized, dtype=torch.float32, device=model.device).reshape(1, -1)
            with torch.no_grad():
                dist = model.policy.get_distribution(tensor)
                mean = dist.distribution.mean.detach().cpu().numpy().reshape(2)
                std = dist.distribution.stddev.detach().cpu().numpy().reshape(2)
            action = np.clip(mean, env.action_space.low, env.action_space.high).astype(np.float32)
            intervention_label = None
            if intervention and intervention["start_step"] <= tick < intervention["end_step"]:
                kind = intervention["kind"]
                if kind == "reduce_forward":
                    action[0] = np.clip(min(float(action[0]) - 0.50, 0.0), -1.0, 1.0)
                elif kind == "stop":
                    action[:] = 0.0
                elif kind == "turn":
                    sign = float(np.sign(action[1])) or 1.0
                    action[:] = [0.0, 0.35 * sign]
                elif kind == "reverse":
                    action[0] = -0.25
                else:
                    raise ValueError(kind)
                intervention_label = kind
                intervention_meta = dict(kind=kind, start_step=int(intervention["start_step"]),
                                         end_step=int(intervention["end_step"]))
            requested = twist(action, env.cfg["red"])
            command = saturate(requested, env.cfg["red"])
            before = float(np.linalg.norm(env.data.xpos[env.blue_body, :2] - env.data.xpos[env.red_body, :2]))
            obs, reward, terminated, truncated, info = env.step(action)
            yaw = float(env.yaw(env.data.xmat[env.red_body]))
            world_v = np.asarray(env.data.qvel[env.red_v:env.red_v + 2], dtype=float)
            body_forward = float(np.dot(world_v, [np.cos(yaw), np.sin(yaw)]))
            tick += 1
            total_return += float(reward)
            rows.append(dict(
                step=tick, time_s=float(env.data.time), distance_m=float(info["distance"]),
                actor_mean=mean.astype(float).tolist(), actor_std=std.astype(float).tolist(),
                executed_action=action.astype(float).tolist(), requested_twist=requested.astype(float).tolist(),
                wheel_saturated_command=command.astype(float).tolist(), applied_drive_command=env.red.last.astype(float).tolist(),
                actual_world_velocity=world_v.tolist(), actual_body_forward_mps=body_forward,
                actual_yaw_rate_rps=float(env.data.qvel[env.red_v + 5]),
                radial_closing_mps=float((before - info["distance"]) / env.cfg["control_dt"]),
                fusion_valid=bool(obs[28]), fusion_age_s=float(obs[29]), camera_valid=bool(obs[36]),
                camera_age_s=float(obs[37]), estimated_relative_position=obs[24:26].astype(float).tolist(),
                estimated_relative_velocity=obs[26:28].astype(float).tolist(),
                capture_hold_s=float(env.hold), reward=float(reward), reward_terms=info.get("reward_terms", {}),
                intervention=intervention_label, outcome=str(info.get("outcome", ""))))
            if terminated or truncated:
                break
        return dict(seed=int(seed), stage=int(stage), initial_condition=spawn,
                    outcome=str(info["outcome"] or "timeout"), steps=tick, raw_return=total_return,
                    intervention=intervention_meta, trace=rows)
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--seed-base", type=int, default=3_900_405_000)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    cp = args.checkpoint.resolve()
    meta = json.loads((cp / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA or meta.get("obs_dim") != 40 or meta.get("action_dim") != 2:
        raise RuntimeError("checkpoint does not match locked hardware / Actor interface")
    torch.set_num_threads(1)
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=5)])
    try:
        norm = VecNormalize.load(str(cp / "vecnormalize.pkl"), raw)
        norm.training = False
        norm.norm_reward = False
        model = PPO.load(str(cp / "model.zip"), env=norm, device="cpu")
        if int(model.num_timesteps) != int(meta["global_step"]):
            raise RuntimeError("model checkpoint step and metadata disagree")
        episodes = [evaluate_one(model, norm, args.seed_base + i, 5) for i in range(args.episodes)]
        outcomes = {}
        for ep in episodes:
            outcomes[ep["outcome"]] = outcomes.get(ep["outcome"], 0) + 1
        captures = outcomes.get("capture", 0)
        collisions = outcomes.get("target_contact", 0) + outcomes.get("red_collision", 0)
        flat = [row for ep in episodes for row in ep["trace"]]
        mean_saturated = [float(np.mean([abs(x["actor_mean"][i]) >= 1 for x in flat])) for i in range(2)]
        action_saturated = [float(np.mean([abs(x["actor_mean"][i]) > 1 for x in flat])) for i in range(2)]
        command = [x["wheel_saturated_command"] for x in flat]
        packet = dict(
            candidate_checkpoint=str(cp), global_step=int(model.num_timesteps),
            model_sha256=sha(cp / "model.zip"), vecnormalize_sha256=sha(cp / "vecnormalize.pkl"),
            hardware_lock_sha256=meta["hardware_lock_sha256"], stage=5, episodes=args.episodes,
            seed_base=args.seed_base, deterministic=True, evaluation_kind="paired_development_diagnostic",
            final_holdout_used=False,
            summary=dict(outcomes=outcomes, captures=captures, collisions=collisions,
                         timeouts=outcomes.get("timeout", 0), capture_rate=captures / args.episodes,
                         collision_rate=collisions / args.episodes,
                         capture_rate_wilson_95=ci(captures, args.episodes),
                         collision_rate_wilson_95=ci(collisions, args.episodes),
                         deterministic_actor_mean_abs_ge_1_fraction=mean_saturated,
                         deterministic_actor_mean_abs_gt_1_fraction=action_saturated,
                         mean_requested_linear_mps=float(np.mean([x[0] for x in [twist(r["executed_action"], {"v_max": .48, "omega_max": 3.0}) for r in flat]])),
                         wheel_saturated_forward_mps_fraction_gt_030=float(np.mean([x[0] > .30 for x in command])),
                         action_eval_note="actor_mean is captured before predict-equivalent clipping; executed_action is what the environment receives"),
            episodes_data=episodes)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "summary": packet["summary"]}, ensure_ascii=False), flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
