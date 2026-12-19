"""Replay a selected L7 development screen with geometric/contact detail; never uses holdout seeds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v22.env import SACurrPPOEnv
from algorithm_v22.train_sacurr import OUT, RUN, write_json


def geom_name(model, idx):
    try:
        return model.geom(int(idx)).name or f"geom_{idx}"
    except Exception:
        return f"geom_{idx}"


def terminal_contacts(env):
    rows = []
    for i in range(int(env.data.ncon)):
        contact = env.data.contact[i]
        if float(contact.dist) <= 0.0:
            rows.append(dict(geom1=geom_name(env.model, contact.geom1),
                geom2=geom_name(env.model, contact.geom2), penetration_m=float(-contact.dist)))
    return rows


def episode(model, norm, seed):
    env = SACurrPPOEnv(worker_id=0, fixed_stage=7)
    try:
        obs, _ = env.reset(seed=int(seed))
        event_contact_pairs = []
        episode_contact_pairs = []
        original_contacts = env.contacts

        def traced_contacts():
            result = original_contacts()
            red_hit, blue_hit, target_hit, _ = result
            if red_hit or blue_hit or target_hit:
                pair = env.data.contact.geom
                for i in range(int(env.data.ncon)):
                    contact = env.data.contact[i]
                    if float(contact.dist) > 0.0:
                        continue
                    a, b = int(pair[i, 0]), int(pair[i, 1])
                    if a == env.floor or b == env.floor:
                        continue
                    item = dict(geom1=geom_name(env.model, a), geom2=geom_name(env.model, b),
                        penetration_m=float(-contact.dist))
                    event_contact_pairs.append(item)
                    episode_contact_pairs.append(item)
            return result

        env.contacts = traced_contacts
        trace, prior_distance = [], float(np.linalg.norm(env.data.xpos[env.blue_body,:2]-env.data.xpos[env.red_body,:2]))
        while True:
            normalized = norm.normalize_obs(np.asarray(obs, dtype=np.float32))
            action, _ = model.predict(normalized, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(2)
            obs, reward, terminated, truncated, info = env.step(action)
            red = env.data.xpos[env.red_body,:2].copy()
            blue = env.data.xpos[env.blue_body,:2].copy()
            distance = float(info["distance"])
            wall_clearance = float(env.cfg["arena_half"] - np.max(np.abs(red)))
            active = [g for g in env.obstacles if env.model.geom_contype[g] != 0]
            obstacle_distances = []
            for geom in active:
                center = env.data.geom_xpos[geom,:2]
                radius = float(np.linalg.norm(env.model.geom_size[geom][:2]))
                obstacle_distances.append((float(np.linalg.norm(red-center)-radius), geom_name(env.model, geom)))
            nearest_obstacle = min(obstacle_distances, default=(None, None))
            row = dict(time_s=float(env.data.time), red_xy=red.astype(float).tolist(),
                blue_xy=blue.astype(float).tolist(), center_distance_m=distance,
                target_estimate_distance_m=(float(np.linalg.norm(obs[24:26])) if bool(obs[28]) else None),
                fusion_valid=bool(obs[28]), camera_valid=bool(obs[36]),
                fusion_age_s=float(obs[29]), camera_success_age_s=float(obs[37]),
                action_normalized=action.astype(float).tolist(),
                command_v_omega=[float(action[0]*env.cfg["red"]["v_max"]),
                                  float(action[1]*env.cfg["red"]["omega_max"])],
                actual_linear_mps=float(env.measured[0]), actual_angular_radps=float(env.measured[1]),
                actual_speed_mps=float(np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2])),
                radial_closing_mps=float((prior_distance-distance)/env.cfg["control_dt"]),
                capture_hold_s=float(env.hold), wall_clearance_m=wall_clearance,
                nearest_obstacle_clearance_m=nearest_obstacle[0], nearest_obstacle_geom=nearest_obstacle[1],
                red_contact=bool(info.get("red_contact", False)),
                target_contact=bool(info.get("target_contact", False)),
                blue_contact=bool(info.get("blue_contact", False)),
                pole_depth_m=float(info.get("pole_depth", 0.0)),
                red_out=bool(info.get("red_out", False)), rollover=bool(info.get("rollover", False)),
                reward=float(reward), reward_terms={k:float(v) for k,v in info.get("reward_terms",{}).items()},
                outcome=info.get("outcome", ""), contacts=terminal_contacts(env) if terminated else [])
            row["contact_events_this_control_step"] = list(event_contact_pairs)
            event_contact_pairs.clear()
            trace.append(row)
            prior_distance = distance
            if terminated or truncated:
                cause = info.get("outcome", "") or "timeout"
                return dict(seed=int(seed), outcome=cause, capture=cause == "capture",
                    collision=cause in ("red_collision", "target_contact"), timeout=cause == "timeout",
                    initial_condition=dict(env.spawn_record), terminal_contact_geometries=terminal_contacts(env),
                    event_contact_geometries=episode_contact_pairs,
                    trace=trace[-40:], complete_trace_steps=len(trace))
    finally:
        env.close()


def main(checkpoint, output=None, seed_base=None, episode_count=16):
    checkpoint = Path(checkpoint)
    screen_path = checkpoint / "screen_level_7.json"
    if not screen_path.exists():
        raise FileNotFoundError(screen_path)
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    seeds = ([int(seed_base) + i for i in range(int(episode_count))]
             if seed_base is not None else [int(row["seed"]) for row in screen["episodes"]])
    dummy = DummyVecEnv([lambda: SACurrPPOEnv(worker_id=0, fixed_stage=7)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), dummy)
    norm.training, norm.norm_reward = False, False
    model = PPO.load(str(checkpoint / "model.zip"), env=norm, device="cpu")
    episodes = [episode(model, norm, seed) for seed in seeds]
    prior_outcomes = ([row["outcome"] for row in screen["episodes"]]
                      if seed_base is None else [])
    replay_outcomes = [row["outcome"] for row in episodes]
    packet = dict(checkpoint=str(checkpoint), development_seeds=seeds,
        deterministic_replay_matches_screen=(prior_outcomes == replay_outcomes) if seed_base is None else None,
        seed_source="explicit development seed range" if seed_base is not None else "paired quick-screen seeds",
        replay_outcomes=replay_outcomes,
        captures=sum(row["capture"] for row in episodes),
        collisions=sum(row["collision"] for row in episodes),
        timeouts=sum(row["timeout"] for row in episodes),
        collision_causes={cause:sum(row["outcome"] == cause for row in episodes)
                          for cause in sorted(set(row["outcome"] for row in episodes))
                          if cause in ("red_collision", "target_contact")},
        episodes=episodes, final_holdout_used=False)
    out = Path(output) if output else OUT / "collision_cause_analysis.json"
    write_json(out, packet)
    norm.close()
    print(json.dumps({k:v for k,v in packet.items() if k!="episodes"}, indent=2))


if __name__ == "__main__":
    import argparse
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed-base", type=int, help="Use a fresh development seed range")
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()
    if args.seed_base is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    main(args.checkpoint, args.output, args.seed_base, args.episodes)
