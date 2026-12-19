"""Detailed offline diagnosis for paired L3 dynamic-target contact episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.censored_ppo_policy import CensoredPPOPolicy


LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    path = Path(path).resolve()
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError(f"hardware lock mismatch: {path}")
    if meta.get("action_distribution") == "censored_diagonal_gaussian":
        custom = {"policy_class": CensoredPPOPolicy}
    else:
        custom = None
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    norm = VecNormalize.load(str(path / "vecnormalize.pkl"), raw)
    norm.training, norm.norm_reward = False, False
    model = PPO.load(str(path / "model.zip"), custom_objects=custom, device="cpu")
    return path, meta, raw, norm, model


def run_episode(label, env, norm, model, seed):
    obs, reset_info = env.reset(seed=int(seed))
    start = dict(env.spawn_record)
    rows = []
    outcome = ""
    while True:
        normalized = norm.normalize_obs(np.asarray(obs, dtype=np.float32))
        action, _ = model.predict(normalized, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(2)
        tensor, _ = model.policy.obs_to_tensor(normalized)
        with torch.no_grad():
            dist = model.policy.get_distribution(tensor)
            raw_mean = dist.distribution.mean.detach().cpu().numpy().reshape(2)
        d = env.data
        red = d.qpos[env.red_q:env.red_q+2].copy()
        blue = d.qpos[env.blue_q:env.blue_q+2].copy()
        blue_dof = env.model.joint("blue_root").dofadr.item()
        red_v_before = d.qvel[env.red_v:env.red_v+2].copy()
        blue_v_before = d.qvel[blue_dof:blue_dof+2].copy()
        delta = blue-red
        radius = max(float(np.linalg.norm(delta)), 1e-9)
        instant_radial_closing = -float(np.dot(blue_v_before-red_v_before, delta/radius))
        command = np.clip(action, -1, 1) * np.array([env.cfg["red"]["v_max"], env.cfg["red"]["omega_max"]])
        obs, reward, terminated, truncated, info = env.step(action)
        red_after = d.qpos[env.red_q:env.red_q+2].copy()
        blue_after = d.qpos[env.blue_q:env.blue_q+2].copy()
        red_v = d.qvel[env.red_v:env.red_v+2].copy()
        blue_v = d.qvel[blue_dof:blue_dof+2].copy()
        rel_world = blue_after-red_after
        dist_true = float(np.linalg.norm(rel_world))
        rel_est = np.asarray(obs[24:26], dtype=float)
        relvel_est = np.asarray(obs[26:28], dtype=float)
        rows.append({
            "time_s": float(d.time), "distance_true_m": dist_true,
            "red_xy_m": red_after.tolist(), "blue_xy_m": blue_after.tolist(),
            "red_velocity_world_mps": red_v.tolist(), "blue_velocity_world_mps": blue_v.tolist(),
            "relative_velocity_world_mps": (blue_v-red_v).tolist(),
            "instant_radial_closing_from_velocity_mps": instant_radial_closing,
            "step_radial_closing_mps": float((radius-dist_true)/env.cfg["control_dt"]),
            "red_actual_speed_mps": float(np.linalg.norm(red_v)),
            "blue_actual_speed_mps": float(info.get("blue_speed", np.linalg.norm(blue_v))),
            "ppo_raw_mean_normalized": raw_mean.astype(float).tolist(),
            "ppo_executed_action_normalized": action.astype(float).tolist(),
            "requested_twist_v_omega": command.astype(float).tolist(),
            "drive_last_v_omega": np.asarray(env.red.last, dtype=float).tolist(),
            "target_estimate_relative_xy_m": rel_est.tolist(),
            "target_estimate_range_m": float(np.linalg.norm(rel_est)) if bool(obs[28]) else None,
            "target_estimate_relative_velocity_xy_mps": relvel_est.tolist() if bool(obs[28]) else None,
            "fusion_valid": bool(obs[28]), "fusion_age_s": float(obs[29]),
            "camera_bearing_rad": float(math.atan2(float(obs[34]), float(obs[35]))) if bool(obs[36]) else None,
            "camera_valid": bool(obs[36]), "camera_age_s": float(obs[37]),
            "capture_hold_s": float(env.hold), "within_capture_center_range": bool(.20 <= dist_true <= env.cfg["capture_center_m"]),
            "capture_rate_condition": bool(info.get("follow", False)),
            "outcome": str(info.get("outcome", "")), "reward": float(reward),
            "reward_terms": {k: float(v) for k, v in info.get("reward_terms", {}).items()},
            "target_contact": bool(info.get("target_contact", False)),
            "red_contact": bool(info.get("red_contact", False)),
        })
        if terminated or truncated:
            outcome = str(info.get("outcome", "") or "timeout")
            break
    in_window = [r for r in rows if .20 <= r["distance_true_m"] <= env.cfg["capture_center_m"]]
    before = [r for r in rows[:-1] if rows[-1]["time_s"]-r["time_s"] <= .5]
    return {
        "candidate": label, "seed": int(seed), "outcome": outcome,
        "collision": outcome in ("target_contact", "red_collision", "blue_collision"),
        "capture": outcome == "capture", "timeout": outcome == "timeout",
        "initial_condition": start, "steps": len(rows), "episode_time_s": rows[-1]["time_s"],
        "maximum_capture_hold_before_terminal_s": max((r["capture_hold_s"] for r in rows[:-1]), default=0.),
        "capture_window_steps": len(in_window),
        "capture_window_mean_red_speed_mps": float(np.mean([r["red_actual_speed_mps"] for r in in_window])) if in_window else None,
        "capture_window_mean_step_radial_closing_mps": float(np.mean([r["step_radial_closing_mps"] for r in in_window])) if in_window else None,
        "capture_window_fusion_fraction": float(np.mean([r["fusion_valid"] for r in in_window])) if in_window else None,
        "capture_window_camera_fraction": float(np.mean([r["camera_valid"] for r in in_window])) if in_window else None,
        "last_half_second_mean_red_speed_mps": float(np.mean([r["red_actual_speed_mps"] for r in before])) if before else None,
        "last_half_second_mean_radial_closing_mps": float(np.mean([r["step_radial_closing_mps"] for r in before])) if before else None,
        "terminal_row": rows[-1], "trace": rows,
    }


def main(standard_ckpt, censored_ckpt, standard_eval, censored_eval, output):
    a = json.loads(Path(standard_eval).read_text(encoding="utf-8"))
    b = json.loads(Path(censored_eval).read_text(encoding="utf-8"))
    sa = {r["seed"]: r for r in a["episodes"] if r["outcome"] == "target_contact"}
    sb = {r["seed"]: r for r in b["episodes"] if r["outcome"] == "target_contact"}
    seeds = sorted(set(sa) | set(sb))
    if not seeds:
        raise RuntimeError("no target contact episodes in paired L3 evaluation")
    candidates = {
        "standard": load(standard_ckpt),
        "censored": load(censored_ckpt),
    }
    packets = []
    for seed in seeds:
        for label, (path, meta, dummy, norm, model) in candidates.items():
            env = ProgressivePPOEnv(fixed_stage=3)
            try:
                packets.append(run_episode(label, env, norm, model, seed))
            finally:
                env.close()
    transitions = {"capture_to_contact": 0, "contact_to_capture": 0, "contact_both": 0, "neither_contact": 0}
    for seed in seeds:
        x, y = sa.get(seed, {}).get("outcome") == "target_contact", sb.get(seed, {}).get("outcome") == "target_contact"
        transitions["contact_both" if x and y else "capture_to_contact" if (not x and y) else "contact_to_capture" if (x and not y) else "neither_contact"] += 1
    packet = {
        "experiment": "instrumented offline causal trace of same-start PPO L3 target-contact seeds",
        "standard_checkpoint": str(Path(standard_ckpt).resolve()),
        "censored_checkpoint": str(Path(censored_ckpt).resolve()),
        "standard_model_sha256": sha(Path(standard_ckpt)/"model.zip"),
        "censored_model_sha256": sha(Path(censored_ckpt)/"model.zip"),
        "episode_seeds_union_of_development_contacts": seeds,
        "paired_contact_transitions": transitions,
        "episodes": packets,
        "final_holdout_used": False,
        "actor_observation_remains_40d_sensor_only": True,
        "global_truth_fields_are_offline_diagnostics_only": True,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for _, _, dummy, norm, _ in candidates.values():
        norm.close(); dummy.close()
    summary = {"seeds": seeds, "paired_contact_transitions": transitions,
        "episodes": [{k: ep[k] for k in ("candidate","seed","outcome","episode_time_s",
            "maximum_capture_hold_before_terminal_s","capture_window_steps","capture_window_mean_red_speed_mps",
            "capture_window_mean_step_radial_closing_mps","capture_window_fusion_fraction",
            "capture_window_camera_fraction","last_half_second_mean_red_speed_mps",
            "last_half_second_mean_radial_closing_mps")} for ep in packets]}
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--standard-checkpoint", type=Path, required=True)
    parser.add_argument("--censored-checkpoint", type=Path, required=True)
    parser.add_argument("--standard-eval", type=Path, required=True)
    parser.add_argument("--censored-eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    main(a.standard_checkpoint, a.censored_checkpoint, a.standard_eval, a.censored_eval, a.output)
