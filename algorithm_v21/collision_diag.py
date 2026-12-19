"""Fresh-development collision replay with diagnostic-only state and 2 s traces."""
import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import STAGES
from algorithm_v20.env import AlgorithmV20Env
from deployment.action_adapter import twist

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v21" / "collision_diagnosis"
SOURCE = ROOT / "outputs" / "algorithm_v20" / "branches" / "B_level1_only" / "step_0065536"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
DIAG_SEEDS = {0: tuple(range(2_100_000, 2_100_064)),
              1: tuple(range(2_101_000, 2_101_064))}
HISTORY_SECONDS = 2.05


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, packet):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def make_norm(stage):
    dummy = DummyVecEnv([lambda: AlgorithmV20Env(fixed_stage=stage)])
    norm = VecNormalize.load(SOURCE / "vecnormalize.pkl", dummy)
    norm.training = False
    norm.norm_reward = False
    return norm


def policy_action(model, norm, obs):
    normalized = norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
    tensor, _ = model.policy.obs_to_tensor(normalized)
    with torch.no_grad():
        actions, values, log_prob = model.policy(tensor, deterministic=True)
    return (actions.cpu().numpy().reshape(2).astype(float),
            values.cpu().numpy().reshape(-1).astype(float),
            log_prob.cpu().numpy().reshape(-1).astype(float))


def relative_metrics(env, distance):
    d = env.data
    red_xy = d.qpos[env.red_q:env.red_q + 2]
    blue_xy = d.qpos[env.blue_q:env.blue_q + 2]
    red_v = d.qvel[env.red_v:env.red_v + 2]
    blue_dof = env.model.joint("blue_root").dofadr.item()
    blue_v = d.qvel[blue_dof:blue_dof + 2]
    rel = blue_xy - red_xy
    norm = max(float(np.linalg.norm(rel)), 1e-9)
    radial = -float(np.dot(rel / norm, blue_v - red_v))
    yaw = env.yaw(d.xmat[env.red_body])
    forward = float(np.dot(red_v, [math.cos(yaw), math.sin(yaw)]))
    return forward, float(d.qvel[env.red_v + 5]), radial, red_v, blue_v


def longest_invalid_run(rows, key, dt):
    longest = current = 0
    for row in rows:
        if not row[key]:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest * dt)


def row_for_step(env, obs, info, reward, raw_action, value, log_prob, previous_distance):
    cfg = env.cfg["red"]
    clipped = np.clip(raw_action, env.action_space.low, env.action_space.high)
    raw_twist = raw_action * np.array([cfg["v_max"], cfg["omega_max"]])
    mapped_twist = twist(clipped, cfg)
    forward, omega, instant_closing, red_v, blue_v = relative_metrics(env, float(info["distance"]))
    age = float(obs[29])
    valid = bool(obs[28] >= .5)
    track_expiry = float(env.hw["fusion"]["track_expiry_s"])
    history_available = bool(age < track_expiry - 1e-8)
    estimate = float(np.linalg.norm(obs[24:26])) if history_available else None
    error = estimate - float(info["distance"]) if history_available else None
    previous_speed = float(np.dot(env.data.qvel[env.red_v:env.red_v + 2],
                                  [math.cos(env.yaw(env.data.xmat[env.red_body])),
                                   math.sin(env.yaw(env.data.xmat[env.red_body]))]))
    return dict(
        time_s=float(env.data.time), step=int(env.tick // env.substeps),
        true_target_distance_m=float(info["distance"]),
        step_radial_closing_mps=float((previous_distance - float(info["distance"])) / env.cfg["control_dt"]),
        instantaneous_radial_closing_mps=instant_closing,
        target_estimate_valid=valid, historical_target_estimate_available=history_available,
        target_estimated_distance_m=estimate, target_distance_error_m=error, fusion_age_s=age,
        target_estimate_expired=bool(age >= track_expiry - 1e-8),
        target_estimate_stale=bool(history_available and age > float(env.hw["fusion"]["max_scan_age_s"])),
        camera_valid=bool(obs[36] >= .5), camera_age_s=float(obs[37]),
        camera_bearing_rad=float(math.atan2(float(obs[34]), float(obs[35]))),
        nearest_lidar_sector_m=float(np.min(obs[:24])),
        capture_hold_s=float(env.hold), capture_condition_follow=bool(info.get("follow", False)),
        raw_policy_action=raw_action.astype(float).tolist(),
        box_clipped_action=clipped.astype(float).tolist(),
        raw_linear_angular_request=raw_twist.astype(float).tolist(),
        box_mapped_linear_angular_request=np.asarray(mapped_twist, dtype=float).tolist(),
        executor_delayed_saturated_command=np.asarray(env.red.last, dtype=float).tolist(),
        executor_target_wheel_rad_s=np.asarray(env.red.target, dtype=float).tolist(),
        executor_motor_state_rad_s=np.asarray(env.red.motor, dtype=float).tolist(),
        measured_pwm_ticks=np.asarray(env.red.pwm, dtype=float).tolist(),
        motor_torque_nm=np.asarray(env.red.torque, dtype=float).tolist(),
        actual_forward_speed_mps=forward, actual_yaw_rate_rps=omega,
        actual_world_velocity_mps=np.asarray(red_v, dtype=float).tolist(),
        blue_world_velocity_mps=np.asarray(blue_v, dtype=float).tolist(),
        actual_wheel_speed_rad_s=np.asarray(env.data.qvel[env.wheel_vel_ids], dtype=float).tolist(),
        value_estimate=float(value[0]), action_log_prob=float(log_prob[0]),
        reward=float(reward), reward_terms={k: float(v) for k, v in info.get("reward_terms", {}).items()},
        motor_requested_rad_s=np.asarray(env.red.requested_rad_s, dtype=float).tolist(),
        motor_update_count=int(env.red.update_count), outcome=str(info.get("outcome", "")))


def run_episode(model, norm, stage, seed):
    env = AlgorithmV20Env(fixed_stage=int(stage))
    all_distances, all_speed, all_closing, all_fusion, all_camera = [], [], [], [], []
    all_errors, all_fresh_errors, all_history_available, all_stale = [], [], [], []
    all_action_delta, all_hold = [], []
    collision_window = None
    raw_return = 0.0
    previous_distance = None
    try:
        obs, _ = env.reset(seed=int(seed))
        spawn = dict(env.spawn_record)
        history = deque(maxlen=math.ceil(HISTORY_SECONDS / env.cfg["control_dt"]) + 1)
        while True:
            raw, value, log_prob = policy_action(model, norm, obs)
            clipped = np.clip(raw, env.action_space.low, env.action_space.high)
            d = env.data
            before_distance = float(np.linalg.norm(d.qpos[env.blue_q:env.blue_q + 2] -
                                                  d.qpos[env.red_q:env.red_q + 2]))
            obs, reward, terminated, truncated, info = env.step(clipped.astype(np.float32))
            raw_return += float(reward)
            rec = row_for_step(env, obs, info, reward, raw, value, log_prob,
                               before_distance if previous_distance is None else before_distance)
            history.append(rec)
            previous_distance = float(info["distance"])
            all_distances.append(previous_distance)
            all_speed.append(abs(rec["actual_forward_speed_mps"]))
            all_closing.append(rec["instantaneous_radial_closing_mps"])
            all_fusion.append(rec["target_estimate_valid"])
            all_history_available.append(rec["historical_target_estimate_available"])
            all_stale.append(rec["target_estimate_stale"])
            all_camera.append(rec["camera_valid"])
            if rec["target_distance_error_m"] is not None:
                all_errors.append(abs(rec["target_distance_error_m"]))
                if rec["target_estimate_valid"]:
                    all_fresh_errors.append(abs(rec["target_distance_error_m"]))
            all_hold.append(rec["capture_hold_s"])
            if len(history) >= 2:
                p = history[-2]
                all_action_delta.append(float(np.linalg.norm(np.asarray(rec["box_mapped_linear_angular_request"]) -
                                                             np.asarray(p["box_mapped_linear_angular_request"]))))
            if terminated or truncated:
                outcome = str(info.get("outcome", "") or "timeout")
                if outcome in ("target_contact", "red_collision", "blue_collision"):
                    window = list(history)
                    span = window[-1]["time_s"] - window[0]["time_s"] if len(window) > 1 else 0.
                    cfg = env.cfg
                    at_capture_radius = [r for r in window if r["true_target_distance_m"] <= cfg["capture_center_m"]]
                    high_close = any(r["instantaneous_radial_closing_mps"] > cfg["capture_max_closing_mps"]
                                     for r in at_capture_radius)
                    invalid_fraction = sum(not r["target_estimate_valid"] for r in window) / max(len(window), 1)
                    collision_window = dict(window_seconds_available=round(span, 4),
                        window_control_steps=len(window), samples=window,
                        indicators=dict(
                            radial_closing_exceeded_configured_capture_limit_inside_capture_distance=high_close,
                            distance_estimate_error_last_window_abs_m=(
                                [r["target_distance_error_m"] for r in window if r["target_distance_error_m"] is not None]),
                            fusion_invalid_fraction_last_window=float(invalid_fraction),
                            no_historical_target_estimate_fraction_last_window=float(
                                sum(not r["historical_target_estimate_available"] for r in window)/max(len(window),1)),
                            stale_historical_target_estimate_fraction_last_window=float(
                                sum(r["target_estimate_stale"] for r in window)/max(len(window),1)),
                            longest_no_historical_target_estimate_run_s=longest_invalid_run(
                                window, "historical_target_estimate_available", env.cfg["control_dt"]),
                            longest_fusion_invalid_run_s=longest_invalid_run(
                                window, "target_estimate_valid", env.cfg["control_dt"]),
                            camera_invalid_fraction_last_window=float(sum(not r["camera_valid"] for r in window)/max(len(window),1)),
                            fusion_invalid_duration_s=float(sum(not r["target_estimate_valid"] for r in window)*env.cfg["control_dt"]),
                            max_adjacent_physical_request_change=float(max(
                                (float(np.linalg.norm(np.asarray(b["box_mapped_linear_angular_request"]) -
                                                      np.asarray(a["box_mapped_linear_angular_request"])))
                                 for a, b in zip(window, window[1:])), default=0.)),
                            max_capture_hold_s=float(max(r["capture_hold_s"] for r in window)),
                            capture_hold_positive_steps=int(sum(r["capture_hold_s"] > 0 for r in window)),
                            last_two_second_speed_span_mps=[
                                float(min(r["actual_forward_speed_mps"] for r in window)),
                                float(max(r["actual_forward_speed_mps"] for r in window))],
                            brake_command_seen=any(abs(r["executor_delayed_saturated_command"][0]) < .03 for r in window[-10:])))
                break
        result = dict(seed=int(seed), stage=int(stage), outcome=outcome,
            capture=outcome == "capture", collision=outcome in ("red_collision", "target_contact", "blue_collision"),
            collision_type=outcome if outcome in ("red_collision", "target_contact", "blue_collision") else None,
            timeout=outcome == "timeout", steps=len(all_distances), raw_return=raw_return,
            min_true_distance_m=float(min(all_distances)), mean_absolute_forward_speed_mps=float(np.mean(all_speed)),
            mean_instantaneous_radial_closing_mps=float(np.mean(all_closing)),
            fusion_valid_fraction=float(np.mean(all_fusion)), camera_valid_fraction=float(np.mean(all_camera)),
            mean_abs_target_estimate_error_m=float(np.mean(all_errors)) if all_errors else None,
            mean_abs_fresh_fused_distance_error_m=float(np.mean(all_fresh_errors)) if all_fresh_errors else None,
            historical_estimate_available_fraction=float(np.mean(all_history_available)),
            stale_estimate_fraction=float(np.mean(all_stale)),
            max_capture_hold_s=float(max(all_hold, default=0.)),
            mean_mapped_action_delta=float(np.mean(all_action_delta)) if all_action_delta else 0.,
            initial_condition=spawn, collision_window=collision_window)
        return result
    finally:
        env.close()


def summarize(rows, stage):
    n = len(rows)
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    collisions = sum(row["collision"] for row in rows)
    collisions_rows = [r for r in rows if r["collision"]]
    success_rows = [r for r in rows if r["capture"]]
    return dict(stage=stage, episodes=n, outcomes=outcomes, captures=sum(r["capture"] for r in rows),
        collisions=collisions, timeouts=sum(r["timeout"] for r in rows),
        capture_rate=sum(r["capture"] for r in rows)/max(1,n),
        collision_rate=collisions/max(1,n), timeout_rate=sum(r["timeout"] for r in rows)/max(1,n),
        collision_types={kind:sum(r["collision_type"]==kind for r in rows) for kind in
                         ("red_collision","target_contact","blue_collision")},
        mean_min_true_distance_m=float(np.mean([r["min_true_distance_m"] for r in rows])),
        mean_actual_speed_mps=float(np.mean([r["mean_absolute_forward_speed_mps"] for r in rows])),
        mean_instantaneous_radial_closing_mps=float(np.mean([r["mean_instantaneous_radial_closing_mps"] for r in rows])),
        mean_fusion_valid_fraction=float(np.mean([r["fusion_valid_fraction"] for r in rows])),
        mean_camera_valid_fraction=float(np.mean([r["camera_valid_fraction"] for r in rows])),
        mean_historical_estimate_available_fraction=float(np.mean([r["historical_estimate_available_fraction"] for r in rows])),
        mean_stale_estimate_fraction=float(np.mean([r["stale_estimate_fraction"] for r in rows])),
        mean_abs_target_estimate_error_m=float(np.mean([r["mean_abs_target_estimate_error_m"] for r in rows
            if r["mean_abs_target_estimate_error_m"] is not None]))
            if any(r["mean_abs_target_estimate_error_m"] is not None for r in rows) else None,
        mean_abs_fresh_fused_distance_error_m=float(np.mean([r["mean_abs_fresh_fused_distance_error_m"] for r in rows
            if r["mean_abs_fresh_fused_distance_error_m"] is not None]))
            if any(r["mean_abs_fresh_fused_distance_error_m"] is not None for r in rows) else None,
        collision_vs_capture_mean_abs_target_estimate_error_m=dict(
            collision=float(np.mean([r["mean_abs_target_estimate_error_m"] for r in collisions_rows
                                     if r["mean_abs_target_estimate_error_m"] is not None]))
                if any(r["mean_abs_target_estimate_error_m"] is not None for r in collisions_rows) else None,
            capture=float(np.mean([r["mean_abs_target_estimate_error_m"] for r in success_rows
                                   if r["mean_abs_target_estimate_error_m"] is not None]))
                if any(r["mean_abs_target_estimate_error_m"] is not None for r in success_rows) else None),
        collision_window_indicators=[{"seed":r["seed"],"outcome":r["outcome"],**r["collision_window"]["indicators"]}
                                     for r in collisions_rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--split", choices=("new_dev", "historical_confirmation_replay"), default="new_dev")
    args = parser.parse_args()
    if not 64 <= args.episodes <= 128:
        parser.error("collision diagnosis uses 64 to 128 episodes per course")
    metadata = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("hardware_lock_sha256") != LOCK_SHA or sha(SOURCE/"model.zip") != metadata["files"]["model.zip"]:
        raise RuntimeError("Source model checksum or hardware lock mismatch")
    model = PPO.load(SOURCE / "model.zip", device="cpu")
    model.policy.set_training_mode(False)
    torch.set_num_threads(1)
    summaries, files = {}, {}
    stages = (0, 1) if args.split == "new_dev" else (1,)
    seed_map = DIAG_SEEDS if args.split == "new_dev" else {1: tuple(range(1_481_000, 1_481_064))}
    run_out = OUT if args.split == "new_dev" else OUT / "historical_confirmation_replay"
    for stage in stages:
        norm = make_norm(stage)
        try:
            rows = [run_episode(model, norm, stage, seed) for seed in seed_map[stage][:args.episodes]]
        finally:
            norm.close()
        directory = run_out / f"level_{stage}"
        collisions = [r for r in rows if r["collision"]]
        save_json(directory / "episodes.json", {"split":args.split,"seed_set": list(seed_map[stage][:args.episodes]),
            "summary": summarize(rows, stage), "episodes": rows})
        save_json(directory / "collision_windows.json", {"collision_window_s": HISTORY_SECONDS,
            "count": len(collisions), "events": [{k:v for k,v in row.items() if k != "collision_window"} |
                {"collision_window":row["collision_window"]} for row in collisions]})
        summaries[str(stage)] = summarize(rows, stage)
        files[str(stage)] = {"episodes": str(directory/"episodes.json"),
                             "collision_windows": str(directory/"collision_windows.json")}
        print(json.dumps({"stage":stage,"summary":summaries[str(stage)]},ensure_ascii=False),flush=True)
    packet = dict(version="algorithm_v21", split=args.split,
        purpose="new development diagnosis" if args.split=="new_dev" else "reproduction and reporting only; excluded from tuning and model selection",
        source_checkpoint=str(SOURCE),
        source_model_sha256=sha(SOURCE/"model.zip"), source_vecnormalize_sha256=sha(SOURCE/"vecnormalize.pkl"),
        hardware_lock_sha256=LOCK_SHA, episodes_per_course=args.episodes, deterministic=True,
        policy_action="PPO actor mean; pre-Box raw action and Box-clipped action both logged",
        collision_trace_seconds=HISTORY_SECONDS, collision_samples_only_include_realized_contacts=True,
        shield_enabled=False, actor_privileged_state=False, final_holdout_used=False,
        courses=summaries, files=files,
        interpretation="Threshold indicators locate correlations; collision cause is not assigned without trace evidence.")
    save_json(run_out / "summary.json", packet)


if __name__ == "__main__":
    main()
