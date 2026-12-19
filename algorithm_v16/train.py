"""Small-budget paired PPO screening for static visible-target captures."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v14.train import ARCH, PARAMS, read
from scripts.train import save_bundle, source_hashes
from scripts.train_hardware_v11 import digest
from hardware_v11.smoke import hashes as hardware_source_hashes
from envs.config import load_config
from algorithm_v16.env import CaptureAwareEnv, OUT

TRAIN_SEEDS = (789001, 789101)
DEV_SEEDS = tuple(range(790001, 790013))
TOTAL_STEPS = 16384
BLOCK_STEPS = 8192
ARMS = {
    "real_original": ("real", "original"),
    "real_window": ("real", "window_potential"),
    "ideal_original": ("ideal", "original"),
    "ideal_window": ("ideal", "window_potential"),
}


def make_env(arm):
    perception, reward_arm = ARMS[arm]
    return Monitor(CaptureAwareEnv(perception=perception, reward_arm=reward_arm))


def evaluate(model, normalizer, arm, seeds, folder):
    perception, reward_arm = ARMS[arm]
    env = CaptureAwareEnv(perception=perception, reward_arm=reward_arm)
    folder.mkdir(parents=True, exist_ok=True)
    episodes = []
    try:
        was_training = normalizer.training
        normalizer.training = False
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            trace = []
            while True:
                normalized = normalizer.normalize_obs(obs)
                obs_tensor, _ = model.policy.obs_to_tensor(normalized)
                with torch.no_grad():
                    raw = model.policy.get_distribution(obs_tensor).distribution.mean.cpu().numpy()[0]
                obs, reward, terminated, truncated, info = env.step(np.clip(raw, -1., 1.))
                record = dict(time_s=env.tick * env.dt, reward=float(reward),
                    distance_m=info["distance"], outcome=info["outcome"],
                    reward_terms=info["reward_terms"],
                    reward_terms_original=info["reward_terms_original"],
                    raw_action=raw.tolist(), actual_speed_mps=info["diagnostic"]["red_speed_mps"],
                    closing_mps=info["diagnostic"]["closing_mps"],
                    own_progress_mps=info["diagnostic"]["red_progress_mps"],
                    hold_s=info["diagnostic"]["hold_s"], camera_valid=bool(obs[36]),
                    fusion_valid=bool(obs[28]), fusion_age_s=float(obs[29]))
                trace.append(record)
                if terminated or truncated:
                    break
            with gzip.open(folder / f"{seed}.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in trace:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            final_outcome = trace[-1]["outcome"] or "timeout"
            episodes.append(dict(seed=seed, outcome=final_outcome, steps=len(trace),
                collision=final_outcome in ("red_collision", "target_contact"),
                min_distance_m=min(row["distance_m"] for row in trace),
                max_hold_s=max(row["hold_s"] for row in trace),
                camera_steps=sum(row["camera_valid"] for row in trace),
                fusion_steps=sum(row["fusion_valid"] for row in trace),
                first_camera_s=next((row["time_s"] for row in trace if row["camera_valid"]), None),
                first_fusion_s=next((row["time_s"] for row in trace if row["fusion_valid"]), None),
                near_window_steps=sum(.20 <= row["distance_m"] <= .34 for row in trace),
                near_fast_steps=sum(.20 <= row["distance_m"] <= .34 and row["closing_mps"] > .25
                                    for row in trace),
                near_no_own_progress_steps=sum(.20 <= row["distance_m"] <= .34
                    and row["own_progress_mps"] <= .035 for row in trace),
                reward_terms={key:float(sum(row["reward_terms"][key] for row in trace))
                              for key in trace[0]["reward_terms"]},
                discounted_return=float(sum(PARAMS["gamma"]**i * row["reward"]
                                            for i, row in enumerate(trace)))))
        normalizer.training = was_training
        return dict(episodes=episodes, summary=summarize(episodes))
    finally:
        env.close()


def summarize(episodes):
    outcomes = {}
    for episode in episodes:
        outcomes[episode["outcome"]] = outcomes.get(episode["outcome"], 0) + 1
    n = max(1, len(episodes))
    return dict(episodes=len(episodes), outcomes=outcomes, captures=outcomes.get("capture", 0),
        collisions=sum(e["collision"] for e in episodes), timeouts=outcomes.get("timeout", 0),
        capture_rate=outcomes.get("capture", 0) / n,
        collision_rate=sum(e["collision"] for e in episodes) / n,
        timeout_rate=outcomes.get("timeout", 0) / n,
        mean_min_distance_m=float(np.mean([e["min_distance_m"] for e in episodes])),
        mean_camera_fraction=float(sum(e["camera_steps"] for e in episodes) /
                                   max(1, sum(e["steps"] for e in episodes))),
        mean_fusion_fraction=float(sum(e["fusion_steps"] for e in episodes) /
                                   max(1, sum(e["steps"] for e in episodes))),
        near_window_steps=sum(e["near_window_steps"] for e in episodes),
        near_fast_steps=sum(e["near_fast_steps"] for e in episodes),
        near_no_own_progress_steps=sum(e["near_no_own_progress_steps"] for e in episodes),
        mean_discounted_return=float(np.mean([e["discounted_return"] for e in episodes])),
        mean_reward_terms={k:float(np.mean([e["reward_terms"][k] for e in episodes]))
                           for k in episodes[0]["reward_terms"]})


def train(arm, seed, total=TOTAL_STEPS):
    run = OUT / "runs" / f"{arm}_{seed}"
    completed = run / "done.json"
    if completed.is_file():
        previous_steps = read(completed)["steps"]
    else:
        saved_steps = [int(path.parent.name.removeprefix("step_"))
                       for path in run.glob("step_*/metadata.json")]
        previous_steps = max(saved_steps, default=0)
    if completed.is_file() and previous_steps == total:
        return
    if previous_steps > total:
        raise ValueError(f"Requested {total} steps below saved {previous_steps} for {arm}/{seed}")
    if completed.is_file() and previous_steps and total not in (32768, 65536):
        raise ValueError("Extensions must end at 32768 or 65536 steps")
    run.mkdir(parents=True, exist_ok=True)
    frozen = freeze()
    perception, reward_arm = ARMS[arm]
    config = dict(arm=arm, seed=seed, initial_training_budget=TOTAL_STEPS, workers=4, device="cpu",
        perception=perception, reward=reward_arm, initial_visibility="visible",
        shield=False, observation_shape=[40], action_shape=[2], ppo=PARAMS, architecture=ARCH,
        hardware_lock_sha256=frozen, dev_seeds=list(DEV_SEEDS), holdout_used=False,
        algorithm_v15_source_hash=digest(OUT.parent / "algorithm_v15" / "runs" /
            "static_empty_785001" / "step_0016384" / "metadata.json"))
    config_path = run / "config.json"
    if config_path.exists():
        existing_config = read(config_path)
        if "training_steps" in existing_config:
            existing_config["initial_training_budget"] = existing_config.pop("training_steps")
        if existing_config != config:
            raise ValueError(f"Existing run configuration differs: {config_path}")
        save(config_path, config)
    else:
        save(config_path, config)
    vec = SubprocVecEnv([lambda: make_env(arm) for _ in range(4)], start_method="spawn")
    if previous_steps:
        folder = run / f"step_{previous_steps:07d}"
        normalizer = VecNormalize.load(folder / "vecnormalize.pkl", vec)
        normalizer.training = normalizer.norm_reward = True
        model = PPO.load(folder / "model.zip", env=normalizer, device="cpu")
        history = read(run / "history.json")
        extension = dict(previous_steps=previous_steps, target_steps=total,
                         resumed_checkpoint=str(folder.relative_to(OUT).as_posix()),
                         hardware_lock_sha256=frozen)
        save(run / f"extension_to_{total}.json", extension)
    else:
        normalizer = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.)
        model = None
        history = []
    try:
        if model is None:
            model = PPO("MlpPolicy", normalizer, policy_kwargs=ARCH, seed=seed, **PARAMS)
        model.set_logger(configure(str(run), ["csv"]))
        if not history:
            step, elapsed, spawns = 0, 0.0, []
            bundle = run / "step_0000000"
            bundle.mkdir(parents=True, exist_ok=True)
            evaluation = evaluate(model, normalizer, arm, DEV_SEEDS[:4], bundle / "trace")
            save(bundle / "dev.json", evaluation)
            history.append(dict(step=step, wall_s=elapsed,
                spawn_records=spawns, summary=evaluation["summary"]))
            save(run / "history.json", history)
            print(arm, seed, step, evaluation["summary"]["outcomes"], flush=True)
        if previous_steps and (not history or history[-1]["step"] < previous_steps):
            folder = run / f"step_{previous_steps:07d}"
            evaluation = evaluate(model, normalizer, arm, DEV_SEEDS if previous_steps == total
                                  else DEV_SEEDS[:4], folder / "trace")
            save(folder / "dev.json", evaluation)
            history.append(dict(step=previous_steps, wall_s=0.0, spawn_records=[],
                                summary=evaluation["summary"]))
            save(run / "history.json", history)
            print(arm, seed, previous_steps, evaluation["summary"]["outcomes"], flush=True)
        for step in range(max(BLOCK_STEPS, previous_steps + BLOCK_STEPS),
                          total + 1, BLOCK_STEPS):
            started = perf_counter()
            model.learn(BLOCK_STEPS, reset_num_timesteps=False)
            elapsed = perf_counter() - started
            spawns = vec.env_method("audited_spawn")
            assert len(spawns) == 4 and all(row["count"] == 0 for row in spawns)
            assert all(row.get("initial_camera_geometry_visible") for row in spawns)
            bundle = run / f"step_{step:07d}"
            metadata = dict(environment=load_config(), level=1,
                shield=False, perception=perception, reward=reward_arm,
                initial_visibility="visible", hardware_lock_sha256=frozen,
                observation_shape=[40], action_shape=[2], algorithm_version="v1.6",
                hardware_version="1.1", sensor_modes=["rotating","fast","track"],
                source_hashes=hardware_source_hashes(), source_hashes_general=source_hashes(),
                holdout_used=False)
            save_bundle(bundle, model, normalizer, metadata)
            evaluation = evaluate(model, normalizer, arm, DEV_SEEDS if step == total
                                  else DEV_SEEDS[:4], bundle / "trace")
            save(bundle / "dev.json", evaluation)
            history.append(dict(step=step, wall_s=elapsed,
                spawn_records=spawns, summary=evaluation["summary"]))
            save(run / "history.json", history)
            print(arm, seed, step, evaluation["summary"]["outcomes"], flush=True)
        save(run / "done.json", dict(steps=total))
    finally:
        normalizer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--seed", type=int, choices=TRAIN_SEEDS, required=True)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS, choices=(TOTAL_STEPS, 32768, 65536))
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.arm, args.seed, args.steps)


if __name__ == "__main__":
    main()
