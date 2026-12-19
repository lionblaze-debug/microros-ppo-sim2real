"""From-random paired seed validation for original vs pure-Level1 promotion PPO."""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v19.env import STAGES
from algorithm_v19.evaluate import evaluate
from algorithm_v19.train import ARCH, ORIGINAL
from algorithm_v20.branch_train import (BLOCK_STEPS, N_ENVS, Telemetry, normalization_snapshot,
    optimizer_summary, save_json, set_policy_curriculum, sha)
from algorithm_v20.env import AlgorithmV20Env

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v20" / "random_init_crossseed"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
SEEDS = (920201, 920301)
ARMS = ("baseline_80_20_reset_mix", "candidate_100pct_level1_after_promotion")
BUDGET = 65536
SCREEN = {0: tuple(range(1_430_000, 1_430_016)), 1: tuple(range(1_431_000, 1_431_016))}
SELECT = {0: tuple(range(1_440_000, 1_440_064)), 1: tuple(range(1_441_000, 1_441_064))}
CONFIRM = {0: tuple(range(1_450_000, 1_450_064)), 1: tuple(range(1_451_000, 1_451_064))}


def env_factory(worker_id):
    def build():
        return Monitor(AlgorithmV20Env(worker_id=worker_id))
    return build


def make_fresh_norm(seed):
    env = SubprocVecEnv([env_factory(i) for i in range(N_ENVS)], start_method="spawn")
    env.seed(int(seed))
    norm = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
    return norm


def eval_packets(model, norm, split, stages):
    norm_training, norm_reward = norm.training, norm.norm_reward
    norm.training = False
    norm.norm_reward = False
    result = {}
    seeds = SCREEN if split == "screen" else SELECT if split == "selection" else CONFIRM
    try:
        for stage in stages:
            packet = evaluate(model, norm, seeds[stage], stage, deterministic=True,
                output=None)
            result[str(stage)] = dict(summary=packet["summary"], seeds=list(seeds[stage]))
    finally:
        norm.training, norm.norm_reward = norm_training, norm_reward
    return result


def gate(summary):
    return bool(summary and summary["capture_rate"] >= .90 and summary["collision_rate"] <= .05)


def write_packet(out, packet):
    out.mkdir(parents=True, exist_ok=True)
    save_json(out, packet)


def run_one(seed, arm, budget=BUDGET):
    run = OUT / arm / f"seed_{seed}"
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Refusing to overwrite crossseed run {run}")
    run.mkdir(parents=True, exist_ok=True)
    if arm not in ARMS:
        raise ValueError(arm)
    candidate = arm == "candidate_100pct_level1_after_promotion"
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    norm = make_fresh_norm(seed)
    workers = set_policy_curriculum(norm, 0, [], 1.0, verify_active=False)
    obs = norm.reset()
    live = norm.env_method("audited_curriculum")
    if len(live) != N_ENVS or any(int(x["lesson_stage"]) != 0 or int(x["obstacle_count"]) != 0 for x in live):
        raise RuntimeError(f"Initial random-start Level0 reset mismatch: {live}")
    model = PPO("MlpPolicy", norm, seed=seed, device="cpu", policy_kwargs=ARCH, **ORIGINAL)
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    model.set_logger(configure(str(run), ["csv"]))
    manifest = dict(algorithm_version="algorithm_v20", arm=arm, seed=int(seed), random_initialization=True,
        weights_source="fresh SB3 PPO initialization; no model/BC/DAgger weights loaded",
        optimizer_source="fresh PPO optimizer", vecnormalize_source="fresh VecNormalize",
        n_envs=N_ENVS, budget=int(budget), ppo=ORIGINAL,
        architecture={"pi": [128,128], "vf": [128,128], "activation": "Tanh", "log_std_init": 0.0},
        stage0=dict(STAGES[0]), stage1=dict(STAGES[1]),
        post_promotion_course="100% Level1" if candidate else "80% Level1 / 20% Level0 episode-reset sampling",
        hardware_lock_sha256=LOCK_SHA, observation_dim=40, action_dim=2, control_hz=20,
        safety_shield=False, actor_privileged_state=False, teacher_used=False, bc_used=False,
        holdout_used=False, initial_workers=workers,
        dev_scenes={"screen_L0": [SCREEN[0][0], SCREEN[0][-1]], "screen_L1": [SCREEN[1][0], SCREEN[1][-1]],
                    "selection_L0": [SELECT[0][0], SELECT[0][-1]], "selection_L1": [SELECT[1][0], SELECT[1][-1]],
                    "confirmation_L0": [CONFIRM[0][0], CONFIRM[0][-1]], "confirmation_L1": [CONFIRM[1][0], CONFIRM[1][-1]]})
    write_packet(run / "config.json", manifest)
    state = dict(stage=0, passed=[], consecutive=0)
    history, seen, sample_steps, episodes = [], set(), {}, []
    started = time.perf_counter()
    try:
        while int(model.num_timesteps) < budget:
            before = int(model.num_timesteps)
            telemetry_cb = Telemetry(seen)
            model.learn(BLOCK_STEPS, callback=telemetry_cb, reset_num_timesteps=False)
            if int(model.num_timesteps) != before + BLOCK_STEPS:
                raise RuntimeError("Crossseed PPO run did not advance one exact checkpoint block")
            telemetry = telemetry_cb.snapshot()
            for lesson, amount in telemetry["actual_stage_step_counts"].items():
                sample_steps[lesson] = sample_steps.get(lesson, 0) + int(amount)
            episodes.extend(telemetry["new_episode_spawns"])
            checkpoint = run / f"step_{int(model.num_timesteps):07d}"
            checkpoint.mkdir(parents=True, exist_ok=False)
            model.save(checkpoint / "model.zip")
            norm.save(checkpoint / "vecnormalize.pkl")
            rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                       model_numpy=copy.deepcopy(model.np_random.bit_generator.state),
                       workers=norm.env_method("rng_snapshot"))
            import pickle
            with (checkpoint / "rng_state.pkl").open("wb") as f:
                pickle.dump(rng, f, protocol=pickle.HIGHEST_PROTOCOL)
            row = dict(seed=seed, arm=arm, global_step=int(model.num_timesteps),
                actual_ppo_steps=int(model.num_timesteps), stage=state["stage"], passed_stages=state["passed"],
                workers=norm.env_method("audited_curriculum"), rollout=telemetry,
                cumulative_worker_stage_steps=copy.deepcopy(sample_steps),
                ppo_metrics={k: float(v) for k,v in model.logger.name_to_value.items()
                             if k.startswith("train/") and np.isfinite(v)},
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                adv_mean=float(np.mean(model.rollout_buffer.advantages)),
                adv_std=float(np.std(model.rollout_buffer.advantages)),
                critic_value_mean=float(np.mean(model.rollout_buffer.values)),
                critic_value_std=float(np.std(model.rollout_buffer.values)),
                optimizer=optimizer_summary(model), normalizer=normalization_snapshot(norm),
                checkpoint=str(checkpoint), files={"model.zip": sha(checkpoint/"model.zip"),
                    "vecnormalize.pkl": sha(checkpoint/"vecnormalize.pkl"), "rng_state.pkl": sha(checkpoint/"rng_state.pkl")},
                elapsed_s=time.perf_counter()-started)

            if int(model.num_timesteps) % 8192 == 0:
                if state["stage"] == 0:
                    screen = eval_packets(model, norm, "screen", [0])
                    row["screen"] = screen
                    if gate(screen["0"]["summary"]):
                        state["consecutive"] += 1
                    else:
                        state["consecutive"] = 0
                    if state["consecutive"] >= 2:
                        selection = eval_packets(model, norm, "selection", [0])
                        confirmation = eval_packets(model, norm, "confirmation", [0])
                        full_gate = gate(selection["0"]["summary"]) and gate(confirmation["0"]["summary"])
                        row["level0_full_gate"] = dict(passed=bool(full_gate), selection=selection,
                                                       confirmation=confirmation)
                        if full_gate:
                            state["passed"] = [0]
                            state["stage"] = 1
                            state["consecutive"] = 0
                            if candidate:
                                current_stage, history_stages, fraction = 1, [], 1.0
                            else:
                                current_stage, history_stages, fraction = 1, [0], .8
                            row["promotion"] = dict(global_step=int(model.num_timesteps),
                                current_stage=current_stage, history_stages=history_stages,
                                current_fraction=fraction,
                                workers_before_reset=norm.env_method("audited_curriculum"))
                            set_policy_curriculum(norm, current_stage, history_stages, fraction,
                                                  verify_active=False)
                else:
                    screen = eval_packets(model, norm, "screen", [0,1])
                    row["screen"] = screen
                    both = gate(screen["0"]["summary"]) and gate(screen["1"]["summary"])
                    state["consecutive"] = state["consecutive"] + 1 if both else 0
                    if state["consecutive"] >= 2:
                        selection = eval_packets(model, norm, "selection", [0,1])
                        confirmation = eval_packets(model, norm, "confirmation", [0,1])
                        full_gate = all(gate(selection[str(stage)]["summary"]) and
                                        gate(confirmation[str(stage)]["summary"]) for stage in (0,1))
                        row["level1_full_gate"] = dict(passed=bool(full_gate), selection=selection,
                                                       confirmation=confirmation)
                        if full_gate:
                            state["passed"] = [0,1]
                            state["consecutive"] = 0
            meta = dict(algorithm_version="algorithm_v20", kind="fresh_random_initialization_full_action_ppo",
                seed=seed, arm=arm, global_step=int(model.num_timesteps), stage=state["stage"],
                passed_stages=state["passed"], ppo=ORIGINAL, architecture=manifest["architecture"],
                hardware_lock_sha256=LOCK_SHA, observation_dim=40, action_dim=2, control_hz=20,
                safety_shield=False, actor_privileged_state=False, teacher_used=False, bc_used=False,
                final_holdout_used=False, workers=row["workers"], rollout_audit=telemetry,
                normalizer=row["normalizer"], optimizer=row["optimizer"],
                files=row["files"], checkpoint_resume="Model/Adam/VecNormalize/RNG saved; environment resets on process restart")
            write_packet(checkpoint / "metadata.json", meta)
            history.append(row)
            write_packet(run / "training_history.json", history)
            write_packet(run / "progress.json", dict(seed=seed, arm=arm, actual_ppo_steps=int(model.num_timesteps),
                current_stage=state["stage"], passed_stages=state["passed"], counts=sample_steps,
                fractions={k:v/sum(sample_steps.values()) for k,v in sample_steps.items()},holdout_used=False))
            print(json.dumps(dict(seed=seed, arm=arm, steps=int(model.num_timesteps),stage=state["stage"],
                screen={k:v["summary"]["capture_rate"] for k,v in row.get("screen",{}).items()},
                stage_step_mix=telemetry["actual_stage_step_fractions"]),ensure_ascii=False),flush=True)
    finally:
        norm.close()
    completion=dict(seed=seed,arm=arm,random_initialization=True,actual_ppo_steps=int(model.num_timesteps),
        current_stage=state["stage"],passed_stages=state["passed"],actual_stage_step_counts=sample_steps,
        actual_stage_step_fractions={k:v/sum(sample_steps.values()) for k,v in sample_steps.items()},
        spawn_episode_counts={str(stage):sum(1 for ep in episodes if ep["lesson_stage"]==stage)
                              for stage in sorted({ep["lesson_stage"] for ep in episodes})},
        spawn_episode_records=episodes,final_holdout_used=False)
    write_packet(run / "completed.json", completion)
    return completion


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--budget",type=int,default=BUDGET)
    parser.add_argument("--arms",nargs="+",choices=list(ARMS),default=list(ARMS))
    args=parser.parse_args()
    if args.budget%BLOCK_STEPS or args.budget<BLOCK_STEPS:
        raise ValueError("budget must align to 4096-step blocks")
    results=[]
    for seed in args.seeds:
        for arm in args.arms:
            results.append(run_one(seed,arm,args.budget))
    write_packet(OUT/"CROSSSEED_RUNS.json",dict(seeds=args.seeds,arms=args.arms,budget=args.budget,
        runs=results,hardware_lock_sha256=LOCK_SHA,final_holdout_used=False))


if __name__=="__main__":
    main()
