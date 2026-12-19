"""Evidence-gated 16,384-step Level-0 extension for the two fresh PPO seeds."""
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from algorithm_v21.branch_train import LOCK_SHA, N_ENVS, BLOCK_STEPS, save_json, normalization_snapshot
from algorithm_v21.crossseed_train import (OUT, TRAINING_SEEDS, SCREEN_SEEDS, StepAudit,
    make_env, save_checkpoint, eval_one, COURSE_ARMS, run_arm, final_confirm, FINAL_CONFIRM_N,
    FINAL_CONFIRM_SEEDS)

EXTENSION_STEPS = 16_384
EXTENSION_GATE_SEEDS = {0: tuple(range(2_144_000, 2_144_064)),
                        1: tuple(range(2_145_000, 2_145_064))}


def extend(seed):
    common = OUT / f"seed_{seed}" / "common_level0"
    source = common / "step_0065536"
    target = common / "extension_from_65536"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite extension output: {target}")
    target.mkdir(parents=True)
    rng_path = source / "rng_state.pkl"
    with rng_path.open("rb") as f:
        saved_rng = pickle.load(f)
    env = make_env([0] * N_ENVS, seed + 100)
    norm = VecNormalize.load(str(source / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = True, True
    model = PPO.load(str(source / "model.zip"), env=norm, device="cpu")
    if int(model.num_timesteps) != 65_536 or not model.policy.optimizer.state:
        norm.close()
        raise RuntimeError("Extension checkpoint is missing PPO/Adam state")
    obs = norm.reset()
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    # Restore process RNG snapshots only after environment/model construction. The worker
    # state and MuJoCo physical state are not restored; workers receive fresh reset seeds.
    random.setstate(saved_rng["python"])
    np.random.set_state(saved_rng["numpy"])
    torch.set_rng_state(saved_rng["torch"])
    model.set_logger(configure(str(target), ["csv"]))
    history = []
    completed = 0
    try:
        while completed < EXTENSION_STEPS:
            before = int(model.num_timesteps)
            audit = StepAudit({0}, [0] * N_ENVS)
            model.learn(BLOCK_STEPS, callback=audit, reset_num_timesteps=False)
            if int(model.num_timesteps) != before + BLOCK_STEPS:
                raise RuntimeError("Unexpected transition count in Level 0 extension")
            completed += BLOCK_STEPS
            snapshot = audit.snapshot()
            step_dir = target / f"step_{int(model.num_timesteps):07d}"
            metadata = save_checkpoint(model, norm, step_dir, dict(
                algorithm_version="algorithm_v21", phase="fresh_random_init_level0_extension",
                seed=seed, source_checkpoint=str(source), hardware_lock_sha256=LOCK_SHA,
                observation_dim=40, action_dim=2, control_hz=20,
                actual_ppo_steps=int(model.num_timesteps), rollout_audit=snapshot,
                actor_privileged_state=False, teacher_used=False, bc_used=False,
                safety_shield=False, final_holdout_used=False,
                resume_note="PPO/Adam/VecNormalize and process RNG restored; fresh MuJoCo resets"))
            row = dict(step=int(model.num_timesteps), checkpoint=str(step_dir), rollout=snapshot,
                ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                             if k.startswith("train/") and np.isfinite(v)},
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                files=metadata["files"])
            if completed % 8_192 == 0:
                screen = eval_one(model, norm, SCREEN_SEEDS[0], 0, step_dir / "screen_level_0.json")
                row["screen_level_0"] = screen["summary"]
                row["gate_screen_pass"] = (screen["summary"]["capture_rate"] >= .90 and
                    screen["summary"]["collision_rate"] <= .05 and screen["summary"]["timeout_rate"] <= .05)
            history.append(row)
            save_json(target / "training_history.json", history)
            print(json.dumps(dict(seed=seed, phase="extended_L0", step=int(model.num_timesteps),
                actual_step_mix=snapshot["aggregate_stage_step_fractions"],
                screen=(row.get("screen_level_0") or {}).get("outcomes")), ensure_ascii=False), flush=True)
        final_dir = target / "final_extended"
        save_checkpoint(model, norm, final_dir, dict(
            algorithm_version="algorithm_v21", phase="fresh_random_init_level0_extension_end",
            seed=seed, source_checkpoint=str(source), hardware_lock_sha256=LOCK_SHA,
            observation_dim=40, action_dim=2, control_hz=20, actual_ppo_steps=int(model.num_timesteps),
            actor_privileged_state=False, teacher_used=False, bc_used=False,
            safety_shield=False, final_holdout_used=False,
            resume_note="PPO/Adam/VecNormalize and process RNG restored; fresh MuJoCo resets"))
        screen_rows = [row for row in history if "screen_level_0" in row]
        adjacent_pass = len(screen_rows) >= 2 and all(row["gate_screen_pass"] for row in screen_rows[-2:])
        gate = eval_one(model, norm, EXTENSION_GATE_SEEDS[0], 0, target / "independent_gate_level_0_64.json")
        s = gate["summary"]
        gate_pass = adjacent_pass and s["capture_rate"] >= .90 and s["collision_rate"] <= .05 and s["timeout_rate"] <= .05
        result = dict(seed=seed, source=str(source), extended_checkpoint=str(final_dir),
            extra_steps=completed, global_step=int(model.num_timesteps), adjacent_screens=[
                {"step":row["step"],"summary":row["screen_level_0"],"pass":row["gate_screen_pass"]}
                for row in screen_rows[-2:]], adjacent_screens_pass=adjacent_pass,
            independent_gate_64=gate["summary"], independent_gate_seeds=list(EXTENSION_GATE_SEEDS[0]),
            course_transition_allowed=gate_pass, final_holdout_used=False,
            physical_state_resume="fresh MuJoCo reset; process RNG restored; worker RNG snapshot not injected")
        save_json(target / "promotion_gate.json", result)
        return result
    except Exception as exc:
        save_json(target / "failed_attempt.json", dict(seed=seed, phase="extended_L0",
            completed_extension_steps=completed, global_step=int(model.num_timesteps),
            exception_type=type(exc).__name__, exception=str(exc), hardware_lock_sha256=LOCK_SHA,
            final_holdout_used=False))
        raise
    finally:
        norm.close()


def main():
    gates = [extend(seed) for seed in TRAINING_SEEDS]
    save_json(OUT / "extension_gates.json", gates)
    branches = []
    if all(g["course_transition_allowed"] for g in gates):
        for gate in gates:
            for arm in COURSE_ARMS:
                branches.append(run_arm(gate["seed"], arm, gate["extended_checkpoint"]))
        confirmations = []
        for branch in branches:
            confirmations.append(dict(seed=branch["seed"], arm=branch["arm"],
                selected_checkpoint=branch["selected_checkpoint"],
                courses=final_confirm(branch["seed"], branch["arm"], branch["selected_checkpoint"])))
        save_json(OUT / "final_stage_confirmations_after_extension.json", dict(
            episodes_per_candidate_seed_course=FINAL_CONFIRM_N,
            seeds={str(k):list(v) for k,v in FINAL_CONFIRM_SEEDS.items()},
            model_selection_locked_before_confirmation=True, final_holdout_used=False,
            candidates=confirmations))
    else:
        save_json(OUT / "course_arms_after_extension.json", dict(
            status="NOT_RUN", reason="Both independent seeds did not satisfy adjacent Level 0 screens plus an independent 64-episode gate",
            gates=gates, final_holdout_used=False))
    save_json(OUT / "extension_completion.json", dict(
        extra_random_init_steps=sum(g["extra_steps"] for g in gates), gates=gates,
        branches=branches, branch_steps=sum(b["branch_steps"] for b in branches),
        final_confirmations_ran=bool(branches), final_holdout_used=False))


if __name__ == "__main__":
    main()
