"""Extend only the not-yet-stable fresh L0 seed to the planned 131,072-step cap."""
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from algorithm_v21.branch_train import LOCK_SHA, N_ENVS, BLOCK_STEPS, save_json
from algorithm_v21.crossseed_train import (
    OUT, SCREEN_SEEDS, StepAudit, make_env, save_checkpoint, eval_one,
)

SEED = 921_001
SOURCE = OUT / f"seed_{SEED}" / "common_level0" / "extension_from_65536" / "final_extended"
TARGET = OUT / f"seed_{SEED}" / "common_level0" / "extension_from_81920_to_131072"
TARGET_STEPS = 49_152
GATE_SEEDS = tuple(range(2_146_000, 2_146_064))


def main():
    if TARGET.exists():
        raise FileExistsError(f"Refusing to overwrite {TARGET}")
    meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    source_step = int(meta["global_step"])
    if source_step != 81_920:
        raise RuntimeError(f"Expected 81,920-step source, found {source_step}")
    with (SOURCE / "rng_state.pkl").open("rb") as f:
        saved_rng = pickle.load(f)
    TARGET.mkdir(parents=True)
    env = make_env([0] * N_ENVS, SEED + 300)
    norm = VecNormalize.load(str(SOURCE / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = True, True
    model = PPO.load(str(SOURCE / "model.zip"), env=norm, device="cpu")
    if int(model.num_timesteps) != source_step or not model.policy.optimizer.state:
        norm.close()
        raise RuntimeError("PPO/Adam checkpoint did not restore the expected 81,920-step state")
    obs = norm.reset()
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    random.setstate(saved_rng["python"])
    np.random.set_state(saved_rng["numpy"])
    torch.set_rng_state(saved_rng["torch"])
    model.set_logger(configure(str(TARGET), ["csv"]))
    history = []
    completed = 0
    try:
        while completed < TARGET_STEPS:
            before = int(model.num_timesteps)
            audit = StepAudit({0}, [0] * N_ENVS)
            model.learn(BLOCK_STEPS, callback=audit, reset_num_timesteps=False)
            if int(model.num_timesteps) != before + BLOCK_STEPS:
                raise RuntimeError("Unexpected PPO environment interaction count")
            completed += BLOCK_STEPS
            snap = audit.snapshot()
            step_dir = TARGET / f"step_{int(model.num_timesteps):07d}"
            saved = save_checkpoint(model, norm, step_dir, dict(
                algorithm_version="algorithm_v21", phase="fresh_random_init_level0_continuation",
                seed=SEED, source_checkpoint=str(SOURCE), hardware_lock_sha256=LOCK_SHA,
                observation_dim=40, action_dim=2, control_hz=20,
                actual_ppo_steps=int(model.num_timesteps), rollout_audit=snap,
                actor_privileged_state=False, teacher_used=False, bc_used=False,
                safety_shield=False, final_holdout_used=False,
                resume_note="PPO/Adam/VecNormalize and process RNG restored; fresh MuJoCo resets; worker RNG not injected"))
            row = dict(step=int(model.num_timesteps), checkpoint=str(step_dir), rollout=snap,
                ppo_metrics={k: float(v) for k, v in model.logger.name_to_value.items()
                             if k.startswith("train/") and np.isfinite(v)},
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                files=saved["files"])
            if completed % 8_192 == 0:
                screen = eval_one(model, norm, SCREEN_SEEDS[0], 0, step_dir / "screen_level_0.json")
                s = screen["summary"]
                row["screen_level_0"] = s
                row["screen_pass"] = s["capture_rate"] >= .90 and s["collision_rate"] <= .05 and s["timeout_rate"] <= .05
            history.append(row)
            save_json(TARGET / "training_history.json", history)
            print(json.dumps({"seed": SEED, "step": model.num_timesteps,
                              "screen": row.get("screen_level_0", {}).get("outcomes"),
                              "actual_stage_steps": snap["aggregate_stage_environment_steps"]}, ensure_ascii=False), flush=True)

        final_dir = TARGET / "final_extended"
        save_checkpoint(model, norm, final_dir, dict(
            algorithm_version="algorithm_v21", phase="fresh_random_init_level0_extension_end",
            seed=SEED, source_checkpoint=str(SOURCE), hardware_lock_sha256=LOCK_SHA,
            observation_dim=40, action_dim=2, control_hz=20, actual_ppo_steps=int(model.num_timesteps),
            actor_privileged_state=False, teacher_used=False, bc_used=False,
            safety_shield=False, final_holdout_used=False,
            resume_note="PPO/Adam/VecNormalize and process RNG restored; fresh MuJoCo resets; worker RNG not injected"))
        screens = [x for x in history if "screen_level_0" in x]
        adjacent = len(screens) >= 2 and all(x["screen_pass"] for x in screens[-2:])
        gate = eval_one(model, norm, GATE_SEEDS, 0, TARGET / "independent_gate_level_0_64.json")
        s = gate["summary"]
        gate_pass = adjacent and s["capture_rate"] >= .90 and s["collision_rate"] <= .05 and s["timeout_rate"] <= .05
        result = dict(seed=SEED, source=str(SOURCE), extended_checkpoint=str(final_dir),
            extra_steps=completed, global_step=int(model.num_timesteps),
            adjacent_screens=[{"step":x["step"], "summary":x["screen_level_0"], "pass":x["screen_pass"]}
                              for x in screens[-2:]], adjacent_screens_pass=adjacent,
            independent_gate_64=s, independent_gate_seeds=list(GATE_SEEDS),
            course_transition_allowed=gate_pass, final_holdout_used=False,
            physical_state_resume="fresh MuJoCo reset; process RNG restored; worker RNG snapshot not injected")
        save_json(TARGET / "promotion_gate.json", result)
        print(json.dumps({"seed": SEED, "status": "L0_GATE_PASS" if gate_pass else "L0_GATE_NOT_PASSED",
                          "gate": s, "adjacent_screens_pass": adjacent,
                          "checkpoint": str(final_dir)}, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        save_json(TARGET / "failed_attempt.json", dict(seed=SEED, phase="continue_l0_to_131072",
            completed_extension_steps=completed, global_step=int(model.num_timesteps),
            exception_type=type(exc).__name__, exception=str(exc), hardware_lock_sha256=LOCK_SHA,
            final_holdout_used=False))
        raise
    finally:
        norm.close()


if __name__ == "__main__":
    main()
