"""Safe checkpoint, worker-course and hardware-lock preflight for v2.1 runs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from algorithm_v21.branch_train import ARMS, LOCK_SHA, SOURCE, make_env

ROOT = Path(__file__).resolve().parents[1]


def main():
    lock_path = ROOT / "outputs" / "hardware_v11" / "final_hardware_lock.json"
    actual_lock = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    if actual_lock != LOCK_SHA:
        raise RuntimeError(f"Hardware lock hash mismatch: {actual_lock}")
    metadata = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("global_step") != 65536 or metadata.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError("Source checkpoint metadata does not match v2.1 branch contract")
    for arm, stages in ARMS.items():
        expected = {str(stage): stages.count(stage) / len(stages) for stage in sorted(set(stages))}
        if len(stages) != 4 or sum(stages) not in (1, 2, 3, 4):
            raise RuntimeError(f"Unexpected four-worker schedule for {arm}: {stages}")
        print(json.dumps({"arm": arm, "fixed_worker_stages": stages,
                          "expected_step_fraction": expected}, ensure_ascii=False), flush=True)
    torch.set_num_threads(1)
    env = make_env((0, 0, 1, 1), 2_120_021)
    try:
        norm = VecNormalize.load(str(SOURCE / "vecnormalize.pkl"), env)
        norm.training, norm.norm_reward = False, False
        live = norm.env_method("audited_curriculum")
        actual = [int(row["lesson_stage"]) for row in live]
        if actual != [0, 0, 1, 1]:
            raise RuntimeError(f"Live reset-boundary worker stages mismatch: {actual}")
        model = PPO.load(str(SOURCE / "model.zip"), env=norm, device="cpu")
        if int(model.num_timesteps) != 65536:
            raise RuntimeError(f"Source global step mismatch: {model.num_timesteps}")
        if len(model.policy.optimizer.state) == 0:
            raise RuntimeError("PPO optimizer state was not restored")
        obs = norm.reset()
        model._last_obs = obs
        model._last_episode_starts = np.ones(4, dtype=bool)
        model._last_original_obs = norm.get_original_obs()
        action, _ = model.predict(obs, deterministic=True)
        if tuple(obs.shape) != (4, 40) or tuple(action.shape) != (4, 2):
            raise RuntimeError(f"Unexpected policy interface {obs.shape} -> {action.shape}")
        _, reward, _, infos = norm.step(action)
        seen = [int(info["algorithm_v20"]["lesson_stage"]) for info in infos]
        if seen != [0, 0, 1, 1]:
            raise RuntimeError(f"One-step worker telemetry mismatch: {seen}")
        print(json.dumps({"status": "PASS", "source_global_step": model.num_timesteps,
            "optimizer_state_entries": len(model.policy.optimizer.state),
            "hardware_lock_sha256": actual_lock, "live_reset_stages": actual,
            "post_step_stages": seen, "observation_shape": list(obs.shape),
            "action_shape": list(action.shape), "one_step_reward_sum": float(np.sum(reward)),
            "physical_state_resume": "fresh reset; MuJoCo state is not serialized"}, ensure_ascii=False), flush=True)
        norm.close()
    finally:
        try:
            env.close()
        except Exception:
            pass

    new = json.loads((ROOT / "outputs" / "algorithm_v21" / "collision_diagnosis" /
                      "historical_confirmation_replay" / "level_1" / "episodes.json").read_text(encoding="utf-8"))
    old = json.loads((ROOT / "outputs" / "algorithm_v20" / "branch_confirmation" /
                      "B_level1_only" / "step_0065536" / "confirmation" / "level_1.json").read_text(encoding="utf-8"))
    old_by = {int(row["seed"]): row for row in old["episodes"]}
    new_by = {int(row["seed"]): row for row in new["episodes"]}
    same = set(old_by) == set(new_by) and all(
        old_by[seed].get("outcome") == new_by[seed].get("outcome") for seed in new_by)
    print(json.dumps({"historical_confirmation_replay": "EXACT_OUTCOME_MATCH" if same else "OUTCOME_MISMATCH",
        "episodes": len(new_by), "matched_outcomes": sum(old_by.get(seed, {}).get("outcome") == row.get("outcome")
        for seed, row in new_by.items()), "outcomes": new["summary"]["outcomes"],
        "purpose": "report/reproduction only; excluded from branch selection"}, ensure_ascii=False), flush=True)
    if not same:
        raise RuntimeError("Historical confirmation replay did not reproduce per-seed outcomes")


if __name__ == "__main__":
    main()
