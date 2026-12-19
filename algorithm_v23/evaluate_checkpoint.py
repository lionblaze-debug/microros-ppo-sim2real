"""Frozen 40D/2D PPO development evaluation with matched VecNormalize and Wilson intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import evaluate
from algorithm_v23.train_adaptive_collision import EXPECTED_HARDWARE_SHA, sha


def verify_checkpoint_lineage(checkpoint: Path, meta: dict) -> dict:
    """Validate direct checkpoint metadata or the v2.3 run-config source chain.

    v2.3 branch checkpoints predate the addition of hardware/interface fields to
    checkpoint metadata. Their immutable run_config records the source hashes and
    hardware lock, so validate that chain plus each checkpoint's file hashes.
    """
    if meta.get("hardware_lock_sha256") == EXPECTED_HARDWARE_SHA:
        obs_dim = meta.get("obs_dim", meta.get("observation_dim"))
        action_dim = meta.get("action_dim")
        return {"mode": "direct_metadata", "obs_dim": obs_dim, "action_dim": action_dim}

    seed_dir = checkpoint.parent.parent
    config_path = seed_dir / "run_config.json"
    complete_path = seed_dir / "completed.json"
    if not config_path.exists() or not complete_path.exists():
        raise RuntimeError("checkpoint lacks lock metadata and a complete v2.3 lineage")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    completed = json.loads(complete_path.read_text(encoding="utf-8"))
    restore = config.get("source_restore", {})
    source_path = Path(config.get("source_checkpoint", ""))
    if config.get("hardware_lock_sha256") != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("v2.3 run config hardware lock mismatch")
    if config.get("algorithm_version") != "algorithm_v23":
        raise RuntimeError("checkpoint lineage is not algorithm_v23")
    if not completed.get("completed") or completed.get("final_holdout_used"):
        raise RuntimeError("v2.3 branch is incomplete or used final holdout")
    if completed.get("source_checkpoint") != str(source_path):
        raise RuntimeError("checkpoint source path differs from completed branch record")
    if int(meta.get("source_global_step", -1)) != int(completed.get("source_global_step", -2)):
        raise RuntimeError("checkpoint source step differs from completed branch record")
    if not source_path.exists():
        raise RuntimeError("recorded source checkpoint is missing")
    source_meta = json.loads((source_path / "metadata.json").read_text(encoding="utf-8"))
    source_lock = source_meta.get("hardware_lock_sha256")
    if source_lock != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("recorded source checkpoint hardware lock mismatch")
    expected_source = {
        "model.zip": restore.get("source_model_sha256"),
        "vecnormalize.pkl": restore.get("source_vecnormalize_sha256"),
        "optimizer_state.pkl": restore.get("source_optimizer_sha256"),
    }
    for name, expected in expected_source.items():
        if not expected or sha(source_path / name) != expected:
            raise RuntimeError(f"recorded source {name} hash mismatch")
    if completed.get("variant") != meta.get("variant"):
        raise RuntimeError("checkpoint variant differs from completed branch record")
    recorded_files = meta.get("file_sha256", {})
    for name in ("model.zip", "vecnormalize.pkl"):
        if not recorded_files.get(name) or sha(checkpoint / name) != recorded_files[name]:
            raise RuntimeError(f"checkpoint {name} hash does not match its metadata")
    return {"mode": "v2.3_lineage", "obs_dim": config.get("observation_dim"),
            "action_dim": config.get("action_dim"), "hardware_lock_sha256": EXPECTED_HARDWARE_SHA,
            "source_checkpoint": str(source_path), "source_model_sha256": restore["source_model_sha256"]}


def wilson(successes, n, z=NormalDist().inv_cdf(0.975)):
    if n <= 0: return [None, None]
    p = successes / n
    denom = 1.0 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p)/n) + (z*z/(4*n*n))) / denom
    return [max(0.0, center-half), min(1.0, center+half)]


def run(checkpoint, episodes, seed_base, stochastic, output, stage=7):
    checkpoint, output = Path(checkpoint), Path(output)
    meta = json.loads((checkpoint/"metadata.json").read_text(encoding="utf-8"))
    lineage = verify_checkpoint_lineage(checkpoint, meta)
    if lineage.get("obs_dim") != 40 or lineage.get("action_dim") != 2:
        raise RuntimeError("checkpoint 40D/2D interface mismatch")
    if meta.get("safety_shield", False) or meta.get("bc_used", False) or meta.get("teacher_used", False) or meta.get("actor_privileged_state", False):
        raise RuntimeError("evaluation accepts only pure non-privileged PPO")
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=stage)])
    norm = VecNormalize.load(str(checkpoint/"vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = False, False
    model = PPO.load(str(checkpoint/"model.zip"), env=norm, device="cpu")
    if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
        raise RuntimeError("loaded PPO policy does not match the 40D/2D interface")
    seeds = [int(seed_base+i) for i in range(episodes)]
    packet = evaluate(model, norm, seeds, stage, deterministic=not stochastic)
    summary = packet["summary"]
    summary["capture_rate_wilson_95"] = wilson(summary["captures"], episodes)
    summary["red_collision_rate_wilson_95"] = wilson(summary["collisions"], episodes)
    summary["timeout_rate_wilson_95"] = wilson(summary["timeouts"], episodes)
    result = dict(checkpoint=str(checkpoint), model_sha256=sha(checkpoint/"model.zip"),
        vecnormalize_sha256=sha(checkpoint/"vecnormalize.pkl"), global_step=int(model.num_timesteps),
        stage=stage, development_episodes=episodes, seed_base=seed_base, seeds=seeds,
        deterministic=not stochastic, evaluation_kind="development_only",
        final_holdout_used=False, checkpoint_lineage=lineage,
        summary=summary, episodes=packet["episodes"])
    if output.exists():
        norm.close()
        raise FileExistsError(f"Refusing to overwrite evaluation result: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    norm.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--stage", type=int, default=7, choices=range(8))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.checkpoint, args.episodes, args.seed_base, args.stochastic, args.output, args.stage)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))

