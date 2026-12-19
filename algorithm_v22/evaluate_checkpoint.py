"""Repeatable development-set evaluation for a paired SACurr-PPO checkpoint (never holdout)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import evaluate
from algorithm_v22.train_sacurr import EXPECTED_HARDWARE_SHA, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stages", type=int, nargs="+", choices=range(8), default=[0, 5, 6, 7])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be >= 1")
    metadata = json.loads((args.checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("hardware_lock_sha256") != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("Checkpoint hardware lock mismatch")
    if metadata.get("algorithm_version") != "algorithm_v22" or metadata.get("obs_dim") != 40 or metadata.get("action_dim") != 2:
        raise ValueError("Expected a paired v2.2 40D/2D checkpoint")
    torch.set_num_threads(1)
    dummy = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=int(args.stages[0]))])
    norm = VecNormalize.load(str(args.checkpoint / "vecnormalize.pkl"), dummy)
    norm.training, norm.norm_reward = False, False
    model = PPO.load(str(args.checkpoint / "model.zip"), env=norm, device="cpu")
    results = {}
    for stage in args.stages:
        seeds = [args.seed_base + stage*1000 + i for i in range(args.episodes)]
        results[str(stage)] = evaluate(model, norm, seeds, stage,
            deterministic=not args.stochastic)["summary"]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    packet = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha(args.checkpoint/"model.zip"),
        vecnormalize_sha256=sha(args.checkpoint/"vecnormalize.pkl"), stages=results,
        deterministic=not args.stochastic, episodes_per_stage=args.episodes,
        seed_base=args.seed_base, evaluation_kind="development_only", final_holdout_used=False,
        generated_at_local=datetime.now().astimezone().isoformat())
    args.output.write_text(json.dumps(packet, indent=2), encoding="utf-8")
    norm.close()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
