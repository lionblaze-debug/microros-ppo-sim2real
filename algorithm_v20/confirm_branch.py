"""Independent 64-episode development confirmation for a selected same-start PPO branch."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.evaluate import evaluate
from algorithm_v19.env import ProgressivePPOEnv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v20" / "branch_confirmation"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 64:
        raise ValueError("episodes must be in [1, 64]")
    folder = args.checkpoint.resolve()
    model = PPO.load(folder / "model.zip", device="cpu")
    dummy = DummyVecEnv([lambda: Monitor(ProgressivePPOEnv(fixed_stage=0))])
    norm = VecNormalize.load(folder / "vecnormalize.pkl", dummy)
    norm.training = False
    norm.norm_reward = False
    result = dict(checkpoint=str(folder), global_step=int(model.num_timesteps), episodes_per_cell=args.episodes,
                  paired_selection_confirmation=True, holdout_used=False, cells={})
    started = time.perf_counter()
    try:
        for split, base in (("selection", 1_470_000), ("confirmation", 1_480_000)):
            result[split] = {}
            for stage in (0, 1):
                seeds = tuple(range(base + stage * 1000, base + stage * 1000 + args.episodes))
                torch.manual_seed(1_570_000 + stage)
                packet = evaluate(model, norm, seeds, stage, deterministic=True,
                    output=OUT / folder.parent.name / folder.name / split / f"level_{stage}.json")
                result[split][str(stage)] = dict(summary=packet["summary"], seeds=list(seeds))
                print(json.dumps(dict(split=split, stage=stage, summary=packet["summary"]), ensure_ascii=False),
                      flush=True)
        gates = {}
        for stage in (0, 1):
            gates[str(stage)] = all(result[split][str(stage)]["summary"]["capture_rate"] >= .90 and
                result[split][str(stage)]["summary"]["collision_rate"] <= .05
                for split in ("selection", "confirmation"))
        result["course_gates"] = gates
        result["both_courses_pass"] = all(gates.values())
        result["elapsed_s"] = time.perf_counter() - started
        target = OUT / folder.parent.name / folder.name / "confirmation_summary.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"saved {target}; both_courses_pass={result['both_courses_pass']}", flush=True)
    finally:
        norm.close()


if __name__ == "__main__":
    main()
