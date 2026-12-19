"""Paired frozen evaluation of v1.9 checkpoints on v2.0 Level 0/1 dev scenes."""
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
V19 = ROOT / "outputs" / "algorithm_v19"
OUT = ROOT / "outputs" / "algorithm_v20" / "frozen_evaluation"

CHECKPOINTS = {
    "seed919201_best_L0_49152": V19 / "best_model",
    "seed919301_rep_L0_8192": V19 / "formal" / "seed_919301" / "step_0008192",
    "seed919401_rep_L0_32768": V19 / "formal" / "seed_919401" / "step_0032768",
    "seed919201_trained_L1_131072": V19 / "extensions" / "seed_919201_to_131072" / "step_0131072",
}


def evaluate_one(name, folder, stage, seeds, stochastic, episodes):
    model_path = folder / "model.zip"
    norm_path = folder / "vecnormalize.pkl"
    if not model_path.is_file() or not norm_path.is_file():
        raise FileNotFoundError(f"Unpaired/missing checkpoint files under {folder}")
    model = PPO.load(model_path, device="cpu")
    dummy = DummyVecEnv([lambda: Monitor(ProgressivePPOEnv(fixed_stage=0))])
    norm = VecNormalize.load(norm_path, dummy)
    norm.training = False
    norm.norm_reward = False
    # Paired stochastic action draws across model arms and task levels.
    torch.manual_seed(220000 + (1 if stochastic else 0))
    np.random.seed(220000 + (1 if stochastic else 0))
    started = time.perf_counter()
    result = evaluate(model, norm, seeds[:episodes], stage, deterministic=not stochastic,
                      output=OUT / name / f"level_{stage}" / ("stochastic.json" if stochastic else "deterministic.json"))
    result["checkpoint"] = str(folder)
    result["frozen_vecnormalize"] = True
    result["reward_normalization_disabled"] = True
    result["model_global_steps"] = int(model.num_timesteps)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["dev_seed_range"] = [seeds[0], seeds[episodes - 1]]
    target = OUT / name / f"level_{stage}" / ("stochastic.json" if stochastic else "deterministic.json")
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    norm.close()
    return result["summary"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--include-extension", action="store_true")
    parser.add_argument("--models", nargs="*", choices=list(CHECKPOINTS))
    parser.add_argument("--resume", action="store_true", help="reuse existing complete cells")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 64:
        raise ValueError("episodes must be between 1 and 64")
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = dict(CHECKPOINTS)
    if not args.include_extension:
        chosen.pop("seed919201_trained_L1_131072")
    if args.models:
        missing = set(args.models) - set(chosen)
        if missing:
            raise ValueError(f"Requested models not enabled: {sorted(missing)}")
        chosen = {name: chosen[name] for name in args.models}
    seeds = {0: tuple(range(1_300_000, 1_300_064)),
             1: tuple(range(1_301_000, 1_301_064))}
    summary = dict(version="algorithm_v20_frozen_eval", episodes_per_cell=args.episodes,
                   seed_ranges={str(k): [v[0], v[args.episodes-1]] for k, v in seeds.items()},
                   paired_scenes=True, holdout_used=False, cells={})
    total = len(chosen) * 2 * 2
    done = 0
    for name, folder in chosen.items():
        summary["cells"][name] = {}
        for stage in (0, 1):
            summary["cells"][name][str(stage)] = {}
            for stochastic in (False, True):
                key = "stochastic" if stochastic else "deterministic"
                target = OUT / name / f"level_{stage}" / ("stochastic.json" if stochastic else "deterministic.json")
                if args.resume and target.is_file():
                    saved = json.loads(target.read_text(encoding="utf-8"))
                    if len(saved.get("episodes", [])) >= args.episodes:
                        summary["cells"][name][str(stage)][key] = saved["summary"]
                        print(json.dumps({"reused": True, "checkpoint": name, "stage": stage,
                                          "mode": key, "episodes": len(saved["episodes"])}, ensure_ascii=False),
                              flush=True)
                        done += 1
                        continue
                metrics = evaluate_one(name, folder, stage, seeds[stage], stochastic, args.episodes)
                summary["cells"][name][str(stage)][key] = metrics
                done += 1
                print(json.dumps({"completed": done, "total": total, "checkpoint": name,
                                  "stage": stage, "mode": key, "summary": metrics}, ensure_ascii=False),
                      flush=True)
    # Make a complete index from all cells already on disk, including earlier full-64
    # anchors and later smaller diagnostic screens.
    aggregate = dict(version="algorithm_v20_frozen_eval", paired_scenes=True, holdout_used=False, cells={})
    for name in CHECKPOINTS:
        aggregate["cells"][name] = {}
        for stage in (0, 1):
            aggregate["cells"][name][str(stage)] = {}
            for mode in ("deterministic", "stochastic"):
                target = OUT / name / f"level_{stage}" / f"{mode}.json"
                if target.is_file():
                    saved = json.loads(target.read_text(encoding="utf-8"))
                    aggregate["cells"][name][str(stage)][mode] = dict(episodes=len(saved.get("episodes", [])),
                        summary=saved["summary"], dev_seed_range=saved.get("dev_seed_range"),
                        frozen_vecnormalize=saved.get("frozen_vecnormalize"),
                        reward_normalization_disabled=saved.get("reward_normalization_disabled"))
    summary_path = OUT / "summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
