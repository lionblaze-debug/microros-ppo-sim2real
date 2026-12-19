"""Matched, frozen 40D/2D PPO candidate screens on shared development seeds."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import evaluate
from algorithm_v23.evaluate_checkpoint import verify_checkpoint_lineage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "project_autonomy" / "candidate_screens"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
CANDIDATES = {
    "v19_best": ROOT / "outputs/algorithm_v19/best_model",
    "v20_best": ROOT / "outputs/algorithm_v20/best_model",
    "v21_C": ROOT / "outputs/algorithm_v21/branches/C_25_75_1x3/step_0081920",
    "v22_best": ROOT / "outputs/algorithm_v22/best_model_step_00708608",
    "v23_A": ROOT / "outputs/algorithm_v23/A_original/seed_2330001/checkpoints/step_00774144",
}


def ci(k, n):
    if n <= 0:
        return [None, None]
    z = NormalDist().inv_cdf(.975); p = k/n
    d = 1 + z*z/n; c = (p + z*z/(2*n))/d
    h = z*math.sqrt((p*(1-p)/n)+(z*z/(4*n*n)))/d
    return [max(0,c-h), min(1,c+h)]


def evaluate_stage(name: str, checkpoint: Path, stage: int, episodes: int, seed_base: int,
                   output: Path, evaluation_kind: str = "development_only"):
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    meta = json.loads((checkpoint/"metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA:
        lineage = verify_checkpoint_lineage(checkpoint, meta)
        if lineage.get("hardware_lock_sha256") != LOCK_SHA:
            raise RuntimeError(f"hardware lock lineage mismatch for {name}")
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=stage)])
    try:
        norm = VecNormalize.load(str(checkpoint/"vecnormalize.pkl"), env)
        norm.training, norm.norm_reward = False, False
        model = PPO.load(str(checkpoint/"model.zip"), env=norm, device="cpu")
        if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
            raise RuntimeError("candidate policy does not have the locked 40D/2D interface")
        seeds = list(range(seed_base, seed_base+episodes))
        result = evaluate(model, norm, seeds, stage, deterministic=True)
        summary = result["summary"]
        summary["capture_rate_wilson_95"] = ci(summary["captures"], episodes)
        summary["collision_rate_wilson_95"] = ci(summary["collisions"], episodes)
        summary["timeout_rate_wilson_95"] = ci(summary["timeouts"], episodes)
        packet = dict(candidate=name, checkpoint=str(checkpoint), global_step=int(model.num_timesteps),
            model_sha256=meta.get("file_sha256", {}).get("model.zip"), stage=stage,
            episodes=episodes, seed_base=seed_base, seeds=seeds, deterministic=True,
            norm_obs=bool(norm.norm_obs), norm_reward=bool(norm.norm_reward),
            evaluation_kind=evaluation_kind, final_holdout_used=False,
            summary=summary, episodes_data=result["episodes"])
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        norm.close()
        return summary
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=sorted(CANDIDATES), required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed-base", type=int, default=2_430_000)
    parser.add_argument("--stages", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--kind", choices=("development_only", "stage_confirmation"), default="development_only")
    args = parser.parse_args()
    if args.kind == "stage_confirmation" and args.episodes != 128:
        parser.error("formal stage confirmation requires exactly 128 episodes")
    for stage in args.stages:
        path = OUT/f"{args.candidate}_L{stage}_n{args.episodes}_seed{args.seed_base}_{args.kind}.json"
        result = evaluate_stage(args.candidate, CANDIDATES[args.candidate], stage,
                                args.episodes, args.seed_base+stage*1000, path, args.kind)
        print(json.dumps(dict(candidate=args.candidate, stage=stage, result=result,
                              output=str(path)), ensure_ascii=False), flush=True)
