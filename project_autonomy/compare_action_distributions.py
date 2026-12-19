"""Paired development evaluation of clipped and tanh-bounded PPO actions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import evaluate
from project_autonomy.squashed_ppo_policy import SquashedPPOPolicy


ROOT = Path(__file__).resolve().parents[1]


def run(checkpoint: Path, output_dir: Path, episodes: int = 64, seed_l2: int = 3_702_000,
        seed_l3: int = 3_703_000):
    checkpoint = checkpoint.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dummy = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), dummy)
    norm.training = False
    norm.norm_reward = False
    standard = PPO.load(str(checkpoint / "model.zip"), device="cpu")
    squashed = PPO.load(str(checkpoint / "model.zip"), custom_objects={"policy_class": SquashedPPOPolicy}, device="cpu")
    if int(standard.num_timesteps) != int(squashed.num_timesteps):
        raise RuntimeError("paired candidates do not share the same source checkpoint")
    if int(standard.num_timesteps) != 262_144:
        raise RuntimeError(f"unexpected source checkpoint step {standard.num_timesteps}")

    packets = {}
    for stage, seed_base in ((2, seed_l2), (3, seed_l3)):
        seeds = list(range(seed_base, seed_base + episodes))
        for name, model in (("standard_clipped", standard), ("squashed_bounded", squashed)):
            path = output_dir / f"{name}_L{stage}_n{episodes}_seed{seed_base}.json"
            if path.exists():
                raise FileExistsError(path)
            result = evaluate(model, norm, seeds, stage, deterministic=True)
            packet = {
                "candidate": name,
                "global_step": int(model.num_timesteps),
                "stage": stage,
                "episodes": episodes,
                "seed_base": seed_base,
                "seeds": seeds,
                "deterministic": True,
                "evaluation_kind": "paired_development_only",
                "final_holdout_used": False,
                **result,
            }
            path.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            packets[(stage, name)] = result
            print(f"{name} L{stage}: {result['summary']}", flush=True)

    paired = {}
    for stage in (2, 3):
        a = packets[(stage, "standard_clipped")]["episodes"]
        b = packets[(stage, "squashed_bounded")]["episodes"]
        if [r["seed"] for r in a] != [r["seed"] for r in b]:
            raise RuntimeError("paired seed order mismatch")
        paired[str(stage)] = {
            "episodes": episodes,
            "standard_captures": sum(r["capture"] for r in a),
            "bounded_captures": sum(r["capture"] for r in b),
            "standard_collisions": sum(r["collision"] for r in a),
            "bounded_collisions": sum(r["collision"] for r in b),
            "capture_to_collision": sum(x["capture"] and y["collision"] for x, y in zip(a, b)),
            "collision_to_capture": sum(x["collision"] and y["capture"] for x, y in zip(a, b)),
            "timeout_to_capture": sum(x["timeout"] and y["capture"] for x, y in zip(a, b)),
            "capture_to_timeout": sum(x["capture"] and y["timeout"] for x, y in zip(a, b)),
            "mean_speed_delta_bounded_minus_standard": float(np.mean([y["mean_actual_speed_mps"] - x["mean_actual_speed_mps"] for x, y in zip(a, b)])),
            "capture_window_mean_radial_closing_mps_standard": float(np.mean([
                row["radial_closing_mps"] for ep in a for row in ep["trace"]
                if 0.20 <= row["distance_m"] <= 0.34
            ])) if any(0.20 <= row["distance_m"] <= 0.34 for ep in a for row in ep["trace"]) else None,
            "capture_window_mean_radial_closing_mps_bounded": float(np.mean([
                row["radial_closing_mps"] for ep in b for row in ep["trace"]
                if 0.20 <= row["distance_m"] <= 0.34
            ])) if any(0.20 <= row["distance_m"] <= 0.34 for ep in b for row in ep["trace"]) else None,
            "deterministic_predict_output_is_already_env_bounded": True,
        }
    summary = {
        "experiment": "pretraining paired closed-loop action-distribution diagnostic",
        "source_checkpoint": str(checkpoint),
        "source_global_step": 262_144,
        "course_seed_bases": {"L2": seed_l2, "L3": seed_l3},
        "episodes_per_candidate_per_stage": episodes,
        "standard_candidate": "original diagonal Gaussian with environment clipping",
        "bounded_candidate": "tanh-squashed diagonal Gaussian, same weights and VecNormalize",
        "results": paired,
        "final_holdout_used": False,
        "development_only": True,
    }
    summary_path = output_dir / "PAIRED_ACTION_DISTRIBUTION_SUMMARY.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    norm.close()
    dummy.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed-l2", type=int, default=3_702_000)
    parser.add_argument("--seed-l3", type=int, default=3_703_000)
    args = parser.parse_args()
    run(args.checkpoint, args.output_dir, args.episodes, args.seed_l2, args.seed_l3)
