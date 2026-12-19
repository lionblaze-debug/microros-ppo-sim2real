"""Matched fixed-seed development comparison for two same-start PPO branches."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import evaluate
from project_autonomy.squashed_ppo_policy import SquashedPPOPolicy
from project_autonomy.censored_ppo_policy import CensoredPPOPolicy


ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson(successes: int, n: int):
    if not n:
        return [None, None]
    z = NormalDist().inv_cdf(.975)
    p = successes / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0., center-half), min(1., center+half)]


def load_candidate(path: Path):
    path = path.resolve()
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError(f"hardware lock mismatch: {path}")
    if meta.get("obs_dim", meta.get("observation_dim")) != 40 or meta.get("action_dim") != 2:
        raise RuntimeError(f"locked observation/action interface mismatch: {path}")
    if meta.get("safety_shield") or meta.get("bc_used") or meta.get("teacher_used") or meta.get("actor_privileged_state"):
        raise RuntimeError(f"non-pure PPO source rejected: {path}")
    custom = None
    if meta.get("action_distribution") == "tanh_squashed_diagonal_gaussian":
        custom = {"policy_class": SquashedPPOPolicy}
    elif meta.get("action_distribution") == "censored_diagonal_gaussian":
        custom = {"policy_class": CensoredPPOPolicy}
    dummy = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=0)])
    norm = VecNormalize.load(str(path / "vecnormalize.pkl"), dummy)
    norm.training = False
    norm.norm_reward = False
    model = PPO.load(str(path / "model.zip"), custom_objects=custom, device="cpu")
    if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
        raise RuntimeError("loaded model interface mismatch")
    return path, meta, model, norm, dummy


def run(first: Path, second: Path, output: Path, episodes: int, seed_base: int, stages: list[int], stage_episodes=None):
    first, second = first.resolve(), second.resolve()
    first_cfg = json.loads((first.parent.parent / "run_config.json").read_text(encoding="utf-8"))
    second_cfg = json.loads((second.parent.parent / "run_config.json").read_text(encoding="utf-8"))
    if Path(first_cfg.get("source_checkpoint", "")).resolve() != Path(second_cfg.get("source_checkpoint", "")).resolve():
        raise RuntimeError("branches do not share the same source checkpoint")
    if int(first_cfg.get("stage", -1)) != int(second_cfg.get("stage", -2)):
        raise RuntimeError("branch stages differ")
    source = Path(first_cfg["source_checkpoint"]).resolve()
    source_meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    source_step = int(source_meta["global_step"])
    first_meta = json.loads((first / "metadata.json").read_text(encoding="utf-8"))
    second_meta = json.loads((second / "metadata.json").read_text(encoding="utf-8"))
    first_delta = int(first_meta["global_step"]) - source_step
    second_delta = int(second_meta["global_step"]) - source_step
    if first_delta <= 0 or first_delta != second_delta:
        raise RuntimeError(f"selected checkpoints have unmatched transitions: {first_delta} vs {second_delta}")
    if first_meta.get("source_info", {}).get("source_model_sha256") != second_meta.get("source_info", {}).get("source_model_sha256"):
        raise RuntimeError("checkpoint source model lineage differs")
    if first_cfg.get("current_worker_stages") != second_cfg.get("current_worker_stages"):
        raise RuntimeError("initial worker allocation differs")
    stage_episodes = {int(k): int(v) for k, v in (stage_episodes or {}).items()}
    if any(stage_episodes.get(s, episodes) < 1 for s in stages):
        raise ValueError("per-stage episode counts must be positive")

    candidates = {}
    for label, path in (("standard", first), ("candidate", second)):
        candidates[label] = load_candidate(path)
        cpath, meta, model, _norm, _dummy = candidates[label]
        print(json.dumps({"loaded": label, "checkpoint": str(cpath), "step": model.num_timesteps,
                          "action_distribution": meta.get("action_distribution", "unbounded_diagonal_gaussian_with_env_clipping")}, ensure_ascii=False), flush=True)

    packets = {}
    for stage in stages:
        n_stage = stage_episodes.get(int(stage), int(episodes))
        nbase = seed_base + int(stage) * 1000
        seeds = list(range(nbase, nbase + n_stage))
        for label in ("standard", "candidate"):
            cpath, _meta, model, norm, _dummy = candidates[label]
            path = output / f"{label}_L{stage}_n{episodes}_seed{nbase}.json"
            if path.exists():
                raise FileExistsError(path)
            result = evaluate(model, norm, seeds, stage, deterministic=True)
            summary = result["summary"]
            summary["capture_rate_wilson_95"] = wilson(summary["captures"], n_stage)
            summary["collision_rate_wilson_95"] = wilson(summary["collisions"], n_stage)
            summary["timeout_rate_wilson_95"] = wilson(summary["timeouts"], n_stage)
            for ep in result["episodes"]:
                window = [row for row in ep["trace"] if .20 <= row["distance_m"] <= .34]
                ep["capture_window_mean_radial_closing_mps"] = (
                    sum(row["radial_closing_mps"] for row in window) / len(window) if window else None)
                ep["capture_window_max_hold_s"] = max((row["capture_hold_s"] for row in window), default=0.)
            packet = {
                "candidate": label,
                "checkpoint": str(cpath),
                "global_step": int(model.num_timesteps),
                "model_sha256": digest(cpath / "model.zip"),
                "vecnormalize_sha256": digest(cpath / "vecnormalize.pkl"),
                "action_distribution": candidates[label][1].get("action_distribution", "unbounded_diagonal_gaussian_with_env_clipping"),
                "stage": int(stage), "episodes": n_stage, "seed_base": nbase, "seeds": seeds,
                "deterministic": True, "evaluation_kind": "development_only",
                "final_holdout_used": False, **result,
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            packets[(label, stage)] = packet
            print(json.dumps({"candidate": label, "stage": stage, **summary}, ensure_ascii=False), flush=True)

    paired = {}
    for stage in stages:
        n_stage = stage_episodes.get(int(stage), int(episodes))
        a = packets[("standard", stage)]["episodes"]
        b = packets[("candidate", stage)]["episodes"]
        if [row["seed"] for row in a] != [row["seed"] for row in b]:
            raise RuntimeError(f"paired seed mismatch at L{stage}")
        paired[str(stage)] = {
            "episodes": n_stage,
            "standard": packets[("standard", stage)]["summary"],
            "candidate": packets[("candidate", stage)]["summary"],
            "capture_to_collision": sum(x["capture"] and y["collision"] for x, y in zip(a, b)),
            "collision_to_capture": sum(x["collision"] and y["capture"] for x, y in zip(a, b)),
            "capture_to_timeout": sum(x["capture"] and y["timeout"] for x, y in zip(a, b)),
            "timeout_to_capture": sum(x["timeout"] and y["capture"] for x, y in zip(a, b)),
            "mean_speed_delta_candidate_minus_standard": sum(y["mean_actual_speed_mps"]-x["mean_actual_speed_mps"] for x, y in zip(a,b))/n_stage,
            "mean_capture_window_radial_closing_candidate_minus_standard": _window_delta(a,b),
            "mean_stopped_fraction_delta_candidate_minus_standard": sum(y["stopped_fraction"]-x["stopped_fraction"] for x,y in zip(a,b))/n_stage,
        }
    summary = {
        "experiment": "same-source, equal-on-policy-transition PPO checkpoint comparison",
        "first_checkpoint": str(first), "second_checkpoint": str(second),
        "same_source_checkpoint": first_cfg["source_checkpoint"],
        "actual_matched_training_transitions": first_delta,
        "course_seed_base": seed_base,
        "episodes_per_candidate_per_stage": {str(s): stage_episodes.get(int(s), int(episodes)) for s in stages},
        "paired_results": paired, "final_holdout_used": False,
    }
    summary_path = output / "PAIRED_TRAINED_ACTION_DISTRIBUTION_SUMMARY.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for _, _, _, norm, dummy in candidates.values():
        norm.close(); dummy.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def _window_delta(a, b):
    def mean(rows):
        values = [ep["capture_window_mean_radial_closing_mps"] for ep in rows
                  if ep["capture_window_mean_radial_closing_mps"] is not None]
        return sum(values)/len(values) if values else None
    ma, mb = mean(a), mean(b)
    return None if ma is None or mb is None else mb-ma


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--standard", type=Path, required=True)
    p.add_argument("--bounded", type=Path, required=True, help="candidate PPO checkpoint (legacy flag name)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--seed-base", type=int, default=3_900_000)
    p.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--stage-episodes", nargs="*", default=[], metavar="STAGE=COUNT",
                   help="override selected cohort sizes, e.g. 0=32 1=32 2=32 3=64")
    a = p.parse_args()
    counts = {}
    for item in a.stage_episodes:
        stage, count = item.split("=", 1)
        counts[int(stage.removeprefix("L"))] = int(count)
    run(a.standard, a.bounded, a.output, a.episodes, a.seed_base, a.stages, counts)
