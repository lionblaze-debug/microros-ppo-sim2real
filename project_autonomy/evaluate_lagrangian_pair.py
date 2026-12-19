"""Paired development-only comparison of matched L3 PPO checkpoints."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import run_episode
from project_autonomy.frozen_candidate_screen import ci
from project_autonomy.lagrangian_ppo import LagrangianPPO


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/project_autonomy/training/L3/L3_standard_same_start262144_16k/checkpoints/step_000278528"
CAND = ROOT / "outputs/project_autonomy/training/L3/L3_lagrangian_costcritic_from262144_16k_fix2/checkpoints/step_000278528"
OUT = ROOT / "outputs/project_autonomy/development_diagnostics/L3_lagrangian_pair_seed4500000_n64.json"
SEEDS = list(range(4_500_000, 4_500_064))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_arm(checkpoint: Path, *, lagrangian: bool):
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), raw)
    norm.training = False
    norm.norm_reward = False
    model_cls = LagrangianPPO if lagrangian else PPO
    model = model_cls.load(str(checkpoint / "model.zip"), env=norm, device="cpu", force_reset=False)
    if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
        norm.close()
        raise RuntimeError("development comparison requires the locked 40D/2D PPO interface")
    return model, norm


def run_arm(name: str, checkpoint: Path, *, lagrangian: bool) -> list[dict]:
    model, norm = load_arm(checkpoint, lagrangian=lagrangian)
    rows = []
    try:
        for i, seed in enumerate(SEEDS, 1):
            rows.append(run_episode(model, norm, seed, 3, deterministic=True))
            if i % 8 == 0:
                write_partial(name, rows, checkpoint)
    finally:
        norm.close()
    return rows


def summarize(rows: list[dict]) -> dict:
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    n = max(1, len(rows))
    return {
        "episodes": len(rows), "outcomes": outcomes,
        "captures": outcomes.get("capture", 0),
        "collisions": outcomes.get("red_collision", 0) + outcomes.get("target_contact", 0),
        "timeouts": outcomes.get("timeout", 0),
        "capture_rate": outcomes.get("capture", 0) / n,
        "collision_rate": (outcomes.get("red_collision", 0) + outcomes.get("target_contact", 0)) / n,
        "timeout_rate": outcomes.get("timeout", 0) / n,
        "capture_wilson_95": ci(outcomes.get("capture", 0), n),
        "collision_wilson_95": ci(outcomes.get("red_collision", 0) + outcomes.get("target_contact", 0), n),
        "mean_stopped_fraction": float(np.mean([r["stopped_fraction"] for r in rows])) if rows else None,
        "mean_actual_speed_mps": float(np.mean([r["mean_actual_speed_mps"] for r in rows])) if rows else None,
        "mean_closing_mps": float(np.mean([r["mean_radial_closing_mps"] for r in rows])) if rows else None,
    }


def write_partial(name: str, rows: list[dict], checkpoint: Path) -> None:
    packet = {
        "kind": "paired L3 development evaluation; not a stage confirmation",
        "arm": name, "checkpoint": str(checkpoint), "seeds": SEEDS[:len(rows)],
        "episodes_completed": len(rows), "summary_so_far": summarize(rows),
        "episodes": rows, "final_holdout_used": False,
    }
    partial = OUT.with_name(OUT.stem + f"_{name}_partial.json")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    started = time.perf_counter()
    baseline = run_arm("standard", BASE, lagrangian=False)
    candidate = run_arm("lagrangian", CAND, lagrangian=True)
    paired = []
    for a, b in zip(baseline, candidate):
        if a["seed"] != b["seed"]:
            raise AssertionError("paired seeds lost alignment")
        paired.append({
            "seed": a["seed"], "standard_outcome": a["outcome"],
            "lagrangian_outcome": b["outcome"],
            "standard_capture": a["capture"], "lagrangian_capture": b["capture"],
            "standard_collision": a["collision"], "lagrangian_collision": b["collision"],
        })
    transitions = {
        "standard_collision_to_lagrangian_capture": sum(x["standard_collision"] and x["lagrangian_capture"] for x in paired),
        "standard_capture_to_lagrangian_collision": sum(x["standard_capture"] and x["lagrangian_collision"] for x in paired),
        "standard_timeout_to_lagrangian_capture": sum(x["standard_outcome"] == "timeout" and x["lagrangian_capture"] for x in paired),
        "standard_capture_to_lagrangian_timeout": sum(x["standard_capture"] and x["lagrangian_outcome"] == "timeout" for x in paired),
    }
    result = {
        "stage": 3, "seed_range": [SEEDS[0], SEEDS[-1]], "episodes_per_arm": len(SEEDS),
        "deterministic": True, "same_paired_seeds": True,
        "standard": {"checkpoint": str(BASE), "model_sha256": sha(BASE / "model.zip"),
                     "vecnormalize_sha256": sha(BASE / "vecnormalize.pkl"), "summary": summarize(baseline),
                     "episodes": baseline},
        "lagrangian": {"checkpoint": str(CAND), "model_sha256": sha(CAND / "model.zip"),
                       "vecnormalize_sha256": sha(CAND / "vecnormalize.pkl"), "summary": summarize(candidate),
                       "episodes": candidate},
        "paired_outcome_transitions": transitions,
        "elapsed_seconds": time.perf_counter() - started,
        "final_holdout_used": False,
        "stage_gate_status": "L3_PENDING; this 64-episode set is development-only",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"standard": result["standard"]["summary"],
                      "lagrangian": result["lagrangian"]["summary"],
                      "paired_transitions": transitions, "elapsed_seconds": result["elapsed_seconds"],
                      "output": str(OUT)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
