"""Replay-from-reset counterfactual probes for representative L5 episodes.

This diagnostic only. Probed actions are never stored as demonstrations and are
never passed to PPO or used by the online policy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.diagnose_l5_action_loop import evaluate_one, sha
from project_autonomy.frozen_candidate_screen import LOCK_SHA


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True,
                   help="Existing deterministic 64-episode development packet from same seed cohort")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cp = args.checkpoint.resolve()
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    meta = json.loads((cp / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA or meta.get("obs_dim") != 40 or meta.get("action_dim") != 2:
        raise RuntimeError("checkpoint does not match locked hardware / policy interface")
    contacts = [r for r in ref["episodes_data"] if r["outcome"] == "target_contact"]
    if not contacts:
        raise RuntimeError("reference dev packet contains no target-contact episode")
    # Use a representative contact with adequate pre-impact history and one
    # successful episode on the same fixed dev cohort.
    contact = max(contacts, key=lambda r: (len(r.get("trace", [])), r.get("mean_radial_closing_mps", 0.0)))
    success_rows = [r for r in ref["episodes_data"] if r["outcome"] == "capture"]
    success = min(success_rows, key=lambda r: abs(r["mean_radial_closing_mps"] - contact["mean_radial_closing_mps"])) if success_rows else None
    chosen = [contact] + ([success] if success else [])
    torch.set_num_threads(1)
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=5)])
    results = []
    try:
        norm = VecNormalize.load(str(cp / "vecnormalize.pkl"), raw)
        norm.training = False
        norm.norm_reward = False
        model = PPO.load(str(cp / "model.zip"), env=norm, device="cpu")
        for expected in chosen:
            replay = evaluate_one(model, norm, int(expected["seed"]), 5)
            old, new = expected["trace"], replay["trace"]
            n = min(len(old), len(new))
            max_distance = max((abs(float(old[i]["distance_m"]) - float(new[i]["distance_m"])) for i in range(n)), default=float("inf"))
            max_action = max((float(np.max(np.abs(np.asarray(old[i]["executed_action"]) - np.asarray(new[i]["executed_action"])))) for i in range(n)), default=float("inf"))
            max_time = max((abs(float(old[i]["time_s"]) - float(new[i]["time_s"])) for i in range(n)), default=float("inf"))
            exact = (len(old) == len(new) and replay["outcome"] == expected["outcome"]
                     and max_distance <= 1e-7 and max_action <= 1e-7 and max_time <= 1e-7)
            ep_result = dict(seed=int(expected["seed"]), reference_outcome=expected["outcome"],
                             replay_outcome=replay["outcome"], replay_matches_reference=exact,
                             compared_steps=n, reference_steps=len(old), replay_steps=len(new),
                             max_distance_error_m=max_distance, max_executed_action_error=max_action,
                             max_time_error_s=max_time, probes=[])
            if not exact:
                ep_result["probe_status"] = "SKIPPED_REPLAY_MISMATCH"
                results.append(ep_result)
                continue
            ep_result["probe_status"] = "PREFIX_REPLAY_VERIFIED"
            event_time = float(expected["trace"][-1]["time_s"])
            dt = .05
            probe_delays = (.5, 1.0, 1.5) if expected["outcome"] == "target_contact" else (1.0,)
            for delay in probe_delays:
                start_step = max(0, int(round((event_time - delay) / dt)))
                for duration_s in (.20, .50, 1.00):
                    duration_steps = max(1, int(round(duration_s / dt)))
                    for kind in ("reduce_forward", "stop", "turn", "reverse"):
                        branch = evaluate_one(model, norm, int(expected["seed"]), 5,
                            intervention=dict(start_step=start_step, end_step=start_step + duration_steps, kind=kind))
                        intervened = [x for x in branch["trace"] if x["intervention"] is not None]
                        before = [x for x in branch["trace"] if x["step"] < start_step and x["step"] >= max(1, start_step - 4)]
                        after = [x for x in branch["trace"] if start_step + duration_steps <= x["step"] < start_step + duration_steps + 8]
                        ep_result["probes"].append(dict(
                            original_event_time_s=event_time, probe_delay_s=delay,
                            intervention_duration_s=duration_steps * dt,
                            intervention_start_step=start_step, intervention_steps=len(intervened),
                            action_kind=kind, outcome=branch["outcome"],
                            min_distance_m=min(float(x["distance_m"]) for x in branch["trace"]),
                            max_capture_hold_s=max(float(x["capture_hold_s"]) for x in branch["trace"]),
                            pre_probe_body_speed_mps=(float(np.mean([x["actual_body_forward_mps"] for x in before])) if before else None),
                            post_probe_body_speed_mps=(float(np.mean([x["actual_body_forward_mps"] for x in after])) if after else None),
                            post_probe_radial_closing_mps=(float(np.mean([x["radial_closing_mps"] for x in after])) if after else None),
                            interventions_applied_only_in_offline_replay=True,
                            entered_ppo_rollout=False))
            results.append(ep_result)
        packet = dict(schema="l5_replay_action_probe_v1", checkpoint=str(cp),
            checkpoint_step=int(model.num_timesteps), model_sha256=sha(cp / "model.zip"),
            vecnormalize_sha256=sha(cp / "vecnormalize.pkl"), hardware_lock_sha256=meta["hardware_lock_sha256"],
            reference_packet=str(args.reference.resolve()), reference_seed_base=ref.get("seed_base"),
            evaluation_kind="offline_counterfactual_diagnostic_only", final_holdout_used=False,
            no_teacher_actions=False, no_rollout_insertion=True, results=results)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "episodes": [
            {"seed": x["seed"], "outcome": x["replay_outcome"], "replay_verified": x["replay_matches_reference"],
             "probes": len(x["probes"])} for x in results]}, ensure_ascii=False), flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
