"""Account for a complete PPO block whose telemetry JSON contained a non-finite clearance."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import torch
from stable_baselines3 import PPO

from algorithm_v22.train_sacurr import RUN, sha, write_json, same_state


def main():
    checkpoint = RUN / "checkpoints" / "step_00118784"
    required = [checkpoint / "model.zip", checkpoint / "vecnormalize.pkl",
                checkpoint / "optimizer_state.pkl", checkpoint / "rng_state.pkl"]
    if not all(p.is_file() for p in required):
        raise FileNotFoundError("Partial checkpoint is missing model, VecNormalize, optimizer or RNG")
    model = PPO.load(str(checkpoint / "model.zip"), device="cpu")
    if int(model.num_timesteps) != 118784:
        raise RuntimeError(f"Unexpected saved PPO step count {model.num_timesteps}")
    with (checkpoint / "optimizer_state.pkl").open("rb") as stream:
        sidecar = pickle.load(stream)
    if not same_state(model.policy.optimizer.state_dict(), sidecar):
        raise RuntimeError("Partial checkpoint optimizer mismatch")
    state = dict(run_interactions=36864, global_step=118784,
        worker_stages_next_reset=[0, 4, 5, 7], frontier=4, frontier_streak=0,
        source_checkpoint=r"D:\codex\MicroROS-PPO\outputs\algorithm_v21\branches\C_25_75_1x3\step_0081920",
        last_checkpoint=str(checkpoint), final_holdout_used=False,
        resume_note="PPO block saved; worker stage map fixed [0,4,5,7]; per-worker counts 1024 each; hard-profile event telemetry unavailable after JSON serialization failure")
    write_json(checkpoint / "resume_state.json", state)
    write_json(RUN / "progress.json", state)
    event_path = RUN / "recovery_events.json"
    events = json.loads(event_path.read_text(encoding="utf-8")) if event_path.exists() else []
    events.append(dict(global_step=118784, additional_interactions_from_v21=36864,
        block_interactions=4096, worker_fixed_stages=[0, 4, 5, 7],
        worker_interactions=[1024, 1024, 1024, 1024],
        checkpoint_artifacts={p.name: sha(p) for p in required},
        optimizer_matches_model=True, telemetry_error="JSON rejected +Inf obstacle clearance in no-obstacle spawn diagnostics",
        learned_weights_retained=True, no_training_interactions_discarded=True,
        hard_profile_outcomes="unavailable for this block; not reconstructed"))
    write_json(event_path, events)
    history_path = RUN / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    history.append(dict(global_step=118784, run_interactions=36864,
        checkpoint=str(checkpoint), block_interactions=4096,
        training_fps=None, worker_stages_before_block=[0, 4, 5, 7],
        actual_stage_step_fractions={"0": .25, "4": .25, "5": .25, "7": .25},
        rollout_audit_status="serialization failed on +Inf diagnostic clearance; counts recovered from PPO step and fixed worker assignment",
        hard_profile_episode_counts="unavailable", checkpoint_recovery=True))
    write_json(history_path, history)
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
