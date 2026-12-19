"""Complete metadata for a crash-interrupted checkpoint after validating its payloads.

The recovery operation only adds absent sidecar files. It never rewrites the
already-saved model, optimizer, VecNormalize, or RNG payloads.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from project_autonomy.train_stage import ROOT, LOCK_SHA, make_env, optimizer_state_equal, sha, write


RUN = ROOT / "outputs/project_autonomy/training/L2/L2_seed2433001_from_v21C"
CHECKPOINT = RUN / "checkpoints/step_000090112"
GLOBAL_STEP = 90_112
STAGE = 2
PASSED = [0, 1]
WORKERS = [2, 2, 1, 0]
SEED = 2_433_001
BRANCH_INTERACTIONS = 8_192


def main() -> None:
    required = ["model.zip", "vecnormalize.pkl", "optimizer_state.pkl", "rng_state.pkl"]
    missing = [name for name in required if not (CHECKPOINT / name).is_file()]
    if missing:
        raise RuntimeError(f"checkpoint payload is incomplete: {missing}")
    if any((CHECKPOINT / name).exists() for name in ("metadata.json", "resume_state.json")):
        raise FileExistsError("refusing to rewrite an existing checkpoint manifest")

    lock = hashlib.sha256((ROOT / "outputs/hardware_v11/final_hardware_lock.json").read_bytes()).hexdigest()
    if lock != LOCK_SHA:
        raise RuntimeError(f"hardware lock mismatch: {lock}")

    model = PPO.load(str(CHECKPOINT / "model.zip"), device="cpu")
    if int(model.num_timesteps) != GLOBAL_STEP:
        raise RuntimeError(f"unexpected global step {model.num_timesteps}")
    if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
        raise RuntimeError("checkpoint does not match the locked 40D/2D policy interface")
    with (CHECKPOINT / "optimizer_state.pkl").open("rb") as f:
        opt = pickle.load(f)
    if not optimizer_state_equal(model.policy.optimizer.state_dict(), opt):
        raise RuntimeError("optimizer sidecar differs from the optimizer embedded in the PPO archive")
    with (CHECKPOINT / "rng_state.pkl").open("rb") as f:
        rng = pickle.load(f)
    if len(rng.get("workers", [])) != 4:
        raise RuntimeError("RNG sidecar does not contain four worker states")

    raw = make_env(WORKERS, SEED, -1)
    try:
        norm = VecNormalize.load(str(CHECKPOINT / "vecnormalize.pkl"), raw)
        if tuple(norm.observation_space.shape) != (40,) or tuple(norm.action_space.shape) != (2,):
            raise RuntimeError("paired VecNormalize has an unexpected interface")
        norm.close()
    finally:
        try:
            raw.close()
        except Exception:
            pass

    config = json.loads((RUN / "run_config.json").read_text(encoding="utf-8"))
    evaluations = {}
    for stage in [*PASSED, STAGE]:
        path = RUN / "evaluations" / f"L{stage}_step{GLOBAL_STEP:09d}_n16.json"
        if path.is_file():
            packet = json.loads(path.read_text(encoding="utf-8"))
            evaluations[str(stage)] = {"summary": packet["summary"], "path": str(path)}

    files = {p.name: sha(p) for p in CHECKPOINT.iterdir() if p.is_file()}
    meta = dict(
        algorithm_version="project_autonomy",
        hardware_lock_sha256=LOCK_SHA,
        obs_dim=40,
        action_dim=2,
        control_hz=20,
        stage=STAGE,
        passed_stages=PASSED,
        worker_stages=WORKERS,
        global_step=GLOBAL_STEP,
        additional_interactions=BRANCH_INTERACTIONS,
        source_info=config["source_info"],
        optimizer_restored_exact=True,
        vecnormalize_saved=True,
        checkpoint_recovered_from_partial_save=True,
        recovery_note="Payloads were saved at the rollout boundary; the prior process failed before telemetry snapshot and manifest creation. Existing binary payloads were not modified.",
        rollout_audit_path="rollout_audit.json",
        rollout_audit_status="UNAVAILABLE_AT_ORIGINAL_SAVE_FAILURE",
        evaluations=evaluations,
        evaluation_completed=bool(evaluations),
        training_seed=SEED,
        safety_shield=False,
        bc_used=False,
        teacher_used=False,
        actor_privileged_state=False,
        final_holdout_used=False,
        ppo_hyperparameters=dict(
            learning_rate=float(model.learning_rate),
            gamma=float(model.gamma),
            gae_lambda=float(model.gae_lambda),
            clip_range=float(model.clip_range(1.0)),
            n_steps=int(model.n_steps),
            batch_size=int(model.batch_size),
            n_epochs=int(model.n_epochs),
            ent_coef=float(model.ent_coef),
            vf_coef=float(model.vf_coef),
            max_grad_norm=float(model.max_grad_norm),
        ),
        file_sha256=files,
    )
    resume = dict(
        global_step=GLOBAL_STEP,
        stage=STAGE,
        passed_stages=PASSED,
        next_worker_stages=WORKERS,
        block_index=1,
        additional_interactions=BRANCH_INTERACTIONS,
        training_seed=SEED,
        exact_mujoco_state_restored=False,
        reset_boundary_resume=True,
        checkpoint_reconstructed=True,
    )
    audit = dict(
        status="UNAVAILABLE_AT_ORIGINAL_SAVE_FAILURE",
        explanation="The previous implementation wrote model, VecNormalize, optimizer and RNG files, then raised while calling snapshot() on a dict before writing telemetry. Per-worker rollout telemetry cannot be reconstructed from the PPO CSV log.",
        training_log=str(RUN / "logs/progress.csv"),
        source_training_run=str(RUN),
        global_step=GLOBAL_STEP,
        worker_stages=WORKERS,
    )

    # Every operation below creates a previously absent sidecar only.
    write(CHECKPOINT / "resume_state.json", resume)
    write(CHECKPOINT / "rollout_audit.json", audit)
    write(CHECKPOINT / "metadata.json", meta)
    print(json.dumps({"recovered": str(CHECKPOINT), "global_step": GLOBAL_STEP,
                      "existing_payloads_unchanged": True, "optimizer_verified": True,
                      "vecnormalize_verified": True, "rollout_audit": audit["status"],
                      "evaluations": {k: v["summary"].get("captures") for k, v in evaluations.items()}}, indent=2))


if __name__ == "__main__":
    main()
