"""Bounded L3 PPO-Lagrangian cost-critic pilot from the locked PPO source.

This is still an on-policy Full-Action PPO actor.  The additional critic only
estimates terminal red-robot collision cost; it is not an action shield or a
hard safety guarantee.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from project_autonomy import train_stage as ts
from project_autonomy.lagrangian_ppo import (
    CostCriticActorCriticPolicy,
    CostRolloutBuffer,
    LagrangianPPO,
    transfer_standard_weights_and_optimizer,
)


ROOT = ts.ROOT
STATE_PATH = ROOT / "PROJECT_STATE.json"
LOCK_PATH = ROOT / "outputs/project_autonomy/L3_DEVELOPMENT_BEST_LOCK.json"
SOURCE = ROOT / "outputs/project_autonomy/training/L3/L3_A_standard_continue32k_from253952/checkpoints/step_000262144"
OUT = ROOT / "outputs/project_autonomy/training/L3"
PASSED = [0, 1, 2]
SEED = 2_433_001
BLOCK = ts.BLOCK
TOTAL = 16_384


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def restore_global_rng(packet: dict, model) -> None:
    if packet.get("python") is not None:
        random.setstate(packet["python"])
    if packet.get("numpy") is not None:
        np.random.set_state(packet["numpy"])
    if packet.get("torch") is not None:
        torch.set_rng_state(packet["torch"])
    if torch.cuda.is_available() and packet.get("cuda") is not None:
        torch.cuda.set_rng_state_all(packet["cuda"])
    if packet.get("model_numpy") is not None and getattr(model, "np_random", None) is not None:
        model.np_random.bit_generator.state = copy.deepcopy(packet["model_numpy"])


def make_candidate(source_model, norm, lambda_value=1.0):
    candidate = LagrangianPPO(
        policy=CostCriticActorCriticPolicy,
        env=norm,
        learning_rate=source_model.learning_rate,
        n_steps=source_model.n_steps,
        batch_size=source_model.batch_size,
        n_epochs=source_model.n_epochs,
        gamma=source_model.gamma,
        gae_lambda=source_model.gae_lambda,
        clip_range=float(source_model.clip_range(1.0)),
        clip_range_vf=(None if source_model.clip_range_vf is None else float(source_model.clip_range_vf(1.0))),
        normalize_advantage=source_model.normalize_advantage,
        ent_coef=source_model.ent_coef,
        vf_coef=source_model.vf_coef,
        max_grad_norm=source_model.max_grad_norm,
        use_sde=source_model.use_sde,
        sde_sample_freq=source_model.sde_sample_freq,
        rollout_buffer_kwargs=copy.deepcopy(source_model.rollout_buffer_kwargs),
        target_kl=source_model.target_kl,
        stats_window_size=int(getattr(source_model, "_stats_window_size", 100)),
        policy_kwargs=copy.deepcopy(source_model.policy_kwargs),
        verbose=0,
        seed=SEED,
        device="cpu",
        cost_lambda=lambda_value,
        cost_target_rate=0.05,
        cost_eta=1.0,
        cost_lambda_max=5.0,
        cost_value_coef=0.5,
        cost_window_min_episodes=16,
    )
    candidate.num_timesteps = int(source_model.num_timesteps)
    candidate._total_timesteps = int(getattr(source_model, "_total_timesteps", source_model.num_timesteps))
    candidate._current_progress_remaining = float(getattr(source_model, "_current_progress_remaining", 1.0))
    candidate._n_updates = int(getattr(source_model, "_n_updates", 0))
    candidate._episode_num = int(getattr(source_model, "_episode_num", 0))
    candidate._last_obs = np.array(source_model._last_obs, copy=True)
    candidate._last_episode_starts = np.array(source_model._last_episode_starts, copy=True)
    candidate._last_original_obs = np.array(source_model._last_original_obs, copy=True)
    for name in ("ep_info_buffer", "ep_success_buffer"):
        if hasattr(source_model, name):
            setattr(candidate, name, copy.deepcopy(getattr(source_model, name)))
    transfer = transfer_standard_weights_and_optimizer(source_model, candidate)
    return candidate, transfer


def buffer_math_preflight() -> dict:
    obs_space = spaces.Box(-np.inf, np.inf, shape=(40,), dtype=np.float32)
    act_space = spaces.Box(-1., 1., shape=(2,), dtype=np.float32)
    buf = CostRolloutBuffer(3, obs_space, act_space, device="cpu", gamma=0.99, gae_lambda=0.95, n_envs=1)
    for t in range(3):
        buf.add(
            np.full((1, 40), t, dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            np.array([t == 0], dtype=bool),
            torch.zeros(1),
            torch.zeros(1),
            costs=np.array([t == 2], dtype=np.float32),
            cost_values=torch.zeros((1, 1)),
        )
    buf.compute_returns_and_advantage(torch.zeros(1), np.array([True]), torch.zeros((1, 1)))
    returns = buf.cost_returns[:, 0].astype(float).tolist()
    expected = [0.99**2 * 0.95**2, 0.99 * 0.95, 1.0]
    if not np.allclose(returns, expected, atol=1e-6):
        raise AssertionError(f"cost GAE mismatch: got {returns}, expected {expected}")
    return {"terminal_cost_gae": returns, "expected": expected, "pass": True}


def buffer_reuse_preflight() -> dict:
    obs_space = spaces.Box(-np.inf, np.inf, shape=(40,), dtype=np.float32)
    act_space = spaces.Box(-1., 1., shape=(2,), dtype=np.float32)
    buf = CostRolloutBuffer(2, obs_space, act_space, device="cpu", gamma=0.99, gae_lambda=0.95, n_envs=4)
    for t in range(2):
        buf.add(np.zeros((4, 40), np.float32), np.zeros((4, 2), np.float32),
                np.zeros(4, np.float32), np.full(4, t == 0, bool), torch.zeros(4), torch.zeros(4),
                costs=np.zeros(4, np.float32), cost_values=torch.zeros((4, 1)))
    buf.compute_returns_and_advantage(torch.zeros(4), np.zeros(4, bool), torch.zeros((4, 1)))
    list(buf.get(4))
    buf.reset()
    expected_shape = (2, 4)
    for name in ("costs", "cost_values", "cost_advantages", "cost_returns"):
        if getattr(buf, name).shape != expected_shape:
            raise AssertionError(f"{name} was not reshaped at rollout reset")
    buf.add(np.zeros((4, 40), np.float32), np.zeros((4, 2), np.float32),
            np.zeros(4, np.float32), np.ones(4, bool), torch.zeros(4), torch.zeros(4),
            costs=np.zeros(4, np.float32), cost_values=torch.zeros((4, 1)))
    return {"first_rollout_collected": True, "second_rollout_add_pass": True,
            "buffer_shape_after_reset": list(buf.cost_values.shape), "pass": True}


def verify_lock() -> dict:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if state.get("hardware_lock_sha256") != ts.LOCK_SHA or lock.get("hardware_lock_sha256") != ts.LOCK_SHA:
        raise RuntimeError("hardware lock mismatch")
    if state.get("current_stage") != 3 or state.get("passed_stages") != PASSED:
        raise RuntimeError("project stage state changed; refusing L3 pilot")
    if state.get("final_holdout") != "SEALED_UNUSED":
        raise RuntimeError("final holdout is not sealed")
    expected = lock.get("checkpoint")
    if Path(expected).resolve() != SOURCE.resolve():
        raise RuntimeError("L3 source is not the locked candidate")
    meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != ts.LOCK_SHA or meta.get("obs_dim") != 40 or meta.get("action_dim") != 2:
        raise RuntimeError("source checkpoint interface or hardware lock mismatch")
    for filename, hash_key in (("model.zip", "model_sha256"), ("vecnormalize.pkl", "vecnormalize_sha256"),
                               ("optimizer_state.pkl", "optimizer_sha256"), ("rng_state.pkl", "rng_sha256")):
        if sha(SOURCE / filename) != lock[hash_key]:
            raise RuntimeError(f"source lock mismatch for {filename}")
    return {"state": state, "lock": lock, "source_meta": meta}


def preflight() -> dict:
    locked = verify_lock()
    run_dir = OUT / "L3_lagrangian_preflight_do_not_use_as_candidate"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    source_model = norm = None
    try:
        source_model, norm, source_info = ts.restore(
            SOURCE, 3, PASSED, SEED, run_dir, resume_state=None,
            hard_worker=-1, current_workers=2,
            action_distribution="unbounded_diagonal_gaussian_with_env_clipping")
        obs = np.asarray(source_model._last_obs)
        if obs.shape != (4, 40):
            raise AssertionError(f"expected (4,40) normalized observation, got {obs.shape}")
        actual = norm.env_method("_v22_telemetry", include_spawn=False)
        stages = [int(x["active_stage"]) for x in actual]
        if stages != [3, 3, 2, 0]:
            raise AssertionError(f"worker stages did not restore: {stages}")
        source_action, _ = source_model.predict(obs, deterministic=True)
        candidate, transfer = make_candidate(source_model, norm)
        if candidate.n_envs != norm.num_envs or candidate.rollout_buffer.n_envs != norm.num_envs:
            raise AssertionError({"model_n_envs": candidate.n_envs,
                                  "buffer_n_envs": candidate.rollout_buffer.n_envs,
                                  "vec_envs": norm.num_envs,
                                  "buffer_shape": list(candidate.rollout_buffer.cost_values.shape)})
        candidate_action, _ = candidate.predict(obs, deterministic=True)
        if not np.array_equal(source_action, candidate_action):
            if not np.allclose(source_action, candidate_action, atol=1e-7, rtol=0):
                raise AssertionError("actor outputs changed during cost-critic initialization")
        opt_source = source_model.policy.optimizer.state_dict()
        opt_candidate = candidate.policy.optimizer.state_dict()
        for source_id, target_id in zip(opt_source["param_groups"][0]["params"],
                                        opt_candidate["param_groups"][0]["params"]):
            a, b = opt_source["state"].get(source_id, {}), opt_candidate["state"].get(target_id, {})
            for key in a:
                if isinstance(a[key], torch.Tensor) and not torch.equal(a[key].cpu(), b[key].cpu()):
                    raise AssertionError("PPO Adam moments did not transfer exactly")
        if tuple(candidate.observation_space.shape) != (40,) or tuple(candidate.action_space.shape) != (2,):
            raise AssertionError("candidate is not 40D/2D")
        if candidate.cost_lambda != 1.0 or candidate.cost_window_min_episodes != 16:
            raise AssertionError("Lagrange update configuration mismatch")
        buffer_check = buffer_math_preflight()
        buffer_reuse_check = buffer_reuse_preflight()
        with tempfile.TemporaryDirectory(prefix="ppo_lagrangian_preflight_") as tmp:
            path = Path(tmp) / "candidate.zip"
            candidate.save(path)
            loaded = LagrangianPPO.load(path, env=None, device="cpu")
            if type(loaded.policy).__name__ != "CostCriticActorCriticPolicy":
                raise AssertionError("cost-critic policy failed archive round trip")
            if loaded.cost_lambda != candidate.cost_lambda or len(loaded.policy.optimizer.param_groups) != 2:
                raise AssertionError("Lagrangian model state failed archive round trip")
            archive_check = {"pass": True, "cost_lambda": loaded.cost_lambda,
                             "optimizer_groups": len(loaded.policy.optimizer.param_groups),
                             "policy_class": type(loaded.policy).__name__}
        result = {
            "preflight_pass": True,
            "source": str(SOURCE),
            "source_model_sha256": locked["lock"]["model_sha256"],
            "source_vecnormalize_sha256": locked["lock"]["vecnormalize_sha256"],
            "hardware_lock_sha256": ts.LOCK_SHA,
            "observation_shape": list(obs.shape), "action_shape": [2],
            "model_n_envs": int(candidate.n_envs),
            "buffer_n_envs": int(candidate.rollout_buffer.n_envs),
            "buffer_shape": list(candidate.rollout_buffer.cost_values.shape),
            "restored_worker_stages": stages,
            "actor_deterministic_action_max_abs_delta": float(np.max(np.abs(source_action - candidate_action))),
            "transfer": transfer, "buffer_math": buffer_check,
            "buffer_reuse": buffer_reuse_check, "archive_round_trip": archive_check,
            "cost_events": {"red_collision": 1, "target_contact": 1, "timeout": 0, "blue_collision": 0},
            "collision_definition": ["red_collision", "target_contact"],
            "lambda_update": {"initial": 1.0, "target_collision_rate": 0.05, "eta": 1.0,
                              "max": 5.0, "minimum_recent_L3_episodes": 16},
            "limitation": "software preflight only; no MuJoCo transition or real robot movement",
            "source_info": source_info,
            "final_holdout_used": False,
        }
        write(ROOT / "outputs/project_autonomy/L3_LAGRANGIAN_PREFLIGHT.json", result)
        return result
    finally:
        if norm is not None:
            norm.close()
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state["training"]["active"] = False
        state["training"]["next_action"] = "run bounded 16,384-transition L3 PPO-Lagrangian pilot after preflight"
        write(STATE_PATH, state)


def save_checkpoint(model, norm, run_dir, stages, block_index, interactions, source_info,
                    lambda_updates, telemetry, evaluations):
    global_step = int(model.num_timesteps)
    dest = run_dir / "checkpoints" / f"step_{global_step:09d}"
    dest.mkdir(parents=True, exist_ok=False)
    model.save(dest / "model.zip")
    norm.save(dest / "vecnormalize.pkl")
    with (dest / "optimizer_state.pkl").open("wb") as f:
        pickle.dump(model.policy.optimizer.state_dict(), f, pickle.HIGHEST_PROTOCOL)
    with (dest / "rng_state.pkl").open("wb") as f:
        pickle.dump(ts.rng_snapshot(model, norm), f, pickle.HIGHEST_PROTOCOL)
    write(dest / "rollout_audit.json", telemetry)
    write(dest / "lagrange_state.json", {
        "cost_lambda": float(model.cost_lambda),
        "cost_recent_l3_outcomes": list(model.cost_recent_l3_outcomes),
        "lambda_updates": lambda_updates,
        "target_collision_rate": model.cost_target_rate,
        "eta": model.cost_eta,
        "lambda_max": model.cost_lambda_max,
        "minimum_recent_episodes": model.cost_window_min_episodes,
    })
    resume = {
        "global_step": global_step, "stage": 3, "passed_stages": PASSED,
        "additional_interactions": interactions, "training_seed": SEED,
        "next_worker_stages": ts.stage_map(3, PASSED, block_index, 2),
        "block_index": block_index, "current_workers": 2,
        "lagrangian_cost_critic": True, "cost_lambda": model.cost_lambda,
        "mujoco_state_restored": False, "reset_boundary_resume": True,
        "final_holdout_used": False,
    }
    write(dest / "resume_state.json", resume)
    meta = {
        "algorithm": "PPO-Lagrangian with separate terminal red-collision cost critic",
        "source_checkpoint": str(SOURCE), "source_model_sha256": source_info["source_model_sha256"],
        "hardware_lock_sha256": ts.LOCK_SHA, "observation_dim": 40, "action_dim": 2,
        "control_hz": 20, "stage": 3, "passed_stages": PASSED,
        "global_step": global_step, "additional_interactions": interactions,
        "worker_stages": list(stages), "worker_step_allocation": telemetry["aggregate_stage_environment_steps"],
        "base_reward_unchanged": True, "capture_and_collision_rules_unchanged": True,
        "safety_shield": False, "bc_used": False, "teacher_used": False,
        "actor_privileged_state": False, "final_holdout_used": False,
        "cost_definition": "terminal 1 for red_collision or target_contact, only when active_stage is L3",
        "cost_lambda": float(model.cost_lambda), "cost_updates": lambda_updates,
        "evaluations": evaluations,
    }
    meta["file_sha256"] = {p.name: sha(p) for p in dest.iterdir() if p.is_file()}
    write(dest / "metadata.json", meta)
    return dest, meta


def train(run_id: str) -> dict:
    locked = verify_lock()
    run_dir = OUT / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise
    state = locked["state"]
    state["current_status"] = "L3 PPO-Lagrangian bounded pilot running"
    state["training"].update(active=True, current_seed=SEED, current_checkpoint=str(SOURCE),
                             next_action="finish 16,384-transition L3 cost-critic comparison")
    write(STATE_PATH, state)
    norm = model = None
    start_global = None
    completed = 0
    lambda_updates = []
    history = []
    try:
        source_model, norm, source_info = ts.restore(
            SOURCE, 3, PASSED, SEED, run_dir, resume_state=None,
            hard_worker=-1, current_workers=2,
            action_distribution="unbounded_diagonal_gaussian_with_env_clipping")
        model, transfer = make_candidate(source_model, norm)
        checkpoint = Path(SOURCE)
        with (checkpoint / "rng_state.pkl").open("rb") as f:
            source_rng = pickle.load(f)
        restore_global_rng(source_rng, model)
        if not np.array_equal(source_model._last_obs, model._last_obs):
            raise RuntimeError("initial normalized rollout observation differs after transfer")
        model.set_logger(configure(str(run_dir / "logs"), ["csv"]))
        start_global = int(model.num_timesteps)
        cfg = {
            "algorithm": "PPO-Lagrangian; Full-Action PPO actor",
            "source_checkpoint": str(SOURCE), "source_lock_sha256": locked["lock"]["model_sha256"],
            "training_seed": SEED, "additional_interactions_requested": TOTAL,
            "hardware_lock_sha256": ts.LOCK_SHA, "observation_dim": 40, "action_dim": 2,
            "control_hz": 20, "original_reward": True,
            "worker_assignment_by_block": [[3, 3, 2, 0], [3, 3, 2, 1]],
            "action_mapping": "unchanged PPO Gaussian sample clipped by the same Box interface",
            "lambda": {"initial": model.cost_lambda, "target_collision_rate": model.cost_target_rate,
                       "eta": model.cost_eta, "max": model.cost_lambda_max,
                       "update_after_minimum_recent_L3_episodes": model.cost_window_min_episodes,
                       "fixed_inside_8192_transition_training_block": True},
            "policy_and_optimizer_transfer": transfer,
            "mujoco_resume": "RNG restored; simulator reset at rollout boundary",
            "evaluation": "deterministic, 16 development episodes per stage at each 8192 transitions",
            "final_holdout_used": False,
        }
        write(run_dir / "run_config.json", cfg)
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state["training"].update(active=True, current_checkpoint=str(SOURCE))
        write(STATE_PATH, state)
        for block in range(TOTAL // BLOCK):
            worker_stages = ts.stage_map(3, PASSED, block, current_workers=2)
            for i, s in enumerate(worker_stages):
                norm.env_method("set_fixed_stage", int(s), indices=i)
            before = int(model.num_timesteps)
            t0 = time.perf_counter()
            telemetry = ts.Telemetry(worker_stages)
            model.learn(BLOCK, callback=telemetry, reset_num_timesteps=False)
            train_seconds = time.perf_counter() - t0
            if int(model.num_timesteps) != before + BLOCK:
                raise RuntimeError("PPO interaction accounting mismatch")
            completed += BLOCK
            lambda_row = model.update_lagrange()
            lambda_row.update(global_step=int(model.num_timesteps),
                              rollout_l3_completed_episodes=sum(1 for r in telemetry.completed if int(r["active_stage"]) == 3))
            lambda_updates.append(lambda_row)
            audit = telemetry.snapshot()
            global_step = int(model.num_timesteps)
            dest, meta = save_checkpoint(model, norm, run_dir, worker_stages, block + 1,
                                         completed, source_info, lambda_updates, audit, {})
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            state["training"].update(
                active=True, current_checkpoint=str(dest),
                additional_interactions_under_project_autonomy=int(state["training"].get("additional_interactions_under_project_autonomy", 0)) + BLOCK,
                next_action="evaluate this checkpoint on L0-L3 development seeds")
            state["latest_training_run"] = {"stage": 3, "run_id": run_id, "path": str(run_dir),
                                            "global_step": global_step, "additional_interactions": completed,
                                            "worker_stages": worker_stages, "evaluation_status": "pending"}
            write(STATE_PATH, state)
            eval_start = time.perf_counter()
            evaluations = {}
            for s in (0, 1, 2, 3):
                summary, path = ts.evaluate_course(model, norm, s, global_step, run_dir)
                evaluations[str(s)] = {"summary": summary, "path": path}
            eval_seconds = time.perf_counter() - eval_start
            meta["evaluations"] = evaluations
            meta["evaluation_completed"] = True
            write(dest / "metadata.json", meta)
            row = {
                "global_step": global_step, "additional_interactions": completed,
                "worker_stages": worker_stages,
                "actual_stage_steps": audit["aggregate_stage_environment_steps"],
                "training_seconds": train_seconds, "training_fps": BLOCK / max(train_seconds, 1e-6),
                "evaluation_seconds": eval_seconds, "evaluations": evaluations,
                "lambda_update": lambda_row, "lambda_after": model.cost_lambda,
                "checkpoint": str(dest), "ppo_metrics": meta.get("ppo_metrics", {}),
                "final_holdout_used": False,
            }
            history.append(row)
            write(run_dir / "training_history.json", history)
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            state["training"].update(active=True, current_checkpoint=str(dest),
                                     next_action="continue bounded L3 PPO-Lagrangian pilot")
            state["latest_training_run"] = {"stage": 3, "run_id": run_id, "path": str(run_dir),
                                            "global_step": global_step, "additional_interactions": completed,
                                            "worker_stages": worker_stages, "evaluation_status": "complete"}
            write(STATE_PATH, state)
            print(json.dumps({"block": block + 1, "global_step": global_step,
                              "additional": completed, "train_s": round(train_seconds, 1),
                              "eval_s": round(eval_seconds, 1), "lambda": model.cost_lambda,
                              "worker_stages": worker_stages,
                              "results": {k: {q: v["summary"].get(q) for q in
                                               ("captures", "collisions", "timeouts", "capture_rate", "collision_rate")}
                                          for k, v in evaluations.items()},
                              "checkpoint": str(dest)}, ensure_ascii=False), flush=True)
        result = {"run_id": run_id, "completed_interactions": completed,
                  "source_global_step": start_global, "final_global_step": int(model.num_timesteps),
                  "final_checkpoint": str(dest), "lambda_history": lambda_updates,
                  "training_seconds": sum(r["training_seconds"] for r in history),
                  "evaluation_seconds": sum(r["evaluation_seconds"] for r in history),
                  "final_holdout_used": False, "status": "completed"}
        write(run_dir / "completed.json", result)
        return result
    except Exception as exc:
        unsaved = max(0, int(model.num_timesteps) - (int(start_global) + completed)) if model is not None and start_global is not None else 0
        recovery_path = None
        if model is not None and norm is not None:
            recovery = run_dir / "interrupted_checkpoints" / f"step_{int(model.num_timesteps):09d}"
            recovery.mkdir(parents=True, exist_ok=False)
            model.save(recovery / "model.zip")
            norm.save(recovery / "vecnormalize.pkl")
            with (recovery / "optimizer_state.pkl").open("wb") as f:
                pickle.dump(model.policy.optimizer.state_dict(), f, pickle.HIGHEST_PROTOCOL)
            with (recovery / "rng_state.pkl").open("wb") as f:
                pickle.dump(ts.rng_snapshot(model, norm), f, pickle.HIGHEST_PROTOCOL)
            write(recovery / "lagrange_state.json", {
                "cost_lambda": model.cost_lambda,
                "cost_recent_l3_outcomes": model.cost_recent_l3_outcomes,
                "lambda_updates": lambda_updates,
            })
            write(recovery / "recovery_note.json", {
                "global_step": int(model.num_timesteps),
                "complete_ppo_updates_in_model": int(model._n_updates),
                "partial_rollout_discarded": True,
                "mujoco_state_restored": False,
                "resume_requires_environment_reset": True,
                "unsaved_interactions_before_exception": unsaved,
                "final_holdout_used": False,
            })
            recovery_path = str(recovery)
        failure = {"run_id": run_id, "source_checkpoint": str(SOURCE),
                   "checkpoint": str(dest) if "dest" in locals() and Path(dest).exists() else None,
                   "interrupted_recovery_checkpoint": recovery_path,
                   "completed_interactions_saved": completed, "unsaved_interactions": unsaved,
                   "error_type": type(exc).__name__, "error": str(exc), "final_holdout_used": False}
        write(run_dir / "failed_attempt.json", failure)
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state["training"]["additional_interactions_under_project_autonomy"] = int(
            state["training"].get("additional_interactions_under_project_autonomy", 0)) + unsaved
        state["training"].update(active=False,
            current_checkpoint=(recovery_path or str(SOURCE)),
            next_action=f"diagnose failed pilot {run_id}; preserved emergency recovery checkpoint")
        state["current_status"] = f"L3 PPO-Lagrangian pilot interrupted: {type(exc).__name__}"
        write(STATE_PATH, state)
        raise
    finally:
        if norm is not None:
            norm.close()
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state["training"]["active"] = False
        write(STATE_PATH, state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--run-id", default="L3_lagrangian_costcritic_from262144_16k")
    args = parser.parse_args()
    if args.preflight_only:
        print(json.dumps(preflight(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(train(args.run_id), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
