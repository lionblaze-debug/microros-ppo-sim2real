"""Paired A/B continuation of the selected pure-PPO checkpoint for v2.3."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v19.env import STAGES
from algorithm_v19.evaluate import evaluate
from algorithm_v22.env import HARD_PROFILES
from algorithm_v23.env import CollisionCostEnv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v23"
SOURCE = ROOT / "outputs" / "algorithm_v22" / "best_model_step_00708608"
HARDWARE_LOCK = ROOT / "outputs" / "algorithm_v22" / "final_hardware_lock.json"
EXPECTED_HARDWARE_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
SOURCE_MODEL_SHA = "419d0598e4a27ade4d1e00f503bc749e16c7d144e31bbf56e3ad085fa6163493"
SOURCE_NORM_SHA = "441ba2c6f250f5abf8a3d499c67da46cbc0a4588f454f8fdb8ab4c50adc1130e"
SOURCE_OPT_SHA = "5cb05e883e9022e3bbec9c5439d90742e51c4a0b7ff779b811bc2524b05d9df3"
N_ENVS = 4
ROLLOUT_STEPS = 512
BLOCK_STEPS = 8192
DEV_SEED_BASE = 2_330_000
INITIAL_STAGES = [7, 7, 6, 7]
LAMBDA_INITIAL = 0.25
LAMBDA_ETA = 0.20
LAMBDA_MAX = 1.50
COLLISION_TARGET = 0.05
RECENT_L7_WINDOW = 64
MIN_L7_EPISODES_FOR_UPDATE = 32
MIN_NEW_L7_EPISODES_FOR_UPDATE = 8


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def same_state(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def optimizer_summary(model):
    opt = model.policy.optimizer
    state = opt.state_dict()
    steps = [float(v["step"].item()) for v in state["state"].values() if "step" in v]
    return dict(class_name=type(opt).__name__, state_entries=len(state["state"]),
                adam_step_min=min(steps) if steps else None,
                adam_step_max=max(steps) if steps else None,
                group_lrs=[float(group["lr"]) for group in state["param_groups"]])


def normalizer_summary(norm):
    return dict(count=float(norm.obs_rms.count), norm_obs=bool(norm.norm_obs),
                norm_reward=bool(norm.norm_reward), clip_obs=float(norm.clip_obs),
                obs_mean_sha256=hashlib.sha256(np.asarray(norm.obs_rms.mean).tobytes()).hexdigest(),
                obs_var_sha256=hashlib.sha256(np.asarray(norm.obs_rms.var).tobytes()).hexdigest(),
                ret_count=float(norm.ret_rms.count), ret_mean=float(norm.ret_rms.mean),
                ret_var=float(norm.ret_rms.var))


SENSOR_RISK_WEIGHT = 0.01


def env_factory(worker, stage, hard, initial_lambda, sensor_risk_weight=0.0):
    def build():
        return Monitor(CollisionCostEnv(worker_id=worker, fixed_stage=int(stage),
            hard_resampling=bool(hard), collision_lambda=float(initial_lambda),
            sensor_risk_weight=float(sensor_risk_weight)))
    return build


def make_vec(stages, seed, initial_lambda, sensor_risk_weight=0.0):
    env = SubprocVecEnv([env_factory(i, stage, i == 3, initial_lambda, sensor_risk_weight)
                         for i, stage in enumerate(stages)], start_method="spawn")
    env.seed(int(seed))
    return env


def rng_snapshot(model, norm):
    model_rng = getattr(model, "np_random", None)
    model_numpy = (copy.deepcopy(model_rng.bit_generator.state)
                   if model_rng is not None and getattr(model_rng, "bit_generator", None) is not None else None)
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        model_numpy=model_numpy, workers=norm.env_method("rng_snapshot"))


class CollisionAdaptiveCallback(BaseCallback):
    """Updates lambda only after a rollout, using completed training L7 episodes."""
    def __init__(self, variant, initial_lambda, restored=None):
        super().__init__()
        self.variant = variant
        self.lambda_value = float(initial_lambda)
        self.recent_l7 = deque((bool(x) for x in (restored or {}).get("recent_l7_collision", [])),
                               maxlen=RECENT_L7_WINDOW)
        self.new_l7_since_update = 0
        self.lambda_history = list((restored or {}).get("lambda_history", []))
        self.worker_steps = [0] * N_ENVS
        self.stage_steps = [dict() for _ in range(N_ENVS)]
        self.worker_episodes = [0] * N_ENVS
        self.worker_outcomes = [dict(capture=0, target_contact=0, red_collision=0,
                                      blue_collision=0, timeout=0, other=0) for _ in range(N_ENVS)]
        self.reward_sums, self.reward_count = {}, 0
        self.sensor_risk_sum = 0.0
        self.sensor_risk_unknown_steps = 0
        self.sensor_risk_steps = 0
        self.episode_rows = []
        self.action_sum = np.zeros(2, dtype=np.float64)
        self.action_sq_sum = np.zeros(2, dtype=np.float64)
        self.action_count = 0
        self.action_clip_count = 0
        self.applied_lambda = self.lambda_value

    def _on_rollout_start(self):
        self.applied_lambda = 0.0 if self.variant == "A_original" else self.lambda_value
        self.training_env.env_method("set_collision_lambda", self.applied_lambda)

    def _on_step(self):
        actions = np.asarray(self.locals.get("actions", np.zeros((N_ENVS, 2))), dtype=np.float64).reshape(-1, 2)
        self.action_sum += actions.sum(axis=0)
        self.action_sq_sum += np.square(actions).sum(axis=0)
        self.action_count += len(actions)
        self.action_clip_count += int(np.count_nonzero(np.any(np.abs(actions) > 1.0 + 1e-8, axis=1)))
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [False] * N_ENVS)
        for worker in range(N_ENVS):
            self.worker_steps[worker] += 1
            info = infos[worker] if worker < len(infos) else {}
            packet = info.get("sacurr_v22", {})
            stage = int(packet.get("active_stage", -1))
            row = self.stage_steps[worker]
            row[str(stage)] = row.get(str(stage), 0) + 1
            terms = info.get("reward_terms", {})
            for name, value in terms.items():
                self.reward_sums[name] = self.reward_sums.get(name, 0.0) + float(value)
            self.reward_count += 1
            v23 = info.get("sacurr_v23", {})
            if "sensor_risk_score" in v23:
                self.sensor_risk_sum += float(v23["sensor_risk_score"])
                self.sensor_risk_steps += 1
                diagnostic = v23.get("sensor_risk_diagnostics", {})
                if diagnostic and not diagnostic.get("scan_fresh", False):
                    self.sensor_risk_unknown_steps += 1
            if bool(dones[worker]):
                self.worker_episodes[worker] += 1
                outcome = str(info.get("outcome", "timeout") or "timeout")
                self.worker_outcomes[worker][outcome if outcome in self.worker_outcomes[worker] else "other"] += 1
                collision = outcome in ("red_collision", "target_contact")
                if stage == 7:
                    self.recent_l7.append(bool(collision))
                    self.new_l7_since_update += 1
                self.episode_rows.append(dict(worker=worker, stage=stage, outcome=outcome,
                    ppo_collision=bool(collision), collision_lambda=float(info.get("sacurr_v23", {}).get(
                    "collision_lambda", self.applied_lambda)), reward_terms=terms))
        return True

    def _on_rollout_end(self):
        if self.variant != "B_adaptive_collision":
            return
        if (len(self.recent_l7) < MIN_L7_EPISODES_FOR_UPDATE or
                self.new_l7_since_update < MIN_NEW_L7_EPISODES_FOR_UPDATE):
            return
        rate = float(np.mean(self.recent_l7))
        old = self.lambda_value
        self.lambda_value = float(np.clip(old + LAMBDA_ETA * (rate - COLLISION_TARGET), 0.0, LAMBDA_MAX))
        self.lambda_history.append(dict(global_step=int(self.num_timesteps),
            applied_rollout_lambda=float(self.applied_lambda), next_rollout_lambda=float(self.lambda_value),
            recent_l7_episodes=len(self.recent_l7), recent_l7_collision_rate=rate,
            newly_completed_l7_episodes=int(self.new_l7_since_update), target_rate=COLLISION_TARGET,
            eta=LAMBDA_ETA, lambda_max=LAMBDA_MAX))
        self.new_l7_since_update = 0

    def snapshot(self):
        n = max(1, self.action_count)
        mean = self.action_sum / n
        std = np.sqrt(np.maximum(self.action_sq_sum / n - mean * mean, 0.0))
        totals = {}
        for row in self.stage_steps:
            for stage, count in row.items():
                totals[stage] = totals.get(stage, 0) + count
        total = max(1, sum(totals.values()))
        return dict(worker_environment_steps=self.worker_steps,
            worker_stage_environment_steps=self.stage_steps, aggregate_stage_environment_steps=totals,
            aggregate_stage_step_fractions={k: v / total for k, v in totals.items()},
            worker_completed_episodes=self.worker_episodes, worker_episode_outcomes=self.worker_outcomes,
            l7_completed_episode_count=len(self.recent_l7), l7_recent_collision_rate=(
                float(np.mean(self.recent_l7)) if self.recent_l7 else None),
            l7_recent_collision_window=list(self.recent_l7), l7_new_episodes_since_lambda_update=self.new_l7_since_update,
            lambda_applied_this_rollout=float(self.applied_lambda), lambda_for_next_rollout=float(self.lambda_value),
            lambda_history=self.lambda_history, completed_episode_rows=self.episode_rows,
            raw_policy_action_count=self.action_count, raw_policy_action_clip_fraction=self.action_clip_count / n,
            raw_policy_action_mean=mean.tolist(), raw_policy_action_std=std.tolist(),
            reward_component_step_means={k: v / max(1, self.reward_count) for k, v in self.reward_sums.items()},
            reward_component_sums=self.reward_sums, reward_step_count=self.reward_count)


def save_checkpoint(model, norm, folder, metadata, audit, callback, stages, source_rng):
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in ("model.zip", "vecnormalize.pkl", "metadata.json")):
        raise FileExistsError(f"Refusing to overwrite existing checkpoint {folder}")
    model.save(folder / "model.zip")
    norm.save(folder / "vecnormalize.pkl")
    with (folder / "optimizer_state.pkl").open("wb") as stream:
        pickle.dump(model.policy.optimizer.state_dict(), stream, protocol=pickle.HIGHEST_PROTOCOL)
    with (folder / "rng_state.pkl").open("wb") as stream:
        pickle.dump(rng_snapshot(model, norm), stream, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(folder / "rollout_audit.json", audit)
    write_json(folder / "lambda_history.json", callback.lambda_history)
    state = dict(global_step=int(model.num_timesteps), run_interactions=int(metadata["run_interactions"]),
        worker_stages_next_reset=list(stages), lambda_value=float(callback.lambda_value),
        lambda_recent_l7_collision=list(callback.recent_l7), lambda_history=callback.lambda_history,
        source_rng_restored=bool(source_rng), exact_mujoco_state_restored=False,
        resume_note="PPO/optimizer/VecNormalize/RNG restored at rollout boundary; MuJoCo episode states reset")
    write_json(folder / "resume_state.json", state)
    metadata = dict(metadata, optimizer=optimizer_summary(model), normalizer=normalizer_summary(norm),
        file_sha256={path.name: sha(path) for path in folder.iterdir() if path.is_file()})
    write_json(folder / "metadata.json", metadata)
    return metadata


def restore_training(checkpoint, stages, seed, variant):
    raw = make_vec(stages, seed, 0.0 if variant == "A_original" else LAMBDA_INITIAL)
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), raw)
    norm.training, norm.norm_reward = False, True
    first_obs = norm.reset()
    model = PPO.load(str(checkpoint / "model.zip"), env=norm, device="cpu")
    optimizer_path = checkpoint / "optimizer_state.pkl"
    with optimizer_path.open("rb") as stream:
        optimizer_state = pickle.load(stream)
    exact = same_state(model.policy.optimizer.state_dict(), optimizer_state)
    if not exact:
        model.policy.optimizer.load_state_dict(optimizer_state)
        exact = same_state(model.policy.optimizer.state_dict(), optimizer_state)
    if not exact:
        norm.close()
        raise RuntimeError("Optimizer sidecar could not be restored exactly")
    rng_path = checkpoint / "rng_state.pkl"
    with rng_path.open("rb") as stream:
        rng = pickle.load(stream)
    # Restore worker RNGs at the boundary, set the v2.3 roles, then start fresh episodes
    # from the saved generator states. MuJoCo qpos/qvel/contact state is not serialized.
    for worker, packet in enumerate(rng.get("workers", [])[:N_ENVS]):
        norm.env_method("restore_rng_snapshot", packet, indices=worker)
        norm.env_method("set_fixed_stage", int(stages[worker]), indices=worker)
    norm.training = False
    obs = norm.reset()
    norm.training = True
    if rng.get("python") is not None: random.setstate(rng["python"])
    if rng.get("numpy") is not None: np.random.set_state(rng["numpy"])
    if rng.get("torch") is not None: torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None: torch.cuda.set_rng_state_all(rng["cuda"])
    if rng.get("model_numpy") is not None and getattr(model, "np_random", None) is not None:
        model.np_random.bit_generator.state = copy.deepcopy(rng["model_numpy"])
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    return model, norm, dict(optimizer_sidecar_exact=exact,
        source_global_step=int(model.num_timesteps), source_checkpoint=str(checkpoint),
        source_model_sha256=sha(checkpoint / "model.zip"), source_vecnormalize_sha256=sha(checkpoint / "vecnormalize.pkl"),
        source_optimizer_sha256=sha(optimizer_path), source_rng_workers_restored=len(rng.get("workers", [])),
        source_scheduler=(json.loads((checkpoint / "resume_state.json").read_text(encoding="utf-8"))
                          if (checkpoint / "resume_state.json").exists() else None),
        startup_obs_shape=list(np.asarray(obs).shape), initial_norm=normalizer_summary(norm),
        initial_training_reward_normalization=True, source_rng_restored=True)


def eval_checkpoint(model, norm, checkpoint_dir, global_step, episodes=16, seed_base=DEV_SEED_BASE):
    old_training, old_reward = norm.training, norm.norm_reward
    norm.training, norm.norm_reward = False, False
    seeds = [int(seed_base + global_step * 10 + i) for i in range(episodes)]
    try:
        result = evaluate(model, norm, seeds, 7, deterministic=True,
            output=checkpoint_dir / f"dev_l7_{episodes}.json")
    finally:
        norm.training, norm.norm_reward = old_training, old_reward
    return result["summary"]


def run_variant(variant, steps=65536, seed=2_330_001, resume=None):
    if variant not in ("A_original", "B_adaptive_collision"):
        raise ValueError(variant)
    if sha(HARDWARE_LOCK) != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("hardware lock SHA mismatch")
    for name, expected in (("model.zip", SOURCE_MODEL_SHA), ("vecnormalize.pkl", SOURCE_NORM_SHA),
                           ("optimizer_state.pkl", SOURCE_OPT_SHA)):
        actual = sha(SOURCE / name)
        if actual != expected:
            raise RuntimeError(f"selected source {name} SHA mismatch: {actual}")
    source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if source_meta.get("hardware_lock_sha256") != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("source checkpoint hardware SHA mismatch")
    run_dir = OUT / variant / f"seed_{seed}"
    if resume is None and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise
    initial_lambda = 0.0 if variant == "A_original" else LAMBDA_INITIAL
    checkpoint = Path(resume) if resume else SOURCE
    resume_state = (json.loads((checkpoint / "resume_state.json").read_text(encoding="utf-8"))
                    if resume and (checkpoint / "resume_state.json").exists() else {})
    stages = list(map(int, resume_state.get("worker_stages_next_reset", INITIAL_STAGES)))
    model, norm, restore = restore_training(checkpoint, stages, seed, variant)
    source_run_config = json.loads((ROOT/"outputs"/"algorithm_v22"/"sacurr_main"/"config.json").read_text(encoding="utf-8"))
    if resume:
        initial_lambda = 0.0 if variant == "A_original" else float(resume_state.get("lambda_value", initial_lambda))
        recent = resume_state.get("lambda_recent_l7_collision", [])
        history = resume_state.get("lambda_history", [])
        start_run_steps = int(resume_state.get("run_interactions", 0))
    else:
        recent, history = [], []
        start_run_steps = 0
        if int(model.num_timesteps) != 708608:
            norm.close(); raise RuntimeError(f"Source global step unexpected: {model.num_timesteps}")
    # Branch starts must share the saved 708,608-step state and exactly the same initial RMS.
    if not resume and model.num_timesteps != 708608:
        norm.close(); raise RuntimeError("branch source step mismatch")
    logger_dir = run_dir / "logs"
    model.set_logger(configure(str(logger_dir), ["csv"]))
    callback = CollisionAdaptiveCallback(variant, initial_lambda,
        restored=dict(recent_l7_collision=recent, lambda_history=history))
    source_rng = True
    baseline = dict(algorithm_version="algorithm_v23", variant=variant,
        method="Standard Full-Action PPO with reward-only adaptive collision-cost wrapper" if variant.startswith("B")
               else "Standard Full-Action PPO original reward",
        source_checkpoint=str(checkpoint), source_global_step=int(model.num_timesteps),
        source_restore=restore, source_rng_restored=source_rng, worker_roles={
            "0": "L7_normal", "1": "L7_normal", "2": "L6_transition_history", "3": "L7_hard_case"},
        worker_stages_initial=stages, worker_stage_change="only at environment reset boundary",
        hard_profiles=list(HARD_PROFILES), stage_sampling_semantics="fixed worker; measured environment-step fractions",
        observation_dim=40, action_dim=2, control_hz=20,
        reward_original=True, adaptive_penalty=(variant == "B_adaptive_collision"),
        adaptive_penalty_parameters=dict(initial_lambda=initial_lambda, eta=LAMBDA_ETA,
            target_collision_rate=COLLISION_TARGET, lambda_max=LAMBDA_MAX,
            recent_completed_l7_window=RECENT_L7_WINDOW,
            minimum_recent_l7_episodes=MIN_L7_EPISODES_FOR_UPDATE,
            minimum_new_l7_episodes_per_update=MIN_NEW_L7_EPISODES_FOR_UPDATE,
            update_formula="clip(lambda + eta * (training_L7_collision_rate - 0.05), 0, lambda_max)",
            applied_once_on_terminal_red_collision_or_target_contact=True),
        reward_normalization="Paired source VecNormalize stats; norm_reward remains enabled and updates identically by mechanism in both groups",
        lambda_fixed_within_each_ppo_rollout=True, actor_privileged_state=False,
        teacher_actions=False, safety_shield=False, blue_policy="environment dynamics only",
        ppo_hyperparameters_restored=source_run_config["ppo_hyperparameters"],
        architecture_restored=source_run_config["architecture"],
        hardware_lock_sha256=EXPECTED_HARDWARE_SHA, final_holdout_used=False,
        training_seed=int(seed), requested_additional_steps=int(steps), curriculum_stage_definitions=STAGES)
    write_json(run_dir / "run_config.json", baseline)
    original_global = int(model.num_timesteps)
    completed = 0
    wall_started = time.perf_counter()
    history_rows = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8")) \
        if (run_dir / "training_history.json").exists() else []
    try:
        while completed < steps:
            block = min(BLOCK_STEPS, steps - completed)
            if block % (ROLLOUT_STEPS * N_ENVS):
                raise ValueError("v2.3 training segments must align to 2,048-transition PPO rollout boundaries")
            callback_block = callback
            before = int(model.num_timesteps)
            started = time.perf_counter()
            model.learn(block, callback=callback_block, reset_num_timesteps=False)
            elapsed = time.perf_counter() - started
            if int(model.num_timesteps) != before + block:
                raise RuntimeError(f"expected {block} transitions, got {model.num_timesteps-before}")
            completed += block
            global_step = int(model.num_timesteps)
            checkpoint_dir = run_dir / "checkpoints" / f"step_{global_step:08d}"
            audit = callback.snapshot()
            evaluation = eval_checkpoint(model, norm, checkpoint_dir, global_step, episodes=16,
                seed_base=DEV_SEED_BASE + ((global_step - 708608) // BLOCK_STEPS) * 100)
            metrics = {k: float(v) for k, v in model.logger.name_to_value.items()
                       if k.startswith("train/") and isinstance(v, (float, int, np.floating)) and np.isfinite(v)}
            metadata = dict(algorithm_version="algorithm_v23", variant=variant,
                global_step=global_step, run_interactions=start_run_steps + completed,
                source_global_step=original_global, block_interactions=block,
                training_elapsed_s=elapsed, measured_training_fps=block / max(elapsed, 1e-9),
                worker_stages_before_block=stages, rollout_audit=audit, ppo_metrics=metrics,
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                lambda_final=float(callback.lambda_value), evaluation_l7_dev_16=evaluation,
                final_holdout_used=False, rng_restored=True, exact_mujoco_state_restored=False)
            save_checkpoint(model, norm, checkpoint_dir, metadata, audit, callback, stages, source_rng)
            history_rows.append(dict(global_step=global_step, added_steps=completed, training_fps=metadata[
                "measured_training_fps"], worker_stages=stages, audit=audit, ppo_metrics=metrics,
                evaluation_l7_dev_16=evaluation))
            write_json(run_dir / "training_history.json", history_rows)
            write_json(run_dir / "progress.json", dict(variant=variant, global_step=global_step,
                added_interactions=completed, requested_interactions=steps, last_checkpoint=str(checkpoint_dir),
                evaluation_l7_dev_16=evaluation, lambda_value=float(callback.lambda_value),
                final_holdout_used=False))
            print(json.dumps(dict(variant=variant, global_step=global_step, added_steps=completed,
                block_fps=round(metadata["measured_training_fps"], 2), lambda_value=round(callback.lambda_value, 5),
                actual_stage_step_fraction=audit["aggregate_stage_step_fractions"],
                l7_collision_recent=audit["l7_recent_collision_rate"],
                dev16={k: evaluation[k] for k in ("captures", "collisions", "timeouts", "stopped_fraction")}),
                ensure_ascii=False), flush=True)
        final_dir = run_dir / "checkpoints" / f"step_{int(model.num_timesteps):08d}"
        write_json(run_dir / "completed.json", dict(variant=variant,
            source_checkpoint=str(checkpoint), source_global_step=original_global,
            additional_interactions=completed, final_global_step=int(model.num_timesteps),
            final_checkpoint=str(final_dir), elapsed_wall_s=time.perf_counter() - wall_started,
            final_holdout_used=False, completed=True))
        if variant == "B_adaptive_collision":
            a_done = OUT / "A_original" / f"seed_{seed}" / "completed.json"
            if a_done.is_file() and (OUT / "pair_started.json").is_file():
                pair = json.loads((OUT / "pair_started.json").read_text(encoding="utf-8"))
                write_json(OUT / "pair_completed.json", dict(**pair, completed=True,
                    A_completed=True, B_completed=True,
                    A_summary=str(OUT/"A_original"/f"seed_{seed}"/"completed.json"),
                    B_summary=str(run_dir/"completed.json")))
    finally:
        norm.close()


def run_pair(steps=65536, seed=2_330_001):
    if (OUT / "pair_started.json").exists():
        raise FileExistsError("v2.3 paired run already initialized; inspect prior run before restart")
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = dict(source_checkpoint=str(SOURCE), source_model_sha256=sha(SOURCE/"model.zip"),
        source_vecnormalize_sha256=sha(SOURCE/"vecnormalize.pkl"), source_optimizer_sha256=sha(SOURCE/"optimizer_state.pkl"),
        hardware_lock_sha256=sha(HARDWARE_LOCK), variants=["A_original", "B_adaptive_collision"],
        paired_training_seed=int(seed), same_source_optimizer_norm_and_rng=True,
        shared_l7_development_seeds=True, steps_per_variant=int(steps), final_holdout_used=False)
    write_json(OUT / "pair_started.json", baseline)
    run_variant("A_original", steps=steps, seed=seed)
    run_variant("B_adaptive_collision", steps=steps, seed=seed)
    write_json(OUT / "pair_completed.json", dict(**baseline, completed=True,
        A_completed=(OUT/"A_original"/f"seed_{seed}"/"completed.json").is_file(),
        B_completed=(OUT/"B_adaptive_collision"/f"seed_{seed}"/"completed.json").is_file()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("A_original", "B_adaptive_collision"))
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=2_330_001)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.pair:
        if args.resume: parser.error("--resume is not allowed with --pair")
        run_pair(args.steps, args.seed)
    elif args.variant:
        run_variant(args.variant, args.steps, args.seed, args.resume)
    else:
        parser.error("choose --pair or --variant")

