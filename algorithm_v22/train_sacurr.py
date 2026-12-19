"""SACurr-PPO: fixed-worker step balancing, reset-only curriculum updates and hard-case sampling."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import random
import time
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
from algorithm_v21.branch_train import optimizer_summary, normalization_snapshot
from algorithm_v22.env import HARD_PROFILES, SACurrPPOEnv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v22"
RUN = OUT / "sacurr_main"
SOURCE = ROOT / "outputs" / "algorithm_v21" / "branches" / "C_25_75_1x3" / "step_0081920"
HARDWARE_LOCK = OUT / "final_hardware_lock.json"
EXPECTED_HARDWARE_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
N_ENVS = 4
BLOCK_STEPS = 4096
EVAL_INTERVAL = 16384
INITIAL_WORKER_STAGES = [0, 2, 3, 7]
SCREEN_N = 16
SCREEN_SEED_BASE = 2_220_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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


def env_factory(worker, stage, hard):
    def build():
        return Monitor(SACurrPPOEnv(worker_id=worker, fixed_stage=int(stage),
                                    hard_resampling=bool(hard)))
    return build


def make_vec(stages, seed):
    raw = SubprocVecEnv([env_factory(i, stage, i == 3) for i, stage in enumerate(stages)],
                        start_method="spawn")
    raw.seed(int(seed))
    return raw


def rng_snapshot(model, norm):
    model_rng = getattr(model, "np_random", None)
    model_numpy = (copy.deepcopy(model_rng.bit_generator.state)
                   if model_rng is not None and getattr(model_rng, "bit_generator", None) is not None else None)
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                model_numpy=model_numpy, workers=norm.env_method("rng_snapshot"))


class RolloutAudit(BaseCallback):
    def __init__(self):
        super().__init__()
        self.worker_steps = [0] * N_ENVS
        self.stage_steps = [dict() for _ in range(N_ENVS)]
        self.episodes = [0] * N_ENVS
        self.outcomes = [dict(capture=0, target_contact=0, other_collision=0, timeout=0, other=0)
                         for _ in range(N_ENVS)]
        self.profile_episodes = [dict() for _ in range(N_ENVS)]
        self.profile_satisfied = [dict() for _ in range(N_ENVS)]
        self.profile_steps = [dict() for _ in range(N_ENVS)]
        self.spawn_records = [[] for _ in range(N_ENVS)]
        self.reward_sum, self.reward_count = {}, 0
        self.action_sum = np.zeros(2, dtype=np.float64)
        self.action_sq_sum = np.zeros(2, dtype=np.float64)
        self.action_n = 0
        self.action_clipped = 0

    def _on_step(self):
        actions = np.asarray(self.locals.get("actions", np.zeros((N_ENVS, 2))), dtype=np.float64).reshape(-1, 2)
        self.action_sum += actions.sum(axis=0)
        self.action_sq_sum += np.square(actions).sum(axis=0)
        self.action_n += len(actions)
        self.action_clipped += int(np.count_nonzero(np.any(np.abs(actions) > 1.0 + 1e-8, axis=1)))
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [False] * N_ENVS)
        for i in range(N_ENVS):
            self.worker_steps[i] += 1
            info = infos[i] if i < len(infos) else {}
            packet = info.get("sacurr_v22", {})
            stage = int(packet.get("active_stage", -1))
            self.stage_steps[i][str(stage)] = self.stage_steps[i].get(str(stage), 0) + 1
            profile = str(packet.get("hard_profile", "standard"))
            profile_key = f"L{stage}:{profile}"
            self.profile_steps[i][profile_key] = self.profile_steps[i].get(profile_key, 0) + 1
            for name, value in info.get("reward_terms", {}).items():
                self.reward_sum[name] = self.reward_sum.get(name, 0.0) + float(value)
            self.reward_count += 1
            spawn = packet.get("spawn_record")
            if spawn and len(self.spawn_records[i]) < 2048:
                self.spawn_records[i].append(copy.deepcopy(spawn))
                self.profile_episodes[i][profile] = self.profile_episodes[i].get(profile, 0) + 1
                if profile != "standard":
                    key = f"{profile}:{bool(spawn.get('hard_profile_satisfied', False))}"
                    self.profile_satisfied[i][key] = self.profile_satisfied[i].get(key, 0) + 1
            if bool(dones[i]):
                self.episodes[i] += 1
                outcome = str(info.get("outcome", "timeout") or "timeout")
                if outcome == "capture":
                    group = "capture"
                elif outcome == "target_contact":
                    group = "target_contact"
                elif outcome in ("red_collision", "blue_collision"):
                    group = "other_collision"
                elif outcome == "timeout":
                    group = "timeout"
                else:
                    group = "other"
                self.outcomes[i][group] += 1
        return True

    def snapshot(self):
        n = max(1, self.action_n)
        mean = self.action_sum / n
        std = np.sqrt(np.maximum(self.action_sq_sum / n - mean * mean, 0.0))
        stage_totals = {}
        for row in self.stage_steps:
            for stage, count in row.items():
                stage_totals[stage] = stage_totals.get(stage, 0) + count
        total = max(1, sum(stage_totals.values()))
        return dict(worker_environment_steps=self.worker_steps,
            worker_stage_environment_steps=self.stage_steps,
            aggregate_stage_environment_steps=stage_totals,
            aggregate_stage_step_fractions={k: v / total for k, v in stage_totals.items()},
            worker_completed_episodes=self.episodes, worker_episode_outcomes=self.outcomes,
            worker_hard_profile_episode_counts=self.profile_episodes,
            worker_hard_profile_satisfaction_counts=self.profile_satisfied,
            worker_hard_profile_environment_steps=self.profile_steps,
            worker_spawn_records=self.spawn_records,
            raw_action_count=self.action_n, raw_action_clip_fraction=self.action_clipped / n,
            raw_action_mean=mean.tolist(), raw_action_std=std.tolist(),
            reward_component_step_means={k: v / max(1, self.reward_count) for k, v in self.reward_sum.items()},
            reward_component_sums=self.reward_sum, reward_step_count=self.reward_count)


def restore_source(env, seed):
    norm = VecNormalize.load(str(SOURCE / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = True, True
    live = norm.env_method("audited_curriculum")
    actual = [int(item["lesson_stage"]) for item in live]
    if actual != INITIAL_WORKER_STAGES:
        raise RuntimeError(f"Unexpected initial worker tasks: {actual}")
    model = PPO.load(str(SOURCE / "model.zip"), env=norm, device="cpu")
    if int(model.num_timesteps) != 81920:
        raise RuntimeError(f"Source step count mismatch: {model.num_timesteps}")
    sidecar_path = SOURCE / "optimizer_state.pkl"
    with sidecar_path.open("rb") as f:
        sidecar = pickle.load(f)
    loaded = model.policy.optimizer.state_dict()
    optimizer_loaded_from_archive = same_state(loaded, sidecar)
    if not optimizer_loaded_from_archive:
        model.policy.optimizer.load_state_dict(sidecar)
        loaded = model.policy.optimizer.state_dict()
        if not same_state(loaded, sidecar):
            raise RuntimeError("Optimizer sidecar could not be restored exactly")
    obs = norm.reset()
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    return model, norm, dict(optimizer_archive_exact=optimizer_loaded_from_archive,
        optimizer_sidecar_restored=not optimizer_loaded_from_archive,
        optimizer_summary=optimizer_summary(model), source_seed=None,
        source_vecnormalize=normalization_snapshot(norm), seed=int(seed))


def evaluate_stages(model, norm, step, output_dir, frontier):
    old_training, old_reward = norm.training, norm.norm_reward
    norm.training, norm.norm_reward = False, False
    results = {}
    try:
        stages = sorted(set((0, int(frontier), min(int(frontier) + 1, 7), 7)))
        for stage in stages:
            seeds = [SCREEN_SEED_BASE + step * 100 + stage * 10 + i for i in range(SCREEN_N)]
            packet = evaluate(model, norm, seeds, stage, deterministic=True,
                              output=output_dir / f"screen_level_{stage}.json")
            results[str(stage)] = packet["summary"]
    finally:
        norm.training, norm.norm_reward = old_training, old_reward
    return results


def pass_screen(summary):
    return (summary["capture_rate"] >= 0.625 and summary["collision_rate"] <= 0.25
            and summary["timeout_rate"] <= 0.375)


def adapt_stages(frontier, streak, screens):
    # Quick development screens may move exploration forward; they are not promotion evidence.
    historical = screens["0"]
    retention_drop = historical["capture_rate"] < 0.50 or historical["collision_rate"] > 0.25
    if retention_drop:
        return [0, 0, min(2, frontier), 7], frontier, 0, "retention_recovery_mix"
    active = screens[str(frontier)]
    streak = streak + 1 if pass_screen(active) else 0
    if streak >= 2 and frontier < 7:
        frontier += 1
        streak = 0
        reason = "two_consecutive_quick_screens_forward"
    else:
        reason = "hold_frontier_and_explore_next"
    return [0, frontier, min(frontier + 1, 7), 7], frontier, streak, reason


def save_checkpoint(model, norm, folder, metadata, audit, screens=None):
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in ("model.zip", "vecnormalize.pkl", "metadata.json")):
        raise FileExistsError(f"Checkpoint already exists: {folder}")
    model.save(folder / "model.zip")
    norm.save(folder / "vecnormalize.pkl")
    with (folder / "optimizer_state.pkl").open("wb") as f:
        pickle.dump(model.policy.optimizer.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
    with (folder / "rng_state.pkl").open("wb") as f:
        pickle.dump(rng_snapshot(model, norm), f, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(folder / "rollout_audit.json", audit)
    if screens is not None:
        write_json(folder / "screen_summary.json", screens)
    metadata = dict(metadata, global_step=int(model.num_timesteps), optimizer=optimizer_summary(model),
        normalizer=normalization_snapshot(norm), files={p.name: sha(p) for p in folder.iterdir() if p.is_file()})
    write_json(folder / "metadata.json", metadata)
    return metadata


def run(steps=32768, seed=2_220_022, resume=None):
    if sha(HARDWARE_LOCK) != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("Locked hardware SHA-256 mismatch")
    source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if source_meta.get("hardware_lock_sha256") != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("Source checkpoint has a different hardware lock")
    source_hashes = {"model.zip": sha(SOURCE / "model.zip"),
                     "vecnormalize.pkl": sha(SOURCE / "vecnormalize.pkl"),
                     "optimizer_state.pkl": sha(SOURCE / "optimizer_state.pkl")}
    if resume is None and RUN.exists() and any(RUN.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {RUN}; use --resume with a saved checkpoint")
    RUN.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    worker_stages = list(INITIAL_WORKER_STAGES)
    frontier, frontier_streak, total_done = 2, 0, 0
    if resume:
        resume = Path(resume)
        state_path = resume / "resume_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        worker_stages = list(map(int, state["worker_stages_next_reset"]))
        frontier, frontier_streak, total_done = int(state["frontier"]), int(state["frontier_streak"]), int(state["run_interactions"])
    env = make_vec(worker_stages, seed)
    norm = None
    try:
        if resume:
            norm = VecNormalize.load(str(resume / "vecnormalize.pkl"), env)
            norm.training, norm.norm_reward = True, True
            model = PPO.load(str(resume / "model.zip"), env=norm, device="cpu")
            with (resume / "optimizer_state.pkl").open("rb") as f:
                saved_optimizer = pickle.load(f)
            if not same_state(model.policy.optimizer.state_dict(), saved_optimizer):
                model.policy.optimizer.load_state_dict(saved_optimizer)
            obs = norm.reset()
            model._last_obs = obs
            model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
            model._last_original_obs = norm.get_original_obs()
            rng_path = resume / "rng_state.pkl"
            if rng_path.exists():
                with rng_path.open("rb") as f:
                    rng = pickle.load(f)
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.set_rng_state(rng["torch"])
                if torch.cuda.is_available() and rng.get("cuda") is not None:
                    torch.cuda.set_rng_state_all(rng["cuda"])
                if rng.get("model_numpy") is not None and getattr(model, "np_random", None) is not None:
                    model.np_random.bit_generator.state = copy.deepcopy(rng["model_numpy"])
                worker_rng = rng.get("workers", [])
                for worker, worker_state in enumerate(worker_rng[:N_ENVS]):
                    norm.env_method("restore_rng_snapshot", worker_state, indices=worker)
            start = "resumed_checkpoint"
        else:
            model, norm, restore = restore_source(env, seed)
            start = "v21_C_25_75_1x3_step_81920"
        model.set_logger(configure(str(RUN), ["csv"]))
        config = dict(version="algorithm_v22", method="SACurr-PPO", start=start,
            source_checkpoint=str(SOURCE), source_global_step=81920, source_hashes=source_hashes,
            hardware_lock_sha256=EXPECTED_HARDWARE_SHA,
            worker_roles={"0": "history_L0", "1": "current_frontier", "2": "next_stage_exploration",
                          "3": "full_L7_targeted_hard_cases"},
            worker_stages_initial=worker_stages, four_workers=True, stage_change="pending until each worker reset",
            hard_profiles=sorted(set(HARD_PROFILES)),
            hard_profile_episode_cycle=list(HARD_PROFILES),
            hard_profile_clearance_semantics="wall_turn uses wall-only clearance; obstacle_approach uses obstacle-only clearance",
            physics_hardware_unchanged=True, observation_dim=40, action_dim=2, control_hz=20,
            original_reward=True, safety_shield=False, bc=False, dagger=False, teacher_actions=False,
            actor_privileged_state=False, blue_policy="non-PPO environment dynamics only",
            final_holdout_used=False, ppo_hyperparameters=source_meta["ppo"],
            architecture=source_meta["architecture"], requested_additional_steps=int(steps), seed=int(seed))
        if resume:
            config["resume_state"] = "PPO, optimizer, VecNormalize and RNG restored; MuJoCo workers freshly reset at resume boundary"
            config["exact_physics_state_resume"] = False
        if not resume:
            config["restore_audit"] = restore
            config["optimizer_sidecar_sha256"] = source_hashes["optimizer_state.pkl"]
        if resume:
            write_json(RUN / "resume_records" / f"resume_from_{Path(resume).name}.json", config)
        else:
            write_json(RUN / "config.json", config)
        write_json(RUN / "course_schedule.json", dict(stage_definitions=STAGES,
            initial_worker_steps={str(k): worker_stages.count(k) / N_ENVS for k in sorted(set(worker_stages))},
            online_adaptation=True, screening_episodes_per_stage=SCREEN_N,
            screening_seeds="disjoint generated development seeds; no final holdout"))
        start_time = time.perf_counter()
        completed, history = 0, []
        if (RUN / "training_history.json").exists():
            history = json.loads((RUN / "training_history.json").read_text(encoding="utf-8"))
        while completed < steps:
            block = min(BLOCK_STEPS, steps - completed)
            if block % (512 * N_ENVS):
                raise ValueError("Training blocks must align with PPO rollout boundaries (2048 steps)")
            audit = RolloutAudit()
            before = int(model.num_timesteps)
            block_started = time.perf_counter()
            model.learn(block, callback=audit, reset_num_timesteps=False)
            block_training_elapsed = time.perf_counter() - block_started
            if int(model.num_timesteps) != before + block:
                raise RuntimeError(f"Unexpected interaction count: {model.num_timesteps-before}, expected {block}")
            completed += block
            total_done += block
            snap = audit.snapshot()
            global_step = int(model.num_timesteps)
            checkpoint_dir = RUN / "checkpoints" / f"step_{global_step:08d}"
            should_eval = total_done % EVAL_INTERVAL == 0 or completed == steps
            screens = evaluate_stages(model, norm, global_step, checkpoint_dir, frontier) if should_eval else None
            ppo_metrics = {k: float(v) for k, v in model.logger.name_to_value.items()
                           if k.startswith("train/") and np.isfinite(v)}
            metadata = dict(algorithm_version="algorithm_v22", obs_dim=40, action_dim=2,
                hardware_lock_sha256=EXPECTED_HARDWARE_SHA, safety_shield=False, bc_used=False,
                teacher_used=False, actor_privileged_state=False,
                global_step_expected=global_step, run_interactions=total_done,
                block_interactions=block, run_elapsed_s=time.perf_counter() - start_time,
                training_elapsed_s=block_training_elapsed,
                measured_training_fps=block / max(1e-9, block_training_elapsed),
                block_elapsed_including_checkpoint_and_eval_s=time.perf_counter() - block_started,
                worker_stages_before_block=worker_stages, frontier=frontier,
                frontier_streak=frontier_streak, rollout_audit=snap, ppo_metrics=ppo_metrics,
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                evaluation_screens=screens, final_holdout_used=False)
            save_checkpoint(model, norm, checkpoint_dir, metadata, snap, screens)
            row = dict(global_step=global_step, run_interactions=total_done,
                training_fps=metadata["measured_training_fps"], worker_stages_before_block=worker_stages,
                rollout=snap, ppo_metrics=ppo_metrics, evaluation_screens=screens)
            if screens is not None:
                screened_frontier = frontier
                worker_stages, frontier, frontier_streak, reason = adapt_stages(frontier, frontier_streak, screens)
                for worker, stage in enumerate(worker_stages):
                    norm.env_method("set_fixed_stage", stage, indices=worker)
                row["adaptive_update"] = dict(next_reset_worker_stages=worker_stages,
                    frontier=frontier, frontier_streak=frontier_streak, reason=reason,
                    retention_screen=screens["0"],
                    frontier_screen=screens[str(screened_frontier)],
                    next_stage_screen=screens[str(min(screened_frontier+1,7))])
            history.append(row)
            write_json(RUN / "training_history.json", history)
            state = dict(run_interactions=total_done, global_step=global_step,
                worker_stages_next_reset=worker_stages, frontier=frontier,
                frontier_streak=frontier_streak, source_checkpoint=str(SOURCE),
                last_checkpoint=str(checkpoint_dir), final_holdout_used=False)
            write_json(checkpoint_dir / "resume_state.json", state)
            write_json(RUN / "progress.json", state)
            print(json.dumps(dict(global_step=global_step, added_steps=total_done,
                measured_training_fps=round(metadata["measured_training_fps"], 2),
                actual_stage_step_fractions=snap["aggregate_stage_step_fractions"],
                outcomes=snap["worker_episode_outcomes"],
                screens={k: {"capture": v["captures"], "collision": v["collisions"], "timeout": v["timeouts"]}
                         for k, v in (screens or {}).items()},
                adaptive=(row.get("adaptive_update") or {}).get("reason")), ensure_ascii=False), flush=True)
        segment = dict(start= start, starting_global_step=int(model.num_timesteps) - completed,
            final_global_step=int(model.num_timesteps), additional_steps=completed,
            elapsed_s=time.perf_counter() - start_time, final_checkpoint=str(checkpoint_dir),
            final_holdout_used=False)
        segments_path = RUN / "run_segments.json"
        segments = json.loads(segments_path.read_text(encoding="utf-8")) if segments_path.exists() else []
        segments.append(dict(segment=len(segments) + 1, **segment))
        write_json(segments_path, segments)
        write_json(RUN / "completed.json", dict(run_segments=segments,
            actual_v22_interactions=int(model.num_timesteps) - 81920,
            final_global_step=int(model.num_timesteps), final_checkpoint=str(checkpoint_dir),
            final_holdout_used=False))
    finally:
        if norm is not None:
            norm.close()
        else:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=2_220_022)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    run(args.steps, args.seed, args.resume)
