"""Three fixed-worker-course on-policy PPO branches from the v2.0 B checkpoint."""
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
from algorithm_v20.branch_train import normalization_snapshot, optimizer_summary
from algorithm_v20.env import AlgorithmV20Env
from algorithm_v16.env import CAPTURE_MIN_M
from envs.config import load_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v21"
SOURCE = ROOT / "outputs" / "algorithm_v20" / "branches" / "B_level1_only" / "step_0065536"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
N_ENVS = 4
BLOCK_STEPS = 4096
BRANCH_STEPS = 16384
MAX_TOTAL_BRANCH_STEPS = 49152
ARMS = {
    "A_level1_4worker": (1, 1, 1, 1),
    "B_equal_2x2": (0, 0, 1, 1),
    "C_25_75_1x3": (0, 1, 1, 1),
}
SCREEN_SEEDS = {0: tuple(range(2_110_000, 2_110_016)),
                1: tuple(range(2_111_000, 2_111_016))}
CAPTURE_MAX_M = float(load_config()["capture_center_m"])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def make_env(stage_map, seed):
    def factory(worker, stage):
        def build():
            return Monitor(AlgorithmV20Env(worker_id=worker, fixed_stage=stage))
        return build
    base = SubprocVecEnv([factory(i, int(stage)) for i, stage in enumerate(stage_map)], start_method="spawn")
    base.seed(int(seed))
    return base


class WorkerTelemetry(BaseCallback):
    def __init__(self, expected_stages):
        super().__init__()
        self.expected_stages = tuple(map(int, expected_stages))
        self.worker_steps = [0] * N_ENVS
        self.worker_episodes = [0] * N_ENVS
        self.worker_outcomes = [dict(capture=0, collision=0, timeout=0, other=0) for _ in range(N_ENVS)]
        self.worker_stage_steps = [dict() for _ in range(N_ENVS)]
        self.worker_spawn_counts = [0] * N_ENVS
        self.worker_spawns = [[] for _ in range(N_ENVS)]
        self.reward_sums = {}
        self.reward_counts = 0
        self.raw_action_sum = np.zeros(2, dtype=float)
        self.raw_action_square = np.zeros(2, dtype=float)
        self.raw_action_count = 0
        self.raw_action_clipped = 0

    def _on_step(self):
        actions = np.asarray(self.locals.get("actions", np.zeros((N_ENVS, 2))), dtype=float).reshape(-1, 2)
        self.raw_action_sum += actions.sum(axis=0)
        self.raw_action_square += np.square(actions).sum(axis=0)
        self.raw_action_count += actions.shape[0]
        self.raw_action_clipped += int(np.count_nonzero(np.any(np.abs(actions) > 1.0 + 1e-8, axis=-1)))
        dones = self.locals.get("dones", [False] * N_ENVS)
        infos = self.locals.get("infos", [])
        for i in range(N_ENVS):
            self.worker_steps[i] += 1
            info = infos[i] if i < len(infos) else {}
            meta = info.get("algorithm_v20", {})
            stage = int(meta.get("lesson_stage", -1))
            if stage != self.expected_stages[i]:
                raise RuntimeError(f"worker {i} sampled stage {stage}, expected fixed stage {self.expected_stages[i]}")
            key = str(stage)
            self.worker_stage_steps[i][key] = self.worker_stage_steps[i].get(key, 0) + 1
            spawn = meta.get("spawn_record")
            if spawn is not None:
                self.worker_spawn_counts[i] += 1
                if len(self.worker_spawns[i]) < 256:
                    self.worker_spawns[i].append(copy.deepcopy(spawn))
            for term, value in info.get("reward_terms", {}).items():
                self.reward_sums[term] = self.reward_sums.get(term, 0.0) + float(value)
            self.reward_counts += 1
            if bool(dones[i]):
                self.worker_episodes[i] += 1
                outcome = str(info.get("outcome", "timeout") or "timeout")
                group = ("capture" if outcome == "capture" else
                         "collision" if outcome in ("target_contact", "red_collision", "blue_collision") else
                         "timeout" if outcome == "timeout" else "other")
                self.worker_outcomes[i][group] += 1
        return True

    def snapshot(self):
        n = max(1, self.raw_action_count)
        mean = self.raw_action_sum / n
        std = np.sqrt(np.maximum(self.raw_action_square / n - mean * mean, 0.0))
        counts = {}
        for worker in self.worker_stage_steps:
            for stage, amount in worker.items():
                counts[stage] = counts.get(stage, 0) + amount
        total = max(1, sum(counts.values()))
        return dict(worker_ids=list(range(N_ENVS)), expected_worker_stages=list(self.expected_stages),
            worker_environment_steps=list(self.worker_steps), worker_stage_environment_steps=self.worker_stage_steps,
            aggregate_stage_environment_steps=counts,
            aggregate_stage_step_fractions={k: v / total for k, v in counts.items()},
            worker_completed_episodes=list(self.worker_episodes), worker_episode_outcomes=self.worker_outcomes,
            worker_spawn_records_seen=list(self.worker_spawn_counts), worker_spawn_records=self.worker_spawns,
            raw_action_count=self.raw_action_count,
            raw_action_clip_fraction=self.raw_action_clipped / n,
            raw_action_mean=mean.tolist(), raw_action_std=std.tolist(),
            reward_component_step_means={k: v / max(1, self.reward_counts) for k, v in self.reward_sums.items()},
            reward_component_sums=self.reward_sums, reward_step_count=self.reward_counts)


def enrich_eval(packet):
    for ep in packet["episodes"]:
        window = [r for r in ep["trace"] if CAPTURE_MIN_M <= r["distance_m"] <= CAPTURE_MAX_M]
        ep["capture_window_steps"] = len(window)
        ep["capture_window_mean_actual_speed_mps"] = float(np.mean([r["actual_speed_mps"] for r in window])) if window else None
        ep["capture_window_mean_radial_closing_mps"] = float(np.mean([r["radial_closing_mps"] for r in window])) if window else None
        ep["capture_window_max_radial_closing_mps"] = float(np.max([r["radial_closing_mps"] for r in window])) if window else None
        ep["capture_window_max_hold_s"] = float(np.max([r["capture_hold_s"] for r in window])) if window else 0.0
    return packet


def eval_pair(model, norm, arm, global_step):
    old_training, old_reward = norm.training, norm.norm_reward
    norm.training, norm.norm_reward = False, False
    out = {}
    try:
        for stage in (0, 1):
            packet = evaluate(model, norm, SCREEN_SEEDS[stage], stage, deterministic=True,
                output=OUT / "branches" / arm / f"step_{global_step:07d}" / f"eval_level_{stage}.json")
            out[str(stage)] = enrich_eval(packet)
    finally:
        norm.training, norm.norm_reward = old_training, old_reward
    return {stage: dict(summary=packet["summary"], episodes=packet["episodes"])
            for stage, packet in out.items()}


def run_arm(name, stage_map, steps=BRANCH_STEPS, seed=2_120_021):
    arm_dir = OUT / "branches" / name
    if arm_dir.exists() and any(arm_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing branch: {arm_dir}")
    if steps % BLOCK_STEPS or not 0 < steps <= MAX_TOTAL_BRANCH_STEPS:
        raise ValueError(f"steps must be a multiple of {BLOCK_STEPS} and <= {MAX_TOTAL_BRANCH_STEPS}")
    source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if source_meta.get("hardware_lock_sha256") != LOCK_SHA or source_meta.get("global_step") != 65536:
        raise RuntimeError("Unexpected v2.0 source checkpoint metadata")
    if sha(SOURCE / "model.zip") != source_meta["files"]["model.zip"]:
        raise RuntimeError("v2.0 checkpoint model hash mismatch")
    arm_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    env = make_env(stage_map, seed)
    norm = VecNormalize.load(SOURCE / "vecnormalize.pkl", env)
    norm.training, norm.norm_reward = True, True
    live = norm.env_method("audited_curriculum")
    if [int(w["lesson_stage"]) for w in live] != list(stage_map):
        norm.close()
        raise RuntimeError(f"Fixed worker assignments not live at reset boundary: {live}")
    model = PPO.load(SOURCE / "model.zip", env=norm, device="cpu")
    if int(model.num_timesteps) != 65536:
        norm.close()
        raise RuntimeError(f"Expected checkpoint step 65536, got {model.num_timesteps}")
    obs = norm.reset()
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    model.set_logger(configure(str(arm_dir), ["csv"]))
    start_optimizer = optimizer_summary(model)
    with (arm_dir / "optimizer_start.pkl").open("wb") as f:
        pickle.dump(model.policy.optimizer.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
    config = dict(version="algorithm_v21", arm=name, worker_fixed_stages=list(stage_map),
        target_environment_step_fractions={str(k): stage_map.count(k)/N_ENVS for k in sorted(set(stage_map))},
        source_checkpoint=str(SOURCE), source_global_step=65536,
        source_model_sha256=sha(SOURCE/"model.zip"), source_vecnormalize_sha256=sha(SOURCE/"vecnormalize.pkl"),
        hardware_lock_sha256=LOCK_SHA, ppo_hyperparameters=source_meta["ppo"],
        architecture=source_meta["architecture"], observation_dim=40, action_dim=2, control_hz=20,
        safety_shield=False, bc_used=False, teacher_used=False, actor_privileged_state=False,
        reward="unchanged v1.9 original reward", steps=steps, checkpoint_interval=BLOCK_STEPS,
        paired_dev_seeds={str(k): list(v) for k,v in SCREEN_SEEDS.items()},
        optimizer_restored=True, optimizer_start=start_optimizer,
        vecnormalize_restored=True, fixed_worker_curriculum=True,
        final_holdout_used=False, physical_state_resume="fresh reset at branch boundary; full MuJoCo state not serialized")
    save_json(arm_dir / "config.json", config)
    histories, spawn_records, stage_steps = [], [], {}
    cumulative_worker_outcomes = [dict(capture=0, collision=0, timeout=0, other=0) for _ in range(N_ENVS)]
    start = time.perf_counter()
    completed = 0
    try:
        while completed < steps:
            callback = WorkerTelemetry(stage_map)
            before = int(model.num_timesteps)
            model.learn(BLOCK_STEPS, callback=callback, reset_num_timesteps=False)
            if int(model.num_timesteps) != before + BLOCK_STEPS:
                raise RuntimeError(f"Expected exact {BLOCK_STEPS} interactions, got {model.num_timesteps-before}")
            completed += BLOCK_STEPS
            telemetry = callback.snapshot()
            for stage, amount in telemetry["aggregate_stage_environment_steps"].items():
                stage_steps[stage] = stage_steps.get(stage, 0) + int(amount)
            for worker, packets in enumerate(telemetry["worker_spawn_records"]):
                for packet in packets:
                    if int(packet.get("worker_id", worker)) != worker:
                        raise RuntimeError(f"Spawn telemetry worker mismatch: index={worker}, packet={packet}")
                    spawn_records.append(copy.deepcopy(packet))
            checkpoint = arm_dir / f"step_{int(model.num_timesteps):07d}"
            checkpoint.mkdir(parents=True, exist_ok=False)
            model.save(checkpoint / "model.zip")
            norm.save(checkpoint / "vecnormalize.pkl")
            with (checkpoint / "optimizer_state.pkl").open("wb") as f:
                pickle.dump(model.policy.optimizer.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
            model_rng = getattr(model, "np_random", None)
            model_numpy = (copy.deepcopy(model_rng.bit_generator.state)
                           if model_rng is not None and getattr(model_rng, "bit_generator", None) is not None
                           else None)
            rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                model_numpy=model_numpy, model_numpy_available=model_numpy is not None,
                workers=norm.env_method("rng_snapshot"))
            with (checkpoint / "rng_state.pkl").open("wb") as f:
                pickle.dump(rng, f, protocol=pickle.HIGHEST_PROTOCOL)
            evals = eval_pair(model, norm, name, int(model.num_timesteps))
            worker_outcomes = telemetry["worker_episode_outcomes"]
            for i in range(N_ENVS):
                for kind, amount in worker_outcomes[i].items():
                    cumulative_worker_outcomes[i][kind] += int(amount)
            ppo_metrics = {k: float(v) for k, v in model.logger.name_to_value.items()
                           if k.startswith("train/") and np.isfinite(v)}
            files = {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}
            row = dict(arm=name, branch_interactions=completed, global_step=int(model.num_timesteps),
                worker_fixed_stages=list(stage_map), worker_curriculum=norm.env_method("audited_curriculum"),
                rollout=telemetry, cumulative_stage_environment_steps=copy.deepcopy(stage_steps),
                cumulative_stage_environment_step_fractions={k:v/sum(stage_steps.values()) for k,v in stage_steps.items()},
                worker_completed_episodes_this_block=telemetry["worker_completed_episodes"],
                worker_episode_outcomes_this_block=worker_outcomes,
                cumulative_worker_episode_outcomes=copy.deepcopy(cumulative_worker_outcomes),
                ppo_metrics=ppo_metrics, action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                optimizer=optimizer_summary(model), normalizer=normalization_snapshot(norm),
                paired_dev={str(k):v["summary"] for k,v in evals.items()},
                capture_window_summary={str(k):{
                    "mean_speed_mps":float(np.mean([ep["capture_window_mean_actual_speed_mps"] for ep in v["episodes"]
                        if ep["capture_window_mean_actual_speed_mps"] is not None])) if any(
                            ep["capture_window_mean_actual_speed_mps"] is not None for ep in v["episodes"]) else None,
                    "mean_radial_closing_mps":float(np.mean([ep["capture_window_mean_radial_closing_mps"] for ep in v["episodes"]
                        if ep["capture_window_mean_radial_closing_mps"] is not None])) if any(
                            ep["capture_window_mean_radial_closing_mps"] is not None for ep in v["episodes"]) else None,
                    "max_radial_closing_mps":float(np.nanmax([ep["capture_window_max_radial_closing_mps"] for ep in v["episodes"]
                        if ep["capture_window_max_radial_closing_mps"] is not None])) if any(
                            ep["capture_window_max_radial_closing_mps"] is not None for ep in v["episodes"]) else None}
                    for k,v in evals.items()},
                checkpoint=str(checkpoint), files=files, elapsed_s=time.perf_counter()-start)
            meta = dict(algorithm_version="algorithm_v21", kind="same_start_fixed_worker_pure_ppo",
                arm=name, global_step=int(model.num_timesteps), branch_interactions=completed,
                worker_fixed_stages=list(stage_map), ppo=config["ppo_hyperparameters"],
                architecture=config["architecture"], obs_dim=40, action_dim=2, control_hz=20,
                hardware_lock_sha256=LOCK_SHA, safety_shield=False, bc_used=False, teacher_used=False,
                actor_privileged_state=False, final_holdout_used=False, rollout_audit=telemetry,
                optimizer=row["optimizer"], normalizer=row["normalizer"], files=files,
                checkpoint_resume="model/Adam/VecNormalize/RNG saved; physical environment state not serialized")
            save_json(checkpoint / "metadata.json", meta)
            histories.append(row)
            save_json(arm_dir / "training_history.json", histories)
            save_json(arm_dir / "progress.json", dict(arm=name, completed_steps=completed,
                actual_total_ppo_steps=int(model.num_timesteps), worker_fixed_stages=list(stage_map),
                actual_stage_environment_steps=stage_steps,
                actual_stage_environment_step_fractions={k:v/sum(stage_steps.values()) for k,v in stage_steps.items()},
                completed_episode_outcomes=worker_outcomes, final_holdout_used=False))
            print(json.dumps(dict(arm=name, branch_steps=completed, global_step=int(model.num_timesteps),
                worker_stages=list(stage_map), actual_step_mix=telemetry["aggregate_stage_step_fractions"],
                dev={k:{"capture":v["summary"]["capture_rate"],"collision":v["summary"]["collision_rate"]}
                     for k,v in evals.items()},raw_clip=telemetry["raw_action_clip_fraction"]),ensure_ascii=False),flush=True)
    except Exception as exc:
        actual_steps_before_failure = max(0, int(model.num_timesteps) - 65536)
        fully_committed = sum(1 for path in arm_dir.glob("step_*")
                              if path.is_dir() and (path / "metadata.json").is_file()) * BLOCK_STEPS
        partial_dirs = [str(path) for path in arm_dir.glob("step_*")
                        if path.is_dir() and not (path / "metadata.json").is_file()]
        save_json(arm_dir / "failed_attempt.json", dict(
            arm=name, status="FAILED_DURING_CHECKPOINT_COMMIT", source_checkpoint=str(SOURCE),
            source_global_step=65536, planned_branch_steps=steps,
            actual_ppo_interactions_before_failure=actual_steps_before_failure,
            fully_committed_checkpoint_branch_steps=fully_committed,
            interactions_without_complete_checkpoint=max(0, actual_steps_before_failure - fully_committed),
            partial_checkpoint_directories=partial_dirs,
            exception_type=type(exc).__name__, exception=str(exc),
            hardware_lock_sha256=LOCK_SHA, final_holdout_used=False,
            recovery="restart branch from paired source checkpoint; failed interaction count retained"))
        raise
    finally:
        norm.close()
    completion = dict(arm=name,status="DIAGNOSTIC_COMPLETE",source_checkpoint=str(SOURCE),
        global_start_step=65536,actual_branch_steps=completed,global_end_step=int(model.num_timesteps),
        worker_fixed_stages=list(stage_map),actual_stage_environment_steps=stage_steps,
        actual_stage_environment_step_fractions={k:v/sum(stage_steps.values()) for k,v in stage_steps.items()},
        worker_completed_episode_outcomes=cumulative_worker_outcomes,
        total_spawn_records=len(spawn_records),all_spawn_records=spawn_records,
        final_holdout_used=False,latest_checkpoint=str(arm_dir/f"step_{int(model.num_timesteps):07d}"))
    save_json(arm_dir/"completed.json",completion)
    return completion


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=[*ARMS,"all"],default="all")
    parser.add_argument("--steps",type=int,default=BRANCH_STEPS)
    parser.add_argument("--seed",type=int,default=2_120_021)
    args=parser.parse_args()
    if args.steps* (3 if args.arm=="all" else 1) > MAX_TOTAL_BRANCH_STEPS:
        parser.error("total same-start branch PPO budget exceeds 49152 steps")
    chosen=list(ARMS) if args.arm=="all" else [args.arm]
    results=[]
    for name in chosen:
        results.append(run_arm(name,ARMS[name],args.steps,args.seed))
    save_json(OUT/"BRANCH_RUNS.json",dict(version="algorithm_v21_fixed_worker_courses",
        source_checkpoint=str(SOURCE),arms=chosen,steps_per_arm=args.steps,total_actual_ppo_steps=sum(r["actual_branch_steps"] for r in results),
        runs=results,final_holdout_used=False))


if __name__=="__main__":
    main()
