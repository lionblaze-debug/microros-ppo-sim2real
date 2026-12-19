"""Same-start pure PPO curriculum branches from the paired v1.9 Level 0 checkpoint."""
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

from algorithm_v19.evaluate import evaluate
from algorithm_v19.env import STAGES
from algorithm_v20.env import AlgorithmV20Env

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v20"
START = ROOT / "outputs" / "algorithm_v19" / "formal" / "seed_919201" / "step_0049152"
N_ENVS = 4
START_STEP = 49152
BRANCH_STEPS = 16384
BLOCK_STEPS = 4096
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"

BRANCHES = {
    "A_level0_only": dict(mode="fixed", stage=0, history=[], fraction=1.0),
    "B_level1_only": dict(mode="fixed", stage=1, history=[], fraction=1.0),
    "C_mix50": dict(mode="mix", stage=1, history=[0], fraction=0.5),
    "D_adaptive": dict(mode="adaptive", stage=1, history=[0], fraction=0.5),
    "E_continuous_distance": dict(mode="continuous", stage=1, history=[], fraction=1.0),
}


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def factory(worker_id, seed):
    def build():
        env = AlgorithmV20Env(worker_id=worker_id)
        return Monitor(env)
    return build


class Telemetry(BaseCallback):
    def __init__(self, seen_episodes):
        super().__init__()
        self.seen_episodes = seen_episodes
        self.stage_steps = [dict() for _ in range(N_ENVS)]
        self.action_count = 0
        self.action_clipped = 0
        self.action_sum = np.zeros(2, dtype=np.float64)
        self.action_sq_sum = np.zeros(2, dtype=np.float64)
        self.reward_sum = {}
        self.reward_count = 0
        self.new_episodes = []
        self.ended = {}

    def _on_step(self):
        actions = np.asarray(self.locals.get("actions", np.zeros((N_ENVS, 2))), dtype=float)
        if actions.ndim == 1:
            actions = actions.reshape(-1, 2)
        self.action_count += int(actions.shape[0])
        self.action_clipped += int(np.count_nonzero(np.any(np.abs(actions) > 1.0 + 1e-8, axis=-1)))
        self.action_sum += actions.sum(axis=0)
        self.action_sq_sum += (actions * actions).sum(axis=0)
        dones = self.locals.get("dones", [False] * N_ENVS)
        for i, info in enumerate(self.locals.get("infos", [])):
            telemetry = info.get("algorithm_v20", {})
            if not telemetry:
                continue
            stage = str(int(telemetry["lesson_stage"]))
            self.stage_steps[i][stage] = self.stage_steps[i].get(stage, 0) + 1
            key = (int(i), int(telemetry["episode_serial"]))
            if key not in self.seen_episodes:
                self.seen_episodes.add(key)
                self.new_episodes.append(dict(worker=i, episode_serial=key[1],
                    lesson_stage=int(telemetry["lesson_stage"]), current_stage=int(telemetry["current_stage"]),
                    current_fraction=float(telemetry["current_fraction"]),
                    spawn_record=copy.deepcopy(telemetry.get("spawn_record", {}))))
            terms = telemetry.get("reward_terms", {})
            for term, value in terms.items():
                self.reward_sum[term] = self.reward_sum.get(term, 0.0) + float(value)
            self.reward_count += 1
            if bool(dones[i]):
                outcome = str(info.get("outcome", "timeout"))
                self.ended[outcome] = self.ended.get(outcome, 0) + 1
        return True

    def snapshot(self):
        n = max(1, self.action_count)
        mean = self.action_sum / n
        std = np.sqrt(np.maximum(self.action_sq_sum / n - mean * mean, 0.0))
        total = sum(sum(w.values()) for w in self.stage_steps)
        counts = {}
        for worker in self.stage_steps:
            for stage, value in worker.items():
                counts[stage] = counts.get(stage, 0) + value
        return dict(worker_stage_steps=self.stage_steps, actual_stage_step_counts=counts,
                    actual_stage_step_fractions={k: v / total for k, v in counts.items()} if total else {},
                    raw_action_count=self.action_count,
                    raw_action_clip_fraction=self.action_clipped / n,
                    raw_action_mean=mean.tolist(), raw_action_std=std.tolist(),
                    reward_component_step_means={k: v / max(1, self.reward_count)
                                                 for k, v in self.reward_sum.items()},
                    reward_component_sums=self.reward_sum, reward_term_step_count=self.reward_count,
                    new_episode_count=len(self.new_episodes), new_episode_stage_counts={
                        str(s): sum(1 for ep in self.new_episodes if ep["lesson_stage"] == s)
                        for s in sorted({ep["lesson_stage"] for ep in self.new_episodes})},
                    new_episode_spawns=self.new_episodes, episode_outcomes=self.ended)


def set_policy_curriculum(norm, current_stage, history, fraction, *, upper=None, verify_active=True):
    response = norm.env_method("set_curriculum", int(current_stage), list(history), float(fraction))
    if len(response) != N_ENVS or any(int(r["worker_id"]) != i for i, r in enumerate(response)):
        raise RuntimeError(f"Curriculum setting did not reach each worker: {response}")
    if upper is not None:
        upper_response = norm.env_method("set_continuous_distance_upper", float(upper))
        if len(upper_response) != N_ENVS or any(abs(float(r["upper_m"]) - float(upper)) > 1e-9
                                                for r in upper_response):
            raise RuntimeError(f"Distance curriculum update mismatch: {upper_response}")
    actual = norm.env_method("audited_curriculum")
    allowed = {int(current_stage), *map(int, history)}
    if len(actual) != N_ENVS or any(int(row["current_stage"]) != current_stage or
            (verify_active and int(row["lesson_stage"]) not in allowed) or int(row["obstacle_count"]) !=
            int(STAGES[int(row["lesson_stage"])]["obstacles"]) for row in actual):
        raise RuntimeError(f"Worker settings/active lesson mismatch: {actual}")
    return actual


def normalization_snapshot(norm):
    rms = norm.obs_rms
    return dict(count=float(rms.count), mean=np.asarray(rms.mean).tolist(), variance=np.asarray(rms.var).tolist(),
                norm_obs=bool(norm.norm_obs), norm_reward=bool(norm.norm_reward))


def array_summary(value):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return dict(count=0)
    q = np.quantile(arr, [.05, .25, .5, .75, .95])
    return dict(count=int(arr.size), mean=float(arr.mean()), std=float(arr.std()),
                min=float(arr.min()), p05=float(q[0]), p25=float(q[1]), median=float(q[2]),
                p75=float(q[3]), p95=float(q[4]), max=float(arr.max()))


def optimizer_summary(model):
    state = model.policy.optimizer.state_dict()
    step_values = []
    for values in state.get("state", {}).values():
        step = values.get("step")
        if step is not None:
            step_values.append(float(step.item() if hasattr(step, "item") else step))
    return dict(state_entries=len(state.get("state", {})),
                adam_steps=dict(min=min(step_values) if step_values else None,
                                max=max(step_values) if step_values else None),
                group_lrs=[float(group["lr"]) for group in model.policy.optimizer.param_groups],
                schedule_at_progress_1=float(model.lr_schedule(1.0)))


def save_bundle(model, norm, folder, config, stage, history, fraction, upper, audit, telemetry, source_sha):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    model.save(folder / "model.zip")
    norm.save(folder / "vecnormalize.pkl")
    rng_state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     model_numpy=copy.deepcopy(model.np_random.bit_generator.state)
                         if getattr(model, "np_random", None) is not None else None,
                     workers=norm.env_method("rng_snapshot"))
    with (folder / "rng_state.pkl").open("wb") as f:
        pickle.dump(rng_state, f, protocol=pickle.HIGHEST_PROTOCOL)
    live = norm.env_method("audited_curriculum")
    meta = dict(algorithm_version="algorithm_v20", kind="same_start_pure_ppo_curriculum_branch",
        branch=config["branch"], source_checkpoint=str(START), source_model_sha256=source_sha,
        seed=config["seed"], global_step=int(model.num_timesteps), branch_interactions=int(model.num_timesteps-START_STEP),
        stage=int(stage), history_stages=list(history), current_fraction=float(fraction),
        continuous_distance_upper_m=upper, ppo=config["ppo"], architecture=config["architecture"],
        obs_dim=40, action_dim=2, control_hz=20, hardware_lock_sha256=LOCK_SHA,
        safety_shield=False, actor_privileged_state=False, teacher_used=False, bc_used=False,
        final_holdout_used=False, rollout_audit=audit, telemetry=telemetry,
        workers=live, vecnormalize=normalization_snapshot(norm),
        files={"model.zip": sha(folder / "model.zip"), "vecnormalize.pkl": sha(folder / "vecnormalize.pkl"),
               "rng_state.pkl": sha(folder / "rng_state.pkl")},
        optimizer=optimizer_summary(model), n_updates=int(model._n_updates),
        resume_limit="model/Adam/VecNormalize/RNG snapshots saved; MuJoCo live state is not serialized")
    save_json(folder / "metadata.json", meta)
    return meta


def eval_pair(model, norm, branch, step, seeds):
    was_training, was_norm_reward = norm.training, norm.norm_reward
    norm.training = False
    norm.norm_reward = False
    result = {}
    for stage in (0, 1):
        packet = evaluate(model, norm, seeds[stage], stage, deterministic=True,
                          output=OUT / "branches" / branch / f"step_{step:07d}" / f"eval_level_{stage}.json")
        result[str(stage)] = packet["summary"]
    norm.training, norm.norm_reward = was_training, was_norm_reward
    return result


def create_env(seed):
    env = SubprocVecEnv([factory(i, seed) for i in range(N_ENVS)], start_method="spawn")
    env.seed(seed)
    return env


def run_branch(branch_name, config, seed=1_420_001, steps=BRANCH_STEPS, episodes=16):
    branch = OUT / "branches" / branch_name
    branch.mkdir(parents=True, exist_ok=True)
    if any(branch.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty branch directory: {branch}")
    if not START.is_dir() or sha(START / "model.zip") != json.loads((START / "metadata.json").read_text())[
            "files"]["model.zip"]:
        raise RuntimeError("Frozen branch root does not match its metadata")
    start_meta = json.loads((START / "metadata.json").read_text(encoding="utf-8"))
    if start_meta["hardware_lock_sha256"] != LOCK_SHA or start_meta["steps"] != START_STEP:
        raise RuntimeError("Unexpected source checkpoint lock or step count")
    base = create_env(seed)
    norm = VecNormalize.load(START / "vecnormalize.pkl", base)
    norm.training = True
    norm.norm_reward = True
    if config["mode"] == "continuous":
        initial_upper = float(STAGES[0]["distance"][1])
    else:
        initial_upper = None
    workers = set_policy_curriculum(norm, config["stage"], config["history"], config["fraction"],
                                    upper=initial_upper, verify_active=False)
    model = PPO.load(START / "model.zip", env=norm, device="cpu")
    if int(model.num_timesteps) != START_STEP:
        raise RuntimeError(f"Expected global step {START_STEP}, loaded {model.num_timesteps}")
    # New environments are reset at the branch boundary. PPO weights, Adam, and
    # VecNormalize are identical across arms; MuJoCo state is intentionally fresh.
    obs = norm.reset()
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    workers = norm.env_method("audited_curriculum")
    allowed = {int(config["stage"]), *map(int, config["history"])}
    if len(workers) != N_ENVS or any(int(row["lesson_stage"]) not in allowed for row in workers):
        raise RuntimeError(f"Initial reset did not instantiate the requested lesson set: {workers}")
    model.set_logger(configure(str(branch), ["csv"]))
    ppo = dict(start_meta["ppo"])
    branch_config = dict(branch=branch_name, mode=config["mode"], seed=int(seed),
        source_checkpoint=str(START), source_model_sha256=sha(START / "model.zip"),
        source_vecnormalize_sha256=sha(START / "vecnormalize.pkl"),
        start_global_step=START_STEP, requested_branch_steps=int(steps), n_envs=N_ENVS,
        initial_workers=workers, ppo=ppo, architecture=start_meta["architecture"],
        task_definition={str(k): dict(v) for k, v in STAGES.items()},
        frozen_dev_seeds={"0": list(range(1_410_000, 1_410_000 + episodes)),
                          "1": list(range(1_411_000, 1_411_000 + episodes))},
        hardware_lock_sha256=LOCK_SHA, final_holdout_used=False,
        resume_semantics="loads checkpoint Adam and VecNormalize; resets four MuJoCo workers; not a bitwise trajectory resume")
    save_json(branch / "config.json", branch_config)
    with (branch / "optimizer_start.pkl").open("wb") as f:
        pickle.dump(model.policy.optimizer.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
    history = []
    seen = set()
    step_counts = {}
    episode_spawns = []
    reward_total = {}
    adaptive_fraction = float(config["fraction"])
    l0_bad_streak = l0_l1_good_streak = 0
    start_time = time.perf_counter()
    dev_seeds = {0: tuple(range(1_410_000, 1_410_000 + episodes)),
                 1: tuple(range(1_411_000, 1_411_000 + episodes))}
    try:
        completed = 0
        while completed < steps:
            # Continuous interval grows from the exact Level 0 upper endpoint to
            # the exact Level 1 upper endpoint. It is only applied on episode reset.
            upper = None
            if config["mode"] == "continuous":
                ramp_steps = max(BLOCK_STEPS, steps - BLOCK_STEPS)
                progress = min(1.0, completed / float(ramp_steps))
                lo, hi = float(STAGES[0]["distance"][1]), float(STAGES[1]["distance"][1])
                upper = lo + progress * (hi - lo)
                set_policy_curriculum(norm, 1, [], 1.0, upper=upper)
            elif config["mode"] == "adaptive" and completed > 0:
                set_policy_curriculum(norm, 1, [0], adaptive_fraction)

            callback = Telemetry(seen)
            before = int(model.num_timesteps)
            model.learn(BLOCK_STEPS, callback=callback, reset_num_timesteps=False)
            if int(model.num_timesteps) != before + BLOCK_STEPS:
                raise RuntimeError("PPO branch did not advance exactly one 4096-transition block")
            completed += BLOCK_STEPS
            telemetry = callback.snapshot()
            for stage, count in telemetry["actual_stage_step_counts"].items():
                step_counts[stage] = step_counts.get(stage, 0) + count
            for term, val in telemetry["reward_component_sums"].items():
                reward_total[term] = reward_total.get(term, 0.0) + float(val)
            episode_spawns.extend(telemetry["new_episode_spawns"])
            live = norm.env_method("audited_curriculum")

            snapshot_folder = branch / f"step_{model.num_timesteps:07d}"
            meta = save_bundle(model, norm, snapshot_folder,
                dict(branch=branch_name, seed=seed, ppo=ppo, architecture=start_meta["architecture"]),
                config["stage"], config["history"], adaptive_fraction if config["mode"] == "adaptive" else config["fraction"],
                upper, telemetry, telemetry, branch_config["source_model_sha256"])
            row = dict(branch=branch_name, branch_interactions=completed, global_step=int(model.num_timesteps),
                current_stage=config["stage"], history_stages=config["history"],
                current_fraction=adaptive_fraction if config["mode"] == "adaptive" else config["fraction"],
                continuous_distance_upper_m=upper, workers=live, rollout=telemetry,
                cumulative_actual_stage_step_counts=copy.deepcopy(step_counts),
                cumulative_actual_stage_step_fractions={k: v / sum(step_counts.values()) for k, v in step_counts.items()},
                cumulative_spawn_episode_counts={str(s): sum(1 for ep in episode_spawns if ep["lesson_stage"] == s)
                                                for s in sorted({ep["lesson_stage"] for ep in episode_spawns})},
                cumulative_reward_component_sums=copy.deepcopy(reward_total),
                ppo_metrics={k: float(v) for k, v in model.logger.name_to_value.items()
                             if k.startswith("train/") and np.isfinite(v)},
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                rollout_advantages=array_summary(model.rollout_buffer.advantages),
                rollout_returns=array_summary(model.rollout_buffer.returns),
                rollout_value_estimates=array_summary(model.rollout_buffer.values),
                optimizer=optimizer_summary(model), n_updates=int(model._n_updates),
                normalizer=normalization_snapshot(norm), checkpoint=str(snapshot_folder),
                checkpoint_sha256=meta["files"], elapsed_s=time.perf_counter() - start_time)

            evals = eval_pair(model, norm, branch_name, int(model.num_timesteps), dev_seeds)
            row["paired_dev"] = evals

            if config["mode"] == "adaptive":
                l0, l1 = evals["0"], evals["1"]
                l0_pass = l0["capture_rate"] >= .90 and l0["collision_rate"] <= .05
                l1_pass = l1["capture_rate"] >= .90 and l1["collision_rate"] <= .05
                if l0_pass and l1_pass:
                    l0_l1_good_streak += 1
                    l0_bad_streak = 0
                    if l0_l1_good_streak >= 2:
                        adaptive_fraction = min(.80, adaptive_fraction + .10)
                        l0_l1_good_streak = 0
                else:
                    l0_l1_good_streak = 0
                    l0_bad_streak = l0_bad_streak + 1 if not l0_pass else 0
                    if l0_bad_streak >= 2:
                        adaptive_fraction = max(.35, adaptive_fraction - .10)
                        l0_bad_streak = 0
                row["adaptive_rule"] = dict(level0_pass=bool(l0_pass), level1_pass=bool(l1_pass),
                    both_good_streak=l0_l1_good_streak, level0_bad_streak=l0_bad_streak,
                    next_current_fraction=adaptive_fraction,
                    next_history_fraction=1.0 - adaptive_fraction,
                    rule="two consecutive paired screens before +/-0.10; historical Level0 share >=0.20")
            history.append(row)
            save_json(branch / "training_history.json", history)
            save_json(branch / "progress.json", dict(branch=branch_name, completed_steps=completed,
                target_steps=steps, checkpoint=str(snapshot_folder), actual_stage_step_counts=step_counts,
                actual_stage_step_fractions={k: v / sum(step_counts.values()) for k, v in step_counts.items()},
                holdout_used=False))
            print(json.dumps(dict(branch=branch_name, branch_steps=completed, global_step=int(model.num_timesteps),
                step_mix=telemetry["actual_stage_step_fractions"], eval_capture={k: v["capture_rate"] for k,v in evals.items()},
                eval_collision={k: v["collision_rate"] for k,v in evals.items()},
                next_adaptive_fraction=adaptive_fraction if config["mode"] == "adaptive" else None),
                ensure_ascii=False), flush=True)
    finally:
        norm.close()
    completion = dict(branch=branch_name, status="DIAGNOSTIC_COMPLETE", source_checkpoint=str(START),
        start_global_step=START_STEP, actual_branch_steps=completed, final_global_step=int(model.num_timesteps),
        actual_stage_step_counts=step_counts,
        actual_stage_step_fractions={k: v / sum(step_counts.values()) for k, v in step_counts.items()},
        actual_spawn_episode_counts={str(s): sum(1 for ep in episode_spawns if ep["lesson_stage"] == s)
                                     for s in sorted({ep["lesson_stage"] for ep in episode_spawns})},
        spawn_episode_records=episode_spawns, final_adaptive_fraction=adaptive_fraction,
        final_holdout_used=False, promotion_confirmed=False,
        full_level1_distribution_evaluated=True, model_checkpoint=str(branch / f"step_{int(model.num_timesteps):07d}"))
    save_json(branch / "completed.json", completion)
    return completion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=[*BRANCHES, "all"], default="all")
    parser.add_argument("--seed", type=int, default=1_420_001)
    parser.add_argument("--steps", type=int, default=BRANCH_STEPS)
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()
    if args.steps % BLOCK_STEPS or args.steps < BLOCK_STEPS:
        raise ValueError("steps must be a positive multiple of 4096")
    chosen = list(BRANCHES) if args.branch == "all" else [args.branch]
    results = []
    for name in chosen:
        results.append(run_branch(name, dict(BRANCHES[name]), args.seed, args.steps, args.episodes))
    save_json(OUT / "BRANCH_RUNS.json", dict(version="algorithm_v20_same_start_branches",
        source_checkpoint=str(START), seed=args.seed, branch_steps=args.steps,
        branches=results, final_holdout_used=False))


if __name__ == "__main__":
    main()
