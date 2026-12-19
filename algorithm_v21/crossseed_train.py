"""Paired pure-PPO random-initialization validation of two Level-0/1 curricula."""
import copy
import hashlib
import json
import pickle
import random
import shutil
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
from algorithm_v19.evaluate import evaluate, selection_key
from algorithm_v20.env import AlgorithmV20Env
from algorithm_v21.branch_train import LOCK_SHA, N_ENVS, BLOCK_STEPS, save_json, sha, normalization_snapshot, optimizer_summary
from algorithm_v16.env import CAPTURE_MIN_M
from envs.config import load_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v21" / "crossseed"
TRAINING_SEEDS = (921_001, 921_002)
COMMON_LEVEL0_STEPS = 65_536
BRANCH_STEPS = 16_384
MAX_COMMON_STEPS = 65_536
CHECK_EVERY = 8_192
FINAL_CONFIRM_N = 128
SCREEN_SEEDS = {0: tuple(range(2_140_000, 2_140_016)),
                1: tuple(range(2_141_000, 2_141_016))}
GATE_CONFIRM_SEEDS = {0: tuple(range(2_142_000, 2_142_064)),
                      1: tuple(range(2_143_000, 2_143_064))}
FINAL_CONFIRM_SEEDS = {0: tuple(range(2_150_000, 2_150_128)),
                       1: tuple(range(2_151_000, 2_151_128))}
COURSE_ARMS = {
    "old_v19_episode_80_20": dict(kind="episode_mix", worker_stages=[None] * N_ENVS,
                                  current_stage=1, history_stages=[0], current_fraction=0.8),
    "v21_fixed_worker_step_25_75": dict(kind="fixed_worker_step_mix", worker_stages=[0, 1, 1, 1],
                                         current_stage=None, history_stages=[], current_fraction=None),
}
PPO_CONFIG = dict(learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                  ent_coef=0.006, vf_coef=0.5, n_steps=512, batch_size=128,
                  n_epochs=8, max_grad_norm=0.5, target_kl=None)
ARCH = dict(pi=[128, 128], vf=[128, 128], activation="Tanh", log_std_init=0.0)
CAPTURE_MAX_M = float(load_config()["capture_center_m"])


def factory(worker, fixed_stage):
    def build():
        return Monitor(AlgorithmV20Env(worker_id=worker, fixed_stage=fixed_stage))
    return build


def make_env(stages, seed):
    base = SubprocVecEnv([factory(i, stage) for i, stage in enumerate(stages)], start_method="spawn")
    base.seed(int(seed))
    return base


def rng_bundle(model, norm):
    model_rng = getattr(model, "np_random", None)
    model_numpy = (copy.deepcopy(model_rng.bit_generator.state)
                   if model_rng is not None and getattr(model_rng, "bit_generator", None) is not None else None)
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                model_numpy=model_numpy, model_numpy_available=model_numpy is not None,
                workers=norm.env_method("rng_snapshot"))


class StepAudit(BaseCallback):
    def __init__(self, allowed_stages, expected_stages=None):
        super().__init__()
        self.allowed_stages = set(map(int, allowed_stages))
        self.expected_stages = None if expected_stages is None else tuple(map(int, expected_stages))
        self.worker_steps = [0] * N_ENVS
        self.worker_stage_steps = [dict() for _ in range(N_ENVS)]
        self.episodes = [0] * N_ENVS
        self.outcomes = [dict(capture=0, collision=0, timeout=0, other=0) for _ in range(N_ENVS)]
        self.spawns = [[] for _ in range(N_ENVS)]
        self.reward_sum = {}
        self.reward_count = 0
        self.actions = []
        self.raw_clipped = 0

    def _on_step(self):
        actions = np.asarray(self.locals.get("actions", np.zeros((N_ENVS, 2))), dtype=float).reshape(-1, 2)
        self.actions.append(actions.copy())
        self.raw_clipped += int(np.count_nonzero(np.any(np.abs(actions) > 1.0 + 1e-8, axis=-1)))
        for i, info in enumerate(self.locals.get("infos", [])):
            self.worker_steps[i] += 1
            telemetry = info.get("algorithm_v20", {})
            stage = int(telemetry.get("lesson_stage", -1))
            if stage not in self.allowed_stages:
                raise RuntimeError(f"worker {i} sampled unallowed course {stage}")
            if self.expected_stages is not None and stage != self.expected_stages[i]:
                raise RuntimeError(f"worker {i} sampled course {stage}, expected {self.expected_stages[i]}")
            key = str(stage)
            self.worker_stage_steps[i][key] = self.worker_stage_steps[i].get(key, 0) + 1
            spawn = telemetry.get("spawn_record")
            if spawn and len(self.spawns[i]) < 2048:
                self.spawns[i].append(copy.deepcopy(spawn))
            for name, value in telemetry.get("reward_terms", {}).items():
                self.reward_sum[name] = self.reward_sum.get(name, 0.0) + float(value)
            self.reward_count += 1
            if self.locals.get("dones", [False] * N_ENVS)[i]:
                self.episodes[i] += 1
                outcome = str(info.get("outcome", "timeout") or "timeout")
                group = "capture" if outcome == "capture" else \
                    "collision" if outcome in ("red_collision", "target_contact", "blue_collision") else \
                    "timeout" if outcome == "timeout" else "other"
                self.outcomes[i][group] += 1
        return True

    def snapshot(self):
        counts = {}
        for row in self.worker_stage_steps:
            for stage, amount in row.items():
                counts[stage] = counts.get(stage, 0) + amount
        total = max(1, sum(counts.values()))
        actions = np.concatenate(self.actions, axis=0) if self.actions else np.zeros((0, 2))
        return dict(expected_worker_stages=self.expected_stages, worker_environment_steps=self.worker_steps,
            worker_stage_environment_steps=self.worker_stage_steps, aggregate_stage_environment_steps=counts,
            aggregate_stage_step_fractions={k: v / total for k, v in counts.items()},
            worker_completed_episodes=self.episodes, worker_episode_outcomes=self.outcomes,
            worker_spawn_records=self.spawns,
            raw_action_count=int(actions.shape[0]),
            raw_action_clip_fraction=float(self.raw_clipped / max(1, actions.shape[0])),
            raw_action_mean=actions.mean(axis=0).tolist() if len(actions) else [0., 0.],
            raw_action_std=actions.std(axis=0).tolist() if len(actions) else [0., 0.],
            reward_component_sums=self.reward_sum,
            reward_component_step_means={k: v / max(1, self.reward_count) for k, v in self.reward_sum.items()},
            reward_step_count=self.reward_count)


def save_checkpoint(model, norm, folder, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    model.save(folder / "model.zip")
    norm.save(folder / "vecnormalize.pkl")
    with (folder / "optimizer_state.pkl").open("wb") as f:
        pickle.dump(model.policy.optimizer.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
    with (folder / "rng_state.pkl").open("wb") as f:
        pickle.dump(rng_bundle(model, norm), f, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = dict(metadata, global_step=int(model.num_timesteps), optimizer=optimizer_summary(model),
                    normalizer=normalization_snapshot(norm),
                    files={p.name: sha(p) for p in folder.iterdir() if p.is_file()})
    save_json(folder / "metadata.json", metadata)
    return metadata


def eval_one(model, norm, seeds, stage, output):
    old_training, old_reward = norm.training, norm.norm_reward
    norm.training, norm.norm_reward = False, False
    try:
        return evaluate(model, norm, seeds, stage, deterministic=True, output=output)
    finally:
        norm.training, norm.norm_reward = old_training, old_reward


def best_pair_key(packet):
    a, b = packet["0"]["summary"], packet["1"]["summary"]
    return (min(a["capture_rate"], b["capture_rate"]),
            -max(a["collision_rate"], b["collision_rate"]),
            -max(a["timeout_rate"], b["timeout_rate"]),
            -max(a["stopped_fraction"] or 0., b["stopped_fraction"] or 0.))


def run_common_level0(seed):
    run = OUT / f"seed_{seed}"
    common_dir = run / "common_level0"
    common_dir.mkdir(parents=True, exist_ok=False)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    env = make_env([0] * N_ENVS, seed)
    norm = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
    model = PPO("MlpPolicy", norm, **PPO_CONFIG,
        policy_kwargs=dict(net_arch=dict(pi=ARCH["pi"], vf=ARCH["vf"]),
                           activation_fn=torch.nn.Tanh, log_std_init=ARCH["log_std_init"]),
        seed=seed, device="cpu", verbose=0)
    model.set_logger(configure(str(common_dir), ["csv"]))
    history, consecutive_passes = [], 0
    completed = 0
    try:
        while completed < COMMON_LEVEL0_STEPS:
            before = int(model.num_timesteps)
            audit = StepAudit({0}, [0] * N_ENVS)
            model.learn(BLOCK_STEPS, callback=audit, reset_num_timesteps=False)
            if int(model.num_timesteps) != before + BLOCK_STEPS:
                raise RuntimeError("Unexpected PPO transition count in common Level 0 training")
            completed += BLOCK_STEPS
            snap = audit.snapshot()
            cp = common_dir / f"step_{int(model.num_timesteps):07d}"
            meta = save_checkpoint(model, norm, cp, dict(
                algorithm_version="algorithm_v21", phase="fresh_random_init_common_level0",
                seed=seed, hardware_lock_sha256=LOCK_SHA, obs_dim=40, action_dim=2,
                control_hz=20, ppo=PPO_CONFIG, architecture=ARCH, rollout_audit=snap,
                course_workers=[0] * N_ENVS, actual_ppo_steps=completed,
                actor_privileged_state=False, teacher_used=False, bc_used=False,
                safety_shield=False, final_holdout_used=False))
            row = dict(step=completed, checkpoint=str(cp), rollout=snap,
                       ppo_metrics={k: float(v) for k, v in model.logger.name_to_value.items()
                                    if k.startswith("train/") and np.isfinite(v)},
                       action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                       action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                       metadata_files=meta["files"])
            if completed % CHECK_EVERY == 0:
                screen_path = cp / "screen_level_0.json"
                packet = eval_one(model, norm, SCREEN_SEEDS[0], 0, screen_path)
                row["screen_level_0"] = packet["summary"]
                passed = packet["summary"]["capture_rate"] >= .90 and \
                         packet["summary"]["collision_rate"] <= .05 and packet["summary"]["timeout_rate"] <= .05
                consecutive_passes = consecutive_passes + 1 if passed else 0
                row["consecutive_gate_screens"] = consecutive_passes
                row["gate_screen_pass"] = passed
            history.append(row)
            save_json(common_dir / "training_history.json", history)
            print(json.dumps(dict(seed=seed, phase="common_L0", steps=completed,
                actual_mix=snap["aggregate_stage_step_fractions"],
                screen=(row.get("screen_level_0") or {}).get("outcomes"),
                gate_streak=consecutive_passes), ensure_ascii=False), flush=True)
        # A separate screen supports promotion gating; it is not a final stage-confirmation set.
        gate_packet = eval_one(model, norm, GATE_CONFIRM_SEEDS[0], 0,
                               common_dir / "gate_screen_level_0_64.json")
        two_screens = consecutive_passes >= 2
        confirm_pass = gate_packet["summary"]["capture_rate"] >= .90 and \
                       gate_packet["summary"]["collision_rate"] <= .05 and \
                       gate_packet["summary"]["timeout_rate"] <= .05
        gate = dict(two_adjacent_16_episode_screens=two_screens,
                    independent_64_episode_gate=gate_packet["summary"],
                    independent_gate_pass=confirm_pass,
                    course_transition_allowed=bool(two_screens and confirm_pass),
                    gate_confirmation_seeds=list(GATE_CONFIRM_SEEDS[0]), final_holdout_used=False)
        save_json(common_dir / "level0_promotion_gate.json", gate)
        save_checkpoint(model, norm, common_dir / "final_common",
            dict(algorithm_version="algorithm_v21", phase="common_L0_end",
                seed=seed, hardware_lock_sha256=LOCK_SHA, obs_dim=40, action_dim=2,
                control_hz=20, ppo=PPO_CONFIG, architecture=ARCH,
                actor_privileged_state=False, teacher_used=False, bc_used=False,
                safety_shield=False, final_holdout_used=False, level0_gate=gate,
                actual_ppo_steps=completed))
        return dict(seed=seed, common_steps=completed, gate=gate,
                    checkpoint=str(common_dir / "final_common"), history=history)
    except Exception as exc:
        save_json(common_dir / "failed_attempt.json", dict(seed=seed, phase="common_L0",
            completed_steps=completed, model_num_timesteps=int(model.num_timesteps),
            exception_type=type(exc).__name__, exception=str(exc), hardware_lock_sha256=LOCK_SHA,
            final_holdout_used=False))
        raise
    finally:
        norm.close()


def make_branch_env(arm, seed, common):
    cfg = COURSE_ARMS[arm]
    env = make_env(cfg["worker_stages"], seed)
    norm = VecNormalize.load(str(Path(common) / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = True, True
    if cfg["kind"] == "episode_mix":
        response = norm.env_method("set_curriculum", 1, [0], .8)
        if len(response) != N_ENVS or any(int(row["worker_id"]) != i for i, row in enumerate(response)):
            norm.close()
            raise RuntimeError(f"v1.9 curriculum update failed to reach all workers: {response}")
    return norm


def run_arm(seed, arm, common_override=None):
    base = OUT / f"seed_{seed}" / arm
    base.mkdir(parents=True, exist_ok=False)
    common = Path(common_override) if common_override else OUT / f"seed_{seed}" / "common_level0" / "final_common"
    common_meta = json.loads((common / "metadata.json").read_text(encoding="utf-8"))
    common_steps = int(common_meta["global_step"])
    env = make_branch_env(arm, seed + (1 if arm.startswith("old_") else 2), common)
    try:
        live = env.env_method("audited_curriculum")
        if arm == "v21_fixed_worker_step_25_75":
            if [int(row["lesson_stage"]) for row in live] != [0, 1, 1, 1]:
                # fixed_stage is applied on each reset; lesson_stage is set during reset.
                pass
        model = PPO.load(str(common / "model.zip"), env=env, device="cpu")
        if int(model.num_timesteps) != common_steps or not model.policy.optimizer.state:
            raise RuntimeError("Fresh-seed common checkpoint did not restore global step/optimizer")
        obs = env.reset()
        model._last_obs = obs
        model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
        model._last_original_obs = env.get_original_obs()
        model.set_logger(configure(str(base), ["csv"]))
        config = dict(algorithm_version="algorithm_v21", phase="paired_random_init_course_comparison",
            seed=seed, arm=arm, course=COURSE_ARMS[arm], common_level0_checkpoint=str(common),
            common_level0_steps=common_steps, branch_steps=BRANCH_STEPS,
            starting_global_step=int(model.num_timesteps), optimizer_restored=True,
            vecnormalize_restored=True, actor_critic_optimizer_randomly_initialized_at_start=True,
            observation_dim=40, action_dim=2, control_hz=20, ppo=PPO_CONFIG, architecture=ARCH,
            hardware_lock_sha256=LOCK_SHA, shield=False, teacher=False, bc=False,
            actor_privileged_state=False, final_holdout_used=False,
            baseline_semantics="v1.9 set_curriculum(current=1, history=[0], current_fraction=0.8) per episode" if arm.startswith("old_")
                else "fixed worker stages [L0,L1,L1,L1] for exact 25/75 environment-step mix",
            physical_state_resume="fresh worker resets at branch boundary; live MuJoCo state not serialized")
        save_json(base / "config.json", config)
        histories = []
        best = None
        completed = 0
        try:
            # A zero-extra-step paired baseline is logged before either continuation.
            baseline = {}
            for stage in (0, 1):
                packet = eval_one(model, env, SCREEN_SEEDS[stage], stage, base / "step_0000000" / f"eval_level_{stage}.json")
                baseline[str(stage)] = packet
            initial_row = dict(branch_steps=0, global_step=int(model.num_timesteps), paired_dev={
                k: packet["summary"] for k, packet in baseline.items()}, checkpoint=str(common),
                actual_step_mix={}, rollout=None)
            histories.append(initial_row)
            best = (best_pair_key(baseline), common)
            save_json(base / "training_history.json", histories)
            while completed < BRANCH_STEPS:
                before = int(model.num_timesteps)
                expected = None if arm.startswith("old_") else COURSE_ARMS[arm]["worker_stages"]
                allowed = {0, 1}
                audit = StepAudit(allowed, expected)
                model.learn(BLOCK_STEPS, callback=audit, reset_num_timesteps=False)
                if int(model.num_timesteps) != before + BLOCK_STEPS:
                    raise RuntimeError("Unexpected transition count in fresh-seed course branch")
                completed += BLOCK_STEPS
                snap = audit.snapshot()
                step_dir = base / f"step_{int(model.num_timesteps):07d}"
                meta = save_checkpoint(model, env, step_dir, dict(
                    algorithm_version="algorithm_v21", phase="paired_random_init_course_comparison",
                    seed=seed, arm=arm, branch_steps=completed,
                    source_checkpoint=str(common), hardware_lock_sha256=LOCK_SHA,
                    observation_dim=40, action_dim=2, control_hz=20, ppo=PPO_CONFIG,
                    architecture=ARCH, rollout_audit=snap, safety_shield=False,
                    teacher_used=False, bc_used=False, actor_privileged_state=False,
                    final_holdout_used=False))
                paired = {}
                for stage in (0, 1):
                    packet = eval_one(model, env, SCREEN_SEEDS[stage], stage,
                        step_dir / f"eval_level_{stage}.json")
                    paired[str(stage)] = packet
                summary = {k: v["summary"] for k, v in paired.items()}
                candidate_key = best_pair_key(paired)
                if candidate_key > best[0]:
                    best = (candidate_key, step_dir)
                row = dict(branch_steps=completed, global_step=int(model.num_timesteps), rollout=snap,
                    ppo_metrics={k: float(v) for k, v in model.logger.name_to_value.items()
                                 if k.startswith("train/") and np.isfinite(v)},
                    action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                    action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
                    paired_dev=summary, checkpoint=str(step_dir), checkpoint_files=meta["files"])
                histories.append(row)
                save_json(base / "training_history.json", histories)
                print(json.dumps(dict(seed=seed, arm=arm, branch_steps=completed,
                    actual_step_mix=snap["aggregate_stage_step_fractions"],
                    dev={k:{"capture":v["capture_rate"],"collision":v["collision_rate"],"timeout":v["timeout_rate"]}
                         for k,v in summary.items()}), ensure_ascii=False), flush=True)
            selected_dir = base / "selected_checkpoint"
            shutil.copytree(best[1], selected_dir)
            selection = dict(seed=seed, arm=arm, selected_source=str(best[1]),
                selected_checkpoint=str(selected_dir), selection_score=list(best[0]),
                selection_rule="maximize worst-course capture, then minimize worst-course collision, timeout and stopped fraction",
                screens_used_for_selection={"L0":list(SCREEN_SEEDS[0]),"L1":list(SCREEN_SEEDS[1])},
                final_holdout_used=False)
            save_json(base / "selected_checkpoint.json", selection)
            return dict(seed=seed, arm=arm, common_steps=COMMON_LEVEL0_STEPS,
                branch_steps=completed, actual_step_mix=histories[-1]["rollout"]["aggregate_stage_step_fractions"],
                selected_checkpoint=str(selected_dir), selection_score=list(best[0]))
        except Exception as exc:
            actual_branch = max(0, int(model.num_timesteps) - common_steps)
            committed = sum(1 for p in base.glob("step_*") if p.is_dir() and (p/"metadata.json").is_file()) * BLOCK_STEPS
            save_json(base / "failed_attempt.json", dict(seed=seed, arm=arm, phase="course_branch",
                actual_branch_interactions=actual_branch, complete_checkpoint_interactions=committed,
                exception_type=type(exc).__name__, exception=str(exc), hardware_lock_sha256=LOCK_SHA,
                final_holdout_used=False))
            raise
    finally:
        env.close()


def wilson(successes, n, z=1.959963984540054):
    p = successes / n
    den = 1 + z*z/n
    centre = (p + z*z/(2*n)) / den
    half = z * ((p*(1-p)/n + z*z/(4*n*n))**.5) / den
    return [max(0., centre-half), min(1., centre+half)]


def final_confirm(seed, arm, checkpoint):
    model = PPO.load(Path(checkpoint) / "model.zip", device="cpu")
    env = make_env(COURSE_ARMS[arm]["worker_stages"], seed + (11 if arm.startswith("old_") else 12))
    norm = VecNormalize.load(str(Path(checkpoint) / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = False, False
    if arm.startswith("old_"):
        norm.env_method("set_curriculum", 1, [0], .8)
    result = {}
    try:
        for stage in (0, 1):
            packet = evaluate(model, norm, FINAL_CONFIRM_SEEDS[stage], stage, deterministic=True,
                output=Path(checkpoint).parent / f"final_confirmation_level_{stage}.json")
            s = packet["summary"]
            result[str(stage)] = dict(summary=s, episodes=packet["episodes"],
                capture_wilson95=wilson(s["captures"], FINAL_CONFIRM_N),
                collision_wilson95=wilson(s["collisions"], FINAL_CONFIRM_N),
                timeout_wilson95=wilson(s["timeouts"], FINAL_CONFIRM_N))
    finally:
        norm.close()
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    lock_path = ROOT / "outputs" / "hardware_v11" / "final_hardware_lock.json"
    actual_lock = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    if actual_lock != LOCK_SHA:
        raise RuntimeError(f"Hardware lock hash mismatch: {actual_lock}")
    overall = dict(version="algorithm_v21_crossseed", hardware_lock_sha256=actual_lock,
        training_seeds=list(TRAINING_SEEDS), course_arms=COURSE_ARMS,
        ppo=PPO_CONFIG, architecture=ARCH, common_level0_steps=COMMON_LEVEL0_STEPS,
        branch_steps_per_arm=BRANCH_STEPS, final_confirmation_episodes_per_seed_course=FINAL_CONFIRM_N,
        actor_privileged_state=False, shield=False, teacher=False, bc=False, final_holdout_used=False,
        physical_state_resume="all branch boundaries reset MuJoCo environments; no bitwise physical-state continuation")
    save_json(OUT / "experiment_config.json", overall)
    gates, branches = [], []
    for seed in TRAINING_SEEDS:
        gate = run_common_level0(seed)
        gates.append({k:v for k,v in gate.items() if k!="history"})
        if not gate["gate"]["course_transition_allowed"]:
            print(json.dumps(dict(seed=seed, status="LEVEL0_GATE_NOT_PASSED; course arms skipped",
                gate=gate["gate"]), ensure_ascii=False), flush=True)
            continue
        for arm in COURSE_ARMS:
            branches.append(run_arm(seed, arm))
    save_json(OUT / "promotion_gates.json", gates)
    save_json(OUT / "branch_runs.json", branches)

    confirmations = []
    # Configuration and selected checkpoints are locked before these new stage-confirmation seeds are used.
    for branch in branches:
        confirmations.append(dict(seed=branch["seed"], arm=branch["arm"],
            selected_checkpoint=branch["selected_checkpoint"],
            courses=final_confirm(branch["seed"], branch["arm"], branch["selected_checkpoint"])))
    save_json(OUT / "final_stage_confirmations.json", dict(
        episodes_per_candidate_seed_course=FINAL_CONFIRM_N,
        seeds={str(k):list(v) for k,v in FINAL_CONFIRM_SEEDS.items()},
        model_selection_locked_before_confirmation=True,
        final_holdout_used=False, candidates=confirmations))
    total_common = sum(g["common_steps"] for g in gates)
    total_branch = sum(b["branch_steps"] for b in branches)
    summary = dict(status="COMPLETE", seeds=gates, branches=branches,
        new_random_initialization_common_steps=total_common,
        new_random_initialization_branch_steps=total_branch,
        total_new_random_initialization_ppo_interactions=total_common+total_branch,
        final_confirmations="completed" if branches else "not_run_no_passed_level0_seed",
        final_holdout_used=False)
    save_json(OUT / "completed.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("seeds","branches")}, ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
