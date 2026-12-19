"""Matched PPO configuration pilots and fresh-initialized progressive PPO runs."""
import argparse
import hashlib
import json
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

from algorithm_v12.diagnose import freeze, save
from algorithm_v19.env import ProgressivePPOEnv, STAGES
from algorithm_v19.evaluate import evaluate, selection_key
from envs.config import load_config
from hardware_v11.smoke import hashes as hardware_hashes
from scripts.train_hardware_v11 import digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v19"
N_ENVS = 4
PILOT_SEEDS = (919001, 919101)
FORMAL_SEEDS = (919201, 919301, 919401)
SCREEN_SEEDS = tuple(range(925001, 925017))
SELECT_SEEDS = tuple(range(926001, 926065))
CONFIRM_SEEDS = tuple(range(927001, 927065))
ARCH = {"net_arch": {"pi": [128, 128], "vf": [128, 128],
        "activation_fn": torch.nn.Tanh, "log_std_init": 0.0}}
ORIGINAL = dict(learning_rate=3e-4, gamma=.99, gae_lambda=.95, clip_range=.2,
    ent_coef=.006, vf_coef=.5, n_steps=512, batch_size=128, n_epochs=8,
    max_grad_norm=.5, target_kl=None)
CANDIDATE = dict(learning_rate=1e-4, gamma=.99, gae_lambda=.95, clip_range=.15,
    ent_coef=.001, vf_coef=.5, n_steps=1024, batch_size=256, n_epochs=8,
    max_grad_norm=.5, target_kl=.01)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def update_progress(seed, **fields):
    path = OUT/"CURRICULUM_PROGRESS.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = dict(version="algorithm_v19", hardware_lock_sha256=freeze(), holdout_used=False,
                    formal_seeds={}, stages={str(i): {"name": v["name"], "status": "PENDING"}
                                             for i,v in STAGES.items()})
    current = data["formal_seeds"].setdefault(str(seed), {})
    current.update(fields)
    passed = set(map(int, current.get("passed_stages", [])))
    live = current.get("current_stage")
    for stage_id, stage in data["stages"].items():
        per_seed = stage.setdefault("per_seed", {})
        if int(stage_id) in passed:
            per_seed[str(seed)] = "PASSED"
        elif live is not None and int(stage_id) == int(live):
            per_seed[str(seed)] = "IN_PROGRESS"
        elif live is not None and int(stage_id) < int(live):
            per_seed[str(seed)] = "PASSED" if int(stage_id) in passed else "REGRESSED_OR_UNVERIFIED"
        else:
            per_seed.setdefault(str(seed), "PENDING")
    save(path, data)


def write_experiment_lock():
    lock_path = OUT/"EXPERIMENT_LOCK.json"
    source_files = [ROOT/"algorithm_v19"/name for name in
                    ("env.py", "evaluate.py", "train.py", "viewer.py", "__init__.py")]
    config_files = [ROOT/"configs"/"environment_config.yaml", ROOT/"configs"/"ppo.json",
                    OUT/"PPO_HYPERPARAMETERS.yaml"]
    packet = dict(algorithm_version="algorithm_v19", hardware_lock_sha256=freeze(),
        hardware_sources=hardware_hashes(), source_files={p.relative_to(ROOT).as_posix(): sha(p) for p in source_files},
        config_files={p.relative_to(ROOT).as_posix(): sha(p) for p in config_files},
        locked_constants=dict(observation_dim=40, action_dim=2, control_hz=20, safety_shield=False,
                             holdout_used=False),
        bc_used_as_initialization=False, teacher_used_in_rollout=False)
    if lock_path.is_file():
        old = json.loads(lock_path.read_text(encoding="utf-8"))
        if old != packet:
            raise RuntimeError("Experiment source/config lock changed after first v1.9 training run")
    else:
        save(lock_path, packet)
    return packet


def checkpoint_index(run, folder, stage, passed):
    save(run/"checkpoint_index.json", dict(latest=str(folder), step=int(folder.name[-7:])
        if folder.name[-7:].isdigit() else None, current_stage=int(stage), passed_stages=list(passed)))
    save(run/"curriculum_state.json", dict(current_stage=int(stage), passed_stages=list(passed),
        current_fraction=.8 if passed else 1.0))


def confirmation_seeds(stage, step):
    # Fresh confirmation scenes per course/checkpoint; no holdout split is referenced.
    start = 940000 + int(stage)*100000 + (int(step)//4096)*100
    return tuple(range(start, start+64))


def factory(worker_id):
    def build():
        return Monitor(ProgressivePPOEnv(worker_id=worker_id))
    return build


def make_env(seed, stage=0, history=()):
    base = SubprocVecEnv([factory(i) for i in range(N_ENVS)], start_method="spawn")
    base.seed(int(seed))
    norm = VecNormalize(base, norm_obs=True, norm_reward=True, clip_obs=10.)
    norm.env_method("set_curriculum", int(stage), list(history), .8 if history else 1.)
    return norm


def make_base_env(seed):
    base = SubprocVecEnv([factory(i) for i in range(N_ENVS)], start_method="spawn")
    base.seed(int(seed))
    return base


class StepAudit(BaseCallback):
    def __init__(self):
        super().__init__()
        self.worker_stage_steps = [dict() for _ in range(N_ENVS)]
        self.raw_action_count = 0
        self.raw_action_clipped = 0
        self.action_sum = np.zeros(2, dtype=np.float64)
        self.action_sq_sum = np.zeros(2, dtype=np.float64)

    def _on_step(self):
        actions = np.asarray(self.locals.get("actions", np.zeros((N_ENVS, 2))))
        self.raw_action_count += int(actions.shape[0])
        self.raw_action_clipped += int(np.count_nonzero(np.any(np.abs(actions) > 1.+1e-8, axis=-1)))
        self.action_sum += actions.sum(axis=0)
        self.action_sq_sum += (actions*actions).sum(axis=0)
        for i, info in enumerate(self.locals.get("infos", [])):
            state = info.get("algorithm_v19")
            if state:
                key = str(state["lesson_stage"])
                self.worker_stage_steps[i][key] = self.worker_stage_steps[i].get(key, 0) + 1
        return True

    def snapshot(self):
        count = max(1, self.raw_action_count)
        mean = self.action_sum/count
        std = np.sqrt(np.maximum(self.action_sq_sum/count-mean*mean, 0.))
        return dict(worker_stage_steps=self.worker_stage_steps, raw_action_count=self.raw_action_count,
            raw_action_clip_fraction=self.raw_action_clipped/count,
            raw_action_mean=mean.tolist(), raw_action_std=std.tolist())


def set_env_curriculum(norm, model, stage, history):
    current_fraction = .8 if history else 1.0
    response = norm.env_method("set_curriculum", int(stage), list(history), current_fraction)
    if response != [dict(worker_id=i, current_stage=int(stage), history_stages=list(history),
                         current_fraction=current_fraction) for i in range(N_ENVS)]:
        # Key ordering is irrelevant; compare worker values below for better error evidence.
        if [r["current_stage"] for r in response] != [stage]*N_ENVS:
            raise RuntimeError(f"Course setter did not reach every worker: {response}")
    obs = norm.reset()
    model._last_obs = obs
    model._last_episode_starts = np.ones(N_ENVS, dtype=bool)
    model._last_original_obs = norm.get_original_obs()
    actual = norm.env_method("audited_curriculum")
    allowed = {int(stage), *map(int, history)}
    if len(actual) != N_ENVS or any(row["current_stage"] != stage or row["lesson_stage"] not in allowed
                                     for row in actual):
        raise RuntimeError(f"Worker curriculum mismatch after reset: {actual}")
    return actual


def save_bundle(model, norm, folder, *, arm, seed, stage, history, step, params, audit=None):
    folder.mkdir(parents=True, exist_ok=False)
    model.save(folder/"model.zip")
    norm.save(folder/"vecnormalize.pkl")
    meta = dict(algorithm_version="algorithm_v19", kind=arm, seed=int(seed), steps=int(step),
        current_stage=int(stage), history_stages=list(history), current_fraction=.8 if history else 1.,
        environment=load_config(), course=STAGES[int(stage)], observation_shape=[40], action_shape=[2],
        hardware_lock_sha256=freeze(), hardware_sources=hardware_hashes(), ppo=params,
        architecture={"pi": [128,128], "vf": [128,128], "activation": "Tanh",
                      "log_std_init": 0.0, "initial_action_std": 1.0},
        safety_shield=False, bc_initialized=False, teacher_actions=False, privileged_actor_state=False,
        final_holdout_used=False, rollout_audit=audit,
        files={"model.zip": sha(folder/"model.zip"), "vecnormalize.pkl": sha(folder/"vecnormalize.pkl")})
    save(folder/"metadata.json", meta)


def normalized_metrics(model):
    with torch.no_grad():
        log_std = model.policy.log_std.detach().cpu().numpy()
    return dict(action_std=np.exp(log_std).reshape(-1).tolist(), action_log_std=log_std.reshape(-1).tolist(),
        num_timesteps=int(model.num_timesteps), n_updates=int(model._n_updates))


def pilot(arm, seed, steps=8192):
    if arm not in ("original", "candidate"):
        raise ValueError(arm)
    params = dict(ORIGINAL if arm == "original" else CANDIDATE)
    target = OUT/"pilots"/arm/f"seed_{seed}"
    if (target/"completed.json").is_file():
        print(f"pilot already complete: {target}", flush=True); return
    if target.exists():
        raise FileExistsError(f"Refusing ambiguous partial pilot output: {target}")
    target.mkdir(parents=True)
    norm = make_env(seed, 0)
    try:
        obs = norm.reset()
        spawn = norm.env_method("audited_curriculum")
        if len(spawn) != N_ENVS or any(r["obstacle_count"] != 0 for r in spawn):
            raise RuntimeError(f"Pilot workers failed L0 reset: {spawn}")
        model = PPO("MlpPolicy", norm, policy_kwargs=ARCH, seed=seed, device="cpu", **params)
        model.set_logger(configure(str(target), ["csv"]))
        model._last_obs = obs; model._last_episode_starts = np.ones(N_ENVS, bool)
        model._last_original_obs = norm.get_original_obs()
        history = []
        for checkpoint_step in range(4096, steps+1, 4096):
            audit = StepAudit()
            model.learn(checkpoint_step-model.num_timesteps, callback=audit, reset_num_timesteps=False)
            folder = target/f"step_{model.num_timesteps:07d}"
            save_bundle(model, norm, folder, arm=arm, seed=seed, stage=0, history=[],
                        step=model.num_timesteps, params=params, audit=audit.snapshot())
            row = dict(arm=arm, seed=seed, step=model.num_timesteps, stage=0,
                live_workers=norm.env_method("audited_curriculum"), rollout=audit.snapshot(),
                ppo_metrics={k: float(v) for k,v in model.logger.name_to_value.items()
                    if k.startswith("train/") and np.isfinite(v)}, action_distribution=normalized_metrics(model))
            if checkpoint_step == steps:
                norm.training=False; norm.norm_reward=False
                dev = evaluate(model, norm, SCREEN_SEEDS, 0,
                    output=folder/f"dev_{len(SCREEN_SEEDS)}.json")
                norm.training=True; norm.norm_reward=True
                row["dev"] = dev["summary"]
            history.append(row)
            save(target/"history.json", history)
            print(f"pilot {arm} seed={seed} step={model.num_timesteps} "
                  f"dev={row.get('dev',{}).get('capture_rate','pending')}", flush=True)
        save(target/"completed.json", dict(arm=arm,seed=seed,steps=int(model.num_timesteps),
            result=history[-1].get("dev"),checkpoint=str(target/f"step_{model.num_timesteps:07d}")))
    finally:
        norm.close()


def run_formal(seed, params, budget=65536):
    run = OUT/"formal"/f"seed_{seed}"
    if (run/"completed.json").is_file():
        print(f"formal run already complete: {run}", flush=True); return
    run.mkdir(parents=True, exist_ok=True)
    contents_before = list(run.iterdir())
    config = dict(seed=int(seed), n_envs=N_ENVS, ppo=params,
        architecture={"actor": [128,128], "critic": [128,128], "activation": "Tanh",
                      "initial_action_std": 1.0}, observation=[40], action=[2], control_hz=20,
        curriculum=STAGES, history_mix="80% current, 20% uniformly sampled previously passed lessons",
        initial_budget=int(budget), hardware_lock_sha256=freeze(), final_holdout_used=False)
    config_path = run/"config.json"
    if config_path.exists():
        prior_config = json.loads(config_path.read_text(encoding="utf-8"))
        if prior_config["seed"] != seed or prior_config["ppo"] != params:
            raise RuntimeError("Refusing to resume formal run with a changed seed or PPO configuration")
    else:
        if contents_before:
            raise FileExistsError(f"Refusing ambiguous partial formal run: {run}")
        save(config_path, config)
    index_path = run/"checkpoint_index.json"
    resuming = index_path.is_file()
    history_path = run/"training_history.json"
    history_rows = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    if resuming:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        resume_bundle = Path(index["latest"])
        base = make_base_env(seed + int(index.get("step") or 0))
        norm = VecNormalize.load(resume_bundle/"vecnormalize.pkl", base)
        norm.training=True; norm.norm_reward=True
        model = PPO.load(resume_bundle/"model.zip", env=norm, device="cpu")
        model.set_logger(configure(str(run), ["csv"]))
        state_path = run/"curriculum_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else json.loads(
            (resume_bundle/"metadata.json").read_text(encoding="utf-8"))
        course = int(state.get("current_stage", 0))
        passed = list(state.get("passed_stages", []))
        set_env_curriculum(norm,model,course,passed)
        latest_row = history_rows[-1] if history_rows else {}
        stage_samples = latest_row.get("cumulative_worker_stage_steps", [dict() for _ in range(N_ENVS)])
        if len(stage_samples) != N_ENVS: stage_samples = [dict() for _ in range(N_ENVS)]
        best_by_stage = {}
        for row in history_rows:
            if row.get("screen_dev") and row.get("checkpoint"):
                key = selection_key(row["screen_dev"])
                sid = str(row.get("stage_at_checkpoint", row.get("current_stage", 0)))
                if sid not in best_by_stage or key > best_by_stage[sid][0]:
                    best_by_stage[sid] = (key, Path(row["checkpoint"]))
        best_key, best_checkpoint = best_by_stage.get(str(course), (None, None))
        prior_screens = [r["screen_dev"] for r in history_rows
                         if r.get("screen_dev") and int(r.get("stage_at_checkpoint",r.get("current_stage",0)))==course]
        recent_scores = prior_screens[-3:]
    else:
        if any(path.name != "config.json" for path in run.iterdir()):
            raise FileExistsError(f"Refusing ambiguous partial formal run without checkpoint index: {run}")
        norm = make_env(seed, 0)
        model = None
        course = 0; passed = []; best_key = None; best_checkpoint = None
        best_by_stage = {}; recent_scores = []
        stage_samples = [dict() for _ in range(N_ENVS)]
    stable_bad = 0; consecutive = 0; rollback_stopped = False
    try:
        if not resuming:
            obs = norm.reset()
            model = PPO("MlpPolicy", norm, policy_kwargs=ARCH, seed=seed, device="cpu", **params)
            model.set_logger(configure(str(run), ["csv"]))
            model._last_obs = obs; model._last_episode_starts = np.ones(N_ENVS, bool)
            model._last_original_obs = norm.get_original_obs()
        # Every 4096 global interactions is a complete model+Adam+VecNormalize snapshot.
        while model.num_timesteps < budget:
            target = min(budget, model.num_timesteps+4096)
            if target-model.num_timesteps < 4096:
                raise RuntimeError("Budget must align to a 4096-step four-worker rollout block")
            audit = StepAudit()
            started = time.perf_counter()
            model.learn(target-model.num_timesteps, callback=audit, reset_num_timesteps=False)
            if model.num_timesteps != target:
                raise RuntimeError(f"Unexpected global interactions {model.num_timesteps} != {target}")
            folder = run/f"step_{model.num_timesteps:07d}"
            workers = norm.env_method("audited_curriculum")
            for worker, counts in enumerate(audit.worker_stage_steps):
                for lesson, count in counts.items():
                    stage_samples[worker][lesson] = stage_samples[worker].get(lesson, 0) + int(count)
            save_bundle(model,norm,folder,arm="random_init_standard_ppo",seed=seed,stage=course,
                history=passed,step=model.num_timesteps,params=params,audit=audit.snapshot())
            checkpoint_index(run,folder,course,passed)
            ppo_metrics = {k: float(v) for k,v in model.logger.name_to_value.items()
                           if k.startswith("train/") and np.isfinite(v)}
            row = dict(seed=seed, step=model.num_timesteps, current_stage=course,
                stage_at_checkpoint=course, checkpoint=str(folder),
                passed_stages=list(passed), workers=workers, rollout=audit.snapshot(),
                cumulative_worker_stage_steps=stage_samples,
                ppo_metrics=ppo_metrics, action_distribution=normalized_metrics(model),
                seconds=time.perf_counter()-started)
            if model.num_timesteps % 8192 == 0:
                norm.training=False; norm.norm_reward=False
                screen = evaluate(model,norm,SCREEN_SEEDS,course,
                    output=folder/f"dev_screen_{len(SCREEN_SEEDS)}.json")
                row["screen_dev"] = screen["summary"]
                for old_stage in passed:
                    old = evaluate(model,norm,SCREEN_SEEDS,old_stage,
                        output=folder/f"retention_stage_{old_stage}_screen.json")
                    row.setdefault("retention_screen", {})[str(old_stage)] = old["summary"]
                norm.training=True; norm.norm_reward=True
                key = selection_key(screen["summary"])
                if best_key is None or key > best_key:
                    best_key, best_checkpoint = key, folder
                    best_by_stage[str(course)] = (key, folder)
                if len(SCREEN_SEEDS) >= 16:
                    recent_scores.append(screen["summary"])
                    recent_scores = recent_scores[-3:]
                # Promotion gate: 16-episode screen -> 64 selection and 64 independent
                # confirmation episodes, then repeat a passing gate at the next checkpoint.
                threshold = .90 if course <= 2 else .85
                retention_pass = all(
                    row.get("retention_screen", {}).get(str(old), {}).get("capture_rate", 0.) >=
                    (.90 if old <= 2 else .85)
                    and row.get("retention_screen", {}).get(str(old), {}).get("collision_rate", 1.) <= .05
                    for old in passed)
                gate = (screen["summary"]["capture_rate"] >= threshold
                        and screen["summary"]["collision_rate"] <= .05 and retention_pass)
                if gate:
                    norm.training=False; norm.norm_reward=False
                    selected = evaluate(model,norm,SELECT_SEEDS,course,
                        output=folder/f"dev_selection_{len(SELECT_SEEDS)}.json")
                    confirm_ids = confirmation_seeds(course, model.num_timesteps)
                    confirmed = evaluate(model,norm,confirm_ids,course,
                        output=folder/f"dev_confirmation_{len(confirm_ids)}.json")
                    retention_full = {}
                    for old in passed:
                        old_selected = evaluate(model,norm,SELECT_SEEDS,old,
                            output=folder/f"retention_stage_{old}_selection_{len(SELECT_SEEDS)}.json")
                        old_confirm_ids = confirmation_seeds(old,model.num_timesteps)
                        old_confirmed = evaluate(model,norm,old_confirm_ids,old,
                            output=folder/f"retention_stage_{old}_confirmation_{len(old_confirm_ids)}.json")
                        retention_full[str(old)] = dict(selection=old_selected["summary"],
                            confirmation=old_confirmed["summary"], seeds_selection=list(SELECT_SEEDS),
                            seeds_confirmation=list(old_confirm_ids))
                    norm.training=True; norm.norm_reward=True
                    gate = (selected["summary"]["capture_rate"] >= threshold
                            and selected["summary"]["collision_rate"] <= .05
                            and confirmed["summary"]["capture_rate"] >= threshold
                            and confirmed["summary"]["collision_rate"] <= .05
                            and all(v["selection"]["capture_rate"] >= (.90 if int(k)<=2 else .85)
                                and v["selection"]["collision_rate"] <= .05
                                and v["confirmation"]["capture_rate"] >= (.90 if int(k)<=2 else .85)
                                and v["confirmation"]["collision_rate"] <= .05
                                for k,v in retention_full.items()))
                    row["promotion_gate"] = dict(selection=selected["summary"],
                        confirmation=confirmed["summary"], passed=bool(gate),
                        retention=retention_full, seeds_selection=list(SELECT_SEEDS),
                        seeds_confirmation=list(confirm_ids))
                consecutive = consecutive+1 if gate else 0
                if consecutive >= 2 and course < 7:
                    # Promote this seed only; sample the new lesson immediately on every worker.
                    passed.append(course); course += 1; consecutive = 0
                    worker_state = set_env_curriculum(norm,model,course,passed)
                    row["curriculum_promotion"] = dict(new_stage=course, passed_stages=list(passed),
                        worker_state=worker_state, global_step=model.num_timesteps)
                    transition_folder = run/f"transition_to_level_{course}_step_{model.num_timesteps:07d}"
                    save_bundle(model,norm,transition_folder,arm="random_init_standard_ppo",seed=seed,
                        stage=course,history=passed,step=model.num_timesteps,params=params,
                        audit=audit.snapshot())
                    checkpoint_index(run,transition_folder,course,passed)
                    best_key, best_checkpoint = None, None
                    recent_scores = []; stable_bad = 0
                # Research stop/rollback rule: 3 consecutive screened checkpoints below
                # the best capture rate by >=20pp or with >=20pp more collisions.
                current_best = best_by_stage.get(str(course), (None, None))[1]
                if len(recent_scores) == 3 and current_best is not None:
                    best_checkpoint = current_best
                    best_meta = json.loads((best_checkpoint/"dev_screen_16.json").read_text(encoding="utf-8"))["summary"]
                    bad = all(s["capture_rate"] <= best_meta["capture_rate"]-.20
                              or s["collision_rate"] >= best_meta["collision_rate"]+.20
                              for s in recent_scores)
                    stable_bad = stable_bad+1 if bad else 0
                    if stable_bad >= 1 and best_checkpoint != folder:
                        actual_step = int(model.num_timesteps)
                        meta = json.loads((best_checkpoint/"metadata.json").read_text(encoding="utf-8"))
                        norm.close()
                        norm = VecNormalize.load(best_checkpoint/"vecnormalize.pkl", make_base_env(seed+actual_step))
                        norm.training=True; norm.norm_reward=True
                        model = PPO.load(best_checkpoint/"model.zip", env=norm, device="cpu")
                        model.set_logger(configure(str(run), ["csv"]))
                        # Include already-spent branch transitions in the global budget.
                        model.num_timesteps = actual_step
                        course = int(meta["current_stage"]); passed = list(meta["history_stages"])
                        restored_workers = set_env_curriculum(norm,model,course,passed)
                        rollback_folder = run/f"rollback_restored_step_{actual_step:07d}"
                        save_bundle(model,norm,rollback_folder,arm="rollback_restored_complete_bundle",seed=seed,
                            stage=course,history=passed,step=actual_step,params=params,audit=None)
                        checkpoint_index(run,rollback_folder,course,passed)
                        row["rollback_trigger"] = dict(reason="3 consecutive screens regressed >=20pp",
                            source_checkpoint=str(best_checkpoint), restored_checkpoint=str(rollback_folder),
                            restored_global_step=actual_step,
                            restored_model_optimizer_sha256=sha(rollback_folder/"model.zip"),
                            restored_vecnormalize_sha256=sha(rollback_folder/"vecnormalize.pkl"),
                            worker_state=restored_workers)
                        save(run/"rollback_record.json", row["rollback_trigger"])
                        history_rows.append(row); save(history_path,history_rows)
                        update_progress(seed, actual_ppo_steps=actual_step, current_stage=course,
                            passed_stages=list(passed), latest_checkpoint=str(rollback_folder),
                            rollback=row["rollback_trigger"], cumulative_worker_stage_steps=stage_samples)
                        rollback_stopped = True
                        break
            history_rows.append(row)
            save(run/"training_history.json",history_rows)
            current_index = json.loads(index_path.read_text(encoding="utf-8"))
            update_progress(seed, actual_ppo_steps=int(model.num_timesteps), current_stage=int(course),
                passed_stages=list(passed), latest_checkpoint=current_index["latest"],
                cumulative_worker_stage_steps=stage_samples,
                latest_screen=row.get("screen_dev"), last_update=normalized_metrics(model))
            print(f"formal seed={seed} step={model.num_timesteps} stage={course} "
                  f"screen={row.get('screen_dev',{}).get('capture_rate','pending')}",flush=True)
        if best_checkpoint is None:
            current_index = json.loads(index_path.read_text(encoding="utf-8"))
            best_checkpoint = Path(current_index["latest"])
        if best_checkpoint.exists():
            selected_dir = run/"best_model"
            if selected_dir.exists(): shutil.rmtree(selected_dir)
            shutil.copytree(best_checkpoint,selected_dir)
        run_state = dict(seed=seed,actual_ppo_steps=int(model.num_timesteps),
            highest_course=course,passed_stages=passed,best_checkpoint=str(best_checkpoint),
            best_checkpoint_is_promotion_confirmed=bool(any("promotion_gate" in r and r["promotion_gate"]["passed"]
                                                           for r in history_rows)),
            final_holdout_used=False,rollback=bool((run/"rollback_record.json").exists()))
        if rollback_stopped:
            save(run/"run_state.json",dict(status="ROLLED_BACK_AND_STOPPED; resumable from checkpoint_index",**run_state))
        else:
            save(run/"completed.json",run_state)
    finally:
        norm.close()


def select_pilot():
    packets = {}
    for arm in ("original", "candidate"):
        for seed in PILOT_SEEDS:
            path = OUT/"pilots"/arm/f"seed_{seed}"/"completed.json"
            if not path.is_file():
                raise FileNotFoundError(f"Pilot incomplete: {path}")
            packets.setdefault(arm, []).append(json.loads(path.read_text(encoding="utf-8")))
    scores = {}
    for arm, rows in packets.items():
        valid = [r["result"] for r in rows if r.get("result")]
        if len(valid) != len(PILOT_SEEDS):
            raise RuntimeError(f"Missing pilot development results for {arm}")
        scores[arm] = dict(mean_capture=float(np.mean([r["capture_rate"] for r in valid])),
            mean_collision=float(np.mean([r["collision_rate"] for r in valid])),
            mean_timeout=float(np.mean([r["timeout_rate"] for r in valid])),
            mean_stopped=float(np.mean([r["stopped_fraction"] for r in valid])),
            per_seed=valid)
    # Exploratory matched screen only. A tie retains the predeclared user candidate;
    # this choice does not assert it is better and fresh formal seeds remain required.
    chosen = "candidate" if (scores["candidate"]["mean_capture"],-scores["candidate"]["mean_collision"],
        -scores["candidate"]["mean_timeout"],-scores["candidate"]["mean_stopped"]) >= (
        scores["original"]["mean_capture"],-scores["original"]["mean_collision"],
        -scores["original"]["mean_timeout"],-scores["original"]["mean_stopped"]) else "original"
    result = dict(selected_arm=chosen, selected_params=CANDIDATE if chosen=="candidate" else ORIGINAL,
        selection_rule="paired 16-seed exploratory dev: capture, collision, timeout, then stopped fraction",
        claims_candidate_superiority=False, scores=scores, seeds=list(PILOT_SEEDS), holdout_used=False)
    save(OUT/"pilot_config_selection.json",result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("pilot","select","formal"))
    parser.add_argument("--arm",choices=("original","candidate"))
    parser.add_argument("--seed",type=int)
    parser.add_argument("--steps",type=int,default=8192)
    args=parser.parse_args()
    torch.set_num_threads(1)
    write_experiment_lock()
    if args.phase=="pilot":
        if args.arm is None or args.seed is None: parser.error("pilot requires --arm and --seed")
        pilot(args.arm,args.seed,args.steps)
    elif args.phase=="select":
        print(json.dumps(select_pilot(),indent=2),flush=True)
    else:
        selection=json.loads((OUT/"pilot_config_selection.json").read_text(encoding="utf-8"))
        params=selection["selected_params"]
        seeds=[args.seed] if args.seed is not None else list(FORMAL_SEEDS)
        for seed in seeds:
            run_formal(seed,params)


if __name__=="__main__":
    main()
