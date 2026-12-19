"""One-factor asymmetric actor-critic PPO branch from a locked pure-PPO source.

This runner changes only the training critic input. The actor keeps its existing
40D normalized input and 2D continuous action. Privileged values never reach the
actor extractor or deployment artifact.
"""
from __future__ import annotations

import argparse, copy, hashlib, json, os, pickle, random, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from project_autonomy.asymmetric_ppo import AsymmetricObsEnv, AsymmetricActorCriticPolicy, AsymmetricReferenceKLPPO, actor_mean, transfer_actor, PRIVILEGED_FIELDS
from project_autonomy.env import ProjectAutonomyEnv
from project_autonomy.frozen_candidate_screen import ROOT, LOCK_SHA
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256

SOURCE = ROOT / "outputs/project_autonomy/training/L5/v27_20261130_155459_L5_chunk004_from000589824/checkpoints/step_000606208"
OUT = ROOT / "outputs/algorithm_v40/asymmetric_l5_step606208"
STATE_PATH = ROOT / "PROJECT_STATE.json"
STAGE = 5
STAGES = [5, 5, 5, 4]
BLOCK = 8192
N_ENVS = 4


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def env_factory(worker: int, stage: int):
    def build():
        base = Monitor(ProjectAutonomyEnv(worker_id=worker, fixed_stage=stage))
        return AsymmetricObsEnv(base)
    return build


def migrate_actor_optimizer(source_model, target_model, old_optimizer_state):
    """Retain compatible Adam moments for the actor; reset the new Critic moments."""
    old_names = {id(p): n for n, p in source_model.policy.named_parameters()}
    new_names = {id(p): n for n, p in target_model.policy.named_parameters()}
    old_opt_params = source_model.policy.optimizer.param_groups[0]["params"]
    new_opt_params = target_model.policy.optimizer.param_groups[0]["params"]
    old_ids = old_optimizer_state["param_groups"][0]["params"]
    new_sd = target_model.policy.optimizer.state_dict()
    new_ids = new_sd["param_groups"][0]["params"]
    old_state_by_name = {old_names[id(p)]: old_optimizer_state["state"].get(pid, {})
                         for p, pid in zip(old_opt_params, old_ids) if id(p) in old_names}
    transferred, reset, padded = [], [], []
    new_sd["state"] = {}
    for param, pid in zip(new_opt_params, new_ids):
        name = new_names.get(id(param), "")
        state = old_state_by_name.get(name)
        if not name.startswith(("mlp_extractor.policy_net.", "action_net.", "log_std")) or not state:
            reset.append(name)
            continue
        converted = {}
        compatible = True
        for key, value in state.items():
            if torch.is_tensor(value) and value.ndim > 0 and tuple(value.shape) != tuple(param.shape):
                if (name == "mlp_extractor.policy_net.0.weight" and value.ndim == 2
                        and value.shape[0] == param.shape[0] and value.shape[1] == 40
                        and param.shape[1] == 40 + len(PRIVILEGED_FIELDS)):
                    pad = torch.zeros_like(param.detach().cpu())
                    pad[:, :40] = value.detach().cpu()
                    converted[key] = pad
                    padded.append(name)
                else:
                    compatible = False
                    break
            else:
                converted[key] = value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
        if compatible:
            new_sd["state"][pid] = converted
            transferred.append(name)
        else:
            reset.append(name)
    target_model.policy.optimizer.load_state_dict(new_sd)
    return dict(actor_adam_state_transferred=transferred, actor_first_layer_moments_zero_padded=padded,
                critic_adam_state_reset=True, reset_parameters=reset)


def rng_snapshot(model, norm):
    mr = getattr(model, "np_random", None)
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        model_numpy=copy.deepcopy(mr.bit_generator.state) if mr is not None and hasattr(mr, "bit_generator") else None,
        workers=norm.env_method("rng_snapshot"))


def save_checkpoint(model, norm, step, source_info, train_metrics, started):
    dest = OUT / "checkpoints" / f"step_{step:09d}"
    dest.mkdir(parents=True, exist_ok=False)
    model.save(str(dest / "model.zip"))
    norm.save(str(dest / "vecnormalize.pkl"))
    with (dest / "optimizer_state.pkl").open("wb") as f:
        pickle.dump(model.policy.optimizer.state_dict(), f, pickle.HIGHEST_PROTOCOL)
    with (dest / "rng_state.pkl").open("wb") as f:
        pickle.dump(rng_snapshot(model, norm), f, pickle.HIGHEST_PROTOCOL)
    metadata = dict(algorithm="Standard Full-Action PPO with asymmetric training critic", stage=STAGE,
        passed_stages=[0,1,2,3,4], global_step=int(step), source_checkpoint=str(SOURCE),
        actor_observation_dim=40, critic_privileged_dim=len(PRIVILEGED_FIELDS),
        critic_privileged_fields=list(PRIVILEGED_FIELDS), action_dim=2, control_hz=20,
        actor_privileged_state=False, bc_used=False, teacher_used=False, safety_shield=False,
        hardware_lock_sha256=LOCK_SHA,
        final_holdout_used=False, source_info=source_info, optimizer_resume="actor Adam moments migrated; new critic moments initialized",
        scene_xml_sha256=SCENE_SHA256, obstacle_shape_policy_sha256=OBSTACLE_SHAPE_POLICY_SHA256,
        training_metrics=train_metrics, elapsed_training_s=time.perf_counter()-started,
        files_sha256={})
    for key in ("model.zip", "vecnormalize.pkl", "optimizer_state.pkl", "rng_state.pkl"):
        metadata["files_sha256"][key] = sha(dest / key)
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (dest / "resume_state.json").write_text(json.dumps(dict(stage=STAGE, passed_stages=[0,1,2,3,4],
        global_step=int(step), checkpoint=str(dest), norm_obs_keys=["actor", "critic"],
        source_actor_obs_rms_sha256=source_info["actor_obs_rms_sha256"], final_holdout_used=False),
        indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


class CheckpointCallback(BaseCallback):
    def __init__(self, norm, source_info, interval_steps=BLOCK):
        super().__init__()
        self.norm = norm
        self.source_info = source_info
        self.interval_steps = int(interval_steps)
        self.next_global_step = None
        self.last_metrics = {}
        self.started = time.perf_counter()

    def _on_training_start(self):
        current = int(self.model.num_timesteps)
        self.next_global_step = ((current // self.interval_steps) + 1) * self.interval_steps

    def _on_step(self):
        if self.num_timesteps >= self.next_global_step:
            # Flush current logger values without terminating the PPO update cycle.
            values = getattr(self.model.logger, "name_to_value", {})
            self.last_metrics = {k: float(v) for k, v in values.items()
                                 if k.startswith("train/") and np.isscalar(v)}
            save_checkpoint(self.model, self.norm, int(self.model.num_timesteps),
                            self.source_info, self.last_metrics, self.started)
            self.next_global_step += self.interval_steps
        return True


def evaluate(model, norm, seeds, output):
    rows = []
    for seed in seeds:
        env = AsymmetricObsEnv(ProjectAutonomyEnv(fixed_stage=STAGE))
        try:
            obs, _ = env.reset(seed=int(seed))
            total = 0.0
            distances, speeds, clips = [], [], []
            while True:
                normalized = norm.normalize_obs(obs)
                action, _ = model.predict(normalized, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                total += float(reward)
                distances.append(float(info.get("distance", 0.0)))
                e = env.sim
                speeds.append(float(np.linalg.norm(e.data.qvel[e.red_v:e.red_v+2])))
                clips.append(bool(np.any(np.abs(action) > 1.0 + 1e-8)))
                if term or trunc:
                    outcome = info.get("outcome") or "timeout"
                    rows.append(dict(seed=int(seed), outcome=outcome, capture=outcome=="capture",
                        collision=outcome in ("target_contact", "red_collision"),
                        timeout=outcome=="timeout", steps=len(distances), return_raw=total,
                        minimum_distance_m=float(min(distances)), mean_red_speed_mps=float(np.mean(speeds)),
                        action_clip_fraction=float(np.mean(clips))))
                    break
        finally:
            env.close()
    n=len(rows); caps=sum(x["capture"] for x in rows); cols=sum(x["collision"] for x in rows)
    summary=dict(stage=STAGE,episodes=n,captures=caps,collisions=cols,timeouts=sum(x["timeout"] for x in rows),
        capture_rate=caps/max(n,1),collision_rate=cols/max(n,1),mean_min_distance_m=float(np.mean([x["minimum_distance_m"] for x in rows])),
        stopped_fraction=float(np.mean([x["mean_red_speed_mps"] < .035 for x in rows])),action_clip_fraction=float(np.mean([x["action_clip_fraction"] for x in rows])))
    packet=dict(summary=summary,episodes=rows,deterministic=True,holdout_used=False)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(packet,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    return packet


def function_test(source_model, old_norm):
    raw_env = AsymmetricObsEnv(ProjectAutonomyEnv(worker_id=90, fixed_stage=5))
    try:
        raw_obs, _ = raw_env.reset(seed=950606208)
        source_normalized = old_norm.normalize_obs(np.asarray(raw_obs["actor"], dtype=np.float32))
        source_t = torch.as_tensor(source_normalized, dtype=torch.float32).reshape(1, 40)
        with torch.no_grad():
            expected = source_model.policy.get_distribution(source_t).distribution.mean
        obs_space = raw_env.observation_space
        target = AsymmetricActorCriticPolicy(obs_space, raw_env.action_space,
            lr_schedule=lambda _: 0.0003,
            net_arch=dict(pi=[128,128],vf=[128,128]), activation_fn=nn.Tanh,log_std_init=0.0)
        # Make normalization identical for the actor path before comparing actions.
        target_norm = np.asarray(source_normalized,dtype=np.float32).reshape(1,40)
        with torch.no_grad():
            raw = {"actor": target_norm[0], "critic": np.asarray(raw_obs["critic"],dtype=np.float32)}
            act = {k:torch.as_tensor(v,dtype=torch.float32).reshape(1,-1) for k,v in raw.items()}
            transfer_actor(source_model.policy,target)
            got = actor_mean(target,act["actor"])
            dist1 = target.get_distribution(act).distribution.mean
            altered = dict(act); altered["critic"] = altered["critic"] + 1000.0
            dist2 = target.get_distribution(altered).distribution.mean
            got_changed = actor_mean(target,altered["actor"])
        error=float(torch.max(torch.abs(expected-got)).item())
        if error > 1e-6 or not torch.equal(dist1,dist2) or not torch.equal(got,got_changed):
            raise RuntimeError(f"Actor invariance/weight transfer failed: max mean error={error}")
        return dict(actor_action_mean_max_abs_error=error,critic_change_actor_invariant=True,
            actor_input_dim=40,critic_input_dim=len(PRIVILEGED_FIELDS),source_action_space=source_model.action_space.shape,
            deployment_actor_test="PASS")
    finally:
        raw_env.close()


def main(steps=16384):
    OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    source_meta=json.loads((SOURCE/"metadata.json").read_text(encoding="utf-8"))
    if source_meta.get("hardware_lock_sha256") != LOCK_SHA or source_meta.get("obs_dim") != 40 or source_meta.get("action_dim") != 2:
        raise RuntimeError("source checkpoint hardware/Actor interface mismatch")
    if source_meta.get("final_holdout_used") or source_meta.get("actor_privileged_state") or source_meta.get("bc_used"):
        raise RuntimeError("source is not an eligible deployable pure-PPO checkpoint")
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    source_model=PPO.load(str(SOURCE/"model.zip"),device="cpu")
    old_norm=pickle.load((SOURCE/"vecnormalize.pkl").open("rb"))
    if tuple(source_model.observation_space.shape)!=(40,) or tuple(source_model.action_space.shape)!=(2,):
        raise RuntimeError("source policy interface mismatch")
    raw=SubprocVecEnv([env_factory(i,s) for i,s in enumerate(STAGES)],start_method="spawn")
    raw.seed(2434060)
    norm=VecNormalize(raw,training=False,norm_obs=True,norm_reward=True,gamma=float(source_model.gamma),
        norm_obs_keys=["actor","critic"])
    norm.obs_rms["actor"]=copy.deepcopy(old_norm.obs_rms)
    norm.ret_rms=copy.deepcopy(old_norm.ret_rms)
    norm.clip_obs=old_norm.clip_obs;norm.clip_reward=old_norm.clip_reward;norm.epsilon=old_norm.epsilon
    norm.gamma=old_norm.gamma
    norm.reset()
    old_norm.training=False
    function=function_test(source_model,old_norm)
    # Seed critic initialization independently, then restore source RNG streams for reproducibility.
    torch.manual_seed(2434060);np.random.seed(2434060);random.seed(2434060)
    old_kw=source_model.policy_kwargs
    policy_kwargs={"net_arch":copy.deepcopy(old_kw["net_arch"]),"activation_fn":old_kw.get("activation_fn",nn.Tanh),
        "log_std_init":float(old_kw.get("log_std_init",0.0))}
    ref_path=Path(source_meta["reference_kl_checkpoint"])
    if source_meta.get("reference_kl_checkpoint_sha256") != sha(ref_path/"model.zip"):
        raise RuntimeError("source frozen-reference PPO hash does not match locked checkpoint metadata")
    reference=PPO.load(str(ref_path/"model.zip"),device="cpu")
    reference.policy.set_training_mode(False)
    for parameter in reference.policy.parameters(): parameter.requires_grad_(False)
    model=AsymmetricReferenceKLPPO(AsymmetricActorCriticPolicy,env=norm,
        reference_kl_coef=float(source_meta.get("reference_kl_coef",0.0)),
        learning_rate=float(source_model.learning_rate),
        n_steps=int(source_model.n_steps),batch_size=int(source_model.batch_size),n_epochs=int(source_model.n_epochs),
        gamma=float(source_model.gamma),gae_lambda=float(source_model.gae_lambda),clip_range=float(source_model.clip_range(1.0)),
        clip_range_vf=(None if source_model.clip_range_vf is None else float(source_model.clip_range_vf(1.0))),
        normalize_advantage=bool(source_model.normalize_advantage),ent_coef=float(source_model.ent_coef),vf_coef=float(source_model.vf_coef),
        max_grad_norm=float(source_model.max_grad_norm),use_sde=bool(source_model.use_sde),sde_sample_freq=int(source_model.sde_sample_freq),
        policy_kwargs=policy_kwargs,verbose=0,seed=2434060,device="cpu",target_kl=source_model.target_kl)
    transfer_actor(source_model.policy,model.policy)
    model._reference_policy=reference.policy
    model.reference_kl_checkpoint=str(ref_path)
    with (SOURCE/"optimizer_state.pkl").open("rb") as f: old_opt=pickle.load(f)
    opt_migration=migrate_actor_optimizer(source_model,model,old_opt)
    source_rng=pickle.load((SOURCE/"rng_state.pkl").open("rb"))
    for i,packet in enumerate(source_rng.get("workers",[])):
        norm.env_method("restore_rng_snapshot",packet,indices=i)
        norm.env_method("set_fixed_stage",STAGES[i],indices=i)
    # Keep source Actor RNG/model progression; simulator state is reset at this boundary.
    if source_rng.get("python") is not None: random.setstate(source_rng["python"])
    if source_rng.get("numpy") is not None: np.random.set_state(source_rng["numpy"])
    if source_rng.get("torch") is not None: torch.set_rng_state(source_rng["torch"])
    model.num_timesteps=int(source_meta["global_step"])
    model._last_obs=norm.reset()
    model._last_episode_starts=np.ones(N_ENVS,dtype=bool)
    model._last_original_obs=norm.get_original_obs()
    norm.training=True
    source_info=dict(source_checkpoint=str(SOURCE),source_model_sha256=sha(SOURCE/"model.zip"),
        source_vecnormalize_sha256=sha(SOURCE/"vecnormalize.pkl"),actor_obs_rms_sha256=sha(SOURCE/"vecnormalize.pkl"),
        source_optimizer_sha256=sha(SOURCE/"optimizer_state.pkl"),actor_transfer="exact on first 40 input features; 11 added columns zero padded",
        optimizer_migration=opt_migration,actor_invariance_test=function,critic_fields=list(PRIVILEGED_FIELDS),
        source_rng_restored=True,simulator_state="fresh reset at rollout boundary; MuJoCo state not serialized")
    write(OUT/"candidate_config.json",dict(candidate="asymmetric_actor_critic_ppo",stage=5,steps=int(steps),
        source_checkpoint=str(SOURCE),worker_stages=STAGES,actor_dim=40,critic_privileged_fields=list(PRIVILEGED_FIELDS),
        actor_and_critic_feature_paths_independent=True,critic_normalization_key="critic",actor_normalization_key="actor",
        standard_ppo_clipped_objective=True,hardware_lock_sha256=LOCK_SHA,final_holdout_used=False,
        one_factor="critic receives 11 extra causal simulator state values; actor unchanged except zero padded input columns"))
    state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state["current_status"]="L5 asymmetric critic candidate training"
    state["training"].update(active=True,current_stage=5,current_seed=2434060,current_checkpoint=str(SOURCE),
        next_action="asymmetric critic PPO block 16384; keep final holdout sealed")
    write(STATE_PATH,state)
    callback=CheckpointCallback(norm,source_info)
    started=time.perf_counter()
    try:
        model.learn(total_timesteps=int(steps),callback=callback,reset_num_timesteps=False,progress_bar=False)
        final_step=int(model.num_timesteps)
        last=OUT/"checkpoints"/f"step_{final_step:09d}"
        if not last.exists():
            save_checkpoint(model,norm,final_step,source_info,callback.last_metrics,started)
        # Checkpoint directories are complete before evaluation begins.
        norm.training=False;norm.norm_reward=False
        result=evaluate(model,norm,range(3_900_405_000,3_900_405_064),OUT/f"development/L5_step_{final_step}_n64.json")
        write(OUT/"candidate_result.json",dict(checkpoint=str(last),summary=result["summary"],
            gate=dict(captures_min=52,collisions_max=12),gate_passed=result["summary"]["captures"]>=52 and result["summary"]["collisions"]<=12,
            baseline_same_seed=dict(episodes=64,captures=50,collisions=13,timeouts=1),holdout_used=False,
            actual_ppo_transitions=int(steps),elapsed_training_s=time.perf_counter()-started,
            source_optimizer_migration=opt_migration))
        state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state["training"].update(active=False,current_checkpoint=str(last),latest_asymmetric_candidate=dict(
            checkpoint=str(last),steps=int(final_step),summary=result["summary"],gate_passed=result["summary"]["captures"]>=52 and result["summary"]["collisions"]<=12,
            optimizer_migration=opt_migration,final_holdout_used=False))
        state["current_status"]="L5 asymmetric Critic candidate screened; no formal confirmation unless development gate passes"
        write(STATE_PATH,state)
        print(json.dumps(dict(checkpoint=str(last),summary=result["summary"],gate_passed=result["summary"]["captures"]>=52 and result["summary"]["collisions"]<=12),ensure_ascii=False),flush=True)
    finally:
        norm.close()
        state=json.loads(STATE_PATH.read_text(encoding="utf-8"));state["training"]["active"]=False;write(STATE_PATH,state)


def smoke_test():
    """Exercise Dict VecNormalize, PPO rollout APIs, and checkpoint serialization."""
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    raw=SubprocVecEnv([env_factory(i,s) for i,s in enumerate(STAGES)],start_method="spawn")
    try:
        norm=VecNormalize(raw,training=False,norm_obs=True,norm_reward=True,gamma=0.99,
            norm_obs_keys=["actor","critic"])
        obs=norm.reset()
        source=PPO.load(str(SOURCE/"model.zip"),device="cpu")
        model=AsymmetricReferenceKLPPO(AsymmetricActorCriticPolicy,env=norm,n_steps=8,batch_size=8,n_epochs=1,
            policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=nn.Tanh),
            device="cpu",verbose=0,seed=2434061,reference_kl_coef=0.2)
        model._reference_policy=source.policy
        for parameter in model._reference_policy.parameters(): parameter.requires_grad_(False)
        action,_=model.predict(obs,deterministic=True)
        if action.shape!=(N_ENVS,2) or not np.all(np.isfinite(action)):
            raise RuntimeError("asymmetric policy predict failed")
        next_obs,reward,done,infos=norm.step(action)
        if not all(np.isfinite(v).all() for v in next_obs.values()):
            raise RuntimeError("asymmetric VecNormalize produced nonfinite values")
        # Verify critic sees the privileged vector while Actor path remains invariant.
        actor=next_obs["actor"]
        critic=next_obs["critic"]
        with torch.no_grad():
            t_actor=torch.as_tensor(actor,dtype=torch.float32)
            first=model.policy.get_distribution({"actor":t_actor,"critic":torch.as_tensor(critic,dtype=torch.float32)}).distribution.mean
            second=model.policy.get_distribution({"actor":t_actor,"critic":torch.as_tensor(critic+100.0,dtype=torch.float32)}).distribution.mean
        if not torch.equal(first,second):
            raise RuntimeError("critic observation leaked into Actor output")
        model.learn(total_timesteps=32,progress_bar=False)
        expected_after_train,_=model.predict(obs,deterministic=True)
        temp=OUT/"smoke_checkpoint.zip"
        model.save(str(temp))
        loaded=AsymmetricReferenceKLPPO.load(str(temp),env=norm,device="cpu",
            custom_objects={"policy_class":AsymmetricActorCriticPolicy})
        action2,_=loaded.predict(obs,deterministic=True)
        if not np.allclose(expected_after_train,action2,atol=1e-7):
            raise RuntimeError("asymmetric policy serialization changed action")
        temp.unlink(missing_ok=True)
        norm.close()
        print(json.dumps(dict(status="PASS",dict_vecnormalize="PASS",ppo_rollout_api="PASS",
            actor_privilege_invariance="PASS",serialization="PASS",action_shape=list(action.shape)),ensure_ascii=False),flush=True)
    finally:
        try: raw.close()
        except Exception: pass


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=16384,choices=(8192,16384,24576,32768))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.smoke: smoke_test()
    else: main(args.steps)
