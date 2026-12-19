"""Resumable on-policy PPO training for exactly one formally gated course."""
from __future__ import annotations

import argparse, copy, hashlib, json, math, os, pickle, random, time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.utils import get_schedule_fn

from algorithm_v19.evaluate import evaluate
from algorithm_v19.env import STAGES
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256
from algorithm_v22.env import HARD_PROFILES
from project_autonomy.env import ProjectAutonomyEnv, l6_reward_shaping_config
from project_autonomy.squashed_ppo_policy import SquashedPPOPolicy
from project_autonomy.censored_ppo_policy import CensoredPPOPolicy
from project_autonomy.reference_kl_ppo import ReferenceKLPPO
from project_autonomy.frozen_candidate_screen import ROOT, LOCK_SHA, ci
from project_autonomy.gae_credit_audit import GAECreditAudit
from project_autonomy.atomic_json import atomic_json
from project_autonomy.exploration_fork import fork_policy

STATE_PATH=ROOT/"PROJECT_STATE.json"
OUT=ROOT/"outputs"/"project_autonomy"/"training"
N_ENVS=4
BLOCK=8192
ROLLOUT=512
SCREEN_N=int(os.environ.get("PROJECT_AUTONOMY_SCREEN_N", "16"))
if not 4 <= SCREEN_N <= 128:
    raise ValueError("PROJECT_AUTONOMY_SCREEN_N must be between 4 and 128; formal confirmation remains 128")
SCREEN_SEED_BASE=2_600_000
ACTION_DISTRIBUTIONS=("unbounded_diagonal_gaussian_with_env_clipping",
    "tanh_squashed_diagonal_gaussian","censored_diagonal_gaussian")


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def write(path,data):
    atomic_json(path, data)


def stage_map(stage, passed, block_index, current_workers=2):
    passed=sorted(s for s in set(map(int,passed)) if s<stage)
    if stage==0:return [0,0,0,0]
    if stage==1:return [1,1,1,0]
    if int(current_workers) not in (2,3,4):
        raise ValueError("stage >=2 supports two, three, or four current-course workers")
    if int(current_workers)==4:
        return [stage,stage,stage,stage]
    if int(current_workers)==3:
        if not passed:raise ValueError("a retained historical course is required")
        # Keep the immediately preceding, hardest passed course on the fourth
        # worker. Rotating through all earlier courses diluted L3 retention
        # during L4; older courses remain separately screened before promotion.
        history=int(passed[-1])
        return [stage,stage,stage,history]
    if stage==6 and int(current_workers)==2 and 4 in passed and 5 in passed:
        # L6 mixed-retention candidate: allocate equal environment-step
        # exposure to the three-obstacle task, the waived-but-retained L5
        # baseline, and the last formally passed L4 dynamic pursuit course.
        # This is training-only; L6 development/confirmation still evaluates
        # the unmodified full three-square-obstacle distribution.
        return [stage,stage,5,4]
    previous=stage-1
    older=[s for s in passed if s<previous]
    history=(older[block_index%len(older)] if older else previous)
    return [stage,stage,previous,history]


def env_factory(worker,stage,hard,target_contact_penalty_scale=1.0,capture_hold_potential_scale=0.0,capture_hold_potential_gamma=0.99,capture_valid_step_reward_rate=0.0,l3_warmup_speed_scale=None,l3_hard_profile="near_dynamic_approach",capture_band_risk_cost_coef=0.0,l3_capture_terminal_reward_scale=1.0,l4_ttc_risk_cost_coef=0.0):
    def build():
        return Monitor(ProjectAutonomyEnv(worker_id=worker,fixed_stage=int(stage),hard_resampling=bool(hard),
            l3_warmup_speed_scale=l3_warmup_speed_scale,
            l3_hard_profile=l3_hard_profile,
            capture_band_risk_cost_coef=float(capture_band_risk_cost_coef),
            target_contact_penalty_scale=float(target_contact_penalty_scale),
            l4_ttc_risk_cost_coef=float(l4_ttc_risk_cost_coef),
            capture_hold_potential_scale=float(capture_hold_potential_scale),
            capture_hold_potential_gamma=float(capture_hold_potential_gamma),
            capture_valid_step_reward_rate=float(capture_valid_step_reward_rate),
            l3_capture_terminal_reward_scale=float(l3_capture_terminal_reward_scale)))
    return build


def make_env(stages,seed,hard_worker,target_contact_penalty_scale=1.0,capture_hold_potential_scale=0.0,capture_hold_potential_gamma=0.99,capture_valid_step_reward_rate=0.0,l3_warmup_worker=-1,l3_warmup_speed_scale=None,l3_hard_profile="near_dynamic_approach",capture_band_risk_cost_coef=0.0,l3_capture_terminal_reward_scale=1.0,l4_ttc_risk_cost_coef=0.0):
    env=SubprocVecEnv([env_factory(i,s,i==hard_worker,target_contact_penalty_scale,capture_hold_potential_scale,capture_hold_potential_gamma,capture_valid_step_reward_rate,
        l3_warmup_speed_scale if (i==l3_warmup_worker or (l3_warmup_worker==-2 and int(s)==4)) else None,
        l3_hard_profile,capture_band_risk_cost_coef,l3_capture_terminal_reward_scale,
        l4_ttc_risk_cost_coef if int(s)==4 else 0.0) for i,s in enumerate(stages)],start_method="spawn")
    env.seed(int(seed))
    return env


def optimizer_state_equal(a,b):
    if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor):return torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(optimizer_state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)):return len(a)==len(b) and all(optimizer_state_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):return np.array_equal(a,b)
    return a==b


def install_critic_only_updates(model, update_count):
    """Freeze only the actor for the first N on-policy PPO rollout updates.

    Each wrapped call is one PPO.train() after a fresh rollout collected by the
    current policy.  The rollout and value targets remain on-policy; no action
    labels or replayed transitions are introduced.
    """
    count=int(update_count)
    if count < 0:
        raise ValueError("critic-only update count must be nonnegative")
    actor_modules=[model.policy.mlp_extractor.policy_net, model.policy.action_net]
    actor_parameters=[]
    seen=set()
    for module in actor_modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter));actor_parameters.append(parameter)
    log_std=getattr(model.policy,"log_std",None)
    if isinstance(log_std,torch.nn.Parameter) and id(log_std) not in seen:
        actor_parameters.append(log_std);seen.add(id(log_std))
    critic_ids={id(p) for module in (model.policy.mlp_extractor.value_net,model.policy.value_net)
                for p in module.parameters()}
    if seen & critic_ids:
        raise RuntimeError("actor/critic parameter sharing prevents isolated critic adaptation")
    original=model.train
    sentinel=object()
    previous_instance_value=model.__dict__.get("train",sentinel)
    state={"requested":count,"completed":0,"actor_unchanged":True}
    def wrapped_train(*args,**kwargs):
        if state["completed"] >= count:
            return original(*args,**kwargs)
        before=[p.detach().clone() for p in actor_parameters]
        flags=[p.requires_grad for p in actor_parameters]
        try:
            for p in actor_parameters:p.requires_grad_(False)
            result=original(*args,**kwargs)
            unchanged=all(torch.equal(p.detach(),old) for p,old in zip(actor_parameters,before))
            state["actor_unchanged"] = state["actor_unchanged"] and unchanged
            if not unchanged:
                raise RuntimeError("actor changed during critic-only adaptation")
            state["completed"]+=1
            return result
        finally:
            for p,flag in zip(actor_parameters,flags):p.requires_grad_(flag)
    model.train=wrapped_train
    def uninstall():
        if previous_instance_value is sentinel:
            # Never serialize a bound method in model.__dict__: it captures the
            # environment recursively and can poison VecNormalize serialization.
            model.__dict__.pop("train",None)
        else:
            model.train=previous_instance_value
    return state,uninstall


def rng_snapshot(model,norm):
    mr=getattr(model,"np_random",None)
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        model_numpy=copy.deepcopy(mr.bit_generator.state) if mr is not None and hasattr(mr,"bit_generator") else None,
        workers=norm.env_method("rng_snapshot"))


def restore(checkpoint,stage,passed,seed,run_dir,resume_state=None,hard_worker=-1,learning_rate_override=None,ent_coef_override=None,target_contact_penalty_scale=1.0,current_workers=2,capture_hold_potential_scale=0.0,capture_hold_potential_gamma=0.99,action_distribution="unbounded_diagonal_gaussian_with_env_clipping",capture_valid_step_reward_rate=0.0,gae_lambda_override=None,l3_warmup_worker=-1,l3_warmup_speed_scale=None,l3_hard_profile="near_dynamic_approach",capture_band_risk_cost_coef=0.0,l3_capture_terminal_reward_scale=1.0,initial_action_std_scale=1.0,reference_kl_checkpoint=None,reference_kl_coef=0.0,l4_ttc_risk_cost_coef=0.0,gamma_override=None):
    checkpoint=Path(checkpoint)
    meta=json.loads((checkpoint/"metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256")!=LOCK_SHA:
        raise RuntimeError("training source hardware lock mismatch")
    if meta.get("obs_dim",meta.get("observation_dim"))!=40 or meta.get("action_dim")!=2:
        raise RuntimeError("training source does not use 40D/2D interface")
    if meta.get("safety_shield",False) or meta.get("bc_used",False) or meta.get("teacher_used",False) or meta.get("actor_privileged_state",False):
        raise RuntimeError("source checkpoint is not pure non-privileged PPO")
    if not (checkpoint/"optimizer_state.pkl").is_file() or not (checkpoint/"rng_state.pkl").is_file():
        raise RuntimeError("source lacks complete optimizer/RNG sidecars; refusing implicit optimizer reset")
    state=resume_state or {}
    stages=stage_map(stage,passed,int(state.get("block_index",0)),current_workers)
    raw=make_env(stages,seed,hard_worker,target_contact_penalty_scale,capture_hold_potential_scale,capture_hold_potential_gamma,capture_valid_step_reward_rate,l3_warmup_worker,l3_warmup_speed_scale,l3_hard_profile,capture_band_risk_cost_coef,l3_capture_terminal_reward_scale,l4_ttc_risk_cost_coef)
    norm=VecNormalize.load(str(checkpoint/"vecnormalize.pkl"),raw)
    norm.training=False;norm.norm_reward=True
    obs=norm.reset()
    custom_objects=None
    if action_distribution=="tanh_squashed_diagonal_gaussian":
        custom_objects={"policy_class":SquashedPPOPolicy}
    elif action_distribution=="censored_diagonal_gaussian":
        custom_objects={"policy_class":CensoredPPOPolicy}
    reference_kl_coef=float(reference_kl_coef or 0.0)
    if not np.isfinite(reference_kl_coef) or reference_kl_coef<0:
        norm.close();raise ValueError("reference-KL coefficient must be finite and nonnegative")
    if reference_kl_coef>0:
        if action_distribution!="unbounded_diagonal_gaussian_with_env_clipping":
            norm.close();raise ValueError("reference-policy KL is restricted to the locked Standard PPO Gaussian")
        if reference_kl_checkpoint is None:
            norm.close();raise ValueError("positive reference-KL coefficient requires a pure PPO reference checkpoint")
        reference_kl_checkpoint=Path(reference_kl_checkpoint).resolve()
        ref_meta=json.loads((reference_kl_checkpoint/"metadata.json").read_text(encoding="utf-8"))
        if (ref_meta.get("hardware_lock_sha256")!=LOCK_SHA or ref_meta.get("obs_dim",ref_meta.get("observation_dim"))!=40
                or ref_meta.get("action_dim")!=2 or ref_meta.get("safety_shield",False)
                or ref_meta.get("bc_used",False) or ref_meta.get("teacher_used",False)
                or ref_meta.get("actor_privileged_state",False)):
            norm.close();raise RuntimeError("reference policy is not locked pure non-privileged 40D/2D PPO")
    audit_specialty = stage in (6, 7) and os.environ.get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") == "1"
    algo_cls=ReferenceKLPPO if reference_kl_coef>0 or audit_specialty else PPO
    model=algo_cls.load(str(checkpoint/"model.zip"),env=norm,device="cpu",custom_objects=custom_objects)
    # A prior critic-only wrapper may have left a bound class method in the
    # serialized instance dictionary. PPO.train is class-defined; removing this
    # accidental instance value prevents stale VecNormalize references.
    stale_instance_train_method=model.__dict__.pop("train",None)
    expected_policy={"unbounded_diagonal_gaussian_with_env_clipping":"ActorCriticPolicy",
        "tanh_squashed_diagonal_gaussian":"SquashedPPOPolicy",
        "censored_diagonal_gaussian":"CensoredPPOPolicy"}[action_distribution]
    if type(model.policy).__name__!=expected_policy:
        norm.close();raise RuntimeError("loaded PPO policy action distribution does not match the requested mode")
    if tuple(model.observation_space.shape)!=(40,) or tuple(model.action_space.shape)!=(2,):
        norm.close();raise RuntimeError("loaded policy differs from 40D/2D")
    with (checkpoint/"optimizer_state.pkl").open("rb") as f:opt=pickle.load(f)
    if not optimizer_state_equal(model.policy.optimizer.state_dict(),opt):
        model.policy.optimizer.load_state_dict(opt)
    if not optimizer_state_equal(model.policy.optimizer.state_dict(),opt):
        norm.close();raise RuntimeError("optimizer restoration failed")
    exploration = os.environ.get("PROJECT_AUTONOMY_EXPLORATION_FORK")
    fork_source = model
    fork_info = None
    if exploration and not meta.get("exploration_fork"):
        model, fork_info = fork_policy(model, norm, exploration, seed)
    elif meta.get("exploration_fork"):
        fork_info = meta["exploration_fork"]
    model.exploration_fork = fork_info
    if reference_kl_coef>0:
        reference_model=PPO.load(str(reference_kl_checkpoint/"model.zip"),device="cpu")
        if tuple(reference_model.observation_space.shape)!=(40,) or tuple(reference_model.action_space.shape)!=(2,):
            norm.close();raise RuntimeError("reference policy does not match the locked 40D/2D interface")
        reference_policy=reference_model.policy
        reference_policy.set_training_mode(False)
        for parameter in reference_policy.parameters():parameter.requires_grad_(False)
        model._reference_policy=reference_policy
        model.reference_kl_coef=reference_kl_coef
        model.reference_kl_checkpoint=str(reference_kl_checkpoint)
    else:
        # SB3 loads arbitrary saved attributes even when loading into plain PPO.
        # Keep later-stage checkpoint metadata aligned with the active objective.
        model.reference_kl_coef = 0.0
        model.reference_kl_checkpoint = None
    gamma_before=float(model.gamma)
    if gamma_override is not None:
        gamma_override=float(gamma_override)
        if not np.isfinite(gamma_override) or not 0.0<=gamma_override<=1.0:
            norm.close();raise ValueError("gamma override must be finite and in [0,1]")
        model.gamma=gamma_override
        # Keep VecNormalize's discounted-return statistics on the same gamma as PPO.
        norm.gamma=gamma_override
    initial_action_std_scale=float(initial_action_std_scale)
    if not np.isfinite(initial_action_std_scale) or initial_action_std_scale<=0:
        norm.close();raise ValueError("initial action standard-deviation scale must be finite and positive")
    log_std=getattr(model.policy,"log_std",None)
    if log_std is None:
        norm.close();raise RuntimeError("the selected PPO policy has no diagonal Gaussian log_std parameter")
    action_std_before=np.exp(log_std.detach().cpu().numpy()).astype(float).tolist()
    if initial_action_std_scale!=1.0:
        if type(model.policy).__name__!="ActorCriticPolicy" or action_distribution!="unbounded_diagonal_gaussian_with_env_clipping":
            norm.close();raise ValueError("initial standard-deviation scaling is restricted to the locked Standard PPO Gaussian policy")
        # Change only the starting diagonal-Gaussian scale. Subsequent rollout
        # actions and log probabilities are generated by this same PPO policy.
        with torch.no_grad():
            model.policy.log_std.add_(math.log(initial_action_std_scale))
    action_std_after=np.exp(log_std.detach().cpu().numpy()).astype(float).tolist()
    with (checkpoint/"rng_state.pkl").open("rb") as f:rng=pickle.load(f)
    workers=rng.get("workers",[])
    if len(workers)!=N_ENVS: norm.close();raise RuntimeError("expected four saved worker RNG states")
    for i,packet in enumerate(workers):
        norm.env_method("restore_rng_snapshot",packet,indices=i)
        norm.env_method("set_fixed_stage",stages[i],indices=i)
    norm.training=False;obs=norm.reset();norm.training=True
    if fork_source is not model and exploration == "gsde":
        with torch.no_grad():
            batch, _ = model.policy.obs_to_tensor(obs)
            before = fork_source.policy.get_distribution(batch).distribution.mean
            distribution = model.policy.get_distribution(batch).distribution
            torch.testing.assert_close(before, distribution.mean, rtol=0, atol=0)
            fork_info["initial_actor_max_error"] = 0.0
            fork_info["initial_marginal_std"] = distribution.stddev.tolist()
            fork_info["noise_period_s"] = model.sde_sample_freq / 20
            print(json.dumps(fork_info), flush=True)
    if rng.get("python") is not None:random.setstate(rng["python"])
    if rng.get("numpy") is not None:np.random.set_state(rng["numpy"])
    if rng.get("torch") is not None:torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:torch.cuda.set_rng_state_all(rng["cuda"])
    if rng.get("model_numpy") is not None and getattr(model,"np_random",None) is not None:
        model.np_random.bit_generator.state=copy.deepcopy(rng["model_numpy"])
    if learning_rate_override is not None:
        learning_rate_override=float(learning_rate_override)
        if not np.isfinite(learning_rate_override) or learning_rate_override<=0:
            norm.close();raise ValueError("learning-rate override must be finite and positive")
        # Keep the restored Adam moments; alter only PPO's learning rate.
        model.learning_rate=learning_rate_override
        model.lr_schedule=get_schedule_fn(learning_rate_override)
        for group in model.policy.optimizer.param_groups:
            group["lr"]=learning_rate_override
    if ent_coef_override is not None:
        ent_coef_override=float(ent_coef_override)
        if not np.isfinite(ent_coef_override) or ent_coef_override<0:
            norm.close();raise ValueError("entropy coefficient override must be finite and nonnegative")
        model.ent_coef=ent_coef_override
    if gae_lambda_override is not None:
        gae_lambda_override=float(gae_lambda_override)
        if not np.isfinite(gae_lambda_override) or not 0.0<=gae_lambda_override<=1.0:
            norm.close();raise ValueError("GAE lambda override must be finite and in [0,1]")
        model.gae_lambda=gae_lambda_override
    model._last_obs=obs;model._last_episode_starts=np.ones(N_ENVS,dtype=bool);model._last_original_obs=norm.get_original_obs()
    model.set_logger(configure(str(run_dir/"logs"),["csv"]))
    return model,norm,dict(source_checkpoint=str(checkpoint),source_model_sha256=sha(checkpoint/"model.zip"),
        source_vecnormalize_sha256=sha(checkpoint/"vecnormalize.pkl"),source_optimizer_sha256=sha(checkpoint/"optimizer_state.pkl"),
        optimizer_restored_exact=True,rng_worker_states_restored=4,learning_rate_override=learning_rate_override,
        gamma_before=float(gamma_before),gamma_override=(float(gamma_override) if gamma_override is not None else None),
        action_std_scale_applied_this_restore=initial_action_std_scale,
        action_std_before_scale=action_std_before,action_std_after_scale=action_std_after,
        ent_coef_override=ent_coef_override,target_contact_penalty_scale=float(target_contact_penalty_scale),
        capture_hold_potential_scale=float(capture_hold_potential_scale),capture_hold_potential_gamma=float(capture_hold_potential_gamma),
        capture_valid_step_reward_rate=float(capture_valid_step_reward_rate),gae_lambda_override=gae_lambda_override,
        l3_warmup_worker=int(l3_warmup_worker),l3_warmup_speed_scale=l3_warmup_speed_scale,
        l3_hard_profile=l3_hard_profile,
        capture_band_risk_cost_coef=float(capture_band_risk_cost_coef),
        l3_capture_terminal_reward_scale=float(l3_capture_terminal_reward_scale),
        reference_kl_checkpoint=(str(reference_kl_checkpoint) if reference_kl_checkpoint else None),
        reference_kl_checkpoint_sha256=(sha(reference_kl_checkpoint/"model.zip") if reference_kl_checkpoint else None),
        reference_kl_coef=reference_kl_coef,
        environment_state="reset at rollout boundary; MuJoCo state not serialized",
        stale_instance_train_method_removed=stale_instance_train_method is not None)


class Telemetry(BaseCallback):
    def __init__(self,stages,credit_audit=None):
        super().__init__();self.expected=tuple(stages);self.steps=[0]*N_ENVS;self.outcomes=[{} for _ in range(N_ENVS)]
        self.stage_steps=[{} for _ in range(N_ENVS)];self.worker_speed_steps=[{} for _ in range(N_ENVS)];self.reward_sums={};self.raw_count=0;self.clip_count=0;self.raw_sum=np.zeros(2);self.raw_sq=np.zeros(2)
        self.specialty_steps = [{} for _ in range(N_ENVS)]
        self.latent_count=0;self.latent_censored_count=0;self.latent_sum=np.zeros(2);self.latent_sq=np.zeros(2)
        self.mean_count = self.mean_saturated = self.action_changes = 0
        self.action_delta = np.zeros(2)
        self.previous_action = None
        self.previous_done = np.ones(N_ENVS, dtype=bool)
        self.executed_speed_histogram = np.zeros(10, dtype=int)
        self.completed=[];self.spawn_samples=[[] for _ in range(N_ENVS)];self.profile_episodes=[{} for _ in range(N_ENVS)];self.credit_audit=credit_audit
    def _on_step(self):
        actions=np.asarray(self.locals.get("actions",np.zeros((N_ENVS,2))),dtype=float).reshape(-1,2)
        self.raw_count+=len(actions);self.clip_count+=int(np.any(np.abs(actions)>1+1e-8,axis=1).sum());self.raw_sum+=actions.sum(0);self.raw_sq+=np.square(actions).sum(0)
        dist=getattr(getattr(self.model,"policy",None),"action_dist",None)
        mean = getattr(getattr(dist, "distribution", None), "mean", None)
        if isinstance(mean, torch.Tensor) and mean.shape == actions.shape:
            mean = mean.detach().cpu().numpy()
            self.mean_count += len(mean)
            self.mean_saturated += int(np.any(np.abs(mean) >= 1.0, axis=1).sum())
        executed = np.asarray(self.locals["clipped_actions"], dtype=float)
        velocity_scale = np.array([0.48, 3.0])
        velocity = executed * velocity_scale
        self.executed_speed_histogram += np.histogram(velocity[:, 0], bins=np.linspace(-0.480001, 0.480001, 11))[0]
        if self.previous_action is not None:
            valid = ~self.previous_done
            self.action_delta += np.abs((executed - self.previous_action)[valid] * velocity_scale).sum(0)
            self.action_changes += int(valid.sum())
        self.previous_action = executed.copy()
        latent=getattr(dist,"last_raw_actions",None)
        if isinstance(latent,torch.Tensor):
            latent=latent.detach().cpu().numpy().reshape(-1,2)
            self.latent_count+=len(latent);self.latent_censored_count+=int(np.any(np.abs(latent)>1,axis=1).sum())
            self.latent_sum+=latent.sum(0);self.latent_sq+=np.square(latent).sum(0)
        infos=self.locals.get("infos",[]);dones=self.locals.get("dones",[False]*N_ENVS)
        self.previous_done = np.asarray(dones, dtype=bool).copy()
        for i in range(N_ENVS):
            self.steps[i]+=1;info=infos[i] if i<len(infos) else {};packet=info.get("sacurr_v22",{});s=int(packet.get("active_stage",-1))
            if s<0 or s>7:raise RuntimeError(f"worker {i} reported invalid course {s}")
            self.stage_steps[i][str(s)]=self.stage_steps[i].get(str(s),0)+1
            specialty = packet.get("hard_profile", "standard")
            counts = self.specialty_steps[i]
            counts[specialty] = counts.get(specialty, 0) + 1
            speed=float(packet.get("blue_speed_scale",np.nan))
            if np.isfinite(speed):
                key=f"{speed:.4f}"
                self.worker_speed_steps[i][key]=self.worker_speed_steps[i].get(key,0)+1
            spawn=packet.get("spawn_record")
            if spawn is not None:
                if len(self.spawn_samples[i])<256:self.spawn_samples[i].append(copy.deepcopy(spawn))
                profile=str(spawn.get("hard_profile","standard"));row=self.profile_episodes[i]
                row[profile]=row.get(profile,0)+1
            for k,v in info.get("reward_terms",{}).items():self.reward_sums[k]=self.reward_sums.get(k,0.)+float(v)
            if dones[i]:
                outcome=str(info.get("outcome","") or "timeout");self.outcomes[i][outcome]=self.outcomes[i].get(outcome,0)+1
                self.completed.append(dict(worker=i,active_stage=s,outcome=outcome,reward_terms=info.get("reward_terms",{})))
        if self.credit_audit is not None:self.credit_audit.on_step(self.locals)
        return True
    def _on_rollout_end(self):
        if self.credit_audit is not None:
            self.credit_audit.on_rollout_end(self.locals,self.model.rollout_buffer)
    def snapshot(self):
        stage={}
        for row in self.stage_steps:
            for k,v in row.items():stage[k]=stage.get(k,0)+v
        n=max(1,self.raw_count);mean=self.raw_sum/n;std=np.sqrt(np.maximum(self.raw_sq/n-mean*mean,0))
        ln=max(1,self.latent_count);latent_mean=self.latent_sum/ln;latent_std=np.sqrt(np.maximum(self.latent_sq/ln-latent_mean*latent_mean,0))
        return dict(worker_environment_steps=self.steps,worker_stage_environment_steps=self.stage_steps,
            worker_specialty_environment_steps=self.specialty_steps,
            worker_blue_speed_scale_environment_steps=self.worker_speed_steps,
            aggregate_stage_environment_steps=stage,aggregate_stage_step_fractions={k:v/max(1,sum(stage.values())) for k,v in stage.items()},
            worker_completed_outcomes=self.outcomes,spawn_samples=self.spawn_samples,
            worker_hard_profile_episode_counts=self.profile_episodes,completed_episode_rows=self.completed,
            reward_component_sums=self.reward_sums,raw_policy_action_count=self.raw_count,
            raw_policy_action_clip_fraction=self.clip_count/n,raw_policy_action_mean=mean.tolist(),raw_policy_action_std=std.tolist(),
            deterministic_mean_saturation_fraction=(self.mean_saturated/self.mean_count if self.mean_count else None),
            executed_linear_command_histogram={"bin_edges_mps": np.linspace(-0.480001, 0.480001, 11).tolist(),
                                               "counts": self.executed_speed_histogram.tolist()},
            mean_absolute_command_change=(self.action_delta/self.action_changes).tolist() if self.action_changes else None,
            latent_gaussian_sample_count=self.latent_count,
            latent_gaussian_censor_fraction=(self.latent_censored_count/ln if self.latent_count else None),
            latent_gaussian_mean=(latent_mean.tolist() if self.latent_count else None),
            latent_gaussian_std=(latent_std.tolist() if self.latent_count else None))


def evaluation_seed(stage,global_step,passed):
    return SCREEN_SEED_BASE+int(stage)*100_000+(int(global_step)//BLOCK)*1_000


def evaluate_course(model,norm,stage,global_step,run_dir):
    old=(norm.training,norm.norm_reward);norm.training=False;norm.norm_reward=False
    seeds=list(range(evaluation_seed(stage,global_step,[]),evaluation_seed(stage,global_step,[])+SCREEN_N))
    norm.env_method("set_training_reward_enabled",False)
    try:
        packet=evaluate(model,norm,seeds,stage,deterministic=True)
    finally:
        norm.env_method("set_training_reward_enabled",True)
        norm.training,norm.norm_reward=old
    summary=packet["summary"];summary["capture_rate_wilson_95"]=ci(summary["captures"],SCREEN_N);summary["collision_rate_wilson_95"]=ci(summary["collisions"],SCREEN_N)
    for ep in packet["episodes"]:
        ep["collision_subtype"]=ep.get("outcome") if ep.get("outcome") in ("red_collision","target_contact","blue_collision") else None
        window=[x for x in ep.get("trace",[]) if .20<=x.get("distance_m",0)<=.34]
        ep["window_mean_closing_mps"]=float(np.mean([x["radial_closing_mps"] for x in window])) if window else None
        ep["window_max_capture_hold_s"]=max((x.get("capture_hold_s",0) for x in window),default=0.)
    target=run_dir/"evaluations"/f"L{stage}_step{global_step:09d}_n{SCREEN_N}.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(dict(summary=summary,episodes=packet["episodes"],stage=stage,seeds=seeds,
        deterministic=True,evaluation_kind="development_only",final_holdout_used=False),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    return summary,str(target)


def save_checkpoint(model,norm,run_dir,stage,passed,stages,block_index,interactions,source_info,telemetry,evaluations,seed,target_contact_penalty_scale=1.0,current_workers=2,capture_hold_potential_scale=0.0,capture_hold_potential_gamma=0.99,action_distribution="unbounded_diagonal_gaussian_with_env_clipping",capture_valid_step_reward_rate=0.0,l3_warmup_worker=-1,l3_warmup_speed_scale=None,l3_hard_profile="near_dynamic_approach",capture_band_risk_cost_coef=0.0,l3_capture_terminal_reward_scale=1.0,initial_action_std_scale=1.0,l4_ttc_risk_cost_coef=0.0,action_mean_penalty_coef=0.0):
    global_step=int(model.num_timesteps);dest=run_dir/"checkpoints"/f"step_{global_step:09d}"
    dest.mkdir(parents=True,exist_ok=False);model.save(dest/"model.zip");norm.save(dest/"vecnormalize.pkl")
    with (dest/"optimizer_state.pkl").open("wb") as f:pickle.dump(model.policy.optimizer.state_dict(),f,pickle.HIGHEST_PROTOCOL)
    with (dest/"rng_state.pkl").open("wb") as f:pickle.dump(rng_snapshot(model,norm),f,pickle.HIGHEST_PROTOCOL)
    audit=telemetry.snapshot() if hasattr(telemetry,"snapshot") else dict(telemetry)
    write(dest/"rollout_audit.json",audit)
    project_state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
    formal_passed=list(map(int,project_state.get("passed_stages",[])))
    progression=list(map(int,passed))
    resume=dict(global_step=global_step,stage=int(stage),passed_stages=formal_passed,progression_stages=progression,next_worker_stages=stage_map(stage,progression,block_index,current_workers),
        block_index=int(block_index),additional_interactions=int(interactions),training_seed=int(seed),
        current_workers=int(current_workers),
        gamma=float(model.gamma),
        target_contact_penalty_scale=float(target_contact_penalty_scale),
        capture_hold_potential_scale=float(capture_hold_potential_scale),
        capture_hold_potential_gamma=float(capture_hold_potential_gamma),
        capture_valid_step_reward_rate=float(capture_valid_step_reward_rate),
        gae_lambda=float(model.gae_lambda),
        l3_warmup_worker=int(l3_warmup_worker),l3_warmup_speed_scale=l3_warmup_speed_scale,
        l3_hard_profile=l3_hard_profile,
        capture_band_risk_cost_coef=float(capture_band_risk_cost_coef),
         l4_ttc_risk_cost_coef=float(l4_ttc_risk_cost_coef),
        l3_capture_terminal_reward_scale=float(l3_capture_terminal_reward_scale),
        target_kl=(None if model.target_kl is None else float(model.target_kl)),
        reference_kl_checkpoint=getattr(model,"reference_kl_checkpoint",None),
        reference_kl_coef=float(getattr(model,"reference_kl_coef",0.0)),
        action_mean_penalty_coef=float(getattr(model,"action_mean_penalty_coef",0.0)),
        action_distribution=action_distribution,
        initial_action_std_scale=float(initial_action_std_scale),
        exact_mujoco_state_restored=False,reset_boundary_resume=True)
    write(dest/"resume_state.json",resume)
    checkpoint_meta=dict(algorithm_version="project_autonomy",hardware_lock_sha256=LOCK_SHA,obs_dim=40,action_dim=2,
        control_hz=20,stage=stage,passed_stages=formal_passed,progression_stages=progression,worker_stages=list(stages),global_step=global_step,
        obstacle_shape_policy="square_prism_v2.7",obstacle_shape_policy_sha256=OBSTACLE_SHAPE_POLICY_SHA256,
        scene_xml_sha256=SCENE_SHA256,
        use_sde=bool(model.use_sde),sde_sample_freq=int(model.sde_sample_freq),
        exploration_fork=getattr(model,"exploration_fork",None),
        additional_interactions=int(interactions),source_info=source_info,optimizer_restored=True,vecnormalize_saved=True,
        l3_warmup_worker=int(l3_warmup_worker),l3_warmup_speed_scale=l3_warmup_speed_scale,
        l3_hard_profile=l3_hard_profile,
        capture_band_risk_cost_coef=float(capture_band_risk_cost_coef),
         l4_ttc_risk_cost_coef=float(l4_ttc_risk_cost_coef),
        reference_kl_checkpoint=getattr(model,"reference_kl_checkpoint",None),
        reference_kl_checkpoint_sha256=(sha(Path(model.reference_kl_checkpoint)/"model.zip")
            if getattr(model,"reference_kl_checkpoint",None) else None),
        reference_kl_coef=float(getattr(model,"reference_kl_coef",0.0)),
        action_distribution=action_distribution,
        initial_action_std_scale=float(initial_action_std_scale),
        action_std_current=np.exp(model.policy.log_std.detach().cpu().numpy()).astype(float).tolist(),
        ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items() if k.startswith("train/") and isinstance(v,(float,int,np.floating))},
        rollout_audit_path="rollout_audit.json",evaluations=evaluations,evaluation_completed=bool(evaluations),training_seed=int(seed),
        safety_shield=False,bc_used=False,teacher_used=False,actor_privileged_state=False,final_holdout_used=False,
        ppo_hyperparameters=dict(learning_rate=float(model.learning_rate),gamma=float(model.gamma),gae_lambda=float(model.gae_lambda),
            clip_range=float(model.clip_range(1.0)),n_steps=int(model.n_steps),batch_size=int(model.batch_size),n_epochs=int(model.n_epochs),
            target_kl=(None if model.target_kl is None else float(model.target_kl)),
            reference_kl_coef=float(getattr(model,"reference_kl_coef",0.0)),
            action_mean_penalty_coef=float(getattr(model,"action_mean_penalty_coef",0.0)),
            ent_coef=float(model.ent_coef),vf_coef=float(model.vf_coef),max_grad_norm=float(model.max_grad_norm)))
    checkpoint_meta["training_reward_config"]={"base_reward":"original","target_contact_penalty_scale":float(target_contact_penalty_scale),
        "capture_hold_potential_scale":float(capture_hold_potential_scale),
        "capture_hold_potential_gamma":float(capture_hold_potential_gamma),"collision_cost":0.0,
        "risk_reward":float(capture_band_risk_cost_coef),
        "l3_capture_terminal_reward_scale":float(l3_capture_terminal_reward_scale)}
    checkpoint_meta["training_reward_config"]["l6_search_clearance"] = l6_reward_shaping_config()
    checkpoint_meta["training_reward_config"]["capture_valid_step_reward_rate"]=float(capture_valid_step_reward_rate)
    match_scale=float(os.environ.get("PROJECT_AUTONOMY_L4_MATCH_POTENTIAL_SCALE","0"))
    match_gamma=float(os.environ.get("PROJECT_AUTONOMY_L4_MATCH_POTENTIAL_GAMMA","0.99"))
    checkpoint_meta["training_reward_config"]["l4_sensor_relative_velocity_potential"]={
        "scale":match_scale,"gamma":match_gamma,
        "formula":"gamma*phi(next)-phi(current); phi uses only valid fused 40D target-relative position/velocity and fusion age; desired radial closing 0.12m/s within unchanged capture-feasible interval",
        "actor_input_changed":False,"action_override":False,"training_only":True}
    checkpoint_meta["training_reward_config"]["l4_ttc_risk_cost"]={
        "coefficient":float(l4_ttc_risk_cost_coef),"safe_horizon_s":0.45,
        "formula":"-coefficient * max(0,(0.45-TTC)/0.45)^2; TTC=(distance_m-0.20)/radial_closing_mps for 0.20<distance<0.90 and positive radial closing",
        "stage":"L4 training only","actor_input":False,"action_override":False,
        "distance_source":"training reward only; never provided to Actor"}
    checkpoint_meta["training_reward_config"]["capture_band_penetration_cost"]={
        "coefficient_reward_per_m2_s":float(capture_band_risk_cost_coef),
        "boundary_m":0.26,"formula":"-k * max(0, boundary_m - true_center_distance_m)^2 * control_dt",
        "stage":"L3 training only","actor_input":False}
    files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}
    checkpoint_meta["file_sha256"]=files;write(dest/"metadata.json",checkpoint_meta)
    return dest,checkpoint_meta,audit


def run(source,stage,passed,steps,seed,run_id,resume=None,hard_worker=-1,learning_rate_override=None,ent_coef_override=None,target_contact_penalty_scale=None,current_workers=None,capture_hold_potential_scale=None,capture_hold_potential_gamma=None,action_distribution=None,capture_valid_step_reward_rate=None,gae_lambda_override=None,l3_warmup_worker=None,l3_warmup_speed_scale=None,l3_hard_profile=None,capture_band_risk_cost_coef=None,l3_capture_terminal_reward_scale=None,initial_action_std_scale=None,stop_after_catastrophic_screens=0,target_kl_override=None,stop_after_l3_regression_screens=0,historical_screen_interval_blocks=1,reference_kl_checkpoint=None,reference_kl_coef=None,l4_ttc_risk_cost_coef=None,critic_only_updates=0,gamma_override=None,fork_action_distribution=False,action_mean_penalty_coef=None):
    state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
    l4_match_potential_scale=float(os.environ.get("PROJECT_AUTONOMY_L4_MATCH_POTENTIAL_SCALE","0"))
    l4_match_potential_gamma=float(os.environ.get("PROJECT_AUTONOMY_L4_MATCH_POTENTIAL_GAMMA","0.99"))
    if (not np.isfinite(l4_match_potential_scale) or l4_match_potential_scale<0
            or not np.isfinite(l4_match_potential_gamma) or not 0<=l4_match_potential_gamma<=1
            or (l4_match_potential_scale>0 and stage!=4)):
        raise ValueError("invalid stage or value for L4 sensor relative-velocity potential")
    action_mean_penalty_request=action_mean_penalty_coef
    action_mean_penalty_coef=0.0 if action_mean_penalty_coef is None else float(action_mean_penalty_coef)
    if not np.isfinite(action_mean_penalty_coef) or action_mean_penalty_coef<0:
        raise ValueError("action mean penalty coefficient must be finite and nonnegative")
    if stage!=int(state["current_stage"]):raise RuntimeError(f"Requested L{stage}, state requires L{state['current_stage']}")
    progression=list(map(int,state.get("progression_stages",state.get("passed_stages",[]))))
    if list(map(int,passed))!=progression:raise RuntimeError("progression stage list differs from project state")
    if stage>0 and progression!=list(range(stage)):raise RuntimeError("all prior stages must be formally passed or explicitly waived for progression")
    gamma_override_cfg=ROOT/"outputs/algorithm_v24/NEXT_PPO_OVERRIDE.json"
    if gamma_override is None and stage==4 and gamma_override_cfg.is_file():
        override=json.loads(gamma_override_cfg.read_text(encoding="utf-8"))
        resume_step=int(json.loads((Path(resume)/"resume_state.json").read_text(encoding="utf-8")).get("global_step",-1)) if resume else -1
        if (bool(override.get("enabled",True)) and int(override.get("stage",-1))==4
                and resume_step>=int(override.get("minimum_resume_global_step",0))):
            gamma_override=float(override["gamma_override"])
    if (stage==7 and hard_worker==-1
            and os.environ.get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") != "1"):hard_worker=1
    lock=json.loads((ROOT/"outputs/project_autonomy/CANDIDATE_LOCK.json").read_text(encoding="utf-8"))
    source_resolved=Path(source).resolve()
    state_candidate=state.get("candidate_lock",{})
    allowed={Path(lock["checkpoint"]).resolve()}
    for value in (state.get("training",{}).get("current_checkpoint"),state_candidate.get("checkpoint")):
        if value:allowed.add(Path(value).resolve())
    if source_resolved not in allowed and not resume:
        raise RuntimeError("source is not an immutable project candidate or the currently passed checkpoint")
    if not resume and source_resolved==Path(state_candidate.get("checkpoint",".")).resolve():
        if state_candidate.get("model_sha256") and sha(source_resolved/"model.zip")!=state_candidate["model_sha256"]:
            raise RuntimeError("passed-stage model changed after project-state lock")
        if state_candidate.get("vecnormalize_sha256") and sha(source_resolved/"vecnormalize.pkl")!=state_candidate["vecnormalize_sha256"]:
            raise RuntimeError("passed-stage VecNormalize changed after project-state lock")
    if steps<=0 or steps%BLOCK:raise ValueError(f"steps must be a positive multiple of {BLOCK}")
    if resume:
        rstate=json.loads((Path(resume)/"resume_state.json").read_text(encoding="utf-8"))
        if action_mean_penalty_request is None:
            action_mean_penalty_coef=float(rstate.get("action_mean_penalty_coef",0.0))
        saved_progression=list(map(int,rstate.get("progression_stages",rstate.get("passed_stages",[]))))
        if int(rstate.get("stage",-1))!=stage or saved_progression!=list(map(int,passed)):
            # A formally confirmed candidate may be an earlier-stage checkpoint
            # (for example, an L3-trained policy that also passed L4 evaluation).
            # Permit that exact locked checkpoint to continue at the newly
            # promoted stage, while retaining its PPO/optimizer/normalizer state.
            lock=state.get("candidate_lock",{})
            confirmation_path=lock.get("stage_confirmation")
            promoted=False
            progression_lock=state.get("progression_lock",{})
            waiver=state.get("stage_waivers",{}).get(str(stage-1),{})
            if (int(state.get("current_stage",-1))==stage
                    and progression==list(map(int,passed))
                    and Path(progression_lock.get("checkpoint",".")).resolve()==Path(resume).resolve()
                    and bool(waiver.get("authorized_by_user"))
                    and int(waiver.get("stage",-1))==stage-1):
                promoted=True
                rstate["stage"]=stage
                rstate["passed_stages"]=list(map(int,state.get("passed_stages",[])))
                rstate["progression_stages"]=list(map(int,passed))
                rstate["block_index"]=0
                rstate["authorized_progression_waiver"]={"stage":stage-1,
                    "status":"WAIVED_FOR_PROGRESSION","checkpoint":str(Path(resume).resolve()),
                    "formal_pass_record_created":False}
            if (int(state.get("current_stage",-1))==stage
                    and progression==list(map(int,passed))
                    and Path(lock.get("checkpoint",".")).resolve()==Path(resume).resolve()
                    and confirmation_path and Path(confirmation_path).is_file()):
                confirmation=json.loads(Path(confirmation_path).read_text(encoding="utf-8"))
                promoted=(bool(confirmation.get("passed"))
                    and int(confirmation.get("next_stage",-1))==stage
                    and Path(confirmation.get("checkpoint",".")).resolve()==Path(resume).resolve())
            if not promoted:
                raise RuntimeError("resume checkpoint stage/history does not match the requested gate and is not the formally promoted checkpoint")
            rstate["stage"]=stage
            rstate["passed_stages"]=list(map(int,state.get("passed_stages",[])))
            rstate["progression_stages"]=list(map(int,passed))
            rstate["block_index"]=0
            rstate["promotion_resume"]={"from_stage":stage-1,"to_stage":stage,
                "progression_waived":bool(waiver.get("authorized_by_user")),
                "status":"WAIVED_FOR_PROGRESSION" if waiver.get("authorized_by_user") else "FORMAL_CONFIRMATION",
                "stage_confirmation":str(Path(confirmation_path).resolve()) if confirmation_path else None,
                "model_and_optimizer_preserved":True,"vecnormalize_preserved":True,
                "environment_resets_at_rollout_boundary":True}
        if target_contact_penalty_scale is None:
            target_contact_penalty_scale=float(rstate.get("target_contact_penalty_scale",1.0))
        if capture_hold_potential_scale is None:
            capture_hold_potential_scale=float(rstate.get("capture_hold_potential_scale",0.0))
        if capture_hold_potential_gamma is None:
            capture_hold_potential_gamma=float(rstate.get("capture_hold_potential_gamma",0.99))
        if current_workers is None:
            current_workers=int(rstate.get("current_workers",2))
        if capture_valid_step_reward_rate is None:
            capture_valid_step_reward_rate=float(rstate.get("capture_valid_step_reward_rate",0.0))
        if l3_warmup_worker is None:
            l3_warmup_worker=int(rstate.get("l3_warmup_worker",-1))
        if l3_warmup_speed_scale is None:
            # Passing --l3-warmup-worker -1 on resume explicitly returns all
            # active L4 workers to the full-speed task. Omitting the option
            # continues the checkpoint's current transition setting.
            if l3_warmup_worker == -1:
                l3_warmup_speed_scale=None
            else:
                l3_warmup_speed_scale=rstate.get("l3_warmup_speed_scale")
        if l3_hard_profile is None:
            l3_hard_profile=rstate.get("l3_hard_profile", "near_dynamic_approach")
        if capture_band_risk_cost_coef is None:
            capture_band_risk_cost_coef=float(rstate.get("capture_band_risk_cost_coef",0.0))
        if l3_capture_terminal_reward_scale is None:
            l3_capture_terminal_reward_scale=float(rstate.get("l3_capture_terminal_reward_scale",1.0))
        if l4_ttc_risk_cost_coef is None:
            l4_ttc_risk_cost_coef=float(rstate.get("l4_ttc_risk_cost_coef",0.0))
        saved_distribution=rstate.get("action_distribution","unbounded_diagonal_gaussian_with_env_clipping")
        requested_distribution=action_distribution
        distribution_fork = None
        if requested_distribution is not None and requested_distribution!=saved_distribution:
            if not fork_action_distribution:
                raise RuntimeError("resume action distribution differs from its checkpoint")
            if requested_distribution not in ACTION_DISTRIBUTIONS:
                raise RuntimeError("unsupported action-distribution fork")
            # This is an explicit algorithm branch: SB3 loads the same Actor,
            # Critic and optimizer tensors through the requested policy class.
            # Only the action likelihood changes; the task, Box and execution
            # mapping remain locked. The new distribution is saved at every
            # checkpoint so subsequent resumes no longer need this exception.
            action_distribution=requested_distribution
            distribution_fork={"source":saved_distribution,"target":requested_distribution,
                "actor_critic_optimizer_preserved":True,"action_box_unchanged":True}
        else:
            action_distribution=saved_distribution
        saved_std_scale=float(rstate.get("initial_action_std_scale",1.0))
        if initial_action_std_scale is not None and not np.isclose(float(initial_action_std_scale),saved_std_scale):
            raise RuntimeError("resume initial-action-std provenance differs from its checkpoint")
        initial_action_std_scale=saved_std_scale
        saved_ref_checkpoint=rstate.get("reference_kl_checkpoint")
        saved_ref_coef=float(rstate.get("reference_kl_coef",0.0))
        if (stage in (6, 7) and os.environ.get("PROJECT_AUTONOMY_DISABLE_REFERENCE_KL") == "1"
                and reference_kl_checkpoint is None and reference_kl_coef is None):
            saved_ref_checkpoint, saved_ref_coef = None, 0.0
        if reference_kl_checkpoint is not None and saved_ref_checkpoint is not None:
            if Path(reference_kl_checkpoint).resolve()!=Path(saved_ref_checkpoint).resolve():
                raise RuntimeError("resume reference-policy checkpoint differs from saved branch")
        elif reference_kl_checkpoint is not None and saved_ref_checkpoint is None and float(reference_kl_coef or 0.0)>0:
            raise RuntimeError("cannot add reference-policy KL midway through a non-reference branch")
        if reference_kl_checkpoint is None:reference_kl_checkpoint=saved_ref_checkpoint
        if reference_kl_coef is not None and not np.isclose(float(reference_kl_coef),saved_ref_coef):
            raise RuntimeError("resume reference-KL coefficient differs from its checkpoint")
        reference_kl_coef=saved_ref_coef
    else:
        rstate={}
        if l4_ttc_risk_cost_coef is None:l4_ttc_risk_cost_coef=0.0
    l4_ttc_risk_cost_coef=float(l4_ttc_risk_cost_coef)
    if not np.isfinite(l4_ttc_risk_cost_coef) or l4_ttc_risk_cost_coef<0:
        raise ValueError("L4 TTC risk cost coefficient must be finite and nonnegative")
    if l4_ttc_risk_cost_coef>0 and stage!=4:
        raise ValueError("L4 TTC risk shaping is only valid during L4 training")
    if reference_kl_coef is None:reference_kl_coef=0.0
    reference_kl_coef=float(reference_kl_coef)
    if not np.isfinite(reference_kl_coef) or reference_kl_coef<0:
        raise ValueError("reference-KL coefficient must be finite and nonnegative")
    if (reference_kl_coef>0)!=(reference_kl_checkpoint is not None):
        raise ValueError("reference-KL checkpoint and positive coefficient must be provided together")
    if initial_action_std_scale is None:initial_action_std_scale=1.0
    initial_action_std_scale=float(initial_action_std_scale)
    if not np.isfinite(initial_action_std_scale) or initial_action_std_scale<=0:
        raise ValueError("initial-action-std-scale must be finite and positive")
    # The intervention is applied only when branching from a source checkpoint;
    # resuming this branch uses the checkpoint's already-updated policy std.
    std_scale_to_apply=1.0 if resume else initial_action_std_scale
    stop_after_catastrophic_screens=int(stop_after_catastrophic_screens)
    if stop_after_catastrophic_screens<0:
        raise ValueError("stop-after-catastrophic-screens must be nonnegative")
    if l3_hard_profile is None:l3_hard_profile="near_dynamic_approach"
    if l3_hard_profile not in ProjectAutonomyEnv.L3_HARD_PROFILES:
        raise ValueError(f"unsupported L3 hard profile: {l3_hard_profile}")
    if capture_band_risk_cost_coef is None:capture_band_risk_cost_coef=0.0
    capture_band_risk_cost_coef=float(capture_band_risk_cost_coef)
    if not np.isfinite(capture_band_risk_cost_coef) or capture_band_risk_cost_coef<0:
        raise ValueError("capture-band risk cost coefficient must be finite and nonnegative")
    if capture_band_risk_cost_coef>0 and stage!=3:
        raise ValueError("capture-band risk cost is defined only for L3 training")
    if l3_capture_terminal_reward_scale is None:l3_capture_terminal_reward_scale=1.0
    l3_capture_terminal_reward_scale=float(l3_capture_terminal_reward_scale)
    if not np.isfinite(l3_capture_terminal_reward_scale) or not 0 < l3_capture_terminal_reward_scale <= 10:
        raise ValueError("L3 capture terminal reward scale must be finite and in (0, 10]")
    if l3_capture_terminal_reward_scale!=1.0 and stage!=3:
        raise ValueError("L3 capture terminal reward scale is defined only for L3 training")
    if action_distribution is None:action_distribution="unbounded_diagonal_gaussian_with_env_clipping"
    if action_distribution not in ACTION_DISTRIBUTIONS:
        raise ValueError(f"unsupported action distribution: {action_distribution}")
    if capture_valid_step_reward_rate is None:capture_valid_step_reward_rate=0.0
    capture_valid_step_reward_rate=float(capture_valid_step_reward_rate)
    if not np.isfinite(capture_valid_step_reward_rate) or capture_valid_step_reward_rate<0:
        raise ValueError("capture-valid-step reward rate must be finite and nonnegative")
    if target_contact_penalty_scale is None:target_contact_penalty_scale=1.0
    target_contact_penalty_scale=float(target_contact_penalty_scale)
    if not np.isfinite(target_contact_penalty_scale) or target_contact_penalty_scale<=0:
        raise ValueError("target-contact penalty scale must be finite and positive")
    if capture_hold_potential_scale is None:capture_hold_potential_scale=0.0
    if capture_hold_potential_gamma is None:capture_hold_potential_gamma=0.99
    capture_hold_potential_scale=float(capture_hold_potential_scale);capture_hold_potential_gamma=float(capture_hold_potential_gamma)
    if not np.isfinite(capture_hold_potential_scale) or capture_hold_potential_scale<0:
        raise ValueError("capture-hold potential scale must be finite and nonnegative")
    if not np.isfinite(capture_hold_potential_gamma) or not 0<=capture_hold_potential_gamma<=1:
        raise ValueError("capture-hold potential gamma must be in [0,1]")
    if current_workers is None:current_workers=2
    current_workers=int(current_workers)
    if stage>=2 and current_workers not in (2,3,4):
        raise ValueError("current-workers must be 2, 3, or 4 at stages 2..7")
    if stage<2:current_workers=2
    block_index=int(rstate.get("block_index",0));interactions=int(rstate.get("additional_interactions",0))
    stages=stage_map(stage,passed,block_index,current_workers)
    if l3_warmup_worker is None:l3_warmup_worker=-1
    l3_warmup_worker=int(l3_warmup_worker)
    if l3_warmup_worker not in (-2,-1,0,1,2,3):raise ValueError("speed transition worker must be -1, -2 (all active L4 workers), or an index 0..3")
    if l3_warmup_speed_scale is not None:
        l3_warmup_speed_scale=float(l3_warmup_speed_scale)
        all_l4 = stage==4 and l3_warmup_worker==-2 and stages.count(4)>=1
        one_worker = l3_warmup_worker>=0 and l3_warmup_worker<4 and stages[l3_warmup_worker]==stage
        if stage not in (3,4) or not (all_l4 or one_worker):
            raise ValueError("speed transition must target an active L3/L4 worker or all active L4 workers")
        low=float(STAGES[stage-1]["speed_scale"]); high=float(STAGES[stage]["speed_scale"])
        if not np.isfinite(l3_warmup_speed_scale) or not low<l3_warmup_speed_scale<high:
            raise ValueError("speed transition scale must be strictly between adjacent curriculum levels")
    elif l3_warmup_worker!=-1:
        raise ValueError("specify an L3 warmup speed whenever a warmup worker is selected")
    if hard_worker>=0 and stage in (3,4,5):
        if stages[hard_worker]!=stage:
            raise ValueError("hard-resampling worker must be assigned to the active L3/L4/L5 course")
        if stage==4 and l3_hard_profile not in ("near_dynamic_approach","dynamic_braking","head_on_dynamic"):
            raise ValueError("L4 hard resampling only supports legal approach subsets")
        if stage==5 and l3_hard_profile not in ("l5_capture_approach","l5_capture_window","l5_target_closing"):
            raise ValueError("L5 hard resampling supports only validated legal approach/capture-window subsets")
    elif stage==3 and l3_hard_profile!="near_dynamic_approach":
        raise ValueError("a nondefault L3 hard profile requires --hard-worker")
    elif stage==4 and l3_hard_profile!="near_dynamic_approach":
        raise ValueError("a nondefault L4 hard profile requires --hard-worker")
    elif stage==5 and l3_hard_profile not in ("near_dynamic_approach","l5_capture_approach","l5_capture_window","l5_target_closing"):
        raise ValueError("a nondefault L5 hard profile requires --hard-worker")
    run_dir=OUT/f"L{stage}"/run_id
    if run_dir.exists() and any(run_dir.iterdir()):raise FileExistsError(f"Refusing to overwrite training run {run_dir}; use a new run-id")
    run_dir.mkdir(parents=True,exist_ok=True)
    state=json.loads(STATE_PATH.read_text(encoding="utf-8"));state["current_status"]=f"preparing L{stage} pure PPO continuation";state["training"].update(active=False,current_seed=int(seed),current_checkpoint=str(resume or source),next_action="restore PPO, optimizer, VecNormalize and worker RNG before training")
    state["latest_training_run"]=dict(stage=stage,run_id=run_id,path=str(run_dir),global_step=None,additional_interactions=interactions,worker_stages=stages)
    write(STATE_PATH,state)
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads()!=1:raise
    if hard_worker not in (-1,0,1,2,3):raise ValueError("hard_worker must be -1 or a worker index 0..3")
    if stage not in (3,4,5,7) and hard_worker>=0:
        raise ValueError("hard resampling is only validated for L3/L4/L5 approach or L7 profiles")
    model,norm,source_info=restore(resume or source,stage,passed,seed,run_dir,rstate or None,hard_worker,learning_rate_override,ent_coef_override,target_contact_penalty_scale,current_workers,capture_hold_potential_scale,capture_hold_potential_gamma,action_distribution,capture_valid_step_reward_rate,gae_lambda_override,l3_warmup_worker,l3_warmup_speed_scale,l3_hard_profile,capture_band_risk_cost_coef,l3_capture_terminal_reward_scale,std_scale_to_apply,reference_kl_checkpoint,reference_kl_coef,l4_ttc_risk_cost_coef,gamma_override)
    if fork_action_distribution and rstate:
        prior_distribution=rstate.get("action_distribution","unbounded_diagonal_gaussian_with_env_clipping")
        if prior_distribution!=action_distribution:
            source_info["action_distribution_fork"]={"source":prior_distribution,"target":action_distribution,
                "actor_critic_optimizer_preserved":True,"action_box_unchanged":True,
                "environment_state":"reset at rollout boundary; RNG restored; MuJoCo state not serialized"}
    source_info["branch_initial_action_std_scale"]=initial_action_std_scale
    if target_kl_override is not None:
        target_kl_override=float(target_kl_override)
        if not np.isfinite(target_kl_override) or target_kl_override<=0:
            norm.close();raise ValueError("target-KL override must be finite and positive")
        model.target_kl=target_kl_override
    source_info["target_kl_override"]=target_kl_override
    model.action_mean_penalty_coef=action_mean_penalty_coef
    stop_after_l3_regression_screens=int(stop_after_l3_regression_screens)
    if stop_after_l3_regression_screens<0:
        norm.close();raise ValueError("stop-after-l3-regression-screens must be nonnegative")
    historical_screen_interval_blocks=int(historical_screen_interval_blocks)
    if historical_screen_interval_blocks<1:
        norm.close();raise ValueError("historical-screen-interval-blocks must be at least one")
    source_info["action_std_scale_applied_this_restore"]=std_scale_to_apply
    if capture_hold_potential_scale>0 and abs(float(model.gamma)-capture_hold_potential_gamma)>1e-9:
        norm.close();raise RuntimeError("capture-hold potential gamma must match PPO gamma")
    run_start_global_step=int(model.num_timesteps)
    run_start_interactions=int(interactions)
    norm.training=True;norm.norm_reward=True
    # Apply only future-reset assignments. Existing episodes retain their current task.
    for i,s in enumerate(stages):norm.env_method("set_fixed_stage",int(s),indices=i)
    l6_reward_cfg = l6_reward_shaping_config()
    l6_reward_active = stage >= 6 and any(l6_reward_cfg[key] > 0 for key in (
        "exploration_novelty_reward_per_cell", "last_seen_progress_reward_per_m",
        "geometric_obstacle_cost_per_step", "in_place_spin_cost_per_step",
        "lidar_clearance_potential_coef", "fused_approach_potential_coef",
        "reacquisition_event_reward"))
    config=dict(algorithm="Standard Full-Action PPO",stage=stage,passed_stages=list(map(int,state.get("passed_stages",[]))),progression_stages=list(passed),source_checkpoint=str(resume or source),
        source_info=source_info,training_seed=int(seed),worker_allocation=("all workers fixed to the current course" if current_workers==4 else "fixed current-course workers; remaining workers rotate through passed courses at reset boundaries"),
        current_course_workers=current_workers,
        current_worker_stages=stages,hard_resampling_workers=([hard_worker] if hard_worker>=0 else []),
        obstacle_specialty_by_worker=(
            ["standard", "standard", "dynamic_capture", "avoid_reacquire"]
            if stage in (6, 7) and os.environ.get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") == "1"
            else None),
        l6_training_curriculum={
            key: os.environ[key] for key in (
                "PROJECT_AUTONOMY_L6_TRAIN_SPEED", "PROJECT_AUTONOMY_L6_TRAIN_SECONDS",
                "PROJECT_AUTONOMY_L6_SLOW_WORKERS") if stage == 6 and key in os.environ},
        target_motion_policy={
            "stationary_for_future_stages": os.environ.get("PROJECT_AUTONOMY_TARGET_STATIONARY", "0").strip().lower()
                in ("1", "true", "yes"),
            "scope": "training and explicitly matched evaluation; historical records unchanged",
        },
        gamma_override=gamma_override,gamma_effective=float(model.gamma),
        hard_resampling_profile=(f"l{stage}_{l3_hard_profile}" if stage in (3,4,5) and hard_worker>=0 else
                                 "L7_failure_profile_cycle" if stage==7 and hard_worker>=0 else None),
        l3_hard_profile=l3_hard_profile,
        capture_band_risk_cost_coef=capture_band_risk_cost_coef,
        l4_ttc_risk_cost_coef=l4_ttc_risk_cost_coef,
        l3_capture_terminal_reward_scale=l3_capture_terminal_reward_scale,
        capture_band_risk_boundary_m=(0.26 if capture_band_risk_cost_coef>0 else None),
        l3_hard_profile_distance_range_m=(list(ProjectAutonomyEnv.L3_HARD_PROFILES[l3_hard_profile])
            if stage in (3,4,5) and hard_worker>=0 else None),
        task_steps_weighted=True,observation_dim=40,action_dim=2,control_hz=20,hardware_lock_sha256=LOCK_SHA,
        obstacle_shape_policy="square_prism_v2.7",obstacle_shape_policy_sha256=OBSTACLE_SHAPE_POLICY_SHA256,
        scene_xml_sha256=SCENE_SHA256,
        original_reward=True,collision_cost=0.,risk_reward=capture_band_risk_cost_coef,
        training_reward_variant=("original_plus_L6_search_clearance" if l6_reward_active else
            "original_plus_L4_sensor_relative_velocity_potential" if l4_match_potential_scale else
            "original_plus_L4_TTC_risk_cost" if l4_ttc_risk_cost_coef else
            "original_plus_L3_capture_terminal_bonus_scale" if l3_capture_terminal_reward_scale!=1.0 else
            "original_plus_L3_capture_band_penetration_cost" if capture_band_risk_cost_coef else "original"),
        l6_search_clearance_reward=l6_reward_cfg,
        l4_sensor_relative_velocity_potential=dict(scale=l4_match_potential_scale,gamma=l4_match_potential_gamma,
            source="locked 40D fused observation only",actor_input_changed=False,action_override=False,
            formula="gamma*phi(next)-phi(current); phi=scale*Gaussian(distance around 0.30m)*Gaussian estimated radial closing around 0.12m/s)*exp(-fusion_age/0.25s)"),
        shield=False,final_holdout_used=False,
        learning_rate_override=(float(learning_rate_override) if learning_rate_override is not None else None),
        ent_coef_override=(float(ent_coef_override) if ent_coef_override is not None else None),
        target_contact_penalty_scale=target_contact_penalty_scale,
        capture_hold_potential_scale=capture_hold_potential_scale,
        capture_hold_potential_gamma=capture_hold_potential_gamma,
        capture_valid_step_reward_rate=capture_valid_step_reward_rate,
        gae_lambda_override=(float(gae_lambda_override) if gae_lambda_override is not None else None),
        gae_lambda_effective=float(model.gae_lambda),
        l3_warmup_worker=l3_warmup_worker,l3_warmup_speed_scale=l3_warmup_speed_scale,
        action_distribution=action_distribution,
        initial_action_std_scale=initial_action_std_scale,
        target_kl_override=target_kl_override,
        target_kl_effective=(None if model.target_kl is None else float(model.target_kl)),
        reference_kl=dict(checkpoint=(str(reference_kl_checkpoint) if reference_kl_checkpoint else None),
            coefficient=reference_kl_coef,reference_model_sha256=(sha(Path(reference_kl_checkpoint)/"model.zip")
                if reference_kl_checkpoint else None)),
        reference_kl_definition="mean_statewise_analytic_KL(reference_diagonal_Gaussian || current_diagonal_Gaussian); PPO clipped objective remains active",
        action_mean_bound_penalty=dict(coefficient=action_mean_penalty_coef,
            formula="coefficient * mean(relu(abs(policy Gaussian mean)-1)^2)",
            applied_only_outside_normalized_action_bounds=True,training_only=True,
            actor_architecture_changed=False,action_space_changed=False,actor_deployment_changed=False),
        l3_regression_screen_stop=dict(consecutive_screens=stop_after_l3_regression_screens,
            criterion="L3 n=4 screen has captures<=2 or target contacts>=2 or stopped_fraction>=0.60; consecutive screens only; disabled when 0"),
        historical_screen_interval_blocks=historical_screen_interval_blocks,
        checkpoint_interval_steps=BLOCK,screen_episodes_per_stage=SCREEN_N,
        additional_steps_requested=int(steps),environment_state_resume="RNG restored; simulator reset; MuJoCo state not serialized")
    if int(critic_only_updates)<0 or int(critic_only_updates)>8:
        norm.close();raise ValueError("critic-only updates must be between 0 and 8 rollout updates")
    config["critic_only_adaptation"]={"requested_rollout_updates":int(critic_only_updates),
        "method":"freeze Actor parameters while optimizing Critic on fresh on-policy PPO rollouts; no demonstrations, replay, or action substitution",
        "actor_frozen_exactly_unchanged":None,"completed_rollout_updates":0}
    config["catastrophic_screen_stop"]={"consecutive_screens":stop_after_catastrophic_screens,
        "criteria":"any monitored course has captures <= floor(0.25*N), collisions >= ceil(0.75*N), timeouts >= ceil(0.75*N), or stopped_fraction >= 0.60; disabled when 0",
        "rollback_target":str(resume or source)}
    if l3_hard_profile == "mined_dynamic_contacts":
        bank = Path(os.environ["PROJECT_AUTONOMY_L3_CONTACT_BANK"]).resolve()
        config["l3_contact_training_bank"] = {"path": str(bank), "sha256": sha(bank)}
    write(run_dir/"run_config.json",config)
    history=json.loads((run_dir/"training_history.json").read_text(encoding="utf-8")) if (run_dir/"training_history.json").exists() else []
    completed=0;counted_this_run=0;started=time.perf_counter();catastrophic_streak=0;l3_regression_streak=0;early_stop_reason=None
    credit_audit=None
    if os.environ.get("PROJECT_AUTONOMY_GAE_AUDIT","0")=="1":
        credit_audit=GAECreditAudit(run_dir/"gae_credit_audit.jsonl",gamma=model.gamma,
            gae_lambda=model.gae_lambda,n_envs=N_ENVS,
            episode_cache=[deque(maxlen=30) for _ in range(N_ENVS)],episode_ids=[0]*N_ENVS)
        config["gae_credit_audit"]={"enabled":True,"file":"gae_credit_audit.jsonl",
            "scope":"read-only rollout rewards, values, TD residuals, GAE advantages, actions and post-update ratios",
            "advantage_normalization":"rollout-wide diagnostic only; SB3 train metrics provide actual minibatch training summaries"}
        write(run_dir/"run_config.json",config)
    state=json.loads(STATE_PATH.read_text(encoding="utf-8"));state["current_status"]=f"training L{stage} with pure PPO";state["training"].update(active=True,current_seed=int(seed),current_checkpoint=str(resume or source),next_action=f"continue L{stage}; save a full checkpoint every {BLOCK} PPO transitions")
    write(STATE_PATH,state)
    critic_adapt_state=None;critic_uninstall=None
    if critic_only_updates:
        critic_adapt_state,critic_uninstall=install_critic_only_updates(model,critic_only_updates)
    try:
        while completed<steps:
            stages=stage_map(stage,passed,block_index,current_workers)
            for i,s in enumerate(stages):norm.env_method("set_fixed_stage",int(s),indices=i)
            before=int(model.num_timesteps);callback=Telemetry(stages,credit_audit);block_started=time.perf_counter()
            if credit_audit is not None:
                original_train=model.train
                train_instance_sentinel=object();prior_train_instance_value=model.__dict__.get("train",train_instance_sentinel)
                buffer=model.rollout_buffer;original_get=buffer.get
                get_instance_sentinel=object();prior_get_instance_value=buffer.__dict__.get("get",get_instance_sentinel)
                def audited_get(batch_size=None):
                    for rollout_data in original_get(batch_size):
                        credit_audit.record_minibatch_advantage(
                            rollout_data.advantages,bool(model.normalize_advantage))
                        yield rollout_data
                def audited_train():
                    buffer.get=audited_get
                    try:
                        original_train()
                        credit_audit.after_update(model)
                    finally:
                        if prior_get_instance_value is get_instance_sentinel:buffer.__dict__.pop("get",None)
                        else:buffer.get=prior_get_instance_value
                model.train=audited_train
                try:model.learn(BLOCK,callback=callback,reset_num_timesteps=False)
                finally:
                    if prior_train_instance_value is train_instance_sentinel:
                        model.__dict__.pop("train",None)
                    else:model.train=prior_train_instance_value
            else:
                model.learn(BLOCK,callback=callback,reset_num_timesteps=False)
            if critic_uninstall is not None:
                critic_uninstall();critic_uninstall=None
                source_info["critic_only_adaptation"]={**critic_adapt_state,
                    "actor_frozen_exactly_unchanged":bool(critic_adapt_state["actor_unchanged"]),
                    "scope":"initial rollout updates of this branch only"}
            train_elapsed=time.perf_counter()-block_started
            if int(model.num_timesteps)!=before+BLOCK:raise RuntimeError("PPO environment step accounting mismatch")
            completed+=BLOCK;interactions+=BLOCK;block_index+=1;global_step=int(model.num_timesteps)
            audit=callback.snapshot();evals={}
            # Persist the full PPO/optimizer/normalizer/RNG state at the rollout
            # boundary before evaluation work can fail or be interrupted.
            save_started=time.perf_counter()
            dest,meta,audit=save_checkpoint(model,norm,run_dir,stage,passed,stages,block_index,interactions,source_info,audit,evals,seed,target_contact_penalty_scale,current_workers,capture_hold_potential_scale,capture_hold_potential_gamma,action_distribution,capture_valid_step_reward_rate,l3_warmup_worker,l3_warmup_speed_scale,l3_hard_profile,capture_band_risk_cost_coef,l3_capture_terminal_reward_scale,initial_action_std_scale,l4_ttc_risk_cost_coef,action_mean_penalty_coef)
            checkpoint_save_elapsed=time.perf_counter()-save_started
            state=json.loads(STATE_PATH.read_text(encoding="utf-8"));state["current_status"]=f"training L{stage} with pure PPO; checkpoint saved, evaluation pending"
            state["training"].update(active=True,current_seed=seed,current_checkpoint=str(dest),
                additional_interactions_under_project_autonomy=int(state["training"].get("additional_interactions_under_project_autonomy",0))+BLOCK,
                next_action=f"evaluate L{stage} and every passed historical stage")
            counted_this_run+=BLOCK
            state["latest_training_run"]=dict(stage=stage,run_id=run_id,path=str(run_dir),global_step=global_step,
                additional_interactions=interactions,worker_stages=stages,current_course_workers=current_workers,evaluation_status="pending")
            write(STATE_PATH,state)
            write(run_dir/"progress.json",dict(stage=stage,passed_stages=list(map(int,state.get("passed_stages",[]))),progression_stages=list(passed),source_checkpoint=str(source),
                global_step=global_step,additional_interactions=interactions,requested_interactions=steps,
                last_checkpoint=str(dest),last_evaluations={},worker_stages_next_block=stage_map(stage,passed,block_index,current_workers),
                evaluation_status="pending",final_holdout_used=False))
            monitor_stages=[stage]
            if (not os.environ.get("PROJECT_AUTONOMY_EXPLORATION_FORK")
                    and (block_index % historical_screen_interval_blocks == 0 or completed >= steps)):
                monitor_stages=sorted(set(list(passed)+[stage]))
            evaluation_started=time.perf_counter()
            for s in monitor_stages:
                result,path=evaluate_course(model,norm,s,global_step,run_dir)
                evals[str(s)]={"summary":result,"path":path}
            evaluation_elapsed=time.perf_counter()-evaluation_started
            meta["evaluations"]=evals;meta["evaluation_completed"]=True
            write(dest/"metadata.json",meta)
            row=dict(global_step=global_step,additional_interactions=interactions,stage=stage,worker_stages=stages,current_course_workers=current_workers,
                monitored_stages=monitor_stages,
                l3_warmup_worker=l3_warmup_worker,l3_warmup_speed_scale=l3_warmup_speed_scale,
                l3_hard_profile=l3_hard_profile,
                capture_band_risk_cost_coef=capture_band_risk_cost_coef,
                l3_capture_terminal_reward_scale=l3_capture_terminal_reward_scale,
                 l4_ttc_risk_cost_coef=l4_ttc_risk_cost_coef,
                target_contact_penalty_scale=target_contact_penalty_scale,
                worker_stage_environment_steps=audit["worker_stage_environment_steps"],aggregate_stage_environment_steps=audit["aggregate_stage_environment_steps"],
                worker_blue_speed_scale_environment_steps=audit["worker_blue_speed_scale_environment_steps"],
                training_seconds=train_elapsed,checkpoint_save_seconds=checkpoint_save_elapsed,
                evaluation_seconds=evaluation_elapsed,screen_episodes_per_stage=SCREEN_N,
                training_fps=BLOCK/max(train_elapsed,1e-6),evaluations=evals,checkpoint=str(dest),
                ppo_metrics=meta["ppo_metrics"],final_holdout_used=False)
            history.append(row);write(run_dir/"training_history.json",history)
            progress=dict(stage=stage,passed_stages=list(map(int,state.get("passed_stages",[]))),progression_stages=list(passed),source_checkpoint=str(source),global_step=global_step,
                additional_interactions=interactions,requested_interactions=steps,last_checkpoint=str(dest),last_evaluations=evals,
                last_evaluated_stages=monitor_stages,
                worker_stages_next_block=stage_map(stage,passed,block_index,current_workers),current_course_workers=current_workers,final_holdout_used=False)
            write(run_dir/"progress.json",progress)
            state=json.loads(STATE_PATH.read_text(encoding="utf-8"));state["current_status"]=f"training L{stage} with pure PPO";state["training"].update(active=True,current_seed=seed,current_checkpoint=str(dest),next_action=f"continue L{stage} PPO; evaluate all historical stages")
            state["latest_training_run"]=dict(stage=stage,run_id=run_id,path=str(run_dir),global_step=global_step,additional_interactions=interactions,worker_stages=stages,current_course_workers=current_workers)
            write(STATE_PATH,state)
            print(json.dumps(dict(stage=stage,global_step=global_step,additional=interactions,worker_stages=stages,
                actual_stage_steps=audit["aggregate_stage_environment_steps"],evaluations={k:{q:v["summary"].get(q) for q in ("captures","collisions","timeouts","capture_rate","collision_rate","stopped_fraction")} for k,v in evals.items()},checkpoint=str(dest)),ensure_ascii=False),flush=True)
            if stop_after_catastrophic_screens:
                n=int(SCREEN_N);low_capture=int(np.floor(.25*n));high_event=int(np.ceil(.75*n))
                catastrophic=[]
                for course,result in evals.items():
                    summary=result["summary"]
                    if (int(summary.get("captures",0))<=low_capture
                        or int(summary.get("collisions",0))>=high_event
                        or int(summary.get("timeouts",0))>=high_event
                        or float(summary.get("stopped_fraction",0.0))>=0.60):
                        catastrophic.append(int(course))
                catastrophic_streak=catastrophic_streak+1 if catastrophic else 0
                if catastrophic_streak>=stop_after_catastrophic_screens:
                    early_stop_reason={"consecutive_catastrophic_screens":catastrophic_streak,
                        "courses":catastrophic,"screen_episodes_per_course":n,
                        "rollback_checkpoint":str(resume or source),"last_saved_experimental_checkpoint":str(dest)}
                    write(run_dir/"AUTO_ROLLBACK.json",dict(stage=stage,run_id=run_id,reason=early_stop_reason,
                        actual_transitions_in_run=completed,global_step=global_step,final_holdout_used=False))
                    state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
                    state["training"].update(current_checkpoint=str(resume or source),active=True,
                        next_action=f"catastrophic development regression; rollback to {resume or source}")
                    state["current_status"]=f"L{stage} run stopped by repeated catastrophic development screens; full checkpoint rollback target recorded"
                    state["latest_training_run"]["automatic_rollback"]={"from":str(dest),"to":str(resume or source),"reason":early_stop_reason}
                    write(STATE_PATH,state)
                    break
            if stage==3 and stop_after_l3_regression_screens and "3" in evals:
                n=int(SCREEN_N);summary=evals["3"]["summary"]
                bad=(int(summary.get("captures",0))<=int(np.floor(n/2))
                    or int(summary.get("collisions",0))>=int(np.ceil(n/2))
                    or float(summary.get("stopped_fraction",0.0))>=0.60)
                l3_regression_streak=l3_regression_streak+1 if bad else 0
                if l3_regression_streak>=stop_after_l3_regression_screens:
                    early_stop_reason={"kind":"repeated_L3_development_regression",
                        "consecutive_screens":l3_regression_streak,"screen_episodes":n,
                        "last_L3_summary":summary,"rollback_checkpoint":str(resume or source),
                        "last_saved_experimental_checkpoint":str(dest)}
                    write(run_dir/"AUTO_ROLLBACK.json",dict(stage=stage,run_id=run_id,
                        reason=early_stop_reason,actual_transitions_in_run=completed,
                        global_step=global_step,final_holdout_used=False))
                    state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
                    state["training"].update(current_checkpoint=str(resume or source),active=True,
                        next_action=f"repeated L3 development regression; rollback to {resume or source}")
                    state["current_status"]="L3 run stopped after repeated development regression; full checkpoint rollback target recorded"
                    state["latest_training_run"]["automatic_rollback"]={"from":str(dest),
                        "to":str(resume or source),"reason":early_stop_reason}
                    write(STATE_PATH,state)
                    break
    except Exception as exc:
        current_run_transitions=max(0,int(model.num_timesteps)-run_start_global_step) if "model" in locals() else 0
        uncaptured=max(0,current_run_transitions-counted_this_run)
        failure=dict(stage=stage,run_id=run_id,source_checkpoint=str(resume or source),
            saved_checkpoint=(str(dest) if "dest" in locals() and Path(dest).exists() else None),
            global_step=int(model.num_timesteps) if "model" in locals() else None,
            additional_interactions_completed=run_start_interactions+current_run_transitions,
            current_run_transitions=current_run_transitions,
            unsaved_transitions_not_in_checkpoint=uncaptured,
            error_type=type(exc).__name__,error=str(exc),recoverable=bool("dest" in locals() and Path(dest).exists()),
            final_holdout_used=False)
        write(run_dir/"failed_attempt.json",failure)
        state=json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state["training"]["additional_interactions_under_project_autonomy"]=int(state["training"].get("additional_interactions_under_project_autonomy",0))+uncaptured
        state["training"].update(active=False,next_action=f"resume or diagnose failed L{stage} run {run_id}")
        state["current_status"]=f"L{stage} training attempt interrupted; checkpoint and interaction cost recorded"
        write(STATE_PATH,state)
        raise
    finally:
        if critic_uninstall is not None:critic_uninstall()
        norm.close()
        state=json.loads(STATE_PATH.read_text(encoding="utf-8"));state["training"]["active"]=False;write(STATE_PATH,state)
    write(run_dir/"completed_chunk.json",dict(stage=stage,source_checkpoint=str(source),resume_from=str(resume) if resume else None,
        additional_interactions=completed,total_branch_interactions=interactions,final_global_step=int(model.num_timesteps),
        final_checkpoint=str(run_dir/"checkpoints"/f"step_{int(model.num_timesteps):09d}"),elapsed_wall_s=time.perf_counter()-started,
        final_holdout_used=False,completed=completed>=steps,early_stopped=early_stop_reason is not None,
        early_stop_reason=early_stop_reason))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--stage",type=int,required=True,choices=range(8));p.add_argument("--passed",type=int,nargs="*",default=[]);p.add_argument("--steps",type=int,default=65536);p.add_argument("--seed",type=int,default=2433001);p.add_argument("--run-id",required=True);p.add_argument("--resume",type=Path);p.add_argument("--hard-worker",type=int,default=-1);p.add_argument("--learning-rate-override",type=float,default=None);p.add_argument("--ent-coef-override",type=float,default=None);p.add_argument("--target-contact-penalty-scale",type=float,default=None);p.add_argument("--current-workers",type=int,default=None);p.add_argument("--capture-hold-potential-scale",type=float,default=None);p.add_argument("--capture-hold-potential-gamma",type=float,default=None);p.add_argument("--capture-valid-step-reward-rate",type=float,default=None);p.add_argument("--gae-lambda-override",type=float,default=None);p.add_argument("--gamma-override",type=float,default=None);p.add_argument("--l3-warmup-worker",type=int,default=None);p.add_argument("--l3-warmup-speed-scale",type=float,default=None);p.add_argument("--l3-hard-profile",choices=sorted(ProjectAutonomyEnv.L3_HARD_PROFILES),default=None);p.add_argument("--capture-band-risk-cost-coef",type=float,default=None);p.add_argument("--l3-capture-terminal-reward-scale",type=float,default=None);p.add_argument("--l4-ttc-risk-cost-coef",type=float,default=None);p.add_argument("--initial-action-std-scale",type=float,default=None);p.add_argument("--critic-only-updates",type=int,default=0);p.add_argument("--stop-after-catastrophic-screens",type=int,default=0);p.add_argument("--target-kl-override",type=float,default=None,help="set SB3 PPO's target_kl for a new branch or override at resume");p.add_argument("--stop-after-l3-regression-screens",type=int,default=0,help="rollback after consecutive L3 screens have >=50%% contacts, <=50%% captures or >=60%% stopped steps");p.add_argument("--historical-screen-interval-blocks",type=int,default=1,help="evaluate passed courses every N 8192-step blocks and always at the final checkpoint");p.add_argument("--reference-kl-checkpoint",type=Path,default=None,help="locked pure-PPO checkpoint used only as a frozen KL regularizer, never for actions");p.add_argument("--reference-kl-coef",type=float,default=None,help="coefficient for analytic KL(reference_diagonal_Gaussian || current_diagonal_Gaussian)");p.add_argument("--action-mean-penalty-coef",type=float,default=None,help="train-only penalty on Gaussian action means outside normalized [-1,1]");p.add_argument("--action-distribution",choices=ACTION_DISTRIBUTIONS,default=None);p.add_argument("--fork-action-distribution",action="store_true",help="start an explicit PPO branch with a new action likelihood while preserving actor, critic, optimizer and VecNormalize");p.add_argument("--squashed-actions",action="store_true",help="legacy alias for tanh_squashed_diagonal_gaussian")
    a=p.parse_args()
    if a.squashed_actions:
        if a.action_distribution is not None:p.error("use either --squashed-actions or --action-distribution")
        a.action_distribution="tanh_squashed_diagonal_gaussian"
    run(a.source,a.stage,a.passed,a.steps,a.seed,a.run_id,a.resume,a.hard_worker,a.learning_rate_override,a.ent_coef_override,a.target_contact_penalty_scale,a.current_workers,a.capture_hold_potential_scale,a.capture_hold_potential_gamma,a.action_distribution,a.capture_valid_step_reward_rate,a.gae_lambda_override,a.l3_warmup_worker,a.l3_warmup_speed_scale,a.l3_hard_profile,a.capture_band_risk_cost_coef,a.l3_capture_terminal_reward_scale,a.initial_action_std_scale,a.stop_after_catastrophic_screens,a.target_kl_override,a.stop_after_l3_regression_screens,a.historical_screen_interval_blocks,a.reference_kl_checkpoint,a.reference_kl_coef,a.l4_ttc_risk_cost_coef,a.critic_only_updates,a.gamma_override,a.fork_action_distribution,a.action_mean_penalty_coef)
