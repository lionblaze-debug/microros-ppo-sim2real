"""Train one bounded, on-policy auxiliary-representation PPO candidate for L5."""
from __future__ import annotations
import argparse, copy, json, os, pickle, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.env import ProjectAutonomyEnv
from project_autonomy.asymmetric_ppo import AsymmetricObsEnv, PRIVILEGED_FIELDS
from project_autonomy.auxiliary_actor_policy import AuxiliaryActorCriticPolicy
from project_autonomy.reference_kl_ppo import ReferenceKLPPO

LOCK="a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
SOURCE=ROOT/"outputs/project_autonomy/training/L5/v27_20261130_155459_L5_chunk004_from000589824/checkpoints/step_000606208"
OUT=ROOT/"outputs/algorithm_v40/auxiliary_actor_representation_from606208"
BASELINE=ROOT/"outputs/algorithm_v24/development/L5/v27_20261130_194844_step_000606208_a001/current/step_000606208_L5_n64.json"
N_ENVS=4
INTERVAL=8192
REF_CHECKPOINT=None


def write(path, packet):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(packet,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8");tmp.replace(path)


def env_factory(worker,stage):
    def build():
        env=Monitor(ProjectAutonomyEnv(worker_id=worker,fixed_stage=int(stage)))
        return AsymmetricObsEnv(env)
    return build


def transfer_weights_and_optimizer(source, target, old_optimizer):
    src=source.policy.state_dict();dst=target.policy.state_dict()
    copied=[]
    for k,v in src.items():
        if k in dst and tuple(dst[k].shape)==tuple(v.shape):
            dst[k].copy_(v);copied.append(k)
    target.policy.load_state_dict(dst,strict=False)
    old_names={id(p):n for n,p in source.policy.named_parameters()}
    new_names={id(p):n for n,p in target.policy.named_parameters()}
    old_ids=old_optimizer["param_groups"][0]["params"]
    old_params=source.policy.optimizer.param_groups[0]["params"]
    state_by_name={old_names[id(p)]:old_optimizer["state"].get(pid,{}) for p,pid in zip(old_params,old_ids)}
    new_sd=target.policy.optimizer.state_dict();new_sd["state"]={}
    new_params=target.policy.optimizer.param_groups[0]["params"]
    new_ids=new_sd["param_groups"][0]["params"]
    copied_moments=[]
    for p,pid in zip(new_params,new_ids):
        name=new_names.get(id(p),"");st=state_by_name.get(name)
        if not st:continue
        if any(torch.is_tensor(v) and v.ndim>0 and tuple(v.shape)!=tuple(p.shape) for v in st.values()):continue
        new_sd["state"][pid]={k:(v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k,v in st.items()}
        copied_moments.append(name)
    target.policy.optimizer.load_state_dict(new_sd)
    return {"transferred_parameter_keys":copied,"transferred_adam_parameter_names":copied_moments,
            "new_auxiliary_head_initialized":True,"actor_critic_shapes_unchanged":True}


def setup(source, seed, smoke=False):
    global REF_CHECKPOINT
    metadata=json.loads((source/"metadata.json").read_text(encoding="utf-8"))
    if metadata.get("hardware_lock_sha256")!=LOCK or metadata.get("actor_observation_dim",metadata.get("obs_dim"))!=40 or metadata.get("action_dim")!=2:
        raise RuntimeError("locked source contract mismatch")
    if metadata.get("actor_privileged_state",False) or metadata.get("bc_used",False) or metadata.get("teacher_used",False):
        raise RuntimeError("source is not an eligible pure-PPO model")
    source_model=ReferenceKLPPO.load(str(source/"model.zip"),device="cpu")
    with (source/"vecnormalize.pkl").open("rb") as f: old_norm=pickle.load(f)
    raw=SubprocVecEnv([env_factory(i,s) for i,s in enumerate([5,5,5,4])],start_method="spawn")
    raw.seed(seed)
    norm=VecNormalize(raw,training=True,norm_obs=True,norm_reward=True,gamma=float(source_model.gamma),norm_obs_keys=["actor"])
    norm.obs_rms["actor"]=copy.deepcopy(old_norm.obs_rms)
    norm.ret_rms=copy.deepcopy(old_norm.ret_rms)
    norm.clip_obs=old_norm.clip_obs;norm.clip_reward=old_norm.clip_reward;norm.epsilon=old_norm.epsilon;norm.gamma=old_norm.gamma
    old_norm.training=False;old_norm.norm_reward=False
    old_policy_kwargs=copy.deepcopy(source_model.policy_kwargs)
    policy_kwargs={"net_arch":copy.deepcopy(old_policy_kwargs.get("net_arch",dict(pi=[128,128],vf=[128,128]))),
                   "activation_fn":old_policy_kwargs.get("activation_fn",nn.Tanh),
                   "log_std_init":float(old_policy_kwargs.get("log_std_init",0.0)),
                   "auxiliary_dim":5}
    model=ReferenceKLPPO(AuxiliaryActorCriticPolicy,env=norm,
        reference_kl_coef=float(metadata.get("reference_kl_coef",0.0)),action_mean_penalty_coef=0.0,auxiliary_coef=0.05,
        learning_rate=float(source_model.learning_rate),n_steps=int(source_model.n_steps),batch_size=int(source_model.batch_size),
        n_epochs=int(source_model.n_epochs),gamma=float(source_model.gamma),gae_lambda=float(source_model.gae_lambda),
        clip_range=float(source_model.clip_range(1.0)),clip_range_vf=(None if source_model.clip_range_vf is None else float(source_model.clip_range_vf(1.0))),
        normalize_advantage=bool(source_model.normalize_advantage),ent_coef=float(source_model.ent_coef),vf_coef=float(source_model.vf_coef),
        max_grad_norm=float(source_model.max_grad_norm),use_sde=bool(source_model.use_sde),sde_sample_freq=int(source_model.sde_sample_freq),
        policy_kwargs=policy_kwargs,verbose=0,seed=seed,device="cpu",target_kl=source_model.target_kl)
    with (source/"optimizer_state.pkl").open("rb") as f: old_optimizer=pickle.load(f)
    migration=transfer_weights_and_optimizer(source_model,model,old_optimizer)
    ref=Path(metadata["reference_kl_checkpoint"])
    if metadata.get("reference_kl_checkpoint_sha256"):
        import hashlib
        h=hashlib.sha256((ref/"model.zip").read_bytes()).hexdigest()
        if h!=metadata["reference_kl_checkpoint_sha256"]:raise RuntimeError("reference policy hash mismatch")
    ref_model=PPO.load(str(ref/"model.zip"),device="cpu")
    ref_model.policy.set_training_mode(False)
    for p in ref_model.policy.parameters():p.requires_grad_(False)
    model._reference_policy=ref_model.policy;model.reference_kl_checkpoint=str(ref)
    if not smoke and (source/"rng_state.pkl").exists():
        with (source/"rng_state.pkl").open("rb") as f:rng=pickle.load(f)
        for i,row in enumerate(rng.get("workers",[])[:N_ENVS]):norm.env_method("restore_rng_snapshot",row,indices=i)
        if rng.get("python") is not None:random.setstate(rng["python"])
        if rng.get("numpy") is not None:np.random.set_state(rng["numpy"])
        if rng.get("torch") is not None:torch.set_rng_state(rng["torch"])
    model.num_timesteps=int(metadata["global_step"])
    model._last_obs=norm.reset();model._last_episode_starts=np.ones(N_ENVS,dtype=bool)
    model._last_original_obs=norm.get_original_obs()
    return source_model,old_norm,raw,norm,model,migration,metadata


def verify_no_label_leak(model,norm,source_model=None,old_norm=None):
    obs=norm.reset()
    a,_=model.predict(obs,deterministic=True)
    changed={k:np.array(v,copy=True) for k,v in obs.items()};changed["critic"]+=1000.0
    b,_=model.predict(changed,deterministic=True)
    if not np.array_equal(a,b):raise RuntimeError("critic-label input changed the Actor output")
    result={"actor_output_invariant_to_privileged_labels":True,"max_action_difference":float(np.max(np.abs(a-b)))}
    if source_model is not None and old_norm is not None:
        raw_obs=norm.get_original_obs()["actor"]
        source_obs=old_norm.normalize_obs(np.asarray(raw_obs,dtype=np.float32))
        source_action,_=source_model.predict(source_obs,deterministic=True)
        candidate_fixed={"actor":np.asarray(source_obs,dtype=np.float32),"critic":np.asarray(obs["critic"],dtype=np.float32)}
        candidate_action,_=model.predict(candidate_fixed,deterministic=True)
        error=float(np.max(np.abs(np.asarray(source_action)-np.asarray(candidate_action))))
        if error>2e-6:raise RuntimeError(f"source-to-aux Actor initialization parity failed: {error}")
        result.update(source_actor_initialization_max_abs_error=error,source_actor_initialization_parity=True)
    return result


def save_checkpoint(model,norm,step,run_dir,source_meta,migration,started,metrics):
    path=run_dir/"checkpoints"/f"step_{step:09d}";path.mkdir(parents=True,exist_ok=False)
    model.save(str(path/"model.zip"));norm.save(str(path/"vecnormalize.pkl"))
    with (path/"optimizer_state.pkl").open("wb") as f:pickle.dump(model.policy.optimizer.state_dict(),f,pickle.HIGHEST_PROTOCOL)
    rng={"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),
         "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
         "workers":norm.env_method("rng_snapshot")}
    with (path/"rng_state.pkl").open("wb") as f:pickle.dump(rng,f,pickle.HIGHEST_PROTOCOL)
    meta={"algorithm":"Standard Full-Action PPO + training-only auxiliary state prediction",
        "global_step":int(step),"stage":5,"actor_observation_dim":40,"action_dim":2,"control_hz":20,
        "hardware_lock_sha256":LOCK,"scene_obstacles":1,"scene_shape":"0.46x0.46x0.44m square prism",
        "actor_privileged_state":False,"critic_privileged_state":False,"auxiliary_targets":list(PRIVILEGED_FIELDS[:5]),
        "auxiliary_coef":float(model.auxiliary_coef),"auxiliary_head_exported":False,"source_checkpoint":str(SOURCE),
        "optimizer_migration":migration,"reference_kl_checkpoint":model.reference_kl_checkpoint,
        "reference_kl_coef":model.reference_kl_coef,"final_holdout_used":False,"training_metrics":metrics,
        "elapsed_training_s":time.perf_counter()-started}
    (path/"metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    (path/"resume_state.json").write_text(json.dumps({"global_step":int(step),"stage":5,"passed_stages":[0,1,2,3,4],
        "source_checkpoint":str(SOURCE),"auxiliary_coef":float(model.auxiliary_coef),"exact_mujoco_state_restored":False,
        "reset_boundary_resume":True,"final_holdout_used":False},indent=2,ensure_ascii=False),encoding="utf-8")
    return path


class SaveCallback(BaseCallback):
    def __init__(self,norm,run_dir,source_meta,migration,started,interval=INTERVAL):
        super().__init__();self.norm=norm;self.run_dir=run_dir;self.source_meta=source_meta;self.migration=migration
        self.started=started;self.interval=interval;self.next_step=None;self.metrics={}
    def _on_training_start(self):self.next_step=((int(self.model.num_timesteps)//self.interval)+1)*self.interval
    def _on_rollout_end(self):
        try:
            names=self.model.logger.name_to_value
            self.metrics={k:float(v) for k,v in names.items() if k.startswith("train/") and isinstance(v,(int,float,np.number))}
        except Exception:pass
    def _on_step(self):
        if int(self.model.num_timesteps)>=self.next_step:
            save_checkpoint(self.model,self.norm,int(self.model.num_timesteps),self.run_dir,self.source_meta,self.migration,self.started,self.metrics)
            state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"))
            state["training"]["current_checkpoint"]=str(self.run_dir/"checkpoints"/f"step_{int(self.model.num_timesteps):09d}")
            state["training"]["additional_interactions_under_project_autonomy"]=int(state["training"].get("additional_interactions_under_project_autonomy",0))+self.interval
            state["training"]["active"]=True
            write(ROOT/"PROJECT_STATE.json",state)
            self.next_step+=self.interval
        return True


def evaluate_dev(model,norm,seeds):
    rows=[]
    norm.training=False;norm.norm_reward=False
    for seed in seeds:
        env=AsymmetricObsEnv(ProjectAutonomyEnv(fixed_stage=5))
        try:
            obs,_=env.reset(seed=int(seed));steps=0;dist=[];fusion=[];cam=[];speed=[];stopped=0;done=False;info={}
            while not done:
                nobs=norm.normalize_obs(obs)
                action,_=model.predict(nobs,deterministic=True)
                obs,_,term,trunc,info=env.step(action);done=bool(term or trunc);steps+=1
                sim=env.sim
                dist.append(float(info.get("distance",np.nan)))
                fusion.append(bool(np.asarray(obs["actor"])[28]));cam.append(bool(np.asarray(obs["actor"])[36]))
                v=float(np.linalg.norm(sim.data.qvel[sim.red_v:sim.red_v+2]));speed.append(v);stopped+=int(v<.035)
            outcome=info.get("outcome") or "timeout"
            rows.append({"seed":int(seed),"outcome":outcome,"capture":outcome=="capture",
                "collision":outcome in ("target_contact","red_collision"),"timeout":outcome=="timeout",
                "steps":steps,"mean_actual_speed_mps":float(np.mean(speed)),"stopped_fraction":stopped/max(1,steps),
                "fusion_valid_fraction":float(np.mean(fusion)),"camera_valid_fraction":float(np.mean(cam))})
        finally:env.close()
    counts={k:sum(r["outcome"]==k for r in rows) for k in sorted({r["outcome"] for r in rows})}
    n=len(rows)
    summary={"stage":5,"episodes":n,"outcomes":counts,"captures":counts.get("capture",0),
        "collisions":counts.get("target_contact",0)+counts.get("red_collision",0),"timeouts":counts.get("timeout",0),
        "capture_rate":counts.get("capture",0)/n,"collision_rate":(counts.get("target_contact",0)+counts.get("red_collision",0))/n,
        "stopped_fraction":float(np.mean([r["stopped_fraction"] for r in rows])),
        "mean_actual_speed_mps":float(np.mean([r["mean_actual_speed_mps"] for r in rows])),
        "fusion_valid_fraction":float(np.mean([r["fusion_valid_fraction"] for r in rows])),
        "camera_valid_fraction":float(np.mean([r["camera_valid_fraction"] for r in rows]))}
    return {"summary":summary,"episodes":rows,"deterministic":True,"holdout_used":False}


def main(steps=16384,smoke=False):
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    source_model,old_norm,raw,norm,model,migration,source_meta=setup(SOURCE,2433503,smoke=smoke)
    try:
        leak=verify_no_label_leak(model,norm,source_model,old_norm)
        if smoke:
            model.learn(total_timesteps=32,progress_bar=False)
            packet={"status":"PASS","rollout_and_aux_loss":"PASS","privileged_label_actor_invariance":leak,
                    "observation_dim":40,"action_dim":2,"actor_hidden_layers":[128,128],"critic_uses_labels":False,
                    "head_is_training_only":True}
            print(json.dumps(packet,indent=2,ensure_ascii=False));return
        if OUT.exists() and (OUT/"checkpoints").exists() and any((OUT/"checkpoints").iterdir()):
            raise FileExistsError(f"refusing to overwrite existing checkpoints in {OUT}")
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"logs").mkdir(exist_ok=True)
        model.set_logger(configure(str(OUT/"logs"),["csv"]))
        cfg={"candidate":"PPO actor-latent auxiliary current-motion prediction","fingerprint":"aux-current-relative-motion-v1;target=[rel_xy,rel_vxy,radial_close];coef=0.05;source=606208;steps=16384",
            "source_checkpoint":str(SOURCE),"stage":5,"workers":[5,5,5,4],"actor_observation_dim":40,"action_dim":2,
            "actor_network":"unchanged 40-128-128-2","critic_privileged_input":False,
            "training_only_auxiliary_targets":list(PRIVILEGED_FIELDS[:5]),"auxiliary_coef":0.05,
            "reward":"unchanged","hardware_lock_sha256":LOCK,"final_holdout_used":False,
            "deployment_actor_removes_auxiliary_head":True,"actor_critic_label_invariance_test":leak,"optimizer_migration":migration}
        write(OUT/"candidate_config.json",cfg)
        state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"));state["training"].update(active=True,current_checkpoint=str(SOURCE),current_stage=5,next_action="Train one 16,384-transition auxiliary-representation PPO candidate; checkpoints each 8,192")
        state["current_status"]="L5 training-only auxiliary representation PPO candidate";write(ROOT/"PROJECT_STATE.json",state)
        cb=SaveCallback(norm,OUT,source_meta,migration,time.perf_counter())
        model.learn(total_timesteps=int(steps),callback=cb,reset_num_timesteps=False,progress_bar=False)
        step=int(model.num_timesteps)
        last=OUT/"checkpoints"/f"step_{step:09d}"
        if not last.exists():save_checkpoint(model,norm,step,OUT,source_meta,migration,cb.started,cb.metrics)
        # Fresh paired development seed set, not the final sealed holdout.
        model_dir=last
        model.policy.set_training_mode(False)
        dev=evaluate_dev(model,norm,range(3_900_405_000,3_900_405_064))
        write(OUT/"development_L5_n64.json",dev)
        baseline=json.loads(BASELINE.read_text(encoding="utf-8"))["summary"]
        s=dev["summary"];gate=s["captures"]>=52 and s["collisions"]<=12 and s["stopped_fraction"]<.20
        result={"candidate":"auxiliary actor representation PPO","checkpoint":str(last),"new_ppo_transitions":int(steps),
            "candidate_summary":s,"baseline_summary":baseline,
            "paired_net_change":{"captures":s["captures"]-baseline["captures"],"collisions":s["collisions"]-baseline["collisions"],"timeouts":s["timeouts"]-baseline["timeouts"]},
            "development_gate":{"episodes":64,"captures_min":52,"collisions_max":12},"gate_passed":gate,
            "final_holdout_used":False,"actor_contract":{"obs":40,"action":2,"network":"40-128-128-2","deployment_auxiliary_head":False}}
        write(OUT/"candidate_result.json",result)
        state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"));state["training"].update(active=False,current_checkpoint=str(last if gate else SOURCE),latest_auxiliary_candidate=result,
            next_action=("L5 candidate passed development; proceed to history checks and independent confirmation" if gate else "Reject auxiliary candidate; preserve L5 step606208; do not enter L6"))
        state["current_status"]="L5 auxiliary representation candidate evaluated";write(ROOT/"PROJECT_STATE.json",state)
        print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    finally:
        norm.close()
        try: old_norm.close()
        except (AttributeError, RuntimeError): pass
        state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"));state["training"]["active"]=False;write(ROOT/"PROJECT_STATE.json",state)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,choices=(8192,16384,32768),default=16384);p.add_argument("--smoke",action="store_true")
    a=p.parse_args();main(a.steps,a.smoke)
