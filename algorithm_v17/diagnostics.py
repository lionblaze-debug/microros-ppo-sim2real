"""Inspect v1.6 optimizer/checkpoint state and compare fixed-weight/stat variants."""
import csv
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from algorithm_v12.diagnose import freeze, save
from algorithm_v14.train import PARAMS
from algorithm_v16.train import ARMS
from algorithm_v17.env import DEV_SEEDS, OUT, StaticConditionedEnv
from scripts.train_hardware_v11 import digest

TRAIN_SEEDS=(789001,789101)
STEPS=(16384,32768)
GAMMA=float(PARAMS["gamma"])


def path_for(seed,step):
    return OUT.parent/"algorithm_v16"/"runs"/f"real_original_{seed}"/f"step_{step:07d}"


def load_norm(path):
    with path.open("rb") as stream:
        norm=pickle.load(stream)
    norm.training=False
    norm.norm_reward=False
    return norm


def _optimizer_state(model):
    state=model.policy.optimizer.state_dict()["state"]
    steps=[]
    for value in state.values():
        step=value.get("step")
        if step is not None:
            steps.append(int(step.item() if hasattr(step,"item") else step))
    groups=[]
    for group in model.policy.optimizer.param_groups:
        groups.append(dict(lr=float(group["lr"]),betas=list(group.get("betas",())),
                           eps=float(group.get("eps",0.)),weight_decay=float(group.get("weight_decay",0.))))
    return dict(state_tensors=len(state),adam_step_min=min(steps,default=None),
                adam_step_max=max(steps,default=None),param_groups=groups)


def extract_training_state():
    frozen=freeze()
    runs={}
    for seed in TRAIN_SEEDS:
        run=OUT.parent/"algorithm_v16"/"runs"/f"real_original_{seed}"
        config=json.loads((run/"config.json").read_text(encoding="utf-8"))
        csv_path=run/"progress.csv"
        with csv_path.open(newline="",encoding="utf-8") as stream:
            progress=list(csv.DictReader(stream))
        checkpoints=[]
        for step in (16384,24576,32768):
            folder=run/f"step_{step:07d}"
            model=PPO.load(folder/"model.zip",device="cpu")
            norm=load_norm(folder/"vecnormalize.pkl")
            log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1)
            obs_mean=np.asarray(norm.obs_rms.mean,dtype=float)
            obs_std=np.sqrt(np.asarray(norm.obs_rms.var,dtype=float)+norm.epsilon)
            checkpoints.append(dict(step=step,num_timesteps=int(model.num_timesteps),
                n_updates=int(model._n_updates),learning_rate_config=config["ppo"]["learning_rate"],
                optimizer=_optimizer_state(model),log_std=log_std.tolist(),
                action_std=np.exp(log_std).tolist(),
                observation_rms=dict(mean=obs_mean.tolist(),std=obs_std.tolist()),
                return_rms=dict(mean=float(norm.ret_rms.mean),variance=float(norm.ret_rms.var),
                    std=float(np.sqrt(norm.ret_rms.var)),norm_reward=bool(norm.norm_reward),
                    clip_reward=float(norm.clip_reward)),
                model_sha256=digest(folder/"model.zip"),vecnormalize_sha256=digest(folder/"vecnormalize.pkl")))
            if getattr(norm, "venv", None) is not None:
                norm.close()
        keys=("time/total_timesteps","rollout/ep_rew_mean","train/loss","train/explained_variance",
              "train/value_loss","train/approx_kl","train/entropy_loss","train/policy_gradient_loss",
              "train/n_updates","train/clip_range","train/clip_fraction","train/std","train/learning_rate")
        rows=[{key:row.get(key) for key in keys} for row in progress]
        runs[str(seed)]=dict(training_config=config["ppo"],optimizer_state_reloaded=True,
            original_progress_csv=csv_path.relative_to(OUT.parent.parent).as_posix(),
            available_progress_rows=rows,progress_coverage="extension only; 0-16384 rows are absent from the surviving CSV",
            checkpoints=checkpoints)
    result=dict(hardware_lock_sha256=frozen,runs=runs,holdout_used=False,
        gradient_norm_available_in_v16_log=False,rollout_advantages_available_in_v16_log=False,
        v16_source_hashes={p.name:digest(p) for p in sorted((OUT.parent.parent/"algorithm_v16").glob("*.py"))})
    save(OUT/"V16_TRAINING_STATE.json",result)
    return result


def collect_initial_observations():
    env=StaticConditionedEnv()
    observations=[]
    try:
        for seed in DEV_SEEDS:
            obs,info=env.reset(seed=seed)
            observations.append(dict(seed=seed,condition=info["v17_condition"],raw_observation=np.asarray(obs,dtype=float).tolist(),
                                     true_target_distance_m=float(info["distance"] if "distance" in info else
                                         np.linalg.norm(env.data.xpos[env.blue_body,:2]-env.data.xpos[env.red_body,:2]))))
    finally:
        env.close()
    save(OUT/"DEV_INITIAL_OBSERVATIONS.json",dict(hardware_lock_sha256=freeze(),samples=observations,
        count=len(observations),all_geometrically_visible=all(x["condition"]["camera_geometry"]["geometrically_visible"] for x in observations),
        final_holdout_used=False))
    return observations


def _distribution(model,norm,raw_obs):
    normalized=norm.normalize_obs(np.asarray(raw_obs,dtype=np.float32))
    tensor,_=model.policy.obs_to_tensor(normalized)
    with torch.no_grad():
        dist=model.policy.get_distribution(tensor)
        normal=dist.distribution
        mean=normal.mean.detach().cpu().numpy().reshape(-1)
        std=normal.stddev.detach().cpu().numpy().reshape(-1)
        value=float(model.policy.predict_values(tensor).detach().cpu().numpy().reshape(-1)[0])
    return dict(action_mean=mean.tolist(),action_std=std.tolist(),v_mean_mps=float(mean[0]*.48),
                v_std_mps=float(std[0]*.48),omega_mean_radps=float(mean[1]*3.),
                value_normalized=value,value_raw_scale=value*float(np.sqrt(norm.ret_rms.var)))


def policy_probes(initial):
    rows=[]
    for seed in TRAIN_SEEDS:
        for model_step in STEPS:
            model=PPO.load(path_for(seed,model_step)/"model.zip",device="cpu")
            for norm_step in STEPS:
                norm=load_norm(path_for(seed,norm_step)/"vecnormalize.pkl")
                for sample in initial:
                    rows.append(dict(train_seed=seed,model_step=model_step,norm_step=norm_step,
                        dev_seed=sample["seed"],true_target_distance_m=sample["true_target_distance_m"],
                        fusion_valid=bool(sample["raw_observation"][28]),
                        camera_valid=bool(sample["raw_observation"][36]),
                        probe=_distribution(model,norm,sample["raw_observation"])))
                if getattr(norm, "venv", None) is not None:
                    norm.close()
    save(OUT/"CHECKPOINT_POLICY_PROBES.json",dict(hardware_lock_sha256=freeze(),rows=rows,
        note="Same 64 raw observations; cross-normalizer pairs are diagnostics only, not policy scores.",holdout_used=False))
    return rows


def normalization_audit(initial):
    records={}
    for seed in TRAIN_SEEDS:
        loaded={}
        for step in STEPS:
            norm=load_norm(path_for(seed,step)/"vecnormalize.pkl")
            loaded[step]=norm
            transformed=np.asarray([norm.normalize_obs(np.asarray(x["raw_observation"],np.float32)) for x in initial])
            records[f"{seed}_{step}"]=dict(obs_rms_mean=np.asarray(norm.obs_rms.mean).tolist(),
                obs_rms_variance=np.asarray(norm.obs_rms.var).tolist(),
                common_dev_normalized_mean=transformed.mean(axis=0).tolist(),
                common_dev_normalized_std=transformed.std(axis=0).tolist(),
                ret_rms_mean=float(norm.ret_rms.mean),ret_rms_variance=float(norm.ret_rms.var),
                ret_rms_std=float(np.sqrt(norm.ret_rms.var)),norm_obs=bool(norm.norm_obs),
                norm_reward_training_state=bool(norm.norm_reward),norm_training=bool(norm.training),
                epsilon=float(norm.epsilon),clip_obs=float(norm.clip_obs),clip_reward=float(norm.clip_reward))
        early,late=loaded[16384],loaded[32768]
        raw=np.asarray([x["raw_observation"] for x in initial],dtype=np.float32)
        early_norm=np.asarray([early.normalize_obs(o) for o in raw]); late_norm=np.asarray([late.normalize_obs(o) for o in raw])
        records[f"{seed}_cross_normalization_delta"]=dict(mean_abs_normalized_obs_delta=float(np.mean(np.abs(early_norm-late_norm))),
            p95_abs_normalized_obs_delta=float(np.quantile(np.abs(early_norm-late_norm),.95)),
            mean_l2_normalized_obs_delta=float(np.mean(np.linalg.norm(early_norm-late_norm,axis=1))),
            fields_with_max_delta=np.argsort(np.mean(np.abs(early_norm-late_norm),axis=0))[-10:][::-1].tolist())
        for norm in (early, late):
            if getattr(norm, "venv", None) is not None:
                norm.close()
    result=dict(hardware_lock_sha256=freeze(),common_observation_count=len(initial),checkpoints=records,
                final_holdout_used=False)
    save(OUT/"NORMALIZATION_AUDIT.json",result)
    return result


def episode(model,norm,env,seed,mode,trace_path=None):
    obs,reset_info=env.reset(seed=seed)
    trace=[]
    terms=Counter()
    returns=[]
    torch.manual_seed(9000000+int(seed))
    while True:
        normalized=norm.normalize_obs(np.asarray(obs,dtype=np.float32))
        tensor,_=model.policy.obs_to_tensor(normalized)
        with torch.no_grad():
            action_dist=model.policy.get_distribution(tensor)
            distribution=action_dist.distribution
            mu=distribution.mean.detach().cpu().numpy().reshape(-1)
            std=distribution.stddev.detach().cpu().numpy().reshape(-1)
            if mode=="deterministic":
                action=mu.copy()
            else:
                action=action_dist.get_actions(deterministic=False).detach().cpu().numpy().reshape(-1)
        executed=np.clip(action,-1.,1.)
        next_obs,reward,terminated,truncated,info=env.step(executed)
        d=float(info["distance"])
        fusion=bool(next_obs[28]); cam=bool(next_obs[36])
        estimate=float(np.linalg.norm(next_obs[24:26])) if fusion else None
        component=dict(info["reward_terms"])
        for key,value in component.items():terms[key]+=float(value)
        row=dict(t_s=float(env.tick*env.dt),distance_m=d,outcome=info["outcome"],raw_action=action.tolist(),
            executed_action=executed.tolist(),action_mean=mu.tolist(),action_std=std.tolist(),
            command_v_mps=float(executed[0]*.48),command_omega_radps=float(executed[1]*3.),
            estimated_distance_m=estimate,estimate_error_m=None if estimate is None else abs(estimate-d),
            fusion_valid=fusion,camera_valid=cam,fusion_age_s=float(next_obs[29]),
            red_speed_mps=float(info["diagnostic"]["red_speed_mps"]),
            blue_speed_mps=float(info["diagnostic"]["blue_speed_mps"]),
            radial_closing_mps=float(info["diagnostic"]["closing_mps"]),
            red_progress_mps=float(info["diagnostic"]["red_progress_mps"]),
            capture_hold_s=float(info["diagnostic"]["hold_s"]),
            reward=float(reward),reward_terms=component,
            mean_action_outside_box=bool(np.any(np.abs(mu)>1.)),
            sampled_action_outside_box=bool(np.any(np.abs(action)>1.)))
        trace.append(row); returns.append(float(reward))
        obs=next_obs
        if terminated or truncated:break
    outcome=info["outcome"] or "timeout"
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(trace_path,"wt",encoding="utf-8") as stream:
            for row in trace:stream.write(json.dumps(row,allow_nan=False)+"\n")
    episode_result=dict(seed=seed,condition=reset_info["v17_condition"],outcome=outcome,
        collision=outcome in ("red_collision","target_contact","blue_collision","invalid","red_out"),
        steps=len(trace),raw_return=float(sum(returns)),discounted_raw_return=float(sum(GAMMA**i*r for i,r in enumerate(returns))),
        min_distance_m=min(row["distance_m"] for row in trace),max_hold_s=max(row["capture_hold_s"] for row in trace),
        camera_fraction=float(np.mean([row["camera_valid"] for row in trace])),
        fusion_fraction=float(np.mean([row["fusion_valid"] for row in trace])),
        mean_estimate_error_m=float(np.mean([row["estimate_error_m"] for row in trace if row["estimate_error_m"] is not None]))
            if any(row["estimate_error_m"] is not None for row in trace) else None,
        near_window_steps=sum(.20<=row["distance_m"]<=.34 for row in trace),
        near_fast_steps=sum(.20<=row["distance_m"]<=.34 and row["radial_closing_mps"]>.25 for row in trace),
        near_progress_low_steps=sum(.20<=row["distance_m"]<=.34 and row["red_progress_mps"]<=.035 for row in trace),
        action_mean_clip_fraction=float(np.mean([row["mean_action_outside_box"] for row in trace])),
        sampled_action_clip_fraction=float(np.mean([row["sampled_action_outside_box"] for row in trace])),
        reward_terms=dict(terms),distance_bins=_distance_bin_summary(trace))
    return episode_result


def _distance_bin_summary(trace):
    bins=((0.,.34,"capture_window"),(.34,.75,"near"),(.75,1.5,"mid"),(1.5,float("inf"),"far"))
    result={}
    for lo,hi,name in bins:
        rows=[r for r in trace if lo<=r["distance_m"]<hi]
        if not rows:result[name]=dict(steps=0);continue
        result[name]=dict(steps=len(rows),policy_v_mean_mps=float(np.mean([np.clip(r["action_mean"][0],-1,1)*.48 for r in rows])),
            policy_v_sample_std_mps=float(np.mean([r["action_std"][0]*.48 for r in rows])),
            executed_v_mean_mps=float(np.mean([r["command_v_mps"] for r in rows])),
            red_speed_mean_mps=float(np.mean([r["red_speed_mps"] for r in rows])),
            radial_closing_mean_mps=float(np.mean([r["radial_closing_mps"] for r in rows])),
            camera_valid_fraction=float(np.mean([r["camera_valid"] for r in rows])),
            fusion_valid_fraction=float(np.mean([r["fusion_valid"] for r in rows])),
            progress_insufficient_fraction=float(np.mean([r["red_progress_mps"]<=.035 for r in rows])),
            mean_hold_s=float(np.mean([r["capture_hold_s"] for r in rows])),
            action_mean_clip_fraction=float(np.mean([r["mean_action_outside_box"] for r in rows])))
    return result


def evaluate_policy(seed,model_step,norm_step,mode,seeds=DEV_SEEDS,trace_root=None):
    checkpoint=path_for(seed,model_step)
    model=PPO.load(checkpoint/"model.zip",device="cpu")
    norm=load_norm(path_for(seed,norm_step)/"vecnormalize.pkl")
    env=StaticConditionedEnv()
    rows=[]
    try:
        for dev_seed in seeds:
            trace_path=None if trace_root is None else Path(trace_root)/f"{dev_seed}.jsonl.gz"
            rows.append(episode(model,norm,env,dev_seed,mode,trace_path))
    finally:
        env.close()
        if getattr(norm, "venv", None) is not None:
            norm.close()
    outcomes=Counter(row["outcome"] for row in rows)
    n=len(rows)
    summary=dict(episodes=n,outcomes=dict(outcomes),captures=outcomes.get("capture",0),
        collisions=sum(row["collision"] for row in rows),timeouts=outcomes.get("timeout",0),
        capture_rate=outcomes.get("capture",0)/max(1,n),collision_rate=sum(row["collision"] for row in rows)/max(1,n),
        timeout_rate=outcomes.get("timeout",0)/max(1,n),mean_min_distance_m=float(np.mean([r["min_distance_m"] for r in rows])),
        mean_camera_fraction=float(np.mean([r["camera_fraction"] for r in rows])),
        mean_fusion_fraction=float(np.mean([r["fusion_fraction"] for r in rows])),
        mean_return=float(np.mean([r["raw_return"] for r in rows])),mean_discounted_return=float(np.mean([r["discounted_raw_return"] for r in rows])),
        near_window_steps=sum(r["near_window_steps"] for r in rows),near_fast_steps=sum(r["near_fast_steps"] for r in rows),
        near_progress_low_steps=sum(r["near_progress_low_steps"] for r in rows),
        action_mean_clip_fraction=float(np.mean([r["action_mean_clip_fraction"] for r in rows])),
        sampled_action_clip_fraction=float(np.mean([r["sampled_action_clip_fraction"] for r in rows])))
    return dict(train_seed=seed,model_step=model_step,norm_step=norm_step,mode=mode,episodes=rows,summary=summary)


def run_checkpoint_evaluations():
    output=OUT/"CHECKPOINT_CROSS_EVALUATION.json"
    result=dict(hardware_lock_sha256=freeze(),dev_seeds=list(DEV_SEEDS),results=[],cross_normalizer_diagnostics=[],holdout_used=False)
    for seed in TRAIN_SEEDS:
        for step in STEPS:
            for mode in ("deterministic","stochastic"):
                row=evaluate_policy(seed,step,step,mode,trace_root=OUT/"traces"/f"{seed}_{step}_{mode}")
                result["results"].append(row)
                save(output,result)
                print("checkpoint-eval",seed,step,mode,row["summary"]["outcomes"],flush=True)
        for model_step,norm_step in ((16384,32768),(32768,16384)):
            row=evaluate_policy(seed,model_step,norm_step,"deterministic",trace_root=OUT/"traces"/f"cross_{seed}_{model_step}_{norm_step}")
            result["cross_normalizer_diagnostics"].append(row)
            save(output,result)
            print("cross-norm",seed,model_step,norm_step,row["summary"]["outcomes"],flush=True)
    result["diagnostic_only_cross_norm"] = True
    save(output,result)
    return result


def main():
    torch.set_num_threads(1)
    state=extract_training_state()
    initial=collect_initial_observations()
    normalization_audit(initial)
    policy_probes(initial)
    result=run_checkpoint_evaluations()
    print("checkpoint combinations",len(result["results"]),"cross pairs",len(result["cross_normalizer_diagnostics"]),flush=True)


if __name__=="__main__":main()
