"""Probe new BC/PPO policies on the same 64 independent jittered observations."""
import json

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize

from algorithm_v12.diagnose import save
from algorithm_v18.env import Stage1Env
from algorithm_v18.experiment import OUT
from deployment.action_adapter import saturate,twist
from envs.config import load_config

DRIVE=load_config()["red"]
PROBES=tuple(range(815001,815065))
MODELS={}
for seed in (818001,818101):
    MODELS[f"pure_bc_{seed}"]=OUT/"bc"/f"seed_{seed}"/"selected"
for seed in (818201,818301):
    MODELS[f"dagger_bc_{seed}"]=OUT/"bc"/f"seed_{seed}"/"selected"
for arm,name in (("random_ppo","random_ppo"),("bc_init_ppo","bc_init_ppo"),("bc_reg_ppo","bc_reg_ppo")):
    for seed in (818001,818101):
        MODELS[f"{name}_{seed}"]=OUT/"ppo"/arm/f"seed_{seed}"/"step_0008192"
for seed in (818001,818101):
    MODELS[f"bc_reg_grad10_{seed}"]=OUT/"ppo"/"bc_reg_grad10"/f"seed_{seed}"/"step_0008192"


def main():
    torch.manual_seed(180815)
    env=Stage1Env()
    observations=[]; distances=[]; seeds=[]
    try:
        for seed in PROBES:
            obs,_=env.reset(seed=seed)
            observations.append(obs.copy()); distances.append(float(env.spawn_record["distance_m"])); seeds.append(seed)
    finally: env.close()
    obs=np.asarray(observations,np.float32)
    results=[]
    for name,path in MODELS.items():
        norm_env=DummyVecEnv([lambda:Stage1Env()])
        norm=VecNormalize.load(path/"vecnormalize.pkl",norm_env)
        norm.training=False; norm.norm_reward=False
        model=PPO.load(path/"model.zip",device="cpu")
        rows=[]; raw_samples=[]; clipped_samples=[]; wheel_saturated=[]; deterministic_twists=[]
        for s,o,d in zip(seeds,obs,distances):
            normalized=norm.normalize_obs(o[None,:])
            tensor,_=model.policy.obs_to_tensor(normalized)
            with torch.no_grad():
                distribution=model.policy.get_distribution(tensor).distribution
                mean=distribution.mean[0]
                std=distribution.stddev[0]
                samples=distribution.sample((128,))[:,0,:]
            mean_np=mean.cpu().numpy(); std_np=std.cpu().numpy(); sample_np=samples.cpu().numpy()
            clipped=np.clip(sample_np,-1.,1.)
            mapped=np.stack([saturate(twist(a,DRIVE),DRIVE) for a in clipped])
            mapped_norm=mapped/np.asarray([DRIVE["v_max"],DRIVE["omega_max"]])
            det=np.clip(mean_np,-1.,1.)
            det_twist=saturate(twist(det,DRIVE),DRIVE)
            rows.append(dict(seed=s,distance_m=d,raw_mean=mean_np.tolist(),std=std_np.tolist(),
                deterministic_box_action=det.tolist(),deterministic_physical_twist=det_twist.tolist(),
                sample_box_clip_fraction=float(np.mean(np.any(np.abs(sample_np)>1.,axis=1))),
                sample_wheel_saturation_fraction=float(np.mean(np.linalg.norm(mapped_norm-clipped,axis=1)>1e-7))))
            raw_samples.append(sample_np); clipped_samples.append(clipped)
            wheel_saturated.extend(np.linalg.norm(mapped_norm-clipped,axis=1)>1e-7)
            deterministic_twists.append(det_twist)
        raw=np.concatenate(raw_samples); clip=np.concatenate(clipped_samples)
        results.append(dict(name=name,path=str(path.relative_to(OUT)),steps=int(model.num_timesteps),
            paired_vecnormalize=True,probe_episodes=len(rows),probe_distance_range_m=[float(min(distances)),float(max(distances))],
            log_std=model.policy.log_std.detach().cpu().numpy().tolist(),sample_mean=raw.mean(0).tolist(),
            sample_std=raw.std(0).tolist(),box_clip_fraction=float(np.mean(np.any(np.abs(raw)>1.,axis=1))),
            wheel_saturation_fraction=float(np.mean(wheel_saturated)),
            deterministic_twist_mean=np.mean(deterministic_twists,axis=0).tolist(),
            distance_bins={label:dict(n=sum(lo<=v<hi for v in distances),mean_v=float(np.mean([a[0] for a,v in zip(deterministic_twists,distances) if lo<=v<hi])),
                mean_omega=float(np.mean([a[1] for a,v in zip(deterministic_twists,distances) if lo<=v<hi])))
                for label,lo,hi in (("near",0.,1.),("mid",1.,1.7),("far",1.7,3.))},
            probes=rows,holdout_used=False))
        norm.close()
    result=dict(conditions="64 Stage-1 jittered initial observations from seeds 815001-815064; truth distance used only to stratify this offline audit",
        action_semantics="raw Gaussian sample, Box-clipped action, wheel-saturated physical twist measured separately; policy input is only normalized 40D observation",
        scale=dict(v_max_mps=DRIVE["v_max"],omega_max_radps=DRIVE["omega_max"],wheel_max_radps=DRIVE["wheel_max"]),
        models=results,holdout_used=False)
    save(OUT/"candidate_action_distribution_audit.json",result)
    historical=json.loads((OUT/"action_distribution_audit.json").read_text(encoding="utf-8"))
    md=["# Action distribution audit","",
        "## Historical PPO checkpoints","",
        "|Checkpoint|Steps|Raw sample std|Box clipped|Wheel saturated|Mean mapped command (m/s, rad/s)|","|---|---:|---|---:|---:|---|"]
    for r in historical["checkpoints"]:
        if r["available"]:
            v,w=r["mapped_twist_mean_mps_rps"]
            md.append(f"|{r['name']}|{r['checkpoint_steps']}|{[round(x,3) for x in r['sampled_raw_action_std']]}|{r['sampled_clip_fraction']:.1%}|{r['physical_wheel_saturation_fraction']:.1%}|[{v:.3f}, {w:.3f}]|")
    md += ["","## v1.8 candidate policies","",
        "Each policy used its own frozen paired VecNormalize. The same 64 jittered initial observations were used for every model; global distance was used only to stratify this offline report and was not passed to an Actor.","",
        "|Model|Raw sample std (v, ω)|Box-clipped samples|Wheel-saturated samples|Mean deterministic v (m/s)|",
        "|---|---|---:|---:|---:|"]
    for r in results:
        md.append(f"|{r['name']}|{[round(v,3) for v in r['sample_std']]}|{r['box_clip_fraction']:.1%}|{r['wheel_saturation_fraction']:.1%}|{r['deterministic_twist_mean'][0]:.3f}|")
    sem=historical["sb3_collect_rollouts_source_checks"]
    md += ["","SB3 source audit: rollout buffer stores the raw sampled action = **"+str(sem["raw_gaussian_action_saved_to_rollout_buffer"]) +
        "**; the environment receives a clipped copy = **"+str(sem["Box_clipped_copy_sent_to_environment"]) +
        "**. PPO log-probability therefore remains associated with the raw sample. Wheel saturation is a separate physical mapping.","",
        "The action’s Gaussian raw sample remains distinct from Box clipping and downstream differential-drive saturation. The v1.8 probes describe initial action distributions, not trajectory collision outcomes. See `candidate_action_distribution_audit.json` for per-scene actions and distance bins; `action_distribution_audit.json` contains historical observations, normalization statistics and source excerpts.",""]
    (OUT/"ACTION_DISTRIBUTION_AUDIT.md").write_text("\n".join(md),encoding="utf-8")
    print(json.dumps([{k:r[k] for k in ("name","sample_std","box_clip_fraction","wheel_saturation_fraction","deterministic_twist_mean")} for r in results],ensure_ascii=False))


if __name__=="__main__":main()
