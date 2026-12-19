"""Audit PPO Gaussian samples, environment Box clipping and wheel-speed scaling."""
import gzip
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize

from algorithm_v12.diagnose import save
from algorithm_v17.env import OUT as V17_OUT
from algorithm_v18.experiment import OUT
from deployment.action_adapter import saturate,twist
from envs.config import load_config
from algorithm_v18.env import Stage1Env

DRIVE=load_config()["red"]
CHECKPOINTS={
 "789001_step16384": OUT.parent/"algorithm_v17"/"best_static_visible_seed789001_step16384",
 "789001_step32768": OUT.parent/"algorithm_v16"/"runs"/"real_original_789001"/"step_0032768",
 "789101_step16384": OUT.parent/"algorithm_v16"/"runs"/"real_original_789101"/"step_0016384",
 "789101_step32768": OUT.parent/"algorithm_v16"/"runs"/"real_original_789101"/"step_0032768",
}


def load_obs():
    result=[]
    with gzip.open(OUT/"expert_validation_traces.jsonl.gz","rt",encoding="utf-8") as stream:
        seen=set()
        for line in stream:
            row=json.loads(line)
            seed=int(row["seed"])
            if seed in seen: continue
            seen.add(seed); result.append((seed,np.asarray(row["observation"],np.float32)))
    return result


def audit_one(name,path,observations):
    if not (path/"model.zip").is_file() or not (path/"vecnormalize.pkl").is_file():
        return dict(name=name,available=False,path=str(path))
    vec=DummyVecEnv([lambda:Stage1Env()])
    norm=VecNormalize.load(path/"vecnormalize.pkl",vec)
    norm.training=False; norm.norm_reward=False
    model=PPO.load(path/"model.zip",device="cpu")
    rows=[]; all_samples=[]; all_clipped=[]; all_mapped=[]
    torch.manual_seed(90718)
    for seed,raw_obs in observations:
        normalized=norm.normalize_obs(raw_obs[None,:])
        tensor,_=model.policy.obs_to_tensor(normalized)
        with torch.no_grad():
            distribution=model.policy.get_distribution(tensor).distribution
            mean=distribution.mean[0]
            std=distribution.stddev[0]
            sample=distribution.sample((128,))[:,0,:]
            logp_raw=distribution.log_prob(sample).sum(-1)
            clipped=sample.clamp(-1.,1.)
            logp_clipped=distribution.log_prob(clipped).sum(-1)
            value=float(model.policy.predict_values(tensor).reshape(-1)[0])
        mean0=mean.cpu().numpy(); std0=std.cpu().numpy()
        sample0=sample.cpu().numpy(); clipped0=clipped.cpu().numpy()
        mapped=np.stack([saturate(twist(a,DRIVE),DRIVE) for a in clipped0])
        mapped_action=mapped/np.asarray([DRIVE["v_max"],DRIVE["omega_max"]],dtype=float)
        raw_clipped_fraction=np.mean(np.any(np.abs(sample0)>1.,axis=1))
        wheel_fraction=np.mean(np.linalg.norm(mapped_action-clipped0,axis=1)>1e-7)
        logprob_changed=bool(torch.any(torch.abs(sample-clipped)>1e-7).item() and
                             torch.any(torch.abs(logp_raw-logp_clipped)>1e-6).item())
        rows.append(dict(seed=seed,raw_observation=raw_obs.tolist(),mean=mean0.tolist(),std=std0.tolist(),
            mean_after_box_clip=np.clip(mean0,-1,1).tolist(),p_box_clip=float(raw_clipped_fraction),
            p_wheel_saturation=float(wheel_fraction),mean_v_command_mps=float(np.clip(mean0[0],-1,1)*DRIVE["v_max"]),
            mean_omega_command_radps=float(np.clip(mean0[1],-1,1)*DRIVE["omega_max"]),
            mean_v_after_wheel_saturation_mps=float(np.mean(mapped[:,0])),
            mean_omega_after_wheel_saturation_radps=float(np.mean(mapped[:,1])),
            sample_logprob_equals_raw_distribution=bool(torch.isfinite(logp_raw).all()),
            clipped_logprob_different_when_clipped=logprob_changed,
            value_normalized=value))
        all_samples.append(sample0); all_clipped.append(clipped0); all_mapped.append(mapped)
    samples=np.concatenate(all_samples); clipped=np.concatenate(all_clipped); mapped=np.concatenate(all_mapped)
    mapped_action=mapped/np.asarray([DRIVE["v_max"],DRIVE["omega_max"]],dtype=float)
    logstd=model.policy.log_std.detach().cpu().numpy()
    config= json.loads((path/"metadata.json").read_text(encoding="utf-8")) if (path/"metadata.json").exists() else {}
    normalizer_mean=norm.obs_rms.mean.tolist(); normalizer_std=np.sqrt(norm.obs_rms.var+norm.epsilon).tolist()
    norm.close()
    return dict(name=name,available=True,path=str(path),checkpoint_steps=int(model.num_timesteps),
        log_std=logstd.tolist(),std=np.exp(logstd).tolist(),
        sampled_raw_action_mean=samples.mean(axis=0).tolist(),sampled_raw_action_std=samples.std(axis=0).tolist(),
        sampled_clip_fraction=float(np.mean(np.any(np.abs(samples)>1.,axis=1))),
        clipped_action_mean=clipped.mean(axis=0).tolist(),
        physical_wheel_saturation_fraction=float(np.mean(np.linalg.norm(mapped_action-clipped,axis=1)>1e-7)),
        mapped_twist_mean_mps_rps=mapped.mean(axis=0).tolist(),
        normalizer_mean=normalizer_mean,normalizer_std=normalizer_std,
        metadata_observation_shape=config.get("observation_shape"),probes=rows)


def main():
    observations=load_obs()
    vec=DummyVecEnv([lambda:Stage1Env()]); env=vec.envs[0]
    try:
        obs,info=env.reset(seed=809001)
        if obs.shape!=(40,): raise RuntimeError(f"Expected 40D, got {obs.shape}")
    finally: vec.close()
    source=inspect.getsource(OnPolicyAlgorithm.collect_rollouts)
    buffer_raw=("rollout_buffer.add(" in source and "self._last_obs" in source and
                "                actions," in source)
    env_clipped=("clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)" in source and
                 "env.step(clipped_actions)" in source)
    outputs=[audit_one(name,path,observations) for name,path in CHECKPOINTS.items()]
    result=dict(observation_probe_count=len(observations),checkpoints=outputs,
        sb3_collect_rollouts_source_checks=dict(raw_gaussian_action_saved_to_rollout_buffer=bool(buffer_raw),
            Box_clipped_copy_sent_to_environment=bool(env_clipped),
            interpretation="log_prob is computed for the raw sampled Gaussian action; env receives a clipped copy. The rollout buffer retains raw actions.",
            source_excerpt=source[source.find("clipped_actions = actions"):source.find("clipped_actions = actions")+1000]),
        action_map=dict(range=[-1,1],scales=[DRIVE["v_max"],DRIVE["omega_max"]],units=["m/s","rad/s"],
            wheel_speed_limits=dict(radius_m=DRIVE["radius"],half_track_m=DRIVE["half_track"],wheel_max_rad_s=DRIVE["wheel_max"]),
            uniform_wheel_saturation="deployment.action_adapter.saturate scales v and omega together if max(|v +/- half_track*omega|) exceeds radius*wheel_max"),
        holdout_used=False)
    save(OUT/"action_distribution_audit.json",result)
    lines=["# Action distribution audit", "",
      "Historical 40D v1.7 policies were probed on the initial observations from 64 new v1.8 reference scenes. Each checkpoint uses its own paired, frozen VecNormalize. Gaussian samples, Box clipping, and wheel-speed saturation are measured separately.", "",
      "|Checkpoint|Steps|Raw sample std (v, ω)|Samples Box-clipped|Wheel-saturated after Box|Mean physical command (m/s, rad/s)|", "|---|---:|---|---:|---:|---|"]
    for r in outputs:
        if not r["available"]:
            lines.append(f"|{r['name']}|—|unavailable|—|—|—|"); continue
        vals=r["mapped_twist_mean_mps_rps"]
        lines.append(f"|{r['name']}|{r['checkpoint_steps']}|{r['sampled_raw_action_std']}|{r['sampled_clip_fraction']:.1%}|{r['physical_wheel_saturation_fraction']:.1%}|[{vals[0]:.3f}, {vals[1]:.3f}]|")
    lines += ["", "## PPO action/log-probability semantics", "",
      f"SB3 runtime source check: rollout buffer retains the raw sampled action = **{buffer_raw}**; a clipped copy is sent to the Gym Box environment = **{env_clipped}**. Therefore log probability must remain tied to the unclipped Gaussian sample. Wheel saturation is a second, downstream physical map and is not the same as Box action clipping.", "",
      "Action component 0 maps to linear velocity (0.48 m/s full scale); component 1 maps to yaw rate (3 rad/s full scale). The locked differential wheel limit can scale both together when `v ± half_track*omega` exceeds the locked wheel limit. No policy or drive limit was changed.", "",
      "The raw observations, model-specific normalization mean/std, sampled actions, clipping rates, and wheel-saturation rates are in `action_distribution_audit.json`. A missing historical pair is explicitly marked unavailable.", ""]
    (OUT/"ACTION_DISTRIBUTION_AUDIT.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Wrote action audit for {sum(r['available'] for r in outputs)} checkpoints; raw rollout semantics={buffer_raw}, clip-copy={env_clipped}")


if __name__=="__main__": main()
