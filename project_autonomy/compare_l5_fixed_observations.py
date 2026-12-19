"""Compare PPO action means on one fixed, real-sensor L5 observation panel."""
from __future__ import annotations
import argparse, json, math, statistics
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from algorithm_v19.env import ProgressivePPOEnv
from deployment.action_adapter import twist, saturate
from project_autonomy.frozen_candidate_screen import LOCK_SHA
from project_autonomy.diagnose_l5_action_loop import sha


def mean_std(model, normalized):
    tensor, _ = model.policy.obs_to_tensor(normalized.astype(np.float32))
    with torch.no_grad():
        dist = model.policy.get_distribution(tensor)
        raw = getattr(getattr(dist, "distribution", None), "mean", None)
        std = getattr(getattr(dist, "distribution", None), "stddev", None)
        if not isinstance(raw, torch.Tensor):
            raise RuntimeError("checkpoint action distribution has no inspectable Gaussian mean")
        return raw.detach().cpu().numpy().reshape(2), std.detach().cpu().numpy().reshape(2)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    ap.add_argument("--seed-base",type=int,default=3900405000)
    ap.add_argument("--episodes",type=int,default=8)
    ap.add_argument("--max-observations",type=int,default=64)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();torch.set_num_threads(1)
    source=args.source.resolve(); sm=json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    if sm.get('hardware_lock_sha256')!=LOCK_SHA: raise RuntimeError('source lock mismatch')
    raw=DummyVecEnv([lambda:ProgressivePPOEnv(fixed_stage=5)])
    panel=[]
    try:
        sn=VecNormalize.load(str(source/'vecnormalize.pkl'),raw);sn.training=False;sn.norm_reward=False
        teacher=PPO.load(str(source/'model.zip'),env=sn,device='cpu')
        for seed in range(args.seed_base,args.seed_base+args.episodes):
            env=ProgressivePPOEnv(fixed_stage=5)
            try:
                obs,_=env.reset(seed=seed)
                for _ in range(int(env.cfg['episode_seconds']/env.cfg['control_dt'])):
                    normalized=sn.normalize_obs(np.asarray(obs,dtype=np.float32))
                    mean,_=mean_std(teacher,normalized)
                    distance=float(np.linalg.norm(env.data.xpos[env.blue_body,:2]-env.data.xpos[env.red_body,:2]))
                    pos=np.asarray(obs[24:26],dtype=float);vel=np.asarray(obs[26:28],dtype=float)
                    estimated_close=(-float(pos@vel)/max(float(np.linalg.norm(pos)),1e-9)) if obs[28]>.5 else None
                    if (obs[28]>.5 and .24<=distance<=.90 and estimated_close is not None
                            and estimated_close>=.18 and abs(mean[0])>.45 and len(panel)<args.max_observations):
                        panel.append(dict(seed=seed,raw_observation=obs.astype(float).tolist(),
                            eval_distance_m=distance,estimated_closing_mps=estimated_close,
                            source_policy_mean=mean.astype(float).tolist(),source_normalized_observation=normalized.astype(float).tolist()))
                    action,_=teacher.predict(normalized,deterministic=True)
                    obs,_,terminated,truncated,_=env.step(action)
                    if terminated or truncated or len(panel)>=args.max_observations:break
            finally:env.close()
            if len(panel)>=args.max_observations:break
        if len(panel)<16: raise RuntimeError(f"only collected {len(panel)} usable fixed observations")
        results=[]
        for cp_arg in args.checkpoints:
            cp=cp_arg.resolve();meta=json.loads((cp/'metadata.json').read_text(encoding='utf-8'))
            if meta.get('hardware_lock_sha256')!=LOCK_SHA or meta.get('obs_dim')!=40 or meta.get('action_dim')!=2:
                raise RuntimeError(f'checkpoint lock/interface mismatch: {cp}')
            norm=VecNormalize.load(str(cp/'vecnormalize.pkl'),raw);norm.training=False;norm.norm_reward=False
            model=PPO.load(str(cp/'model.zip'),env=norm,device='cpu')
            rows=[]
            for x in panel:
                rawobs=np.asarray(x['raw_observation'],dtype=np.float32)
                native=norm.normalize_obs(rawobs)
                native_mean,std=mean_std(model,native)
                same_input_mean,same_input_std=mean_std(model,np.asarray(x['source_normalized_observation'],dtype=np.float32))
                clipped=np.clip(native_mean,-1,1)
                command=saturate(twist(clipped,env_cfg:=json.loads((Path(__file__).resolve().parents[1]/'configs/environment_config.yaml').read_text(encoding='utf-8'))['red']),env_cfg)
                rows.append(dict(eval_distance_m=x['eval_distance_m'],estimated_closing_mps=x['estimated_closing_mps'],
                    native_mean=native_mean.tolist(),native_std=std.tolist(),same_source_normalized_input_mean=same_input_mean.tolist(),
                    same_source_normalized_input_std=same_input_std.tolist(),executed_action=clipped.tolist(),
                    wheel_limited_command=command.tolist(),forward_mean_saturated=bool(abs(native_mean[0])>=1.0),
                    action_mean_forward_probability_gt_0p30_mps=(1.0-(0.5*(1+math.erf((.625-native_mean[0])/(max(std[0],1e-9)*math.sqrt(2))))))))
            results.append(dict(checkpoint=str(cp),step=int(model.num_timesteps),model_sha256=sha(cp/'model.zip'),
                vecnormalize_sha256=sha(cp/'vecnormalize.pkl'),metrics=dict(
                    native_forward_mean=float(np.mean([r['native_mean'][0] for r in rows])),
                    native_forward_saturation_fraction=float(np.mean([r['forward_mean_saturated'] for r in rows])),
                    same_input_forward_mean=float(np.mean([r['same_source_normalized_input_mean'][0] for r in rows])),
                    same_input_forward_saturation_fraction=float(np.mean([abs(r['same_source_normalized_input_mean'][0])>=1 for r in rows])),
                    mean_native_std=float(np.mean([r['native_std'][0] for r in rows])),
                    mean_physical_forward_command_mps=float(np.mean([r['wheel_limited_command'][0] for r in rows])),
                    p_forward_command_gt_0p30=float(np.mean([r['action_mean_forward_probability_gt_0p30_mps'] for r in rows])),
                    n=len(rows)),rows=rows))
        packet=dict(kind='same_fixed_sensor_observations_policy_update_diagnostic',stage=5,
            source_checkpoint=str(source),source_step=int(teacher.num_timesteps),observation_count=len(panel),
            selection='offline sensor-derived: fusion valid, true diagnostic range 0.24-0.90m, fused estimated radial closing >=0.18m/s, source mean |v| >0.45; truth used only to select evaluation rows',
            actor_inputs=40,actor_action_dim=2,final_holdout_used=False,results=results)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if args.output.exists():raise FileExistsError(args.output)
        args.output.write_text(json.dumps(packet,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        print(json.dumps({'output':str(args.output),'observations':len(panel),'metrics':[r['metrics'] for r in results]},ensure_ascii=False),flush=True)
    finally:raw.close()

if __name__=='__main__':main()
