"""Measure raw Gaussian mean saturation separately from sampled-action clipping."""
from __future__ import annotations
import json, pickle
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from stable_baselines3 import PPO

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from algorithm_v19.env import ProgressivePPOEnv
DEFAULT_CKPT=ROOT/"outputs/project_autonomy/training/L5/v27_20261130_155459_L5_chunk004_from000589824/checkpoints/step_000606208"

def main(ckpt=DEFAULT_CKPT, out=None, n=16):
    ckpt=Path(ckpt).resolve()
    out=Path(out).resolve() if out else ROOT/"outputs/algorithm_v40/ACTION_MEAN_SATURATION_AUDIT.json"
    model=PPO.load(str(ckpt/"model.zip"),device="cpu")
    norm=pickle.load((ckpt/"vecnormalize.pkl").open("rb"));norm.training=False;norm.norm_reward=False
    rows=[]; means=[];stds=[]; tail_probs=[]; mean_overflow=[]
    for seed in range(3_900_405_000,3_900_405_000+n):
        env=ProgressivePPOEnv(fixed_stage=5)
        try:
            obs,_=env.reset(seed=seed)
            while True:
                normalized=norm.normalize_obs(np.asarray(obs,dtype=np.float32))
                tensor,_=model.policy.obs_to_tensor(normalized)
                with torch.no_grad():
                    dist=model.policy.get_distribution(tensor).distribution
                    mu=dist.mean[0].detach().cpu().numpy().astype(float)
                    sd=dist.stddev[0].detach().cpu().numpy().astype(float)
                    upper=1.0-torch.distributions.Normal(0,1).cdf((1-torch.as_tensor(mu))/torch.as_tensor(sd))
                    lower=torch.distributions.Normal(0,1).cdf((-1-torch.as_tensor(mu))/torch.as_tensor(sd))
                    prob=(upper+lower).cpu().numpy().astype(float)
                means.append(mu);stds.append(sd);tail_probs.append(prob)
                mean_overflow.append(np.maximum(np.abs(mu)-1.,0.)**2)
                action=np.clip(mu,-1,1).astype(np.float32)
                obs,reward,term,trunc,info=env.step(action)
                if term or trunc:
                    rows.append(dict(seed=seed,outcome=info.get("outcome") or "timeout",steps=len(means)))
                    break
        finally: env.close()
    m=np.asarray(means);s=np.asarray(stds);p=np.asarray(tail_probs)
    packet=dict(candidate="step606208 deterministic state means; executed action clipped exactly as deployment API",
        episodes=n,decision_samples=len(m),dimensions=["linear_velocity_action","angular_velocity_action"],
        action_space=[-1,1],per_dimension=dict(
            raw_mean_average=m.mean(0).tolist(),raw_mean_std_across_states=m.std(0).tolist(),
            raw_mean_min=m.min(0).tolist(),raw_mean_max=m.max(0).tolist(),
            deterministic_mean_out_of_bounds_fraction=(np.abs(m)>1).mean(0).tolist(),
            mean_squared_bound_overflow=np.asarray(mean_overflow).mean(0).tolist(),
            mean_absolute_bound_overflow=np.maximum(np.abs(m)-1.,0.).mean(0).tolist(),
            gaussian_sample_out_of_bounds_probability_mean=p.mean(0).tolist(),
            sampled_action_std_mean=s.mean(0).tolist()),
        overall=dict(any_deterministic_mean_out_of_bounds=float(np.any(np.abs(m)>1,axis=1).mean()),
            mean_probability_any_sample_dimension_out_of_bounds=float(1-np.prod(1-p,axis=1).mean())),
        outcomes={k:sum(r["outcome"]==k for r in rows) for k in sorted(set(r["outcome"] for r in rows))},
        episode_rows=rows,source=str(ckpt),final_holdout_used=False)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(packet,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in packet.items() if k not in ("episode_rows",)},ensure_ascii=False),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,default=DEFAULT_CKPT)
    ap.add_argument("--output",type=Path,default=None)
    ap.add_argument("--episodes",type=int,default=16)
    a=ap.parse_args();main(a.checkpoint,a.output,a.episodes)
