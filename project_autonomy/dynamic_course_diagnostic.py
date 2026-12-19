"""Development-only 40D PPO evaluation with offline target-motion diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.frozen_candidate_screen import ROOT, LOCK_SHA, ci


CHECKPOINT_DEFAULT = ROOT / "outputs/project_autonomy/training/L3/L3_seed2433001_from_L2_155648/checkpoints/step_000221184"
SEED_BASE_DEFAULT = 3_100_000


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def save(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def evaluate_episode(model,norm,seed,stage):
    env=ProgressivePPOEnv(fixed_stage=int(stage))
    try:
        obs,_=env.reset(seed=int(seed));spawn=dict(env.spawn_record);trace=[];raw_return=0.
        while True:
            if np.asarray(obs).shape!=(40,):raise RuntimeError("Actor input is not the locked 40D observation")
            normalized=norm.normalize_obs(np.asarray(obs,dtype=np.float32))
            action,_=model.predict(normalized,deterministic=True)
            action=np.asarray(action,dtype=np.float32).reshape(2).copy()
            obs,reward,terminated,truncated,info=env.step(action);raw_return+=float(reward)
            red=np.asarray(env.data.xpos[env.red_body,:2],dtype=float)
            blue=np.asarray(env.data.xpos[env.blue_body,:2],dtype=float)
            delta=blue-red;distance=max(float(np.linalg.norm(delta)),1e-9);unit=delta/distance
            vr=np.asarray(env.data.qvel[env.red_v:env.red_v+2],dtype=float).copy()
            blue_dof=int(env.model.joint("blue_root").dofadr.item())
            vb=np.asarray(env.data.qvel[blue_dof:blue_dof+2],dtype=float).copy()
            diag=info.get("diagnostic",{})
            trace.append(dict(
                time_s=float(env.data.time),distance_m=float(info["distance"]),
                raw_action=action.astype(float).tolist(),executed_action=np.clip(action,-1,1).astype(float).tolist(),
                red_velocity_mps=vr.tolist(),red_speed_mps=float(np.linalg.norm(vr)),
                blue_velocity_mps=vb.tolist(),blue_speed_mps=float(np.linalg.norm(vb)),
                relative_speed_mps=float(np.linalg.norm(vr-vb)),
                radial_closing_mps=float(np.dot(vr-vb,unit)),
                camera_valid=bool(obs[36]),fusion_valid=bool(obs[28]),
                camera_age_s=float(obs[37]),fusion_age_s=float(obs[29]),
                capture_hold_s=float(diag.get("hold_s",getattr(env,"hold",0.))),
                reward=float(reward),reward_terms={k:float(v) for k,v in info.get("reward_terms",{}).items()},
                outcome=str(info.get("outcome",""))))
            if terminated or truncated:break
        outcome=str(info.get("outcome","") or "timeout")
        window=[x for x in trace if .20<=x["distance_m"]<=.34]
        first_camera=next((x["time_s"] for x in trace if x["camera_valid"]),None)
        first_fusion=next((x["time_s"] for x in trace if x["fusion_valid"]),None)
        speeds=[x["red_speed_mps"] for x in trace]
        return dict(seed=int(seed),stage=int(stage),outcome=outcome,capture=outcome=="capture",
            collision=outcome in ("red_collision","target_contact"),timeout=outcome=="timeout",
            steps=len(trace),raw_return=raw_return,initial_condition=spawn,
            min_distance_m=min(x["distance_m"] for x in trace),
            mean_red_speed_mps=float(np.mean(speeds)),stopped_fraction=float(np.mean(np.asarray(speeds)<.035)),
            first_camera_detection_s=first_camera,first_fusion_s=first_fusion,
            capture_window_steps=len(window),capture_window_mean_red_speed_mps=float(np.mean([x["red_speed_mps"] for x in window])) if window else None,
            capture_window_mean_blue_speed_mps=float(np.mean([x["blue_speed_mps"] for x in window])) if window else None,
            capture_window_mean_relative_speed_mps=float(np.mean([x["relative_speed_mps"] for x in window])) if window else None,
            capture_window_mean_radial_closing_mps=float(np.mean([x["radial_closing_mps"] for x in window])) if window else None,
            capture_hold_max_s=max((x["capture_hold_s"] for x in trace),default=0.),trace=trace)
    finally:env.close()


def summarize(rows,stage):
    n=len(rows);captures=sum(x["capture"] for x in rows);collisions=sum(x["collision"] for x in rows);timeouts=sum(x["timeout"] for x in rows)
    window=[x for x in rows if x["capture_window_steps"]]
    capture_terms={}
    for x in rows:
        for t,v in ((x.get("trace") or [{}])[-1].get("reward_terms",{})).items():capture_terms[t]=capture_terms.get(t,0.)+v
    return dict(stage=stage,episodes=n,captures=captures,collisions=collisions,timeouts=timeouts,
        capture_rate=captures/max(1,n),collision_rate=collisions/max(1,n),timeout_rate=timeouts/max(1,n),
        capture_rate_wilson_95=ci(captures,n),collision_rate_wilson_95=ci(collisions,n),
        timeout_rate_wilson_95=ci(timeouts,n),stopped_fraction=float(np.mean([x["stopped_fraction"] for x in rows])) if rows else None,
        mean_red_speed_mps=float(np.mean([x["mean_red_speed_mps"] for x in rows])) if rows else None,
        initial_invisible_episodes=sum(not bool(x["initial_condition"].get("initial_visible",False)) for x in rows),
        mean_first_camera_detection_s=float(np.mean([x["first_camera_detection_s"] for x in rows if x["first_camera_detection_s"] is not None])) if any(x["first_camera_detection_s"] is not None for x in rows) else None,
        capture_window_episodes=len(window),capture_window_mean_red_speed_mps=float(np.mean([x["capture_window_mean_red_speed_mps"] for x in window])) if window else None,
        capture_window_mean_blue_speed_mps=float(np.mean([x["capture_window_mean_blue_speed_mps"] for x in window])) if window else None,
        capture_window_mean_relative_speed_mps=float(np.mean([x["capture_window_mean_relative_speed_mps"] for x in window])) if window else None,
        capture_window_mean_radial_closing_mps=float(np.mean([x["capture_window_mean_radial_closing_mps"] for x in window])) if window else None)


def run(stage,episodes,seed_base,checkpoint,label=""):
    checkpoint=Path(checkpoint);meta=json.loads((checkpoint/"metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256")!=LOCK_SHA or meta.get("safety_shield") or meta.get("bc_used") or meta.get("actor_privileged_state"):
        raise RuntimeError("checkpoint is not the locked pure-PPO hardware lineage")
    model_sha=sha(checkpoint/"model.zip");norm_sha=sha(checkpoint/"vecnormalize.pkl")
    if meta.get("file_sha256",{}).get("model.zip")!=model_sha or meta.get("file_sha256",{}).get("vecnormalize.pkl")!=norm_sha:
        raise RuntimeError("candidate payload hash mismatch")
    torch.set_num_threads(1)
    raw=DummyVecEnv([lambda:ProgressivePPOEnv(fixed_stage=int(stage))])
    try:
        norm=VecNormalize.load(str(checkpoint/"vecnormalize.pkl"),raw);norm.training=False;norm.norm_reward=False
        model=PPO.load(str(checkpoint/"model.zip"),env=norm,device="cpu")
        base=Path("outputs/project_autonomy/development_diagnostics")/f"step_{int(model.num_timesteps):09d}"
        safe_label="".join(c for c in label if c.isalnum() or c in "-_" )
        suffix=f"_{safe_label}" if safe_label else ""
        path=ROOT/base/f"L{stage}_n{episodes}_seed{seed_base}{suffix}.json"
        progress_path=path.with_suffix(".progress.json")
        if path.exists():raise FileExistsError(path)
        rows=[]
        if progress_path.exists():
            prior=json.loads(progress_path.read_text(encoding="utf-8"))
            if prior.get("model_sha256")!=model_sha or prior.get("vecnormalize_sha256")!=norm_sha or prior.get("stage")!=stage or prior.get("seed_base")!=seed_base:
                raise RuntimeError("partial diagnostic belongs to a different candidate or seed assignment")
            rows=list(prior.get("episodes_data",[]))
            if prior.get("seeds")!=list(range(seed_base,seed_base+len(rows))):
                raise RuntimeError("partial diagnostic is not a strict seed prefix")
        for i in range(len(rows),episodes):
            rows.append(evaluate_episode(model,norm,seed_base+i,stage))
            if (i+1)%16==0 or i+1==episodes:
                packet=dict(candidate_checkpoint=str(checkpoint),global_step=int(model.num_timesteps),
                    candidate_label=safe_label,
                    model_sha256=model_sha,vecnormalize_sha256=norm_sha,hardware_lock_sha256=LOCK_SHA,
                    stage=int(stage),episodes_requested=episodes,episodes_completed=i+1,seed_base=seed_base,
                    seeds=list(range(seed_base,seed_base+i+1)),deterministic=True,diagnostic_only=True,
                    actor_input_privileged_state=False,final_holdout_used=False,
                    summary=summarize(rows,stage),episodes_data=rows)
                save(progress_path,packet)
                s=packet["summary"]
                print(json.dumps(dict(stage=stage,completed=i+1,captures=s["captures"],collisions=s["collisions"],timeouts=s["timeouts"]),ensure_ascii=False),flush=True)
        save(path,packet)
        print(json.dumps(dict(stage=stage,result=packet["summary"],path=str(path)),ensure_ascii=False),flush=True)
        norm.close()
    finally:raw.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,default=CHECKPOINT_DEFAULT);p.add_argument("--stage",type=int,required=True,choices=range(4));p.add_argument("--episodes",type=int,default=64);p.add_argument("--seed-base",type=int,default=SEED_BASE_DEFAULT);p.add_argument("--label",default="")
    a=p.parse_args();run(a.stage,a.episodes,a.seed_base+a.stage*1000,a.checkpoint,a.label)


if __name__=="__main__":main()
