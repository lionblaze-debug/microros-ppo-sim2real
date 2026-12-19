"""Closed-loop deterministic/stochastic evaluation on independent Stage-1 seeds."""
import json
from pathlib import Path

import numpy as np
import torch

from algorithm_v18.env import Stage1Env
from deployment.action_adapter import saturate, twist
from envs.config import load_config

DRIVE=load_config()["red"]


def raw_distribution(model,normalizer,observation):
    normalized=normalizer.normalize_obs(np.asarray(observation,dtype=np.float32)[None,:])
    tensor,_=model.policy.obs_to_tensor(normalized)
    with torch.no_grad():
        dist=model.policy.get_distribution(tensor).distribution
        return (dist.mean.detach().cpu().numpy()[0],
                dist.stddev.detach().cpu().numpy()[0],dist)


def run_episode(model,normalizer,seed,*,deterministic=True,trace=False,env_factory=Stage1Env):
    env=env_factory()
    steps=[]
    try:
        obs,reset_info=env.reset(seed=int(seed))
        min_distance=float("inf"); total_return=0.; prior_distance=None
        first_camera=None; first_fusion=None; speeds=[]; clipped_count=0; wheel_sat_count=0
        while True:
            mean,std,dist=raw_distribution(model,normalizer,obs)
            if deterministic:
                raw=mean
            else:
                with torch.no_grad(): raw=dist.sample().detach().cpu().numpy()
            clipped=np.clip(raw,-1.,1.).astype(np.float32)
            requested=twist(clipped,env.cfg["red"])
            mapped=saturate(requested,env.cfg["red"])
            t=float(env.data.time)
            before_distance=float(np.linalg.norm(env.data.xpos[env.blue_body,:2]-env.data.xpos[env.red_body,:2]))
            obs2,reward,terminated,truncated,info=env.step(clipped)
            d=info["diagnostic"]
            distance=float(info["distance"])
            closing=(before_distance-distance)/env.cfg["control_dt"]
            actual_v=float(np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2]))
            actual_w=float(env.data.qvel[env.red_v+5])
            min_distance=min(min_distance,distance); total_return+=float(reward); speeds.append(actual_v)
            camera=bool(obs[36]); fusion=bool(obs[28])
            if first_camera is None and camera: first_camera=t
            if first_fusion is None and fusion: first_fusion=t
            was_clipped=bool(np.any(abs(raw)>1.+1e-8)); clipped_count+=was_clipped
            was_wheel_sat=not np.allclose(requested,mapped); wheel_sat_count+=was_wheel_sat
            row=dict(time_s=t,distance_m=distance,closing_mps=closing,
                raw_policy_action=np.asarray(raw).astype(float).tolist(),
                action_standard_deviation=np.asarray(std).astype(float).tolist(),
                clipped_action=clipped.astype(float).tolist(),requested_twist=requested.astype(float).tolist(),
                wheel_saturated_twist=mapped.astype(float).tolist(),
                drive_command=np.asarray(d["motor_twist"],float).tolist(),
                actual_velocity=[actual_v,actual_w],camera_valid=camera,fusion_valid=fusion,
                fusion_age_s=float(obs[29]),camera_age_s=float(obs[37]),
                target_camera_sin_cos_valid=np.asarray(obs[34:37],float).tolist(),
                capture_hold_s=float(d["hold_s"]),reward=float(reward),
                reward_terms={k:float(v) for k,v in info["reward_terms"].items()},
                action_clipped=was_clipped,wheel_saturated=was_wheel_sat,
                outcome=info["outcome"] or ("timeout" if truncated else ""))
            if trace: steps.append(row)
            prior_distance=distance; obs=obs2
            if terminated or truncated: break
        outcome=info["outcome"] or "timeout"
        episode=dict(seed=int(seed),outcome=outcome,steps=len(speeds),capture=outcome=="capture",
            collision=outcome in ("red_collision","target_contact"),timeout=outcome=="timeout",
            min_distance_m=min_distance,return_raw=total_return,
            mean_actual_speed_mps=float(np.mean(speeds)),stopped_fraction=float(np.mean(np.asarray(speeds)<.035)),
            camera_valid_fraction=float(np.mean([r["camera_valid"] for r in steps])) if steps else None,
            fusion_valid_fraction=float(np.mean([r["fusion_valid"] for r in steps])) if steps else None,
            first_camera_s=first_camera,first_fusion_s=first_fusion,
            action_clip_fraction=clipped_count/max(1,len(speeds)),
            wheel_saturation_fraction=wheel_sat_count/max(1,len(speeds)),
            initial_condition=dict(env.spawn_record),
            environment_steps=len(speeds),diagnostic_only=True)
        return episode,steps
    finally:
        env.close()


def evaluate(model,normalizer,seeds,*,deterministic=True,save_traces_to=None,env_factory=Stage1Env):
    rows=[]; traces=[]
    for index,seed in enumerate(seeds,1):
        row,trace=run_episode(model,normalizer,seed,deterministic=deterministic,trace=True,env_factory=env_factory)
        rows.append(row); traces.append(dict(seed=seed,steps=trace))
        if index%16==0: print(f"evaluation {index}/{len(seeds)}",flush=True)
    outcomes={}
    for row in rows: outcomes[row["outcome"]]=outcomes.get(row["outcome"],0)+1
    n=max(1,len(rows)); total_steps=sum(r["steps"] for r in rows)
    result=dict(episodes=len(rows),outcomes=outcomes,captures=outcomes.get("capture",0),
        collisions=outcomes.get("red_collision",0)+outcomes.get("target_contact",0),
        timeouts=outcomes.get("timeout",0),capture_rate=outcomes.get("capture",0)/n,
        collision_rate=(outcomes.get("red_collision",0)+outcomes.get("target_contact",0))/n,
        timeout_rate=outcomes.get("timeout",0)/n,
        mean_min_distance_m=float(np.mean([r["min_distance_m"] for r in rows])),
        mean_actual_speed_mps=float(np.mean([r["mean_actual_speed_mps"] for r in rows])),
        stopped_fraction=float(np.mean([r["stopped_fraction"] for r in rows])),
        camera_valid_fraction=sum(r["camera_valid_fraction"]*r["steps"] for r in rows)/max(1,total_steps),
        fusion_valid_fraction=sum(r["fusion_valid_fraction"]*r["steps"] for r in rows)/max(1,total_steps),
        action_clip_fraction=sum(r["action_clip_fraction"]*r["steps"] for r in rows)/max(1,total_steps),
        wheel_saturation_fraction=sum(r["wheel_saturation_fraction"]*r["steps"] for r in rows)/max(1,total_steps),
        mean_steps=float(np.mean([r["steps"] for r in rows])))
    full=dict(summary=result,episodes=rows,deterministic=bool(deterministic),holdout_used=False)
    if save_traces_to:
        path=Path(save_traces_to); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(**full,traces=traces),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    return full


def selection_key(summary):
    """Predeclared lexicographic checkpoint choice: capture, collision, timeout, parking."""
    return (summary["capture_rate"],-summary["collision_rate"],-summary["timeout_rate"],
            -summary["stopped_fraction"],summary["mean_min_distance_m"])

