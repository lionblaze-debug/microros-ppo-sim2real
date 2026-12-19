"""Evaluate all formal policies on the same development maps, including shield-off."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from algorithm_v12.diagnose import save
from algorithm_v12.viewer import load_bundle
from algorithm_v13.experiment import episodes, summarize
from algorithm_v13.shield import limit
from algorithm_v14.env import ExperimentEnv, OUT
from algorithm_v14.train import SEEDS, lock
from deployment.action_adapter import saturate, twist
from scripts.train_hardware_v11 import DEV


class EvalEnv(ExperimentEnv):
    def reset(self,**kwargs):
        self.would_intervene=0
        self.kinematic_risk=0
        self.shadow_distortion=0.
        return super().reset(**kwargs)

    def account(self,intervene,reason,distortion):
        self.would_intervene+=intervene
        self.kinematic_risk+=intervene and reason in ("braking_sweep_risk","swept_footprint_limit",
                                                     "swept_footprint_stop","linear_blocked")
        self.shadow_distortion+=distortion

    def step(self,action):
        if not self.safety_enabled:
            now=self.tick*self.dt
            packets=[self.clock.latest.get(k) for k in ("odom","imu")]
            ages=[now-p.sample_timestamp for p in packets if p is not None and p.valid]
            cmd=saturate(twist(action,self.cfg["red"]),self.cfg["red"])
            shadow=limit(cmd,self.measured,self.scan,None if self.scan is None else now-self.scan.time,
                         max(ages) if len(ages)==2 else None)
            scales=np.array([self.cfg["red"]["v_max"],self.cfg["red"]["omega_max"]])
            self.account(shadow.intervened,shadow.reason,float(np.linalg.norm((shadow.raw-shadow.safe)/scales)))
        result=super().step(action)
        if self.safety_enabled:
            d=result[-1]["safety"]
            self.account(d["intervened"],d["reason"],d["distortion"])
        return result


def evaluate(job):
    arm,seed,enabled=job
    torch.set_num_threads(1)
    bundle=OUT/"runs"/f"{arm}_{seed}"/"step_0049152"
    model,norm=load_bundle(bundle)
    env=EvalEnv(enabled=enabled,level=4)
    rows=[]
    try:
        for dev in DEV:
            r=episodes(model,norm,env,dev)
            start=np.asarray(r["graph"]["spawn"])
            initial=float(np.linalg.norm(start[:2]-start[7:9]))
            seconds=.05*r["steps"]
            r["would_intervene"]=env.would_intervene
            r["kinematic_risk"]=env.kinematic_risk
            r["shadow_distortion"]=env.shadow_distortion
            r["progress_to_best_per_s"]=(initial-r["min_distance_m"])/seconds
            rows.append(r)
    finally:
        env.close()
        norm.close()
    name=f"{arm}-{'on' if enabled else 'off'}"
    result=dict(arm=name,train_seed=seed,bundle=str(bundle),episodes=rows,
                score=aggregate(rows))
    save(OUT/"ablation_runs"/f"{name}_{seed}.json",result)
    print(name,seed,result["score"]["outcomes"],flush=True)
    return result


def aggregate(rows):
    score=summarize(rows)
    steps=score["steps"]
    score.update(would_intervene_fraction=sum(r["would_intervene"] for r in rows)/steps,
        dangerous_raw_fraction=sum(r["kinematic_risk"] for r in rows)/steps,
        shadow_distortion_per_step=sum(r["shadow_distortion"] for r in rows)/steps,
        mean_motion_speed_mps=sum(r["path_m"] for r in rows)/(.05*steps),
        parking_time_seconds=sum(r["stationary_steps"] for r in rows)*.05,
        mean_approach_progress_mps=float(np.mean([r["progress_to_best_per_s"] for r in rows])))
    return score


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arms",nargs="+",choices=("A","B","C"),default=("A","B","C"))
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=p.parse_args()
    jobs=[(arm,seed,enabled) for arm in args.arms for seed in args.seeds for enabled in
          ((False,) if arm=="A" else (False,True))
          if not (OUT/"ablation_runs"/f"{arm}-{'on' if enabled else 'off'}_{seed}.json").is_file()]
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate,jobs))


if __name__=="__main__":
    main()
