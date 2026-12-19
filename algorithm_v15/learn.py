"""Fixed-budget, paired Standard PPO diagnostics with fresh policies."""
import argparse
from collections import Counter
import gzip
import json
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize

from algorithm_v12.diagnose import freeze,save
from algorithm_v14.train import ARCH,PARAMS
from algorithm_v14.train import read
from algorithm_v15.env import DiagnosticEnv, DEV, OUT, TASKS, TRAIN_SEEDS
from scripts.train import save_bundle

TOTAL=16384
BLOCK=8192


def evaluate(model,norm,task,seeds,folder):
    env=DiagnosticEnv(task)
    episodes=[]
    folder.mkdir(parents=True,exist_ok=True)
    try:
        for seed in seeds:
            obs,_=env.reset(seed=seed)
            records=[]
            while True:
                normalized=norm.normalize_obs(obs)
                obs_tensor,_=model.policy.obs_to_tensor(normalized)
                with torch.no_grad():
                    raw=model.policy.get_distribution(obs_tensor).distribution.mean.cpu().numpy()[0]
                action=np.clip(raw,-1.,1.)
                obs,r,done,trunc,info=env.step(action)
                records.append(dict(time_s=env.tick*env.dt,raw=raw.tolist(),reward=r,
                    distance=info["distance"],terms=info["reward_terms"],outcome=info["outcome"],
                    **info["diagnostic"]))
                if done or trunc:
                    break
            with gzip.open(folder/f"{seed}.jsonl.gz","wt",encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec)+"\n")
            losses=[]
            invalid_len=0
            acquired=False
            for rec in records:
                if rec["fusion"]:
                    if acquired and invalid_len:
                        losses.append((invalid_len,True))
                    acquired=True
                    invalid_len=0
                elif acquired:
                    invalid_len+=1
            if invalid_len:
                losses.append((invalid_len,False))
            terms={k:float(sum(t["terms"][k] for t in records)) for k in records[0]["terms"]}
            near=[r for r in records if r["range_window"]]
            episodes.append(dict(seed=seed,outcome=info["outcome"],steps=len(records),
                collision=bool(info["red_contact"] or info["target_contact"]),
                min_distance=min(r["distance"] for r in records), first_distance=records[0]["distance"],
                blue_speed_mps=float(np.mean([r["blue_speed_mps"] for r in records])),
                red_speed_mps=float(np.mean([r["red_speed_mps"] for r in records])),
                outcome_hold_s=max(r["hold_s"] for r in records),
                vision=sum(r["camera"] for r in records),fusion=sum(r["fusion"] for r in records),
                never_fusion=not acquired,near_steps=len(near),
                near_fast_steps=sum(not r["capture_closing_ok"] for r in near),
                near_no_own_motion=sum(not r["capture_progress_ok"] for r in near),
                mapped_saturation=sum(x["mapped_saturated"] for x in records),
                raw_saturation=sum(max(map(abs,r["raw"]))>1. for r in records),
                loss_runs=losses,terms=terms,total_reward=sum(terms.values()),
                terminal_trace=records[-20:]))
    finally:
        env.close()
    return {"summary":summarize(episodes),"episodes":episodes}


def summarize(episodes):
    n=len(episodes)
    steps=sum(e["steps"] for e in episodes)
    outcomes=dict(Counter(e["outcome"] for e in episodes))
    def total(k):
        return sum(e[k] for e in episodes)
    def avg(k):
        return total(k)/n
    keys=("vision","fusion","raw_saturation","mapped_saturation")
    return dict(episodes=n,steps=steps,outcomes=outcomes,capture=outcomes.get("capture",0),
        collisions=total("collision"),never_fusion=total("never_fusion"),
        mean_min_distance_m=avg("min_distance"),mean_red_speed=avg("red_speed_mps"),
        mean_blue_speed=avg("blue_speed_mps"),mean_progress_m=avg("first_distance")-avg("min_distance"),
        peak_hold_mean_s=avg("outcome_hold_s"),near_steps=total("near_steps"),
        near_fast_steps=total("near_fast_steps"), near_no_own_motion=total("near_no_own_motion"),
        step_fractions={k:total(k)/steps for k in keys},
        mean_reward_terms={k:sum(e["terms"][k] for e in episodes)/n for k in episodes[0]["terms"]},
        loss_reacquisition={str(s):[sum(t>=s*20 for e in episodes for t,_ in e["loss_runs"]),
            sum(t>=s*20 and found for e in episodes for t,found in e["loss_runs"])] for s in (.5,1,2)})


def train(task,seed):
    root=OUT/"runs"/f"{task}_{seed}"
    if (root/"done.json").is_file():
        return
    root.mkdir(parents=True,exist_ok=True)
    config=dict(task=task,seed=seed,steps=TOTAL,workers=4,reward="original",
                shield=False,observation_shape=[40],action_shape=[2],hardware_lock_sha256=freeze(),
                dev=list(DEV),ppo=PARAMS,architecture=ARCH,holdout_used=False)
    if (root/"config.json").exists():
        if read(root/"config.json")!=config or list(root.glob("step_*/model.zip")):
            raise RuntimeError(f"Existing trained or incompatible run: {root}")
    else:
        save(root/"config.json",config)
    vec=SubprocVecEnv([lambda:Monitor(DiagnosticEnv(task)) for _ in range(4)],start_method="spawn")
    norm=VecNormalize(vec,norm_obs=True,norm_reward=True,clip_obs=10.)
    try:
        model=PPO("MlpPolicy",norm,policy_kwargs=ARCH,seed=seed,**PARAMS)
        model.set_logger(configure(str(root),["csv"]))
        stages=[]
        for step in (0,BLOCK,TOTAL):
            if step:
                start=perf_counter()
                model.learn(BLOCK,reset_num_timesteps=False)
                duration=perf_counter()-start
                states=norm.env_method("audited_spawn")
                assert all(s["count"]==TASKS[task][0] and s["level"]==4 for s in states)
                folder=root/f"step_{step:07d}"
                save_bundle(folder,model,norm,config)
            else:
                duration=0.
                states=[]
                folder=root/"step_0000000"
            evaluation=evaluate(model,norm,task,DEV if step==TOTAL else DEV[:4],folder/"trace")
            save(folder/"dev.json",evaluation)
            stage=dict(evaluation["summary"])
            stage["evaluation_steps"]=stage.pop("steps")
            stages.append(dict(stage,steps=step,wall_s=duration,worker_spawn_records=states))
            save(root/"history.json",stages)
            print(task,seed,step,evaluation["summary"]["outcomes"],flush=True)
        save(root/"done.json",dict(steps=model.num_timesteps))
    finally:
        norm.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=TRAIN_SEEDS,required=True)
    p.add_argument("--tasks",nargs="+",choices=tuple(TASKS),default=list(TASKS))
    a=p.parse_args()
    torch.set_num_threads(1)
    for task in a.tasks:
        train(task,a.seed)


if __name__=="__main__":
    main()
