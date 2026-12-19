"""Paired 4096-step screen for the k_close=1 reward term."""
import gzip
import json
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v16.env import CaptureAwareEnv
from algorithm_v17.diagnostics import episode
from algorithm_v17.env import ClosingSpeedRewardEnv, DEV_SEEDS, OUT, StaticConditionedEnv
from scripts.train_hardware_v11 import digest

SEEDS=(789001,789101)
SOURCE_STEP=16384
TRAIN_STEPS=4096
DEV_SEEDS_SHORT=DEV_SEEDS[:16]


def make_original():
    return Monitor(CaptureAwareEnv(perception="real",reward_arm="original",initial_visibility="visible"))


def make_close_k1():
    return Monitor(ClosingSpeedRewardEnv(k_close=1.,onset_m=.90,
        perception="real",initial_visibility="visible"))


def eval_dev(model,norm,folder,seed,arm):
    was_training,was_reward=norm.training,norm.norm_reward
    norm.training=False;norm.norm_reward=False
    env=StaticConditionedEnv();episodes=[]
    try:
        for dev_seed in DEV_SEEDS_SHORT:
            trace_path=folder/"trace"/f"{dev_seed}.jsonl.gz"
            item=episode(model,norm,env,dev_seed,"deterministic",trace_path)
            if arm=="closing_k1":
                with gzip.open(trace_path,"rt",encoding="utf-8") as stream:
                    trace=[json.loads(line) for line in stream]
                shaped=0.;raw=0.
                for i,row in enumerate(trace):
                    d=row["distance_m"];vc=row["radial_closing_mps"]
                    weight=float(np.clip((.90-d)/(.90-.34),0.,1.))
                    penalty=-max(0.,vc-.25)**2*weight
                    row["reward_terms"]["near_close_speed"]=float(penalty)
                    row["reward"]+=float(penalty)
                    shaped+=.99**i*row["reward"]
                    raw+=row["reward"]
                with gzip.open(trace_path,"wt",encoding="utf-8") as stream:
                    for row in trace:stream.write(json.dumps(row,allow_nan=False)+"\n")
                item["original_discounted_return"]=item["discounted_raw_return"]
                item["shaped_discounted_return_k1"]=float(shaped)
                item["shaped_raw_return_k1"]=float(raw)
            episodes.append(item)
    finally:
        env.close();norm.training=was_training;norm.norm_reward=was_reward
    from collections import Counter
    counts=Counter(e["outcome"] for e in episodes)
    summary=dict(train_seed=seed,arm=arm,training_step=int(model.num_timesteps),
        episodes=len(episodes),dev_seeds=list(DEV_SEEDS_SHORT),outcomes=dict(counts),
        captures=counts.get("capture",0),collisions=sum(e["collision"] for e in episodes),
        timeouts=counts.get("timeout",0),capture_rate=counts.get("capture",0)/len(episodes),
        collision_rate=sum(e["collision"] for e in episodes)/len(episodes),
        timeout_rate=counts.get("timeout",0)/len(episodes),
        mean_original_discounted_return=float(np.mean([e["discounted_raw_return"] for e in episodes])),
        mean_shaped_discounted_return_k1=(float(np.mean([e["shaped_discounted_return_k1"] for e in episodes])) if arm=="closing_k1" else None),
        mean_camera_fraction=float(np.mean([e["camera_fraction"] for e in episodes])),
        mean_fusion_fraction=float(np.mean([e["fusion_fraction"] for e in episodes])),
        mean_near_fast_steps=float(np.mean([e["near_fast_steps"] for e in episodes])),
        mean_near_progress_low_steps=float(np.mean([e["near_progress_low_steps"] for e in episodes])))
    save(folder/"dev.json",dict(**summary,episodes_detail=episodes))
    return summary


def run(seed,arm):
    run_dir=OUT/"reward_screen"/f"{arm}_{seed}"
    if run_dir.exists():raise FileExistsError(run_dir)
    source=OUT.parent/"algorithm_v16"/"runs"/f"real_original_{seed}"/f"step_{SOURCE_STEP:07d}"
    make=make_original if arm=="original" else make_close_k1
    vec=SubprocVecEnv([make for _ in range(4)],start_method="spawn")
    norm=VecNormalize.load(source/"vecnormalize.pkl",vec)
    norm.training=True;norm.norm_reward=True
    model=PPO.load(source/"model.zip",env=norm,device="cpu")
    model.set_random_seed(seed+2027)
    run_dir.mkdir(parents=True)
    model.set_logger(configure(str(run_dir),["csv"]))
    grad=[];clip_norm=torch.nn.utils.clip_grad_norm_
    def capture(parameters,max_norm,*args,**kwargs):
        x=clip_norm(parameters,max_norm,*args,**kwargs)
        grad.append(float(x.detach().cpu()));return x
    torch.nn.utils.clip_grad_norm_=capture
    try:
        model.learn(TRAIN_STEPS,reset_num_timesteps=False,progress_bar=False)
        spawns=vec.env_method("audited_spawn")
        if len(spawns)!=4 or not all(x["count"]==0 and x.get("initial_camera_geometry_visible") for x in spawns):
            raise AssertionError(f"Reward screen did not remain static-empty/visible: {spawns}")
        folder=run_dir/f"step_{int(model.num_timesteps):07d}";folder.mkdir(parents=True)
        model.save(folder/"model.zip");norm.save(folder/"vecnormalize.pkl")
        result=eval_dev(model,norm,folder,seed,arm)
        metrics={k:float(v) for k,v in model.logger.name_to_value.items() if np.isscalar(v)}
        metadata=dict(train_seed=seed,arm=arm,changed_factor="reward only",
            reward="original" if arm=="original" else "original + k_close=1 radial closure penalty",
            k_close=0. if arm=="original" else 1.,onset_m=.90,limit_mps=.25,
            source_step=SOURCE_STEP,added_training_steps=int(model.num_timesteps-SOURCE_STEP),
            n_epochs=int(model.n_epochs),learning_rate=float(model.learning_rate),
            optimizer_updates=int(model._n_updates),workers=4,device="cpu",
            train_metrics=metrics,gradient_norm_preclip=dict(count=len(grad),
                mean=float(np.mean(grad)) if grad else None,p95=float(np.quantile(grad,.95)) if grad else None,
                max=float(np.max(grad)) if grad else None),spawn_records=spawns,
            hardware_lock_sha256=freeze(),model_sha256=digest(folder/"model.zip"),
            vecnormalize_sha256=digest(folder/"vecnormalize.pkl"),holdout_used=False)
        save(folder/"metadata.json",metadata)
        save(run_dir/"dev_summary.json",result)
        print("reward-screen",seed,arm,result["outcomes"],result["mean_original_discounted_return"],
              result["mean_shaped_discounted_return_k1"],flush=True)
    finally:
        torch.nn.utils.clip_grad_norm_=clip_norm
        norm.close()


def main():
    torch.set_num_threads(1)
    for seed in SEEDS:
        for arm in ("original","closing_k1"):
            run(seed,arm)


if __name__=="__main__":main()
