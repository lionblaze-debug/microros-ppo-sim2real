"""Finish a checkpoint screen interrupted after bundle save."""
import gzip
import json
import pickle
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from algorithm_v12.diagnose import save
from algorithm_v17.diagnostics import episode
from algorithm_v17.env import DEV_SEEDS, OUT, StaticConditionedEnv


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--branch",default="epochs8_control")
    parser.add_argument("--seed",type=int,default=789101)
    parser.add_argument("--step",type=int,default=24576)
    args=parser.parse_args()
    run=OUT/"stability_screen"/f"{args.branch}_{args.seed}"
    folder=run/f"step_{args.step:07d}"
    model=PPO.load(folder/"model.zip",device="cpu")
    with (folder/"vecnormalize.pkl").open("rb") as f: norm=pickle.load(f)
    norm.training=False;norm.norm_reward=False
    env=StaticConditionedEnv();episodes=[]
    try:
        for seed in DEV_SEEDS[:16]:
            episodes.append(episode(model,norm,env,seed,"deterministic",
                folder/"trace"/f"{seed}.jsonl.gz"))
    finally:env.close()
    counts=Counter(e["outcome"] for e in episodes)
    result=dict(train_seed=args.seed,branch=args.branch,training_step=args.step,
        dev_seeds=list(DEV_SEEDS[:16]),episodes=len(episodes),outcomes=dict(counts),
        captures=counts.get("capture",0),collisions=sum(e["collision"] for e in episodes),
        timeouts=counts.get("timeout",0),capture_rate=counts.get("capture",0)/len(episodes),
        collision_rate=sum(e["collision"] for e in episodes)/len(episodes),
        timeout_rate=counts.get("timeout",0)/len(episodes),episodes_detail=episodes,
        note="Evaluation completed after an interrupted training wrapper; no further training was run.")
    save(folder/"dev.json",result)
    print(result["outcomes"],flush=True)


if __name__=="__main__":main()
