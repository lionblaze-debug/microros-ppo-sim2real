"""Matched Standard PPO from-random and BC-actor initialization experiments."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize

from algorithm_v12.diagnose import freeze,save
from algorithm_v14.train import ARCH,PARAMS
from algorithm_v18.env import Stage1Env
from algorithm_v18.evaluate import evaluate
from algorithm_v18.experiment import OUT,DEV_SEEDS,locked_manifest
from hardware_v11.smoke import hashes as hardware_hashes
from scripts.train_hardware_v11 import digest

SEEDS=(818001,818101)
N_ENVS=4
STEPS=(4096,8192)
SCREEN_SEEDS=tuple(range(812001,812009))


def factory():
    return Monitor(Stage1Env())


def save_checkpoint(model,norm,folder,*,arm,seed,step):
    folder.mkdir(parents=True,exist_ok=False)
    model.save(folder/"model.zip"); norm.save(folder/"vecnormalize.pkl")
    meta=dict(hardware_version="1.1",algorithm_version="algorithm_v18",kind=arm,seed=seed,
        environment=__import__("envs.config",fromlist=["load_config"]).load_config(),level=1,
        shield=False,perception="real",reward="original",initial_visibility="visible",
        observation_shape=[40],action_shape=[2],hardware_lock_sha256=freeze(),
        source_hashes=hardware_hashes(),steps=int(step),artifacts={
            "model.zip":digest(folder/"model.zip"),"vecnormalize.pkl":digest(folder/"vecnormalize.pkl")},
        ppo=PARAMS,architecture=ARCH,holdout_used=False)
    save(folder/"metadata.json",meta)


def train(arm,seed):
    if arm not in ("random_ppo","bc_init_ppo"): raise ValueError(arm)
    run=OUT/"ppo"/arm/f"seed_{seed}"
    was_existing=run.exists()
    if was_existing and not (run/"step_0004096"/"model.zip").is_file():
        raise FileExistsError(f"Existing run has no resumable 4096-step checkpoint: {run}")
    run.mkdir(parents=True,exist_ok=True)
    env=SubprocVecEnv([factory for _ in range(N_ENVS)],start_method="spawn")
    env.seed(seed)
    if was_existing:
        resume=run/"step_0004096"
        norm=VecNormalize.load(resume/"vecnormalize.pkl",env)
        norm.training=True; norm.norm_reward=True
        model=PPO.load(resume/"model.zip",env=norm,device="cpu")
        bc_folder=OUT/"bc"/f"seed_{seed}"/"selected" if arm=="bc_init_ppo" else None
        bc_model=PPO.load(bc_folder/"model.zip",device="cpu") if bc_folder else None
        optimizer_state_tensors=sum(len(v) for v in model.policy.optimizer.state.values())
        history=[]
    elif arm=="bc_init_ppo":
        bc_folder=OUT/"bc"/f"seed_{seed}"/"selected"
        if not (bc_folder/"model.zip").exists(): raise FileNotFoundError(bc_folder)
        norm=VecNormalize.load(bc_folder/"vecnormalize.pkl",env)
        norm.training=True; norm.norm_reward=True
    else:
        norm=VecNormalize(env,norm_obs=True,norm_reward=True,clip_obs=10.)
    bc_model=None
    if not was_existing:
        model=PPO("MlpPolicy",norm,policy_kwargs=ARCH,seed=seed,**PARAMS)
    if arm=="bc_init_ppo" and not was_existing:
        bc_model=PPO.load(bc_folder/"model.zip",device="cpu")
        # Copy only the actor; retain a fresh critic, fresh Adam state and empty rollout buffer.
        model.policy.mlp_extractor.policy_net.load_state_dict(bc_model.policy.mlp_extractor.policy_net.state_dict())
        model.policy.action_net.load_state_dict(bc_model.policy.action_net.state_dict())
        model.policy.log_std.data.copy_(bc_model.policy.log_std.data)
        optimizer_state_tensors=sum(len(v) for v in model.policy.optimizer.state.values())
        if optimizer_state_tensors!=0: raise RuntimeError("BC-PPO optimizer must be fresh")
    elif not was_existing: optimizer_state_tensors=0
    model.set_logger(configure(str(run),["csv"]))
    norm.reset()
    history=[]; start=time.perf_counter()
    try:
        last_step=int(model.num_timesteps)
        for target in STEPS:
            if target<last_step: continue
            folder=run/f"step_{target:07d}"
            if target==last_step and target>0:
                # A previous process saved this checkpoint before an expensive
                # development evaluation interrupted. Finish a compact screen.
                worker_records=norm.env_method("audited_spawn")
            elif target>last_step:
                block=target-model.num_timesteps
                model.learn(block,reset_num_timesteps=False)
                if model.num_timesteps!=target: raise RuntimeError(f"Unexpected PPO count {model.num_timesteps} vs {target}")
                worker_records=norm.env_method("audited_spawn")
                if len(worker_records)!=N_ENVS or any(r["obstacle_count"]!=0 for r in worker_records):
                    raise RuntimeError("Stage-1 zero-obstacle condition mismatch across workers")
                save_checkpoint(model,norm,folder,arm=arm,seed=seed,step=target)
                last_step=target
            else:
                raise RuntimeError(f"Invalid checkpoint order at {target} with current {last_step}")
            norm.training=False; norm.norm_reward=False
            evaluation_seeds=DEV_SEEDS if target==STEPS[-1] else SCREEN_SEEDS
            dev=evaluate(model,norm,evaluation_seeds,deterministic=True,
                save_traces_to=folder/f"dev_{len(evaluation_seeds)}.json")
            row=dict(arm=arm,seed=seed,step=target,worker_count=len(worker_records),
                worker_spawn_records=worker_records,ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                    if k.startswith("train/") and np.isfinite(v)},dev_summary=dev["summary"],
                dev_seed_list=list(evaluation_seeds),dev_episodes=dev["episodes"],fresh_optimizer=optimizer_state_tensors==0,
                optimizer_state_tensors_before_training=optimizer_state_tensors,
                actor_initialized_from_bc=arm=="bc_init_ppo",bc_model_path=str(bc_folder) if bc_model else None,
                bc_log_std_initial=bc_model.policy.log_std.detach().cpu().numpy().tolist() if bc_model else None,
                elapsed_s=time.perf_counter()-start,hardware_lock_sha256=freeze())
            history.append(row); save(run/"history.json",history)
            print(f"{arm} seed={seed} step={target} dev={dev['summary']}",flush=True)
            norm.training=True; norm.norm_reward=True
    finally:
        norm.close()
    return history


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("arm",choices=("random_ppo","bc_init_ppo"))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    args=parser.parse_args(); torch.set_num_threads(1)
    if args.arm=="bc_init_ppo":
        gate=json.loads((OUT/"BC_CLOSED_LOOP_DEV.json").read_text(encoding="utf-8"))
        if not gate["all_seeds_basic_gate_pass"]:
            raise RuntimeError("Pure BC has not passed the 64-episode two-seed gate; BC-PPO fine-tuning is withheld")
    summary=[]
    for seed in args.seeds:
        history=train(args.arm,seed)
        summary.append(dict(seed=seed,checkpoint_summaries=[r["dev_summary"] for r in history]))
    save(OUT/"ppo"/f"{args.arm}_index.json",dict(arm=args.arm,seeds=summary,
        actual_ppo_interactions=sum(len(STEPS) and STEPS[-1] for _ in args.seeds),
        per_seed_steps=STEPS[-1],final_holdout_used=False))
    print(json.dumps(summary),flush=True)


if __name__=="__main__": main()
