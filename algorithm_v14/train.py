"""Paired standard and shield-consistency PPO experiments."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v12.train import PARAMS
from algorithm_v13.curriculum import verify
from algorithm_v13.experiment import episodes, summarize
from algorithm_v13.train import TrajectoryAudit
from algorithm_v14.env import ExperimentEnv, OUT
from algorithm_v14.ppo import ConsistencyPPO
from envs.config import load_config
from scripts.train import save_bundle
from scripts.train_hardware_v11 import DEV, digest

SEEDS=(784001,784101)
STAGES=(1,2,3,4)
STEPS=12288
ARCH={"net_arch":{"pi":[128,128],"vf":[128,128]}}
DRIVE=load_config()["red"]
SCALES=np.array([DRIVE["v_max"],DRIVE["omega_max"]])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock():
    files=[Path(__file__).parent/name for name in ("env.py","fusion.py","ppo.py","train.py")]
    parent=Path(__file__).parent.parent/"algorithm_v13"
    files.extend(parent/name for name in ("experiment.py","shield.py","curriculum.py"))
    return dict(hardware_lock_sha256=freeze(),software={p.name:digest(p) for p in files},
                association="camera_box_v14",encoder_reset="v13 t=0",
                observation_shape=[40],action_shape=[2],reward="locked original",
                calibration="PENDING_REAL",wheel_peak_sim_rad_s=71.87)


class Record(TrajectoryAudit):
    def _on_step(self):
        if self.model.lambda_s:
            self.model.rollout_buffer.record(self.locals["infos"],SCALES)
        return super()._on_step()


def train(arm,seed,weight,pilot=False):
    group="pilots" if pilot else "runs"
    root=OUT/group/(f"{weight:g}" if pilot else f"{arm}_{seed}")
    if (root/"completed.json").is_file():
        return
    root.mkdir(parents=True,exist_ok=False)
    enabled=arm!="A"
    stages=(4,) if pilot else STAGES
    budget=8192 if pilot else STEPS
    env_lock=lock()
    config=dict(arm=arm,seed=seed,n_envs=4,safety_enabled=enabled,lambda_s=weight,
        hardware_lock_sha256=env_lock["hardware_lock_sha256"],environment_lock=env_lock,
        observation_shape=[40],action_shape=[2],recurrent=False,steps_per_level=budget,
        curriculum=stages,ppo=PARAMS,policy_kwargs=ARCH)
    save(root/"config.json",config)
    vec=SubprocVecEnv([lambda:Monitor(ExperimentEnv(enabled=enabled,level=1)) for _ in range(4)],
                      start_method="spawn")
    norm=VecNormalize(vec,norm_obs=True,norm_reward=True,clip_obs=10.)
    history=[]
    try:
        model=ConsistencyPPO("MlpPolicy",norm,policy_kwargs=ARCH,seed=seed,lambda_s=weight,**PARAMS)
        model.set_logger(configure(str(root),["csv"]))
        for level in stages:
            assert norm.env_method("set_course_level",level)==[level]*4
            obs=norm.reset()
            initial=verify(level,norm.env_method("audited_spawn"))
            model._last_obs=obs
            model._last_episode_starts=np.ones(4,bool)
            model._last_original_obs=norm.get_original_obs()
            started=perf_counter()
            with gzip.open(root/f"actions_level_{level}.jsonl.gz","wt",encoding="utf-8") as output:
                cb=Record(level,output)
                model.learn(budget,callback=cb,reset_num_timesteps=False)
            folder=root/f"step_{model.num_timesteps:07d}"
            save_bundle(folder,model,norm,config)
            end=verify(level,norm.env_method("audited_spawn"))
            env=ExperimentEnv(enabled=enabled,level=4)
            try:
                dev=[episodes(model,norm,env,s) for s in (DEV[:8] if pilot else DEV[:4])]
            finally:
                env.close()
            score=summarize(dev)
            metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                     if k.startswith("train/") and np.isfinite(v)}
            row=dict(level=level,steps=model.num_timesteps,worker_steps=budget//4,
                workers_start=initial,workers_end=end,verified_rollouts=cb.verified_rollouts,
                train_interventions=cb.intervened/cb.actions, train_distortion=cb.distortion/cb.actions,
                train_brake_steps=cb.brakes, dev=score, metrics=metrics,
                seconds=perf_counter()-started,initial_gradient_probe=getattr(model,"initial_gradient_probe",None))
            history.append(row)
            save(folder/"development.json",dict(episodes=dev,summary=score))
            save(root/"training.json",history)
            print(arm,seed,weight,model.num_timesteps,score["outcomes"],flush=True)
        save(root/"completed.json",dict(steps=int(model.num_timesteps),bundle=str(folder)))
    finally:
        norm.close()


def select():
    pilots={}
    for value in (0.,.05,.1):
        row=read(OUT/"pilots"/f"{value:g}"/"training.json")[-1]
        pilots[value]=row
    base=pilots[0.]["dev"]
    candidates=[]
    for value in (.05,.1):
        row=pilots[value]
        score=row["dev"]
        gradient=row["initial_gradient_probe"]
        ratio=gradient["aux_weighted"]/max(gradient["ppo"],1e-12) if gradient else 0.
        # Keep a nonzero, bounded auxiliary term. Prefer retained capture, then less collision
        # and parking before intervention; budget is exploratory, not a success declaration.
        if 0<ratio<1.:
            ranking=(score["capture_rate"]>=base["capture_rate"],score["capture_rate"],
                     -score["collision_rate"],-score["parking_timeouts"],
                     -score["intervention_rate"],-value)
            candidates.append((ranking,value))
    if not candidates:
        raise RuntimeError("No pilot produced a usable auxiliary gradient")
    chosen=max(candidates)[1]
    save(OUT/"weight_selection.json",dict(selected=chosen,
        rule="gradient bounded below the PPO gradient, then capture, collision, parking, intervention",
        dev_is_exploratory=True,pilots=pilots))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("pilot","select","formal"))
    p.add_argument("--weight",type=float,choices=(0.,.05,.1))
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--arms",nargs="+",choices=("A","B","C"),default=("A","B","C"))
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.phase=="select":
        select()
    elif a.phase=="pilot":
        if a.weight is None:
            p.error("--weight required")
        train("B" if a.weight==0. else "C",784501,a.weight,pilot=True)
    else:
        if a.seed is None:
            p.error("--seed required")
        for arm in a.arms:
            weight=read(OUT/"weight_selection.json")["selected"] if arm=="C" else 0.
            train(arm,a.seed,weight)


if __name__=="__main__":
    os.environ.setdefault("OMP_NUM_THREADS","1")
    main()
