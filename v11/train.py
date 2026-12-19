import argparse
import json
import os
from collections import Counter
from functools import partial
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.config import ROOT, load_config
from scripts.train import save_bundle, sha, source_hashes
from v11.audit import OUTPUT, execute_episode, summarize, write
from v11.environment import SETTINGS, ExperimentEnv

ARMS = {
    "fixed34": (34,False,False),
    "vision38": (38,False,False),
    "gated38": (38,True,False),
    "risk38": (38,False,True),
    "gated34": (34,True,False),
    "risk34": (34,False,True),
}
FIXED = ((0,1),(16384,2),(32768,3),(40960,4))


class CourseMonitor(Monitor):
    def set_task_stage(self, stage, gated):
        env = self.unwrapped
        if gated:
            env.stage = stage
        else:
            env.level = stage
        return env.stage if gated else env.level

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        env = self.unwrapped
        self.episode_stage = env.stage if env.stage is not None else env.level
        return obs, info

    def step(self, action):
        obs,reward,done,cutoff,info = super().step(action)
        info["episode_stage"] = self.episode_stage
        return obs,reward,done,cutoff,info


def env_factory(dim, gated, risk):
    return CourseMonitor(ExperimentEnv(observation_dim=dim,stage=1 if gated else None,
                                       level=1,risk=risk))


def paired_load(path):
    path = Path(path)
    meta = json.loads((path/"metadata.json").read_text())
    for name, digest in meta["artifacts"].items():
        if sha(path/name) != digest:
            raise RuntimeError(f"Artifact mismatch: {name}")
    current = source_hashes()
    for name, digest in meta["source_hashes"].items():
        if current.get(name) != digest:
            raise RuntimeError(f"v1.0 source mismatch: {name}")
    for name, digest in meta["experiment_hashes"].items():
        if sha(ROOT/name) != digest:
            raise RuntimeError(f"v1.1 environment/config mismatch: {name}")
    dim, gated, risk = ARMS[meta["arm"]]
    vec = DummyVecEnv([partial(env_factory,dim,gated,risk)])
    norm = VecNormalize.load(path/"vecnormalize.pkl", vec)
    norm.training = norm.norm_reward = False
    policy = PPO.load(path/"model.zip", env=norm, device="cpu")
    if policy.num_timesteps != meta["steps"]:
        raise ValueError("PPO step metadata mismatch")
    return policy,norm,meta


def evaluate_set(policy, norm, dim, seeds, stage=None):
    env = ExperimentEnv(observation_dim=dim, stage=stage)
    try:
        rows = [execute_episode(env,policy,norm,seed) for seed in seeds]
        return summarize(rows), rows
    finally:
        env.close()


class Training(BaseCallback):
    def __init__(self, out, meta, every, benchmark):
        super().__init__()
        self.out, self.meta, self.every, self.benchmark = out,meta,every,benchmark
        self.begin = perf_counter()
        self.seconds_eval = 0.
        self.stage, self.pass_streak = 1,0
        self.last = 0
        self.best = None
        self.actual_stage_steps = Counter()

    def _on_step(self):
        if not self.benchmark:
            for info in self.locals["infos"]:
                self.actual_stage_steps[info["episode_stage"]] += 1
                if "episode" in info:
                    row = dict(info["episode"], outcome=info["outcome"], step=self.num_timesteps)
                    with (self.out/"episodes.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row)+"\n")
        return True

    def _on_rollout_start(self):
        self.record(False)
        if not self.meta["gated"]:
            self.stage = max(level for start,level in FIXED if start<=self.num_timesteps)
        readback = self.training_env.env_method("set_task_stage", self.stage, self.meta["gated"])
        if any(value != self.stage for value in readback):
            raise RuntimeError(f"Curriculum assignment failed: {readback}")

    def _on_training_end(self):
        self.record(True)

    def record(self, final):
        steps = self.num_timesteps
        if steps == self.last or (not final and steps%self.every):
            return
        self.last = steps
        elapsed = perf_counter()-self.begin
        metrics = {k:float(v) for k,v in self.model.logger.name_to_value.items()
                   if k.startswith("train/") and isinstance(v,Real)}
        if not all(np.isfinite(list(metrics.values()))):
            raise RuntimeError("Non-finite PPO metrics")
        row = dict(steps=steps, stage=self.stage, wall_s=elapsed,
                   fps_wall=steps/elapsed, fps_excluding_eval=steps/max(1e-9,elapsed-self.seconds_eval),
                   metrics=metrics, actual_stage_steps=dict(self.actual_stage_steps))
        if not self.benchmark:
            eval_start = perf_counter()
            dim = self.meta["observation_dim"]
            start = SETTINGS["selection_seed_start"]
            seeds = range(start,start+SETTINGS["selection_episodes"])
            dev, episodes = evaluate_set(self.model,self.training_env,dim,seeds)
            row["dev"] = dev
            if self.meta["gated"] and self.stage<=4:
                stage = self.stage
                start = SETTINGS["gate_seed_start"]+100*stage
                seeds = range(start,start+SETTINGS["gate_episodes"])
                gate, _ = evaluate_set(self.model,self.training_env,dim,seeds,stage=stage)
                criteria = SETTINGS["stage_gates"][stage-1]
                passed = gate["capture"]>=criteria["min_capture"] and gate["collision"]<=criteria["max_collision"]
                self.pass_streak = self.pass_streak+1 if passed else 0
                promoted = self.pass_streak >= SETTINGS["gate_consecutive"]
                row["gate"] = dict(evaluation=gate, criteria=criteria, passed=passed,
                                   consecutive=self.pass_streak, promoted=promoted)
                if promoted:
                    self.stage += 1
                    self.pass_streak = 0
            checked = self.out/f"step_{steps:07d}"
            save_bundle(checked,self.model,self.training_env,
                        dict(self.meta,stage=row["stage"], next_stage=self.stage))
            write(checked/"dev.json",dict(summary=dev,episodes=episodes))
            ranking = (dev["capture"],-dev["collision"],-dev["min_distance_m"])
            if self.best is None or ranking>self.best:
                self.best = ranking
                write(self.out/"best.json",dict(checkpoint=checked.name,dev=dev))
            self.seconds_eval += perf_counter()-eval_start
        with (self.out/"training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        print(self.out.name,steps,row["stage"],round(row["fps_excluding_eval"],1),
              row.get("dev",{}).get("capture"), row.get("dev",{}).get("collision"),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm",choices=ARMS,default="fixed34")
    parser.add_argument("--workers",type=int,choices=[1,2,4],default=4)
    parser.add_argument("--steps",type=int,default=49152)
    parser.add_argument("--every",type=int,default=8192)
    parser.add_argument("--name",required=True)
    parser.add_argument("--benchmark",action="store_true")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".",".."):
        parser.error("Name must be a directory basename")
    if args.steps<512 or args.steps%512 or args.every<512 or args.every%512:
        parser.error("Use positive multiples of 512")
    torch.set_num_threads(1)
    dim,gated,risk = ARMS[args.arm]
    factories = [partial(env_factory,dim,gated,risk) for _ in range(args.workers)]
    vec = SubprocVecEnv(factories,start_method="spawn") if args.workers>1 else DummyVecEnv(factories)
    norm = VecNormalize(vec, norm_reward=True, clip_obs=10.)
    source = json.loads((ROOT/"configs/ppo.json").read_text())
    source.pop("curriculum")
    source["n_steps"] = 512//args.workers
    policy = PPO("MlpPolicy",norm,device="cpu",seed=SETTINGS["train_seed"],**source)
    files = ("v11/environment.py","v11/config.json")
    meta = dict(experiment_version="1.1", course_dispatch="unwrapped_env_method",
                arm=args.arm, observation_dim=dim, gated=gated,
                risk=risk, workers=args.workers, seed=SETTINGS["train_seed"], ppo=source,
                environment=load_config(), source_hashes=source_hashes(),
                experiment_hashes={p:sha(ROOT/p) for p in files},
                trainer_sha256=sha(ROOT/"v11/train.py"), requested_steps=args.steps,
                fixed_curriculum=FIXED)
    path = OUTPUT/"runs"/args.name
    path.mkdir(parents=True,exist_ok=False)
    write(path/"run.json",meta)
    try:
        policy.learn(args.steps,callback=Training(path,meta,args.every,args.benchmark))
    finally:
        norm.close()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS","1")
    os.environ.setdefault("MKL_NUM_THREADS","1")
    main()
