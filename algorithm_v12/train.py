"""Paired PPO pilots on an immutable hardware environment."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from algorithm_v12.diagnose import OUT, clearance, freeze, save
from scripts.train import save_bundle
from scripts.train_hardware_v11 import CourseEnv, DEV, digest

SEEDS = (770001, 770101)
STEPS_PER_STAGE = 6144
SCHEDULE = (1, 2, 3, 4)
PARAMS = dict(learning_rate=.0003,gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=.006,
              vf_coef=.5,n_steps=512,batch_size=128,n_epochs=8,device="cpu")


def recurrent_class():
    sys.path.insert(0,str(OUT/"deps"))
    from sb3_contrib import RecurrentPPO, __version__
    if __version__ != stable_baselines3.__version__:
        raise RuntimeError(f"Expected matching SB3 versions, got {stable_baselines3.__version__} / {__version__}")
    return RecurrentPPO


class ResearchEnv(CourseEnv):
    def __init__(self, risk=False, **kwargs):
        super().__init__(**kwargs)
        self.risk = risk

    def set_course_level(self, level):
        if level not in SCHEDULE:
            raise ValueError(f"Invalid curriculum level: {level}")
        self.level = level
        return self.level

    def course_geometry(self):
        return dict(level=self.level, obstacles=int(np.count_nonzero(self.model.geom_contype[self.obstacles])))

    def gaps(self):
        return np.array([clearance(self,1),clearance(self,4)])

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        # Verify MuJoCo transforms after the base reset, before measuring clearance.
        self.previous_gaps = self.gaps() if self.risk else None
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["curriculum_level"] = self.level
        if self.risk:
            gaps = self.gaps()
            closing = (self.previous_gaps-gaps)/self.cfg["control_dt"]
            self.previous_gaps = gaps
            # One shaping term: penalize closing faster than 0.10 m/s within 0.16 m.
            # It only affects the scalar training reward, never observations or actions.
            proximity = np.clip((.16-gaps)/.16,0,1)
            speed = np.clip((closing-.10)/.38,0,1)
            penalty = -.20 * float(np.max(proximity*speed**2))
            info["reward_terms"]["near_contact_speed"] = penalty
            reward += penalty
        return obs,reward,terminated,truncated,info


def vector(seed,risk):
    vec = SubprocVecEnv([lambda: Monitor(ResearchEnv(risk=risk,level=1)) for _ in range(4)],
                       start_method="spawn")
    vec.seed(seed)
    return VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.)


def evaluate(model, norm, level, seeds):
    env = CourseEnv(level=level)
    episodes = []
    try:
        for seed in seeds:
            obs,_ = env.reset(seed=seed)
            state, start = None, np.array([True])
            fused, camera, distances = [], [], []
            errors = []
            while True:
                action,state = model.predict(norm.normalize_obs(obs),state=state,
                                             episode_start=start,deterministic=True)
                obs,_,terminated,truncated,info = env.step(action)
                start[:] = terminated or truncated
                fused.append(bool(obs[28]))
                camera.append(bool(obs[36]))
                distances.append(info["distance"])
                if info["estimate_error"] is not None:
                    errors.append(info["estimate_error"])
                if start[0]:
                    break
            valid = np.asarray(fused)
            first = np.flatnonzero(valid)
            lost = np.flatnonzero(valid[:-1]&~valid[1:])+1
            recovered = [int(i) for i in lost if valid[i:].any()]
            episodes.append(dict(seed=seed,steps=len(valid),outcome=info["outcome"],
                 collision=info["red_contact"] or info["target_contact"], min_distance_m=min(distances),
                 fused_steps=sum(fused), camera_steps=sum(camera),
                 first_acquisition_s=float((first[0]+1)*.05) if len(first) else None,
                 target_position_error_m=float(np.mean(errors)) if errors else None,
                 lost_events=len(lost),reacquired=len(recovered),reacquisition_s=[
                     float(.05*np.argmax(valid[i:])) for i in recovered]))
    finally:
        env.close()
    return summarize(episodes), episodes


def summarize(episodes):
    outcomes = Counter(e["outcome"] for e in episodes)
    losses = sum(e["lost_events"] for e in episodes)
    steps = sum(e["steps"] for e in episodes)
    re_acq = sum(e["reacquired"] for e in episodes)
    return dict(episodes=len(episodes),steps=steps,outcomes=dict(outcomes),
        capture_rate=outcomes["capture"]/len(episodes),
        collision_rate=sum(e["collision"] for e in episodes)/len(episodes),
        visual_fraction=sum(e["camera_steps"] for e in episodes)/steps,
        fusion_fraction=sum(e["fused_steps"] for e in episodes)/steps,
        losses=losses,reacquired=re_acq,reacquisition_rate=re_acq/losses if losses else None,
        mean_min_distance_m=float(np.mean([e["min_distance_m"] for e in episodes])))


class MonitorTraining(BaseCallback):
    def __init__(self, level):
        super().__init__()
        self.level = level
        self.saturated = self.actions = 0
        self.rewards = Counter()
        self.outcomes = Counter()

    def _on_step(self):
        actions = self.locals["actions"]
        self.saturated += int(np.any(abs(actions)>1,axis=1).sum())
        self.actions += len(actions)
        for info in self.locals["infos"]:
            if info["curriculum_level"] != self.level:
                raise RuntimeError(f"Worker is not on curriculum level {self.level}")
            self.rewards.update(info["reward_terms"])
            if "episode" in info:
                self.outcomes[info["outcome"]] += 1
        return True


def train(arm, seed, stages=SCHEDULE):
    root = OUT/"runs"/f"{arm}_{seed}"
    root.mkdir(parents=True,exist_ok=False)
    locked = freeze()
    risk = arm != "A"
    kwargs = dict(net_arch=dict(pi=[128,128],vf=[128,128]))
    model_type, policy = PPO, "MlpPolicy"
    if arm=="C":
        model_type, policy = recurrent_class(), "MlpLstmPolicy"
        kwargs = dict(lstm_hidden_size=56,n_lstm_layers=1,net_arch=dict(pi=[32],vf=[32]))
    env = vector(seed,risk)
    trace = []
    try:
        model = model_type(policy,env,policy_kwargs=kwargs,seed=seed,**PARAMS)
        model.set_logger(configure(str(root),["csv"]))
        spec = dict(arm=arm, seed=seed, worker_seeds=list(range(seed,seed+4)),
            hardware_version="1.1",hardware_lock_sha256=locked, observation_shape=[40],action_shape=[2],
            recurrent=arm=="C",policy=policy,policy_kwargs=kwargs,ppo=PARAMS,
            training_transitions_per_level=STEPS_PER_STAGE, curriculum=list(stages),
            reward="baseline + near_contact_speed" if risk else "baseline",
            sensor_truth_for_actor=False,trainable_parameters=sum(p.numel() for p in model.policy.parameters()),
            sb3=stable_baselines3.__version__, torch=torch.__version__,
            source_hashes={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
        save(root/"config.json",spec)
        for level in stages:
            if env.env_method("set_course_level",level) != [level]*env.num_envs:
                raise RuntimeError("Curriculum switch did not reach the base environments")
            # Force transition at a reset boundary, including recurrent state and returns.
            model._last_obs = None
            callback = MonitorTraining(level)
            started = perf_counter()
            model.learn(STEPS_PER_STAGE, callback=callback, reset_num_timesteps=False)
            elapsed = perf_counter()-started
            geometry = env.env_method("course_geometry")
            if geometry != [dict(level=level,obstacles={1:0,2:0,3:2,4:6}[level])]*env.num_envs:
                raise RuntimeError(f"Wrong curriculum geometry: {geometry}")
            step = int(model.num_timesteps)
            metrics = {k:float(v) for k,v in model.logger.name_to_value.items() if k.startswith("train/")}
            metrics = {k:v if np.isfinite(v) else None for k,v in metrics.items()}
            folder = root/f"step_{step:07d}"
            save_bundle(folder,model,env,spec)
            score, episodes = evaluate(model,env,4,DEV if level==stages[-1] else DEV[:8])
            save(folder/"development.json",dict(summary=score,episodes=episodes))
            row = dict(level=level, steps=step, sampling_training_seconds=elapsed, dev=score, ppo=metrics,
                       worker_geometry=geometry,
                       saturation=callback.saturated/callback.actions,
                       train_outcomes=dict(callback.outcomes),
                       reward_means={k:v/callback.actions for k,v in callback.rewards.items()})
            trace.append(row)
            print(arm,seed,json.dumps(row),flush=True)
            save(root/"training.json",trace)
        save(root/"completed.json",dict(steps=model.num_timesteps,selected_checkpoint=str(folder)))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms",nargs="+",choices=("A","B","C"),required=True)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for arm in args.arms:
            root = OUT/"runs"/f"{arm}_{seed}"
            if (root/"completed.json").is_file():
                print(f"Already complete: {root}",flush=True)
                continue
            train(arm,seed)


if __name__=="__main__":
    os.environ.setdefault("OMP_NUM_THREADS","1")
    main()
