"""Hardware-v1.1 CPU/CUDA and vector-environment PPO benchmark."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from envs.config import ROOT
from scripts.train_hardware_v11 import make_vec


def run(n_envs, device, transitions=2048):
    if transitions % (512*n_envs):
        raise ValueError("Benchmark transitions must be divisible by 512*n_envs")
    vec = make_vec(n_envs, 735000+n_envs, 1, subprocess=n_envs > 1)
    norm = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.)
    model = PPO("MlpPolicy", norm, n_steps=512, batch_size=128, n_epochs=4,
                learning_rate=3e-4, seed=735100+n_envs, device=device,
                policy_kwargs={"net_arch": {"pi": [128,128], "vf": [128,128]}})
    started = perf_counter()
    try:
        model.learn(transitions, progress_bar=False)
        elapsed = perf_counter()-started
        return dict(n_envs=n_envs, device=device, transitions=int(model.num_timesteps),
                    wall_seconds=elapsed, ppo_fps=model.num_timesteps/elapsed)
    finally:
        norm.close()


def main():
    torch.set_num_threads(1)
    results = []
    for n_envs, device in ((1,"cpu"),(2,"cpu"),(4,"cpu"),(1,"cuda")):
        if device == "cuda" and not torch.cuda.is_available():
            results.append(dict(n_envs=n_envs,device=device,status="unavailable"))
            continue
        print(json.dumps(dict(event="benchmark_started",n_envs=n_envs,device=device)),flush=True)
        row = run(n_envs,device)
        row["status"]="PASS"
        results.append(row)
        print(json.dumps(row),flush=True)
    dest=ROOT/"outputs"/"hardware_v11"/"acceptance"/"ppo_benchmark.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
