"""Short policy-gradient throughput comparison; benchmark weights are discarded and logged."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v22.env import SACurrPPOEnv
from algorithm_v22.train_sacurr import ROOT, SOURCE, OUT, sha


def run_one(workers):
    def factory(i):
        return lambda: Monitor(SACurrPPOEnv(worker_id=i, fixed_stage=(0 if i == 0 else 2)))
    env = SubprocVecEnv([factory(i) for i in range(workers)], start_method="spawn")
    env.seed(2_220_310 + workers)
    norm = VecNormalize.load(str(SOURCE / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = True, True
    model = PPO.load(str(SOURCE / "model.zip"), env=norm, device="cpu")
    before, started = int(model.num_timesteps), time.perf_counter()
    # 4096 aggregate transitions, aligned to the 512-step rollout buffer.
    model.learn(4096, reset_num_timesteps=False)
    elapsed = time.perf_counter() - started
    actual = int(model.num_timesteps) - before
    norm.close()
    return dict(workers=workers, interactions=actual, elapsed_s=elapsed,
        ppo_fps=actual / max(elapsed, 1e-9), device="cpu", torch_threads=torch.get_num_threads(),
        benchmark_weights_discarded=True, source_checkpoint_sha256=sha(SOURCE / "model.zip"))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    results = [run_one(2), run_one(4)]
    packet = dict(benchmark="PPO on-policy CPU worker comparison with full locked sensor timing",
        hardware_lock_sha256=sha(OUT / "final_hardware_lock.json"), runs=results,
        selected_workers=max(results, key=lambda x: x["ppo_fps"])["workers"],
        final_holdout_used=False)
    (OUT / "worker_benchmark.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
    print(json.dumps(packet, indent=2), flush=True)


if __name__ == "__main__":
    main()
