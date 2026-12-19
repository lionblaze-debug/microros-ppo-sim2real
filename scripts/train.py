import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import tempfile
from time import perf_counter

import gymnasium
import mujoco
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.config import ROOT, load_config
from envs.pursuit_env import PursuitEnv
from scripts.evaluate import evaluate


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source_hashes():
    folders = ("assets/mujoco", "configs", "envs", "sensors", "deployment")
    files = sorted(p for name in folders for p in (ROOT/name).rglob("*")
                   if p.is_file() and p.suffix in {".xml", ".obj", ".json", ".yaml", ".py"})
    files += sorted((ROOT/"assets/official").rglob("*.urdf"))
    files += sorted((ROOT/"assets/official").rglob("*.STL"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def vec(config, level, shield):
    return DummyVecEnv([lambda: Monitor(PursuitEnv(config, level=level, shield=shield))])


def load_bundle(folder, device="cpu", training=False):
    metadata = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
    for name, digest in metadata["artifacts"].items():
        if sha(folder/name) != digest:
            raise ValueError(f"Hash mismatch: {name}")
    current = source_hashes()
    if any(current.get(path) != digest for path, digest in metadata["source_hashes"].items()):
        raise ValueError("Checkpoint source, configuration or assets differ from current workspace")
    normalizer = VecNormalize.load(folder/"vecnormalize.pkl",
                                   vec(metadata["environment"], metadata["level"], metadata["shield"]))
    normalizer.training = training
    normalizer.norm_reward = training
    model = PPO.load(folder/"model.zip", env=normalizer, device=device)
    if model.num_timesteps != metadata["steps"]:
        raise ValueError("Checkpoint step mismatch")
    return model, normalizer, metadata


def save_bundle(folder, model, normalizer, metadata):
    folder.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=folder.parent))
    try:
        model.save(temp/"model.zip")
        normalizer.save(temp/"vecnormalize.pkl")
        metadata = dict(metadata, steps=model.num_timesteps,
                        artifacts={name: sha(temp/name) for name in ("model.zip", "vecnormalize.pkl")})
        (temp/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp.rename(folder)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


class RunCallback(BaseCallback):
    def __init__(self, run, metadata, every, benchmark):
        super().__init__()
        self.run, self.metadata, self.every = run, metadata, every
        self.benchmark = benchmark
        self.started = perf_counter()
        self.best = None
        self.initial_steps = None
        self.last_record = None

    def _on_training_start(self):
        self.initial_steps = self.model.num_timesteps

    def level(self):
        return max(level for start, level in self.metadata["curriculum"] if start <= self.model.num_timesteps)

    def _on_rollout_start(self):
        self.training_env.set_attr("level", self.level())
        self.metadata["level"] = self.level()
        if not self.benchmark and self.model.num_timesteps != self.initial_steps:
            self.record(False)

    def _on_step(self):
        if not self.benchmark:
            for info in self.locals["infos"]:
                if "episode" in info:
                    row = dict(info["episode"], outcome=info["outcome"], steps=self.num_timesteps)
                    with (self.run/"episodes.jsonl").open("a", encoding="utf-8") as output:
                        output.write(json.dumps(row)+"\n")
        return True

    def record(self, final):
        steps = self.model.num_timesteps
        if steps == self.last_record or (not final and steps % self.every):
            return
        elapsed = perf_counter()-self.started
        row = dict(steps=steps, elapsed_seconds=elapsed,
                   fps=(steps-self.initial_steps)/elapsed, training_level=self.metadata["level"])
        row["ppo"] = {k: float(v) for k, v in self.model.logger.name_to_value.items()
                      if k.startswith("train/") and isinstance(v, (int, float))}
        if not all(math.isfinite(v) for v in row["ppo"].values()):
            raise RuntimeError("Non-finite PPO update metrics")
        if not self.benchmark:
            seeds = self.metadata["environment"]["split"]["dev"]
            shields = dict(shield=self.metadata["shield"])
            for level, key in [(4, "dev"), (1, "diagnostic")]:
                row[key] = evaluate(self.model, self.training_env, self.metadata["environment"],
                                    seeds if level == 4 else seeds[:4], level,
                                    self.run/f"{key}_{steps:07d}", **shields)
            folder = self.run/f"step_{steps:07d}"
            save_bundle(folder, self.model, self.training_env, self.metadata)
            dev = row["dev"]
            ranking = (dev["capture_rate"], -dev["collision_rate"],
                       -dev["mean_min_distance"], dev["mean_return"])
            if self.best is None or ranking > self.best:
                self.best = ranking
                (self.run/"best.json").write_text(
                    json.dumps(dict(checkpoint=folder.name, dev=dev), indent=2), encoding="utf-8")
        self.last_record = steps
        with (self.run/"training.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row)+"\n")
        print(json.dumps(row), flush=True)

    def _on_training_end(self):
        self.record(True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3201)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--every", type=int, default=10240)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--shield", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or args.every <= 0 or (args.benchmark and args.resume):
        parser.error("Use positive training/checkpoint budgets and a fresh benchmark")
    torch.set_num_threads(1)
    config = load_config()
    ppo = json.loads((ROOT/"configs/ppo.json").read_text(encoding="utf-8"))
    curriculum = ppo.pop("curriculum")
    if args.every % ppo["n_steps"]:
        parser.error("--every must be a multiple of n_steps")
    if args.seed not in config["split"]["train"]:
        parser.error("Training seed must belong to the training split")
    metadata = dict(environment=config, level=1, curriculum=curriculum,
                    ppo=ppo, seed=args.seed, algorithm="stable_baselines3.PPO.MlpPolicy", shield=args.shield,
                    source_hashes=source_hashes(), software=dict(python=platform.python_version(),
                    mujoco=mujoco.__version__, gymnasium=gymnasium.__version__,
                    sb3=stable_baselines3.__version__, torch=torch.__version__, cuda=torch.version.cuda))
    if args.resume:
        model, env, old = load_bundle(args.resume, device=args.device, training=True)
        for key in ("seed", "environment", "shield", "ppo", "curriculum", "software"):
            if old[key] != metadata[key]:
                raise ValueError(f"Resume mismatch in {key}")
        env.seed(args.seed+model.num_timesteps)
    else:
        env = VecNormalize(vec(config, 1, args.shield), norm_reward=True, clip_obs=10.)
        model = PPO("MlpPolicy", env, seed=args.seed, device=args.device, **ppo)
    args.run.mkdir(parents=True, exist_ok=False)
    (args.run/"run.json").write_text(json.dumps(dict(metadata, device=args.device, requested_steps=args.steps,
                                                   resume=str(args.resume) if args.resume else None), indent=2),
                                    encoding="utf-8")
    model.learn(args.steps, callback=RunCallback(args.run, metadata, args.every, args.benchmark),
                reset_num_timesteps=not args.resume)
    env.close()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
