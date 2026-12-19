"""Fresh Standard PPO training for the frozen hardware_v11 simulation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from time import perf_counter

import gymnasium
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.config import ROOT, load_config
from hardware_v11.environment import HardwareEnv
from hardware_v11.smoke import hashes


OUT = ROOT / "outputs" / "hardware_v11"
TRAIN = [730001, 730002, 730003, 730004, 730005, 730006, 730007, 730008]
DEV = [740001, 740002, 740003, 740004, 740005, 740006, 740007, 740008,
       740009, 740010, 740011, 740012, 740013, 740014, 740015, 740016]
HOLDOUT = [750001, 750002, 750003, 750004, 750005, 750006, 750007, 750008,
           750009, 750010, 750011, 750012, 750013, 750014, 750015, 750016,
           750017, 750018, 750019, 750020]
GATES = {1: (0.50, 0.25), 2: (0.40, 0.30), 3: (0.35, 0.30),
         4: (0.30, 0.25), 5: (0.25, 0.20)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CourseEnv(HardwareEnv):
    """Training-only obstacle curriculum; physical and sensor parameters stay frozen."""
    def map(self):
        counts = {1: 0, 2: 0, 3: 2, 4: 6, 5: 6}
        course = self.level
        if course not in counts:
            raise ValueError(f"Unknown curriculum stage: {course}")
        # The inherited map uses the course key and unchanged obstacle geometry.
        self.cfg["levels"][str(course)] = counts[course]
        if course == 5:
            # Stage 5 keeps all six randomized obstacles and the normal sensor noise,
            # transport jitter, dropout, and target-visibility randomization.
            self.cfg["levels"]["5"] = 6
        return super().map()


def make_vec(n_envs, seed, stage=1, subprocess=False):
    factories = []
    for index in range(n_envs):
        def build(i=index):
            env = CourseEnv(level=stage, profile=False)
            env.reset(seed=seed + i)
            return Monitor(env)
        factories.append(build)
    if n_envs == 1 or not subprocess:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories, start_method="spawn")


def evaluate(model, norm, stage, seeds, output=None):
    rows = []
    env = CourseEnv(level=stage if stage <= 4 else 4, profile=False)
    try:
        # Full-task development always uses all obstacles and randomized visibility.
        if stage == 5:
            env.level = 4
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            returns, distances, valid, losses = 0., [], [], 0
            previous_valid = False
            while True:
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                returns += reward
                distances.append(info["distance"])
                valid.append(bool(info["fusion"]))
                if previous_valid and not info["fusion"]:
                    losses += 1
                previous_valid = bool(info["fusion"])
                if terminated or truncated:
                    break
            rows.append(dict(seed=seed, outcome=info["outcome"], steps=len(distances),
                             return_sum=float(returns), min_distance_m=float(min(distances)),
                             valid_observation_fraction=float(np.mean(valid)),
                             lost_transitions=losses, red_contact=bool(info["red_contact"]),
                             target_contact=bool(info["target_contact"]),
                             rollover=bool(info["rollover"]), red_out=bool(info["red_out"])))
    finally:
        env.close()
    outcomes = [row["outcome"] for row in rows]
    collisions = sum(r["red_contact"] or r["target_contact"] for r in rows)
    summary = dict(stage=stage, episodes=len(rows), capture_rate=outcomes.count("capture")/len(rows),
                   collision_rate=collisions/len(rows), timeout_rate=outcomes.count("timeout")/len(rows),
                   invalid_observation_fraction=1-float(np.mean([r["valid_observation_fraction"] for r in rows])),
                   mean_min_distance_m=float(np.mean([r["min_distance_m"] for r in rows])),
                   outcomes={name: outcomes.count(name) for name in sorted(set(outcomes))})
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / "episodes.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_checkpoint(folder, model, norm, meta):
    folder.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".ppo-stage-", dir=folder.parent))
    try:
        model.save(temp / "model.zip")
        norm.save(temp / "vecnormalize.pkl")
        record = dict(meta, steps=int(model.num_timesteps),
                      artifacts={name: digest(temp / name) for name in ("model.zip", "vecnormalize.pkl")})
        (temp / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        temp.rename(folder)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


class CurriculumCallback(BaseCallback):
    def __init__(self, run, norm, n_envs, checkpoint_every=10240, dev_every=10240):
        super().__init__()
        self.run, self.norm, self.n_envs = run, norm, n_envs
        self.checkpoint_every, self.dev_every = checkpoint_every, dev_every
        self.stage, self.consecutive = 1, 0
        self.last_eval = 0
        self.started = None
        self.best = tuple(getattr(self, "initial_best", (-1., 0., float("inf"))))
        self.episode_file = run / "episodes.jsonl"

    def _on_training_start(self):
        self.started = perf_counter()
        if self.episode_file.exists():
            self.episode_file.unlink()

    def _on_step(self):
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                with self.episode_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(info["episode"], outcome=info.get("outcome"),
                                            stage=self.stage, steps=int(self.num_timesteps))) + "\n")
        step = int(self.num_timesteps)
        if step >= self.last_eval + self.dev_every:
            self.last_eval = step
            self._assess(step)
        return True

    def _assess(self, step):
        folder = self.run / "evaluations" / f"step_{step:07d}"
        stage_result = evaluate(self.model, self.norm, self.stage, DEV[:8], folder / f"stage_{self.stage}")
        full_result = evaluate(self.model, self.norm, 4, DEV[:8], folder / "full_task_dev")
        row = dict(steps=step, elapsed_s=perf_counter()-self.started, stage=self.stage,
                   stage_dev=stage_result, full_task_dev=full_result,
                   ppo={k: float(v) for k, v in self.model.logger.name_to_value.items()
                        if k.startswith("train/") and isinstance(v, (int, float))})
        if not all(np.isfinite(v) for v in row["ppo"].values()):
            raise RuntimeError("Nonfinite PPO training statistic")
        with (self.run / "training.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        ranking = (full_result["capture_rate"], -full_result["collision_rate"],
                   -full_result["mean_min_distance_m"])
        capture_gate, collision_gate = GATES[self.stage]
        passed = (stage_result["capture_rate"] >= capture_gate
                  and stage_result["collision_rate"] <= collision_gate)
        self.consecutive = self.consecutive + 1 if passed else 0
        if self.consecutive >= 2 and self.stage < 5:
            self.stage += 1
            self.consecutive = 0
            self.training_env.set_attr("level", self.stage)
            print(json.dumps(dict(event="curriculum_promotion", steps=step, stage=self.stage)), flush=True)
        self.meta["stage"] = self.stage
        improved = ranking > self.best
        if improved:
            self.best = ranking
            self.meta["best_ranking"] = list(ranking)
        cp = self.run / "checkpoints" / f"step_{step:07d}"
        save_checkpoint(cp, self.model, self.norm, self.meta)
        if improved:
            best = self.run / "best"
            if best.exists():
                shutil.rmtree(best)
            save_checkpoint(best, self.model, self.norm, self.meta)
            (self.run / "best.json").write_text(json.dumps(dict(checkpoint="best", dev=full_result), indent=2))

    def _on_training_end(self):
        if self.last_eval != int(self.num_timesteps):
            self._assess(int(self.num_timesteps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--n-envs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=730001)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if args.steps <= 0 or args.n_envs <= 0 or args.seed not in TRAIN:
        ap.error("Positive budget/env count and a training split seed are required")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA was selected but is unavailable")
    torch.set_num_threads(1)
    run = args.run or OUT / "training" / "standard_fullaction_100k"
    if run.exists():
        ap.error(f"Run directory already exists: {run}")
    config = load_config()
    params = dict(policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
                  learning_rate=3e-4, gamma=.99, gae_lambda=.95, clip_range=.2,
                  ent_coef=.006, vf_coef=.5, n_steps=512, batch_size=128, n_epochs=8,
                  seed=args.seed, device=args.device, verbose=0)
    meta = dict(hardware_version="1.1", observation_shape=[40], action_shape=[2],
                algorithm="fresh Stable-Baselines3 Standard PPO MlpPolicy",
                source_hashes=hashes(), environment=config, training_seeds=TRAIN,
                development_seeds=DEV, final_holdout_seeds=HOLDOUT,
                curriculum={str(k): {"obstacles": v, "random_initial_heading": k != 1,
                                     "sensor_noise_and_transport_jitter": "unchanged hardware nominal"}
                            for k, v in {1: 0, 2: 0, 3: 2, 4: 6, 5: 6}.items()},
                promotion_gates={str(k): {"capture_at_least": v[0], "collision_at_most": v[1],
                                          "consecutive_dev_evaluations": 2} for k, v in GATES.items()},
                ppo=params, device=args.device, n_envs=args.n_envs,
                software=dict(python=platform.python_version(), mujoco=mujoco.__version__,
                              gymnasium=gymnasium.__version__, sb3=stable_baselines3.__version__,
                              torch=torch.__version__, cuda=torch.version.cuda))
    meta["trainer_sha256"] = digest(Path(__file__))
    run.mkdir(parents=True, exist_ok=False)
    (run / "run.json").write_text(json.dumps(dict(meta, requested_steps=args.steps,
                                                  resume=str(args.resume) if args.resume else None), indent=2))
    if args.resume:
        old = json.loads((args.resume / "metadata.json").read_text(encoding="utf-8"))
        for key in ("source_hashes", "training_seeds", "development_seeds", "ppo", "device", "n_envs"):
            if old.get(key) != meta.get(key):
                raise ValueError(f"Resume checkpoint mismatch in {key}")
        train_env = make_vec(args.n_envs, args.seed + int(old["steps"]), int(old.get("stage", 1)),
                             subprocess=args.n_envs > 1)
        norm = VecNormalize.load(args.resume / "vecnormalize.pkl", train_env)
        norm.training = norm.norm_reward = True
        model = PPO.load(args.resume / "model.zip", env=norm, device=args.device)
        meta["stage"] = int(old.get("stage", 1))
        if old.get("best_ranking") is not None:
            meta["best_ranking"] = old["best_ranking"]
    else:
        train_env = make_vec(args.n_envs, args.seed, 1, subprocess=args.n_envs > 1)
        norm = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=10.)
        model = PPO("MlpPolicy", norm, **params)
    callback = CurriculumCallback(run, norm, args.n_envs)
    callback.meta = meta
    callback.stage = int(meta.get("stage", 1))
    callback.initial_best = meta.get("best_ranking", (-1., 0., float("inf")))
    train_env.set_attr("level", callback.stage)
    try:
        model.learn(args.steps, callback=callback, reset_num_timesteps=not args.resume)
        save_checkpoint(run / "final", model, norm, meta)
    finally:
        norm.save(run / "vecnormalize_final.pkl")
        norm.close()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
