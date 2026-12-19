"""Paired PPO continuation screen: 8 epochs versus 4 epochs, from v1.6 step 16k."""
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v17.diagnostics import episode
from algorithm_v17.env import DEV_SEEDS, OUT, StaticConditionedEnv
from scripts.train_hardware_v11 import digest

START_STEP = 16384
BLOCK = 4096
TARGET_EXTRA = 8192
TRAIN_SEEDS = (789001, 789101)
ARMS = {"epochs8_control": 8, "epochs4_candidate": 4}
DEV_SCREEN = DEV_SEEDS[:16]


def make_env():
    return Monitor(StaticConditionedEnv())


def _train_row(model):
    wanted = ("train/approx_kl", "train/clip_fraction", "train/entropy_loss",
              "train/explained_variance", "train/policy_gradient_loss",
              "train/value_loss", "train/std", "train/learning_rate",
              "train/n_updates", "rollout/ep_rew_mean")
    return {key:float(value) for key,value in model.logger.name_to_value.items()
            if key in wanted and np.isscalar(value)}


def _save_bundle(folder, model, normalizer, seed, arm, epochs, grad_norms):
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / "model.zip")
    normalizer.save(folder / "vecnormalize.pkl")
    metadata = dict(algorithm="PPO MLP continuation screen", source_version="algorithm_v16",
        train_seed=seed, branch=arm, n_epochs=epochs, changed_factor="n_epochs only",
        starting_checkpoint_step=START_STEP, current_total_steps=int(model.num_timesteps),
        added_training_steps=int(model.num_timesteps-START_STEP), target_kl=model.target_kl,
        learning_rate=float(model.learning_rate), gamma=float(model.gamma),
        n_steps=int(model.n_steps), batch_size=int(model.batch_size),
        optimizer_state=bool(model.policy.optimizer.state_dict()["state"]),
        optimizer_updates=int(model._n_updates), gradient_norm_preclip=dict(
            count=len(grad_norms),mean=float(np.mean(grad_norms)) if grad_norms else None,
            p95=float(np.quantile(grad_norms,.95)) if grad_norms else None,
            max=float(np.max(grad_norms)) if grad_norms else None),
        hardware_lock_sha256=freeze(), holdout_used=False)
    save(folder / "metadata.json", metadata)
    metadata["model_sha256"] = digest(folder / "model.zip")
    metadata["vecnormalize_sha256"] = digest(folder / "vecnormalize.pkl")
    save(folder / "metadata.json", metadata)
    return metadata


def _evaluate(model, normalizer, folder, seed, arm, step):
    was_training, was_reward = normalizer.training, normalizer.norm_reward
    normalizer.training = False
    normalizer.norm_reward = False
    env = StaticConditionedEnv()
    episodes=[]
    try:
        for dev_seed in DEV_SCREEN:
            episodes.append(episode(model,normalizer,env,dev_seed,"deterministic",
                folder/"trace"/f"{dev_seed}.jsonl.gz"))
    finally:
        env.close()
        normalizer.training,normalizer.norm_reward=was_training,was_reward
    from collections import Counter
    outcomes=Counter(x["outcome"] for x in episodes)
    result=dict(train_seed=seed,branch=arm,training_step=step,dev_seeds=list(DEV_SCREEN),
        outcomes=dict(outcomes),episodes=len(episodes),captures=outcomes.get("capture",0),
        collisions=sum(e["collision"] for e in episodes),timeouts=outcomes.get("timeout",0),
        capture_rate=outcomes.get("capture",0)/len(episodes),
        collision_rate=sum(e["collision"] for e in episodes)/len(episodes),
        timeout_rate=outcomes.get("timeout",0)/len(episodes),
        mean_discounted_return=float(np.mean([e["discounted_raw_return"] for e in episodes])),
        mean_fusion_fraction=float(np.mean([e["fusion_fraction"] for e in episodes])),
        mean_action_mean_clip_fraction=float(np.mean([e["action_mean_clip_fraction"] for e in episodes])),
        mean_sampled_action_clip_fraction=float(np.mean([e["sampled_action_clip_fraction"] for e in episodes])),
        mean_near_fast_steps=float(np.mean([e["near_fast_steps"] for e in episodes])),
        mean_near_progress_low_steps=float(np.mean([e["near_progress_low_steps"] for e in episodes])),
        episodes_detail=episodes)
    save(folder/"dev.json",result)
    return result


def run(seed, arm, epochs):
    source = OUT.parent/"algorithm_v16"/"runs"/f"real_original_{seed}"/f"step_{START_STEP:07d}"
    run_dir=OUT/"stability_screen"/f"{arm}_{seed}"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite v1.7 branch: {run_dir}")
    run_dir.mkdir(parents=True)
    vec=SubprocVecEnv([make_env for _ in range(4)],start_method="spawn")
    normalizer=VecNormalize.load(source/"vecnormalize.pkl",vec)
    normalizer.training=True
    normalizer.norm_reward=True
    model=PPO.load(source/"model.zip",env=normalizer,device="cpu")
    model.n_epochs=epochs
    model.target_kl=None
    model.set_random_seed(seed+2027)
    model.set_logger(configure(str(run_dir),["csv"]))
    initial_updates=int(model._n_updates)
    manifest=dict(seed=seed,arm=arm,n_epochs=epochs,initial_n_epochs=8,
        changed_factor="n_epochs",source_step=START_STEP,
        source_model_sha256=digest(source/"model.zip"),
        source_vecnormalize_sha256=digest(source/"vecnormalize.pkl"),
        source_optimizer_updates=initial_updates,
        source_optimizer_state=bool(model.policy.optimizer.state_dict()["state"]),
        hardware_lock_sha256=freeze(),workers=4,device="cpu",budget=TARGET_EXTRA,
        block_steps=BLOCK,dev_screen=list(DEV_SCREEN),holdout_used=False)
    save(run_dir/"config.json",manifest)
    grad_norms=[]
    original_clip=torch.nn.utils.clip_grad_norm_
    def capture_clip(parameters,max_norm,*args,**kwargs):
        norm=original_clip(parameters,max_norm,*args,**kwargs)
        grad_norms.append(float(norm.detach().cpu()))
        return norm
    torch.nn.utils.clip_grad_norm_=capture_clip
    try:
        for _ in range(TARGET_EXTRA//BLOCK):
            model.learn(BLOCK,reset_num_timesteps=False,progress_bar=False)
            step=int(model.num_timesteps)
            folder=run_dir/f"step_{step:07d}"
            metadata=_save_bundle(folder,model,normalizer,seed,arm,epochs,grad_norms)
            metadata["train_metrics"]=_train_row(model)
            metadata["gradient_norm_block"]={"count":len(grad_norms),
                "mean":float(np.mean(grad_norms)) if grad_norms else None,
                "p95":float(np.quantile(grad_norms,.95)) if grad_norms else None,
                "max":float(np.max(grad_norms)) if grad_norms else None}
            save(folder/"metadata.json",metadata)
            evaluation=_evaluate(model,normalizer,folder,seed,arm,step)
            print("stability-screen",seed,arm,step,evaluation["outcomes"],
                  metadata["train_metrics"],flush=True)
            # Predeclared branch stop: >=50% contact/collision and <=25%
            # capture on the fixed 16-episode screen indicates severe collapse.
            if evaluation["collision_rate"] >= .50 and evaluation["capture_rate"] <= .25:
                save(run_dir/"stop.json",dict(step=step,
                    reason="fixed dev screen: collision_rate >= 0.50 and capture_rate <= 0.25",
                    evaluation_summary={k:v for k,v in evaluation.items()
                        if k not in ("episodes_detail",)}))
                print("stability-screen-stop",seed,arm,step,flush=True)
                break
    finally:
        torch.nn.utils.clip_grad_norm_=original_clip
        normalizer.close()
        vec.close()


def main():
    torch.set_num_threads(1)
    for seed in TRAIN_SEEDS:
        # The original 8-epoch control has already been screened and stopped
        # after collapse. Continue only the single-factor 4-epoch candidate.
        run(seed,"epochs4_candidate",4)


if __name__=="__main__":
    main()
