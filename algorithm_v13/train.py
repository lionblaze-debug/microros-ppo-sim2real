"""Conditional paired PPO training with an auditable sampled/executed action split."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v12.train import MonitorTraining, PARAMS
from algorithm_v13.calibrate import OUT
from algorithm_v13.curriculum import CourseAuditEnv, verify
from algorithm_v13.experiment import episodes, summarize
from scripts.train import save_bundle
from scripts.train_hardware_v11 import DEV, digest

STEPS_PER_LEVEL = 12288
SEEDS = (783001,783101)


class TrajectoryAudit(MonitorTraining):
    def __init__(self, level, output):
        super().__init__(level)
        self.trace=output
        self.intervened=self.brakes=self.distortion=0
        self.sampled=[]
        self.log_probs=[]
        self.verified_rollouts=0

    def _on_rollout_start(self):
        self.sampled.clear()
        self.log_probs.clear()

    def _on_step(self):
        super()._on_step()
        actions=self.locals["actions"].copy()
        probs=self.locals["log_probs"].detach().cpu().numpy().copy()
        self.sampled.append(actions)
        self.log_probs.append(probs)
        rows=[]
        for worker,info in enumerate(self.locals["infos"]):
            d=info["safety"]
            self.intervened+=d["intervened"]
            self.brakes+=d["brake"]
            self.distortion+=d["distortion"]
            rows.append(dict(worker=worker,sampled=actions[worker].tolist(),log_prob=float(probs[worker]),
                sampled_input=self.locals["clipped_actions"][worker].tolist(),outcome=info["outcome"],**d))
        self.trace.write(json.dumps(dict(step=self.num_timesteps,workers=rows))+"\n")
        return True

    def _on_rollout_end(self):
        buf=self.model.rollout_buffer
        np.testing.assert_array_equal(buf.actions,np.asarray(self.sampled))
        np.testing.assert_array_equal(buf.log_probs,np.asarray(self.log_probs))
        self.verified_rollouts+=1


def train(arm,seed):
    root=OUT/"runs"/f"{arm}_{seed}"
    root.mkdir(parents=True,exist_ok=False)
    locked=freeze()
    enabled=arm=="B"
    config=dict(hardware_lock_sha256=locked,arm=arm,seed=seed,workers=4,observation_shape=[40],
        action_shape=[2],recurrent=False,algo="MlpPolicy",steps_per_level=STEPS_PER_LEVEL,
        curriculum=[1,2,3,4],ppo=PARAMS,baseline_reward=True,safety_enabled=enabled,
        source_hashes={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    save(root/"config.json",config)
    vec=SubprocVecEnv([lambda:Monitor(CourseAuditEnv(enabled=enabled,level=1)) for _ in range(4)],
                      start_method="spawn")
    vec.seed(seed)
    norm=VecNormalize(vec,norm_obs=True,norm_reward=True,clip_obs=10.)
    history=[]
    try:
        model=PPO("MlpPolicy",norm,policy_kwargs={"net_arch":{"pi":[128,128],"vf":[128,128]}},
                  seed=seed,**PARAMS)
        model.set_logger(configure(str(root),["csv"]))
        for level in range(1,5):
            assert norm.env_method("set_course_level",level)==[level]*4
            initial_obs=norm.reset()
            initial=verify(level,norm.env_method("audited_spawn"))
            model._last_obs=initial_obs
            model._last_episode_starts=np.ones(norm.num_envs,dtype=bool)
            model._last_original_obs=norm.get_original_obs()
            started=perf_counter()
            with gzip.open(root/f"actions_level_{level}.jsonl.gz","wt",encoding="utf-8") as out:
                callback=TrajectoryAudit(level,out)
                model.learn(STEPS_PER_LEVEL,callback=callback,reset_num_timesteps=False)
            final=verify(level,norm.env_method("audited_spawn"))
            step=model.num_timesteps
            folder=root/f"step_{step:07d}"
            save_bundle(folder,model,norm,config)
            env=CourseAuditEnv(enabled=enabled,level=4)
            try:
                dev=[episodes(model,norm,env,s) for s in (DEV if level==4 else DEV[:4])]
            finally:
                env.close()
            score=summarize(dev)
            save(folder/"development.json",dict(episodes=dev,score=score))
            history.append(dict(level=level,steps=step,worker_transitions=STEPS_PER_LEVEL//4,
                workers_at_transition=initial,workers_at_end=final,rollouts_verified=callback.verified_rollouts,
                intervention_rate=callback.intervened/callback.actions,
                brake_steps=callback.brakes,distortion_per_step=callback.distortion/callback.actions,
                env_outcomes=dict(callback.outcomes),dev=score,seconds=perf_counter()-started))
            save(root/"training.json",history)
            print(arm,seed,step,score,flush=True)
        save(root/"completed.json",dict(steps=model.num_timesteps,bundle=str(folder)))
    finally:
        norm.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",required=True,type=int,choices=SEEDS)
    args=p.parse_args()
    paired=json.loads((OUT/"paired_safety.json").read_text(encoding="utf-8"))
    if not paired["training_authorized_by_evidence"] or paired["hardware_lock_sha256"]!=freeze():
        p.error("Frozen-weight evaluation did not pass the phase-two decision criteria")
    torch.set_num_threads(1)
    for arm in ("A","B"):
        train(arm,args.seed)


if __name__=="__main__":
    os.environ.setdefault("OMP_NUM_THREADS","1")
    main()
