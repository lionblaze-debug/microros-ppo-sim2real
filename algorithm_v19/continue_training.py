"""Continue a promising seed from its complete paired v1.9 checkpoint."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v19.env import STAGES
from algorithm_v19.evaluate import evaluate, selection_key
from algorithm_v19.train import (N_ENVS, OUT, SCREEN_SEEDS, SELECT_SEEDS, StepAudit,
    confirmation_seeds, make_base_env, save_bundle, set_env_curriculum, sha)


def continue_seed(seed=919201, target_steps=131072):
    formal = OUT/"formal"/f"seed_{seed}"
    if not (formal/"completed.json").is_file():
        raise RuntimeError(f"Initial formal budget is not complete for seed {seed}")
    starting = formal/f"step_{int(json.loads((formal/'completed.json').read_text())['actual_ppo_steps']):07d}"
    if not (starting/"model.zip").is_file() or not (starting/"vecnormalize.pkl").is_file():
        raise FileNotFoundError(f"Missing full model/normalizer pair: {starting}")
    metadata = json.loads((starting/"metadata.json").read_text(encoding="utf-8"))
    course, passed = int(metadata["current_stage"]), list(metadata["history_stages"])
    if course == 0 and not passed:
        raise RuntimeError("Refusing extension without a demonstrated curriculum promotion")
    branch = OUT/"extensions"/f"seed_{seed}_to_{target_steps}"
    if (branch/"completed.json").is_file():
        print(f"extension already complete: {branch}", flush=True); return
    branch.mkdir(parents=True, exist_ok=True)
    if any(branch.iterdir()):
        raise FileExistsError(f"Refusing ambiguous extension branch: {branch}")
    source_files = [Path(__file__), Path(__import__("algorithm_v19.train",fromlist=["__file__"]).__file__),
                    Path(__import__("algorithm_v19.env",fromlist=["__file__"]).__file__)]
    manifest = dict(seed=int(seed), from_checkpoint=str(starting), starting_step=int(metadata["steps"]),
        target_steps=int(target_steps), hardware_lock_sha256=freeze(),
        sources={p.relative_to(OUT.parents[1]).as_posix(): sha(p) for p in source_files},
        optimizer_state_loaded=True, paired_vecnormalize_loaded=True, final_holdout_used=False)
    save(branch/"extension_manifest.json",manifest)
    base = make_base_env(seed+int(metadata["steps"]))
    norm = VecNormalize.load(starting/"vecnormalize.pkl",base)
    norm.training=True; norm.norm_reward=True
    model = PPO.load(starting/"model.zip",env=norm,device="cpu")
    if int(model.num_timesteps) != int(metadata["steps"]):
        raise RuntimeError("Loaded PPO step count does not match checkpoint metadata")
    model.set_logger(configure(str(branch),["csv"]))
    workers = set_env_curriculum(norm,model,course,passed)
    history=[]; stage_samples=[dict() for _ in range(N_ENVS)]
    consecutive=0; best_checkpoint=None; best_key=None; start=time.perf_counter()
    save(branch/"config.json",dict(seed=int(seed),start_global_step=int(model.num_timesteps),
        target_global_step=int(target_steps),stage=course,passed_stages=passed,workers=workers,
        ppo=metadata["ppo"],resume_complete_optimizer=True,resume_vecnormalize=True,
        holdout_used=False))
    try:
        while model.num_timesteps < target_steps:
            before=int(model.num_timesteps)
            audit=StepAudit()
            model.learn(4096,callback=audit,reset_num_timesteps=False)
            if int(model.num_timesteps)!=before+4096:
                raise RuntimeError("Extension did not advance exactly one checkpoint block")
            for worker, counts in enumerate(audit.worker_stage_steps):
                for lesson, count in counts.items():
                    stage_samples[worker][lesson]=stage_samples[worker].get(lesson,0)+int(count)
            folder=branch/f"step_{model.num_timesteps:07d}"
            live=norm.env_method("audited_curriculum")
            save_bundle(model,norm,folder,arm="continued_random_init_standard_ppo",seed=seed,
                stage=course,history=passed,step=model.num_timesteps,params=metadata["ppo"],audit=audit.snapshot())
            row=dict(seed=int(seed),step=int(model.num_timesteps),current_stage=course,
                stage_at_checkpoint=course,passed_stages=list(passed),workers=live,
                rollout=audit.snapshot(),cumulative_worker_stage_steps=stage_samples,
                ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                    if k.startswith("train/") and np.isfinite(v)},
                action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
                seconds_from_branch_start=time.perf_counter()-start)
            if model.num_timesteps%8192==0:
                norm.training=False; norm.norm_reward=False
                screen=evaluate(model,norm,SCREEN_SEEDS,course,
                    output=folder/f"dev_screen_{len(SCREEN_SEEDS)}.json")
                row["screen_dev"]=screen["summary"]
                retention={}
                for old in passed:
                    ret=evaluate(model,norm,SCREEN_SEEDS,old,
                        output=folder/f"retention_stage_{old}_screen.json")
                    retention[str(old)]=ret["summary"]
                row["retention_screen"]=retention
                norm.training=True; norm.norm_reward=True
                key=selection_key(screen["summary"])
                if best_key is None or key>best_key: best_key,best_checkpoint=key,folder
                threshold=.90 if course<=2 else .85
                gate=(screen["summary"]["capture_rate"]>=threshold and screen["summary"]["collision_rate"]<=.05
                    and all(retention.get(str(old),{}).get("capture_rate",0.)>=(.90 if old<=2 else .85)
                        and retention.get(str(old),{}).get("collision_rate",1.)<=.05 for old in passed))
                if gate:
                    norm.training=False; norm.norm_reward=False
                    selected=evaluate(model,norm,SELECT_SEEDS,course,
                        output=folder/f"dev_selection_{len(SELECT_SEEDS)}.json")
                    confirm_ids=confirmation_seeds(course,model.num_timesteps)
                    confirmed=evaluate(model,norm,confirm_ids,course,
                        output=folder/f"dev_confirmation_{len(confirm_ids)}.json")
                    ret_full={}
                    for old in passed:
                        old_sel=evaluate(model,norm,SELECT_SEEDS,old,
                            output=folder/f"retention_stage_{old}_selection_{len(SELECT_SEEDS)}.json")
                        old_ids=confirmation_seeds(old,model.num_timesteps)
                        old_conf=evaluate(model,norm,old_ids,old,
                            output=folder/f"retention_stage_{old}_confirmation_{len(old_ids)}.json")
                        ret_full[str(old)]=dict(selection=old_sel["summary"],confirmation=old_conf["summary"])
                    norm.training=True; norm.norm_reward=True
                    gate=(selected["summary"]["capture_rate"]>=threshold and selected["summary"]["collision_rate"]<=.05
                        and confirmed["summary"]["capture_rate"]>=threshold and confirmed["summary"]["collision_rate"]<=.05
                        and all(v["selection"]["capture_rate"]>=(.90 if int(k)<=2 else .85)
                            and v["selection"]["collision_rate"]<=.05
                            and v["confirmation"]["capture_rate"]>=(.90 if int(k)<=2 else .85)
                            and v["confirmation"]["collision_rate"]<=.05 for k,v in ret_full.items()))
                    row["promotion_gate"]=dict(passed=bool(gate),selection=selected["summary"],
                        confirmation=confirmed["summary"],retention=ret_full,
                        seeds_selection=list(SELECT_SEEDS),seeds_confirmation=list(confirm_ids))
                consecutive=consecutive+1 if gate else 0
                if consecutive>=2 and course<7:
                    passed.append(course); course+=1; consecutive=0
                    worker_state=set_env_curriculum(norm,model,course,passed)
                    row["curriculum_promotion"]=dict(new_stage=course,passed_stages=list(passed),workers=worker_state)
                    transition=branch/f"transition_to_level_{course}_step_{model.num_timesteps:07d}"
                    save_bundle(model,norm,transition,arm="continued_random_init_standard_ppo",seed=seed,
                        stage=course,history=passed,step=model.num_timesteps,params=metadata["ppo"],audit=None)
            history.append(row); save(branch/"training_history.json",history)
            print(f"extension seed={seed} step={model.num_timesteps} stage={course} "
                  f"screen={row.get('screen_dev',{}).get('capture_rate','pending')}",flush=True)
        if best_checkpoint is None:
            best_checkpoint=branch/f"step_{model.num_timesteps:07d}"
        save(branch/"completed.json",dict(seed=int(seed),start_checkpoint=str(starting),
            starting_step=int(metadata["steps"]),actual_additional_steps=int(model.num_timesteps)-int(metadata["steps"]),
            actual_global_step=int(model.num_timesteps),current_stage=course,passed_stages=passed,
            best_screen_checkpoint=str(best_checkpoint),promotion_confirmed=any(
                r.get("promotion_gate",{}).get("passed",False) for r in history),holdout_used=False))
        progress_path=OUT/"CURRICULUM_PROGRESS.json"
        progress=json.loads(progress_path.read_text(encoding="utf-8"))
        progress.setdefault("extensions",{})[str(seed)]=dict(branch=str(branch),
            start_step=int(metadata["steps"]),actual_global_step=int(model.num_timesteps),
            current_stage=course,passed_stages=passed,final_screen=history[-1].get("screen_dev"))
        save(progress_path,progress)
    finally:
        norm.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=919201)
    p.add_argument("--target-steps",type=int,default=131072)
    a=p.parse_args(); torch.set_num_threads(1)
    continue_seed(a.seed,a.target_steps)


if __name__=="__main__": main()
