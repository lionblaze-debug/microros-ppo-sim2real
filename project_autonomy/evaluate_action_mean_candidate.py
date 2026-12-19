"""Paired 64-episode L5 development evaluation for action-mean PPO branch."""
from __future__ import annotations
import argparse, json, pickle
from pathlib import Path
from stable_baselines3 import PPO
from project_autonomy.reference_kl_ppo import ReferenceKLPPO
from algorithm_v19.evaluate import evaluate
from project_autonomy.frozen_candidate_screen import ROOT

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint",type=Path);p.add_argument("--n",type=int,default=64)
    a=p.parse_args();ck=a.checkpoint.resolve()
    meta=json.loads((ck/"metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256")!="a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959":raise RuntimeError("hardware lock mismatch")
    if meta.get("ppo_hyperparameters",{}).get("action_mean_penalty_coef")!=0.01 or meta.get("actor_privileged_state",False):raise RuntimeError("not the expected deployable PPO candidate")
    model=ReferenceKLPPO.load(str(ck/"model.zip"),device="cpu")
    norm=pickle.load((ck/"vecnormalize.pkl").open("rb"));norm.training=False;norm.norm_reward=False
    out=ROOT/"outputs/algorithm_v40/development"/f"L5_action_mean_step_{meta['global_step']}_n{a.n}.json"
    seeds=range(3_900_405_000,3_900_405_000+a.n)
    packet=evaluate(model,norm,seeds,5,deterministic=True,output=out)
    baseline_path=ROOT/"outputs/algorithm_v24/development/L5/v27_20261130_200113_step_000614400_a001/current/step_000614400_L5_n64.json"
    baseline=json.loads(baseline_path.read_text(encoding="utf-8"))["summary"]
    result=dict(checkpoint=str(ck),candidate_summary=packet["summary"],baseline_summary=baseline,
        gate=dict(episodes=a.n,captures_min=52 if a.n==64 else (80*a.n+99)//100,
            collisions_max=12 if a.n==64 else 20*a.n//100),
        gate_passed=(packet["summary"]["captures"] >= (52 if a.n==64 else (80*a.n+99)//100)
            and packet["summary"]["collisions"] <= (12 if a.n==64 else 20*a.n//100)),
        final_holdout_used=False,baseline_source=str(baseline_path),result_path=str(out))
    result_path=ROOT/"outputs/algorithm_v40"/f"ACTION_MEAN_CANDIDATE_STEP_{meta['global_step']}.json"
    result_path.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"))
    state["training"]["active"]=False;state["training"]["current_checkpoint"]=str(ck)
    state["training"]["latest_action_mean_candidate"]={**result,"candidate":"PPO Gaussian mean out-of-bounds regularization","action_mean_penalty_coef":0.01}
    state["training"]["next_action"]=("Run eligible L5 historical ability and 128-episode independent confirmation" if result["gate_passed"]
        else "Reject action-mean candidate; select the next evidence-supported PPO path")
    state["current_status"]="L5 action-mean regularized PPO candidate evaluated; formal confirmation pending only if development gate passed"
    tmp=ROOT/"PROJECT_STATE.json.tmp";tmp.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8");tmp.replace(ROOT/"PROJECT_STATE.json")
    print(json.dumps(result,ensure_ascii=False),flush=True)
