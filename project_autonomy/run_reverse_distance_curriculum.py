"""Finite v4 reverse-distance PPO candidate; stops after a paired 64-episode dev.

Only the reset distribution of one L5 worker is progressed through previously
validated legal distance bands. Other workers keep the normal L5 distribution
and one worker retains L4. PPO remains on-policy throughout.
"""
from __future__ import annotations
import json
import os
import pickle
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
os.environ.setdefault("PROJECT_AUTONOMY_SCREEN_N","4")

from stable_baselines3 import PPO
from project_autonomy import train_stage
from algorithm_v19.evaluate import evaluate

SOURCE=ROOT/"outputs/project_autonomy/training/L5/v27_20261130_155459_L5_chunk004_from000589824/checkpoints/step_000606208"
OUT=ROOT/"outputs/algorithm_v40/training"
RUN_PREFIX="L5_reverse_distance_curriculum_from606208"
SCHEDULE=(
    ("capture_window", "l5_capture_window"),
    ("capture_approach", "l5_capture_approach"),
    ("full_l5_distribution", "near_dynamic_approach"),
)
DEV_SEEDS=range(3_900_405_000,3_900_405_064)


def write_json(path:Path, packet:dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(packet,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)


def main():
    if not SOURCE.is_dir(): raise FileNotFoundError(SOURCE)
    state_path=ROOT/"PROJECT_STATE.json"
    state=json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("hardware_lock_sha256")!="a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959":
        raise RuntimeError("locked hardware fingerprint mismatch")
    if state.get("final_holdout")!="SEALED_UNUSED" or state.get("final_holdout_used",False):
        raise RuntimeError("final holdout must remain sealed")
    # This schedule fingerprint prevents repeating the same candidate by accident.
    fingerprint="reverse-distance-v1:capture-window->capture-approach->full-L5;one-focused-worker;L4-retention;24,576-steps"
    registry=ROOT/"outputs/algorithm_v40/candidate_fingerprints.json"
    reg=json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {"rejected":[],"active":[]}
    if any(r.get("fingerprint")==fingerprint for r in reg.get("rejected",[])+reg.get("completed",[])):
        raise RuntimeError("this reverse-distance fingerprint has already been attempted")
    reg.setdefault("active",[]).append({"fingerprint":fingerprint,"source":str(SOURCE),"started":True})
    write_json(registry,reg)
    train_stage.OUT=OUT
    source=SOURCE
    blocks=[]
    for index,(label,profile) in enumerate(SCHEDULE,1):
        run_id=f"{RUN_PREFIX}_block{index}_{label}"
        train_stage.run(source=SOURCE,stage=5,passed=[0,1,2,3,4],steps=8192,
            seed=2433501,run_id=run_id,resume=source,hard_worker=(2 if label!="full_l5_distribution" else -1),
            current_workers=3,l3_hard_profile=profile,action_mean_penalty_coef=0.0,
            historical_screen_interval_blocks=99)
        run_dir=OUT/"L5"/run_id
        completed=json.loads((run_dir/"completed_chunk.json").read_text(encoding="utf-8"))
        source=Path(completed["final_checkpoint"])
        if not source.is_dir(): raise RuntimeError(f"missing completed checkpoint {source}")
        block={"block":index,"label":label,"profile":profile,"steps":completed["additional_interactions"],
               "global_step":completed["final_global_step"],"checkpoint":str(source),
               "elapsed_wall_s":completed["elapsed_wall_s"],"worker_stages":[5,5,5,4],
               "focused_worker":(2 if label!="full_l5_distribution" else None)}
        blocks.append(block)
        write_json(ROOT/"outputs/algorithm_v40/REVERSE_DISTANCE_PROGRESS.json",{
            "status":"training","fingerprint":fingerprint,"blocks":blocks,
            "final_holdout_used":False,"current_checkpoint":str(source)})

    model=PPO.load(str(source/"model.zip"),device="cpu")
    with (source/"vecnormalize.pkl").open("rb") as f: norm=pickle.load(f)
    norm.training=False;norm.norm_reward=False
    eval_path=ROOT/"outputs/algorithm_v40/development"/f"L5_reverse_distance_step_{blocks[-1]['global_step']}_n64.json"
    packet=evaluate(model,norm,DEV_SEEDS,5,deterministic=True,output=eval_path)
    summary=packet["summary"]
    gate=summary["captures"]>=52 and summary["collisions"]<=12 and summary["stopped_fraction"]<0.20
    baseline_path=ROOT/"outputs/algorithm_v24/development/L5/v27_20261130_194844_step_000606208_a001/current/step_000606208_L5_n64.json"
    baseline=json.loads(baseline_path.read_text(encoding="utf-8"))["summary"]
    result={"status":"DEV_GATE_PASS" if gate else "REJECTED_NO_DEV_GATE",
        "fingerprint":fingerprint,"source_checkpoint":str(SOURCE),"candidate_checkpoint":str(source),
        "candidate_summary":summary,"baseline_checkpoint":str(SOURCE),"baseline_summary":baseline,
        "paired_net_change":{"captures":summary["captures"]-baseline["captures"],
                             "collisions":summary["collisions"]-baseline["collisions"],
                             "timeouts":summary["timeouts"]-baseline["timeouts"]},
        "development_result":str(eval_path),"blocks":blocks,"candidate_steps":sum(b["steps"] for b in blocks),
        "gate":{"episodes":64,"captures_min":52,"collisions_max":12,"stopped_fraction_max_exclusive":0.20},
        "formal_confirmation_started":False,"final_holdout_used":False}
    write_json(ROOT/"outputs/algorithm_v40/REVERSE_DISTANCE_RESULT.json",result)
    reg=json.loads(registry.read_text(encoding="utf-8"))
    reg["active"]=[r for r in reg.get("active",[]) if r.get("fingerprint")!=fingerprint]
    reg.setdefault("completed",[]).append({"fingerprint":fingerprint,"status":result["status"],
        "candidate_checkpoint":str(source),"candidate_steps":result["candidate_steps"]})
    write_json(registry,reg)
    write_json(ROOT/"outputs/algorithm_v40/REVERSE_DISTANCE_PROGRESS.json",result)
    state=json.loads(state_path.read_text(encoding="utf-8"))
    state["training"]["active"]=False
    state["training"]["current_checkpoint"]=str(source if gate else SOURCE)
    state["training"]["latest_reverse_distance_candidate"]=result
    state["training"]["next_action"]=("Run historical ability and independent 128-episode L5 confirmation" if gate
        else "Do not extend this candidate; inspect remaining v4 auxiliary-feature evidence before any new training")
    state["current_status"]=f"L5 reverse-distance candidate {result['status']}"
    write_json(state_path,state)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__": main()
