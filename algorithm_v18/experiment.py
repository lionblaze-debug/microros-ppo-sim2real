"""v1.8 expert validation and episode-grouped demonstration collection."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v15.env import OUT as V15_OUT
from algorithm_v17.env import OUT as V17_OUT
from deployment.action_adapter import saturate, twist
from envs.config import load_config
from hardware_v11.smoke import hashes as hardware_hashes
from scripts.train_hardware_v11 import digest
from algorithm_v18.env import Stage1Env
from algorithm_v18.expert import reference_action

ROOT = V15_OUT.parent.parent
OUT = V17_OUT.parent / "algorithm_v18"
DRIVE = load_config()["red"]
VIRTUAL_CAPTURES = {"capture"}
REASON_CODE = {"": 0, "capture": 1, "red_collision": 2, "target_contact": 3,
               "timeout": 4, "red_out": 5, "blue_out": 6, "invalid": 7,
               "blue_stuck": 8, "blue_collision": 9}
EXPERT_SEEDS = tuple(range(809001, 809065))
DEV_SEEDS = tuple(range(813001, 813065))
CONFIRM_SEEDS = tuple(range(814001, 814065))
TRAIN_SEED_START = 819001
VAL_SEEDS = tuple(range(821001, 821065))
DIAG_SEEDS = tuple(range(822001, 822065))


def locked_manifest():
    return dict(hardware_lock_sha256=freeze(), hardware_sources=hardware_hashes(),
        v15_teacher_source_sha256=digest(ROOT/"algorithm_v15"/"physics.py"),
        v17_static_env_source_sha256=digest(ROOT/"algorithm_v17"/"env.py"),
        observation_shape=[40], action_shape=[2], control_hz=20,
        environment="hardware_v11, static_empty, original reward, real sensor interface",
        final_holdout_used=False)


def summary(episodes):
    n=max(1,len(episodes))
    outcomes={}
    for row in episodes:
        outcomes[row["outcome"]]=outcomes.get(row["outcome"],0)+1
    total_steps=sum(row["steps"] for row in episodes)
    return dict(episodes=len(episodes),outcomes=outcomes,
        captures=outcomes.get("capture",0),collisions=outcomes.get("red_collision",0)+outcomes.get("target_contact",0),
        capture_rate=outcomes.get("capture",0)/n,
        collision_rate=(outcomes.get("red_collision",0)+outcomes.get("target_contact",0))/n,
        timeout_rate=outcomes.get("timeout",0)/n,
        mean_steps=float(np.mean([e["steps"] for e in episodes])) if episodes else 0.,
        mean_min_distance_m=float(np.mean([e["min_distance_m"] for e in episodes])) if episodes else None,
        camera_valid_fraction=sum(e["camera_valid_steps"] for e in episodes)/max(1,total_steps),
        fusion_valid_fraction=sum(e["fusion_valid_steps"] for e in episodes)/max(1,total_steps),
        initial_speeds_mps=sorted(set(round(float(e["initial_speed_mps"]),3) for e in episodes)),
        obstacles_per_episode=sorted(set(e["obstacles"] for e in episodes)))


def run_episode(seed, save_trace=False):
    env=Stage1Env()
    rows=[]
    try:
        obs,reset_info=env.reset(seed=int(seed))
        spawn=dict(env.spawn_record)
        min_distance=float("inf")
        while True:
            raw=reference_action(env)
            clipped=np.clip(raw,-1.,1.).astype(np.float32)
            requested=twist(clipped,env.cfg["red"])
            mapped=saturate(requested,env.cfg["red"])
            before_time=float(env.data.time)
            before_distance=float(np.linalg.norm(env.data.xpos[env.blue_body,:2]-env.data.xpos[env.red_body,:2]))
            obs2,reward,terminated,truncated,info=env.step(clipped)
            diag=info["diagnostic"]
            distance=float(info["distance"])
            min_distance=min(min_distance,distance)
            actual_v=float(np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2]))
            actual_w=float(env.data.qvel[env.red_v+5])
            rows.append(dict(observation=np.asarray(obs,dtype=np.float32).copy(),
                teacher_action_raw=raw.copy(),teacher_action_clipped=clipped.copy(),
                mapped_twist=np.asarray(diag["mapped_twist"],dtype=np.float32),
                drive_command=np.asarray(diag["motor_twist"],dtype=np.float32),
                actual_velocity=np.asarray([actual_v,actual_w],dtype=np.float32),
                time_s=before_time,post_distance_m=distance,
                pre_distance_m=before_distance, reward=float(reward),
                reward_terms=dict(info["reward_terms"]),
                camera_valid=bool(obs[36]), fusion_valid=bool(obs[28]),
                fusion_age_s=float(obs[29]),camera_age_s=float(obs[37]),
                range_valid=bool(obs[28] or obs[36]),
                request_saturated=not np.allclose(raw,clipped),
                wheel_saturated=not np.allclose(requested,mapped),
                terminate=bool(terminated),truncate=bool(truncated)))
            obs=obs2
            if terminated or truncated:
                break
        outcome=info["outcome"] or "timeout"
        for row in rows:
            row["termination_reason"] = outcome if row["terminate"] or row["truncate"] else ""
        result=dict(seed=int(seed),outcome=outcome,steps=len(rows),
            initial_speed_mps=spawn["initial_speed_mps"],measured_initial_speed_mps=spawn["measured_initial_linear_mps"],
            initial_yaw_rate_rps=spawn["initial_yaw_rate_rps"],condition=spawn,
            obstacles=spawn["obstacle_count"],camera_valid_steps=sum(r["camera_valid"] for r in rows),
            fusion_valid_steps=sum(r["fusion_valid"] for r in rows),
            min_distance_m=min_distance,max_capture_hold_s=float(env.hold),
            return_raw=sum(r["reward"] for r in rows),
            discounted_return=float(sum(.99**i*r["reward"] for i,r in enumerate(rows))),
            episode_id=f"stage1-{int(seed)}")
        return result,rows
    finally:
        env.close()


def _write_traces(path, episodes):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,"wt",encoding="utf-8") as stream:
        for row in episodes:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def validate_expert():
    if (OUT/"expert_validation.json").exists():
        raise FileExistsError(OUT/"expert_validation.json")
    started=time.perf_counter()
    episodes=[]
    trace_path=OUT/"expert_validation_traces.jsonl.gz"
    if trace_path.exists():
        # Recover a complete run if the process ended after writing traces but
        # before the summary artifact was committed.
        grouped={}
        with gzip.open(trace_path,"rt",encoding="utf-8") as stream:
            for line in stream:
                row=json.loads(line)
                grouped.setdefault(int(row["seed"]),[]).append(row)
        if set(grouped)==set(EXPERT_SEEDS) and all(rows[-1].get("termination_reason") for rows in grouped.values()):
            for seed in EXPERT_SEEDS:
                rows=grouped[seed]
                condition=__import__("algorithm_v18.env",fromlist=["condition_for_seed"]).condition_for_seed(seed)
                episodes.append(dict(seed=seed,outcome=rows[-1]["termination_reason"],steps=len(rows),
                    initial_speed_mps=condition["initial_speed_mps"],
                    measured_initial_speed_mps=float(rows[0]["observation"][30]),
                    initial_yaw_rate_rps=condition["initial_yaw_rate_rps"],condition=condition,
                    obstacles=0,camera_valid_steps=sum(r["camera_valid"] for r in rows),
                    fusion_valid_steps=sum(r["fusion_valid"] for r in rows),
                    min_distance_m=min(r["post_distance_m"] for r in rows),
                    max_capture_hold_s=None,return_raw=sum(r["reward"] for r in rows),
                    discounted_return=float(sum(.99**i*r["reward"] for i,r in enumerate(rows))),
                    episode_id=f"stage1-{seed}",
                    trace_recovered_after_summary_write_error=True))
            result=dict(lock=locked_manifest(),seeds=list(EXPERT_SEEDS),episodes=episodes,
                summary=summary(episodes),wall_seconds=None,
                teacher="algorithm_v15.physics.witness static-empty direct branch; privileged state only to create labels",
                teacher_in_student_inference=False,trace_recovered_after_summary_write_error=True)
            save(OUT/"expert_validation.json",result)
            return result
    with gzip.open(trace_path,"wt",encoding="utf-8") as trace:
        for index,seed in enumerate(EXPERT_SEEDS,1):
            episode,rows=run_episode(seed)
            episodes.append(episode)
            for row in rows:
                slim={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items()}
                trace.write(json.dumps(dict(seed=seed,**slim),allow_nan=False)+"\n")
            if index%8==0:
                print(f"expert validation {index}/64: {summary(episodes)}",flush=True)
    result=dict(lock=locked_manifest(),seeds=list(EXPERT_SEEDS),episodes=episodes,
        summary=summary(episodes),wall_seconds=time.perf_counter()-started,
        teacher="algorithm_v15.physics.witness static-empty direct branch; privileged state only to create labels",
        teacher_in_student_inference=False)
    save(OUT/"expert_validation.json",result)
    print(json.dumps(result["summary"],ensure_ascii=False),flush=True)
    return result


def _arrays(rows):
    if not rows:
        return dict(observations=np.empty((0,40),np.float32),actions=np.empty((0,2),np.float32),
            executed_actions=np.empty((0,2),np.float32),timestamps=np.empty(0,np.float64),
            episode_seed=np.empty(0,np.int64),camera_valid=np.empty(0,np.uint8),
            fusion_valid=np.empty(0,np.uint8),fusion_age_s=np.empty(0,np.float32),
            camera_age_s=np.empty(0,np.float32),termination_code=np.empty(0,np.uint8))
    return dict(observations=np.stack([r["observation"] for r in rows]).astype(np.float32),
        actions=np.stack([r["teacher_action_clipped"] for r in rows]).astype(np.float32),
        executed_actions=np.stack([r["drive_command"] for r in rows]).astype(np.float32)
            / np.asarray([DRIVE["v_max"],DRIVE["omega_max"]],np.float32),
        timestamps=np.asarray([r["time_s"] for r in rows],np.float64),
        episode_seed=np.asarray([r["seed"] for r in rows],np.int64),
        camera_valid=np.asarray([r["camera_valid"] for r in rows],np.uint8),
        fusion_valid=np.asarray([r["fusion_valid"] for r in rows],np.uint8),
        fusion_age_s=np.asarray([r["fusion_age_s"] for r in rows],np.float32),
        camera_age_s=np.asarray([r["camera_age_s"] for r in rows],np.float32),
        termination_code=np.asarray([REASON_CODE.get(r["termination_reason"],0) for r in rows],np.uint8))


def _save_split(name, episodes, rows_by_seed):
    folder=OUT/"demonstrations"
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for episode in episodes:
        for source in rows_by_seed[episode["seed"]]:
            row=dict(source)
            row["seed"]=episode["seed"]
            rows.append(row)
    arrays=_arrays(rows)
    np.savez_compressed(folder/f"{name}.npz",**arrays)
    return dict(split=name,episodes=len(episodes),samples=len(rows),seeds=[e["seed"] for e in episodes],
        captures=sum(e["outcome"]=="capture" for e in episodes),
        unusable_episodes=sum(e["outcome"]!="capture" for e in episodes),
        path=(folder/f"{name}.npz").relative_to(OUT).as_posix())


def collect_demonstrations(min_train_samples=20000,max_train_episodes=1000):
    if not (OUT/"expert_validation.json").is_file():
        raise RuntimeError("Run expert-validation first")
    val=json.loads((OUT/"expert_validation.json").read_text(encoding="utf-8"))
    if val["summary"]["capture_rate"]<.90 or val["summary"]["collision_rate"]>.05:
        raise RuntimeError("Reference controller did not pass the 64-episode quality gate; BC data collection stopped")
    started=time.perf_counter()
    train_eps=[]; rows_by_seed={}; train_count=0
    seed=TRAIN_SEED_START
    while train_count<min_train_samples and len(train_eps)<max_train_episodes:
        episode,rows=run_episode(seed)
        seed+=1
        rows_by_seed[episode["seed"]]=rows
        train_eps.append(episode)
        train_count+=len(rows) if episode["outcome"]=="capture" else 0
        if len(train_eps)%20==0:
            print(f"demo train episodes={len(train_eps)} successful_samples={train_count}",flush=True)
    if train_count<min_train_samples:
        raise RuntimeError(f"Only collected {train_count} successful demonstrations in {len(train_eps)} episodes")
    # Reuse 64 complete, already collected expert-validation trajectories as
    # action-label validation/diagnostic splits. Train scenes use disjoint seeds.
    auxiliary={"validation":[],"diagnostic":[]}
    trace_groups={}
    with gzip.open(OUT/"expert_validation_traces.jsonl.gz","rt",encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line); seed0=int(row.pop("seed"))
            for key in ("observation","teacher_action_raw","teacher_action_clipped","mapped_twist","drive_command","actual_velocity"):
                row[key]=np.asarray(row[key],dtype=np.float32)
            trace_groups.setdefault(seed0,[]).append(row)
    expert_report=json.loads((OUT/"expert_validation.json").read_text(encoding="utf-8"))
    expert_by_seed={e["seed"]:e for e in expert_report["episodes"]}
    for index,case_seed in enumerate(EXPERT_SEEDS):
        name="validation" if index<32 else "diagnostic"
        auxiliary[name].append(expert_by_seed[case_seed])
        rows_by_seed[case_seed]=trace_groups[case_seed]
    split_rows=[]
    split_rows.append(_save_split("train",train_eps,rows_by_seed))
    split_rows.append(_save_split("validation",auxiliary["validation"],rows_by_seed))
    split_rows.append(_save_split("diagnostic",auxiliary["diagnostic"],rows_by_seed))
    all_eps=train_eps+auxiliary["validation"]+auxiliary["diagnostic"]
    save(OUT/"demonstrations"/"episodes.json",dict(lock=locked_manifest(),
        split_rule="whole episodes and non-overlapping seed ranges; no row-level shuffle across splits",
        train=[e for e in train_eps],validation=auxiliary["validation"],diagnostic=auxiliary["diagnostic"],
        split_manifest=split_rows,successful_train_samples=train_count,
        total_collected_samples=sum(e["steps"] for e in all_eps),
        successful_train_episodes=sum(e["outcome"]=="capture" for e in train_eps),
        train_collection_interactions=sum(e["steps"] for e in train_eps),
        validation_and_diagnostic_interactions=sum(e["steps"] for e in auxiliary["validation"]+auxiliary["diagnostic"]),
        wall_seconds=time.perf_counter()-started,holdout_used=False))
    trace_rows=[]
    for episode in all_eps:
        for row in rows_by_seed[episode["seed"]]:
            clean=dict(row)
            clean["seed"]=episode["seed"]
            for key,value in list(clean.items()):
                if isinstance(value,np.ndarray): clean[key]=value.tolist()
            trace_rows.append(clean)
    _write_traces(OUT/"demonstrations"/"episode_traces.jsonl.gz",trace_rows)
    print("demonstration collection complete",json.dumps(split_rows),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("expert-validate","collect"))
    parser.add_argument("--min-train-samples",type=int,default=20000)
    parser.add_argument("--max-train-episodes",type=int,default=1000)
    args=parser.parse_args()
    if args.phase=="expert-validate": validate_expert()
    else: collect_demonstrations(args.min_train_samples,args.max_train_episodes)


if __name__=="__main__":
    main()
