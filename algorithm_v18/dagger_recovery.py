"""DAgger-style state aggregation: student drives while the offline teacher labels."""
import gzip,json,time
from pathlib import Path

import numpy as np
import torch

from algorithm_v12.diagnose import freeze,save
from algorithm_v18.env import Stage1Env
from algorithm_v18.expert import reference_action
from algorithm_v18.experiment import OUT,locked_manifest
from algorithm_v18.evaluate import raw_distribution
from hardware_v11.smoke import load_policy

SCENE_SEEDS=tuple(range(814001,814065))
REASON={"":0,"capture":1,"red_collision":2,"target_contact":3,"timeout":4,
        "red_out":5,"blue_out":6,"invalid":7,"blue_stuck":8,"blue_collision":9}

def collect(seed,model,norm):
    env=Stage1Env(); rows=[]
    try:
        obs,_=env.reset(seed=int(seed))
        while True:
            teacher=reference_action(env)
            mean,std,dist=raw_distribution(model,norm,obs)
            student=np.clip(mean,-1,1).astype(np.float32)
            t=float(env.data.time)
            obs2,reward,terminated,truncated,info=env.step(student)
            diag=info["diagnostic"]
            actual=np.asarray([np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2]),
                               env.data.qvel[env.red_v+5]],np.float32)
            rows.append(dict(observation=np.asarray(obs,np.float32).copy(),teacher_action=teacher.copy(),
                student_action_raw=np.asarray(mean,np.float32).copy(),student_action=student.copy(),
                executed_action=np.asarray(diag["motor_twist"],np.float32)/np.asarray(
                    [env.cfg["red"]["v_max"],env.cfg["red"]["omega_max"]],np.float32),
                actual_velocity=actual,timestamp_s=t,seed=int(seed),
                camera_valid=bool(obs[36]),fusion_valid=bool(obs[28]),
                fusion_age_s=float(obs[29]),camera_age_s=float(obs[37]),
                teacher_student_action_l2=float(np.linalg.norm(teacher-student)),
                true_distance_diagnostic=float(info["distance"]),reward=float(reward),
                termination_reason=(info["outcome"] or ("timeout" if truncated else ""))))
            obs=obs2
            if terminated or truncated: break
        return dict(seed=int(seed),outcome=info["outcome"] or "timeout",steps=len(rows),
            mean_teacher_student_action_l2=float(np.mean([r["teacher_student_action_l2"] for r in rows])),
            camera_valid_fraction=float(np.mean([r["camera_valid"] for r in rows])),
            fusion_valid_fraction=float(np.mean([r["fusion_valid"] for r in rows])),
            min_distance_m=float(min(r["true_distance_diagnostic"] for r in rows))),rows
    finally: env.close()

def main():
    if not (OUT/"expert_jitter_validation.json").is_file():
        raise RuntimeError("Validate the teacher on jittered conditions before DAgger collection")
    teacher_report=json.loads((OUT/"expert_jitter_validation.json").read_text(encoding="utf-8"))
    s=teacher_report["summary"]
    if s["capture_rate"]<.90 or s["collision_rate"]>.05:
        raise RuntimeError("Teacher failed the jittered-condition gate")
    if (OUT/"demonstrations"/"dagger_recovery.npz").exists():
        raise FileExistsError("DAgger output already exists")
    torch.set_num_threads(1)
    bc_dir=OUT/"bc"/"seed_818001"/"selected"
    model,norm=load_policy(bc_dir)
    norm.training=False; norm.norm_reward=False
    episodes=[]; all_rows=[]; started=time.perf_counter()
    trace_path=OUT/"demonstrations"/"dagger_recovery_traces.jsonl.gz"
    try:
        with gzip.open(trace_path,"wt",encoding="utf-8") as stream:
            for i,seed in enumerate(SCENE_SEEDS,1):
                episode,rows=collect(seed,model,norm); episodes.append(episode); all_rows.extend(rows)
                for r in rows:
                    clean={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items()}
                    stream.write(json.dumps(clean,allow_nan=False)+"\n")
                if i%16==0: print(f"DAgger student scenes {i}/64, states={len(all_rows)}",flush=True)
    finally: norm.close()
    out=OUT/"demonstrations"/"dagger_recovery.npz"
    np.savez_compressed(out,observations=np.stack([r["observation"] for r in all_rows]).astype(np.float32),
        actions=np.stack([r["teacher_action"] for r in all_rows]).astype(np.float32),
        executed_actions=np.stack([r["executed_action"] for r in all_rows]).astype(np.float32),
        student_actions=np.stack([r["student_action"] for r in all_rows]).astype(np.float32),
        actual_velocity=np.stack([r["actual_velocity"] for r in all_rows]).astype(np.float32),
        timestamps=np.asarray([r["timestamp_s"] for r in all_rows],np.float64),
        episode_seed=np.asarray([r["seed"] for r in all_rows],np.int64),
        camera_valid=np.asarray([r["camera_valid"] for r in all_rows],np.uint8),
        fusion_valid=np.asarray([r["fusion_valid"] for r in all_rows],np.uint8),
        fusion_age_s=np.asarray([r["fusion_age_s"] for r in all_rows],np.float32),
        camera_age_s=np.asarray([r["camera_age_s"] for r in all_rows],np.float32),
        termination_code=np.asarray([REASON.get(r["termination_reason"],0) for r in all_rows],np.uint8))
    outcomes={}
    for e in episodes: outcomes[e["outcome"]]=outcomes.get(e["outcome"],0)+1
    save(OUT/"demonstrations"/"dagger_recovery.json",dict(lock=locked_manifest(),
        episodes=episodes,episode_count=len(episodes),state_count=len(all_rows),outcomes=outcomes,
        training_source="states visited by pure BC seed 818001 under its own actions; reference action is only an offline label",
        student_model=str(bc_dir.relative_to(OUT)),teacher_inference_used=False,
        privileged_state_in_student_input=False,scenario_seeds=list(SCENE_SEEDS),
        actual_environment_interactions=len(all_rows),wall_seconds=time.perf_counter()-started,
        file=out.relative_to(OUT).as_posix(),holdout_used=False))
    print(f"DAgger recovery labels saved: {len(all_rows)}; outcomes={outcomes}",flush=True)

if __name__=="__main__": main()
