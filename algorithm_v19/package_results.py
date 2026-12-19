"""Consolidate v1.9 metrics, plot real training history, and package the best confirmed PPO pair."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from algorithm_v19.train import FORMAL_SEEDS, OUT, PILOT_SEEDS, ORIGINAL, CANDIDATE, sha

ROOT=OUT.parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def result_lock_sha():
    return read(OUT/"EXPERIMENT_LOCK.json")["hardware_lock_sha256"]


def finite_values(rows, name):
    result=[]
    for row in rows:
        try:
            x=float(row.get(name,""))
            if np.isfinite(x): result.append(x)
        except (TypeError,ValueError):
            pass
    return result


def summarize_training_log(path):
    if not Path(path).is_file(): return {}
    with open(path,"r",newline="",encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    names=("time/fps","train/approx_kl","train/clip_fraction","train/entropy_loss",
           "train/explained_variance","train/value_loss","train/learning_rate","train/std")
    result={}
    for name in names:
        values=finite_values(rows,name)
        if values:
            result[name]=dict(mean=float(np.mean(values)),last=float(values[-1]),
                              max=float(np.max(values)),min=float(np.min(values)),samples=len(values))
    return result


def passing_pair(history):
    rows=[r for r in history if r.get("promotion_gate",{}).get("passed")]
    pairs=[]
    for a,b in zip(rows,rows[1:]):
        if (a.get("stage_at_checkpoint")==b.get("stage_at_checkpoint")
                and b.get("step",0)-a.get("step",0)==8192):
            sa=a["stage_at_checkpoint"]
            def key(row):
                g=row["promotion_gate"]
                summaries=[g["selection"],g["confirmation"]]
                return (float(np.mean([x["capture_rate"] for x in summaries])),
                        -float(np.mean([x["collision_rate"] for x in summaries])),
                        -float(np.mean([x["timeout_rate"] for x in summaries])))
            pairs.append((sa,b["step"],key(a),key(b),a,b))
    return pairs


def stage_speed_summary(checkpoint):
    data=[]
    for filename in ("dev_selection_64.json","dev_confirmation_64.json"):
        packet=read(checkpoint/filename)
        bins={"capture_window":[],"0.34_0.50":[],"0.50_0.80":[],">0.80":[]}
        for episode in packet["episodes"]:
            for row in episode.get("trace",[]):
                d=float(row["distance_m"]); speed=float(row["actual_speed_mps"])
                if .20<=d<=.34: bins["capture_window"].append(row)
                elif .34<d<=.50: bins["0.34_0.50"].append(speed)
                elif .50<d<=.80: bins["0.50_0.80"].append(speed)
                else: bins[">0.80"].append(speed)
        window=bins["capture_window"]
        data.append(dict(file=filename,summary=packet["summary"],speed_by_distance={
            k:(float(np.mean(v)) if v and k!="capture_window" else None)
            for k,v in bins.items() if k!="capture_window"},
            capture_window=dict(samples=len(window),mean_actual_speed_mps=float(np.mean([r["actual_speed_mps"] for r in window])) if window else None,
                mean_radial_closing_mps=float(np.mean([r["radial_closing_mps"] for r in window])) if window else None,
                max_capture_hold_s=float(max((r["capture_hold_s"] for r in window),default=0.)))))
    return data


def plot_curves(formal, extension=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    folder=OUT/"plots"; folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    runs=[(int(seed),read(OUT/"formal"/f"seed_{seed}"/"training_history.json"),
           OUT/"formal"/f"seed_{seed}") for seed in formal]
    if extension:
        runs.append((int(extension["seed"]),read(Path(extension["branch"])/"training_history.json"),Path(extension["branch"])))
    for seed,history,run in runs:
        screens=[r for r in history if r.get("screen_dev")]
        fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
        if screens:
            steps=np.asarray([r["step"] for r in screens])/1000.
            axes[0].plot(steps,[r["screen_dev"]["capture_rate"] for r in screens],"o-",label="capture")
            axes[0].plot(steps,[r["screen_dev"]["collision_rate"] for r in screens],"s-",label="collision")
            axes[0].plot(steps,[r["screen_dev"]["timeout_rate"] for r in screens],"^-",label="timeout")
            axes[0].set_ylim(-.03,1.03); axes[0].set_ylabel("rate (16 episode screen)"); axes[0].legend()
            axes[0].grid(alpha=.25)
            axes[0].set_title(f"v1.9 seed {seed}: deterministic development screens")
        log=summarize_training_log(run/"progress.csv")
        try:
            with open(run/"progress.csv","r",newline="",encoding="utf-8") as stream: csvrows=list(csv.DictReader(stream))
            xs=[float(r["time/total_timesteps"])/1000 for r in csvrows if r.get("time/total_timesteps")]
            kl=finite_values(csvrows,"train/approx_kl")
            clip=finite_values(csvrows,"train/clip_fraction")
            common=min(len(xs),len(kl),len(clip))
            if common:
                axes[1].plot(xs[-common:],kl[-common:],label="approx KL")
                axes[1].plot(xs[-common:],clip[-common:],label="clip fraction")
                axes[1].legend()
        except (OSError,ValueError,KeyError):
            pass
        axes[1].set_xlabel("global PPO interactions (thousands)"); axes[1].set_ylabel("PPO update statistic")
        axes[1].grid(alpha=.25)
        fig.tight_layout()
        suffix="_extension" if run.parent==OUT/"extensions" else ""
        filename=folder/f"seed_{seed}{suffix}_training.png"
        fig.savefig(filename,dpi=150); plt.close(fig); paths.append(str(filename))
    return paths


def main():
    pilots={}
    for arm in ("original","candidate"):
        pilots[arm]=[read(OUT/"pilots"/arm/f"seed_{seed}"/"completed.json") for seed in PILOT_SEEDS]
    selection=read(OUT/"pilot_config_selection.json")
    formal={}; all_gate_pairs=[]
    for seed in FORMAL_SEEDS:
        run=OUT/"formal"/f"seed_{seed}"
        history=read(run/"training_history.json")
        completion=read(run/"completed.json")
        gates=passing_pair(history)
        all_gate_pairs.extend((seed,*pair) for pair in gates)
        log=summarize_training_log(run/"progress.csv")
        seconds=sum(float(r.get("seconds",0.)) for r in history)
        formal[str(seed)]=dict(completion=completion,
            actual_steps=sum(int(r.get("rollout",{}).get("raw_action_count",0)) for r in history),
            completed_global_step=completion["actual_ppo_steps"],
            screen_results=[dict(step=r["step"],stage=r["stage_at_checkpoint"],summary=r["screen_dev"],
                retention=r.get("retention_screen",{}),promotion_gate=r.get("promotion_gate"))
                for r in history if r.get("screen_dev")],
            stable_consecutive_gates=[dict(stage=x[0],second_gate_step=x[1],
                first_gate_score=x[2],second_gate_score=x[3]) for x in gates],
            training_seconds_blocks=seconds,global_steps_per_training_second=65536/max(seconds,1e-9),
            ppo_log=log,history_path=str(run/"training_history.json"))
    extension=None
    extension_path=OUT/"extensions"/"seed_919201_to_131072"
    if (extension_path/"completed.json").exists():
        ex=read(extension_path/"completed.json")
        exhist=read(extension_path/"training_history.json")
        extension=dict(seed=ex["seed"],branch=str(extension_path),completion=ex,
            screens=[dict(step=r["step"],stage=r["stage_at_checkpoint"],summary=r["screen_dev"],
                retention=r.get("retention_screen",{}),promotion_gate=r.get("promotion_gate"))
                for r in exhist if r.get("screen_dev")],
            cumulative_worker_stage_steps=exhist[-1].get("cumulative_worker_stage_steps",[]),
            ppo_log=summarize_training_log(extension_path/"progress.csv"))

    if not all_gate_pairs:
        raise RuntimeError("No course passed two consecutive independent confirmation gates")
    # Highest passed level first; then choose the better of the adjacent passed checkpoints.
    passing_candidates=[]
    for item in all_gate_pairs:
        run_seed,course,second_step,first_score,second_score,first_row,second_row=item
        passing_candidates.extend(((run_seed,course,first_row["step"],first_score,first_row),
                                   (run_seed,course,second_step,second_score,second_row)))
    highest_passed=max(item[1] for item in passing_candidates)
    best_candidates=[x for x in passing_candidates if x[1]==highest_passed]
    seed,stage,selected_step,selected_score,selected_row=max(best_candidates,key=lambda item:item[3])
    best_checkpoint=OUT/"formal"/f"seed_{seed}"/f"step_{selected_step:07d}"
    best_target=OUT/"best_model"
    if best_target.exists():
        if (sha(best_target/"model.zip")!=sha(best_checkpoint/"model.zip")
                or sha(best_target/"vecnormalize.pkl")!=sha(best_checkpoint/"vecnormalize.pkl")):
            raise FileExistsError(f"Existing best model does not match the selected pair: {best_target}")
    else:
        shutil.copytree(best_checkpoint,best_target)
    best_gate=selected_row["promotion_gate"]
    best_model_packet=dict(source_checkpoint=str(best_checkpoint),selected_course=int(stage),seed=int(seed),
        selection=best_gate["selection"],confirmation=best_gate["confirmation"],
        checkpoint_step=int(selected_step),selection_rule="highest stably passed course, then capture/collision/timeout",
        model_sha256=sha(best_target/"model.zip"),vecnormalize_sha256=sha(best_target/"vecnormalize.pkl"),
        paired_files=["model.zip includes actor/critic/Adam", "vecnormalize.pkl"])
    save_path=OUT/"BEST_MODEL.json"
    save_path.write_text(json.dumps(best_model_packet,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")

    # Repackage per-seed progression with explicit end-of-budget and forgetting status.
    progress=read(OUT/"CURRICULUM_PROGRESS.json")
    for seed in FORMAL_SEEDS:
        sid=str(seed); seed_info=progress["formal_seeds"].setdefault(sid,{})
        completion=formal[sid]["completion"]
        passed=set(map(int,completion["passed_stages"]))
        for stage_id,stage_info in progress["stages"].items():
            st=int(stage_id); per=stage_info.setdefault("per_seed",{})
            if st in passed: per[sid]="PASSED"
            elif st==completion["highest_course"]: per[sid]="NOT_PASSED_AT_65536"
            elif st>completion["highest_course"]: per[sid]="NOT_REACHED"
            else: per[sid]="REGRESSED_OR_UNVERIFIED"
    if extension:
        sid=str(extension["seed"]); ret=extension["screens"][-1].get("retention",{}).get("0",{}) if extension["screens"] else {}
        progress["extensions"][sid]["level0_retention_at_final"] = ret
        progress["extensions"][sid]["current_stage_status"] = "NOT_PASSED; LEVEL0_RETENTION_GATE_FAILED"
        progress["stages"]["0"]["per_seed"][sid]="PASSED_AT_57344; RETENTION_GATE_FAILED_BY_131072"
        progress["stages"]["1"]["per_seed"][sid]="NOT_PASSED_AT_131072"
    for stage_id,stage_info in progress["stages"].items():
        statuses=list(stage_info.get("per_seed",{}).values())
        passed_count=sum(s.startswith("PASSED") for s in statuses)
        stage_info["status"]=(f"PASSED_BY_{passed_count}_OF_{len(FORMAL_SEEDS)}_SEEDS" if passed_count
            else "NOT_REACHED" if statuses and all(s=="NOT_REACHED" for s in statuses)
            else "NOT_PASSED" if statuses and all("NOT_PASSED" in s or "NOT_REACHED" in s for s in statuses)
            else "IN_PROGRESS_OR_UNSTABLE")
    (OUT/"CURRICULUM_PROGRESS.json").write_text(json.dumps(progress,indent=2,ensure_ascii=False),encoding="utf-8")

    pilot_summary=selection["scores"]
    formal_total=sum(v["completed_global_step"] for v in formal.values())
    extension_additional=extension["completion"]["actual_additional_steps"] if extension else 0
    pilot_steps=4*8192
    total_interactions=pilot_steps+formal_total+extension_additional
    # Per-step speed relation in the confirmed Level-0 evaluation for the selected checkpoint.
    speed=stage_speed_summary(best_checkpoint)
    training_times=[v["training_seconds_blocks"] for v in formal.values()]
    speed_plot=plot_curves(FORMAL_SEEDS,extension)
    algorithm_code=sorted((ROOT/"algorithm_v19").glob("*.py"))
    config_files=[OUT/"PPO_HYPERPARAMETERS.yaml",OUT/"EXPERIMENT_LOCK.json",
                  ROOT/"configs"/"ppo.json",ROOT/"configs"/"environment_config.yaml"]
    manifest=dict(hardware_lock_sha256=result_lock_sha(),
        code={p.relative_to(ROOT).as_posix():sha(p) for p in algorithm_code},
        configs={p.relative_to(ROOT).as_posix():sha(p) for p in config_files},
        best_model={"model.zip":sha(best_target/"model.zip"),"vecnormalize.pkl":sha(best_target/"vecnormalize.pkl")},
        holdout_used=False)
    (OUT/"RESULTS_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    files={p.relative_to(OUT).as_posix():sha(p) for p in
        (OUT/"EXPERIMENT_LOCK.json",OUT/"PPO_HYPERPARAMETERS.yaml",OUT/"RESULTS_MANIFEST.json",
         best_target/"model.zip",best_target/"vecnormalize.pkl")}
    result=dict(version="algorithm_v19",hardware_lock_sha256=read(OUT/"EXPERIMENT_LOCK.json")["hardware_lock_sha256"],
        holdout_used=False,device="CPU",n_envs=4,formal_config=selection["selected_params"],
        pilot=dict(steps_per_seed=8192,seeds=list(PILOT_SEEDS),results=pilot_summary,
                   selected_arm=selection["selected_arm"],claims_candidate_superiority=False),
        formal=dict(seed_results=formal,total_global_steps=formal_total,
                    global_steps_per_seed={str(s):formal[str(s)]["completed_global_step"] for s in FORMAL_SEEDS}),
        extension=extension,budget=dict(pilot_interactions=pilot_steps,formal_interactions=formal_total,
            extension_additional_interactions=extension_additional,total_actual_ppo_interactions=total_interactions),
        best_model=best_model_packet,confirmed_capture_window_motion=speed,
        formal_train_steps_per_second=dict(mean=float(np.mean([v["global_steps_per_training_second"] for v in formal.values()])),
            per_seed={str(s):formal[str(s)]["global_steps_per_training_second"] for s in FORMAL_SEEDS}),
        plot_files=speed_plot,hashes=files)
    (OUT/"ALGORITHM_V19_RESULTS.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")

    def fmt(v): return f"{100*v:.1f}%"
    lines=["# v1.9 Standard PPO training stability report","",
      f"Hardware lock: `{result['hardware_lock_sha256']}`. The lock, hardware source hashes, 40D observation, 2D action, 20 Hz control, original reward/capture/collision rules remained unchanged. Final holdout used: **No**.","",
      "## PPO configuration pilot","",
      "Both arms used the same Level 0 task, two matched training seeds, 4 CPU workers, Tanh `[128,128]` actor/critic, `log_std_init=0` (initial action std 1.0), real sensor observations, and 8,192 PPO interactions per seed. This short comparison changed the PPO parameter bundle as a whole; it is exploratory and does not attribute outcomes to one parameter.","",
      "| Arm | Mean capture | Mean collision | Mean timeout | Mean stopped fraction |",
      "|---|---:|---:|---:|---:|"]
    for arm in ("original","candidate"):
        s=pilot_summary[arm]
        lines.append(f"| {arm} | {fmt(s['mean_capture'])} | {fmt(s['mean_collision'])} | {fmt(s['mean_timeout'])} | {fmt(s['mean_stopped'])} |")
    lines += ["",f"Selected **{selection['selected_arm']}** for formal runs by the predeclared capture, collision, timeout, stopped-fraction rule. The requested candidate was not selected; its short-run results were not superior. This choice is provisional and is not a hyperparameter ablation.","",
      "## From-random formal PPO","",
      "| Seed | PPO interactions | Course passed | Final course screen |","|---:|---:|---|---|"]
    for s in FORMAL_SEEDS:
        item=formal[str(s)]; c=item["completion"]
        screens=item["screen_results"]
        last=screens[-1] if screens else None
        summary=last["summary"] if last else {}
        passed=",".join(map(str,c["passed_stages"])) or "none"
        lines.append(f"| {s} | {c['actual_ppo_steps']:,} | {passed} | "
                     f"L{last['stage'] if last else '?'}: {summary.get('captures','?')}/{summary.get('episodes','?')} capture, "
                     f"{summary.get('collisions','?')}/{summary.get('episodes','?')} collision, "
                     f"{summary.get('timeouts','?')}/{summary.get('episodes','?')} timeout |")
    lines += ["",f"Formal from-random PPO interactions: **{formal_total:,}** (three seeds, 65,536 each). Configuration pilots added 32,768 interactions. The promising seed 919201 was continued from its paired 65,536-step checkpoint to 131,072 global steps in a separate branch (+{extension_additional:,} interactions). Total actual PPO environment interactions this phase: **{total_interactions:,}**.","",
      "Seed 919201 passed Level 0 after two consecutive full gates at global steps 49,152 and 57,344. At the second gate the independent 64-episode selection/confirmation capture rates were "
      f"{fmt(best_gate['selection']['capture_rate'])} and {fmt(best_gate['confirmation']['capture_rate'])}; collisions were "
      f"{fmt(best_gate['selection']['collision_rate'])} and {fmt(best_gate['confirmation']['collision_rate'])}. Seeds 919301 and 919401 did not satisfy consecutive gates at their initial budgets. The short 16-episode screen of seed 919301 at 8,192 steps passed once, then the 16,384-step screen fell to 1/16 capture and 15/16 collisions; later scores recovered but did not meet a stable gate.","",
      "## Progressive curriculum and forgetting","",
      "Only seed 919201 promoted to Level 1. Its first 16-episode Level 1 screen after 8,192 additional transitions was 9/16 capture, 4/16 collision, and 3/16 timeout. Level 1 remains a stationary target at medium/far range; blue speed is unchanged. The separate continuation was trained to global step 131,072 while retaining 80/20 current/passed lesson mixing. Level 1 screens varied from 12/16 to 16/16, but the retained Level 0 screen never again met its capture/collision gate (final retention result is included in `CURRICULUM_PROGRESS.json`), so no further promotion occurred. This is evidence of catastrophic forgetting / course interference, not a passed Level 1.","",
      "No seed reached randomized visibility, dynamic target, or obstacle levels. That is the correct gate outcome; no complexity was added to compensate.","",
      "## PPO stability and approach speed","",
      f"Across the formal run logs, the average sampled PPO throughput was {result['formal_train_steps_per_second']['mean']:.1f} global transitions/s using 4 CPU environments. Per-seed KL, clip fraction, entropy, explained variance, learning rate, standard deviation and rollout FPS are in `ALGORITHM_V19_RESULTS.json` and each run's `progress.csv`. Raw action clipping and per-worker course sample counts are in each `training_history.json`.","",
      "At the selected Level 0 checkpoint, the 128 selected/confirmation traces show mean actual speed in the 0.34-0.50 m band of "
      f"{np.mean([x['speed_by_distance']['0.34_0.50'] for x in speed]):.3f} m/s and mean speed inside the 0.20-0.34 m capture window of "
      f"{np.mean([x['capture_window']['mean_actual_speed_mps'] for x in speed]):.3f} m/s; mean radial closing in that window was "
      f"{np.mean([x['capture_window']['mean_radial_closing_mps'] for x in speed]):.3f} m/s. This is modest speed reduction and safe-enough closure on the passing static task, not evidence of robust dynamic-target braking. The extended Level 1 branch also showed high closure speed and retention loss; do not describe it as successful safe approach.","",
      "No Safety Shield was used. No BC/DAgger weight, teacher action, artificial pursuit rule, or target truth was used in PPO inference. Reward and hardware parameters were not changed.","",
      "## Best PPO checkpoint","",
      f"Selected stable Level 0 model: `{best_target}` (source `{best_checkpoint}`). It has the paired VecNormalize and complete PPO archive. Level 1 and full-scene performance remain unverified. The DAgger-BC Stage 1 model from v1.8 was not loaded or used.","",
      "Real-time command:","",
      "```powershell",
      f"& 'E:\\Anaconda\\envs\\rl_gpu\\python.exe' -m algorithm_v19.viewer --model '{best_target}' --level 0 --random --fps 60",
      "```","",
      "Training curves are available in `plots/seed_919201_training.png`, `plots/seed_919201_extension_training.png`, `plots/seed_919301_training.png`, and `plots/seed_919401_training.png`.","",
      "Current conclusion: PPO can learn the restricted near static capture task in one of three seeds, but training is seed-sensitive and curriculum transition presently forgets part of the prior course. **Do not advance the project to randomized visibility, dynamic chase, or obstacle training yet.** Retain the best confirmed Level 0 model and diagnose the Level 1 speed/reward/observation transition before changing algorithms.",""]
    (OUT/"TRAINING_STABILITY_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(dict(best_model=str(best_target),formal_interactions=formal_total,
        total_interactions=total_interactions,plots=speed_plot),indent=2,ensure_ascii=False))


if __name__=="__main__": main()
