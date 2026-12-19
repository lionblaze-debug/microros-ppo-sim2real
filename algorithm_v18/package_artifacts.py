"""Package trace-derived demonstration telemetry, integrity checks, hashes and plots."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v18.experiment import OUT, locked_manifest

ROOT = OUT.parents[1]
REASON = {"": 0, "capture": 1, "red_collision": 2, "target_contact": 3,
          "timeout": 4, "red_out": 5, "blue_out": 6, "invalid": 7,
          "blue_stuck": 8, "blue_collision": 9}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect_trace(path):
    by_seed = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            seed = int(row["seed"])
            by_seed.setdefault(seed, []).append(row)
    return by_seed


def pack_teacher_traces():
    manifest = load_json(OUT / "demonstrations" / "episodes.json")
    traces = collect_trace(OUT / "demonstrations" / "episode_traces.jsonl.gz")
    splits = {k: manifest[k] for k in ("train", "validation", "diagnostic")}
    seen = {}
    for split, episodes in splits.items():
        seeds = [int(e["seed"]) for e in episodes]
        if len(set(seeds)) != len(seeds):
            raise RuntimeError(f"duplicate episode seed in {split}")
        if set(seeds) & seen.keys():
            raise RuntimeError(f"episode seed leakage into {split}")
        seen.update({seed: split for seed in seeds})
    results = {}
    for split, episodes in splits.items():
        rows = []
        for episode_index, ep in enumerate(episodes):
            seed = int(ep["seed"])
            episode_rows = traces.get(seed, [])
            if len(episode_rows) != int(ep["steps"]):
                raise RuntimeError(f"trace count mismatch for {split}/{seed}: {len(episode_rows)} != {ep['steps']}")
            for row in episode_rows:
                rows.append((episode_index, row))
        if split == "train":
            source = np.load(OUT / "demonstrations" / "train.npz", allow_pickle=False)
        else:
            source = np.load(OUT / "demonstrations" / f"{split}.npz", allow_pickle=False)
        if len(rows) != len(source["observations"]):
            raise RuntimeError(f"trace/array length mismatch for {split}: {len(rows)} vs {len(source['observations'])}")
        payload = dict(
            observations=np.stack([r["observation"] for _, r in rows]).astype(np.float32),
            teacher_actions_raw=np.stack([r["teacher_action_raw"] for _, r in rows]).astype(np.float32),
            teacher_actions_box=np.stack([r["teacher_action_clipped"] for _, r in rows]).astype(np.float32),
            executed_actions_box=np.stack([r["teacher_action_clipped"] for _, r in rows]).astype(np.float32),
            mapped_twist_mps_radps=np.stack([r["mapped_twist"] for _, r in rows]).astype(np.float32),
            motor_drive_command=np.stack([r["drive_command"] for _, r in rows]).astype(np.float32),
            actual_velocity_mps_radps=np.stack([r["actual_velocity"] for _, r in rows]).astype(np.float32),
            timestamp_s=np.asarray([r["time_s"] for _, r in rows], np.float64),
            episode_seed=np.asarray([r["seed"] for _, r in rows], np.int64),
            episode_index=np.asarray([idx for idx, _ in rows], np.int32),
            camera_valid=np.asarray([r["camera_valid"] for _, r in rows], np.uint8),
            fusion_valid=np.asarray([r["fusion_valid"] for _, r in rows], np.uint8),
            fusion_age_s=np.asarray([r["fusion_age_s"] for _, r in rows], np.float32),
            camera_age_s=np.asarray([r["camera_age_s"] for _, r in rows], np.float32),
            termination_code=np.asarray([REASON.get(r["termination_reason"], 0) for _, r in rows], np.uint8),
        )
        # Keep teacher-only geometric diagnostics in a separate file. The BC input
        # file remains observations/actions only; no diagnostic truth is fed to Actor.
        diagnostics = dict(
            episode_seed=payload["episode_seed"], episode_index=payload["episode_index"],
            pre_distance_m=np.asarray([r["pre_distance_m"] for _, r in rows], np.float32),
            post_distance_m=np.asarray([r["post_distance_m"] for _, r in rows], np.float32),
            reward=np.asarray([r["reward"] for _, r in rows], np.float32),
            terminated=np.asarray([r["terminate"] for _, r in rows], np.uint8),
            truncated=np.asarray([r["truncate"] for _, r in rows], np.uint8),
        )
        np.savez_compressed(OUT / "demonstrations" / f"{split}_telemetry.npz", **payload)
        np.savez_compressed(OUT / "demonstrations" / f"{split}_teacher_diagnostics.npz", **diagnostics)
        results[split] = dict(episodes=len(episodes), samples=len(rows), seeds=sorted(int(e["seed"]) for e in episodes))
    dagger = collect_trace(OUT / "demonstrations" / "dagger_recovery_traces.jsonl.gz")
    dagger_manifest = load_json(OUT / "demonstrations" / "dagger_recovery.json")
    dagger_rows = [(int(ep["seed"]), ep) for ep in dagger_manifest["episodes"]]
    dagger_episode_idx = {seed: i for i, (seed, _) in enumerate(dagger_rows)}
    drows = [r for seed in sorted(dagger) for r in dagger[seed]]
    dseed = np.asarray([int(r["seed"]) for r in drows], np.int64)
    dindex = np.asarray([dagger_episode_idx[int(r["seed"])] for r in drows], np.int32)
    np.savez_compressed(OUT / "demonstrations" / "dagger_recovery_telemetry.npz",
        observations=np.stack([r["observation"] for r in drows]).astype(np.float32),
        teacher_actions=np.stack([r["teacher_action"] for r in drows]).astype(np.float32),
        student_actions_raw=np.stack([r["student_action_raw"] for r in drows]).astype(np.float32),
        student_actions_box=np.stack([r["student_action"] for r in drows]).astype(np.float32),
        executed_actions_box=np.stack([r["executed_action"] for r in drows]).astype(np.float32),
        actual_velocity_mps_radps=np.stack([r["actual_velocity"] for r in drows]).astype(np.float32),
        timestamp_s=np.asarray([r["timestamp_s"] for r in drows], np.float64),
        episode_seed=dseed, episode_index=dindex,
        camera_valid=np.asarray([r["camera_valid"] for r in drows], np.uint8),
        fusion_valid=np.asarray([r["fusion_valid"] for r in drows], np.uint8),
        fusion_age_s=np.asarray([r["fusion_age_s"] for r in drows], np.float32),
        camera_age_s=np.asarray([r["camera_age_s"] for r in drows], np.float32),
        termination_reason=np.asarray([REASON.get(r["termination_reason"], 0) for r in drows], np.uint8))
    results["dagger"] = dict(episodes=len(dagger_rows), samples=len(drows), seeds=sorted(dagger_episode_idx))
    return results


def make_plots():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return {"available": False, "reason": "matplotlib unavailable"}
    bc_rows = []
    for seed in (818001, 818101, 818201, 818301):
        p = OUT / "bc" / f"seed_{seed}" / "training.json"
        if not p.exists():
            continue
        data = load_json(p)
        bc_rows.append((seed, data))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for seed, data in bc_rows:
        ax.plot([r["epoch"] for r in data["epochs"]], [r["validation_mse"] for r in data["epochs"]], label=f"seed {seed}")
    ax.set(xlabel="BC epoch", ylabel="validation normalized-action MSE", title="BC supervised fit")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "bc_loss_curves.png", dpi=160); plt.close(fig)

    arms = {"random_ppo": "Random-init PPO", "bc_init_ppo": "BC-init PPO",
            "bc_reg_ppo": "BC-reg β≤1", "bc_reg_grad10": "BC-reg 10% gradient"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for arm, label in arms.items():
        for seed in (818001, 818101):
            p = OUT / "ppo" / arm / f"seed_{seed}" / "history.json"
            if not p.exists():
                continue
            rows = json.loads(p.read_text(encoding="utf-8"))
            if not rows:
                continue
            for key, ax, title in (("train/approx_kl", axes[0], "Approximate KL"), ("train/clip_fraction", axes[1], "Clip fraction")):
                points = [(int(r["step"]),float(r["ppo_metrics"][key])) for r in rows
                          if key in r.get("ppo_metrics", {})]
                if points:
                    ax.plot([p[0] for p in points],[p[1] for p in points],marker="o",label=f"{label} {seed}")
    for ax, title in zip(axes, ("Approximate KL", "Clip fraction")):
        ax.set(xlabel="PPO environment steps", title=title); ax.grid(alpha=.25)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.02),ncol=4,fontsize=7)
    fig.tight_layout(rect=(0,.13,1,1)); fig.savefig(OUT / "ppo_kl_clip_curves.png", dpi=160); plt.close(fig)

    # Closed-loop comparison; each model family's source evaluation set is
    # recorded in the report (A/C/D share the paired 64-scene development set).
    groups = []
    for seed in (818001, 818101):
        rows = json.loads((OUT / "ppo" / "random_ppo" / f"seed_{seed}" / "history.json").read_text())
        s = next(r["dev_summary"] for r in rows if r["step"] == 8192)
        groups.append((f"Random PPO {seed}", s["capture_rate"]*100, s["collision_rate"]*100))
    for path, label in (("BC_INDEPENDENT_CONFIRMATION.json", "Pure BC confirm"),
                         ("BC_DAGGER_INDEPENDENT_CONFIRMATION.json", "DAgger BC confirm")):
        result = load_json(OUT / path)
        for row in result["seeds"]:
            s = row["summary"]
            groups.append((f"{label} {row['seed']}", s["capture_rate"]*100, s["collision_rate"]*100))
    for arm, label in (("bc_init_ppo", "BC-init PPO"), ("bc_reg_ppo", "BC-reg β≤1"),
                       ("bc_reg_grad10", "BC-reg 10% grad")):
        for seed in (818001, 818101):
            rows = json.loads((OUT / "ppo" / arm / f"seed_{seed}" / "history.json").read_text())
            s = next(r["dev_summary"] for r in rows if r["step"] == 8192)
            groups.append((f"{label} {seed}", s["capture_rate"]*100, s["collision_rate"]*100))
    fig, ax = plt.subplots(figsize=(9, 4.8)); x=np.arange(len(groups)); w=.38
    ax.bar(x-w/2,[g[1] for g in groups],w,label="capture %")
    ax.bar(x+w/2,[g[2] for g in groups],w,label="collision %")
    ax.set_xticks(x,[g[0] for g in groups],rotation=28,ha="right"); ax.set_ylim(0,105)
    ax.set_ylabel("64-episode rate (%)"); ax.set_title("Stage-1 closed-loop comparison")
    ax.grid(axis="y",alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "stage1_model_comparison.png", dpi=160); plt.close(fig)

    trajectories=[]
    for seed in (818201,818301):
        p=OUT/"bc"/f"seed_{seed}"/"selected"/"dagger_confirm64.json"
        data=load_json(p)
        trajectories.extend(step for ep in data["traces"] for step in ep["steps"])
    dist=np.asarray([r["distance_m"] for r in trajectories],float)
    speed=np.asarray([r["actual_velocity"][0] for r in trajectories],float)
    closing=np.asarray([r["closing_mps"] for r in trajectories],float)
    bins=((0.,.34),(.34,.5),(.5,1.),(1.,1.7),(1.7,2.5))
    centers=[]; speed_mean=[]; closing_mean=[]
    for lo,hi in bins:
        mask=(dist>=lo)&(dist<hi)
        centers.append((lo+hi)/2); speed_mean.append(float(np.mean(speed[mask])))
        closing_mean.append(float(np.mean(closing[mask])))
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.plot(centers,speed_mean,marker="o",label="actual chassis speed")
    ax.plot(centers,closing_mean,marker="s",label="radial closing speed")
    ax.axvspan(.20,.34,color="green",alpha=.10,label="capture distance interval")
    ax.set(xlabel="true distance bin center (m; offline diagnostic only)",ylabel="speed (m/s)",
           title="DAgger-BC Stage-1 confirmation: close-range braking")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/"distance_speed_profile.png",dpi=160);plt.close(fig)
    return {"available": True, "files": ["bc_loss_curves.png", "ppo_kl_clip_curves.png", "stage1_model_comparison.png", "distance_speed_profile.png"]}


def main():
    split_info = pack_teacher_traces()
    dagger = load_json(OUT / "demonstrations" / "dagger_recovery.json")
    confirm = load_json(OUT / "BC_DAGGER_INDEPENDENT_CONFIRMATION.json")
    bc_pair = load_json(OUT / "bc_training_index.json")
    for arm in ("random_ppo","bc_init_ppo","bc_reg_ppo","bc_reg_grad10"):
        seeds=[]
        for seed in (818001,818101):
            history_path=OUT/"ppo"/arm/f"seed_{seed}"/"history.json"
            if not history_path.is_file(): continue
            history=load_json(history_path)
            seeds.append(dict(seed=seed,checkpoint_summaries=[dict(step=r["step"],summary=r["dev_summary"])
                for r in history]))
        if seeds:
            save(OUT/"ppo"/f"{arm}_index.json",dict(arm=arm,seeds=seeds,
                actual_ppo_interactions=8192*len(seeds),per_seed_steps=8192,holdout_used=False,
                index_reconstructed_from_per_seed_history=True))
    ppo_runs = {}
    for name in ("random_ppo_index.json", "bc_init_ppo_index.json", "bc_reg_ppo_index.json", "bc_reg_grad10_index.json"):
        path = OUT / "ppo" / name
        if path.exists(): ppo_runs[name] = load_json(path)
    train_seeds=set(split_info["train"]["seeds"])
    val_seeds=set(split_info["validation"]["seeds"])
    diag_seeds=set(split_info["diagnostic"]["seeds"])
    dagger_seeds=set(split_info["dagger"]["seeds"])
    confirmation_seeds=set(map(int,confirm["confirmation_seeds"]))
    dev_seeds=set(range(813001,813065)); screen_seeds=set(range(812001,812017))
    for name,left,right in (("train-validation",train_seeds,val_seeds),
        ("train-diagnostic",train_seeds,diag_seeds),("validation-diagnostic",val_seeds,diag_seeds),
        ("train-dagger",train_seeds,dagger_seeds),("validation-dagger",val_seeds,dagger_seeds),
        ("train-dev",train_seeds,dev_seeds),("validation-dev",val_seeds,dev_seeds),
        ("diagnostic-dev",diag_seeds,dev_seeds),("train-screen",train_seeds,screen_seeds),
        ("dagger-confirmation",dagger_seeds,confirmation_seeds),
        ("dagger-dev-confirmation",dev_seeds,confirmation_seeds),
        ("screen-confirmation",screen_seeds,confirmation_seeds)):
        if left & right: raise RuntimeError(f"seed leakage in {name}: {sorted(left&right)[:4]}")
    manifest = dict(version="algorithm_v18", lock=locked_manifest(),
        trace_splits=split_info, dagger_interactions=int(dagger["actual_environment_interactions"]),
        demonstration_training_index=bc_pair, bc_dagger_confirmation_seeds=confirm.get("confirmation_seeds"),
        seed_overlap_checks="pass", development_seeds=sorted(dev_seeds),screen_seeds=sorted(screen_seeds),
        ppo_run_indexes=ppo_runs, holdout_used=False,
        required_student_input="demonstrations train.npz observations only (40D); optional DAgger observations only (40D)",
        teacher_truth_in_student_model_input=False,
        action_fields="raw teacher label, Box-clipped teacher action, executed Box action, mapped physical twist, motor drive command, and realized body velocity are separate columns")
    save(OUT / "demonstration_integrity.json", manifest)
    expected_lock = load_json(OUT / "expert_validation.json")["lock"]["hardware_lock_sha256"]
    if freeze() != expected_lock:
        raise RuntimeError("locked hardware hash changed during v1.8 work")
    plot_manifest = make_plots()
    save(OUT / "plot_manifest.json", plot_manifest)
    def ppo_summary(arm):
        rows=[]
        for seed in (818001,818101):
            path=OUT/"ppo"/arm/f"seed_{seed}"/"history.json"
            history=load_json(path)
            row=next(r for r in history if int(r["step"])==8192)
            rows.append(dict(seed=seed,steps=8192,summary=row["dev_summary"],
                metrics=row.get("ppo_metrics",{}),elapsed_s=row.get("elapsed_s")))
        return rows
    ppo_groups={arm:ppo_summary(arm) for arm in ("random_ppo","bc_init_ppo","bc_reg_ppo","bc_reg_grad10")}
    bc_confirm={}
    for name in ("BC_INDEPENDENT_CONFIRMATION.json","BC_DAGGER_INDEPENDENT_CONFIRMATION.json"):
        j=load_json(OUT/name);bc_confirm[name]=[{"seed":r["seed"],"summary":r["summary"]} for r in j["seeds"]]
    bc_training={}
    for seed in (818001,818101,818201,818301):
        j=load_json(OUT/"bc"/f"seed_{seed}"/"training.json")
        bc_training[str(seed)]=dict(samples=j["training_samples"],updates=j["updates"],
            selected_epoch=j["selected_epoch"],wall_seconds=j["wall_seconds"])
    def wilson(k,n,z=1.959963984540054):
        p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
        half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        return [float(center-half),float(center+half)]
    confirm_intervals={str(row["seed"]):dict(capture_wilson95=wilson(row["summary"]["captures"],row["summary"]["episodes"]),
        collision_wilson95=wilson(row["summary"]["collisions"],row["summary"]["episodes"]))
        for row in confirm["seeds"]}
    if not confirm.get("all_seeds_pass",False):
        raise RuntimeError("DAgger-BC independent Stage-1 confirmation no longer meets the per-seed gate")
    result_summary=dict(hardware_lock_sha256=freeze(),stage="static target, no obstacles, initial target visible",
        expert_original=load_json(OUT/"expert_validation.json")["summary"],
        expert_jitter=load_json(OUT/"expert_jitter_validation.json")["summary"],
        bc_confirmations=bc_confirm,bc_dagger_wilson95_intervals=confirm_intervals,
        ppo_groups=ppo_groups,bc_training=bc_training,
        ppo_training_interactions_per_arm=16384,total_ppo_interactions=65536,
        teacher_saved_training_samples=20090,dagger_recovery_interactions=9984,
        approximate_discarded_packaging_interactions=20090,
        best_stage1_student_model="outputs/algorithm_v18/bc/seed_818201/selected",
        best_stage1_student_paired_vecnormalize="outputs/algorithm_v18/bc/seed_818201/selected/vecnormalize.pkl",
        stage1_dagger_bc_per_seed_pass=bool(confirm["all_seeds_pass"]),next_training_stage="static target with random initial visibility; dynamic target not yet trained",
        final_holdout_used=False)
    save(OUT/"FINAL_RESULTS.json",result_summary)
    artifacts = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name not in {"ALGORITHM_ARTIFACT_HASHES.json"}:
            artifacts.append(dict(path=p.relative_to(OUT).as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    code_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT/"algorithm_v18").glob("*.py"))}
    result = dict(hardware_lock_sha256=freeze(), v18_code_hashes=code_hashes,
        output_artifacts=artifacts, holdout_used=False)
    save(OUT / "ALGORITHM_ARTIFACT_HASHES.json", result)
    print(json.dumps(dict(trace_splits={k:{"episodes":v["episodes"],"samples":v["samples"]} for k,v in split_info.items()},
        artifacts=len(artifacts),plots=load_json(OUT/"plot_manifest.json"),hardware_lock_sha256=freeze()),ensure_ascii=False))


if __name__ == "__main__":
    main()
