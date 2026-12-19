"""Aggregate v2.2 training evidence, development plots, hashes and human-readable reports."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithm_v19.env import STAGES
from algorithm_v22.train_sacurr import OUT, RUN, EXPECTED_HARDWARE_SHA, sha, write_json


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "algorithm_v21" / "branches" / "C_25_75_1x3" / "step_0081920"


def wilson(successes, n, z=1.959963984540054):
    if not n:
        return [None, None]
    p = successes / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0.0, center-half), min(1.0, center+half)]


def load_evidence():
    history_path = RUN / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    checkpoints = []
    for folder in sorted((RUN / "checkpoints").glob("step_*")):
        meta_path, summary_path = folder / "metadata.json", folder / "screen_summary.json"
        if not (folder / "model.zip").is_file() or not (folder / "vecnormalize.pkl").is_file():
            continue
        if not meta_path.is_file() or not summary_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        screens = json.loads(summary_path.read_text(encoding="utf-8"))
        if meta.get("hardware_lock_sha256") != EXPECTED_HARDWARE_SHA:
            raise RuntimeError(f"Hardware lock mismatch in {folder}")
        checkpoints.append(dict(path=folder, step=int(meta["global_step"]), meta=meta, screens=screens))
    return history, checkpoints


def metric_rows(checkpoints):
    rows = []
    for cp in checkpoints:
        for key, summary in cp["screens"].items():
            n = int(summary["episodes"])
            rows.append(dict(global_step=cp["step"], stage=int(key), episodes=n,
                captures=int(summary["captures"]), collisions=int(summary["collisions"]),
                timeouts=int(summary["timeouts"]), capture_rate=float(summary["capture_rate"]),
                collision_rate=float(summary["collision_rate"]), timeout_rate=float(summary["timeout_rate"]),
                capture_wilson95=wilson(int(summary["captures"]), n),
                collision_wilson95=wilson(int(summary["collisions"]), n),
                fusion_valid_fraction=float(summary["fusion_valid_fraction"]),
                camera_valid_fraction=float(summary["camera_valid_fraction"]),
                mean_actual_speed_mps=summary["mean_actual_speed_mps"],
                mean_radial_closing_mps=summary["mean_radial_closing_mps"],
                stopped_fraction=summary["stopped_fraction"],
                action_clip_fraction=summary["action_clip_fraction"]))
    return rows


def build_progress(history):
    stage_steps, worker_episode_stats, profiles, profile_step_counts = {}, [], {}, {}
    actual_total = 0
    adaptation = []
    for row in history:
        rollout = row.get("rollout") or {}
        for stage, amount in rollout.get("aggregate_stage_environment_steps", {}).items():
            stage_steps[stage] = stage_steps.get(stage, 0) + int(amount)
        if row.get("checkpoint_recovery"):
            for stage, fraction in row.get("actual_stage_step_fractions", {}).items():
                stage_steps[stage] = stage_steps.get(stage, 0) + round(4096 * fraction)
        actual_total = max(actual_total, int(row.get("run_interactions", 0)))
        for worker, packet in enumerate(rollout.get("worker_episode_outcomes", [])):
            fixed = row.get("worker_stages_before_block", [])
            stage = str(fixed[worker]) if worker < len(fixed) else "unassigned"
            target = next((r for r in worker_episode_stats if r["worker"] == worker and r["stage_at_block_start"] == stage), None)
            if target is None:
                target = dict(worker=worker, stage_at_block_start=stage, episodes=0,
                              capture=0, target_contact=0, other_collision=0, timeout=0, other=0)
                worker_episode_stats.append(target)
            for k, value in packet.items():
                target[k] = target.get(k, 0) + int(value)
                target["episodes"] += int(value)
        per_worker_profiles = rollout.get("worker_hard_profile_episode_counts", [])
        for worker, packet in enumerate(per_worker_profiles):
            for profile, count in packet.items():
                entry = profiles.setdefault(profile, dict(worker_counts={}, satisfied=0, unsatisfied=0))
                entry["worker_counts"][str(worker)] = entry["worker_counts"].get(str(worker), 0) + int(count)
        satisfaction = rollout.get("worker_hard_profile_satisfaction_counts", [])
        for worker, packet in enumerate(satisfaction):
            for label, count in packet.items():
                profile, result = label.rsplit(":", 1)
                entry = profiles.setdefault(profile, dict(worker_counts={}, satisfied=0, unsatisfied=0))
                entry["satisfied" if result == "True" else "unsatisfied"] += int(count)
        profile_step_rows = rollout.get("worker_hard_profile_environment_steps", [])
        for worker, packet in enumerate(profile_step_rows):
            for profile_key, count in packet.items():
                entry = profile_step_counts.setdefault(profile_key, dict(worker_counts={}, total_steps=0))
                entry["worker_counts"][str(worker)] = entry["worker_counts"].get(str(worker), 0) + int(count)
                entry["total_steps"] += int(count)
        if row.get("adaptive_update"):
            adaptation.append(dict(global_step=row.get("global_step"), **row["adaptive_update"]))
    return dict(total_primary_run_interactions=actual_total,
        actual_stage_environment_steps=stage_steps,
        actual_stage_step_fractions={k: v / max(1, sum(stage_steps.values())) for k, v in stage_steps.items()},
        stages={str(k): dict(STAGES[k]) for k in range(8)}, worker_episode_outcomes=worker_episode_stats,
        hard_profile_counts=profiles, hard_profile_environment_steps=profile_step_counts,
        profile_step_audit_transitions=sum(x["total_steps"] for x in profile_step_counts.values()),
        profile_step_audit_unavailable=max(0, actual_total - sum(x["total_steps"] for x in profile_step_counts.values())),
        adaptive_updates=adaptation,
        quick_screens_are_development_only=True, final_holdout_used=False)


def build_plots(history, rows, progress):
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    stage_rows = [r for r in rows if r["stage"] in (0, 1, 2, 3, 4, 5, 6, 7)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    for stage in sorted(set(r["stage"] for r in stage_rows)):
        pts = [r for r in stage_rows if r["stage"] == stage]
        ax.plot([p["global_step"] for p in pts], [p["capture_rate"] for p in pts], marker="o", label=f"L{stage}")
    ax.set(title="Development capture rate (16 episodes per selected stage)", xlabel="PPO global steps", ylabel="Capture rate")
    ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(ncol=4, fontsize=8)
    ax = axes[0, 1]
    for stage in sorted(set(r["stage"] for r in stage_rows)):
        pts = [r for r in stage_rows if r["stage"] == stage]
        ax.plot([p["global_step"] for p in pts], [p["collision_rate"] for p in pts], marker="o", label=f"L{stage}")
    ax.axhline(.05, color="red", linestyle="--", linewidth=1, label="5% target")
    ax.set(title="Development total collision rate", xlabel="PPO global steps", ylabel="Collision rate")
    ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(ncol=4, fontsize=8)
    ax = axes[1, 0]
    steps = [int(r.get("global_step", 0)) for r in history if r.get("rollout")]
    stage_ids = sorted({int(k) for r in history for k in (r.get("rollout") or {}).get("aggregate_stage_step_fractions", {})})
    bottom = [0.0] * len(steps)
    for stage in stage_ids:
        fractions = [(r.get("rollout") or {}).get("aggregate_stage_step_fractions", {}).get(str(stage), 0.) for r in history if r.get("rollout")]
        ax.bar(steps, fractions, bottom=bottom, width=3000, label=f"L{stage}")
        bottom = [a+b for a,b in zip(bottom,fractions)]
    ax.set(title="Observed course mix by environment steps", xlabel="PPO global steps", ylabel="Fraction per rollout block")
    ax.set_ylim(0, 1); ax.grid(axis="y", alpha=.3); ax.legend(ncol=4, fontsize=8)
    ax = axes[1, 1]
    ppo_steps, kl, clip = [], [], []
    for row in history:
        metrics = row.get("ppo_metrics", {})
        if "train/approx_kl" in metrics:
            ppo_steps.append(row["global_step"]); kl.append(metrics["train/approx_kl"]); clip.append(metrics.get("train/clip_fraction", 0.))
    if ppo_steps:
        ax.plot(ppo_steps, kl, marker=".", label="Approx KL")
        ax.plot(ppo_steps, clip, marker=".", label="Clip fraction")
    ax.set(title="PPO update diagnostics", xlabel="PPO global steps", ylabel="Metric")
    ax.grid(alpha=.3); ax.legend()
    fig.suptitle("SACurr-PPO development training — no holdout data")
    fig.savefig(plot_dir / "sacurr_training_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    pnames, values = [], []
    for profile, packet in sorted(progress["hard_profile_counts"].items()):
        pnames.append(profile); values.append(packet["satisfied"] + packet["unsatisfied"])
    ax.bar(pnames, values)
    ax.set(title="Targeted hard-case episode resampling", ylabel="Recorded episode resets")
    ax.grid(axis="y", alpha=.3)
    fig.savefig(plot_dir / "hard_case_sampling.png", dpi=160)
    plt.close(fig)


def build():
    if sha(OUT / "final_hardware_lock.json") != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("Copied hardware lock changed")
    history, checkpoints = load_evidence()
    rows = metric_rows(checkpoints)
    progress = build_progress(history)
    large_dev = {}
    for eval_path in sorted(OUT.glob("dev_eval_*_64_l0_l7.json")):
        packet = json.loads(eval_path.read_text(encoding="utf-8"))
        if packet.get("final_holdout_used") or packet.get("episodes_per_stage") != 64:
            continue
        for cp in checkpoints:
            if sha(cp["path"] / "model.zip") == packet.get("checkpoint_sha256"):
                large_dev[cp["step"]] = dict(file=str(eval_path), stages=packet.get("stages", {}),
                    model_sha256=packet.get("checkpoint_sha256"),
                    vecnormalize_sha256=packet.get("vecnormalize_sha256"))
                break
    write_json(OUT / "CURRICULUM_PROGRESS.json", progress)
    write_json(OUT / "DEVELOPMENT_EVALUATIONS.json", dict(rows=rows, final_holdout_used=False,
        note="16-episode development quick screens; not independent confirmation or final holdout"))
    write_json(OUT / "HARD_CASE_RESAMPLING.json", dict(profiles=progress["hard_profile_counts"],
        actual_environment_step_counts=progress["hard_profile_environment_steps"],
        recorded_profile_step_transitions=progress["profile_step_audit_transitions"],
        profile_step_audit_unavailable=progress["profile_step_audit_unavailable"],
        sampling_worker=3, target_step_fraction=.25,
        first_phase_clearance_note="Through global step 118784 the historical wall_turn/obstacle_approach filters used a combined nearest wall-or-obstacle clearance; after resumed checkpoint 118784 the filters use wall-only and obstacle-only clearances separately.",
        lost_audit_block=(json.loads((RUN / "recovery_events.json").read_text(encoding="utf-8"))[-1:] if (RUN / "recovery_events.json").exists() else [])))
    build_plots(history, rows, progress)
    candidates = [cp for cp in checkpoints if "7" in cp["screens"] and "0" in cp["screens"]]
    def key(cp):
        if cp["step"] in large_dev and "7" in large_dev[cp["step"]]["stages"]:
            stages = large_dev[cp["step"]]["stages"]
            s7, s0 = stages["7"], stages.get("0", {})
            return (s7["capture_rate"], -s7["collision_rate"], -s7["timeout_rate"],
                    s0.get("capture_rate", 0.), -s0.get("collision_rate", 1.),
                    -float(s0.get("stopped_fraction") or 0.))
        s7, s0 = cp["screens"]["7"], cp["screens"]["0"]
        return (s7["capture_rate"], -s7["collision_rate"], -s7["timeout_rate"],
                s0["capture_rate"], -s0["collision_rate"], -float(s0["stopped_fraction"] or 0.))
    large_candidates = [cp for cp in candidates if cp["step"] in large_dev
                        and "7" in large_dev[cp["step"]]["stages"]]
    selection_population = large_candidates or candidates
    best = max(selection_population, key=key) if selection_population else None
    best_packet = None
    if best:
        best_dest = OUT / f"best_model_step_{best['step']:08d}"
        if not best_dest.exists():
            shutil.copytree(best["path"], best_dest)
        best_packet = dict(path=str(best_dest), source_checkpoint=str(best["path"]), global_step=best["step"],
            selection_rule=(("development-only lexicographic across candidates with paired 64-episode L0/L7 development evaluations: "
                if large_candidates else "development-only lexicographic across 16-episode quick screens: ") +
                "highest L7 capture, then lower L7 collision/timeout, then L0 retention"),
            score=key(best), model_sha256=sha(best_dest / "model.zip"),
            vecnormalize_sha256=sha(best_dest / "vecnormalize.pkl"), final_holdout_used=False)
        write_json(OUT / "best_model.json", best_packet)
    write_json(OUT / "CHECKPOINT_EVALUATIONS.json", dict(checkpoints=[dict(step=cp["step"],
        path=str(cp["path"]), model_sha256=sha(cp["path"] / "model.zip"),
        vecnormalize_sha256=sha(cp["path"] / "vecnormalize.pkl"),
        screens={k:v for k,v in cp["screens"].items()}, large_development=large_dev.get(cp["step"])) for cp in checkpoints],
        selected_best=best_packet, rule_is_development_only=True, final_holdout_used=False))
    segments_path = RUN / "run_segments.json"
    segments = json.loads(segments_path.read_text(encoding="utf-8")) if segments_path.exists() else []
    recovery = json.loads((RUN / "recovery_events.json").read_text(encoding="utf-8")) if (RUN / "recovery_events.json").exists() else []
    if recovery and not any(s.get("segment_kind") == "recovered_checkpoint_block" for s in segments):
        segments.append(dict(segment=len(segments)+1, segment_kind="recovered_checkpoint_block",
            starting_global_step=114688, final_global_step=118784, additional_steps=4096,
            elapsed_s=None, audit_status="JSON serialization failed; model/optimizer/norm/RNG retained and resumed"))
    completed_path = RUN / "completed.json"
    if completed_path.exists():
        completed = json.loads(completed_path.read_text(encoding="utf-8"))
        if "additional_steps" in completed and not any(
                int(s.get("final_global_step", -1)) == int(completed.get("final_global_step", -2)) for s in segments):
            final_step = int(completed["final_global_step"])
            added = int(completed["additional_steps"])
            segments.append(dict(segment=len(segments)+1, segment_kind="resumed_continuation",
                starting_global_step=final_step-added, final_global_step=final_step,
                additional_steps=added, elapsed_s=completed.get("elapsed_s"),
                final_checkpoint=completed.get("final_checkpoint")))
    write_json(segments_path, segments)
    code_files = sorted((ROOT / "algorithm_v22").rglob("*.py"))
    lock = dict(version="algorithm_v22", hardware_lock_path=str(OUT / "final_hardware_lock.json"),
        hardware_lock_sha256=sha(OUT / "final_hardware_lock.json"), expected_hardware_sha256=EXPECTED_HARDWARE_SHA,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in code_files},
        source_checkpoint=dict(path=str(SOURCE), model_sha256=sha(SOURCE/"model.zip"),
            vecnormalize_sha256=sha(SOURCE/"vecnormalize.pkl"), optimizer_sha256=sha(SOURCE/"optimizer_state.pkl")),
        output_checkpoint_count=len(checkpoints), final_holdout_used=False)
    write_json(OUT / "experiment_lock.json", lock)
    make_reports(history, checkpoints, rows, progress, best_packet)
    return best_packet


def make_reports(history, checkpoints, rows, progress, best):
    n = progress["total_primary_run_interactions"]
    stage7 = [r for r in rows if r["stage"] == 7]
    stage0 = [r for r in rows if r["stage"] == 0]
    last7 = stage7[-1] if stage7 else None
    best7 = max(stage7, key=lambda r:(r["capture_rate"],-r["collision_rate"],-r["timeout_rate"])) if stage7 else None
    report = [
        "# SACurr-PPO v2.2 Training and Development Report", "",
        f"Primary branch: {SOURCE} -> {RUN}",
        f"Hardware lock SHA-256: `{EXPECTED_HARDWARE_SHA}` (verified).",
        f"Additional PPO transitions accounted from the v2.1 source: **{n:,}**; benchmark-only discarded updates: **8,192** (2- and 4-worker runs).",
        f"Latest PPO global timestep: **{max((c['step'] for c in checkpoints), default=81920):,}**.",
        "Only Standard Full-Action PPO was used. Actor inputs remained the real 40D sensor observation; action remained normalized `[v, omega]`; the original reward and task capture/collision rules were unchanged. No BC, DAgger, other RL, shield, teacher, privileged actor input, blue-car PPO, or robot movement was used.",
        "The current run resumes the v2.1 C diagnostic candidate, so it is a same-start continuation, not an independent random-initialization seed.",
        "", "## Course and current results", "",
        f"Observed cumulative environment-step mix: `{json.dumps(progress['actual_stage_step_fractions'], sort_keys=True)}`.",
        "The fixed-worker role moved to L0 history plus 75% L7 after the full-task 64-episode development failure analysis. Course changes occurred only at reset; every stage's exact worker-step counts are in `CURRICULUM_PROGRESS.json`.",
        "Quick screening used 16 development episodes per selected stage at evaluation checkpoints; it is not formal confirmation.",
        f"Latest L0 screen: `{json.dumps(stage0[-1] if stage0 else None, ensure_ascii=False)}`.",
        f"Latest L7 screen: `{json.dumps(last7, ensure_ascii=False)}`.",
        f"Best observed L7 development screen: `{json.dumps(best7, ensure_ascii=False)}`.",
        "", "## Model selection", "",
        f"Best checkpoint by development-only key: `{best['path'] if best else 'not available'}`.",
        "Selection orders L7 capture, then lower L7 collision/timeout and L0 retention. Paired 64-episode L0/L7 evaluations take precedence over 16-episode screens when available. This selected file is not a final deployment pass.",
        "", "## Limitations and next actions", "",
        "- The complete L7 development screens remain far below the requested 90% capture / 5% collision target; no final 200-episode holdout was opened.",
        "- Early hard-case logs through global step 118,784 used the nearest wall-or-obstacle clearance for both edge labels. This is explicitly marked; the resumed sampler separates wall-only and obstacle-only clearance.",
        "- A 4,096-transition block at global step 118,784 was trained and its model/optimizer/VecNormalize/RNG saved, but its audit JSON rejected `+Inf` from a no-obstacle clearance. The checkpoint was retained and resumed; exact stage-step shares are known from the fixed worker map, profile/outcome detail for that block is unavailable. No interactions were discarded.",
        "- The current checkpoint has not been independently confirmed across random-initialization seeds and is not cleared for real robot motion.",
        "- ROS deployment preparation is stopped by default. The official local ROS sources document `/cmd_vel`, `/scan`, `/odom_raw`, `/imu`, and the micro-ROS UDP agent port. They do not define a camera-to-40D observation producer; that adapter and real sensor/time calibration remain required.",
        "- `PENDING_REAL`: actual wheel speed limit, braking/response delay, camera extrinsics and recognition behavior, MS200k installed scan timing/height, MCU command watchdog, and supervised e-stop/low-speed validation.",
        "", "## Artifacts", "",
        "- `CURRICULUM_PROGRESS.json`, `HARD_CASE_RESAMPLING.json`, `DEVELOPMENT_EVALUATIONS.json`, `CHECKPOINT_EVALUATIONS.json`.",
        "- `plots/sacurr_training_curves.png`, `plots/hard_case_sampling.png`.",
        "- Paired model and VecNormalize are stored in the selected checkpoint directory and `best_model.json`.",
        "- `experiment_lock.json` records code and hardware hashes.",
    ]
    (OUT / "SACURR_TRAINING_REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    (OUT / "CURRICULUM_AND_HARD_CASES.md").write_text(
        "# SACurr-PPO curriculum and hard-case sampling\n\n"
        "```mermaid\nflowchart LR\n  A[L0 history worker] --> P[Pure PPO rollout]\n  B[Current frontier worker] --> P\n  C[Next-stage exploration worker] --> P\n  D[L7 legal hard-case worker] --> P\n  P --> E[16-episode development screens]\n  E --> F{L0 retention drop?}\n  F -- yes --> G[Increase L0 worker share at next reset]\n  F -- no --> H{Two consecutive quick screens pass current stage?}\n  H -- yes --> I[Advance frontier, keep one-step-ahead worker]\n  H -- no --> J[Hold frontier and continue exploration]\n  G --> P\n  I --> P\n  J --> P\n```\n\n"
        "The hard worker samples legal Level-7 initial conditions: close capture approach, wall approach, obstacle approach, and camera-hidden target search. After global step 315,392, wall/obstacle profiles also require a forward-heading alignment cosine >=0.50. The heading-qualified wall profile was satisfied by only 129/178 logged resets across the mixed pre/post-change data; obstacle profile satisfied 179/179. All starts retain >0.34 m center clearance and the unchanged six-obstacle map. Wall-only and obstacle-only clearances were separated after global 118,784; earlier ambiguous logs are marked in `HARD_CASE_RESAMPLING.json`. Actual profile environment-step counts are recorded only after the step audit was added; unavailable historical transitions are reported, not imputed.\n\n"
        "Course stage changes set the next reset's stage; an episode already in progress is never changed. Worker labels and spawn truth remain diagnostics only and are not appended to the 40D Actor observation.\n",
        encoding="utf-8")
    (OUT / "FAIR_ABLATIONS.md").write_text(
        "# Fair ablation status\n\n"
        "No claim of a completed A/B/C/D algorithm ablation is made. The v2.2 main branch continues the same-start v2.1 C checkpoint; the 2/4-worker benchmark used discarded copies from that same checkpoint. The user requested that ablations not block the main training sprint, and a from-random-init Standard PPO comparator with matched v2.2 budget has not been trained in this run. Historical v2.1 branches differ in start, curriculum, or budget and are not presented as fair v2.2 controls.\n\n"
        "A valid future A/B/C/D comparison must start each arm from matched initial weights/optimizer/VecNormalize conditions or independent paired random seeds and use equal online transition budgets. The final holdout remains sealed.\n",
        encoding="utf-8")
    (OUT / "DEPLOYMENT_PREPARATION.md").write_text(
        "# Deployment preparation and current block\n\n"
        "The local official firmware topic sheet documents `/cmd_vel` as `geometry_msgs/msg/Twist`, `/odom_raw` as `nav_msgs/msg/Odometry`, `/imu` as `sensor_msgs/msg/Imu`, and `/scan` as `sensor_msgs/msg/LaserScan`. Its `start_agent_computer.sh` specifies `microros/micro-ros-agent:humble udp4 --port 8090 -v4` for Wi-Fi UDP and `serial --dev /dev/ttyUSB0 -b 921600` as the alternate route. No robot/agent was connected.\n\n"
        "`deployment/export_torchscript.py` exports the deterministic PPO Gaussian mean actor, frozen 40D VecNormalize statistics, and exact hardware_v11 observation/action specs, then checks numerical action equivalence. `deployment/ros2_policy_node.py` consumes an upstream 40D array, monitors `/scan` and `/odom_raw`, subscribes to `/micro_ros_ppo/emergency_stop`, and publishes zero Twist unless explicitly enabled after calibration.\n\n"
        "The official local ROS materials do not specify a camera image topic or a producer for the 40D camera/LiDAR fused vector. That upstream adapter must be implemented and verified against the full 40D field/age/validity semantics before hardware motion. The current node therefore represents the policy boundary, not an end-to-end real-sensor deployment. ROS2 execution and 20Hz end-to-end latency have not been run in this Windows environment.\n\n"
        "The official topic sheet states `/scan` around 12Hz, while the locked v2.2 MS200k simulation is 10Hz; actual installed sensor model and scan timing are PENDING_REAL. Do not change the locked simulation from this discrepancy.\n\n"
        "Motion is false by default and also requires `--hardware-calibrated` plus an explicitly measured `--supervised-speed-cap-mps`. Emergency-stop, sensor freshness, camera-fusion integration, wheel/motor response, and supervised low-speed testing are still pending. The candidate must not be operated on a real robot yet.\n",
        encoding="utf-8")


if __name__ == "__main__":
    selected = build()
    print(json.dumps(selected, indent=2))
