"""Create the final evidence bundle for the v2.2 development sprint."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v22"
RUN = OUT / "sacurr_main"
EXPECTED_HARDWARE_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0., c-r), min(1., c+r)


def load_large_evals():
    packets = []
    for path in sorted(OUT.glob("dev_eval_*_64_l0_l7.json")):
        p = json.loads(path.read_text(encoding="utf-8"))
        if p.get("final_holdout_used"):
            raise RuntimeError(f"Holdout data must not enter the development report: {path}")
        if p.get("episodes_per_stage") == 64 and "7" in p.get("stages", {}):
            p["_file"] = path.name
            packets.append(p)
    return packets


def pct(k, n):
    return f"{100*k/n:.1f}%" if n else "n/a"


def build_dev_plot(packets):
    rows = []
    checkpoint_files = list((RUN / "checkpoints").glob("step_*/model.zip"))
    hash_to_step = {sha(p): int(p.parent.name.split("_")[-1]) for p in checkpoint_files}
    for p in packets:
        step = hash_to_step.get(p.get("checkpoint_sha256"))
        if step is None:
            continue
        s = p["stages"]["7"]
        rows.append((step, s))
    rows.sort(key=lambda x: x[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, metric, label, count_key in (
        (axes[0], "capture_rate", "Capture rate", "captures"),
        (axes[1], "collision_rate", "Total collision rate", "collisions"),
    ):
        xs, ys, lo, hi = [], [], [], []
        for step, s in rows:
            n, k = int(s["episodes"]), int(s[count_key])
            a, b = wilson(k, n)
            xs.append(step); ys.append(float(s[metric])); lo.append(ys[-1]-a); hi.append(b-ys[-1])
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, linewidth=1.5)
        ax.set_xlabel("PPO global steps")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
    axes[0].axhline(.90, color="green", linestyle="--", label="90% target")
    axes[0].legend()
    axes[1].axhline(.05, color="red", linestyle="--", label="5% target")
    axes[1].legend()
    fig.suptitle("L7 paired 64-episode development evaluations (Wilson 95% intervals)")
    dest = OUT / "plots" / "l7_dev64_checkpoints.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def collision_report():
    path = OUT / "collision_audit_step393216_dev64.json"
    audit = json.loads(path.read_text(encoding="utf-8"))
    episodes = [e for e in audit["episodes"] if e["collision"]]
    details = []
    for kind in ("target_contact", "red_collision"):
        group = [e for e in episodes if e["outcome"] == kind]
        prior = []
        for e in group:
            trace = e["trace"]
            event_idx = next((i for i, t in enumerate(trace)
                if t.get("red_contact") or t.get("target_contact") or t.get("blue_contact")), len(trace)-1)
            prior.append(trace[max(0, event_idx-2)])  # two 20 Hz policy intervals = 0.10 s before event
        if not prior:
            continue
        avg = lambda key: sum(float(x[key]) for x in prior) / len(prior)
        under_10cm = sum(float(x.get("nearest_obstacle_clearance_m", 9.)) < .10 for x in prior)
        details.append((kind, len(prior), avg("actual_speed_mps"), sum(float(x["command_v_omega"][0]) for x in prior)/len(prior),
            avg("capture_hold_s"), avg("fusion_valid"), avg("camera_valid"), avg("center_distance_m"), under_10cm))
    lines = [
        "# Collision analysis — v2.2 development audit", "",
        "Source: `collision_audit_step393216_dev64.json`, 64 deterministic L7 development episodes. This is a diagnostic checkpoint, not the selected checkpoint and not final validation. The audit reproduces 36 captures, 23 collisions, and 5 timeouts; no holdout was used.", "",
        "| Event type | Episodes | Actual speed 0.10 s before | PPO requested v | Capture hold | Fusion valid | Camera valid | Center distance | Obstacle clearance <0.10 m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind, n, speed, req_v, hold, fusion, camera, dist, close_obstacle in details:
        label = "Blue-car contact" if kind == "target_contact" else "Red-car obstacle contact"
        lines.append(f"| {label} | {n} | {speed:.3f} m/s | {req_v:.3f} m/s | {hold:.3f} s | {fusion:.1%} | {camera:.1%} | {dist:.3f} m | {close_obstacle}/{n} |")
    lines += [
        "", "## Evidence-based interpretation", "",
        "- In all 13 target-contact episodes, the 0.10 s pre-event average capture-hold time was only about 0.023 s. This aligns with contact interrupting the original hold condition; it does not justify relaxing capture thresholds. Mean speed was about 0.162 m/s and mean center distance about 0.215 m. The current evidence points to insufficient capture-window retention and target-relative closing control, not simply excessive absolute speed.",
        "- In 10 red-car obstacle contacts, the mean PPO forward command was about 0.470 m/s, mean actual speed about 0.336 m/s, and 9/10 offline geometric obstacle clearances were under 0.10 m 0.10 s before contact. This is strong evidence of late/insufficient obstacle response. Clearance is simulator ground truth for offline analysis only; it is never an Actor input and is not described as a LiDAR measurement.",
        "- Fusion was valid in 50% of obstacle-contact pre-event samples and 69.2% of target-contact pre-event samples, while camera validity was 90% and 76.9%, respectively. This indicates perception availability may contribute, but these episode-level pre-event observations do not establish causality.",
        "- The paired 64-episode development candidate at step 708,608 still had 14 target contacts and 11 red collisions among 25 total collisions. Its separate 64-seed contact decomposition was not collected, so do not transfer the step-393,216 cause counts to that candidate.",
        "", "The next useful research step is a targeted, single-factor PPO study of approach-to-capture retention and obstacle-proximity action response, with a predeclared paired development set. Hardware limits, the reward, capture condition, observation, and action interface remain locked in v2.2.", ""
    ]
    (OUT / "COLLISION_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    lock = OUT / "final_hardware_lock.json"
    if sha(lock) != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("Hardware lock SHA mismatch")
    selected = json.loads((OUT / "best_model.json").read_text(encoding="utf-8"))
    selected_step = int(selected["global_step"])
    evaluations = load_large_evals()
    rows = []
    for p in evaluations:
        step = int(Path(p["checkpoint"]).name.split("_")[-1])
        l0, l7 = p["stages"]["0"], p["stages"]["7"]
        rows.append((step, l0, l7, p))
    rows.sort(key=lambda r: r[0])
    lines = [
        "# Algorithm v2.2 — final sprint summary", "",
        "## Outcome", "",
        "SACurr-PPO was executed as a same-start continuation of the v2.1 pure-PPO C candidate. The hardware model, 40D observation, 2D action, control rate, original reward, capture threshold, and collision accounting were held fixed. No teacher, BC/DAgger, other RL algorithm, shield, privileged Actor input, or robot motion was used.",
        "", f"The run added **692,224 PPO environment transitions** from global step 81,920 to **774,144**. The best checkpoint among checkpoints with paired 64-episode L0/L7 development evaluations is step **{selected_step:,}** at `{selected['path']}`. It is a development candidate only.",
        "", "## Paired 64-episode development results", "",
        "Wilson score intervals are included to show sampling uncertainty. All seeds in this table are development seeds, not the final holdout.",
        "", "| PPO global step | L0 captures | L0 collisions | L7 captures | L7 collisions | L7 timeouts | L7 capture 95% CI | L7 collision 95% CI |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step, l0, l7, _ in rows:
        n = int(l7["episodes"])
        a, b = wilson(int(l7["captures"]), n)
        c, d = wilson(int(l7["collisions"]), n)
        lines.append(f"| {step:,} | {l0['captures']}/64 | {l0['collisions']}/64 | {l7['captures']}/64 | {l7['collisions']}/64 | {l7['timeouts']}/64 | {a:.1%}–{b:.1%} | {c:.1%}–{d:.1%} |")
    chosen = next((r for r in rows if r[0] == selected_step), None)
    latest = rows[-1] if rows else None
    lines += [
        "", "The selected checkpoint is step 708,608: 37/64 L7 captures (57.8%), 25/64 collisions (39.1%), and 2/64 timeouts; its L0 result is 60/64 captures and 4/64 collisions. The later 774,144-step model fell to 29/64 L7 captures and 34/64 collisions. The 16-episode screen at step 540,672 looked better than other quick screens but is not selected over larger paired evaluations.",
        "", "## Curriculum, resampling, and training stability", "",
        "The observed stage-step mix over logged transitions was L0 25.0%, L2 0.6%, L3 1.2%, L4 1.7%, L5 3.6%, L6 3.7%, and L7 64.2%. The step-audit covers 524,288/692,224 transitions; 167,936 early transitions lack exact per-hard-profile step telemetry. One 4,096-transition recovery block has unknown wall time but is included in PPO interaction accounting.",
        "", "On the audited portion, the dedicated hard-case worker used 131,072 steps (25% of audited transitions): obstacle approach 40,591; search/reacquire 35,943; wall-turn 33,280; capture approach 21,258. The weighted profile schedule after step 708,608 was not enough to prevent L7 regression. Forward-alignment wall starts were satisfied in 129/178 logged wall-turn resets; obstacle profile satisfaction was 179/179. The data support a functioning worker partition, but not a proven curriculum improvement.",
        "", "The 168 checkpoint training-loop FPS measurements have mean 228.45 and median 234.49. Summed wall time for segments with recorded elapsed time was 5,945.1 s for 688,128 transitions, or 115.75 transitions/s; this includes resumed-run overhead differences and is not the same measure as the PPO training-loop FPS. The 4,096-transition recovered block's elapsed time is unknown. A separate discarded benchmark measured 2 workers at 140.63 FPS and 4 workers at 227.70 FPS; CPU4/one Torch thread was retained.",
        "", "## Decision and deployment", "",
        "The requested complete-task target (≥90% capture and ≤5% collisions) was **not met**. No 200-episode final holdout was run or opened, because the candidate is not locked and the development gap is large. The model is not ready for real robot motion.",
        "", "The TorchScript deterministic actor export passed 512 raw-observation equivalence samples with maximum action error 7.15e-7. This verifies model export only. The ROS2 deployment boundary remains incomplete: local official sources do not define the producer of the timestamped camera/LiDAR fused 40D observation. Real sensor timings/extrinsics, wheel/motor response, watchdog, e-stop, and supervised low-speed validation remain `PENDING_REAL`. Motion remains disabled by default; no physical robot was connected.",
        "The Viewer command line created a MuJoCo window, but the scene was not visually verified because the desktop was locked during the screenshot check; see `VIEWER_VALIDATION.md`.",
        "", "Final holdout status: **sealed / unused**. Before any motion test, implement and validate the observation producer and complete the listed hardware calibrations. Continue algorithm development on new development seeds and keep the holdout untouched until model/configuration selection is frozen.",
        "", "See `COLLISION_ANALYSIS.md`, `SACURR_TRAINING_REPORT.md`, `CURRICULUM_PROGRESS.json`, `HARD_CASE_RESAMPLING.json`, `DEVELOPMENT_EVALUATIONS.json`, and `deployment/export_manifest.json` for details.", ""
    ]
    (OUT / "FINAL_RESEARCH_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "SACURR_PPO_METHOD.md").write_text(
        "# SACurr-PPO v2.2 method and actual implementation\n\n"
        "SACurr-PPO in this run is a curriculum and on-policy scenario-sampling arrangement around the existing clipped Standard Full-Action PPO. It does not add a new policy head, auxiliary learner, teacher, imitation loss, shield, or alternative RL objective. The actor receives the locked 40D sensor observation and outputs normalized `[v, omega]`; PPO rollouts are collected online from that current actor. The original reward, hardware model, action mapping, and terminal rules remain fixed.\n\n"
        "## Worker allocation and reset semantics\n\n"
        "Four fixed workers account for about one quarter of environment interactions each. Worker 0 retains L0 static-near capability; workers 1 and 2 follow the adaptive frontier / next-course roles; worker 3 samples legal L7 hard cases. Requested course changes are applied at reset only. The course label is not appended to Actor observations. The hard-case sampler selects among capture approach, obstacle approach, wall turn, and search/reacquire profiles using legal spawn conditions and the unchanged six-obstacle scene. No prior action trajectory is replayed.\n\n"
        "```mermaid\nflowchart TD\n  A[Current PPO policy] --> B[Four parallel MuJoCo workers]\n  B --> C0[Worker 0: L0 retention]\n  B --> C1[Worker 1: adaptive current frontier]\n  B --> C2[Worker 2: one-stage-ahead exploration]\n  B --> C3[Worker 3: legal L7 hard-case resets]\n  C0 --> D[On-policy rollout buffer]\n  C1 --> D\n  C2 --> D\n  C3 --> D\n  D --> E[Standard clipped PPO update]\n  E --> F[Paired development screens]\n  F --> G{Retention and frontier trends}\n  G -->|reset-boundary role update| B\n  G -->|checkpoint selection| H[Development-only candidate]\n```\n\n"
        "## Evidence and limitations\n\n"
        "The logged run allocated 25.0% of audited interactions to L0 and 64.2% to L7; L2-L6 received the remaining logged 10.2%. Profile-specific step audit covers 524,288 transitions and is incomplete for 167,936 early transitions. The dedicated hard worker used four profile types in a 131,072-step audited portion. Paired L0/L7 evaluation shows L0 retention remained near 60-64 captures per 64 at several checkpoints, but L7 remained at 29-37/64 captures with 23-34/64 collisions. Therefore this run demonstrates the implemented sampling mechanism and collected an informative failure set; it does not demonstrate that SACurr-PPO improved or solved the full task.\n",
        encoding="utf-8")
    (OUT / "VIEWER_VALIDATION.md").write_text(
        "# Live Viewer runtime check\n\n"
        "The v2.2 Viewer CLI parsed successfully and a process created a native window titled `MuJoCo : MicroROS hardware timing v1.1` for the selected pure-PPO L7 development candidate. The Windows desktop was then found locked; the captured window image did not provide a verifiable rendered scene. The process started for this check was stopped. Therefore this is **runtime launch observed / rendered scene not visually verified**, not a Viewer visual PASS.\n\n"
        "Unlock the host desktop before repeating the visual check. Use the diagnostic Viewer command in `COMMANDS.md`; the selected policy is not approved for hardware motion and the full L7 task has not passed.\n",
        encoding="utf-8")
    build_dev_plot(evaluations)
    collision_report()
    # Keep the integrity manifest current after adding this finalizer.
    manifest_path = OUT / "experiment_lock.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["code_sha256"] = {str(p.relative_to(ROOT)): sha(p)
        for p in sorted((ROOT / "algorithm_v22").rglob("*.py"))
        if "__pycache__" not in p.parts}
    manifest["selected_development_candidate"] = dict(global_step=selected_step,
        model_sha256=sha(Path(selected["path"]) / "model.zip"),
        vecnormalize_sha256=sha(Path(selected["path"]) / "vecnormalize.pkl"),
        final_holdout_used=False)
    try:
        import numpy as np
        import stable_baselines3
        import torch
        import mujoco
        manifest["runtime_versions"] = dict(python=__import__("sys").version.split()[0],
            numpy=np.__version__, torch=torch.__version__, stable_baselines3=stable_baselines3.__version__,
            mujoco=mujoco.__version__)
    except Exception as exc:
        manifest["runtime_versions_note"] = f"version query unavailable: {type(exc).__name__}: {exc}"
    artifact_paths = [OUT / "best_model.json", OUT / "CHECKPOINT_EVALUATIONS.json",
        OUT / "CURRICULUM_PROGRESS.json", OUT / "HARD_CASE_RESAMPLING.json",
        OUT / "SACURR_TRAINING_REPORT.md", OUT / "FINAL_RESEARCH_SUMMARY.md",
        OUT / "COLLISION_ANALYSIS.md", OUT / "SACURR_PPO_METHOD.md",
        OUT / "VIEWER_VALIDATION.md", OUT / "COMMANDS.md", OUT / "deployment" / "export_manifest.json",
        OUT / "deployment" / "sacurr_ppo_actor40.pt", OUT / "deployment" / "vecnormalize.pkl"]
    manifest["deliverable_sha256"] = {str(p.relative_to(OUT)): sha(p) for p in artifact_paths if p.is_file()}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
