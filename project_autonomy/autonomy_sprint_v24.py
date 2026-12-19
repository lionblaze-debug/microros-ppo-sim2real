"""Persistent v2.4 PPO course manager. Only promotes on independent project gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/project_autonomy"
V24 = ROOT / "outputs/algorithm_v24"
STATE = ROOT / "PROJECT_STATE.json"
LOCK = ROOT / "outputs/hardware_v11/final_hardware_lock.json"
PYTHON = Path(os.environ.get("MICROROS_PYTHON", sys.executable))
from project_autonomy.acceptance import POLICY_VERSION, minimum_captures, maximum_collisions
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256
from project_autonomy.atomic_json import atomic_json


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, value):
    atomic_json(path, value)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        if int(pid) <= 0:
            return False
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def acquire_lock():
    path = V24 / "manager.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            old = read(path)
            if alive(old.get("pid", -1)):
                raise RuntimeError(f"v2.4 manager already active pid={old['pid']}")
        except json.JSONDecodeError:
            pass
        path.unlink(missing_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "started_at": now()}, f)
    return path


def write_status(status, **fields):
    status.update(fields, heartbeat_at=now(), manager_pid=os.getpid())
    atomic(V24 / "manager_state.json", status)
    state = read(STATE)
    state["autonomy_manager"] = {
        "active": status.get("active", True), "pid": os.getpid(),
        "module": "project_autonomy.autonomy_sprint_v24", "version": POLICY_VERSION,
        "stage": status.get("stage"), "candidate": status.get("candidate"),
        "checkpoint": status.get("checkpoint"), "next_action": status.get("next_action"),
        "heartbeat_at": status["heartbeat_at"], "status_file": str(V24 / "manager_state.json"),
        "final_holdout_used": status.get("final_holdout_used", False)}
    atomic(STATE, state)


def run_logged(args, status, name, env=None, check=True):
    logdir = V24 / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    logfile = logdir / f"{name}.log"
    command = [str(PYTHON), "-u", *map(str, args)]
    merged = dict(os.environ, **(env or {}))
    # A user-authorized forward target-motion policy is persisted in project
    # state so every manager child (training and evaluation) uses the same
    # distribution. Historical artifacts remain untouched.
    project_state = read(STATE)
    target_policy = project_state.get("forward_target_motion_policy", {})
    if bool(target_policy.get("stationary")):
        merged["PROJECT_AUTONOMY_TARGET_STATIONARY"] = "1"
    with logfile.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(f"\n[{now()}] command={json.dumps(command, ensure_ascii=False)}\n")
        proc = subprocess.Popen(command, cwd=ROOT, env=merged, stdout=stream, stderr=subprocess.STDOUT)
        status["child_pid"] = proc.pid
        status["child_command"] = command
        status["child_log"] = str(logfile)
        write_status(status)
        while proc.poll() is None:
            time.sleep(10)
            write_status(status, child_pid=proc.pid, child_log=str(logfile))
        code = proc.returncode
        stream.write(f"\n[{now()}] exit_code={code}\n")
    status.pop("child_pid", None)
    write_status(status, last_child_exit_code=code, child_log=str(logfile))
    if check and code != 0:
        raise RuntimeError(f"child exited with {code}; log={logfile}")
    return code, logfile


def eval_cmd(checkpoint, name, directory, seed_base, episodes, stages, include_invisible=False):
    args = ["-m", "project_autonomy.evaluate_locked_checkpoint_retention",
            "--checkpoint", checkpoint, "--name", name, "--output-dir", directory,
            "--seed-base", seed_base, "--episodes", episodes, "--workers", 6,
            "--stages", *stages]
    if include_invisible:
        args.append("--include-l2-invisible")
    target_policy = read(STATE).get("forward_target_motion_policy", {})
    if bool(target_policy.get("stationary")):
        args.append("--static-target-all")
    return args


def passes(summary, episodes, stage):
    return (int(summary.get("episodes", -1)) == episodes
            and int(summary.get("captures", -1)) >= minimum_captures(episodes, stage)
            and int(summary.get("collisions", 10**9)) <= maximum_collisions(episodes, stage)
            and float(summary.get("stopped_fraction", 1.0)) < .20)


def stage_candidate(spec, stage):
    return bool(spec) and bool(spec.get("enabled", True)) and int(spec.get("stage", -1)) == int(stage)


def joint_improvement(summary, baseline):
    outcomes = ("captures", "collisions", "timeouts")
    before = [baseline[k] for k in outcomes]
    after = [summary[k] for k in outcomes]
    if not (after[0] >= before[0] and after[1] <= before[1] and after[2] <= before[2]
            and after != before):
        return False
    old = baseline.get("obstacle_metrics_v1", {}).get("active_avoidance", {}).get("rate")
    new = summary.get("obstacle_metrics_v1", {}).get("active_avoidance", {}).get("rate")
    return old is None or (new is not None and new >= old)


def validate_checkpoint(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    meta = read(checkpoint / "metadata.json")
    if meta.get("hardware_lock_sha256") != sha(LOCK):
        raise RuntimeError("checkpoint hardware lock hash mismatch")
    if (meta.get("obs_dim", meta.get("observation_dim")) != 40 or meta.get("action_dim") != 2
            or any(meta.get(k) for k in ("safety_shield", "bc_used", "teacher_used", "actor_privileged_state"))):
        raise RuntimeError("checkpoint is not locked 40D/2D pure PPO")
    for filename in ("model.zip", "vecnormalize.pkl", "optimizer_state.pkl", "rng_state.pkl", "resume_state.json"):
        if not (checkpoint / filename).is_file():
            raise RuntimeError(f"checkpoint incomplete: {filename}")
    return checkpoint


def collect_candidate_screens(run_dir, stage):
    history = read(Path(run_dir) / "training_history.json")
    rows = []
    for row in history:
        summary = row.get("evaluations", {}).get(str(stage), {}).get("summary")
        cp = row.get("checkpoint")
        if summary and cp and Path(cp).exists():
            rank = (int(summary.get("captures", -1)), -int(summary.get("collisions", 999)),
                    -float(summary.get("stopped_fraction", 1.0)), int(row.get("global_step", 0)))
            rows.append((rank, Path(cp).resolve()))
    return [p for _, p in sorted(rows, reverse=True)]


def make_confirmation_dev(checkpoint, stage, status, attempt, seed_base_override=None,
                          secondary_dev_base=None):
    base = (int(seed_base_override) if seed_base_override is not None
            else 3_100_000_000 + secrets.randbelow(700_000_000))
    stem = f"{status.get('campaign_id','v24')}_{checkpoint.name}_a{attempt:03d}"
    stage_dir = V24 / "development" / f"L{stage}" / stem
    stage_dir.mkdir(parents=True, exist_ok=False)
    write_status(status, phase="development_screen", checkpoint=str(checkpoint), seed_base=base)
    run_logged(eval_cmd(checkpoint, checkpoint.name, stage_dir / "current", base, 64, [stage]),
               status, f"L{stage}_{stem}_current64")
    current_file = stage_dir / "current" / f"{checkpoint.name}_L{stage}_n64.json"
    current = read(current_file)
    if not passes(current["summary"], 64, stage):
        return None, current["summary"], stage_dir
    if secondary_dev_base is not None:
        secondary = stage_dir / "independent_dev"
        run_logged(eval_cmd(checkpoint, checkpoint.name, secondary, int(secondary_dev_base), 64, [stage]),
                   status, f"L{stage}_{stem}_independent_dev64")
        secondary_result = read(secondary / f"{checkpoint.name}_L{stage}_n64.json")
        if not passes(secondary_result["summary"], 64, stage):
            return None, current["summary"], stage_dir

    history = list(range(stage))
    # Explicit progression waivers remain visible as waivers and use their
    # dedicated baseline-retention comparison at formal confirmation.
    project_state=read(STATE)
    waived={int(k) for k,v in project_state.get("stage_waivers",{}).items()
            if v.get("status")=="WAIVED_FOR_PROGRESSION"}
    history=[s for s in history if s not in waived]
    retention_dir = stage_dir / "retention"
    retention_dir.mkdir(parents=True)
    if history:
        run_logged(eval_cmd(checkpoint, checkpoint.name, retention_dir, base + 100_000, 64, history, True),
                   status, f"L{stage}_{stem}_retention64")
    else:
        run_logged(eval_cmd(checkpoint, checkpoint.name, retention_dir, base + 100_000, 64, [0], True),
                   status, f"L{stage}_{stem}_retention64")
    # Preserve the independently collected current-course packet under the exact
    # filename expected by the formal confirmation verifier.
    (retention_dir / f"{checkpoint.name}_L{stage}_n64.json").write_bytes(current_file.read_bytes())
    for label in [*(f"L{i}" for i in history), "L2_invisible", f"L{stage}"]:
        packet_path = retention_dir / f"{checkpoint.name}_{label}_n64.json"
        if not packet_path.exists():
            return None, current["summary"], stage_dir
        packet = read(packet_path)
        if not packet.get("task_integrity", {}).get("all_rows_use_locked_scene"):
            return None, current["summary"], stage_dir
        course = 2 if label == "L2_invisible" else (int(label[1:]) if label.startswith("L") else stage)
        if not passes(packet["summary"], 64, course):
            return None, current["summary"], stage_dir
    return retention_dir, current["summary"], stage_dir


def manager(max_chunks_per_stage=0):
    lock_path = acquire_lock()
    start = time.time()
    state = read(STATE)
    candidate_file = V24 / "NEXT_CANDIDATE.json"
    candidate_spec = read(candidate_file) if candidate_file.is_file() else {}
    current_stage = int(state.get("current_stage", -1))
    if candidate_spec and candidate_spec.get("enabled", True) is False:
        # Rejected L4 experiment specs must not block recovery or later courses.
        candidate_spec = {}
    if candidate_spec and int(candidate_spec.get("stage", -1)) != current_stage:
        raise RuntimeError("NEXT_CANDIDATE.json stage must match the current formally locked course")
    if state["final_holdout"] != "SEALED_UNUSED":
        raise RuntimeError("final holdout marker is not sealed/unused")
    if sha(LOCK) != "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959":
        raise RuntimeError("official hardware lock has changed")
    if state["training"].get("active"):
        raise RuntimeError("project state says training is already active")
    progression=list(map(int,state.get("progression_stages",state.get("passed_stages",[]))))
    if current_stage not in range(4, 8) or progression != list(range(current_stage)):
        raise RuntimeError("manager requires all earlier stages formally passed or explicitly waived for progression")
    campaign_id = datetime.now().strftime("v27_%Y%m%d_%H%M%S")
    status = {"active": True, "stage": current_stage, "phase": "preflight_passed", "candidate": None,
              "checkpoint": None, "final_holdout_used": False, "next_action": "screen/confirm the current authorized stage candidate",
              "started_at": now(), "campaign_id": campaign_id,
              "training_interactions_before": state["training"].get("additional_interactions_under_project_autonomy", 0),
              "experiment_fingerprint": {"stage": current_stage, "starting_checkpoint": "formal previous-stage lock or qualified historical L4 candidate",
                  "change": "Standard Full-Action PPO continuation only; no critic-only adaptation or rejected v2.6 candidate",
                  "worker_steps": "3 current stage + 1 previous passed stage", "reward": "original", "obs_dim": 40, "action_dim": 2,
                  "hardware_lock_sha256": sha(LOCK), "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
                  "scene_xml_sha256": SCENE_SHA256,
                  "forbidden_methods": ["BC", "DAgger", "teacher", "shield", "privileged actor input"]},
              "acceptance_policy": POLICY_VERSION,
              "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
              "scene_xml_sha256": SCENE_SHA256}
    write_status(status)
    try:
        current_state = read(STATE)
        stage = int(current_state["current_stage"])
        while stage <= 7:
            current_state = read(STATE)
            passed = list(map(int,current_state.get("progression_stages",current_state["passed_stages"])))
            if current_state["final_holdout"] != "SEALED_UNUSED":
                raise RuntimeError("final holdout must stay sealed until all stage gates pass")
            if stage == 7 and passed == list(range(8)):
                status.update(stage=7, phase="final_holdout", checkpoint=current_state["candidate_lock"]["checkpoint"],
                              next_action="run one sealed 200-episode final L7 evaluation")
                run_logged(["-m", "project_autonomy.sprint_final_holdout"], status, "final_holdout_200")
                status.update(active=False, phase="finished", next_action="inspect final holdout result")
                write_status(status)
                return
            if current_state["training"].get("active"):
                raise RuntimeError("a training run became active outside this manager")
            passed_lock = current_state.get("candidate_lock", {}).get("checkpoint")
            # The best complete historical L4 candidate is a better starting
            # point than the locked L3 policy; later stages always inherit the
            # formally confirmed checkpoint from PROJECT_STATE.
            if stage_candidate(candidate_spec, stage) and not status.get("candidate_checkpoint"):
                source = validate_checkpoint(candidate_spec["source_checkpoint"])
                status.update(candidate_checkpoint=str(source), candidate=candidate_spec["candidate"],
                              candidate_stage=stage, candidate_fingerprint=candidate_spec.get("fingerprint"),
                              experiment_fingerprint=candidate_spec.get("fingerprint"))
            elif stage == 4 and not status.get("candidate_checkpoint"):
                source = validate_checkpoint(OUT / "training/L4/acceptance88_7_chain_L4_block00/checkpoints/step_000425984")
                status.update(candidate_checkpoint=str(source), candidate="L4_critic_adapt_4rollouts_from425984")
            elif status.get("candidate_checkpoint") and int(status.get("candidate_stage", stage)) == stage:
                source = validate_checkpoint(status["candidate_checkpoint"])
            else:
                latest = current_state.get("latest_training_run", {})
                recovery = current_state.get("training", {}).get("current_checkpoint")
                recovery_ok = False
                if stage > 4 and int(latest.get("stage", -1)) == stage and recovery and Path(recovery).is_dir():
                    try:
                        rs = read(Path(recovery) / "resume_state.json")
                        recovery_ok = (int(rs.get("stage", -1)) == stage
                                       and list(map(int, rs.get("progression_stages",rs.get("passed_stages", [])))) == passed)
                    except (OSError, ValueError, KeyError, json.JSONDecodeError):
                        recovery_ok = False
                progression_lock=current_state.get("progression_lock",{})
                if (not recovery_ok and stage==6
                        and int(progression_lock.get("stage",-1))==5
                        and str(progression_lock.get("status"))=="WAIVED_FOR_PROGRESSION"):
                    source=validate_checkpoint(progression_lock["checkpoint"])
                    status.update(candidate_checkpoint=str(source),candidate_stage=stage,
                                  candidate="L6_start_from_user_waived_L5_checkpoint")
                else:
                    source = validate_checkpoint(recovery if recovery_ok else passed_lock)
                status.update(candidate_checkpoint=str(source), candidate_stage=stage,
                              candidate=(f"L{stage}_resume_full_checkpoint" if recovery_ok
                                         else status.get("candidate",f"L{stage}_standard_continuation_from_formal_previous")))
            stage_chunks = int(candidate_spec.get("chunks_completed", 0)) if stage_candidate(candidate_spec, stage) else 0
            if stage_candidate(candidate_spec, stage) and candidate_spec.get("paired_startup_screen"):
                baseline = source
                baseline_summary = None
                for index, checkpoint in enumerate((source, validate_checkpoint(candidate_spec["paired_startup_screen"]))):
                    directory = V24 / "development" / f"L{stage}" / f"{campaign_id}_startup_{index}"
                    write_status(status, phase="paired_startup_screen", checkpoint=str(checkpoint))
                    run_logged(eval_cmd(checkpoint, checkpoint.name, directory, candidate_spec["dev_seed_base"],
                                        64, [stage]), status, f"{campaign_id}_startup_{index}")
                    summary = read(directory / f"{checkpoint.name}_L{stage}_n64.json")["summary"]
                    if baseline_summary is None or joint_improvement(summary, baseline_summary):
                        baseline, baseline_summary = checkpoint, summary
                source = baseline
                for spec in (candidate_spec, candidate_spec.get("fallback")):
                    if spec:
                        spec.update(source_checkpoint=str(source), best_dev_checkpoint=str(source),
                                    baseline_checkpoint=str(source), baseline_dev_summary=baseline_summary,
                                    best_dev_summary=baseline_summary)
                candidate_spec.pop("paired_startup_screen")
                status.update(candidate_checkpoint=str(source), best_current_course_dev={
                    "checkpoint": str(source), "summary": baseline_summary})
                atomic(candidate_file, candidate_spec)
                write_status(status)
            current_best = source
            while True:
                stage_chunks += 1
                chunk_steps = (int(candidate_spec.get("chunk_steps", 65536))
                               if stage_candidate(candidate_spec, stage) else 65536)
                candidate_tag = str(candidate_spec.get("candidate", "standard")) if stage_candidate(candidate_spec, stage) else "standard"
                candidate_tag = "".join(ch if ch.isalnum() else "_" for ch in candidate_tag).strip("_") or "candidate"
                run_id = f"{campaign_id}_L{stage}_{candidate_tag}_chunk{stage_chunks:03d}_from{int(read(source / 'resume_state.json')['global_step']):09d}"
                current_workers = int(candidate_spec.get("current_workers", 3)) if stage_candidate(candidate_spec, stage) else 3
                command = ["-m", "project_autonomy.train_stage", "--source", source, "--stage", stage,
                           "--passed", *passed]
                # A deliberate objective fork can load the full model,
                # optimizer and VecNormalize from source while starting a new
                # branch state (e.g. removing an inherited reference-KL term).
                if not (stage_candidate(candidate_spec, stage)
                        and candidate_spec.get("fork_resume_state", False)):
                    command.extend(["--resume", source])
                command.extend(["--steps", chunk_steps,
                           "--seed", 2433001 + stage * 100, "--run-id", run_id,
                           "--current-workers", current_workers, "--historical-screen-interval-blocks", 4])
                if stage_candidate(candidate_spec, stage):
                    command.extend(map(str, candidate_spec.get("extra_args", [])))
                critic_updates = 0
                if critic_updates:
                    command.extend(["--critic-only-updates", critic_updates])
                status.update(stage=stage, phase="ppo_training", candidate=run_id, checkpoint=str(source),
                              next_action=f"train {chunk_steps:,} PPO transitions then evaluate a 64-episode current-course dev set")
                write_status(status, stage_chunk=stage_chunks)
                env = {"PROJECT_AUTONOMY_SCREEN_N": "8", "MICROROS_PYTHON": str(PYTHON)}
                if stage_candidate(candidate_spec, stage):
                    env.update({str(k): str(v) for k, v in candidate_spec.get("environment", {}).items()})
                code, _ = run_logged(command, status, run_id, env=env, check=False)
                run_dir = OUT / "training" / f"L{stage}" / run_id
                complete = run_dir / "completed_chunk.json"
                if complete.exists():
                    chunk = read(complete)
                    candidates = collect_candidate_screens(run_dir, stage)
                    if candidates:
                        # Screen-ranked full PPO checkpoint; no Actor-only restore.
                        source = candidates[0]
                    else:
                        source = validate_checkpoint(chunk["final_checkpoint"])
                else:
                    failure = read(run_dir / "failed_attempt.json") if (run_dir / "failed_attempt.json").exists() else {}
                    saved = failure.get("saved_checkpoint")
                    if not saved or not Path(saved).exists():
                        # Reuse the last complete checkpoint; train_stage records
                        # any unsaved environment interactions before exiting.
                        # Never pretend the partial transition produced a model.
                        fallback = failure.get("source_checkpoint")
                        if not fallback or not Path(fallback).exists():
                            raise RuntimeError(f"training failed without a recoverable full checkpoint: {failure}")
                        source = validate_checkpoint(fallback)
                        status["last_uncheckpointed_attempt"] = {
                            "transitions_discarded_from_model": int(failure.get("unsaved_transitions_not_in_checkpoint", 0)),
                            "recorded_project_cost": True, "error": failure.get("error")}
                    else:
                        source = validate_checkpoint(saved)
                current_best = source
                if stage_candidate(candidate_spec, stage):
                    candidate_spec["source_checkpoint"] = str(source)
                    candidate_spec["chunks_completed"] = stage_chunks
                    atomic(candidate_file, candidate_spec)
                status.update(checkpoint=str(source), last_training_exit_code=code,
                              last_checkpoint_global_step=read(source / "resume_state.json").get("global_step"),
                              last_candidate_fingerprint=read(run_dir / "run_config.json").get("critic_only_adaptation"))
                write_status(status)

                attempt = int(status.get("dev_attempt", 0)) + 1
                status["dev_attempt"] = attempt
                dev_base = candidate_spec.get("dev_seed_base") if stage_candidate(candidate_spec, stage) else None
                secondary_base = candidate_spec.get("secondary_dev_base") if stage_candidate(candidate_spec, stage) else None
                dev_dir, summary, attempt_dir = make_confirmation_dev(source, stage, status, attempt, dev_base, secondary_base)
                status["last_current_course_dev"] = {"stage": stage, "summary": summary, "directory": str(attempt_dir)}
                atomic(V24 / "manager_state.json", status)
                if dev_dir is None:
                    # Full 64-episode same-seed results outrank the cheap
                    # 8-episode screen for checkpoint retention. Keep a complete
                    # model/optimizer/VecNormalize bundle and roll forward only
                    # when the deterministic dev tuple improves.
                    best_dev = candidate_spec.get("best_dev_summary") if stage_candidate(candidate_spec, stage) else None
                    best_dev_checkpoint = candidate_spec.get("best_dev_checkpoint") if stage_candidate(candidate_spec, stage) else None
                    if best_dev is None:
                        best_dev = candidate_spec.get("baseline_dev_summary") if stage_candidate(candidate_spec, stage) else None
                        best_dev_checkpoint = candidate_spec.get("baseline_checkpoint") if stage_candidate(candidate_spec, stage) else None
                    score = lambda row: (int(row.get("captures", -1)), -int(row.get("collisions", 10**9)), -int(row.get("timeouts", 10**9)))
                    specialty = (stage_candidate(candidate_spec, stage)
                                 and candidate_spec.get("environment", {}).get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") == "1")
                    dev_improved = best_dev is None or (
                        joint_improvement(summary, best_dev) if specialty else score(summary) > score(best_dev))
                    if dev_improved:
                        candidate_spec["best_dev_summary"] = summary
                        candidate_spec["best_dev_checkpoint"] = str(source)
                        best_dev = summary
                        best_dev_checkpoint = str(source)
                    # Keep training from the latest complete on-policy checkpoint.
                    # The best-dev bundle is retained separately for rollback;
                    # rewinding source here would replay the same deterministic
                    # training/evaluation trajectory and could loop forever.
                    if stage_candidate(candidate_spec, stage):
                        candidate_spec["source_checkpoint"] = str(source)
                        candidate_spec["consecutive_no_dev_gain"] = (
                            0 if dev_improved else int(candidate_spec.get("consecutive_no_dev_gain", 0)) + 1)
                        atomic(candidate_file, candidate_spec)
                    status["best_current_course_dev"] = {
                        "summary": best_dev, "checkpoint": str(best_dev_checkpoint),
                        "selection": "best same-seed 64-episode tuple (captures, fewer collisions, fewer timeouts)"}
                    # Continue this same on-policy branch. Development cohort is
                    # fixed for checkpoint comparisons within a stage, but never
                    # used as the formal confirmation cohort.
                    status.update(phase="training_needed", next_action=f"L{stage} dev gate not met; continue from full checkpoint")
                    candidate_budget = int(candidate_spec.get("max_chunks", 0)) if stage_candidate(candidate_spec, stage) else 0
                    baseline = candidate_spec.get("baseline_dev_summary") if stage_candidate(candidate_spec, stage) else None
                    no_dev_gain = False
                    if (candidate_spec.get("stop_if_no_paired_dev_gain") and baseline
                            and stage_chunks >= int(candidate_spec.get("minimum_chunks", 1))
                            and int(summary.get("episodes", -1)) == int(baseline.get("episodes", -2))):
                        no_dev_gain = (not dev_improved and
                            int(candidate_spec.get("consecutive_no_dev_gain", 0)) >= (2 if specialty else 1))
                    if (candidate_budget and stage_chunks >= candidate_budget) or no_dev_gain:
                        fallback = candidate_spec.get("fallback")
                        if stage_candidate(fallback, stage):
                            candidate_spec = dict(fallback)
                            candidate_spec["chunks_completed"] = 0
                            source = validate_checkpoint(candidate_spec["source_checkpoint"])
                            stage_chunks = 0
                            current_best = source
                            atomic(candidate_file, candidate_spec)
                            status.update(candidate_checkpoint=str(source), candidate_stage=stage,
                                          candidate=candidate_spec["candidate"],
                                          candidate_fingerprint=candidate_spec.get("fingerprint"),
                                          experiment_fingerprint=candidate_spec.get("fingerprint"),
                                          phase="candidate_switched",
                                          next_action=f"first L{stage} candidate failed development; automatically switching to {candidate_spec['candidate']}")
                            write_status(status)
                            continue
                        status.update(active=False,
                                      phase="candidate_no_development_gain" if no_dev_gain else "candidate_budget_exhausted",
                                      no_paired_dev_gain=no_dev_gain,
                                      next_action="candidate pool exhausted/no paired development gain; preserve all checkpoints and select a new evidence-based fingerprint")
                        write_status(status)
                        reason = "no paired development improvement" if no_dev_gain else f"exhausted {candidate_budget} chunks"
                        raise RuntimeError(f"candidate {status.get('candidate')} {reason} without meeting L{stage} development gate")
                    if max_chunks_per_stage and stage_chunks >= max_chunks_per_stage:
                        raise RuntimeError(f"configured chunk budget exhausted at L{stage}; no course promotion")
                    continue

                confirmation = V24 / "confirmations" / f"{campaign_id}_L{stage}_{source.name}_attempt{attempt:03d}"
                if confirmation.exists():
                    raise FileExistsError(confirmation)
                status.update(phase="formal_confirmation", candidate=str(source), checkpoint=str(source),
                              next_action=f"run independent 128-episode L{stage} and history confirmation")
                run_logged(["-m", "project_autonomy.confirm_l3_candidate", "--stage", stage,
                            "--checkpoint", source, "--development", dev_dir,
                            "--output", confirmation, "--workers", 6], status,
                           f"L{stage}_{source.name}_confirm128", env={"MICROROS_PYTHON": str(PYTHON)}, check=False)
                result_path = confirmation / "RESULT.json"
                if not result_path.exists():
                    raise RuntimeError("formal confirmation did not produce RESULT.json")
                result = read(result_path)
                status["last_confirmation"] = {"stage": stage, "passed": bool(result["passed"]),
                                               "result": str(result_path), "results": result.get("results")}
                if result["passed"]:
                    refreshed = read(STATE)
                    status.update(stage=int(refreshed["current_stage"]), candidate_stage=None,
                                  candidate_checkpoint=None, phase="stage_promoted",
                                  checkpoint=refreshed["candidate_lock"]["checkpoint"],
                                  next_action=f"automatically start L{refreshed['current_stage']} PPO")
                    write_status(status)
                    if (stage == 6 and stage_candidate(candidate_spec, stage)
                            and candidate_spec.get("environment", {}).get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") == "1"):
                        candidate_spec = dict(candidate_spec, stage=7, candidate="L7_capture_avoid_reacquire",
                                              source_checkpoint=refreshed["candidate_lock"]["checkpoint"],
                                              chunks_completed=0, consecutive_no_dev_gain=0, fallback=None,
                                              best_dev_summary=None, best_dev_checkpoint=None,
                                              baseline_dev_summary=None, baseline_checkpoint=None,
                                              fingerprint=f"{candidate_spec['fingerprint']}:promoted_L7",
                                              dev_seed_base=3652000000, secondary_dev_base=3653000000)
                        atomic(candidate_file, candidate_spec)
                    stage = int(refreshed["current_stage"])
                    break
                # A failed confirmation cohort is immutable. Start a fresh dev
                # cohort and continue from the recovered full candidate, never tune
                # against the failed formal cohort.
                status.update(phase="confirmation_failed_continue_dev", next_action=f"L{stage} confirmation failed; continue PPO using new dev seeds")
                if max_chunks_per_stage and stage_chunks >= max_chunks_per_stage:
                    raise RuntimeError(f"formal confirmation failed at L{stage}; configured budget exhausted")
                candidate_budget = int(candidate_spec.get("max_chunks", 0)) if stage_candidate(candidate_spec, stage) else 0
                if candidate_budget and stage_chunks >= candidate_budget:
                    fallback = candidate_spec.get("fallback")
                    if stage_candidate(fallback, stage):
                        candidate_spec = dict(fallback)
                        candidate_spec["chunks_completed"] = 0
                        source = validate_checkpoint(candidate_spec["source_checkpoint"])
                        stage_chunks = 0
                        current_best = source
                        atomic(candidate_file, candidate_spec)
                        status.update(candidate_checkpoint=str(source), candidate_stage=stage,
                                      candidate=candidate_spec["candidate"],
                                      candidate_fingerprint=candidate_spec.get("fingerprint"),
                                      experiment_fingerprint=candidate_spec.get("fingerprint"),
                                      phase="candidate_switched",
                                      next_action=f"L{stage} confirmation failed; automatically switching to {candidate_spec['candidate']}")
                        write_status(status)
                        continue
                    status.update(active=False, phase="candidate_budget_exhausted",
                                  next_action="formal confirmation failed and candidate pool exhausted; preserve result")
                    write_status(status)
                    raise RuntimeError(f"candidate {status.get('candidate')} exhausted {candidate_budget} chunks after failed L{stage} confirmation")
                # Never reuse this candidate's failed formal cohort for selection.
                source = validate_checkpoint(source)
            if stage > 7:
                break
        status.update(active=False, phase="all_stage_gates_passed", next_action="run final independent 200-episode holdout")
        write_status(status)
    except Exception as exc:
        status.update(active=False, phase="stopped_error", error_type=type(exc).__name__, error=str(exc),
                      next_action="inspect manager log and resume from PROJECT_STATE/current checkpoint")
        write_status(status)
        raise
    finally:
        if lock_path.exists():
            try:
                lock_path.unlink()
            except OSError:
                pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-chunks-per-stage", type=int, default=0,
                   help="0 means continue until formal promotion or an unrecoverable runtime/resource error")
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    if a.preflight:
        state = read(STATE)
        cp = validate_checkpoint(OUT / "training/L4/acceptance88_7_chain_L4_block00/checkpoints/step_000425984")
        print(json.dumps({"state_stage": state["current_stage"], "passed_stages": state["passed_stages"],
                          "hardware_lock_sha256": sha(LOCK), "candidate": str(cp),
                          "critic_only_adapter": True, "final_holdout_used": False}, ensure_ascii=False))
        return
    manager(a.max_chunks_per_stage)


if __name__ == "__main__":
    main()
