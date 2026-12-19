"""Confirm a development-qualified L3 policy with a fresh, immutable seed lock."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import secrets
from pathlib import Path

import torch

from project_autonomy.diagnose_l3_contacts import load
from project_autonomy.acceptance import POLICY_VERSION, minimum_captures, maximum_collisions, passes_counts
from project_autonomy.evaluate_locked_checkpoint_retention import _worker_episode, _worker_init
from project_autonomy.l3_stage_confirmation import (
    LOCK_SHA, N, ROOT, atomic_json, run_cohort, select_l2_invisible_seeds, sha,
)
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--stage", type=int, choices=range(3, 8), default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    lock_path = output / "LOCK.json"
    result_path = output / "RESULT.json"
    checkpoint = args.checkpoint.resolve()
    model_hash, norm_hash = (sha(checkpoint / name) for name in ("model.zip", "vecnormalize.pkl"))
    if result_path.exists():
        raise FileExistsError(result_path)
    state_path = ROOT / "PROJECT_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    stage = args.stage
    progression=list(map(int,state.get("progression_stages",state.get("passed_stages",[]))))
    if state["current_stage"] != stage or progression != list(range(stage)) or state["training"]["active"]:
        raise RuntimeError("requires an idle project at the requested stage with all earlier stages formally passed or explicitly waived")
    waived={int(k):v for k,v in state.get("stage_waivers",{}).items()
            if v.get("status")=="WAIVED_FOR_PROGRESSION"}
    labels = {f"L{stage}": stage, **{f"L{i}": i for i in range(stage) if i not in waived}, "L2_invisible": 2}
    if (state["final_holdout"] != "SEALED_UNUSED"
            or sha(ROOT / "outputs/hardware_v11/final_hardware_lock.json") != LOCK_SHA):
        raise RuntimeError("final holdout or hardware lock mismatch")
    meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if (meta.get("hardware_lock_sha256") != LOCK_SHA
            or any(meta.get(flag) for flag in ("safety_shield", "bc_used", "teacher_used", "actor_privileged_state"))
            or meta.get("obs_dim", meta.get("observation_dim")) != 40 or meta.get("action_dim") != 2):
        raise RuntimeError("candidate violates hardware or Actor provenance")
    hashes = {}
    for label, course in labels.items():
        path, = args.development.glob(f"*_{label}_n64.json")
        dev = json.loads(path.read_text(encoding="utf-8"))
        summary, task = dev["summary"], dev["task_integrity"]
        if (dev["evaluation_kind"] != "fresh_development_only" or dev["label"] != label
                or dev["candidate_model_sha256"] != model_hash or dev["candidate_vecnormalize_sha256"] != norm_hash
                or not passes_counts(summary, 64, course)
                or not task.get("all_initial_camera_invalid" if label == "L2_invisible" else "all_spawn_parameters_match_stage")
                or not task.get("all_rows_use_locked_scene")
                or (course >= 3 and not task["all_captures_meet_hold"])):
            raise RuntimeError(f"development gate failed for {label}")
        hashes[label] = sha(path)
    waiver_baselines={str(k):dict(checkpoint=v["checkpoint"],model_sha256=sha(Path(v["checkpoint"])/"model.zip"),
                                  vecnormalize_sha256=sha(Path(v["checkpoint"])/"vecnormalize.pkl"),
                                  baseline_captures=int(v["metrics"]["captures"]),
                                  baseline_collisions=int(v["metrics"]["collisions"])) for k,v in waived.items() if k<stage}
    identity = dict(checkpoint=str(checkpoint), model_sha256=model_hash, vecnormalize_sha256=norm_hash,
                    optimizer_sha256=sha(checkpoint / "optimizer_state.pkl"),
                    rng_sha256=sha(checkpoint / "rng_state.pkl"), hardware_lock_sha256=LOCK_SHA,
                    development_sha256=hashes, final_holdout_used=False, acceptance_policy=POLICY_VERSION,
                    obstacle_shape_policy_sha256=OBSTACLE_SHAPE_POLICY_SHA256, scene_xml_sha256=SCENE_SHA256,
                    captures_min=minimum_captures(N, stage), collisions_max=maximum_collisions(N, stage),
                    progression_waiver_baselines=waiver_baselines)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if any(lock.get(key) != value for key, value in identity.items()):
            raise RuntimeError("candidate or development evidence changed since confirmation lock")
    else:
        # High random seeds keep this attempt separate from scheduled development
        # ranges and previously exhausted stage confirmation cohorts.
        base = 1_000_000_000 + secrets.randbelow(900_000_000)
        seeds = {label: list(range(base + i * 1000, base + i * 1000 + N))
                 for i, label in enumerate(labels) if label != "L2_invisible"}
        seeds["L2_invisible"], attempted = select_l2_invisible_seeds(base + 100_000)
        for offset, course in enumerate(sorted(waiver_baselines), start=len(seeds)+1):
            seeds[f"L{course}_waiver_retention"]=list(range(base+offset*1000,base+offset*1000+N))
        lock = dict(**identity, candidate=f"L{stage}_{checkpoint.name}_{model_hash[:12]}", seeds=seeds,
                    initial_invisible_seed_attempts=attempted, locked_before_confirmation=True,
                    stopped_fraction_max_exclusive=.20)
        atomic_json(lock_path, lock)
    torch.set_num_threads(1)
    _, _, _, norm, model = load(checkpoint)
    records = {}
    try:
        context = (ProcessPoolExecutor(args.workers, initializer=_worker_init, initargs=(checkpoint, 3))
                   if args.workers > 1 else nullcontext())
        with context as pool:
            episode_map = None
            if pool is not None:
                def episode_map(seeds, stage):
                    return pool.map(_worker_episode, ((seed, stage) for seed in seeds))
            for label, course in labels.items():
                path = output / f"{label}_n128.json"
                row = run_cohort(model, norm, label, course, lock["seeds"][label], path, lock["candidate"], episode_map)
                records[label] = dict(passed=row["passed"], summary=row["summary"], task_integrity=row["task_integrity"],
                                      path=str(path), sha256=sha(path))
                if not row["passed"]:
                    break  # A failed full cohort already precludes promotion.
            if len(records)==len(labels):
                from project_autonomy.diagnose_l3_contacts import load as load_baseline
                for course_text, baseline in waiver_baselines.items():
                    course=int(course_text); label=f"L{course}_waiver_retention"
                    seeds=lock["seeds"][label]
                    candidate_path=output/f"{label}_candidate_n128.json"
                    candidate_row=run_cohort(model,norm,f"L{course}",course,seeds,candidate_path,
                                             lock["candidate"],episode_map)
                    baseline_path=Path(baseline["checkpoint"])
                    if sha(baseline_path/"model.zip")!=baseline["model_sha256"] or sha(baseline_path/"vecnormalize.pkl")!=baseline["vecnormalize_sha256"]:
                        raise RuntimeError("waiver baseline model or VecNormalize changed after authorization")
                    _,_,baseline_raw,baseline_norm,baseline_model=load_baseline(baseline_path)
                    try:
                        baseline_row=run_cohort(baseline_model,baseline_norm,f"L{course}",course,seeds,
                            output/f"{label}_baseline_n128.json",f"waiver-baseline-{course}",None)
                    finally:
                        baseline_norm.close()
                    summary=candidate_row["summary"]; ref=baseline_row["summary"]
                    retain=(int(summary["captures"])>=int(ref["captures"])
                            and int(summary["collisions"])<=int(ref["collisions"])
                            and bool(candidate_row["task_integrity"].get("all_rows_use_locked_scene"))
                            and bool(candidate_row["task_integrity"].get("all_captures_satisfy_hold",True)))
                    records[label]=dict(passed=retain,comparison="paired_no_worse_than_user_waived_L5_baseline",
                        summary=summary,baseline_summary=ref,baseline_checkpoint=baseline["checkpoint"],
                        task_integrity=candidate_row["task_integrity"],path=str(candidate_path),sha256=sha(candidate_path))
    finally:
        norm.close()
    passed = (len(records) == len(labels) + len(waiver_baselines)
              and all(record["passed"] for record in records.values()))
    atomic_json(result_path, dict(**identity, candidate=lock["candidate"], results=records,
                                  next_stage=stage + 1 if passed and stage < 7 else stage, passed=passed))
    state["stage_history"].append(dict(candidate=lock["candidate"], checkpoint=str(checkpoint), stage=stage,
                                       result="PASS" if passed else "FAIL", path=str(result_path),
                                       final_holdout_used=False))
    state["stage_confirmations"] = str(result_path)
    state["current_status"] = f"L{stage} {'passed' if passed else 'failed'} independent confirmation"
    state["training"].update(current_checkpoint=str(checkpoint),
                             next_action=(f"start L{stage + 1} PPO" if stage < 7 else "lock the final candidate")
                             if passed else "review development failures only")
    if passed:
        formally_passed=sorted(set(map(int,state.get("passed_stages",[])))|{stage})
        state.update(current_stage=min(stage + 1, 7), passed_stages=formally_passed,
                     progression_stages=list(range(min(stage+1,8))))
        if stage < 7:
            state["next_stage_worker_map"] = [stage + 1, stage + 1, stage, stage - 1]
        state["candidate_lock"] = dict(**identity, path=str(lock_path), stage_confirmation=str(result_path),
                                       stage_gate_status="PASSED_L"+str(stage)+("_WITH_WAIVED_L5" if 5 in waived else ""),
                                       global_step=int(model.num_timesteps))
    atomic_json(state_path, state)
    print(f"L{stage} confirmation {'passed' if passed else 'failed'}: {result_path}", flush=True)
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
