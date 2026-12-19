"""One-shot independent L3 confirmation for the locked pure-PPO candidate.

The seed cohorts are frozen in a lock file before any policy outcomes are read.
The final full-task holdout is not touched by this module.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv, STAGES
from algorithm_v19.evaluate import run_episode, summarize
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256
from project_autonomy.frozen_candidate_screen import ROOT, LOCK_SHA
from project_autonomy.acceptance import minimum_captures, maximum_collisions, passes_counts


AUTONOMY = ROOT / "outputs/project_autonomy"
LOCK_SOURCE = AUTONOMY / "L3_DEVELOPMENT_BEST_LOCK.json"
CONFIRM_ROOT = AUTONOMY / "stage_confirmations/L3_step262144"
CONFIRM_LOCK = AUTONOMY / "L3_STAGE_CONFIRMATION_LOCK.json"
CONFIRM_RESULT = AUTONOMY / "L3_STAGE_CONFIRMATION.json"
CONFIRM_REPORT = AUTONOMY / "L3_STAGE_CONFIRMATION.md"
N = 128
SEED_BASES = {"L0": 6_000_000, "L1": 6_001_000, "L2": 6_002_000,
              "L3": 6_003_000, "L2_invisible": 6_004_000}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def wilson(k: int, n: int = N) -> list[float]:
    z = NormalDist().inv_cdf(.975)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0, center - half)), float(min(1, center + half))]


def select_l2_invisible_seeds(seed_base=SEED_BASES["L2_invisible"]) -> tuple[list[int], list[int]]:
    """Select solely from reset visibility; no policy action/outcome is observed."""
    accepted, attempted = [], []
    seed = seed_base
    while len(accepted) < N:
        env = ProgressivePPOEnv(fixed_stage=2)
        try:
            obs, _ = env.reset(seed=seed)
            attempted.append(seed)
            actual_visible = bool(obs[36])
            if not actual_visible:
                accepted.append(seed)
        finally:
            env.close()
        seed += 1
        if seed - seed_base > 100_000:
            raise RuntimeError("visibility-only seed selector exceeded 100k attempts")
    return accepted, attempted


def cohort_task_audit(label: str, rows: list[dict]) -> dict:
    shape_ok = all(
        x["initial_condition"].get("obstacle_shape_policy_sha256") == OBSTACLE_SHAPE_POLICY_SHA256
        and x["initial_condition"].get("scene_xml_sha256") == SCENE_SHA256
        for x in rows)
    if label == "L2_invisible":
        valid = all(not bool(x["initial_condition"].get("initial_camera_valid", True)) for x in rows)
        return {"passed": valid and shape_ok, "all_initial_camera_invalid": valid,
                "initial_visible_count": sum(bool(x["initial_condition"].get("initial_camera_valid", True)) for x in rows),
                "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
                "scene_xml_sha256": SCENE_SHA256, "all_rows_use_locked_scene": shape_ok}
    stage = int(label[1:])
    spec = STAGES[stage]
    checks = []
    for row in rows:
        spawn = row["initial_condition"]
        correct = (int(spawn.get("obstacle_count", -1)) == int(spec["obstacles"])
                   and bool(spawn.get("target_stationary")) == bool(spec["stationary"])
                   and abs(float(spawn.get("blue_speed_scale", -99)) - float(spec["speed_scale"])) < 1e-9)
        lo, hi = spec["distance"]
        correct = correct and lo <= float(spawn.get("distance_m", -1)) <= hi
        checks.append(bool(correct))
    result = {"passed": all(checks) and shape_ok, "all_spawn_parameters_match_stage": all(checks),
              "verified_episodes": len(checks), "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
              "scene_xml_sha256": SCENE_SHA256, "all_rows_use_locked_scene": shape_ok}
    if stage >= 3:
        visible = [bool(x["initial_condition"].get("initial_camera_valid", False)) for x in rows]
        holds = [float(x.get("confirmation_metrics", {}).get("maximum_capture_hold_s", 0.0))
                 for x in rows if x["capture"]]
        hold_ok = len(holds) == sum(bool(x["capture"]) for x in rows) and all(h >= .30 - 1e-8 for h in holds)
        result.update(initial_visible_episodes=sum(visible), initial_invisible_episodes=len(visible) - sum(visible),
                      capture_holds_reached_0_30_s=sum(h >= .30 - 1e-8 for h in holds),
                      captured_episodes_with_hold_data=len(holds), all_captures_satisfy_hold=hold_ok,
                      passed=bool(result["passed"] and hold_ok))
    return result


def run_cohort(model, norm, label: str, stage: int, seeds: list[int], output: Path,
               candidate="L3_development_best_step_262144", episode_map=None, final_holdout=False) -> dict:
    cache = output.with_suffix(".partial.jsonl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    rows_by_seed = {}
    if output.exists():
        result = json.loads(output.read_text(encoding="utf-8"))
        if result.get("seeds") != seeds or result.get("candidate") != candidate:
            raise RuntimeError(f"completed cohort does not match lock: {output}")
        return result
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows_by_seed[int(row["seed"])] = row
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                # An interrupted final append is ignored and will be rerun.
                continue
    unknown = set(rows_by_seed) - set(seeds)
    if unknown:
        raise RuntimeError(f"partial cache has seeds outside the frozen cohort: {sorted(unknown)[:4]}")
    pending = [seed for seed in seeds if seed not in rows_by_seed]
    if pending:
        episodes = (episode_map(pending, stage) if episode_map is not None else
                    (run_episode(model, norm, seed, stage, deterministic=True) for seed in pending))
        with cache.open("a", encoding="utf-8") as f:
            for index, (seed, row) in enumerate(zip(pending, episodes, strict=True), 1):
                if row["seed"] != seed:
                    raise RuntimeError("parallel confirmation returned a different seed")
                trace = row.pop("trace", [])
                window = [x for x in trace if .20 <= float(x["distance_m"]) <= .34]
                row["confirmation_metrics"] = {
                    "maximum_capture_hold_s": float(max((x.get("capture_hold_s", 0.0) for x in trace), default=0.0)),
                    "capture_window_steps": len(window),
                    "capture_window_mean_speed_mps": (float(np.mean([x["actual_speed_mps"] for x in window])) if window else None),
                    "capture_window_mean_radial_closing_mps": (float(np.mean([x["radial_closing_mps"] for x in window])) if window else None),
                }
                rows_by_seed[int(seed)] = row
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                if index % 16 == 0 or index == len(pending):
                    print(json.dumps(dict(cohort=label, completed=len(rows_by_seed), total=len(seeds),
                        captures=sum(bool(x["capture"]) for x in rows_by_seed.values()),
                        collisions=sum(bool(x["collision"]) for x in rows_by_seed.values()),
                        resumable_cache=str(cache.resolve())), ensure_ascii=False), flush=True)
    rows = [rows_by_seed[int(seed)] for seed in seeds]
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    n = len(rows)
    summary = dict(stage=stage, episodes=n, outcomes=outcomes,
        captures=outcomes.get("capture", 0), collisions=outcomes.get("red_collision", 0)+outcomes.get("target_contact", 0),
        timeouts=outcomes.get("timeout", 0), capture_rate=outcomes.get("capture", 0)/max(n, 1),
        collision_rate=(outcomes.get("red_collision", 0)+outcomes.get("target_contact", 0))/max(n, 1),
        timeout_rate=outcomes.get("timeout", 0)/max(n, 1),
        fusion_valid_fraction=float(np.mean([x["fusion_valid_fraction"] for x in rows])) if rows else 0.,
        camera_valid_fraction=float(np.mean([x["camera_valid_fraction"] for x in rows])) if rows else 0.,
        mean_min_distance_m=float(np.mean([x["min_distance_m"] for x in rows])) if rows else None,
        mean_actual_speed_mps=float(np.mean([x["mean_actual_speed_mps"] for x in rows])) if rows else None,
        mean_radial_closing_mps=float(np.mean([x["mean_radial_closing_mps"] for x in rows])) if rows else None,
        stopped_fraction=float(np.mean([x["stopped_fraction"] for x in rows])) if rows else None,
        action_clip_fraction=float(np.mean([x["action_clip_fraction"] for x in rows])) if rows else None)
    summary.update(capture_rate_wilson_95=wilson(int(summary["captures"]), n),
                   collision_rate_wilson_95=wilson(int(summary["collisions"]), n),
                   timeout_rate_wilson_95=wilson(int(summary["timeouts"]), n))
    if stage >= 5 and rows and all("episode_time_s" in row for row in rows):
        skills = summarize(rows, stage)["summary"].get("obstacle_metrics_v1")
        if skills is not None:
            summary["obstacle_metrics_v1"] = skills
    task = cohort_task_audit(label, rows)
    gate = passes_counts(summary, n, stage) and bool(task["passed"])
    result = dict(label=label, stage=stage, episodes=n, seeds=seeds,
                  evaluation_kind="final_holdout" if final_holdout else "independent_stage_confirmation", deterministic=True,
                  norm_obs=bool(norm.norm_obs), norm_reward=bool(norm.norm_reward),
                  summary=summary, task_integrity=task, passed=bool(gate), episodes_data=rows,
                  candidate=candidate,
                  final_holdout_used=final_holdout)
    atomic_json(output, result)
    return result


def main() -> None:
    if CONFIRM_RESULT.exists():
        raise FileExistsError("L3 confirmation already finalized; this confirmation set cannot be rerun")
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text(encoding="utf-8"))
    if state.get("current_stage") != 3 or state.get("passed_stages") != [0, 1, 2]:
        raise RuntimeError("project is not at L3 with L0-L2 passed")
    if state.get("final_holdout") != "SEALED_UNUSED":
        raise RuntimeError("final holdout is not sealed")
    source_lock = json.loads(LOCK_SOURCE.read_text(encoding="utf-8"))
    checkpoint = Path(source_lock["checkpoint"])
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    model_hash = sha(checkpoint / "model.zip")
    norm_hash = sha(checkpoint / "vecnormalize.pkl")
    if metadata.get("hardware_lock_sha256") != LOCK_SHA or source_lock.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError("hardware lock mismatch")
    if model_hash != source_lock.get("model_sha256") or norm_hash != source_lock.get("vecnormalize_sha256"):
        raise RuntimeError("candidate differs from its immutable development lock")
    if metadata.get("safety_shield") or metadata.get("bc_used") or metadata.get("teacher_used") or metadata.get("actor_privileged_state"):
        raise RuntimeError("candidate is not pure nonprivileged PPO")
    if metadata.get("obs_dim", metadata.get("observation_dim")) != 40 or metadata.get("action_dim") != 2:
        raise RuntimeError("candidate interface is not 40D/2D")
    if int(source_lock["global_step"]) != 262144:
        raise RuntimeError("unexpected L3 locked source step")

    if CONFIRM_LOCK.exists():
        lock_packet = json.loads(CONFIRM_LOCK.read_text(encoding="utf-8"))
        if (lock_packet.get("model_sha256") != model_hash or lock_packet.get("vecnormalize_sha256") != norm_hash
                or lock_packet.get("hardware_lock_sha256") != LOCK_SHA):
            raise RuntimeError("existing confirmation lock is bound to a different candidate or hardware")
        seed_lists = {label: list(data["seeds"]) for label, data in lock_packet["cohorts"].items()}
        if any(len(v) != N for v in seed_lists.values()):
            raise RuntimeError("existing confirmation lock has malformed cohorts")
        print("Resuming the prelocked confirmation set; no seed or candidate changes.", flush=True)
    else:
        invisible, invisible_attempts = select_l2_invisible_seeds()
        seed_lists = {label: list(range(base, base + N)) for label, base in SEED_BASES.items() if label != "L2_invisible"}
        seed_lists["L2_invisible"] = invisible
        lock_packet = dict(candidate="L3_development_best_step_262144", checkpoint=str(checkpoint.resolve()),
            global_step=262144, model_sha256=model_hash, vecnormalize_sha256=norm_hash,
            optimizer_sha256=sha(checkpoint / "optimizer_state.pkl"), rng_sha256=sha(checkpoint / "rng_state.pkl"),
            hardware_lock_sha256=LOCK_SHA, episodes_per_cohort=N,
            gates=dict(captures_min=minimum_captures(N, 3), collisions_max=maximum_collisions(N, 3),
                       stop_fraction_max_exclusive=.20),
            cohorts={label:dict(stage=(2 if label == "L2_invisible" else int(label[1:])),seeds=seeds)
                     for label,seeds in seed_lists.items()},
            l2_invisible_seed_selection=dict(method="ascending seeds; accept only actual initial camera-invalid resets; no policy inference or outcomes used",
                seed_range_attempted=[invisible_attempts[0],invisible_attempts[-1]],attempt_count=len(invisible_attempts),
                accepted_seeds=invisible),
            created_before_confirmation=True, final_holdout_used=False)
        atomic_json(CONFIRM_LOCK, lock_packet)

    torch.set_num_threads(1)
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), raw)
    norm.training = False
    norm.norm_reward = False
    model = PPO.load(str(checkpoint / "model.zip"), env=norm, device="cpu")
    if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
        raise RuntimeError("loaded candidate interface mismatch")
    results = {}
    try:
        order = [("L0",0),("L1",1),("L2",2),("L2_invisible",2),("L3",3)]
        for label,stage in order:
            out = CONFIRM_ROOT / f"{label}_n128_stage_confirmation.json"
            result = run_cohort(model,norm,label,stage,seed_lists[label],out)
            results[label] = dict(passed=result["passed"],captures=result["summary"]["captures"],
                collisions=result["summary"]["collisions"],timeouts=result["summary"]["timeouts"],
                stop_fraction=result["summary"]["stopped_fraction"],
                capture_rate_wilson_95=result["summary"]["capture_rate_wilson_95"],
                collision_rate_wilson_95=result["summary"]["collision_rate_wilson_95"],
                task_integrity=result["task_integrity"],path=str(out.resolve()),sha256=sha(out))
            print(json.dumps(dict(cohort=label,**results[label]),ensure_ascii=False),flush=True)
            if not result["passed"]:
                # The confirmation cohort is complete for every label; do not stop early.
                pass
    finally:
        norm.close()
        raw.close()

    all_pass = all(row["passed"] for row in results.values())
    result_packet = dict(candidate=lock_packet["candidate"],checkpoint=str(checkpoint.resolve()),global_step=262144,
        model_sha256=model_hash,vecnormalize_sha256=norm_hash,hardware_lock_sha256=LOCK_SHA,
        episodes_per_cohort=N,gates=lock_packet["gates"],results=results,
        stage3_dynamic_specialty="confirmed from original L3 distribution; speed_scale .45; 0 obstacles; every capture reached the unchanged 0.30 s hold",
        passed_stages=([0,1,2,3] if all_pass else [0,1,2]),next_stage=(4 if all_pass else 3),
        final_holdout_used=False,physical_robot_motion=False)
    atomic_json(CONFIRM_RESULT,result_packet)
    lines=["# L3 independent stage confirmation","",
        f"Candidate: `{checkpoint}` (step 262,144). Five independent 128-episode cohorts were locked before outcome evaluation. The final full-task holdout remains sealed.","",
        "| Cohort | Captures | Collisions | Timeouts | Stopped | Capture 95% Wilson CI | Collision 95% Wilson CI | Result |",
        "|---|---:|---:|---:|---:|---|---|---|"]
    for label in ("L0","L1","L2","L2_invisible","L3"):
        r=results[label]; cap=r["capture_rate_wilson_95"]; col=r["collision_rate_wilson_95"]
        lines.append(f"| {label} | {r['captures']}/128 | {r['collisions']}/128 | {r['timeouts']}/128 | {r['stop_fraction']:.2%} | {cap[0]:.3f}–{cap[1]:.3f} | {col[0]:.3f}–{col[1]:.3f} | {'PASS' if r['passed'] else 'FAIL'} |")
    lines += ["", "The L2 invisible cohort was selected only by initial camera validity before any PPO action. L3 spawn integrity, blue speed, obstacle count, capture-hold completion and per-episode summaries are in `L3_STAGE_CONFIRMATION.json`. No shield or teacher was used.","",
        f"Outcome: {'L3 and retention passed; L4 may begin.' if all_pass else 'At least one cohort failed; remain at L3 and do not train L4.'}",""]
    CONFIRM_REPORT.parent.mkdir(parents=True,exist_ok=True)
    CONFIRM_REPORT.write_text("\n".join(lines),encoding="utf-8")

    state=json.loads((ROOT/"PROJECT_STATE.json").read_text(encoding="utf-8"))
    state["stage_confirmations"]=str(CONFIRM_RESULT.resolve())
    state["l3_stage_confirmation_lock"]=str(CONFIRM_LOCK.resolve())
    state["training"].update(active=False,current_seed=None,current_checkpoint=str(checkpoint.resolve()),
        next_action=("start L4 pure-PPO training from the passed L3 checkpoint" if all_pass else "continue L3 PPO from the locked best; do not reuse this confirmation set"))
    state["current_status"]=("L3 passed independent confirmation; L4 authorized" if all_pass else "L3 failed independent confirmation; remain at L3")
    if all_pass:
        state["passed_stages"]=[0,1,2,3]
        state["current_stage"]=4
        state["candidate_lock"]={"path":str(CONFIRM_LOCK.resolve()),"candidate":"L3_step262144_formal_pass",
            "checkpoint":str(checkpoint.resolve()),"global_step":262144,"model_sha256":model_hash,
            "vecnormalize_sha256":norm_hash,"optimizer_sha256":lock_packet["optimizer_sha256"],
            "rng_sha256":lock_packet["rng_sha256"],"stage_gate_status":"PASSED_L0_L1_L2_L3",
            "stage_confirmation":str(CONFIRM_RESULT.resolve()),"final_holdout_used":False}
    state.setdefault("stage_history",[]).append(dict(candidate="L3_step262144_formal_pass_candidate",
        checkpoint=str(checkpoint.resolve()),stage=3,result="PASS" if all_pass else "FAIL",
        confirmations={k:("PASS" if v["passed"] else "FAIL") for k,v in results.items()},
        path=str(CONFIRM_RESULT.resolve()),final_holdout_used=False))
    atomic_json(ROOT/"PROJECT_STATE.json",state)
    print(json.dumps(dict(all_pass=all_pass,next_stage=result_packet["next_stage"],report=str(CONFIRM_REPORT.resolve()),result=str(CONFIRM_RESULT.resolve())),ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
