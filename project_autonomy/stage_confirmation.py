"""Lock, evaluate, and register independent L0-L2 confirmation for one PPO checkpoint.

The final full-task holdout is intentionally not opened by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from project_autonomy.acceptance import minimum_captures, maximum_collisions, passes_counts
from statistics import NormalDist

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from algorithm_v19.evaluate import run_episode
from project_autonomy.frozen_candidate_screen import ROOT, LOCK_SHA, ci


AUTONOMY = ROOT / "outputs/project_autonomy"
LOCK_PATH = AUTONOMY / "L2_STAGE_LOCK.json"
OUT = AUTONOMY / "stage_confirmations/L2_step155648"
CHECKPOINT = ROOT / "outputs/project_autonomy/training/L2/L2_seed2433001_resume002/checkpoints/step_000155648"
HISTORY = ROOT / "outputs/project_autonomy/training/L2/L2_seed2433001_resume002/training_history.json"
BASES = {0: 2_900_000, 1: 2_901_000, 2: 2_902_000}
INVISIBLE_SEARCH_BASE = 2_920_000
N = 128


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def verify_candidate(checkpoint: Path) -> dict:
    meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError("candidate hardware-lock hash mismatch")
    if meta.get("safety_shield") or meta.get("bc_used") or meta.get("teacher_used") or meta.get("actor_privileged_state"):
        raise RuntimeError("candidate is not pure non-privileged PPO")
    if int(meta.get("obs_dim", -1)) != 40 or int(meta.get("action_dim", -1)) != 2:
        raise RuntimeError("candidate interface is not 40D/2D")
    model_hash, norm_hash = sha(checkpoint / "model.zip"), sha(checkpoint / "vecnormalize.pkl")
    if meta.get("file_sha256", {}).get("model.zip") != model_hash or meta.get("file_sha256", {}).get("vecnormalize.pkl") != norm_hash:
        raise RuntimeError("checkpoint payload hashes do not match its metadata")
    return dict(checkpoint=str(checkpoint), global_step=int(meta["global_step"]),
                model_sha256=model_hash, vecnormalize_sha256=norm_hash,
                optimizer_sha256=sha(checkpoint / "optimizer_state.pkl"),
                rng_sha256=sha(checkpoint / "rng_state.pkl"), hardware_lock_sha256=LOCK_SHA)


def select_invisible_seeds() -> list[int]:
    env = ProgressivePPOEnv(fixed_stage=2)
    result = []
    try:
        for seed in range(INVISIBLE_SEARCH_BASE, INVISIBLE_SEARCH_BASE + 2048):
            _, _ = env.reset(seed=seed)
            if not bool(env.spawn_record.get("initial_visible", True)):
                result.append(seed)
                if len(result) == N:
                    break
    finally:
        env.close()
    if len(result) != N:
        raise RuntimeError("could not prepare 128 initial-invisible scenarios")
    return result


def lock_candidate() -> dict:
    if LOCK_PATH.exists():
        raise FileExistsError(f"candidate lock already exists: {LOCK_PATH}")
    evidence = verify_candidate(CHECKPOINT)
    rows = json.loads(HISTORY.read_text(encoding="utf-8"))
    recent = rows[-4:]
    if len(recent) != 4 or [int(r["global_step"]) for r in recent] != [131072, 139264, 147456, 155648]:
        raise RuntimeError("candidate lacks the expected four adjacent development checkpoints")
    for row in recent:
        for stage in (0, 1, 2):
            summary = row["evaluations"][str(stage)]["summary"]
            if not passes_counts(summary,16):
                raise RuntimeError(f"unstable development screen at step {row['global_step']} L{stage}")
    invisible = select_invisible_seeds()
    if len(set(invisible)) != N:
        raise RuntimeError("duplicate initial-invisible seeds")
    lock = dict(
        schema_version=1,
        candidate="L2_step155648_purePPO",
        **evidence,
        observation_dim=40,
        action_dim=2,
        deterministic=True,
        norm_obs=True,
        norm_reward=False,
        confirmation_episodes_per_course=N,
        confirmation_seed_bases={str(k): v for k, v in BASES.items()},
        initial_invisible_l2_seed_search_base=INVISIBLE_SEARCH_BASE,
        initial_invisible_l2_seeds=invisible,
        development_stability_steps=[int(r["global_step"]) for r in recent],
        development_stability_episodes_per_course=16,
        gates=dict(min_captures=minimum_captures(N), max_collisions=maximum_collisions(N), stop_fraction_lt=0.20,
                   apply_to_initial_invisible_l2_subset=True),
        locked_before_confirmation=True,
        final_holdout_used=False,
    )
    atomic_json(LOCK_PATH, lock)
    print(json.dumps({"locked": lock["candidate"], "checkpoint": lock["checkpoint"],
                      "global_step": lock["global_step"], "L2_invisible_seed_count": len(invisible),
                      "lock": str(LOCK_PATH)}, ensure_ascii=False), flush=True)
    return lock


def lock() -> dict:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"create the immutable confirmation lock first: {LOCK_PATH}")
    lock_data = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    now = verify_candidate(Path(lock_data["checkpoint"]))
    for key in ("model_sha256", "vecnormalize_sha256", "optimizer_sha256", "rng_sha256", "hardware_lock_sha256"):
        if now[key] != lock_data[key]:
            raise RuntimeError(f"candidate changed after lock: {key}")
    return lock_data


def aggregate(rows: list[dict], stage: int, subset: str) -> dict:
    outcomes = {}
    for row in rows:
        outcome = str(row["outcome"])
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    n = len(rows)
    captures = outcomes.get("capture", 0)
    collisions = outcomes.get("red_collision", 0) + outcomes.get("target_contact", 0)
    timeouts = outcomes.get("timeout", 0)
    first_camera, first_fusion = [], []
    for row in rows:
        camera = next((float(s["time_s"]) for s in row.get("trace", []) if s.get("camera_valid")), None)
        fusion = next((float(s["time_s"]) for s in row.get("trace", []) if s.get("fusion_valid")), None)
        if camera is not None:
            first_camera.append(camera)
        if fusion is not None:
            first_fusion.append(fusion)
    initial_visible_count = sum(bool(row.get("initial_condition", {}).get("initial_visible")) for row in rows)
    summary = dict(
        stage=stage,
        subset=subset,
        episodes=n,
        outcomes=outcomes,
        captures=captures,
        collisions=collisions,
        timeouts=timeouts,
        capture_rate=captures / max(1, n),
        collision_rate=collisions / max(1, n),
        timeout_rate=timeouts / max(1, n),
        capture_rate_wilson_95=ci(captures, n),
        collision_rate_wilson_95=ci(collisions, n),
        timeout_rate_wilson_95=ci(timeouts, n),
        initial_visible_episodes=initial_visible_count,
        initial_invisible_episodes=n - initial_visible_count,
        mean_first_camera_detection_s=float(np.mean(first_camera)) if first_camera else None,
        camera_reacquired_episodes=len(first_camera),
        mean_first_fusion_s=float(np.mean(first_fusion)) if first_fusion else None,
        fusion_reacquired_episodes=len(first_fusion),
        mean_min_distance_m=float(np.mean([r["min_distance_m"] for r in rows])) if rows else None,
        mean_actual_speed_mps=float(np.mean([r["mean_actual_speed_mps"] for r in rows])) if rows else None,
        mean_radial_closing_mps=float(np.mean([r["mean_radial_closing_mps"] for r in rows])) if rows else None,
        stopped_fraction=float(np.mean([r["stopped_fraction"] for r in rows])) if rows else None,
        action_clip_fraction=float(np.mean([r["action_clip_fraction"] for r in rows])) if rows else None,
    )
    return summary


def run_eval(label: str) -> Path:
    lock_data = lock()
    stage = 2 if label == "L2_invisible" else int(label[1:])
    subset = "initial_invisible" if label == "L2_invisible" else "random_course_distribution"
    if label == "L2_invisible":
        seeds = list(map(int, lock_data["initial_invisible_l2_seeds"]))
    else:
        base = int(lock_data["confirmation_seed_bases"][str(stage)])
        seeds = list(range(base, base + N))
    target = OUT / f"{label}_n128_stage_confirmation.json"
    progress_path = OUT / f"{label}_progress.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("candidate_model_sha256") != lock_data["model_sha256"] or progress.get("seeds") != seeds:
            raise RuntimeError("partial confirmation belongs to a different lock or seed list")
        rows = list(progress.get("episodes_data", []))
    else:
        rows = []
    done = {int(x["seed"]) for x in rows}
    if [int(x["seed"]) for x in rows] != seeds[:len(rows)]:
        raise RuntimeError("partial confirmation episodes are not a strict seed-prefix")

    torch.set_num_threads(1)
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=stage)])
    try:
        norm = VecNormalize.load(str(Path(lock_data["checkpoint"]) / "vecnormalize.pkl"), raw)
        norm.training = False
        norm.norm_reward = False
        model = PPO.load(str(Path(lock_data["checkpoint"]) / "model.zip"), env=norm, device="cpu")
        if int(model.num_timesteps) != int(lock_data["global_step"]):
            raise RuntimeError("loaded policy step differs from immutable candidate lock")
        for idx, seed in enumerate(seeds[len(rows):], start=len(rows) + 1):
            episode = run_episode(model, norm, seed, stage, deterministic=True)
            if label == "L2_invisible" and bool(episode["initial_condition"].get("initial_visible", True)):
                raise RuntimeError(f"seed {seed} did not produce an initial-invisible L2 scenario")
            rows.append(episode)
            if idx % 16 == 0 or idx == N:
                atomic_json(progress_path, dict(candidate=lock_data["candidate"],
                    candidate_model_sha256=lock_data["model_sha256"], stage=stage, subset=subset,
                    seeds=seeds, episodes_completed=idx, episodes_data=rows,
                    final_holdout_used=False))
                summary = aggregate(rows, stage, subset)
                print(json.dumps(dict(label=label, completed=idx, captures=summary["captures"],
                    collisions=summary["collisions"], timeouts=summary["timeouts"],
                    stopped_fraction=summary["stopped_fraction"]), ensure_ascii=False), flush=True)
        summary = aggregate(rows, stage, subset)
        packet = dict(candidate=lock_data["candidate"], checkpoint=lock_data["checkpoint"],
            global_step=lock_data["global_step"], model_sha256=lock_data["model_sha256"],
            vecnormalize_sha256=lock_data["vecnormalize_sha256"], hardware_lock_sha256=LOCK_SHA,
            stage=stage, subset=subset, episodes=N, seeds=seeds, deterministic=True,
            norm_obs=bool(norm.norm_obs), norm_reward=bool(norm.norm_reward),
            evaluation_kind="stage_confirmation", final_holdout_used=False,
            summary=summary, episodes_data=rows)
        atomic_json(target, packet)
        print(json.dumps(dict(label=label, result=summary, output=str(target)), ensure_ascii=False), flush=True)
        norm.close()
    finally:
        raw.close()
    return target


def register() -> dict:
    lock_data = lock()
    labels = ["L0", "L1", "L2", "L2_invisible"]
    results = {}
    all_pass = True
    for label in labels:
        path = OUT / f"{label}_n128_stage_confirmation.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("evaluation_kind") != "stage_confirmation" or packet.get("final_holdout_used"):
            raise RuntimeError(f"invalid confirmation type for {label}")
        if packet.get("model_sha256") != lock_data["model_sha256"] or packet.get("vecnormalize_sha256") != lock_data["vecnormalize_sha256"]:
            raise RuntimeError(f"confirmation lineage mismatch for {label}")
        s = packet["summary"]
        if packet.get("episodes") != N or s.get("episodes") != N:
            raise RuntimeError(f"{label} did not complete 128 episodes")
        if label == "L2_invisible" and s.get("initial_visible_episodes") != 0:
            raise RuntimeError("initial-invisible subset contains visible initial states")
        passed = passes_counts(s,N)
        all_pass &= passed
        results[label] = dict(status="PASS" if passed else "FAIL", captures=s["captures"],
            collisions=s["collisions"], timeouts=s["timeouts"], capture_rate=s["capture_rate"],
            collision_rate=s["collision_rate"], timeout_rate=s["timeout_rate"],
            capture_rate_wilson_95=s["capture_rate_wilson_95"],
            collision_rate_wilson_95=s["collision_rate_wilson_95"],
            timeout_rate_wilson_95=s["timeout_rate_wilson_95"],
            stop_fraction=s["stopped_fraction"], initial_visible_episodes=s["initial_visible_episodes"],
            initial_invisible_episodes=s["initial_invisible_episodes"], path=str(path), sha256=sha(path))

    payload = dict(candidate=lock_data["candidate"], checkpoint=lock_data["checkpoint"],
        global_step=lock_data["global_step"], model_sha256=lock_data["model_sha256"],
        vecnormalize_sha256=lock_data["vecnormalize_sha256"], hardware_lock_sha256=LOCK_SHA,
        episodes_per_confirmation=128, gate=lock_data["gates"], results=results,
        passed_stages=[0, 1, 2] if all_pass else [0, 1],
        next_stage=3 if all_pass else 2, final_holdout_used=False,
        physical_robot_motion=False)
    result_json = AUTONOMY / "L2_STAGE_CONFIRMATION.json"
    result_md = AUTONOMY / "L2_STAGE_CONFIRMATION.md"
    atomic_json(result_json, payload)
    lines = ["# L2 candidate independent confirmation", "",
        f"Candidate: `{lock_data['candidate']}` at `{lock_data['checkpoint']}` (global PPO step {lock_data['global_step']}).",
        "", "Each course uses 128 independent deterministic episodes and the checkpoint's paired frozen VecNormalize. L2 initial-invisible capability is checked on a separate 128-episode cohort selected only by spawn visibility, before policy outcomes are observed. The final holdout remains sealed.", "",
        "| Cohort | Captures | Collisions | Timeouts | Capture 95% Wilson CI | Collision 95% Wilson CI | Stop fraction | Result |",
        "|---|---:|---:|---:|---|---|---:|---|"]
    for label in labels:
        r = results[label]
        c = r["capture_rate_wilson_95"]; k = r["collision_rate_wilson_95"]
        lines.append(f"| {label} | {r['captures']}/128 | {r['collisions']}/128 | {r['timeouts']}/128 | {c[0]:.3f}–{c[1]:.3f} | {k[0]:.3f}–{k[1]:.3f} | {r['stop_fraction']:.2%} | {r['status']} |")
    lines += ["", f"Gate: at least {minimum_captures(N)} captures, no more than {maximum_collisions(N)} collisions, and stop fraction below 20% in every cohort. The stop threshold is an anti-parking diagnostic; full per-episode data and confidence intervals are in the JSON result.", "",
        f"Outcome: {'L2 passed; L3 may begin for this training chain.' if all_pass else 'L2 did not pass; the project remains in L2 and must diagnose/continue PPO.'}",
        "", "This is a per-checkpoint stage result, not a cross-seed stability claim and not final-task acceptance."]
    result_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    state_path = ROOT / "PROJECT_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["stage_confirmations"] = str(result_json)
    state["training"].update(active=False, current_seed=None,
        current_checkpoint=str(lock_data["checkpoint"]),
        next_action=("train L3 low-speed dynamic target; re-evaluate L0-L2 at every 8192 steps" if all_pass
                     else "diagnose L2 confirmation failure and continue L2 PPO; do not advance"))
    state["current_status"] = "L2 passed independent confirmation; L3 authorized" if all_pass else "L2 failed independent confirmation; remain at L2"
    if all_pass:
        state["passed_stages"] = [0, 1, 2]
        state["current_stage"] = 3
        state["next_stage_worker_map"] = [3, 3, 2, 1]
    state.setdefault("stage_history", []).append(dict(candidate=lock_data["candidate"],
        checkpoint=lock_data["checkpoint"], stage=2, result="PASS" if all_pass else "FAIL",
        confirmations={k: v["status"] for k, v in results.items()}, path=str(result_json),
        final_holdout_used=False))
    atomic_json(state_path, state)
    print(json.dumps({"all_pass": all_pass, "next_stage": payload["next_stage"],
                      "report": str(result_md)}, ensure_ascii=False), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("lock", "eval", "register"))
    parser.add_argument("--label", choices=("L0", "L1", "L2", "L2_invisible"))
    args = parser.parse_args()
    if args.mode == "lock":
        lock_candidate()
    elif args.mode == "eval":
        if not args.label:
            parser.error("eval requires --label")
        run_eval(args.label)
    else:
        register()


if __name__ == "__main__":
    main()
