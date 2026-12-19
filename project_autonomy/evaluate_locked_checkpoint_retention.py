"""Fresh development-only retention screen for an immutable PPO checkpoint.

Loads the policy and paired VecNormalize once, then evaluates the same checkpoint
on all requested historical courses. L2-invisible seeds are selected only from
reset-time camera-validity metadata, before policy inference.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv, STAGES
from algorithm_v19.evaluate import evaluate, run_episode, summarize
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256

ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


class StaticTargetL6EvalEnv(ProgressivePPOEnv):
    """Explicit diagnostic variant; formal L6 evaluation keeps the dynamic target."""
    def _choose_lesson(self, seed):
        rng = super()._choose_lesson(seed)
        if self.lesson_stage == 6:
            self.lesson = dict(self.lesson, stationary=True, speed_scale=0.0,
                               name="static_target_L6_diagnostic")
        return rng


class StaticTargetAllEvalEnv(ProgressivePPOEnv):
    """Forward task distribution: targets are stationary from L3 onward."""
    def _choose_lesson(self, seed):
        rng = super()._choose_lesson(seed)
        if self.lesson_stage >= 3:
            self.lesson = dict(self.lesson, stationary=True, speed_scale=0.0,
                               name=f"{self.lesson['name']}_stationary_target")
        return rng


def _env_type(stage: int, static_target_l6: bool = False, static_target_all: bool = False):
    if static_target_all and int(stage) >= 3:
        return StaticTargetAllEvalEnv
    return StaticTargetL6EvalEnv if static_target_l6 and int(stage) == 6 else ProgressivePPOEnv


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def select_invisible(n: int, seed_base: int) -> tuple[list[int], list[int]]:
    accepted, attempted = [], []
    seed = int(seed_base)
    while len(accepted) < n:
        env = ProgressivePPOEnv(fixed_stage=2)
        try:
            obs, _ = env.reset(seed=seed)
            attempted.append(seed)
            if not bool(obs[36]):
                accepted.append(seed)
        finally:
            env.close()
        seed += 1
        if seed - seed_base > 100_000:
            raise RuntimeError("initial-invisible seed selection exceeded 100k attempts")
    return accepted, attempted


def stage_integrity(rows: list[dict], label: str, static_target_l6: bool = False,
                    static_target_all: bool = False) -> dict:
    shape_ok = all(
        row["initial_condition"].get("obstacle_shape_policy_sha256") == OBSTACLE_SHAPE_POLICY_SHA256
        and row["initial_condition"].get("scene_xml_sha256") == SCENE_SHA256
        for row in rows)
    if label == "L2_invisible":
        n_visible = sum(bool(x["initial_condition"].get("initial_camera_valid", True)) for x in rows)
        return {"all_initial_camera_invalid": n_visible == 0, "initial_visible_count": n_visible,
                "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
                "scene_xml_sha256": SCENE_SHA256, "all_rows_use_locked_scene": shape_ok}
    stage = int(label[1:])
    spec = STAGES[stage]
    target_is_static = (static_target_all and stage >= 3) or (static_target_l6 and stage == 6)
    expected_stationary = bool(target_is_static) if target_is_static else bool(spec["stationary"])
    expected_speed = 0.0 if target_is_static else float(spec["speed_scale"])
    ok = []
    for row in rows:
        spawn = row["initial_condition"]
        lo, hi = spec["distance"]
        ok.append(
            int(spawn.get("obstacle_count", -1)) == int(spec["obstacles"])
            and bool(spawn.get("target_stationary")) == expected_stationary
            and abs(float(spawn.get("blue_speed_scale", -99)) - expected_speed) < 1e-9
            and lo <= float(spawn.get("distance_m", -1)) <= hi
        )
    result = {"all_spawn_parameters_match_stage": all(ok), "verified_episodes": len(ok),
              "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
              "scene_xml_sha256": SCENE_SHA256, "all_rows_use_locked_scene": shape_ok,
              "stationary_target_policy": ("all_stages_from_L3" if static_target_all else
                                            "L6_only_diagnostic" if static_target_l6 else "original_stage_policy")}
    if stage >= 3:
        holds = [max((float(x.get("capture_hold_s", 0.0)) for x in row.get("trace", [])), default=0.0)
                 for row in rows if row["capture"]]
        result["initial_visible_episodes"] = sum(bool(x["initial_condition"].get("initial_visible", False)) for x in rows)
        result["initial_invisible_episodes"] = len(rows) - result["initial_visible_episodes"]
        result["captures_with_hold_at_least_0_30s"] = sum(x >= .30 - 1e-8 for x in holds)
        result["all_captures_meet_hold"] = len(holds) == sum(bool(x["capture"]) for x in rows) and all(x >= .30 - 1e-8 for x in holds)
    return result


def _worker_init(checkpoint, stage, static_target_l6=False, static_target_all=False):
    global _worker_model, _worker_norm, _worker_env_cls
    torch.set_num_threads(1)
    _worker_env_cls = _env_type(stage, static_target_l6, static_target_all)
    raw = DummyVecEnv([lambda: _worker_env_cls(fixed_stage=stage)])
    _worker_norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), raw)
    _worker_norm.training = _worker_norm.norm_reward = False
    _worker_model = PPO.load(str(checkpoint / "model.zip"), env=_worker_norm, device="cpu")


def _worker_episode(seed_stage):
    seed, stage = seed_stage
    return run_episode(_worker_model, _worker_norm, seed, stage, deterministic=True,
                       env_cls=_worker_env_cls)


def screen(model, norm, checkpoint: Path, label: str, stage: int, seeds: list[int], output: Path,
           env_fingerprint: dict, pool=None, evaluation_kind="fresh_development_only",
           static_target_l6: bool = False, static_target_all: bool = False) -> dict:
    expected = {
        "candidate_model_sha256": sha(checkpoint / "model.zip"),
        "candidate_vecnormalize_sha256": sha(checkpoint / "vecnormalize.pkl"),
        "stage": stage,
        "label": label,
        "seeds": seeds,
        "evaluation_kind": evaluation_kind,
        "final_holdout_used": False,
        "environment_fingerprint": env_fingerprint,
    }
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"cached evaluation hash/seed mismatch: {output}")
        return saved
    if pool is None:
        result = evaluate(model, norm, seeds, stage, deterministic=True,
                          env_cls=_env_type(stage, static_target_l6, static_target_all))
    else:
        rows = list(pool.map(_worker_episode, ((seed, stage) for seed in seeds)))
        result = summarize(rows, stage)
    rows = result["episodes"]
    summary = result["summary"]
    task = stage_integrity(rows, label, static_target_l6, static_target_all)
    holds = [max((float(x.get("capture_hold_s", 0.0)) for x in row.get("trace", [])), default=0.0)
             for row in rows if row["capture"]]
    packet = {
        **expected,
        "checkpoint": str(checkpoint.resolve()),
        "global_step": int(model.num_timesteps),
        "hardware_lock_sha256": LOCK_SHA,
        "environment_fingerprint": env_fingerprint,
        "deterministic": True,
        "norm_obs": bool(norm.norm_obs),
        "norm_reward": bool(norm.norm_reward),
        "summary": summary,
        "task_integrity": task,
        "capture_hold": {
            "captured_episode_count": len(holds),
            "captures_at_or_above_0_30s": sum(x >= .30 - 1e-8 for x in holds),
            "mean_max_hold_s": float(np.mean(holds)) if holds else None,
        },
        "episodes_data": rows,
    }
    atomic_json(output, packet)
    return packet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed-base", type=int, default=7_300_000)
    parser.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--include-l2-invisible", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--kind", choices=("fresh_development_only", "training_seed_mining"),
                        default="fresh_development_only")
    parser.add_argument("--static-target-l6", action="store_true",
                        help="diagnostic only: make the L6 target stationary; not a formal dynamic-L6 result")
    parser.add_argument("--static-target-all", action="store_true",
                        help="apply the newly authorized stationary-target task distribution from L3 onward")
    args = parser.parse_args()
    if args.static_target_l6 and args.stages != [6]:
        raise RuntimeError("--static-target-l6 is diagnostic-only and requires --stages 6")
    if args.static_target_all and args.static_target_l6:
        raise RuntimeError("choose either --static-target-all or --static-target-l6")
    checkpoint = args.checkpoint.resolve()
    meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError("candidate hardware lock hash mismatch")
    if meta.get("safety_shield") or meta.get("bc_used") or meta.get("teacher_used") or meta.get("actor_privileged_state"):
        raise RuntimeError("candidate fails pure-PPO/nonprivileged provenance")
    if meta.get("obs_dim", meta.get("observation_dim")) != 40 or meta.get("action_dim") != 2:
        raise RuntimeError("candidate interface must remain 40D/2D")
    torch.set_num_threads(1)
    raw_type = _env_type(args.stages[0], args.static_target_l6, args.static_target_all)
    raw = DummyVecEnv([lambda: raw_type(fixed_stage=args.stages[0])])
    pool_context = (ProcessPoolExecutor(args.workers, initializer=_worker_init,
                                       initargs=(checkpoint, args.stages[0], args.static_target_l6,
                                                 args.static_target_all))
                    if args.workers > 1 else nullcontext())
    try:
        with pool_context as pool:
            norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), raw)
            norm.training, norm.norm_reward = False, False
            model = PPO.load(str(checkpoint / "model.zip"), env=norm, device="cpu")
            if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
                raise RuntimeError("loaded actor interface mismatch")
            env_fingerprint = {
                "stage_specs_sha256": hashlib.sha256(json.dumps(STAGES, sort_keys=True).encode()).hexdigest(),
                "env_py_sha256": sha(ROOT / "algorithm_v19/env.py"),
                "evaluate_py_sha256": sha(ROOT / "algorithm_v19/evaluate.py"),
                "static_target_l6_diagnostic": bool(args.static_target_l6),
                "static_target_all_from_L3": bool(args.static_target_all),
                "project_env_py_sha256": sha(ROOT / "project_autonomy/env.py"),
                "evaluator_py_sha256": sha(Path(__file__).resolve()),
            }
            summaries = {}
            for stage in args.stages:
                label = f"L{stage}"
                seeds = list(range(args.seed_base + stage * 1000, args.seed_base + stage * 1000 + args.episodes))
                output = args.output_dir / f"{args.name}_{label}_n{args.episodes}.json"
                packet = screen(model, norm, checkpoint, label, stage, seeds, output, env_fingerprint, pool,
                                args.kind, args.static_target_l6, args.static_target_all)
                summaries[label] = packet["summary"]
                print(json.dumps({"label": label, "summary": packet["summary"], "task_integrity": packet["task_integrity"],
                                  "output": str(output.resolve())}, ensure_ascii=False), flush=True)
            if args.include_l2_invisible:
                invisible_seeds, attempted = select_invisible(args.episodes, args.seed_base + 4_000_000)
                label, stage = "L2_invisible", 2
                output = args.output_dir / f"{args.name}_{label}_n{args.episodes}.json"
                packet = screen(model, norm, checkpoint, label, stage, invisible_seeds, output, env_fingerprint, pool, args.kind)
                packet["seed_selection"] = {"method": "reset initial camera validity only", "attempted_seed_count": len(attempted),
                                             "attempted_seed_range": [attempted[0], attempted[-1]]}
                atomic_json(output, packet)
                summaries[label] = packet["summary"]
                print(json.dumps({"label": label, "summary": packet["summary"], "task_integrity": packet["task_integrity"],
                                  "output": str(output.resolve())}, ensure_ascii=False), flush=True)
            print(json.dumps({"candidate": args.name, "checkpoint": str(checkpoint), "summaries": summaries,
                              "final_holdout_used": False}, ensure_ascii=False), flush=True)
    finally:
        norm.close()


if __name__ == "__main__":
    main()
