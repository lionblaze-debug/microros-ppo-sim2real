"""Open the 200-episode final cohort only after the full curriculum is confirmed."""
from __future__ import annotations

import json
import secrets
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from algorithm_v23.deployment.export_torchscript import export
from project_autonomy.acceptance import minimum_captures, maximum_collisions
from project_autonomy.evaluate_locked_checkpoint_retention import _worker_episode, _worker_init
from project_autonomy.l3_stage_confirmation import LOCK_SHA, ROOT, atomic_json, run_cohort, sha
from envs.obstacle_policy import OBSTACLE_SHAPE_POLICY_SHA256, SCENE_SHA256


def main():
    state_path = ROOT / "PROJECT_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    progression=list(map(int,state.get("progression_stages",state.get("passed_stages",[]))))
    if progression != list(range(8)) or state["training"]["active"]:
        raise RuntimeError("final holdout requires formal course passes or explicit waivers through L0-L7")
    candidate = state["candidate_lock"]
    checkpoint = Path(candidate["checkpoint"])
    confirmation = json.loads(Path(candidate["stage_confirmation"]).read_text(encoding="utf-8"))
    if (not confirmation["passed"] or confirmation["checkpoint"] != str(checkpoint)
            or sha(ROOT / "outputs/hardware_v11/final_hardware_lock.json") != LOCK_SHA):
        raise RuntimeError("L7 candidate or hardware lock verification failed")
    identities = {key: sha(checkpoint / name) for key, name in (
        ("model_sha256", "model.zip"), ("vecnormalize_sha256", "vecnormalize.pkl"))}
    if (candidate.get("obstacle_shape_policy_sha256") != OBSTACLE_SHAPE_POLICY_SHA256
            or candidate.get("scene_xml_sha256") != SCENE_SHA256):
        raise RuntimeError("final candidate scene does not match the locked square-obstacle configuration")
    if any(candidate.get(key) != value for key, value in identities.items()):
        raise RuntimeError("model/normalizer no longer matches the L7 lock")
    out = ROOT / "outputs/project_autonomy/final_holdout"
    lock_file, result = out / "LOCK.json", out / "L7_n200.json"
    identity = dict(checkpoint=str(checkpoint), hardware_lock_sha256=LOCK_SHA,
                    obstacle_shape_policy_sha256=OBSTACLE_SHAPE_POLICY_SHA256, scene_xml_sha256=SCENE_SHA256,
                    captures_min=minimum_captures(200, 7, "holdout"),
                    collisions_max=maximum_collisions(200, 7, "holdout"), **identities)
    if lock_file.exists():
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        if any(lock.get(key) != value for key, value in identity.items()):
            raise RuntimeError("the final holdout is already bound to another checkpoint")
    else:
        if state["final_holdout"] != "SEALED_UNUSED":
            raise RuntimeError("the final holdout has already been opened")
        base = 1_950_000_000 + secrets.randbelow(20_000_000)
        lock = dict(**identity, seeds=list(range(base, base + 200)), locked_before_evaluation=True)
        atomic_json(lock_file, lock)
    state["final_holdout"] = "OPENED_LOCKED_CANDIDATE"
    atomic_json(state_path, state)
    with ProcessPoolExecutor(4, initializer=_worker_init, initargs=(checkpoint, 7)) as pool:
        def episode_map(seeds, stage):
            return pool.map(_worker_episode, ((seed, stage) for seed in seeds))
        row = run_cohort(None, SimpleNamespace(norm_obs=True, norm_reward=False), "L7", 7, lock["seeds"],
                         result, identities["model_sha256"], episode_map, final_holdout=True)
    state["final_holdout"] = "COMPLETED_PASS" if row["passed"] else "COMPLETED_FAIL"
    state["final_holdout_result"] = str(result)
    atomic_json(state_path, state)
    if row["passed"] and not (out / "deployment/export_manifest.json").is_file():
        export(checkpoint, out / "deployment")
    if row["passed"]:
        deployment = out / "deployment"
        model_path = deployment / "model.zip"
        if not model_path.exists():
            shutil.copy2(checkpoint / "model.zip", model_path)
        if sha(model_path) != identities["model_sha256"]:
            raise RuntimeError("delivered model differs from the locked L7 model")
        demo_path = deployment / "show_L7.ps1"
        demo_path.write_text(
            'param([string]$Python = "E:\\Anaconda\\envs\\rl_gpu\\python.exe")\n'
            '$ErrorActionPreference = "Stop"\n'
            'Push-Location (Join-Path $PSScriptRoot "..\\..\\..\\..")\n'
            'try {\n'
            '    & $Python -m algorithm_v19.viewer --model $PSScriptRoot --level 7 --random --loop\n'
            '    if ($LASTEXITCODE) { throw "MuJoCo viewer exited with $LASTEXITCODE" }\n'
            '} finally { Pop-Location }\n',
            encoding="utf-8")
        manifest_path = deployment / "export_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"].update({p.name: sha(p) for p in (model_path, demo_path)})
        atomic_json(manifest_path, manifest)
    print(json.dumps(row["summary"]), flush=True)
    return row["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
