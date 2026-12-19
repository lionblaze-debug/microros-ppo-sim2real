from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PYTHON = Path(r"E:\Anaconda\envs\rl_gpu\python.exe")
SOURCE = ROOT / "source_checkpoint" / "step_000794624"
BASELINE = ROOT / "baseline" / "L6_static_target_step794624_confirmation_L6_n128.json"
OUT = ROOT / "outputs" / "algorithm_l6_optimization"
STATUS = OUT / "monitor" / "LIVE_STATUS.txt"
STATE = ROOT / "PROJECT_STATE.json"
LOCK = OUT / "manager.lock"
DEV_SEED_BASE = 3680006000  # first 64 seeds of the previously completed 128-set
CONFIRM_SEED_BASE = 3690006000  # fresh independent confirmation cohort
GATE_DEV = (52, 12)
GATE_128 = (103, 25)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def status(phase: str, detail: str, child_pid: int | None = None, extra: str = ""):
    text = [
        "MicroROS-PPO L6 static-target independent optimization",
        f"updated_local={datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"manager_pid={os.getpid()}",
        f"phase={phase}",
        f"child_pid={child_pid if child_pid is not None else 'none'}",
        f"detail={detail}",
        "source_project=D:\\codex\\MicroROS-PPO (read-only)",
        f"source_checkpoint={SOURCE}",
        f"source_step={json.loads((SOURCE / 'metadata.json').read_text(encoding='utf-8')).get('global_step')}",
        "hardware_lock_sha256=a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959",
        "actor_interface=40D observation / 2D action / 20Hz; PPO only; target stationary from L3; holdout sealed",
    ]
    if extra:
        text.append(extra)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text("\n".join(text) + "\n", encoding="utf-8")


def env_for(variant: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(ROOT),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PROJECT_AUTONOMY_TARGET_STATIONARY": "1",
        "PROJECT_AUTONOMY_L6_TARGET_STATIONARY": "1",
        "PROJECT_AUTONOMY_SCREEN_N": "4",
        "PROJECT_AUTONOMY_EXPLORATION_FORK": "",
        "L6_OPTIMIZATION_CANDIDATE": variant,
    })
    for name in (
        "PROJECT_AUTONOMY_L6_EXPLORE_REWARD", "PROJECT_AUTONOMY_L6_LAST_SEEN_REWARD",
        "PROJECT_AUTONOMY_L6_OBSTACLE_COST", "PROJECT_AUTONOMY_L6_SPIN_COST",
        "PROJECT_AUTONOMY_L6_LIDAR_POTENTIAL", "PROJECT_AUTONOMY_L6_FUSED_APPROACH_POTENTIAL",
        "PROJECT_AUTONOMY_L6_REACQUISITION_EVENT",
    ):
        env.pop(name, None)
    if variant == "A_lidar_clearance_potential":
        env["PROJECT_AUTONOMY_L6_LIDAR_POTENTIAL"] = "0.12"
        env["PROJECT_AUTONOMY_L6_LIDAR_MARGIN_M"] = "0.30"
    elif variant == "B_sensor_capture_efficiency":
        env["PROJECT_AUTONOMY_L6_FUSED_APPROACH_POTENTIAL"] = "0.30"
        env["PROJECT_AUTONOMY_L6_REACQUISITION_EVENT"] = "0.35"
        env["PROJECT_AUTONOMY_L6_REACQUISITION_MIN_LOSS_S"] = "0.50"
        env["PROJECT_AUTONOMY_L6_REACQUISITION_EVENT_CAP"] = "2"
    elif variant == "AB_sensor_combination":
        env["PROJECT_AUTONOMY_L6_LIDAR_POTENTIAL"] = "0.12"
        env["PROJECT_AUTONOMY_L6_LIDAR_MARGIN_M"] = "0.30"
        env["PROJECT_AUTONOMY_L6_FUSED_APPROACH_POTENTIAL"] = "0.30"
        env["PROJECT_AUTONOMY_L6_REACQUISITION_EVENT"] = "0.35"
        env["PROJECT_AUTONOMY_L6_REACQUISITION_MIN_LOSS_S"] = "0.50"
        env["PROJECT_AUTONOMY_L6_REACQUISITION_EVENT_CAP"] = "2"
    else:
        raise ValueError(variant)
    return env


def run_child(label: str, argv: list[str], env: dict[str, str], log: Path, timeout_s=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log.open("w", encoding="utf-8", buffering=1) as f:
        proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        status(label, f"running: {' '.join(map(str, argv))}", proc.pid, f"log={log}")
        while proc.poll() is None:
            if timeout_s is not None and time.time() - start > timeout_s:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise TimeoutError(f"{label} exceeded {timeout_s}s; see {log}")
            status(label, f"running; elapsed_s={int(time.time()-start)}", proc.pid, f"log={log}")
            time.sleep(10)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} exited {proc.returncode}; see {log}")
    return {"pid": proc.pid, "exit_code": proc.returncode, "elapsed_s": round(time.time()-start, 2), "log": str(log)}


def train_variant(variant: str, tag: str):
    run_id = f"v34_{tag}_from794624_s2433604"
    command = [str(PYTHON), "-u", str(ROOT / "project_autonomy" / "train_stage.py"),
        "--source", str(SOURCE), "--resume", str(SOURCE), "--stage", "6",
        "--passed", "0", "1", "2", "3", "4", "5", "--steps", "32768",
        "--seed", "2433604", "--run-id", run_id, "--current-workers", "4",
        "--historical-screen-interval-blocks", "999999"]
    run = ROOT / "outputs" / "project_autonomy" / "training" / "L6" / run_id
    result = run_child(f"training_{tag}", command, env_for(variant), OUT / "logs" / f"{tag}_train.log")
    checkpoints = sorted((run / "checkpoints").glob("step_*"), key=lambda p: int(p.name.split("_")[-1]))
    if not checkpoints:
        raise RuntimeError(f"no saved checkpoint for {tag}")
    ckpt = checkpoints[-1]
    if int(json.loads((ckpt / "metadata.json").read_text(encoding="utf-8")).get("global_step", -1)) != 827392:
        raise RuntimeError(f"{tag} final global step mismatch at {ckpt}")
    result["checkpoint"] = str(ckpt)
    result["step"] = 827392
    return result


def eval_checkpoint(label: str, checkpoint: str, n: int, seed: int):
    outfile = OUT / "evaluations" / f"{label}_L6_n{n}_seed{seed}.json"
    command = [str(PYTHON), "-u", str(ROOT / "algorithm_v23" / "evaluate_checkpoint.py"),
        "--checkpoint", checkpoint, "--stage", "6", "--episodes", str(n),
        "--seed-base", str(seed), "--output", str(outfile)]
    run_child(f"evaluation_{label}", command, env_for("A_lidar_clearance_potential"),
              OUT / "logs" / f"{label}_eval.log")
    result = json.loads(outfile.read_text(encoding="utf-8"))
    return result


def counts(result):
    s = result["summary"]
    return {"episodes": int(s["episodes"]), "captures": int(s["captures"]),
        "collisions": int(s["collisions"]), "timeouts": int(s["timeouts"]),
        "capture_rate": float(s["capture_rate"]), "collision_rate": float(s["collision_rate"]),
        "stopped_fraction": float(s.get("stopped_fraction", 0.0)),
        "obstacle_collisions": int(s.get("obstacle_metrics_v1", {}).get("obstacle_collisions", 0)),
        "boundary_collisions": int(s.get("obstacle_metrics_v1", {}).get("boundary_collisions", 0)),
        "active_avoidance": s.get("obstacle_metrics_v1", {}).get("active_avoidance"),
        "reacquisition": s.get("obstacle_metrics_v1", {}).get("reacquisition")}


def paired_baseline_counts():
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    rows = [x for x in data["episodes_data"] if DEV_SEED_BASE <= int(x["seed"]) < DEV_SEED_BASE + 64]
    if len(rows) != 64 or [int(x["seed"]) for x in rows] != list(range(DEV_SEED_BASE, DEV_SEED_BASE+64)):
        raise RuntimeError("stored 128 baseline does not contain the exact 64-seed development cohort")
    return {"episodes": 64, "captures": sum(bool(x["capture"]) for x in rows),
        "collisions": sum(bool(x["collision"]) for x in rows),
        "timeouts": sum(bool(x["timeout"]) for x in rows), "source": str(BASELINE),
        "paired_seed_base": DEV_SEED_BASE, "reuse": "first 64 episodes of the pre-existing independent 128 evaluation"}


def effective(candidate: dict, baseline: dict) -> bool:
    return (candidate["captures"] >= baseline["captures"]
            and candidate["collisions"] <= baseline["collisions"]
            and candidate["timeouts"] <= baseline["timeouts"]
            and candidate["stopped_fraction"] < 0.20
            and (candidate["captures"] > baseline["captures"]
                 or candidate["collisions"] < baseline["collisions"]
                 or candidate["timeouts"] < baseline["timeouts"]))


def preflight():
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from project_autonomy.env import ProjectAutonomyEnv
    meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959":
        raise RuntimeError("source hardware lock mismatch")
    for variant in ("A_lidar_clearance_potential", "B_sensor_capture_efficiency"):
        envvars = env_for(variant)
        old = os.environ.copy()
        try:
            os.environ.update(envvars)
            env = ProjectAutonomyEnv(worker_id=0, fixed_stage=6)
            obs, _ = env.reset(seed=3700001001)
            if obs.shape != (40,) or env.action_space.shape != (2,):
                raise RuntimeError("actor interface changed during preflight")
            assert not getattr(env, "l6_reward_config", {}).get("actor_input_changed", True)
            assert not getattr(env, "l6_reward_config", {}).get("action_override", True)
            test_action = np.zeros(2, dtype=np.float32)
            before = test_action.copy()
            obs2, reward, term, trunc, info = env.step(test_action)
            if not np.array_equal(test_action, before) or obs2.shape != (40,) or not np.isfinite(reward):
                raise RuntimeError("reward wrapper changed action or emitted invalid observation/reward")
            if env.l6_reward_config["lidar_clearance_potential_coef"] > 0 and "lidar_clearance_potential" not in info["reward_terms"]:
                raise RuntimeError("A reward term missing")
            if env.l6_reward_config["reacquisition_event_reward"] > 0 and "sensor_reacquisition_event" not in info["reward_terms"]:
                raise RuntimeError("B reward term missing")
            env.close()
        finally:
            os.environ.clear(); os.environ.update(old)
    return {"actor_input": [40], "action": [2], "control_hz": 20,
        "reward_path_only": True, "action_override": False, "hardware_lock_sha256": meta["hardware_lock_sha256"],
        "source_model_sha256": sha(SOURCE / "model.zip"),
        "source_vecnormalize_sha256": sha(SOURCE / "vecnormalize.pkl"),
        "source_optimizer_sha256": sha(SOURCE / "optimizer_state.pkl"),
        "A": "LiDAR scan ranges plus locked red footprint; target return exclusion only when camera+fusion are fresh",
        "B": "fresh camera+fusion, fused relative position and sensor ages; no simulator target state"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        raise RuntimeError(f"manager lock exists; refusing duplicate manager: {LOCK}")
    LOCK.write_text(json.dumps({"pid": os.getpid(), "started": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    try:
        source_meta = json.loads((SOURCE / "metadata.json").read_text(encoding="utf-8"))
        baseline128 = json.loads(BASELINE.read_text(encoding="utf-8"))
        if source_meta.get("global_step") != 794624 or baseline128["summary"]["captures"] != 100:
            raise RuntimeError("unexpected source checkpoint or baseline evidence")
        pre = preflight()
        write_json(OUT / "preflight.json", pre)
        baseline = paired_baseline_counts()
        report = {"source_checkpoint": str(SOURCE), "source_step": 794624,
            "source_hashes": {n: sha(SOURCE/n) for n in ("model.zip", "vecnormalize.pkl", "optimizer_state.pkl", "rng_state.pkl")},
            "hardware_lock_sha256": source_meta["hardware_lock_sha256"],
            "actor_interface": "40D/2D/20Hz", "target_policy": "stationary", "holdout_used": False,
            "baseline128": counts(baseline128), "paired_baseline64": baseline,
            "candidate_budget_each": 32768, "candidates": {}}
        write_json(OUT / "experiment_state.json", report)
        for variant, tag in (("A_lidar_clearance_potential", "A_lidar"),
                             ("B_sensor_capture_efficiency", "B_capture")):
            status("training", f"starting {variant}; 32768 PPO transitions; source remains untouched")
            trained = train_variant(variant, tag)
            result = eval_checkpoint(tag, trained["checkpoint"], 64, DEV_SEED_BASE)
            metric = counts(result)
            metric.update({"checkpoint": trained["checkpoint"], "training": trained,
                "model_sha256": result["model_sha256"], "vecnormalize_sha256": result["vecnormalize_sha256"],
                "effective_vs_paired_baseline": effective(metric, baseline),
                "development_gate": metric["captures"] >= GATE_DEV[0] and metric["collisions"] <= GATE_DEV[1]
                    and metric["stopped_fraction"] < 0.20})
            report["candidates"][tag] = metric
            write_json(OUT / "experiment_state.json", report)
            if metric["development_gate"]:
                status("independent_128", f"{tag} met 64 development gate; running fresh 128 evaluation", extra=f"checkpoint={trained['checkpoint']}")
                formal = eval_checkpoint(f"{tag}_independent128", trained["checkpoint"], 128, CONFIRM_SEED_BASE)
                formal_metric = counts(formal)
                formal_metric.update({"seed_base": CONFIRM_SEED_BASE,
                    "independent_confirmation_role": True,
                    "gate_pass": formal_metric["captures"] >= GATE_128[0]
                        and formal_metric["collisions"] <= GATE_128[1]
                        and formal_metric["stopped_fraction"] < 0.20})
                report["candidates"][tag]["independent128"] = formal_metric
                write_json(OUT / "experiment_state.json", report)
                if formal_metric["gate_pass"]:
                    report["decision"] = f"L6 independent 128 evaluation passed for {tag}; prior-course retention and L7 were not run by this bounded L6 study."
                    status("L6_pass_pending_retention", report["decision"], extra=f"checkpoint={trained['checkpoint']}")
                    break
                else:
                    report["decision"] = f"{tag} failed independent 128 gate; no confirmation-set tuning. Continue with the other predeclared candidate only."
                    status("candidate_rejected_128", report["decision"])
        results = report.get("candidates", {})
        good = [k for k,v in results.items() if v.get("effective_vs_paired_baseline")]
        if "decision" not in report:
            if not good:
                report["decision"] = "A and B did not show jointly effective paired development improvement; both rejected; no combined candidate or unbounded extension."
                status("stopped_no_effective_candidate", report["decision"])
            elif len(good) == 2:
                report["decision"] = "Both isolated factors improved against the same paired 64 baseline; a single predeclared combined AB candidate is justified (32,768-step cap) but not run automatically by this manager build."
                status("stopped_candidate_selection", report["decision"])
            else:
                report["decision"] = f"Only {good[0]} showed a paired improvement but did not reach the 64-episode gate; retained as best candidate, no repetition beyond budget."
                status("stopped_candidate_selection", report["decision"])
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_json(OUT / "experiment_state.json", report)
        (OUT / "RESULTS.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        STATUS.write_text(STATUS.read_text(encoding="utf-8") + f"\nfinal_decision={report['decision']}\n", encoding="utf-8")
    except Exception as exc:
        payload = {"status": "error", "error_type": type(exc).__name__, "error": str(exc),
            "time": datetime.now(timezone.utc).isoformat(), "holdout_used": False}
        write_json(OUT / "manager_error.json", payload)
        status("stopped_error", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            LOCK.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
