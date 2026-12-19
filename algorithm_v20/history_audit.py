"""Read-only audit of v1.9 PPO checkpoints, rollouts, and curriculum exposure."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv, STAGES

ROOT = Path(__file__).resolve().parents[1]
V19 = ROOT / "outputs" / "algorithm_v19"
OUT = ROOT / "outputs" / "algorithm_v20"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def aggregate_rollouts(path, start_step=None, end_step=None):
    rows = read_json(path)
    totals = {}
    blocks = []
    for row in rows:
        step = int(row.get("step", 0))
        if start_step is not None and step <= start_step:
            continue
        if end_step is not None and step > end_step:
            continue
        rollout = row.get("rollout", {})
        counts = {}
        for worker in rollout.get("worker_stage_steps", []):
            for stage, value in worker.items():
                counts[str(stage)] = counts.get(str(stage), 0) + int(value)
        for stage, value in counts.items():
            totals[stage] = totals.get(stage, 0) + value
        if counts:
            blocks.append(dict(step=step, counts=counts, total=sum(counts.values()),
                               stage=int(row.get("stage_at_checkpoint", row.get("current_stage", 0))),
                               ppo_metrics=row.get("ppo_metrics", {}),
                               action_distribution=row.get("action_distribution"),
                               action_log_std=row.get("action_log_std"),
                               screen=row.get("screen_dev"), retention=row.get("retention_screen")))
    total = sum(totals.values())
    return dict(counts=totals, total_steps=total,
                fractions={k: v / total for k, v in totals.items()} if total else {}, blocks=blocks)


def checkpoint_summary(name, folder):
    folder = Path(folder)
    model_path, norm_path = folder / "model.zip", folder / "vecnormalize.pkl"
    model = PPO.load(model_path, device="cpu")
    optimizer = model.policy.optimizer
    state = optimizer.state_dict()
    steps = []
    for row in state.get("state", {}).values():
        val = row.get("step")
        if val is not None:
            steps.append(float(val.item() if hasattr(val, "item") else val))
    dummy = DummyVecEnv([lambda: Monitor(ProgressivePPOEnv(fixed_stage=0))])
    norm = VecNormalize.load(norm_path, dummy)
    obs_rms = getattr(norm, "obs_rms", None)
    obs = dict(count=float(obs_rms.count), mean=np.asarray(obs_rms.mean).tolist(),
               variance=np.asarray(obs_rms.var).tolist()) if obs_rms is not None else None
    with zipfile.ZipFile(model_path) as archive:
        members = archive.namelist()
    result = dict(name=name, path=str(folder), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        vecnormalize_sha256=hashlib.sha256(norm_path.read_bytes()).hexdigest(),
        num_timesteps=int(model.num_timesteps), n_updates=int(model._n_updates),
        optimizer_class=type(optimizer).__name__, optimizer_state_entries=len(state.get("state", {})),
        optimizer_steps=dict(min=min(steps) if steps else None, max=max(steps) if steps else None),
        optimizer_group_lrs=[float(group["lr"]) for group in optimizer.param_groups],
        learning_rate_at_progress_1=float(model.lr_schedule(1.0)),
        action_log_std=model.policy.log_std.detach().cpu().numpy().reshape(-1).tolist(),
        action_std=np.exp(model.policy.log_std.detach().cpu().numpy()).reshape(-1).tolist(),
        vecnormalize=dict(training=bool(norm.training), norm_obs=bool(norm.norm_obs),
                          norm_reward=bool(norm.norm_reward), obs_rms=obs),
        model_archive_members=members)
    norm.close()
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {}
    for seed in (919201, 919301, 919401):
        path = V19 / "formal" / f"seed_{seed}" / "training_history.json"
        runs[str(seed)] = aggregate_rollouts(path)
    formal = aggregate_rollouts(V19 / "formal" / "seed_919201" / "training_history.json")
    formal_stage1 = aggregate_rollouts(V19 / "formal" / "seed_919201" / "training_history.json",
                                       start_step=57344)
    extension = aggregate_rollouts(V19 / "extensions" / "seed_919201_to_131072" / "training_history.json")
    stage1_rows = [r for r in extension["blocks"] if r["stage"] == 1]
    history = read_json(V19 / "formal" / "seed_919201" / "training_history.json")
    cumulative = [json.dumps(r.get("cumulative_worker_stage_steps"), sort_keys=True)
                 for r in history if r.get("cumulative_worker_stage_steps")]
    alias_suspected = len(cumulative) > 1 and len(set(cumulative)) == 1

    checkpoints = [
        ("seed919201_L0_best_49152", V19 / "best_model"),
        ("seed919301_representative_8192", V19 / "formal" / "seed_919301" / "step_0008192"),
        ("seed919401_representative_32768", V19 / "formal" / "seed_919401" / "step_0032768"),
        ("seed919201_L1_extension_131072", V19 / "extensions" / "seed_919201_to_131072" / "step_0131072"),
    ]
    checkpoint_data = [checkpoint_summary(name, path) for name, path in checkpoints]
    pack = dict(version="algorithm_v20_history_audit", hardware_lock_sha256=
        "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959",
        holdout_used=False, stage_configuration={str(k): dict(v) for k, v in STAGES.items()},
        formal_step_mix_by_seed=runs, seed919201_formal=formal,
        seed919201_after_level1_promotion=formal_stage1,
        seed919201_extension=extension,
        historical_cumulative_logging_alias_suspected=alias_suspected,
        historical_episode_spawn_coverage="checkpoint worker snapshots only; not per-episode telemetry",
        checkpoint_state=checkpoint_data,
        rollback_record_present=(V19 / "formal" / "seed_919201" / "rollback_record.json").exists(),
        limitations=[
            "v1.9 did not save per-step reward-component sums or every reset's spawn/camera/velocity state.",
            "The v1.9 cumulative_worker_stage_steps field aliases one mutable list across history rows; derive actual exposure from each rollout.worker_stage_steps instead.",
            "SB3 checkpoints preserve PPO policy/optimizer and the paired VecNormalize, but not the live MuJoCo state or worker RNG progression; resumed branches start fresh environments and are not bitwise trajectory continuations.",
        ])
    (OUT / "HISTORICAL_AUDIT.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(OUT / "HISTORICAL_AUDIT.json"),
                      "formal_stage1": formal_stage1["fractions"],
                      "extension_mix": extension["fractions"],
                      "cumulative_alias_suspected": alias_suspected,
                      "checkpoint_optimizer_entries": {c["name"]: c["optimizer_state_entries"] for c in checkpoint_data}},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
