"""Create a correctly labelled report for the L3 capture-step reward ablation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/project_autonomy"
PAIR = OUT / "capture_valid_reward_rate10_paired_eval_seed4000000"
STANDARD = ROOT / "outputs/project_autonomy/training/L3/L3_standard_same_start262144_16k/checkpoints/step_000278528"
CANDIDATE = ROOT / "outputs/project_autonomy/training/L3/L3_valid_capture_step_rate10_from262144_16k/checkpoints/step_000278528"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(label: str, stage: int):
    p = PAIR / f"{label}_L{stage}_n64_seed{4_000_000 + stage*1000}.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    return raw["summary"], raw["episodes"]


def main():
    base_meta = json.loads((STANDARD / "metadata.json").read_text(encoding="utf-8"))
    cand_meta = json.loads((CANDIDATE / "metadata.json").read_text(encoding="utf-8"))
    base_cfg = json.loads((STANDARD.parent.parent / "run_config.json").read_text(encoding="utf-8"))
    cand_cfg = json.loads((CANDIDATE.parent.parent / "run_config.json").read_text(encoding="utf-8"))
    if base_cfg["source_checkpoint"] != cand_cfg["source_checkpoint"]:
        raise RuntimeError("ablation branches do not share the same source")
    if base_cfg["additional_steps_requested"] != cand_cfg["additional_steps_requested"]:
        raise RuntimeError("ablation branches do not have equal PPO budgets")
    if cand_cfg.get("capture_valid_step_reward_rate") != 10.0:
        raise RuntimeError("capture-valid-step rate is not 10 units/s")

    stages = {}
    pooled = {"base": {"captures": 0, "collisions": 0, "timeouts": 0},
              "candidate": {"captures": 0, "collisions": 0, "timeouts": 0}}
    for stage in range(4):
        a, ar = load("standard", stage)
        b, br = load("bounded", stage)  # raw comparator uses a legacy arm label
        discordance = {
            "base_capture_candidate_collision": sum(x["capture"] and y["collision"] for x, y in zip(ar, br)),
            "base_collision_candidate_capture": sum(x["collision"] and y["capture"] for x, y in zip(ar, br)),
            "base_capture_candidate_timeout": sum(x["capture"] and y["timeout"] for x, y in zip(ar, br)),
            "base_timeout_candidate_capture": sum(x["timeout"] and y["capture"] for x, y in zip(ar, br)),
            "base_capture_candidate_capture": sum(x["capture"] and y["capture"] for x, y in zip(ar, br)),
            "both_collision": sum(x["collision"] and y["collision"] for x, y in zip(ar, br)),
        }
        stages[str(stage)] = {
            "episodes": 64,
            "base": a,
            "capture_valid_step_reward_rate10": b,
            "paired_discordance": discordance,
            "paired_mean_delta_candidate_minus_base": {
                "actual_speed_mps": b["mean_actual_speed_mps"] - a["mean_actual_speed_mps"],
                "radial_closing_mps": b["mean_radial_closing_mps"] - a["mean_radial_closing_mps"],
                "stopped_fraction": b["stopped_fraction"] - a["stopped_fraction"],
            },
        }
        for key, summary in (("base", a), ("candidate", b)):
            for metric in pooled[key]:
                pooled[key][metric] += int(summary[metric])

    rollout = json.loads((CANDIDATE / "rollout_audit.json").read_text(encoding="utf-8"))
    result = {
        "experiment": "L3 capture-valid-step reward rate 10 per second",
        "status": "DEVELOPMENT_ABLATION_COMPLETE_CANDIDATE_NOT_SELECTED",
        "hardware_lock_sha256": base_meta["hardware_lock_sha256"],
        "stage": 3,
        "source_checkpoint": base_cfg["source_checkpoint"],
        "source_model_sha256": base_meta["source_info"]["source_model_sha256"],
        "training_seed": cand_cfg["training_seed"],
        "additional_ppo_steps_per_arm": base_cfg["additional_steps_requested"],
        "training_action_distribution": "unbounded_diagonal_gaussian_with_env_clipping",
        "reward_difference": {"base": "original reward", "candidate": "original reward + 10/s for each nonterminal L3 info.follow step", "evaluation_reward": "original; bonus disabled"},
        "candidate_capture_valid_step_reward_sum_latest_rollout": rollout.get("reward_component_sums", {}).get("capture_valid_step", 0.0),
        "paired_dev_seed_base": 4_000_000,
        "episodes_per_candidate_per_stage": 64,
        "stages": stages,
        "pooled_diagnostic_only": pooled,
        "base_checkpoint": str(STANDARD),
        "base_model_sha256": sha(STANDARD / "model.zip"),
        "base_vecnormalize_sha256": sha(STANDARD / "vecnormalize.pkl"),
        "candidate_checkpoint": str(CANDIDATE),
        "candidate_model_sha256": sha(CANDIDATE / "model.zip"),
        "candidate_vecnormalize_sha256": sha(CANDIDATE / "vecnormalize.pkl"),
        "code_sha256": {p: sha(ROOT / p) for p in ("project_autonomy/env.py", "project_autonomy/train_stage.py")},
        "final_holdout_used": False,
    }
    (OUT / "L3_CAPTURE_VALID_STEP_REWARD_ABLATION.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    l3 = stages["3"]
    l1 = stages["1"]
    text = f"""# L3 capture-valid-step reward ablation

## Setup

Both arms started from the same checkpoint at global step {base_meta['source_info'].get('source_checkpoint', 'unknown')} and used the same {base_cfg['additional_steps_requested']:,}-transition PPO budget, seed {cand_cfg['training_seed']}, worker allocation, Standard PPO action distribution, 40D observation, 2D action, original task and paired VecNormalize lineage. The candidate added only a training reward of 10 reward units per second for a nonterminal L3 step where the environment's original `info.follow` flag was true. That flag requires the unchanged capture distance and radial-closing limits plus positive approach progress. Evaluation used the original environment reward. The final holdout remained sealed.

The generic paired-evaluation utility stores its second-arm label as `bounded`; the checkpoint metadata and run configuration identify this arm as the capture-valid-step reward candidate. This report relabels it explicitly without changing raw evaluation files.

## Paired development results

| Course | Standard PPO captures / collisions / timeouts | Capture-step reward captures / collisions / timeouts | Candidate minus base: mean closing speed | Stop-fraction change |
|---|---:|---:|---:|---:|
| L0 | {stages['0']['base']['captures']}/64 / {stages['0']['base']['collisions']} / {stages['0']['base']['timeouts']} | {stages['0']['capture_valid_step_reward_rate10']['captures']}/64 / {stages['0']['capture_valid_step_reward_rate10']['collisions']} / {stages['0']['capture_valid_step_reward_rate10']['timeouts']} | {stages['0']['paired_mean_delta_candidate_minus_base']['radial_closing_mps']:+.3f} m/s | {stages['0']['paired_mean_delta_candidate_minus_base']['stopped_fraction']:+.3f} |
| L1 | {l1['base']['captures']}/64 / {l1['base']['collisions']} / {l1['base']['timeouts']} | {l1['capture_valid_step_reward_rate10']['captures']}/64 / {l1['capture_valid_step_reward_rate10']['collisions']} / {l1['capture_valid_step_reward_rate10']['timeouts']} | {l1['paired_mean_delta_candidate_minus_base']['radial_closing_mps']:+.3f} m/s | {l1['paired_mean_delta_candidate_minus_base']['stopped_fraction']:+.3f} |
| L2 | {stages['2']['base']['captures']}/64 / {stages['2']['base']['collisions']} / {stages['2']['base']['timeouts']} | {stages['2']['capture_valid_step_reward_rate10']['captures']}/64 / {stages['2']['capture_valid_step_reward_rate10']['collisions']} / {stages['2']['capture_valid_step_reward_rate10']['timeouts']} | {stages['2']['paired_mean_delta_candidate_minus_base']['radial_closing_mps']:+.3f} m/s | {stages['2']['paired_mean_delta_candidate_minus_base']['stopped_fraction']:+.3f} |
| L3 | {l3['base']['captures']}/64 / {l3['base']['collisions']} / {l3['base']['timeouts']} | {l3['capture_valid_step_reward_rate10']['captures']}/64 / {l3['capture_valid_step_reward_rate10']['collisions']} / {l3['capture_valid_step_reward_rate10']['timeouts']} | {l3['paired_mean_delta_candidate_minus_base']['radial_closing_mps']:+.3f} m/s | {l3['paired_mean_delta_candidate_minus_base']['stopped_fraction']:+.3f} |

On L3, the candidate changed the paired total by one episode: {l3['capture_valid_step_reward_rate10']['captures']}/64 captures and {l3['capture_valid_step_reward_rate10']['collisions']}/64 target contacts versus {l3['base']['captures']}/64 and {l3['base']['collisions']}/64. The paired discordant outcomes were {l3['paired_discordance']['base_capture_candidate_collision']} base-capture-to-candidate-collision and {l3['paired_discordance']['base_collision_candidate_capture']} base-collision-to-candidate-capture. Mean radial closing speed increased by {l3['paired_mean_delta_candidate_minus_base']['radial_closing_mps']:+.3f} m/s, so the result does not support the proposed safe-approach mechanism. L1 timeouts rose from {l1['base']['timeouts']} to {l1['capture_valid_step_reward_rate10']['timeouts']}.

The candidate's latest training rollout recorded {result['candidate_capture_valid_step_reward_sum_latest_rollout']:.1f} added reward units. Its 16-episode L3 screen ended at 14/16 captures and 2/16 contacts, versus 15/16 and 1/16 for the paired standard arm; those screens were exploratory only.

## Decision

Do not retain or extend this reward candidate. Although the 64-episode L3 development result is one episode better, the discordant outcomes are balanced within sampling noise, approach speed moved in the wrong direction, and L1 timeouts increased. Neither arm passes L3's collision gate. Keep the locked 262,144-step development candidate as the current best checkpoint and L3 as pending. No stage confirmation or final holdout was used.
"""
    (OUT / "L3_CAPTURE_VALID_STEP_REWARD_ABLATION.md").write_text(text, encoding="utf-8")
    print(json.dumps({"json": str(OUT / "L3_CAPTURE_VALID_STEP_REWARD_ABLATION.json"),
                      "markdown": str(OUT / "L3_CAPTURE_VALID_STEP_REWARD_ABLATION.md"),
                      "L3_base": l3["base"], "L3_candidate": l3["capture_valid_step_reward_rate10"],
                      "L1_timeouts_base": l1["base"]["timeouts"],
                      "L1_timeouts_candidate": l1["capture_valid_step_reward_rate10"]["timeouts"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
