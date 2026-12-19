"""Paired dev evaluation of PPO checkpoints along one training lineage.

Unlike compare_trained_checkpoint_pair.py, this intentionally permits unequal
training lengths. Results are a checkpoint-trajectory comparison, not an
equal-budget ablation and never a formal confirmation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

from algorithm_v19.evaluate import evaluate
from project_autonomy.compare_trained_checkpoint_pair import load_candidate, digest


def wilson(k: int, n: int):
    if n <= 0:
        return [None, None]
    z = NormalDist().inv_cdf(.975)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1-p) / n + z*z/(4*n*n)) / den
    return [max(0., mid-half), min(1., mid+half)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--early", type=Path, required=True)
    ap.add_argument("--later", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--stage-episodes", nargs="+", required=True, metavar="STAGE=COUNT")
    args = ap.parse_args()
    counts = {}
    for item in args.stage_episodes:
        stage, count = item.split("=", 1)
        counts[int(stage.removeprefix("L"))] = int(count)
    if 3 not in counts or any(s not in range(4) or n < 1 for s, n in counts.items()):
        raise SystemExit("provide positive counts for stages 0..3 and include L3")

    loaded = {}
    for label, path in (("early", args.early), ("later", args.later)):
        cpath, meta, model, norm, dummy = load_candidate(path)
        loaded[label] = (cpath, meta, model, norm, dummy)
        print(json.dumps({"loaded": label, "checkpoint": str(cpath),
                          "global_step": int(model.num_timesteps)}, ensure_ascii=False), flush=True)

    stages = sorted(counts)
    packets = {}
    for stage in stages:
        n = counts[stage]
        seed0 = args.seed_base + stage * 1000
        seeds = list(range(seed0, seed0+n))
        for label, (cpath, meta, model, norm, _dummy) in loaded.items():
            result = evaluate(model, norm, seeds, stage, deterministic=True)
            summary = result["summary"]
            summary["capture_rate_wilson_95"] = wilson(summary["captures"], n)
            summary["collision_rate_wilson_95"] = wilson(summary["collisions"], n)
            summary["timeout_rate_wilson_95"] = wilson(summary["timeouts"], n)
            for ep in result["episodes"]:
                window = [row for row in ep["trace"] if .20 <= row["distance_m"] <= .34]
                ep["capture_window_mean_radial_closing_mps"] = (
                    sum(row["radial_closing_mps"] for row in window)/len(window)
                    if window else None)
                ep["capture_window_max_hold_s"] = max(
                    (row["capture_hold_s"] for row in window), default=0.)
            packet = {"candidate": label, "checkpoint": str(cpath),
                      "global_step": int(model.num_timesteps),
                      "model_sha256": digest(cpath/"model.zip"),
                      "vecnormalize_sha256": digest(cpath/"vecnormalize.pkl"),
                      "stage": stage, "episodes": n, "seed_base": seed0,
                      "seeds": seeds, "deterministic": True,
                      "evaluation_kind": "development_checkpoint_trajectory",
                      "final_holdout_used": False, **result}
            packets[(label, stage)] = packet
            print(json.dumps({"candidate": label, "stage": stage,
                              **summary}, ensure_ascii=False), flush=True)

    paired = {}
    for stage in stages:
        a, b = packets[("early", stage)], packets[("later", stage)]
        ae, be = a["episodes"], b["episodes"]
        if [x["seed"] for x in ae] != [x["seed"] for x in be]:
            raise RuntimeError("paired episode seeds differ")
        n = counts[stage]
        paired[str(stage)] = {
            "episodes": n,
            "early": a["summary"], "later": b["summary"],
            "capture_to_collision": sum(x["capture"] and y["collision"] for x,y in zip(ae,be)),
            "collision_to_capture": sum(x["collision"] and y["capture"] for x,y in zip(ae,be)),
            "capture_to_timeout": sum(x["capture"] and y["timeout"] for x,y in zip(ae,be)),
            "timeout_to_capture": sum(x["timeout"] and y["capture"] for x,y in zip(ae,be)),
            "mean_speed_delta_later_minus_early": sum(y["mean_actual_speed_mps"]-x["mean_actual_speed_mps"] for x,y in zip(ae,be))/n,
            "mean_capture_window_closing_delta_later_minus_early": _window_delta(ae,be),
            "mean_stopped_fraction_delta_later_minus_early": sum(y["stopped_fraction"]-x["stopped_fraction"] for x,y in zip(ae,be))/n,
        }
    summary = {
        "comparison_type": "paired_checkpoint_trajectory_unequal_training_budget",
        "early_checkpoint": str(loaded["early"][0]),
        "later_checkpoint": str(loaded["later"][0]),
        "early_global_step": int(loaded["early"][2].num_timesteps),
        "later_global_step": int(loaded["later"][2].num_timesteps),
        "development_seed_base": args.seed_base,
        "episodes_per_stage": {str(k): v for k,v in counts.items()},
        "paired_results": paired,
        "final_holdout_used": False,
        "formal_confirmation": False,
    }
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for (label, stage), packet in packets.items():
        (out/f"{label}_L{stage}.json").write_text(
            json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out/"PAIRED_TRAJECTORY_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for _path, _meta, _model, norm, dummy in loaded.values():
        norm.close(); dummy.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def _window_delta(a, b):
    def mean(rows):
        xs = [r["capture_window_mean_radial_closing_mps"] for r in rows
              if r["capture_window_mean_radial_closing_mps"] is not None]
        return sum(xs)/len(xs) if xs else None
    x, y = mean(a), mean(b)
    return None if x is None or y is None else y-x


if __name__ == "__main__":
    main()
