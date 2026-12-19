"""Score causal range trends and look for ambiguities in recorded L3 observations."""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.l3_stage_confirmation import atomic_json


def estimate(row):
    position = np.asarray(row["obs"][24:26])
    velocity = np.asarray(row["obs"][26:28])
    distance = float(np.linalg.norm(position))
    return distance, -float(np.dot(position, velocity)) / max(distance, 1e-9)


def truth(row):
    relative = np.asarray(row["blue_xy_m"]) - np.asarray(row["red_xy_m"])
    return -float(np.dot(relative, row["relative_velocity_world_mps"])) / max(np.linalg.norm(relative), 1e-9)


def turning_error(cases):
    result = []
    for case in cases:
        trace = case["baseline"]["trace"][:-1]
        for i in range(4, len(trace) - 4):
            current = np.asarray(trace[i]["blue_velocity_world_mps"])
            previous = np.asarray(trace[i - 4]["blue_velocity_world_mps"])
            speeds = np.linalg.norm(current), np.linalg.norm(previous)
            if min(speeds) < .05 or current @ previous / np.prod(speeds) > np.cos(np.pi / 6):
                continue
            for lag in (0, 2, 4):
                row = trace[i + lag]
                if row["fusion_valid"]:
                    _, radial = estimate(row)
                    result.append((lag, abs(radial - truth(row))))
    return {f"{lag * .05:.2f}s": {"steps": len(values), "radial_mae_mps": mean(values)}
            for lag in (0, 2, 4)
            for values in [[error for offset, error in result if offset == lag]]}


def samples(case):
    history = deque()
    last_sample = -1.
    result = []
    trace = case["baseline"]["trace"][:-1]
    for index, row in enumerate(trace):
        t = row["time_s"]
        age = row["fusion_age_s"]
        distance, radial = estimate(row)
        while history and t - history[0][0] > .35 + 1e-6:
            history.popleft()
        stamp = t - age
        if row["fusion_valid"] and stamp > last_sample + 1e-5:
            history.append((t, distance))
            last_sample = stamp
        if row["distance_true_m"] > .55:
            continue
        trend = None
        if len(history) >= 3 and t - history[-1][0] <= .10 + 1e-6:
            a = np.asarray(history)
            centered = a[:, 0] - a[:, 0].mean()
            trend = -float(centered @ a[:, 1] / (centered @ centered))
        if age >= .55 - 1e-5:
            distance, radial = None, None
        heading_change = None
        if index >= 4:
            current = np.asarray(row["blue_velocity_world_mps"])
            previous = np.asarray(trace[index - 4]["blue_velocity_world_mps"])
            scale = np.linalg.norm(current) * np.linalg.norm(previous)
            if min(np.linalg.norm(current), np.linalg.norm(previous)) >= .05:
                heading_change = float(np.degrees(np.arccos(np.clip(current @ previous / scale, -1., 1.))))
        result.append(dict(seed=case["seed"], t=t, trend=trend, radial=radial, truth=truth(row),
                           error_m=None if distance is None else distance - row["distance_true_m"],
                           distance_m=row["distance_true_m"], obs=row["obs"], heading_change_deg=heading_change,
                           source="fresh" if row["fusion_valid"] else "historical" if distance is not None else "expired"))
    return result


def metrics(rows):
    matched = [x for x in rows if x["trend"] is not None and x["radial"] is not None]
    return dict(
        near_steps=len(rows),
        source_counts={k: sum(r["source"] == k for r in rows) for k in ("fresh", "historical", "expired")},
        mean_signed_error_m={k: mean([r["error_m"] for r in rows if r["source"] == k])
                             for k in ("fresh", "historical")},
        trend_comparison_steps=len(matched),
        mean_absolute_radial_error_mps=mean([abs(r["radial"] - r["truth"]) for r in matched]),
        mean_absolute_trend_error_mps=mean([abs(r["trend"] - r["truth"]) for r in matched]),
        heading_change_slices={
            label: dict(steps=len(group), mean_absolute_radial_error_mps=mean([abs(r["radial"] - r["truth"]) for r in group]))
            for label, turned in (("under_30_degrees_in_0_2s", False), ("at_least_30_degrees_in_0_2s", True))
            for group in [[r for r in rows if r["heading_change_deg"] is not None and r["radial"] is not None
                           and (r["heading_change_deg"] >= 30.) == turned]]
        },
    )


def mean(values):
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    raw = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    try:
        norm = VecNormalize.load(str(Path(audit["checkpoint"]) / "vecnormalize.pkl"), raw)
        near = {"contact": [], "capture": []}
        for case in audit["cases"]:
            key = "capture" if case["baseline"]["capture"] else "contact"
            near[key].extend(samples(case))
        neighbors = []
        if all(near.values()):
            control = norm.normalize_obs(np.asarray([r["obs"] for r in near["capture"]], dtype=np.float32))
            for row in near["contact"]:
                obs = norm.normalize_obs(np.asarray(row["obs"], dtype=np.float32))
                delta = np.sqrt(np.mean((control - obs) ** 2, axis=1))
                i = int(np.argmin(delta))
                other = near["capture"][i]
                neighbors.append(dict(normalized_obs_rmse=float(delta[i]), contact_seed=row["seed"],
                                      capture_seed=other["seed"], contact_time_s=row["t"], capture_time_s=other["t"],
                                      absolute_true_closing_gap_mps=abs(row["truth"] - other["truth"]),
                                      absolute_true_range_gap_m=abs(row["distance_m"] - other["distance_m"])))
        neighbors.sort(key=lambda row: row["normalized_obs_rmse"])
        atomic_json(args.output, dict(audit=str(args.audit), metrics={k: metrics(v) for k, v in near.items()},
            whole_episode_turning_fusion_errors=turning_error(audit["cases"]),
            nearest_cross_outcome_observations=neighbors[:20], final_holdout_used=False,
            trend="Least-squares range slope across distinct delivered fused updates in the prior 0.35 s"))
    finally:
        raw.close()


if __name__ == "__main__":
    main()
