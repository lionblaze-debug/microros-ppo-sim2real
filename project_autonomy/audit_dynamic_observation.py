"""Audit L3 contact traces offline using development seeds only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.diagnose_l3_contacts import load, run_episode
from project_autonomy.l3_stage_confirmation import atomic_json, sha


class DiagnosticEnv(ProgressivePPOEnv):
    def __init__(self):
        super().__init__(fixed_stage=3)
        self.samples = []
        self.stop_at = None
        self.probe_action = np.zeros(2, dtype=np.float32)

    def step(self, action):
        if self.stop_at is not None and len(self.samples) >= self.stop_at:
            action = self.probe_action
        out = super().step(action)
        now = self.tick * self.dt
        self.samples.append({
            "obs": out[0].tolist(),
            "sample_age_s": {
                name: max(0., now - float(packet.sample_timestamp))
                for name in ("scan", "camera", "imu", "odom")
                if (packet := self.clock.latest.get(name)) is not None and packet.valid
            },
        })
        return out


def errors(rows):
    fused = [r for r in rows if r["fusion_valid"]]
    radial_errors, range_errors = [], []
    for r in fused:
        estimated = np.asarray(r["target_estimate_relative_xy_m"])
        estimated_velocity = np.asarray(r["target_estimate_relative_velocity_xy_mps"])
        actual = np.asarray(r["blue_xy_m"]) - np.asarray(r["red_xy_m"])
        radial_est = -np.dot(estimated, estimated_velocity) / max(np.linalg.norm(estimated), 1e-9)
        radial_true = -np.dot(actual, r["relative_velocity_world_mps"]) / max(np.linalg.norm(actual), 1e-9)
        r.update(radial_estimate_mps=float(radial_est), radial_truth_mps=float(radial_true))
        radial_errors.append(float(radial_est - radial_true))
        range_errors.append(float(np.linalg.norm(estimated) - np.linalg.norm(actual)))
    return dict(steps=len(rows), fused_steps=len(fused), range_signed_errors_m=range_errors,
                radial_signed_errors_mps=radial_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_eval", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture-controls", type=int, default=0)
    parser.add_argument("--directional-probes", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    evidence = json.loads(args.development_eval.read_text(encoding="utf-8"))
    if (evidence.get("evaluation_kind") not in ("fresh_development_only", "development_only")
            or evidence.get("final_holdout_used") is not False or evidence.get("stage") != 3):
        raise ValueError("requires fresh development evaluation")
    path, _, _, norm, model = load(evidence["checkpoint"])
    if (sha(path / "model.zip") != evidence.get("candidate_model_sha256", evidence.get("model_sha256"))
            or sha(path / "vecnormalize.pkl") != evidence.get("candidate_vecnormalize_sha256", evidence.get("vecnormalize_sha256"))):
        raise RuntimeError("development evidence does not match the checkpoint")
    env = DiagnosticEnv()
    cases = []
    try:
        episodes = evidence["episodes_data"] if "episodes_data" in evidence else evidence["episodes"]
        collisions = [item for item in episodes if item["collision"]]
        controls = [item for item in episodes if item["capture"]]
        if args.capture_controls and controls:
            indices = np.linspace(0, len(controls) - 1, min(len(controls), args.capture_controls), dtype=int)
            collisions += [controls[i] for i in indices]
        for item in collisions:
            env.samples.clear()
            env.stop_at = None
            baseline = run_episode("PPO", env, norm, model, item["seed"])
            if baseline["outcome"] != item["outcome"] or baseline["steps"] != item["steps"]:
                raise RuntimeError(f"nonreproducible baseline seed {item['seed']}")
            for row, sensors in zip(baseline["trace"], env.samples, strict=True):
                row.update(sensors)
            window = [row for row in baseline["trace"][:-1] if row["distance_true_m"] <= .55]
            stats = errors(window)
            probes = []
            options = [(lead, (0., 0.)) for lead in (2, 4, 8)]
            if args.directional_probes:
                options += [(8, action) for action in ((-1., 0.), (0., -1.), (0., 1.))]
            for lead, command in (options if item["collision"] else ()):
                env.samples.clear()
                env.stop_at = max(0, baseline["steps"] - lead)
                env.probe_action = np.asarray(command, dtype=np.float32)
                probe = run_episode("offline_diagnostic_override", env, norm, model, item["seed"])
                probes.append(dict(lead_steps=lead, action=command, outcome=probe["outcome"], steps=probe["steps"],
                                   contact_within_original_window=probe["collision"] and probe["steps"] <= baseline["steps"]))
            cases.append(dict(seed=item["seed"], baseline=baseline, near_field=stats, stop_probes=probes))
            print(f"seed {item['seed']} {item['outcome']} fused {stats['fused_steps']}/{stats['steps']}", flush=True)
    finally:
        env.close()
        norm.close()
    atomic_json(args.output, dict(checkpoint=str(path), development_source=str(args.development_eval),
                                 cases=cases, final_holdout_used=False,
                                 stop_probe_limit="A stop that still contacts does not rule out another feasible action."))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
