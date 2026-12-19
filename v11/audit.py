import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from envs.config import ROOT
from scripts.train import load_bundle
from v11.environment import CELLS, SETTINGS, ExperimentEnv

OUTPUT = ROOT/"outputs/v1.1"
OLD = ROOT/"outputs/runs/baseline_3201"


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def deterministic_action(policy, normalized):
    with torch.no_grad():
        observation, _ = policy.policy.obs_to_tensor(normalized)
        mean = policy.policy.get_distribution(observation).get_actions(deterministic=True)
        raw = mean.cpu().numpy().reshape(-1)
    return np.clip(raw, policy.action_space.low, policy.action_space.high), raw


def spell_lengths(labels):
    if not labels:
        return {}
    spells = {}
    old, n = labels[0], 1
    for label in labels[1:] + [None]:
        if label == old:
            n += 1
        else:
            spells.setdefault(old, []).append(n)
            old, n = label, 1
    return spells


def execute_episode(env, policy, norm, seed, trace=None):
    obs, reset = env.reset(seed=seed)
    rows = []
    while True:
        normalized = norm.normalize_obs(obs)
        if env.audit:
            action, raw_action = deterministic_action(policy, normalized)
        else:
            action, _ = policy.predict(normalized, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        row = info.get("audit", dict(time=env.data.time, center_m=info["distance"], fusion=bool(obs[28])))
        if env.audit:
            row["policy_mean_before_clip"] = raw_action.tolist()
            row["requested_twist"] = (action*[env.cfg["red"]["v_max"],
                                              env.cfg["red"]["omega_max"]]).tolist()
            data = env.data
            row["red_relative_to_blue_xy_mps"] = (
                data.qvel[env.red_v:env.red_v+2] - data.qvel[env.blue_dof:env.blue_dof+2]).tolist()
        row.update(outcome=info["outcome"], reward=reward, components=info["reward_terms"],
                   clipped_obs=int(np.sum(np.abs(normalized) >= norm.clip_obs-1e-5)),
                   blue_contact=info["blue_contact"], red_contact=info["red_contact"],
                   target_contact=info["target_contact"], path=info["path"])
        rows.append(row)
        if done or truncated:
            break
    visible = [x["fusion"] for x in rows]
    acquired = [i for i, x in enumerate(visible) if x]
    losses = [i for i in range(1,len(visible)) if visible[i-1] and not visible[i]]
    reacquired = [next((j-i for j in acquired if j > i), None) for i in losses]
    report = dict(seed=seed, outcome=rows[-1]["outcome"], steps=len(rows),
                  initial_geometry=env.initial_geometry, admissible=reset.get("admissible", True),
                  capture=rows[-1]["outcome"]=="capture",
                  collision=any(x["red_contact"] or x["target_contact"] for x in rows),
                  min_distance=min(x["center_m"] for x in rows),
                  path_m=sum(x["path"] for x in rows),
                  first_acquisition_s=rows[acquired[0]]["time"] if acquired else None,
                  valid_steps=len(acquired), loss_events=len(losses),
                  reacquisition_s=[x*.05 for x in reacquired if x is not None],
                  clip_fraction=sum(x["clipped_obs"] for x in rows)/(len(rows)*len(obs)))
    for key in rows[0]["components"]:
        report.setdefault("reward_components", {})[key] = float(sum(x["components"][key] for x in rows))
    if env.audit:
        reasons = [x["reason"] for x in rows]
        report["reason_counts"] = dict(Counter(reasons))
        report["reason_spells"] = spell_lengths(reasons)
        report["camera_geometry_counts"] = dict(Counter(x["geometry"] for x in rows))
        report["camera_without_fusion"] = sum(x["cam_bearing"] is not None and not x["fusion"] for x in rows)
        report["expired"] = sum(x["estimate_expired"] for x in rows)
        report["coasting"] = sum(x["historical"] for x in rows)
        report["suspect_association"] = sum(x["suspect_association"] for x in rows)
        report["yaw_without_translation"] = sum(abs(x["red_omega"])>.55 and abs(x["red_v"])<.05 for x in rows)
        report["stationary"] = sum(abs(x["red_v"])<.03 and abs(x["red_omega"])<.15 for x in rows)
        behavior = ["rotate" if abs(x["red_omega"])>.55 and abs(x["red_v"])<.05 else
                    "stop" if abs(x["red_v"])<.03 and abs(x["red_omega"])<.15 else "other" for x in rows]
        report["motion_spells"] = spell_lengths(behavior)
        report["actuator_saturation"] = sum(max(map(abs,x["motor_rad_s"])) >= env.cfg["red"]["wheel_max"]-.01 for x in rows)
        report["action_at_boundary"] = sum(max(map(abs,x["action"]))>=.999 for x in rows)
        report["max_capture_hold_s"] = max(x["hold_s"] for x in rows)
        for key in ("cam_age_s", "scan_age_s", "sync_s"):
            values = [x[key] for x in rows if x[key] is not None]
            if values:
                report[key+"_mean"] = float(np.mean(values))
        if trace is not None:
            trace.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(trace, "wt", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        if rows[-1]["target_contact"]:
            report["contact_window"] = rows[-21:]
    return report


def summarize(episodes):
    n = len(episodes)
    steps = sum(x["steps"] for x in episodes)
    valid = sum(x["valid_steps"] for x in episodes)
    losses = sum(x["loss_events"] for x in episodes)
    reacq = [delay for x in episodes for delay in x["reacquisition_s"]]
    first = [x["first_acquisition_s"] for x in episodes if x["first_acquisition_s"] is not None]
    reasons = Counter()
    for row in episodes:
        reasons.update(row.get("reason_counts",{}))
    summary = dict(n=n, steps=steps, capture=sum(x["capture"] for x in episodes)/n,
                   collision=sum(x["collision"] for x in episodes)/n,
                   timeout=sum(x["outcome"]=="timeout" for x in episodes)/n,
                   valid_fraction=valid/steps, min_distance_m=float(np.mean([x["min_distance"] for x in episodes])),
                   acquired_fraction=len(first)/n, first_p50_s=float(np.median(first)) if first else None,
                   reacquired_fraction=len(reacq)/losses if losses else None,
                   reacquisition_p50_s=float(np.median(reacq)) if reacq else None,
                   clip_fraction=float(np.mean([x["clip_fraction"] for x in episodes])),
                   outcome_counts=dict(Counter(x["outcome"] for x in episodes)))
    if reasons:
        summary["initial_geometry"] = dict(Counter(x["initial_geometry"] for x in episodes))
        summary["reasons"] = {}
        for key, value in reasons.items():
            spell = [d for row in episodes for d in row["reason_spells"].get(key, [])]
            by_outcome = Counter()
            relevant = []
            for row in episodes:
                if row["reason_counts"].get(key,0):
                    by_outcome[row["outcome"]] += row["reason_counts"][key]
                    relevant.append(row)
            summary["reasons"][key] = dict(steps=value, all_step_fraction=value/steps,
                invalid_fraction=value/(steps-valid) if key!="valid" and steps>valid else None,
                median_spell_s=float(np.median(spell))*.05, max_spell_s=max(spell)*.05,
                seconds_by_outcome={k:round(v*.05,3) for k,v in by_outcome.items()},
                episodes_with_reason=len(relevant), captures_with_reason=sum(x["capture"] for x in relevant),
                collisions_with_reason=sum(x["collision"] for x in relevant))
        for key in ("camera_without_fusion", "expired", "coasting", "suspect_association",
                    "yaw_without_translation", "stationary", "actuator_saturation", "action_at_boundary"):
            summary[key+"_fraction"] = sum(x[key] for x in episodes)/steps
        for key in ("cam_age_s_mean","scan_age_s_mean","sync_s_mean"):
            values = [x[key] for x in episodes if key in x]
            summary[key] = float(np.mean(values)) if values else None
    return summary


def audit_group(checkpoint, destination, seeds, cell=None):
    policy, norm, metadata = load_bundle(checkpoint)
    env = ExperimentEnv(metadata["environment"], audit=True, cell=cell)
    episodes = []
    try:
        for seed in seeds:
            row = execute_episode(env, policy, norm, seed, destination/"traces"/f"{seed}.jsonl.gz")
            episodes.append(row)
            write(destination/"episodes"/f"{seed}.json",row)
    finally:
        env.close()
        norm.close()
    summary = summarize(episodes)
    write(destination/"summary.json",summary)
    print(destination.name, json.dumps({k:summary[k] for k in ("n","capture","collision","valid_fraction")}),flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["replay","factorial","contacts","all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    best = OLD/"step_0010240"
    final = OLD/"step_0059392"
    selected = range(SETTINGS["selection_seed_start"], SETTINGS["selection_seed_start"]+SETTINGS["selection_episodes"])
    if args.part == "contacts":
        audit_group(best, OUTPUT/"audit/collision_raw", (5207,5209,5211,5212))
    if args.part in ("replay","all"):
        # These known v1.0 test seeds are replayed solely for forensic diagnosis.
        audit_group(best, OUTPUT/"audit/replay_v10_consumed", range(5201,5213))
        audit_group(best, OUTPUT/"audit/nominal_best_v10", selected)
        audit_group(final, OUTPUT/"audit/nominal_final_v10", selected)
    if args.part in ("factorial","all"):
        env = ExperimentEnv(cell="C")
        seeds = []
        for seed in range(SETTINGS["audit_seed_start"], SETTINGS["audit_seed_start"]+1000):
            _, info = env.reset(seed=seed)
            if info["admissible"]:
                seeds.append(seed)
            if len(seeds) == SETTINGS["audit_episodes_per_cell"]:
                break
        env.close()
        write(OUTPUT/"audit/factorial_seeds.json",seeds)
        for cell in CELLS:
            audit_group(best, OUTPUT/"audit"/cell, seeds, cell)


if __name__ == "__main__":
    main()
