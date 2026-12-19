"""Summarize the selected v2.2 frozen-checkpoint traces without touching holdout data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from algorithm_v19.env import ProgressivePPOEnv

from algorithm_v23.train_adaptive_collision import ROOT, SOURCE, OUT, sha


GAMMA = 0.99


def main():
    trace_path = SOURCE / "screen_level_7.json"
    packet = json.loads(trace_path.read_text(encoding="utf-8"))
    episodes = packet["episodes"]
    grouped = {}
    for outcome in sorted({e["outcome"] for e in episodes}):
        rows = [e for e in episodes if e["outcome"] == outcome]
        rewards = [[float(t["reward"]) for t in e["trace"]] for e in rows]
        terms = sorted({k for e in rows for t in e["trace"] for k in t.get("reward_terms", {})})
        component_sums = {name: float(np.mean([sum(float(t.get("reward_terms", {}).get(name, 0.0))
                              for t in e["trace"]) for e in rows])) for name in terms}
        discounted = [sum((GAMMA ** i) * value for i, value in enumerate(sequence)) for sequence in rewards]
        group = dict(episodes=len(rows), raw_return_mean=float(np.mean([sum(r) for r in rewards])),
            discounted_return_gamma_0_99_mean=float(np.mean(discounted)),
            mean_steps=float(np.mean([e["steps"] for e in rows])),
            mean_minimum_distance_m=float(np.mean([e["min_distance_m"] for e in rows])),
            mean_actual_speed_mps=float(np.mean([e["mean_actual_speed_mps"] for e in rows])),
            mean_radial_closing_mps=float(np.mean([e["mean_radial_closing_mps"] for e in rows])),
            mean_stopped_fraction=float(np.mean([e["stopped_fraction"] for e in rows])),
            mean_fusion_valid_fraction=float(np.mean([e["fusion_valid_fraction"] for e in rows])),
            mean_camera_valid_fraction=float(np.mean([e["camera_valid_fraction"] for e in rows])),
            per_episode_reward_component_sum_mean=component_sums,
            horizon_before_terminal={})
        for seconds in (2.0, 1.0, .5, .1):
            samples = []
            for episode in rows:
                terminal_time = float(episode["trace"][-1]["time_s"])
                samples.extend(t for t in episode["trace"] if terminal_time-float(t["time_s"]) <= seconds+1e-9)
            group["horizon_before_terminal"][str(seconds)] = dict(sample_steps=len(samples),
                actual_speed_mps_mean=(float(np.mean([t["actual_speed_mps"] for t in samples])) if samples else None),
                radial_closing_mps_mean=(float(np.mean([t["radial_closing_mps"] for t in samples])) if samples else None),
                normalized_policy_v_mean=(float(np.mean([t["raw_action"][0] for t in samples])) if samples else None),
                actual_command_v_mps_mean=(float(np.mean([t["executed_action"][0]*.48 for t in samples])) if samples else None),
                fusion_valid_fraction=(float(np.mean([t["fusion_valid"] for t in samples])) if samples else None),
                camera_valid_fraction=(float(np.mean([t["camera_valid"] for t in samples])) if samples else None))
        group["terminal_episodes"] = []
        if outcome in ("red_collision", "target_contact"):
            for episode in rows:
                last = episode["trace"][-1]
                group["terminal_episodes"].append(dict(seed=int(episode["seed"]), steps=int(episode["steps"]),
                    terminal_time_s=float(last["time_s"]), center_distance_m=float(last["distance_m"]),
                    actual_linear_mps=float(last["actual_velocity"][0]),
                    actual_angular_radps=float(last["actual_velocity"][1]),
                    actual_speed_mps=float(last["actual_speed_mps"]),
                    radial_closing_mps=float(last["radial_closing_mps"]),
                    normalized_policy_action=list(map(float,last["raw_action"])),
                    clipped_policy_action=list(map(float,last["executed_action"])),
                    physical_requested_linear_mps=float(last["executed_action"][0]*.48),
                    physical_requested_angular_radps=float(last["executed_action"][1]*3.0),
                    capture_hold_s=float(last["capture_hold_s"]), camera_valid=bool(last["camera_valid"]),
                    fusion_valid=bool(last["fusion_valid"]), fusion_age_s=float(last["fusion_age_s"]),
                    camera_age_s=float(last["camera_age_s"]), terminal_reward_terms=last["reward_terms"]))
        grouped[outcome] = group

    eval_path = OUT / "source_l7_dev64.json"
    eval_packet = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None
    norm_env = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=7)])
    norm = VecNormalize.load(str(SOURCE / "vecnormalize.pkl"), norm_env)
    norm_summary = dict(norm_reward=bool(norm.norm_reward), ret_mean=float(norm.ret_rms.mean),
        ret_var=float(norm.ret_rms.var), ret_count=float(norm.ret_rms.count), clip_reward=float(norm.clip_reward))
    norm.close()
    result = dict(source_checkpoint=str(SOURCE), source_model_sha256=sha(SOURCE/"model.zip"),
        source_vecnormalize_sha256=sha(SOURCE/"vecnormalize.pkl"), source_trace_sha256=sha(trace_path),
        source_global_step=708608, frozen_checkpoint_screen_summary=packet["summary"],
        frozen_checkpoint_per_outcome=grouped, selected_v22_checkpoint_new_l7_dev64=(
            eval_packet if eval_packet else None), paired_vecnormalize_return_stats=norm_summary,
        collision_definition="red_collision or target_contact; matches the established PPO red-robot collision numerator",
        available_trace_fields="raw action, clipped action, actual linear/angular velocity, center distance, radial closing, validity/age, hold, reward terms",
        unavailable_trace_fields=["per-step 24 lidar sectors", "explicit obstacle clearance", "target-estimate range/error", "motor command-response state", "counterfactual collision avoidability"],
        holdout_used=False, limitation="16 saved selected-checkpoint trajectories are descriptive and too small for causal attribution")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"COLLISION_REWARD_AUDIT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),encoding="utf-8")
    lines = ["# Existing collision and reward audit", "",
        "Source: the frozen selected v2.2 checkpoint and its saved L7 trace, plus a separate 64-episode v2.3 development screen. No holdout data was opened.", "",
        "## Evidence", "",
        f"The selected-checkpoint saved 16-episode screen was {packet['summary']['captures']}/16 captures, {packet['summary']['collisions']}/16 red collisions/target contacts, and {packet['summary']['timeouts']}/16 timeouts. The new 64-episode development screen was {eval_packet['stages']['7']['captures']}/64 captures, {eval_packet['stages']['7']['collisions']}/64 collisions, and {eval_packet['stages']['7']['timeouts']}/64 timeouts (capture {eval_packet['stages']['7']['capture_rate']:.1%}, collision {eval_packet['stages']['7']['collision_rate']:.1%}).", "",
        "At the 16-episode trace level, collision episodes already carry the original terminal penalties (`-12` red collision; `-14` target contact). The group means below are descriptive, with only 2 red collisions and 7 target contacts.", "",
        "| Outcome | n | Raw return mean | Discounted return (gamma=.99) | Progress | Terminal capture | Red collision | Target contact | Smooth | Time |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for outcome, label in (("capture","capture"),("red_collision","red collision"),("target_contact","target contact"),("timeout","timeout")):
        if outcome not in grouped: continue
        g=grouped[outcome]; c=g["per_episode_reward_component_sum_mean"]
        lines.append(f"| {label} | {g['episodes']} | {g['raw_return_mean']:.2f} | {g['discounted_return_gamma_0_99_mean']:.2f} | {c.get('progress',0):.2f} | {c.get('capture',0):.2f} | {c.get('collision',0):.2f} | {c.get('target_contact',0):.2f} | {c.get('smooth',0):.2f} | {c.get('time',0):.2f} |")
    lines += ["", "The two red-collision traces have different signatures: one ends with target fusion valid, the other with fusion invalid while camera detection remains valid. Their terminal actions and actual speeds differ. This small set does not support a single universal collision cause. The seven target-contact episodes end at center distances below or near the capture lower boundary, with capture-hold times mostly zero; in each case contact termination wins before the original 0.30 s hold completes.", "", "The frozen traces do not contain per-step lidar sectors, obstacle clearance, target-estimate range error, or motor-response state. Therefore this audit does not infer obstacle geometry or prove a collision was physically unavoidable. The separate earlier v2.2 obstacle-collision audit remains an earlier-checkpoint diagnostic, not evidence about this selected checkpoint.", "", "## Reward-scale implication", "", f"The paired source VecNormalize starts with reward normalization enabled and return RMS variance {norm_summary['ret_var']:.4g} (count {norm_summary['ret_count']:.0f}). The adaptive term is therefore introduced before VecNormalize and each branch logs its own return RMS. Lambda is capped at 1.5, only {1.5/14:.1%} of the original target-contact penalty, and the A wrapper has exact original reward behavior at lambda zero.", "", "The new 64-episode screen is the baseline for this round, not a final evaluation. It does not reach the stated 90% capture or 5% collision objectives.", ""]
    (OUT/"COLLISION_REWARD_AUDIT.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"dev64":eval_packet["stages"]["7"] if eval_packet else None,
        "source_16":packet["summary"],"outcomes":{k:{"n":v["episodes"],"raw":v["raw_return_mean"],"discounted":v["discounted_return_gamma_0_99_mean"]} for k,v in grouped.items()},
        "normalizer":norm_summary},indent=2))


if __name__ == "__main__":
    main()

