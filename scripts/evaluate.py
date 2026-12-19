import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from envs.config import load_config
from envs.pursuit_env import PursuitEnv


def evaluate(model, normalizer, config, seeds, level, output=None, follow=False, shield=False):
    env = PursuitEnv(config, level=level, profile=True, follow=follow, shield=shield)
    episodes, timings = [], []
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        values = []
        state = None
        starts = np.array([True])
        while True:
            start = perf_counter()
            action, state = model.predict(normalizer.normalize_obs(obs), state=state,
                                          episode_start=starts, deterministic=True)
            inference_ms = (perf_counter()-start)*1000
            obs, reward, terminated, truncated, info = env.step(action)
            starts[:] = False
            info["reward"] = reward
            values.append(info)
            timings.append([inference_ms, info["step_ms"], info["physics_ms"],
                            info["sensor_ms"], info["safety_ms"]])
            if terminated or truncated:
                break
        found = np.array([x["fusion"] for x in values], dtype=bool)
        losses = np.flatnonzero(found[:-1] & ~found[1:])+1
        reacquired = sum(bool(np.any(found[loss:])) for loss in losses)
        error = [x["estimate_error"] for x in values if x["estimate_error"] is not None]
        outcome = info["outcome"]
        row = dict(seed=seed, outcome=outcome, steps=len(values),
                   seconds=len(values)*config["control_dt"], losses=len(losses),
                   reacquired=reacquired, estimate_error_m=float(np.mean(error)) if error else None)
        for key in ("reward", "path"):
            row[key] = float(sum(x[key] for x in values))
        for key in ("follow", "follow_error", "intervention", "distortion", "smoothness", "vision", "fusion"):
            row[key] = float(np.mean([x[key] for x in values]))
        for key in ("red_out", "blue_out", "rollover", "red_contact", "blue_contact", "blue_stuck", "target_contact"):
            row[key] = any(x[key] for x in values)
        row["min_distance"] = min(x["distance"] for x in values)
        row["max_pole_depth"] = max(x["pole_depth"] for x in values)
        row["blue_speed_quantiles"] = np.quantile([x["blue_speed"] for x in values], [.05,.5,.95]).tolist()
        row["association_failure_rate"] = (
            sum(x["vision"] and not x["fusion"] for x in values)/sum(x["vision"] for x in values)
            if any(x["vision"] for x in values) else None)
        row["reward_terms"] = {k: float(sum(x["reward_terms"][k] for x in values))
                               for k in values[-1]["reward_terms"]}
        episodes.append(row)
        if output:
            (output / f"episode_{seed}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    env.close()
    counts = Counter(x["outcome"] for x in episodes)
    successful = [x["seconds"] for x in episodes if x["outcome"] == "capture"]
    score = dict(level=level, n=len(episodes), counts=dict(counts),
                 capture_rate=counts["capture"]/len(episodes),
                 collision_rate=sum(x["red_contact"] or x["target_contact"] for x in episodes)/len(episodes),
                 capture_seconds=float(np.mean(successful)) if successful else None,
                 mean_min_distance=float(np.mean([x["min_distance"] for x in episodes])),
                 mean_return=float(np.mean([x["reward"] for x in episodes])),
                 target_lost_fraction=1-float(np.mean([x["fusion"] for x in episodes])),
                 timing_names=["inference", "control", "physics", "sensors", "safety"],
                 timing_mean_ms=np.mean(timings, axis=0).tolist(),
                 timing_p95_ms=np.quantile(timings, .95, axis=0).tolist())
    for key in ("path", "follow", "follow_error", "intervention", "distortion", "smoothness",
                "red_out", "blue_out", "rollover", "blue_contact", "blue_stuck", "target_contact"):
        score["mean_"+key] = float(np.mean([x[key] for x in episodes]))
    losses = sum(x["losses"] for x in episodes)
    score["reacquisition_rate"] = sum(x["reacquired"] for x in episodes)/losses if losses else None
    score["max_pole_depth"] = max(x["max_pole_depth"] for x in episodes)
    for key in ("estimate_error_m", "association_failure_rate"):
        available = [x[key] for x in episodes if x[key] is not None]
        score["mean_"+key] = float(np.mean(available)) if available else None
    if output:
        (output / "summary.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
    return score


def main():
    from scripts.train import load_bundle, sha
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path, help="paired checkpoint directory")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--level", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--variant", choices=["nominal", "slow", "fast", "sensor"], default="nominal")
    args = parser.parse_args()
    if args.split == "test" and (args.level != 4 or args.variant != "nominal" or args.follow
                                 or not (args.model/"LOCKED").is_file()):
        parser.error("Test requires a locked checkpoint and nominal level 4 capture task")
    if args.split == "test" and (args.model/"LOCKED").read_text().strip() != sha(args.model/"metadata.json"):
        parser.error("Locked checkpoint metadata hash differs")
    model, normalizer, metadata = load_bundle(args.model)
    config = metadata["environment"]
    if args.variant in ("slow", "fast"):
        scale = .78 if args.variant == "slow" else 1.22
        for key in ("speed_min", "speed_max", "v_max"):
            config["blue"][key] *= scale
    if args.variant == "sensor":
        for name, keys in dict(camera=("drop","delay","angle_noise"),
                               lidar=("drop","delay","noise"),
                               odom=("wheel_noise","gyro_noise","delay")).items():
            for key in keys:
                config[name][key] *= 1.5
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"evaluation_config.json").write_text(
        json.dumps(dict(split=args.split, variant=args.variant, level=args.level, follow=args.follow,
                        bundle=str(args.model), environment=config), indent=2), encoding="utf-8")
    report = evaluate(model, normalizer, config, config["split"][args.split], args.level,
                      args.output, args.follow, metadata["shield"])
    print(json.dumps(report, indent=2))
    normalizer.close()


if __name__ == "__main__":
    main()
