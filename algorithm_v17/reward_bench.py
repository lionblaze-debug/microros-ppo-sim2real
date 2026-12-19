"""Fixed action-tape bench for a local radial-closure reward term."""
import json
from collections import Counter

import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v14.train import PARAMS
from algorithm_v16.env import CaptureAwareEnv
from algorithm_v17.env import ClosingSpeedRewardEnv, OUT
from hardware_v11.verify import place

GAMMA = float(PARAMS["gamma"])
FIXTURES = (
    "low_speed_capture", "fast_approach", "far_park", "window_park",
    "window_low_progress", "brake_then_hold", "enter_exit_window",
)


def setup(env, name):
    env.reset(seed=799900 + FIXTURES.index(name))
    if name in ("low_speed_capture", "fast_approach", "brake_then_hold"):
        start = .80 if name == "brake_then_hold" else .60
        place(env, red=(-start, 0., 0.), blue=(0., 0., 0.))
    elif name == "far_park":
        place(env, red=(-1.65, 0., 0.), blue=(0., 0., 0.))
    elif name in ("window_park", "window_low_progress", "enter_exit_window"):
        place(env, red=(-.30 if name != "enter_exit_window" else -.35, 0., 0.),
              blue=(0., 0., 0.))
    if name == "enter_exit_window":
        env.bench_direction = 1
    return env.observe()


def action_for(name, env, step):
    d = float(np.linalg.norm(env.data.xpos[env.blue_body, :2]
                             - env.data.xpos[env.red_body, :2]))
    v_max = float(env.cfg["red"]["v_max"])
    if name == "low_speed_capture":
        v = .22
    elif name == "fast_approach":
        v = .48
    elif name in ("far_park", "window_park"):
        v = 0.
    elif name == "window_low_progress":
        v = .025
    elif name == "brake_then_hold":
        v = .08 if d <= .65 else .48
    elif name == "enter_exit_window":
        # Hysteretic diagnostic trajectory generator only; it makes the fixed
        # path repeatedly cross the capture boundary and is never used by PPO.
        if env.bench_direction > 0 and d <= .32:
            env.bench_direction = -1
        elif env.bench_direction < 0 and d >= .36:
            env.bench_direction = 1
        v = .35 * env.bench_direction
    else:
        raise ValueError(name)
    return np.array([v / v_max, 0.], dtype=np.float32)


def one_fixture(name, k_close):
    env = (CaptureAwareEnv(perception="real", reward_arm="original", initial_visibility="visible")
           if k_close is None else
           ClosingSpeedRewardEnv(perception="real", initial_visibility="visible", k_close=k_close))
    try:
        setup(env, name)
        rows = []
        for step in range(480):
            obs, reward, terminated, truncated, info = env.step(action_for(name, env, step))
            diag = info["diagnostic"]
            distance = float(info["distance"])
            terms = dict(info["reward_terms"])
            rows.append(dict(step=step, time_s=float(env.tick * env.dt), distance_m=distance,
                action_v_mps=float(action_for(name, env, step)[0] * env.cfg["red"]["v_max"]),
                red_speed_mps=float(diag["red_speed_mps"]), radial_closing_mps=float(diag["closing_mps"]),
                hold_s=float(diag["hold_s"]), reward=float(reward), reward_terms=terms,
                original_reward=float(sum(info.get("reward_terms_original", terms).values())),
                near_close_penalty=float(terms.get("near_close_speed", 0.)),
                outcome=info.get("outcome")))
            if terminated or truncated:
                break
        raw_terms = sorted({key for row in rows for key in row["reward_terms"]})
        original_raw = float(sum(row["original_reward"] for row in rows))
        shaped_raw = float(sum(row["reward"] for row in rows))
        original_discount = float(sum(GAMMA**i * row["original_reward"] for i, row in enumerate(rows)))
        shaped_discount = float(sum(GAMMA**i * row["reward"] for i, row in enumerate(rows)))
        outcome_counts = Counter(row["outcome"] for row in rows if row["outcome"])
        return dict(trajectory=name, k_close=k_close, steps=len(rows),
            outcome=outcome_counts.most_common(1)[0][0] if outcome_counts else "timeout",
            captures=outcome_counts.get("capture", 0), contacts=outcome_counts.get("target_contact", 0),
            min_distance_m=min(row["distance_m"] for row in rows), max_hold_s=max(row["hold_s"] for row in rows),
            original_undiscounted_return=original_raw, shaped_undiscounted_return=shaped_raw,
            original_discounted_return=original_discount, shaped_discounted_return=shaped_discount,
            penalty_sum=float(sum(row["near_close_penalty"] for row in rows)),
            reward_term_sums={key:float(sum(row["reward_terms"].get(key, 0.) for row in rows)) for key in raw_terms},
            high_closure_steps=sum(row["radial_closing_mps"] > .25 and .20 <= row["distance_m"] <= .90 for row in rows),
            stationary_steps=sum(row["red_speed_mps"] < .035 for row in rows),
            trace=rows)
    finally:
        env.close()


def main():
    candidates = [None, 1., 2., 4., 8.]
    rows = [one_fixture(name, k) for k in candidates for name in FIXTURES]
    groups = {}
    for k in candidates:
        group = [r for r in rows if r["k_close"] == k]
        groups[str(k)] = dict(k_close=k, mean_capture_trace_discounted_return=float(np.mean([
            r["shaped_discounted_return"] for r in group if r["trajectory"] == "low_speed_capture"])),
            mean_fast_contact_discounted_return=float(np.mean([
                r["shaped_discounted_return"] for r in group if r["trajectory"] == "fast_approach"])),
            mean_far_park_discounted_return=float(np.mean([
                r["shaped_discounted_return"] for r in group if r["trajectory"] == "far_park"])),
            mean_window_park_discounted_return=float(np.mean([
                r["shaped_discounted_return"] for r in group if r["trajectory"] == "window_park"])),
            mean_brake_hold_discounted_return=float(np.mean([
                r["shaped_discounted_return"] for r in group if r["trajectory"] == "brake_then_hold"])))
    result = dict(hardware_lock_sha256=freeze(), gamma=GAMMA,
        capture_distance_m=[.20, .34], capture_max_closing_mps=.25,
        candidate_form="-k*w(d)*max(0, radial_closure-0.25)^2; w=clip((0.90-d)/(0.90-0.34),0,1)",
        candidate_k_values=candidates, candidates=groups, trajectories=rows,
        formal_reward_configuration_modified=False, final_holdout_used=False)
    save(OUT / "CLOSING_SPEED_REWARD_BENCH.json", result)
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    main()
