"""Reward algebra and fixed-trajectory audit, without training or tuning PPO."""
from collections import Counter
import pickle

import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v14.train import PARAMS
from algorithm_v16.env import CaptureAwareEnv, distance_potential
from hardware_v11.verify import place
from algorithm_v16.env import OUT


def action_tape(name, env):
    distance = float(np.linalg.norm(env.data.qpos[env.blue_q:env.blue_q + 2]
                                   - env.data.qpos[env.red_q:env.red_q + 2]))
    if name in ("A_low_speed_capture", "B_fast_collision"):
        speed = .22 if name.startswith("A_") else .48
        return np.array([speed / env.cfg["red"]["v_max"], 0.0])
    if name == "C_stationary_in_window":
        return np.zeros(2)
    if name == "D_long_stop":
        return np.zeros(2)
    if name == "E_target_lost_search":
        return np.array([0.0, .55])
    if name == "F_approach_then_match_speed":
        speed = .35 if distance > .48 else .06
        return np.array([speed / env.cfg["red"]["v_max"], 0.0])
    if name == "G_moving_target_relative_closure":
        return np.array([.06 / env.cfg["red"]["v_max"], 0.0])
    raise ValueError(name)


def run_fixture(name, reward_arm):
    env = CaptureAwareEnv(initial_visibility="visible", reward_arm=reward_arm)
    try:
        env.reset(seed=788001)
        if name == "A_low_speed_capture":
            place(env, red=(-.60, 0., 0.), blue=(0., 0., 0.))
        elif name == "B_fast_collision":
            place(env, red=(-.60, 0., 0.), blue=(0., 0., 0.))
        elif name == "C_stationary_in_window":
            place(env, red=(-.30, 0., 0.), blue=(0., 0., 0.))
        elif name == "D_long_stop":
            place(env, red=(-.60, 0., 0.), blue=(0., 0., 0.))
        elif name == "E_target_lost_search":
            place(env, red=(-.60, 0., np.pi), blue=(0., 0., 0.))
        elif name == "F_approach_then_match_speed":
            place(env, red=(-.60, 0., 0.), blue=(0., 0., 0.))
        elif name == "G_moving_target_relative_closure":
            place(env, red=(-.65, 0., 0.), blue=(0., 0., np.pi))
            env.evader.command = lambda *_: np.array([.16, 0.])
        if name == "E_target_lost_search":
            env.gimbal_mode = "fixed"
            env.gimbal = type(env.gimbal)(env.hw["servo"], "fixed")
            env.configure()
            env.evader.command = lambda *_: np.zeros(2)
            env.sample()
        steps = []
        for _ in range(480):
            action = action_tape(name, env)
            distance_before = float(np.linalg.norm(
                env.data.qpos[env.blue_q:env.blue_q + 2] -
                env.data.qpos[env.red_q:env.red_q + 2]))
            obs, reward, terminated, truncated, info = env.step(action)
            steps.append(dict(
                time_s=env.tick * env.dt,
                distance_m=float(info["distance"]),
                distance_before_m=distance_before,
                action=action.tolist(),
                actual_speed_mps=float(info["diagnostic"]["red_speed_mps"]),
                blue_speed_mps=float(info["diagnostic"]["blue_speed_mps"]),
                closing_mps=float(info["diagnostic"]["closing_mps"]),
                own_progress_mps=float(info["diagnostic"]["red_progress_mps"]),
                hold_s=float(info["diagnostic"]["hold_s"]),
                camera_valid=bool(obs[36]),
                fusion_valid=bool(obs[28]),
                original_terms=info["reward_terms_original"],
                shaped_terms=info["reward_terms"],
                outcome=info["outcome"],
            ))
            if terminated or truncated:
                break
        gamma = float(PARAMS["gamma"])
        original_return = sum(gamma**i * sum(row["original_terms"].values())
                              for i, row in enumerate(steps))
        shaped_return = sum(gamma**i * sum(row["shaped_terms"].values())
                            for i, row in enumerate(steps))
        counts = Counter(row["outcome"] for row in steps if row["outcome"])
        return dict(name=name, reward_arm=reward_arm, steps=len(steps), outcome=counts.most_common(1)[0][0]
                    if counts else "horizon", initial_camera_valid=bool(steps[0]["camera_valid"]),
                    min_distance_m=min(row["distance_m"] for row in steps),
                    max_hold_s=max(row["hold_s"] for row in steps),
                    cumulative_original_terms={key:float(sum(r["original_terms"][key] for r in steps))
                                               for key in steps[0]["original_terms"]},
                    cumulative_window_potential_terms={key:float(sum(r["shaped_terms"][key] for r in steps))
                                                       for key in steps[0]["shaped_terms"]},
                    discounted_original_return=float(original_return),
                    discounted_window_potential_return=float(shaped_return),
                    steps_trace=steps)
    finally:
        env.close()


def main():
    examples = [run_fixture(name, reward_arm) for name in (
        "A_low_speed_capture", "B_fast_collision", "C_stationary_in_window",
        "D_long_stop", "E_target_lost_search", "F_approach_then_match_speed",
        "G_moving_target_relative_closure")
        for reward_arm in ("original", "window_potential")]
    norm_path = (OUT.parent / "algorithm_v15" / "runs" / "static_empty_785001" /
                 "step_0016384" / "vecnormalize.pkl")
    with norm_path.open("rb") as stream:
        normalizer = pickle.load(stream)
    ret_rms = normalizer.ret_rms
    save(OUT / "reward_trajectories.json", dict(
        hardware_lock_sha256=freeze(), gamma=PARAMS["gamma"],
        vecnormalize_snapshot=dict(source="algorithm_v15/static_empty_785001/16384",
            gamma=normalizer.gamma, ret_mean=float(ret_rms.mean), ret_var=float(ret_rms.var),
            ret_std=float(np.sqrt(ret_rms.var)), clip_reward=float(normalizer.clip_reward),
            norm_reward=bool(normalizer.norm_reward)),
        trajectories=examples, final_holdout_used=False))
    print([(r["name"], r["outcome"], round(r["discounted_original_return"], 3),
            round(r["discounted_window_potential_return"], 3)) for r in examples], flush=True)


if __name__ == "__main__":
    main()
