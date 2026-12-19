"""60 FPS hardware-timed PPO viewer with capture and reward diagnostics."""
import argparse
from pathlib import Path
from queue import SimpleQueue

import mujoco
import mujoco.viewer
import numpy as np
import torch

from deployment.action_adapter import twist
from hardware_v11.smoke import load_policy
from hardware_v11.viewer import draw
from hardware_v11.viewer_playback import DisplayEnv, Playback
from envs.pursuit_env import PursuitEnv


class V16DisplayEnv(DisplayEnv):
    def __init__(self, *, obstacle_count=0, stationary_target=False, **kwargs):
        self.obstacle_count = obstacle_count
        self.stationary_target = stationary_target
        super().__init__(level=4, **kwargs)

    def map(self):
        self.cfg["levels"]["4"] = self.obstacle_count
        return PursuitEnv.map(self)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.stationary_target:
            self.evader.command = lambda *_: np.zeros(2)
        return obs, info

    def step(self, action):
        if self.stationary_target:
            self.no_translation = self.stuck = 0.0
        return super().step(action)


def diagnostic_overlay(env, laser, fps, state):
    data = env.data
    true_distance = float(np.linalg.norm(
        data.xpos[env.blue_body, :2] - data.xpos[env.red_body, :2]))
    target = env.fusion.observation(env.tick * env.dt, env.pose, env.measured)
    fused = bool(target[4])
    estimate = float(np.linalg.norm(target[:2])) if fused else None
    estimate_text = f"{estimate:.2f} m, age {target[5]:.2f}s" if estimate is not None else "invalid"
    raw_twist = twist(state["action"], env.cfg["red"])
    terms = state["info"].get("reward_terms", {})
    short = dict(progress="P",capture="C",collision="O",target_contact="T",
                 illegal="X",time="t",smooth="S")
    reward_text = " ".join(f"{short.get(name,name)} {value:+.2f}"
                           for name, value in terms.items())
    laser_text = (f"{env.tick*env.dt:.2f}s / {np.degrees(laser.phase)%360:.0f}deg / "
                  f"{laser.count} / {fps:.0f}fps")
    labels = ("Mode / level / obstacles / result\n"
              "True distance / estimated distance\n"
              "Closing / capture window / hold\n"
              "PPO v,w / applied command / odometry\n"
              "Camera / fusion / target camera bearing\n"
              "Reward terms (P progress, C capture, O obstacle, T target)\n"
              "Sim time / laser phase / points / viewer FPS\n"
              "Captures / obstacle contacts / target contacts / timeouts")
    ray = state["observation"][34:37]
    bearing = float(np.arctan2(ray[0], ray[1])) if ray[2] > .5 else None
    bearing_text = "invalid" if bearing is None else f"{np.degrees(bearing):.1f} deg"
    outcome = state["info"].get("outcome", "") or "running"
    values = (f"{'static' if env.stationary_target else 'dynamic'} / {env.level} / "
              f"{env.obstacle_count} / {outcome}\n"
              f"{true_distance:.2f} m / {estimate_text}\n"
              f"{state['closing_mps']:+.2f} m/s / 0.20–0.34 m / {env.hold:.2f}s\n"
              f"{raw_twist[0]:+.2f}, {raw_twist[1]:+.2f} / "
              f"{env.red.last[0]:+.2f}, {env.red.last[1]:+.2f} / "
              f"{env.measured[0]:+.2f}, {env.measured[1]:+.2f}\n"
              f"{int(state['observation'][36])} / {int(fused)} / {bearing_text}\n"
              f"{reward_text or '—'}\n"
              f"{laser_text}\n"
              f"{state['totals']['capture']} / {state['totals']['red_collision']} / "
              f"{state['totals']['target_contact']} / {state['totals']['timeout']}")
    compact = (mujoco.mjtFontScale.mjFONTSCALE_100,
               mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values)
    return [compact]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True,
                        help="paired v1.6 real-perception checkpoint directory")
    parser.add_argument("--obstacles", type=int, choices=range(7), default=0)
    parser.add_argument("--static-target", action="store_true")
    parser.add_argument("--seed", type=int, default=791301)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--layers", nargs="*", choices=["live","current","last","sectors","camera"],
                        default=["live","current","last"])
    args = parser.parse_args()
    if args.speed <= 0 or args.fps <= 0:
        parser.error("speed and fps must be positive")
    model, normalizer = load_policy(args.model)
    metadata = __import__("json").loads((args.model / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("perception") != "real" or metadata.get("observation_shape") != [40]:
        normalizer.close()
        raise ValueError("Viewer accepts only a paired 40D real-perception model")
    torch.set_num_threads(1)
    env = V16DisplayEnv(obstacle_count=args.obstacles, stationary_target=args.static_target)
    state = dict(action=np.zeros(2, np.float32), observation=np.zeros(40, np.float32),
                 info={}, closing_mps=0.0,
                 totals=dict(capture=0,red_collision=0,target_contact=0,timeout=0))
    rng = np.random.default_rng(None if args.random else args.seed)
    obs, _ = env.reset(seed=int(rng.integers(1_000_000)) if args.random else args.seed)
    state["observation"] = obs
    display_data = mujoco.MjData(env.model)
    rx = SimpleQueue()
    count = 0
    try:
        with mujoco.viewer.launch_passive(env.model, display_data, key_callback=rx.put) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[1] = 0
                viewer.opt.geomgroup[3] = 1
                viewer.cam.lookat[:] = [0, 0, 0]
                viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 6.0, -78, 90
            playback = Playback(viewer, display_data, args.speed, args.fps,
                lambda view, sim, laser: draw(view, sim, args.layers, laser),
                lambda sim, laser, current_fps: diagnostic_overlay(sim, laser, current_fps, state))
            env.on_display_sample = playback.on_sample
            playback.begin_episode(env)
            while viewer.is_running():
                while not rx.empty():
                    rx.get_nowait()
                action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
                state["action"] = np.asarray(action).reshape(2).copy()
                started_distance = float(np.linalg.norm(
                    env.data.xpos[env.blue_body, :2] - env.data.xpos[env.red_body, :2]))
                obs, reward, terminated, truncated, info = env.step(state["action"])
                next_distance = float(np.linalg.norm(
                    env.data.xpos[env.blue_body, :2] - env.data.xpos[env.red_body, :2]))
                state["closing_mps"] = (started_distance - next_distance) / env.cfg["control_dt"]
                state["observation"], state["info"] = obs, info
                if terminated or truncated:
                    cause = info["outcome"] or "timeout"
                    state["totals"][cause] = state["totals"].get(cause, 0) + 1
                    print(f"Episode {sum(state['totals'].values())}: {cause}; "
                          f"distance={info['distance']:.3f} m; reward={reward:.3f}")
                    if not args.loop:
                        break
                    obs, _ = env.reset(seed=int(rng.integers(1_000_000)) if args.random
                                       else args.seed + sum(state["totals"].values()))
                    state["observation"] = obs
                    state["info"] = {}
                    state["closing_mps"] = 0.0
                    playback.begin_episode(env)
    finally:
        normalizer.close()
        env.close()


if __name__ == "__main__":
    main()
