"""60 FPS live MuJoCo viewer for paired pure-PPO v1.9/v2.0 checkpoints."""
import argparse
import json
from pathlib import Path
from queue import SimpleQueue

import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import STAGES
from algorithm_v20.env import AlgorithmV20Env
from algorithm_v12.diagnose import freeze
from hardware_v11.viewer import draw
from hardware_v11.viewer_playback import Playback


def make_norm_env(stage):
    return DummyVecEnv([lambda: AlgorithmV20Env(fixed_stage=int(stage))])


def overlay(env, laser, fps, state):
    position = env.data.xpos
    true_distance = float(np.linalg.norm(position[env.blue_body, :2] - position[env.red_body, :2]))
    target = env.fusion.observation(env.tick * env.dt, env.pose, env.measured)
    estimate = float(np.linalg.norm(target[:2])) if bool(target[4]) else None
    estimate_text = "invalid" if estimate is None else f"{estimate:.2f}m age {target[5]:.2f}s"
    action = np.asarray(state["action"], dtype=float)
    twist = action * np.array([env.cfg["red"]["v_max"], env.cfg["red"]["omega_max"]])
    camera = state["observation"][34:37]
    bearing = "invalid" if camera[2] < .5 else f"{np.degrees(np.arctan2(camera[0], camera[1])):+.0f}deg"
    outcome = state["info"].get("outcome", "") or "running"
    labels = ("Pure PPO / curriculum / obstacles / result\n"
              "Diagnostic truth distance / fused estimate / camera bearing\n"
              "PPO v,w / measured v,w / capture hold\n"
              "Camera / fusion / laser phase / points / FPS\n"
              "Captures / obstacle collision / target contact / timeout")
    values = (f"Standard PPO / L{state['stage']} / {state['obstacles']} / {outcome}\n"
        f"{true_distance:.2f}m / {estimate_text} / {bearing}\n"
        f"{twist[0]:+.2f},{twist[1]:+.2f} / {env.measured[0]:+.2f},{env.measured[1]:+.2f} / {env.hold:.2f}s\n"
        f"{int(bool(state['observation'][36]))} / {int(bool(state['observation'][28]))} / "
        f"{np.degrees(laser.phase) % 360:.0f}deg / {laser.count} / {fps:.0f}\n"
        f"{state['totals']['capture']} / {state['totals']['red_collision']} / "
        f"{state['totals']['target_contact']} / {state['totals']['timeout']}")
    return [(mujoco.mjtFontScale.mjFONTSCALE_100,
             mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values)]


def validate_metadata(folder):
    for filename in ("model.zip", "vecnormalize.pkl", "metadata.json"):
        if not (folder / filename).is_file():
            raise FileNotFoundError(f"Missing paired checkpoint file: {folder / filename}")
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    version = metadata.get("algorithm_version")
    dims_ok = (metadata.get("observation_shape") == [40] and metadata.get("action_shape") == [2]) \
        if version == "algorithm_v19" else (metadata.get("obs_dim") == 40 and metadata.get("action_dim") == 2)
    if version not in ("algorithm_v19", "algorithm_v20") or not dims_ok:
        raise ValueError("Viewer accepts only a 40D/2D v1.9 or v2.0 PPO checkpoint")
    if metadata.get("safety_shield", False) or metadata.get("teacher_used", False) \
            or metadata.get("bc_used", False) or metadata.get("bc_initialized", False):
        raise ValueError("Viewer rejects shielded, teacher, or BC-initialized checkpoints")
    if metadata.get("hardware_lock_sha256") != freeze():
        raise ValueError("Checkpoint hardware lock does not match this workspace")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="checkpoint directory with paired model and VecNormalize")
    parser.add_argument("--level", type=int, choices=range(8), default=0)
    parser.add_argument("--seed", type=int, default=1_530_001)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--layers", nargs="*", choices=["live", "current", "last", "sectors", "camera"],
                        default=["live", "current", "last"])
    args = parser.parse_args()
    if args.speed <= 0 or args.fps <= 0:
        parser.error("speed and fps must be positive")
    metadata = validate_metadata(args.model)
    torch.set_num_threads(1)
    model = PPO.load(args.model / "model.zip", device="cpu")
    norm = VecNormalize.load(args.model / "vecnormalize.pkl", make_norm_env(args.level))
    norm.training = False
    norm.norm_reward = False
    env = AlgorithmV20Env(fixed_stage=args.level)
    totals = dict(capture=0, red_collision=0, target_contact=0, timeout=0)
    state = dict(action=np.zeros(2, np.float32), observation=np.zeros(40, np.float32), info={},
                 totals=totals, stage=args.level, obstacles=STAGES[args.level]["obstacles"])
    rng = np.random.default_rng(None if args.random else args.seed)
    obs, _ = env.reset(seed=int(rng.integers(1_000_000)) if args.random else args.seed)
    state["observation"] = obs
    display_data = mujoco.MjData(env.model)
    rx = SimpleQueue()
    print(f"Pure PPO viewer: {metadata.get('algorithm_version')} L{args.level}; model={args.model}; "
          f"seed={'random' if args.random else args.seed}; fps={args.fps}; speed={args.speed}", flush=True)
    try:
        with mujoco.viewer.launch_passive(env.model, display_data, key_callback=rx.put) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[1] = 0
                viewer.opt.geomgroup[3] = 1
                viewer.cam.lookat[:] = [0, 0, 0]
                viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 6.0, -78, 90
            playback = Playback(viewer, display_data, args.speed, args.fps,
                lambda view, sim, laser: draw(view, sim, args.layers, laser),
                lambda sim, laser, current_fps: overlay(sim, laser, current_fps, state))
            env.on_display_sample = playback.on_sample
            playback.begin_episode(env)
            while viewer.is_running():
                while not rx.empty():
                    rx.get_nowait()
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                state["action"] = np.asarray(action, np.float32).reshape(2).copy()
                obs, reward, terminated, truncated, info = env.step(state["action"])
                state["observation"], state["info"] = obs, info
                if terminated or truncated:
                    outcome = info.get("outcome", "") or "timeout"
                    totals[outcome] = totals.get(outcome, 0) + 1
                    print(f"L{args.level} episode {sum(totals.values())}: {outcome}; "
                          f"distance={info['distance']:.3f}m reward={reward:.3f}", flush=True)
                    if not args.loop:
                        break
                    obs, _ = env.reset(seed=int(rng.integers(1_000_000)) if args.random
                                       else args.seed + sum(totals.values()))
                    state["observation"], state["info"] = obs, {}
                    playback.begin_episode(env)
    finally:
        norm.close()
        env.close()


if __name__ == "__main__":
    main()
