"""60 FPS real-time Viewer for pure PPO checkpoints only."""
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

from algorithm_v19.env import ProgressivePPOEnv, STAGES
from algorithm_v12.diagnose import freeze
from hardware_v11.viewer import draw
from hardware_v11.viewer_playback import Playback


def make_norm_env(stage):
    return DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=int(stage))])


def overlay(env, laser, fps, state):
    position = env.data.xpos
    true_distance = float(np.linalg.norm(position[env.blue_body, :2]-position[env.red_body, :2]))
    target = env.fusion.observation(env.tick*env.dt, env.pose, env.measured)
    estimate = float(np.linalg.norm(target[:2])) if bool(target[4]) else None
    estimate_text = "invalid" if estimate is None else f"{estimate:.2f}m age {target[5]:.2f}s"
    action = np.asarray(state["action"], dtype=float)
    twist = action*np.array([env.cfg["red"]["v_max"], env.cfg["red"]["omega_max"]])
    camera_bearing = state["observation"][34:37]
    bearing = "invalid" if camera_bearing[2] < .5 else f"{np.degrees(np.arctan2(camera_bearing[0],camera_bearing[1])):+.0f}deg"
    outcome = state["info"].get("outcome", "") or "running"
    labels = ("PPO / curriculum / obstacles / result\n" "True distance / fused estimate / camera bearing\n"
              "Policy v,w / measured v,w / capture hold\n" "Camera / fusion / laser phase / points / FPS\n"
              "Captures / obstacle collision / target contact / timeout")
    values = (f"Standard PPO / L{state['stage']} / {state['obstacles']} / {outcome}\n"
        f"{true_distance:.2f}m / {estimate_text} / {bearing}\n"
        f"{twist[0]:+.2f},{twist[1]:+.2f} / {env.measured[0]:+.2f},{env.measured[1]:+.2f} / {env.hold:.2f}s\n"
        f"{int(bool(state['observation'][36]))} / {int(bool(state['observation'][28]))} / "
        f"{np.degrees(laser.phase)%360:.0f}deg / {laser.count} / {fps:.0f}\n"
        f"{state['totals']['capture']} / {state['totals']['red_collision']} / "
        f"{state['totals']['target_contact']} / {state['totals']['timeout']}")
    return [(mujoco.mjtFontScale.mjFONTSCALE_100,
             mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="checkpoint directory with paired model and VecNormalize")
    parser.add_argument("--level", type=int, choices=range(8), default=0)
    parser.add_argument("--seed", type=int, default=931001)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--episodes", type=int, default=0,
                        help="number of episodes to play; 0 keeps the Viewer open until closed")
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--layers", nargs="*", choices=["live","current","last","sectors","camera"],
                        default=["live","current","last"])
    parser.add_argument("--vision", choices=["fast", "rendered"], default="fast")
    parser.add_argument("--camera-window", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    if args.camera_window and args.vision != "rendered":
        parser.error("--camera-window requires --vision rendered")
    if args.speed <= 0 or args.fps <= 0 or args.episodes < 0:
        parser.error("speed and fps must be positive and episodes must be nonnegative")
    for filename in ("model.zip", "vecnormalize.pkl", "metadata.json"):
        if not (args.model/filename).is_file():
            parser.error(f"Missing paired checkpoint file: {args.model/filename}")
    metadata = json.loads((args.model/"metadata.json").read_text(encoding="utf-8"))
    obs_shape = metadata.get("observation_shape", [metadata.get("obs_dim")])
    action_shape = metadata.get("action_shape", [metadata.get("action_dim")])
    supported_versions = {"algorithm_v19", "project_autonomy"}
    forbidden = any(metadata.get(key, False) for key in
                    ("safety_shield", "bc_used", "teacher_used", "actor_privileged_state"))
    if metadata.get("algorithm_version") not in supported_versions or obs_shape != [40] \
            or action_shape != [2] or forbidden:
        parser.error("Viewer accepts pure PPO checkpoints with paired 40D/2D interface only")
    root = Path(__file__).resolve().parents[1]
    lock_path = root / "outputs/hardware_v11/final_hardware_lock.json"
    scene_path = root / "assets/mujoco/scene.xml"
    lock_hash = __import__("hashlib").sha256(lock_path.read_bytes()).hexdigest()
    scene_hash = __import__("hashlib").sha256(scene_path.read_bytes()).hexdigest()
    if metadata.get("hardware_lock_sha256") != lock_hash:
        parser.error("Checkpoint hardware lock does not match this workspace")
    if metadata.get("scene_xml_sha256") and metadata.get("scene_xml_sha256") != scene_hash:
        parser.error("Checkpoint scene hash does not match the active scene")
    torch.set_num_threads(1)
    model = PPO.load(args.model/"model.zip", device="cpu")
    norm = VecNormalize.load(args.model/"vecnormalize.pkl", make_norm_env(args.level))
    norm.training = False; norm.norm_reward = False
    env = ProgressivePPOEnv(fixed_stage=args.level, vision=args.vision)
    totals = dict(capture=0, red_collision=0, target_contact=0, timeout=0)
    state = dict(action=np.zeros(2,np.float32), observation=np.zeros(40,np.float32), info={},
                 totals=totals, stage=args.level, obstacles=STAGES[args.level]["obstacles"])
    rng = np.random.default_rng(None if args.random else args.seed)
    obs, _ = env.reset(seed=int(rng.integers(1_000_000)) if args.random else args.seed)
    state["observation"] = obs
    if args.smoke_steps:
        try:
            for i in range(args.smoke_steps):
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    obs, _ = env.reset(seed=args.seed + i + 1)
            assert obs.shape == (40,) and action.shape == (2,)
            if args.vision == "rendered":
                assert env.vision.image is not None
                print("Camera image:", env.vision.image.shape)
            print(f"OK: {args.smoke_steps} PPO steps, {args.vision} vision, {env.audited_curriculum()}")
        finally:
            norm.close()
            env.close()
        return
    display_data = mujoco.MjData(env.model)
    rx = SimpleQueue()
    try:
        with mujoco.viewer.launch_passive(env.model, display_data, key_callback=rx.put) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[1] = 0; viewer.opt.geomgroup[3] = 1
                viewer.cam.lookat[:] = [0,0,0]
                viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 6.0, -78, 90
            playback = Playback(viewer,display_data,args.speed,args.fps,
                lambda view,sim,laser:draw(view,sim,args.layers,laser),
                lambda sim,laser,current_fps:overlay(sim,laser,current_fps,state))
            env.on_display_sample = playback.on_sample
            playback.begin_episode(env)
            while viewer.is_running():
                while not rx.empty(): rx.get_nowait()
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                state["action"] = np.asarray(action,np.float32).reshape(2).copy()
                obs, reward, terminated, truncated, info = env.step(state["action"])
                state["observation"], state["info"] = obs, info
                if args.camera_window and env.vision.image is not None:
                    cv = env.vision.cv
                    frame = cv.cvtColor(env.vision.image, cv.COLOR_RGB2BGR)
                    if env.detection is not None:
                        x0, y0, x1, y1 = map(int, env.detection.box)
                        cv.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                    cv.imshow("MicroROS onboard camera", frame)
                    cv.waitKey(1)
                if terminated or truncated:
                    outcome = info.get("outcome", "") or "timeout"
                    totals[outcome] = totals.get(outcome,0)+1
                    print(f"L{args.level} episode {sum(totals.values())}: {outcome}; "
                          f"distance={info['distance']:.3f}m reward={reward:.3f}",flush=True)
                    if args.episodes and sum(totals.values()) >= args.episodes:
                        break
                    if not args.loop: break
                    obs, _ = env.reset(seed=int(rng.integers(1_000_000)) if args.random
                                       else args.seed+sum(totals.values()))
                    state["observation"], state["info"] = obs, {}
                    playback.begin_episode(env)
    finally:
        if args.camera_window and env.vision.cv is not None:
            env.vision.cv.destroyAllWindows()
        norm.close()
        env.close()


if __name__ == "__main__":
    main()
