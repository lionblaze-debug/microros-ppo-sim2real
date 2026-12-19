import argparse
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import mujoco.viewer
import numpy as np

from envs.pursuit_env import PursuitEnv
from sensors.lidar import direction, rotation
from scripts.train import load_bundle


def line(scene, origin, end, rgba, width=2):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                       np.zeros(3), np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, origin, end)
    scene.ngeom += 1


def debug(viewer, env, obs, info, stats, inference):
    scene = viewer.user_scn
    scene.ngeom = 0
    data = env.data
    yaw = env.yaw(data.xmat[env.red_body])
    laser = data.site_xpos[env.lidar_site]
    if env.scan is not None:
        scan = env.scan
        rot = rotation(yaw-env.pose[2])
        sample_origin = data.xpos[env.red_body, :2] + rot @ (
            scan.pose[:2] - env.pose[:2] + rotation(scan.pose[2]) @ scan.origin)
        origin = np.r_[sample_origin, laser[2]]
        for j in range(0, len(scan.angles), 8):
            if np.isfinite(scan.ranges[j]):
                angle = scan.angles[j]+scan.pose[2]+yaw-env.pose[2]
                offset = direction(angle)*scan.ranges[j]
                line(scene, origin, origin+np.r_[offset, 0], [0, .7, .78, .75], 1)
    optics = data.site_xpos[env.optics]
    cam = data.site_xmat[env.optics].reshape(3, 3)
    for angle in (-env.camera.fov[0], env.camera.fov[0]):
        forward = cam @ np.r_[direction(angle), 0.]
        line(scene, optics, optics+env.cfg["camera"]["range"]*forward, [1, .61, .12, 1])
    if obs[29] < env.cfg["fusion"]["max_age"]-.0001:
        end = data.xpos[env.red_body].copy()
        end[:2] += rotation(yaw) @ obs[24:26]
        end[2] = laser[2]
        line(scene, laser, end, [1, .09, .8, 1], 4)
    with np.printoptions(precision=2):
        values = (f"{int(info['vision'])} / {int(info['fusion'])}", f"{float(obs[29]):.2f} s",
                  f"{obs[30]:.2f} / {info['blue_speed']:.2f} m/s",
                  f"{stats['capture']} / {stats['collision']}",
                  f"{inference:.2f} / {info['step_ms']:.2f} ms")
    viewer.set_texts((None, None,
                      "Vision / fusion\nObservation age\nRed / blue\nCaptures / collisions\nPolicy / control",
                      "\n".join(values)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6901)
    parser.add_argument("--random", action="store_true", help="sample episode seeds")
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")
    model, normalizer, meta = load_bundle(args.model)
    env = PursuitEnv(meta["environment"], level=4, shield=meta["shield"], profile=args.debug)
    rng = np.random.default_rng(None if args.random else args.seed)
    stats = {"capture": 0, "collision": 0}
    episode = 0
    obs, _ = env.reset(seed=int(rng.integers(1000000)) if args.random else args.seed)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0]
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 6.2, -84, 90
            viewer.opt.geomgroup[1] = 0
            viewer.opt.geomgroup[3] = 1
        state = None
        while viewer.is_running():
            start = perf_counter()
            action, state = model.predict(normalizer.normalize_obs(obs), state=state,
                                          deterministic=True)
            inference = (perf_counter()-start)*1000
            with viewer.lock():
                obs, reward, done, truncated, info = env.step(action)
                if args.debug:
                    debug(viewer, env, obs, info, stats, inference)
            viewer.sync()
            sleep(max(0, env.cfg["control_dt"]/args.speed-(perf_counter()-start)))
            if done or truncated:
                episode += 1
                stats["capture"] += info["outcome"] == "capture"
                stats["collision"] += info["target_contact"] or info["red_contact"]
                print(f"Episode {episode} | {info['outcome']} | distance {info['distance']:.2f} m")
                if not args.loop:
                    break
                with viewer.lock():
                    obs, _ = env.reset(seed=int(rng.integers(1000000)) if args.random else args.seed+episode)
                state = None
    normalizer.close()
    env.close()


if __name__ == "__main__":
    main()
