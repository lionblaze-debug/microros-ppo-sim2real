import argparse
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace

import mujoco
import mujoco.viewer
import numpy as np
import torch

from scripts.train import load_bundle
from scripts.visualize import debug as draw_v10, line
from sensors.lidar import direction
from v11.audit import OLD, deterministic_action
from v11.environment import CELLS, ExperimentEnv
from v11.train import paired_load

FAILURES = (5207,5209,5211,5212)


def diagnostics(viewer, env, obs, info, counts, inference, action):
    overlay_free_view = SimpleNamespace(user_scn=viewer.user_scn,set_texts=lambda *_:None)
    draw_v10(overlay_free_view,env,obs,info,counts,inference)
    a = info["audit"]
    if a["cam_bearing"] is not None:
        yaw = env.yaw(env.data.xmat[env.red_body])
        cam = env.detection
        bearing_now = cam.bearing+cam.pose[2]-env.pose[2]
        origin = env.data.site_xpos[env.optics]
        end = origin + np.r_[direction(yaw+bearing_now)*1.2,0.]
        line(viewer.user_scn,origin,end,[.4,1,.12,1],3)
    else:
        bearing_now = None
    association = bool(env.fusion.valid)
    history = a["historical"]
    labels = ("Vision\nRadar association\nFusion / history\nCamera bearing\nFusion age\n"
              "Red speed\nPPO action\nDrive command\nCapture hold\nSensor failure\nOutcome\nInference")
    values = [str(env.detection is not None),str(association),f"{a['fusion']} / {history}",
              "--" if bearing_now is None else f"{np.degrees(bearing_now):.1f} deg",
              f"{a['estimate_age_s']:.2f} s",f"{a['red_v']:.2f} m/s",
              np.array2string(action,precision=2),
              np.array2string(env.red.last,precision=2),
              f"{a['hold_s']:.2f} s",a["reason"],info["outcome"] or "--",f"{inference:.2f} ms"]
    return None,None,labels,"\n".join(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",type=Path)
    parser.add_argument("--failure",type=int,choices=FAILURES)
    parser.add_argument("--seed",type=int,default=11801)
    parser.add_argument("--cell",choices=CELLS)
    parser.add_argument("--speed",type=float,default=1.0)
    parser.add_argument("--loop",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--random",action="store_true")
    parser.add_argument("--debug",action="store_true")
    parser.add_argument("--smoke-steps",type=int,default=0)
    args = parser.parse_args()
    if args.speed<=0 or (args.failure and (args.model or args.cell or args.random)):
        parser.error("Positive speed required. Failure playback uses its original fixed seed and checkpoint.")
    torch.set_num_threads(1)
    if args.failure or args.model is None:
        policy,norm,meta = load_bundle(OLD/"step_0010240")
        dim = 34
    else:
        policy,norm,meta = paired_load(args.model)
        dim = meta["observation_dim"]
    env = ExperimentEnv(meta["environment"], observation_dim=dim,
                        cell=args.cell,audit=args.debug,profile=args.debug)
    rng = np.random.default_rng(args.seed)
    def reset():
        seed = args.failure or (int(rng.integers(20000,40000)) if args.random else args.seed)
        return env.reset(seed=seed)[0]
    obs = reset()
    played = 0
    counts = dict(capture=0,collision=0)
    try:
        with mujoco.viewer.launch_passive(env.model,env.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0,0,0]
                viewer.cam.distance,viewer.cam.elevation,viewer.cam.azimuth = 6.2,-84,90
                viewer.opt.geomgroup[1] = 0
                viewer.opt.geomgroup[3] = 1
            while viewer.is_running():
                start = perf_counter()
                normalized = norm.normalize_obs(obs)
                if args.debug:
                    action, raw_action = deterministic_action(policy, normalized)
                else:
                    action,_ = policy.predict(normalized,deterministic=True)
                inference = (perf_counter()-start)*1000
                with viewer.lock():
                    obs,_,done,truncated,info = env.step(action)
                    if args.debug:
                        text = diagnostics(viewer,env,obs,info,counts,inference,raw_action)
                if args.debug:
                    viewer.set_texts(text)
                viewer.sync()
                played += 1
                if args.smoke_steps and played>=args.smoke_steps:
                    print(f"Viewer completed {played} policy steps")
                    break
                sleep(max(0,env.cfg["control_dt"]/args.speed-(perf_counter()-start)))
                if done or truncated:
                    counts["capture"] += info["outcome"]=="capture"
                    counts["collision"] += info["target_contact"] or info["red_contact"]
                    print(info["outcome"],flush=True)
                    if not args.loop:
                        break
                    sleep(.5)
                    with viewer.lock():
                        obs = reset()
    finally:
        norm.close()
        env.close()


if __name__ == "__main__":
    main()
