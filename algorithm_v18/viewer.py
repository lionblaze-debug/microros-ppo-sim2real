"""Clearly labelled v1.8 real-time viewer for teacher, BC and PPO policies."""
import argparse
import json
from pathlib import Path
from queue import SimpleQueue

import mujoco
import mujoco.viewer
import numpy as np
import torch

from algorithm_v16.viewer import V16DisplayEnv
from deployment.action_adapter import twist
from hardware_v11.smoke import load_policy
from hardware_v11.viewer import draw
from hardware_v11.viewer_playback import Playback
from algorithm_v18.expert import reference_action


def overlay(env,laser,fps,state):
    data=env.data
    true_distance=float(np.linalg.norm(data.xpos[env.blue_body,:2]-data.xpos[env.red_body,:2]))
    target=env.fusion.observation(env.tick*env.dt,env.pose,env.measured)
    fused=bool(target[4]);estimate=float(np.linalg.norm(target[:2])) if fused else None
    est_text=f"{estimate:.2f}m age {target[5]:.2f}s" if estimate is not None else "invalid"
    action_twist=twist(state["action"],env.cfg["red"])
    ray=state["observation"][34:37]
    bearing=float(np.degrees(np.arctan2(ray[0],ray[1]))) if ray[2]>.5 else None
    bearing_text="invalid" if bearing is None else f"{bearing:+.1f}deg"
    terms=state["info"].get("reward_terms",{})
    reward_text=" ".join(f"{k}:{v:+.2f}" for k,v in terms.items())
    labels=("POLICY MODE / LEVEL / OBSTACLES / OUTCOME\n"
        "True distance / fused estimate\nCamera bearing / fusion valid / hold\n"
        "Policy action v,w / mapped command / measured twist\n"
        "Reward terms\nSim time / lidar phase / points / Viewer FPS\n"
        "Captures / red collisions / target contacts / timeouts")
    outcome=state["info"].get("outcome","") or "running"
    values=(f"{state['mode']} / {env.level} / {env.obstacle_count} / {outcome}\n"
        f"{true_distance:.2f}m / {est_text}\n{bearing_text} / {int(fused)} / {env.hold:.2f}s\n"
        f"{action_twist[0]:+.2f},{action_twist[1]:+.2f} / {env.red.last[0]:+.2f},{env.red.last[1]:+.2f} / "
        f"{env.measured[0]:+.2f},{env.measured[1]:+.2f}\n{reward_text or '—'}\n"
        f"{env.tick*env.dt:.2f}s / {np.degrees(laser.phase)%360:.0f}deg / {laser.count} / {fps:.0f}fps\n"
        f"{state['totals']['capture']} / {state['totals']['red_collision']} / "
        f"{state['totals']['target_contact']} / {state['totals']['timeout']}")
    return [(mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,labels,values)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("reference","bc","ppo","bc-ppo","bc-reg"),required=True)
    parser.add_argument("--model",type=Path,help="paired model directory; not used in reference diagnostic mode")
    parser.add_argument("--obstacles",type=int,choices=range(7),default=0)
    parser.add_argument("--static-target",action="store_true")
    parser.add_argument("--seed",type=int,default=791301)
    parser.add_argument("--random",action="store_true")
    parser.add_argument("--loop",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--speed",type=float,default=1.0)
    parser.add_argument("--fps",type=float,default=60.)
    parser.add_argument("--layers",nargs="*",choices=["live","current","last","sectors","camera"],default=["live","current","last"])
    args=parser.parse_args()
    if args.speed<=0 or args.fps<=0: parser.error("speed and fps must be positive")
    if args.mode=="reference":
        if args.model is not None: parser.error("reference diagnostic mode does not load a student model")
        model=normalizer=metadata=None
        mode_label="REFERENCE / PRIVILEGED DIAGNOSTIC ONLY"
    else:
        if args.model is None: parser.error("student modes require --model")
        model,normalizer=load_policy(args.model)
        metadata=json.loads((args.model/"metadata.json").read_text(encoding="utf-8"))
        allowed={"bc":{"pure_bc"},"ppo":{"random_ppo"},"bc-ppo":{"bc_init_ppo"},
                 "bc-reg":{"bc_reg_ppo","bc_reg_grad10"}}
        if metadata.get("kind") not in allowed[args.mode]:
            normalizer.close(); parser.error(f"model kind {metadata.get('kind')!r} does not match --mode {args.mode}")
        mode_label=f"{args.mode.upper()} / STUDENT ONLY / seed {metadata.get('seed')}"
    torch.set_num_threads(1)
    env=V16DisplayEnv(obstacle_count=args.obstacles,stationary_target=args.static_target)
    state=dict(action=np.zeros(2,np.float32),observation=np.zeros(40,np.float32),info={},mode=mode_label,
        totals=dict(capture=0,red_collision=0,target_contact=0,timeout=0))
    rng=np.random.default_rng(None if args.random else args.seed)
    obs,_=env.reset(seed=int(rng.integers(1_000_000)) if args.random else args.seed)
    state["observation"]=obs
    display=mujoco.MjData(env.model);rx=SimpleQueue()
    try:
        with mujoco.viewer.launch_passive(env.model,display,key_callback=rx.put) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[1]=0;viewer.opt.geomgroup[3]=1
                viewer.cam.lookat[:]=[0,0,0];viewer.cam.distance,viewer.cam.elevation,viewer.cam.azimuth=6.,-78,90
            playback=Playback(viewer,display,args.speed,args.fps,
                lambda view,sim,laser:draw(view,sim,args.layers,laser),
                lambda sim,laser,current_fps:overlay(sim,laser,current_fps,state))
            env.on_display_sample=playback.on_sample;playback.begin_episode(env)
            while viewer.is_running():
                while not rx.empty():rx.get_nowait()
                action=reference_action(env) if args.mode=="reference" else model.predict(
                    normalizer.normalize_obs(obs),deterministic=True)[0]
                state["action"]=np.asarray(action,np.float32).reshape(2)
                obs,reward,terminated,truncated,info=env.step(state["action"])
                state["observation"],state["info"]=obs,info
                if terminated or truncated:
                    cause=info["outcome"] or "timeout"
                    state["totals"][cause]=state["totals"].get(cause,0)+1
                    print(f"{mode_label}: episode {sum(state['totals'].values())} {cause}; distance={info['distance']:.3f}m reward={reward:.3f}")
                    if not args.loop: break
                    obs,_=env.reset(seed=int(rng.integers(1_000_000)) if args.random else args.seed+sum(state["totals"].values()))
                    state["observation"],state["info"]=obs,{}
                    playback.begin_episode(env)
    finally:
        if normalizer is not None:normalizer.close()
        env.close()


if __name__=="__main__":main()
