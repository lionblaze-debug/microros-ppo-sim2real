import argparse
import json
from pathlib import Path
from queue import SimpleQueue

import mujoco.viewer
import numpy as np

from hardware_v11.viewer_playback import DisplayEnv, Playback
from scripts.visualize import line
from sensors.lidar import rotation, sectors


def dot(scene,point,rgba,size=.009):
    if scene.ngeom>=scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([size,0,0]),point,np.eye(3).ravel(),np.array(rgba,np.float32))
    scene.ngeom += 1


def draw(viewer,env,layers,laser):
    scene,d = viewer.user_scn,env.data
    scene.ngeom = 0
    t = env.tick*env.dt
    origin = d.site_xpos[env.lidar_site]
    if "live" in layers and laser.endpoint is not None:
        line(scene,laser.origin,laser.endpoint,[1,.27,.20,1],4)
    if "current" in layers:
        for point in laser.current[::3]:
            dot(scene,point,[1,.65,.08,1])
    if "last" in layers:
        for point in laser.last[::3]:
            dot(scene,point,[.05,.72,1,1])
    if "sectors" in layers and env.scan is not None:
        yaw = env.yaw(d.xmat[env.red_body])
        for i,dist in enumerate(sectors(env.scan)):
            a = yaw-np.pi+(i+.5)*np.pi/12
            line(scene,origin,origin+min(dist,4.)*np.array([np.cos(a),np.sin(a),0]),[.45,.4,1,.5],1)
    if "camera" in layers:
        start = d.site_xpos[env.optics]
        r = d.site_xmat[env.optics].reshape(3,3)
        v = env.vision
        corners = [(0,0),(v.width,0),(v.width,v.height),(0,v.height)]
        def project(p,depth):
            return start+r@np.array([depth,depth*(v.width/2-p[0])/v.f,depth*(v.height/2-p[1])/v.f])
        far = [project(p,.8) for p in corners]
        for i,p in enumerate(far):
            line(scene,start,p,[1,.65,.1,.8],2)
            line(scene,p,far[(i+1)%4],[1,.65,.1,.8],2)
        if env.detection is not None:
            box = env.detection.box
            if env.vision_mode=="rendered":
                pixels = [(box[0],box[1]),(box[2],box[1]),(box[2],box[3]),(box[0],box[3])]
                rect = [project(p,.38) for p in pixels]
                for i,p in enumerate(rect):
                    line(scene,p,rect[(i+1)%4],[.1,1,.27,1],3)
            ray = r@env.detection.unit_ray()
            line(scene,start,start+ray,[.1,1,.27,1],2)
        target = env.fusion.observation(t,env.pose,env.measured)
        if target[4]:
            yaw = env.yaw(d.xmat[env.red_body])
            point = d.xpos[env.red_body]+np.r_[rotation(yaw)@target[:2],.075]
            dot(scene,point,[1,.1,.8,1],.028)


def detail_overlay(env):
    now = env.tick*env.dt
    camera,scan = [env.clock.latest.get(x) for x in ("camera","scan")]
    def timing(p):
        return "--" if p is None else f"{p.sample_timestamp:.3f} / {p.age(now)*1000:.0f} ms"
    def f(v):
        return np.array2string(np.asarray(v),precision=1)
    labels = ("Sim t / laser phase / points\nScan stamp / age\nImage stamp / age / rate\n"
              "Pair skew / result\nCamera / fused\nServo cmd / actual / estimated\n"
              "Wheel goal / measured rad/s\nPID / PWM ticks\nPolicy frequency")
    values = [f"{now:.3f}s / {np.degrees(env.rotating.phase(now))%360:.1f} deg / {sum(len(p) for p in env.rotating.parts)}",
              timing(scan),timing(camera)+f" / {env.hw['camera']['hz']} Hz",
              str(env.fusion.skew)+" / "+env.fusion.reason,
              f"{env.detection is not None} / {env.fusion.valid}",
              f(env.gimbal.request)+" / "+f(np.degrees(env.data.qpos[env.servo_joint]))+" / "+f(np.degrees(env.gimbal.estimated)),
              f(env.red.requested_rad_s)+" / "+f(env.data.qvel[env.wheel_vel_ids]*env.signs),
              f(env.red.pid)+" / "+f(env.red.pwm),str(env.hw["policy_hz"])+" Hz"]
    return (mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
            labels,"\n".join(values))


def overlay(env,laser,fps,details=False):
    now = env.tick * env.dt
    measurement = "no return" if laser.range_m is None else f"{laser.range_m:.3f}m"
    summary = (f"t {now:.3f}s  |  phase {np.degrees(laser.phase)%360:05.1f} deg  |  turn {laser.turn}\n"
               f"pts {laser.count} / total {laser.total}  |  {measurement}  |  sync {fps:.1f} fps")
    compact = mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,summary,None
    return [compact,detail_overlay(env)] if details else compact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["solo","manual","scene","ppo"],default="scene")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--vision",choices=["fast","rendered"],default="fast")
    parser.add_argument("--gimbal",choices=["fixed","manual","track"],default="track")
    parser.add_argument("--view",choices=["world","onboard"],default="world")
    parser.add_argument("--layers",nargs="*",choices=["live","current","last","sectors","camera"],default=[])
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--details",action="store_true",help="also display expanded device diagnostics")
    parser.add_argument("--speed",type=float,default=1.)
    parser.add_argument("--fps",type=float,default=60.,help="viewer synchronization rate cap")
    parser.add_argument("--seed",type=int,default=16312)
    parser.add_argument("--random",action="store_true")
    parser.add_argument("--smoke-steps",type=int,default=0)
    args = parser.parse_args()
    if not (np.isfinite(args.speed) and args.speed>0 and np.isfinite(args.fps) and args.fps>0):
        parser.error("Playback speed and FPS must be finite and positive")
    if args.mode=="ppo" and args.model is None:
        parser.error("PPO requires an aligned paired checkpoint")
    if args.mode=="ppo" and (args.vision!="fast" or args.gimbal!="track"):
        parser.error("The locked PPO checkpoint uses fast vision and tracking gimbal")
    solo = args.mode=="solo"
    env = DisplayEnv(level=1 if solo else 4,vision=args.vision,gimbal=args.gimbal,solo=solo)
    if args.mode=="ppo":
        import torch
        from hardware_v11.smoke import load_policy
        torch.set_num_threads(1)
        model,norm = load_policy(args.model)
    rx = SimpleQueue()
    action = np.zeros(2)
    obs,_ = env.reset(seed=args.seed)
    if args.mode=="ppo":
        model.predict(norm.normalize_obs(obs),deterministic=True)
    display_data = mujoco.MjData(env.model)
    steps = 0
    try:
        with mujoco.viewer.launch_passive(env.model,display_data,key_callback=rx.put) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[1] = 0
                viewer.opt.geomgroup[3] = 1
                if args.view=="onboard":
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = env.model.camera("onboard").id
                else:
                    viewer.cam.lookat[:] = [0,0,0]
                    viewer.cam.distance = .52 if solo else 6
                    viewer.cam.elevation = -27 if solo else -78
                    viewer.cam.azimuth = 136 if solo else 90
            playback = Playback(viewer,display_data,args.speed,args.fps,
                                lambda view,sim,laser: draw(view,sim,args.layers,laser),
                                (lambda sim,laser,fps: overlay(sim,laser,fps,args.details))
                                if args.timing or args.details else None,bool(args.smoke_steps))
            env.on_display_sample = playback.on_sample
            playback.begin_episode(env)
            while viewer.is_running():
                while not rx.empty():
                    key = rx.get_nowait()
                    if args.mode in ("manual","solo"):
                        drive = {87:(.4,0),83:(-.4,0),65:(0,.4),68:(0,-.4),32:(0,0)}
                        if key in drive:
                            action[:] = drive[key]
                    if args.gimbal=="manual":
                        delta = {263:(5,0),262:(-5,0),265:(0,-5),264:(0,5)}
                        if key in delta:
                            env.gimbal.manual_cmd += delta[key]
                        if key==82:
                            env.gimbal.manual_cmd = env.gimbal.zero.copy()
                if args.mode=="ppo":
                    action,_ = model.predict(norm.normalize_obs(obs),deterministic=True)
                obs,_,done,truncated,_ = env.step(action)
                steps += 1
                if args.smoke_steps and steps>=args.smoke_steps:
                    print(json.dumps(dict(control_steps=steps,**playback.summary())),flush=True)
                    break
                if done or truncated:
                    with viewer.lock():
                        obs,_ = env.reset(seed=None if args.random else args.seed)
                        action[:] = 0
                    playback.begin_episode(env)
    finally:
        if args.mode=="ppo":
            norm.close()
        env.close()


if __name__ == "__main__":
    main()
