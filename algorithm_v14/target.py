"""Dynamic target diagnostics and an independent sensor-only limiting experiment."""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import argparse

import numpy as np
import torch

from algorithm_v12.diagnose import Probe, relat, clearance, freeze, save
from algorithm_v12.viewer import load_bundle
from algorithm_v13.calibrate import OUT as V13
from algorithm_v13.experiment import SafetyEnv, episodes, summarize
from algorithm_v13.shield import linear_stop
from algorithm_v14.env import ExperimentEnv, OUT
from deployment.action_adapter import saturate, twist
from hardware_v11.verify import place
from scripts.train_hardware_v11 import DEV


class ContactProbe(SafetyEnv):
    geometry=Probe.geometry
    ray=Probe.ray


def sample(env,obs,info):
    rel,velocity=relat(env)
    rad=rel/max(np.linalg.norm(rel),1e-9)
    rot=env.data.xmat[env.red_body].reshape(3,3)[:2,:2]
    own=env.data.qvel[env.red_v:env.red_v+2]@rot
    target=own+velocity
    return dict(t=env.tick*env.dt,gap=clearance(env,4),red_toward=float(own@rad),blue_toward=float(-target@rad),
        red_speed=float(np.linalg.norm(own)),closing=float(-velocity@rad),actual_omega=float(env.data.qvel[env.red_v+5]),
        hold_s=env.hold,center_distance=info["distance"],visual=bool(obs[36]),valid=bool(obs[28]),
        fused_range=float(np.linalg.norm(obs[24:26])) if obs[28] else None,estimate_age=float(obs[29]),
        instantaneous_laser=env.geometry()["current_ray_hits_blue"],safety=info["safety"],
        brake_distance_m=float(linear_stop(own[0])),outcome=info["outcome"])


def contacts(seed):
    torch.set_num_threads(1)
    model,norm=load_bundle(V13/"runs"/f"B_{seed}"/"step_0049152")
    env=ContactProbe(enabled=True,level=4)
    result=[]
    try:
        for s in DEV:
            obs,_=env.reset(seed=s)
            tail=deque(maxlen=24)
            while True:
                act,_=model.predict(norm.normalize_obs(obs),deterministic=True)
                obs,_,done,truncated,info=env.step(act)
                tail.append(sample(env,obs,info))
                if done or truncated:
                    break
            if info["outcome"]=="target_contact":
                before=tail[-2]
                red,blue=before["red_toward"],before["blue_toward"]
                cause="blue_toward_stationary_red" if before["red_speed"]<.035 and blue>.035 else (
                    "red_dominant" if red>blue+.03 else "blue_dominant" if blue>red+.03 else "mixed_lateral")
                result.append(dict(train_seed=seed,seed=s,classification=cause,trace=list(tail)))
    finally:
        env.close()
        norm.close()
    return result


def fixtures():
    env=ContactProbe(enabled=False,level=1,gimbal="fixed")
    result=[]
    try:
        for v in (0.,.15,.25,.40):
            for angle in (0.,np.pi/2,np.pi):
                place(env,red=(0.,0.,0.),blue=(.78,0.,angle))
                env.evader.command=lambda *_:np.array([.16,0.])
                path=[]
                for _ in range(90):
                    obs,_,done,trunc,info=env.step([v/env.cfg["red"]["v_max"],0.])
                    path.append(sample(env,obs,info))
                    if done or trunc:
                        break
                result.append(dict(red_command=v,blue_command=.16,relative_yaw_deg=float(np.degrees(angle)),
                              peak_hold_s=max(r["hold_s"] for r in path),outcome=path[-1]["outcome"],
                              min_distance_m=min(r["center_distance"] for r in path),trace=path))
    finally:
        env.close()
    return result


class DynamicLimit(ExperimentEnv):
    def __init__(self,dynamic):
        super().__init__(enabled=True,level=4)
        self.dynamic=dynamic

    def step(self,action):
        scales=np.array([self.cfg["red"]["v_max"],self.cfg["red"]["omega_max"]])
        original=saturate(twist(action,self.cfg["red"]),self.cfg["red"])
        requested=original.copy()
        target=self.observe()[24:30]
        conf=self.fusion.confidence
        distance=float(np.linalg.norm(target[:2]))
        if self.dynamic and target[4] and target[5]<=.15 and conf>=.52 and distance>.01:
            forward=target[0]/distance
            closing=-float(target[:2]@target[2:4])/distance
            if abs(forward)>.65 and requested[0]*forward>0. and closing>.04:
                # Sim-only risk envelope. Require measured range, preserve the PPO heading.
                room=max(0.,distance-.205-.028-min(.07,closing*float(target[5])))
                cap=(-.16+np.sqrt(.16**2+.64*room))/.32
                requested[0]=np.copysign(min(abs(requested[0]),cap),requested[0])
        changed=abs(requested[0]-original[0])>1e-8
        obs,r,d,t,info=super().step(requested/scales if changed else action)
        if changed:
            status=info["safety"]
            status["intervened"]=True
            status["reason"]="dynamic_measured_closing+"+status["reason"]
            status["distortion"]=float(np.linalg.norm((original-np.asarray(status["applied"]))/scales))
            status["command"]=original.tolist()
        return obs,r,d,t,info


def compare(job):
    train_seed,enabled=job
    torch.set_num_threads(1)
    model,norm=load_bundle(V13/"runs"/f"B_{train_seed}"/"step_0049152")
    env=DynamicLimit(enabled)
    try:
        rows=[episodes(model,norm,env,s) for s in DEV]
        return dict(train_seed=train_seed,dynamic=enabled,summary=summarize(rows),episodes=rows)
    finally:
        env.close()
        norm.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=("contact","dynamic","all"),default="all")
    args=p.parse_args()
    locked=freeze()
    if args.phase in ("contact","all"):
        with ProcessPoolExecutor(max_workers=2) as pool:
            observations=list(pool.map(contacts,(783001,783101)))
        save(OUT/"target_contact.json",dict(hardware_lock_sha256=locked,
            contacts=[e for seed in observations for e in seed],fixtures=fixtures()))
    if args.phase in ("dynamic","all"):
        from algorithm_v14.train import lock
        with ProcessPoolExecutor(max_workers=2) as pool:
            paired=list(pool.map(compare,[(s,m) for s in (783001,783101) for m in (False,True)]))
        save(OUT/"dynamic_target_ablation.json",dict(runs=paired,hardware_lock_sha256=locked,environment_lock=lock()))


if __name__=="__main__":
    main()
