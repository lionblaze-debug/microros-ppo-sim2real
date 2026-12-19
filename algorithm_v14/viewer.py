"""Real-time 60 FPS Viewer for v1.4 standard and consistency checkpoints."""
import argparse
import json
import sys

import numpy as np

from algorithm_v12.viewer import load_bundle
from algorithm_v13.experiment import SafetyMixin
from algorithm_v14.env import FusionMixin
from algorithm_v14.train import lock
from deployment.action_adapter import twist
from hardware_v11 import smoke, viewer


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--safety",choices=("on","off"),default="on")
    args,rest=p.parse_known_args()
    base=viewer.DisplayEnv
    original=viewer.overlay
    original_load=smoke.load_policy
    argv=sys.argv

    class Display(FusionMixin,SafetyMixin,base):
        safety_enabled=args.safety=="on"
        completed=captures=collisions=brakes=brake_events=0

        def reset(self,**kwargs):
            self.parking_s=0.
            self.raw=np.zeros(2)
            self.loss=0.
            self.distortion=0.
            self.motor=np.zeros(2)
            self._last_brake=False
            return super().reset(**kwargs)

        def step(self,action):
            self.raw=twist(action,self.cfg["red"])
            obs,reward,done,truncated,info=super().step(action)
            d=info["safety"]
            self.distortion=d["distortion"]
            self.motor=d["motor_command"]
            self.brakes+=d["brake"]
            self.brake_events+=d["brake"] and not self._last_brake
            self._last_brake=d["brake"]
            self.parking_s+=self.cfg["control_dt"]*(info["path"]<.025*self.cfg["control_dt"])
            self.loss=0. if obs[28] else self.loss+self.cfg["control_dt"]
            if done or truncated:
                self.completed+=1
                self.captures+=info["outcome"]=="capture"
                self.collisions+=info["outcome"] in ("red_collision","target_contact")
            return obs,reward,done,truncated,info

    def overlay(env,laser,fps,details):
        size,where,text,_=original(env,laser,fps,False)
        if details:
            d=env.last_decision
            obs=env.observe()
            rng=f"{np.linalg.norm(obs[24:26]):.2f}m" if obs[28] else "--"
            text+=(f"\nPPO {env.raw.round(2)} | Safe {d.safe.round(2)} | Motor {np.round(env.motor,2)}"
                   f"\nMeasured {np.round(env.measured,2)} | Safety {args.safety} / {d.reason}"
                   f"\nDiff {env.distortion:.2f} | Brake events {env.brake_events} / steps {env.brakes}"
                   f"\nFusion {int(obs[28])} / {rng} | Loss {env.loss:.2f}s | Still {env.parking_s:.2f}s"
                   f"\nCapture {env.captures}/{env.completed} | Contact {env.collisions}/{env.completed}"
                   f" | last {env.last_result or '--'}")
        return size,where,text,None

    def load(path):
        meta=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
        if meta.get("environment_lock")!=lock():
            raise ValueError("Viewer requires a matching v1.4 environment lock")
        return load_bundle(path)

    try:
        viewer.DisplayEnv,viewer.overlay,smoke.load_policy=Display,overlay,load
        sys.argv=[argv[0],*rest]
        viewer.main()
    finally:
        sys.argv=argv
        viewer.DisplayEnv,viewer.overlay,smoke.load_policy=base,original,original_load


if __name__=="__main__":
    main()
