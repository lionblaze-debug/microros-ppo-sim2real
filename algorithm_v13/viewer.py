"""Realtime safety overlay on the locked substep Viewer."""
import argparse
import json
import sys

import numpy as np

from algorithm_v12.viewer import load_bundle
from algorithm_v13.experiment import SafetyMixin
from deployment.action_adapter import twist
from hardware_v11 import smoke, viewer


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--safety",choices=("on","off"),default="off")
    args,remaining=parser.parse_known_args()
    enabled=args.safety=="on"
    old_display,old_overlay,old_load = viewer.DisplayEnv,viewer.overlay,smoke.load_policy
    argv=sys.argv

    class SafetyDisplay(SafetyMixin,old_display):
        safety_enabled=enabled

        def reset(self,**kwargs):
            self.ppo_twist=np.zeros(2)
            return super().reset(**kwargs)

        def step(self,action):
            self.ppo_twist=twist(action,self.cfg["red"])
            return super().step(action)

    def overlay(sim,laser,fps,details):
        scale,pos,text,_=old_overlay(sim,laser,fps,False)
        if details:
            decision=sim.last_decision
            actual=np.round(sim.measured,2)
            packet=sim.clock.current("camera",sim.hw["fusion"]["max_camera_age_s"])
            bearing=sim.fusion.camera_geometry(packet) if packet is not None else None
            camera="--" if bearing is None else f"{np.degrees((bearing[1]-sim.pose[2]+np.pi)%(2*np.pi)-np.pi):.0f}°"
            age="--" if decision.scan_age_s is None else f"{decision.scan_age_s:.2f}s"
            danger="--" if decision.danger_deg is None else f"{decision.danger_deg:.0f}°"
            text += (f"\nPPO {np.round(sim.ppo_twist,2)} | Safe {np.round(decision.safe,2)} | Actual {actual}"
                     f"\nStop {decision.stop_m:.3f}m | Radar {danger} / {age} | Camera {camera} | Fused {sim.fusion.valid}"
                     f"\nSafety {args.safety} / {decision.reason} | count {sim.interventions} | last {sim.last_result or '--'}")
        return scale,pos,text,None

    def load(path):
        meta=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
        return load_bundle(path) if "recurrent" in meta else old_load(path)

    try:
        viewer.DisplayEnv=SafetyDisplay
        viewer.overlay=overlay
        smoke.load_policy=load
        sys.argv=[argv[0],*remaining]
        viewer.main()
    finally:
        viewer.DisplayEnv,viewer.overlay,smoke.load_policy=old_display,old_overlay,old_load
        sys.argv=argv


if __name__=="__main__":
    main()
