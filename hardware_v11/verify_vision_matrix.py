"""Matched fast/rendered camera comparison across geometry and occlusion cases."""
import json
from pathlib import Path

import mujoco
import numpy as np

from hardware_v11.environment import HardwareEnv
from hardware_v11.verify import OUT, place


def main():
    fast = HardwareEnv(level=1, vision="fast", gimbal="manual")
    rendered = HardwareEnv(level=1, vision="rendered", gimbal="manual")
    cases = []
    # Vary range, bearing, and both physical gimbal axes; keep matched poses and RNG.
    for distance in (.50, .75, 1.0, 1.5, 2.2, 3.2):
        for bearing_deg in (-25, 0, 25):
            cases.append(dict(name="range_bearing", distance=distance, bearing=bearing_deg,
                              pan=0, tilt=0, blocker=None))
    for pan, tilt in ((-35, -35), (0, -20), (30, -10), (55, 10), (-55, 20)):
        cases.append(dict(name="gimbal", distance=1.1, bearing=0, pan=pan, tilt=tilt, blocker=None))
    cases += [
        dict(name="clear_center", distance=1., bearing=0, pan=0, tilt=0, blocker=None),
        dict(name="partial_occlusion", distance=1.2, bearing=0, pan=0, tilt=0, blocker=(.55,.035,.20)),
        dict(name="center_occlusion", distance=1.2, bearing=0, pan=0, tilt=0, blocker=(.55,0,.20)),
        dict(name="nearby_interference", distance=.9, bearing=8, pan=0, tilt=0, blocker=(.50,-.12,.20)),
        dict(name="low_target", distance=.8, bearing=0, pan=0, tilt=24, blocker=None),
    ]
    try:
        for i, case in enumerate(cases):
            x = case["distance"]*np.cos(np.radians(case["bearing"]))
            y = case["distance"]*np.sin(np.radians(case["bearing"]))
            for env in (fast, rendered):
                place(env, blue=(x,y,0), obstacle=case["blocker"])
                env.data.qpos[env.servo_joint] = np.radians([case["pan"],case["tilt"]])
                mujoco.mj_forward(env.model,env.data)
            a = fast.vision.capture(fast.model,fast.data,fast.optics,np.random.default_rng(98000+i))
            b = rendered.vision.capture(rendered.model,rendered.data,rendered.optics,np.random.default_rng(98000+i))
            diff = None if a is None or b is None else float(abs(np.arctan(a.horizontal)-np.arctan(b.horizontal)))
            cases[i].update(fast_detected=a is not None, rendered_detected=b is not None,
                            angular_error_rad=diff,
                            decision_agreement=(a is None)==(b is None))
        result = dict(cases=len(cases),agreement=sum(c["decision_agreement"] for c in cases)/len(cases),
                      mismatches=[c for c in cases if not c["decision_agreement"]],
                      median_angular_error_rad=float(np.median([c["angular_error_rad"] for c in cases
                                                                if c["angular_error_rad"] is not None])),
                      p95_angular_error_rad=float(np.quantile([c["angular_error_rad"] for c in cases
                                                               if c["angular_error_rad"] is not None],.95)),
                      cases_detail=cases)
        dest=OUT/"acceptance"/"vision_matrix.json"
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k!="cases_detail"},indent=2))
    finally:
        fast.close()
        rendered.close()


if __name__=="__main__":
    main()
