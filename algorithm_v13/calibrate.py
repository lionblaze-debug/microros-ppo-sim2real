"""Braking envelopes measured on the locked simulator."""
import json

import numpy as np

from algorithm_v12.diagnose import OUT as OLD, freeze, save
from envs.evader import wrap
from hardware_v11.environment import HardwareEnv
from hardware_v11.verify import place

OUT = OLD.parent / "algorithm_v13"


def measure():
    env = HardwareEnv(level=1,gimbal="fixed")
    rows = []
    try:
        for axis in (0,1):
            for sign in (-1,1):
                for strength in (.25,.50,.75,1.):
                    place(env,red=(0,0,0),blue=(1.7,1.4,0))
                    action = np.zeros(2)
                    action[axis] = sign*strength
                    for _ in range(26):
                        env.step(action)
                    d = env.data
                    initial = d.qpos[env.red_q:env.red_q+2].copy()
                    yaw = env.yaw(d.xmat[env.red_body])
                    speed = float(abs(d.qvel[env.red_v+5])) if axis else float(np.linalg.norm(d.qvel[env.red_v:env.red_v+2]))
                    path, first_change = [], None
                    for step in range(1,31):
                        _,_,done,truncated,_ = env.step(np.zeros(2))
                        assert not (done or truncated)
                        xy = d.qpos[env.red_q:env.red_q+2].copy()
                        theta = float(wrap(env.yaw(d.xmat[env.red_body])-yaw))
                        v = float(np.linalg.norm(d.qvel[env.red_v:env.red_v+2]))
                        w = float(abs(d.qvel[env.red_v+5]))
                        if first_change is None and (w if axis else v)<.95*speed:
                            first_change = step*.05
                        path.append(dict(t=step*.05,xy=(xy-initial).tolist(),yaw=theta,v=v,w=w))
                        if len(path)>=3 and v<.02 and w<.07:
                            break
                    rows.append(dict(axis=("rotation" if axis else "translation"), sign=sign,
                         command_fraction=strength,initial_speed=speed,first_5pct_response_s=first_change,
                         stop_s=step*.05, displacement_m=max(float(np.linalg.norm(x["xy"])) for x in path),
                         sweep_rad=max(abs(x["yaw"]) for x in path),trace=path))
    finally:
        env.close()
    result = dict(hardware_lock_sha256=freeze(),calibration="SIMULATION_ONLY",episodes=rows,
                  wheel_peak_rad_s_pending_real=71.87)
    save(OUT/"braking.json",result)
    return result


if __name__=="__main__":
    measure()
