"""Fixed-command MuJoCo fixtures separate capture, motion reward and braking."""
import numpy as np

from algorithm_v12.diagnose import freeze,save
from algorithm_v15.env import DiagnosticEnv,OUT
from hardware_v11.verify import place


def probe(distance, speed, blue_speed, heading):
    env=DiagnosticEnv("static_empty" if blue_speed==0 else "dynamic_empty",gimbal="fixed")
    try:
        place(env,red=(-.6,0.,0.),blue=(-.6+distance,0.,heading))
        env.evader.command=lambda *_:np.array([blue_speed,0.])
        trace=[]
        for _ in range(100):
            obs,reward,done,trunc,info=env.step([speed/env.cfg["red"]["v_max"],0.])
            trace.append(dict(t=env.tick*env.dt,range_m=info["distance"],reward=float(reward),
                               outcome=info["outcome"],terms=info["reward_terms"],**info["diagnostic"]))
            if done or trunc:
                break
        near=[r for r in trace if r["range_window"]]
        return dict(initial_distance_m=distance,red_command_mps=speed,blue_command_mps=blue_speed,
          blue_heading_deg=float(np.degrees(heading)),outcome=trace[-1]["outcome"] or "diagnostic_horizon",
          max_hold_s=max(r["hold_s"] for r in trace),near_steps=len(near),
          near_closing_failure=sum(not r["capture_closing_ok"] for r in near),
          near_progress_failure=sum(not r["capture_progress_ok"] for r in near),
          positive_progress_but_too_fast=sum((r["terms"]["progress"]>0 and not r["capture_closing_ok"]) for r in near),
          reward_terms={k:float(sum(r["terms"][k] for r in trace)) for k in trace[0]["terms"]},
          trace=trace)
    finally:
        env.close()


def main():
    cases=[(.60,v,0.,0.) for v in (.06,.12,.22,.35,.48)]
    cases+= [(.65,v,.16,h) for v in (0.,.08,.20,.40) for h in (0.,np.pi)]
    rows=[probe(*case) for case in cases]
    save(OUT/"reward_probe.json",dict(hardware_lock_sha256=freeze(),fixtures=rows,production_unchanged=True))
    print([(r["red_command_mps"],r["blue_heading_deg"],r["outcome"],r["max_hold_s"]) for r in rows],flush=True)


if __name__=="__main__":
    main()
