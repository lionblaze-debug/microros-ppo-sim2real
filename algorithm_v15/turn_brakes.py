"""New turning and arc braking measurements in the locked MuJoCo plant."""
import numpy as np

from algorithm_v12.diagnose import freeze,save
from algorithm_v15.env import DiagnosticEnv,OUT
from envs.evader import wrap
from hardware_v11.verify import place


def main():
    env=DiagnosticEnv("static_empty",gimbal="fixed")
    rows=[]
    try:
        for action in ((0.,-.5),(0.,.5),(0.,-1.),(0.,1.),(.45,-.45),(.45,.45)):
            place(env,red=(0.,0.,0.),blue=(1.65,1.6,0.))
            for _ in range(22):
                env.step(action)
            d=env.data
            xy=d.qpos[env.red_q:env.red_q+2].copy()
            yaw=env.yaw(d.xmat[env.red_body])
            initial_w=float(d.qvel[env.red_v+5])
            initial_v=float(np.linalg.norm(d.qvel[env.red_v:env.red_v+2]))
            trace=[]
            for n in range(1,31):
                _,_,done,trunc,info=env.step([0.,0.])
                assert not(done or trunc)
                angular=float(d.qvel[env.red_v+5])
                linear=info["diagnostic"]["red_speed_mps"]
                trace.append(dict(s=n*.05,yaw_rad=float(wrap(env.yaw(d.xmat[env.red_body])-yaw)),
                    position_delta_m=float(np.linalg.norm(d.qpos[env.red_q:env.red_q+2]-xy)),
                    omega_rad_s=angular,v_mps=linear))
                if abs(angular)<.07 and linear<.02:
                    break
            rows.append(dict(action=action,initial_v_mps=initial_v,initial_omega_rad_s=initial_w,
                stop_s=n*.05,angular_sweep_rad=max(abs(x["yaw_rad"]) for x in trace),
                translation_m=max(x["position_delta_m"] for x in trace),trace=trace))
    finally:
        env.close()
    save(OUT/"turn_braking.json",dict(hardware_lock_sha256=freeze(),rows=rows,real_vehicle="PENDING_REAL"))


if __name__=="__main__":
    main()
