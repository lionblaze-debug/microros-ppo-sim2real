"""Controlled braking and instrumented/uninstrumented repeat checks."""
import numpy as np
import torch

from algorithm_v12.diagnose import OUT, POLICY, Probe, clearance, reasons, save
from hardware_v11.environment import HardwareEnv
from hardware_v11.smoke import load_policy
from hardware_v11.verify import place


def main():
    torch.set_num_threads(1)
    model,norm = load_policy(POLICY)
    base,probe = HardwareEnv(),Probe()
    parity = []
    try:
        for seed in (740010,740011):
            left,_ = base.reset(seed=seed)
            right,_ = probe.reset(seed=seed)
            step = 0
            while True:
                np.testing.assert_array_equal(left,right)
                action,_ = model.predict(norm.normalize_obs(left),deterministic=True)
                probe_action,_ = model.policy.predict(norm.normalize_obs(right),deterministic=True)
                np.testing.assert_array_equal(action,probe_action)
                left,lr,ld,lt,li = base.step(action)
                right,rr,rd,rt,ri = probe.step(probe_action)
                geometry = probe.geometry()
                clearance(probe,1)
                clearance(probe,4)
                reasons(probe,right,geometry,ri["estimate_error"])
                np.testing.assert_array_equal(base.data.qpos,probe.data.qpos)
                assert (lr,ld,lt,li["outcome"])==(rr,rd,rt,ri["outcome"])
                step += 1
                if ld or lt:
                    parity.append(dict(seed=seed,steps=step,outcome=li["outcome"]))
                    break
    finally:
        base.close()
        probe.close()
        norm.close()
    env = HardwareEnv(level=1,gimbal="fixed")
    brake = []
    try:
        for throttle in (.25,.50,.75,1.):
            place(env,red=(-1.5,0.,0.),blue=(1.7,1.4,0.))
            for _ in range(26):
                env.step([throttle,0.])
            start = env.data.qpos[env.red_q:env.red_q+2].copy()
            speed = float(abs(env.data.qvel[env.red_v]))
            for k in range(20):
                _,_,done,trunc,_=env.step([0.,0.])
                if done or trunc:
                    raise RuntimeError("Braking fixture ended early")
                if abs(env.data.qvel[env.red_v])<.02:
                    break
            brake.append(dict(throttle=throttle, initial_mps=speed, stop_seconds=(k+1)*.05,
                              stop_m=float(np.linalg.norm(env.data.qpos[env.red_q:env.red_q+2]-start))))
    finally:
        env.close()
    save(OUT/"diagnostic_controls.json",dict(parity=parity,braking=brake))


if __name__=="__main__":
    main()
