"""Isolate the encoder baseline inherited from a previous episode."""
import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v13.calibrate import OUT
from algorithm_v13.experiment import SafetyEnv
from scripts.train_hardware_v11 import CourseEnv


def collect(constructor, reuse):
    env=constructor()
    try:
        if reuse:
            env.reset(seed=740009)
            for _ in range(12):
                env.step(np.array([.70,.25]))
        obs,_=env.reset(seed=740010)
        result=dict(reference=env.red.last_count.tolist(),actual=env.red.counts().tolist(),
                    pwm_before=env.red.pwm.tolist())
        for _ in range(5):
            env.step(np.zeros(2))
        result.update(odom=env.odom_local.tolist(),pwm_after=env.red.pwm.tolist(),
                      qpos=env.data.qpos.tolist(),obs=env.observe().tolist())
        return result
    finally:
        env.close()


def main():
    f=lambda:SafetyEnv(enabled=False,level=4)
    locked_fresh=collect(lambda:CourseEnv(level=4),False)
    locked_reused=collect(lambda:CourseEnv(level=4),True)
    fixed_fresh=collect(f,False)
    fixed_reused=collect(f,True)
    assert locked_reused["reference"]!=locked_reused["actual"]
    assert locked_reused["qpos"]!=locked_fresh["qpos"]
    assert locked_fresh==fixed_fresh==fixed_reused
    save(OUT/"reset_regression.json",dict(status="PASS",locked_fresh=locked_fresh,
        locked_reused=locked_reused,v13_fresh=fixed_fresh,v13_reused=fixed_reused,
        hardware_lock_sha256=freeze()))
    print("Identical fresh/reused v1.3 reset; locked reused reset leaks prior counts.",flush=True)


if __name__=="__main__":
    main()
