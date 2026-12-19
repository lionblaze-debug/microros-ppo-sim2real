"""Paired initial visibility and parked-chassis sensor acquisition probe."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v15.env import DEV, OUT, TASKS, DiagnosticEnv


def case(task):
    env=DiagnosticEnv(task)
    rows=[]
    try:
        for seed in DEV:
            env.reset(seed=seed)
            detection=env.vision.capture(env.model,env.data,env.optics,np.random.default_rng(519))
            initial_yaw_offset=env.spawn_record["relative_heading"]
            first_cam=first_fusion=None
            camera=fusion=0
            for step in range(1,41):
                obs,_,done,trunc,info=env.step([0.,0.])
                camera+=bool(obs[36])
                fusion+=bool(obs[28])
                if first_cam is None and obs[36]:
                    first_cam=step*.05
                if first_fusion is None and obs[28]:
                    first_fusion=step*.05
                if done or trunc:
                    break
            rows.append(dict(seed=seed,visually_detectable_at_reset=detection is not None,
                initial_yaw_offset_rad=initial_yaw_offset,first_camera_s=first_cam,first_fusion_s=first_fusion,
                observed_steps=step,camera_steps=camera,fusion_steps=fusion,outcome=info["outcome"]))
    finally:
        env.close()
    return task,rows


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        report=dict(pool.map(case,TASKS))
    save(OUT/"visibility_probe.json",dict(hardware_lock_sha256=freeze(),rows=report,
        chassis_action=[0.,0.],exposure_s=2.,camera_noiseseed_isolated=True,holdout_used=False))


if __name__=="__main__":
    main()
