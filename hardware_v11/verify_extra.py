import copy
import json

import mujoco
import numpy as np

from hardware_v11.environment import HardwareEnv
from hardware_v11.fusion import deskew
from hardware_v11.model import TIMING
from hardware_v11.radar import reconstruct_native_times
from hardware_v11.verify import OUT, place, run
from sensors.lidar import rotation


def moving_scans(env,action):
    place(env,blue=(0.,1.7,0))
    poses = {0.: (env.data.xpos[env.red_body,:2].copy(),env.yaw(env.data.xmat[env.red_body]))}
    original = env.sample
    def sample():
        original()
        poses[round(env.tick*env.dt,6)] = (env.data.xpos[env.red_body,:2].copy(),
                                            env.yaw(env.data.xmat[env.red_body]))
    env.sample = sample
    run(env,action,20)
    env.sample = original
    raw = env.clock.latest["scan"].data
    compensated,mask = deskew(raw,env.rotating,env.radar_origin,env.poses)
    body,good = env.poses.at([raw.end])
    assert good[0]
    local = env.rotating.local_rays(raw.angles)[mask]*raw.ranges[mask,None]+env.radar_origin
    frozen = local[:,:2]@rotation(body[0,2]).T+body[0,:2]
    truth = []
    for t, vector in zip(raw.geometry_timestamps[mask],local,strict=True):
        p,theta = poses[round(t,6)]
        truth.append(p+rotation(theta)@vector[:2])
    truth = np.asarray(truth)
    frozen_error = np.linalg.norm(frozen-truth,axis=1)
    corrected = np.linalg.norm(compensated[mask]-truth,axis=1)
    assert np.median(corrected)<np.median(frozen_error), (np.median(corrected),np.median(frozen_error))
    return dict(rays=len(truth),raw_rigid_median_m=float(np.median(frozen_error)),
                deskew_median_m=float(np.median(corrected)),
                raw_rigid_p95_m=float(np.quantile(frozen_error,.95)),
                deskew_p95_m=float(np.quantile(corrected,.95)))


def tracking(env):
    env.gimbal_mode = "track"
    place(env,blue=(.82,.26,np.pi/2))
    env.evader.command = lambda *_: np.array([.16,0.])
    rows = run(env,[0,0],18)
    yaw = float(np.degrees(env.data.qpos[env.servo_joint][0]))
    seen = sum(bool(row["obs"][36]) for row in rows)
    assert seen>6 and yaw>12
    env.hw["camera"]["drop"] = 1.
    no = run(env,[0,0],17)
    tail = no[-1]["obs"]
    assert not tail[36] and not tail[28] and tail[29]>.549
    env.hw["camera"]["drop"] = 0.
    back = run(env,[0,0],56)
    env.close()
    return dict(seen_tracking_steps=seen,gimbal_pan_deg=yaw,expired_target_age_s=float(tail[29]),
                visual_reacquired=bool(any(row["obs"][36] for row in back)),
                fusion_reacquired=bool(any(row["obs"][28] for row in back)),
                reacquisition_seconds=next((float(row["t"]-no[-1]["t"]) for row in back if row["obs"][36]),None))


def check_extrinsics(env):
    place(env)
    residual, attitude = [], []
    for pan,tilt in [(0,0),(25,10),(-43,-22),(90,30),(0,-60)]:
        q = np.radians([pan,tilt])
        env.data.qpos[env.servo_joint] = q
        mujoco.mj_forward(env.model,env.data)
        base = env.data.xmat[env.red_body].reshape(3,3)
        origin = env.data.xpos[env.red_body]
        true_origin = base.T@(env.data.site_xpos[env.optics]-origin)
        true_rotation = base.T@env.data.site_xmat[env.optics].reshape(3,3)
        pos,rotation = env.chain.base_transform(q)
        residual.append(np.linalg.norm(pos-true_origin))
        attitude.append(np.linalg.norm(rotation-true_rotation))
    assert max(residual)<1e-9 and max(attitude)<1e-9
    return dict(checked_poses=len(residual),max_translation_m=float(max(residual)),
                max_rotation_matrix_norm=float(max(attitude)))


def bounded_ranges(env):
    env.gimbal_mode = "fixed"
    env.hw["lidar"]["point_drop"] = 0.
    env.hw["lidar"]["sigma_m"] = [0,0]
    near, far = env.hw["lidar"]["range"]
    report = {}
    # Ray test positions are fixtures only. The unchanged rotating acquisition is used.
    for gap in (.015,.071,11.80,12.20):
        place(env,blue=(0,1.8,0))
        index = env.obstacles[0]
        env.model.geom_group[index] = 3
        env.data.mocap_pos[env.obstacle_slots[0]] = [.23+gap,0,.124+gap*np.tan(np.radians(1.25))]
        wall = env.model.geom("wall0_1").id
        original = env.model.geom_group[wall]
        env.model.geom_group[wall] = 5
        mujoco.mj_kinematics(env.model,env.data)
        # Use another turn because the initial ray was emitted before the test obstacle moved.
        run(env,[0,0],6)
        ray = env.rotating.last_raw
        result = ray.ranges[0]
        report[str(gap)] = None if not np.isfinite(result) else float(result)
        env.model.geom_group[wall] = original
        if near<gap<far:
            assert abs(result-gap)<.008
        else:
            assert not np.isfinite(result)
    return report


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    env = HardwareEnv(level=1,gimbal="fixed")
    fixture = {}
    try:
        fixture["deskew_straight"] = moving_scans(env,[.78,0])
        fixture["deskew_rotation"] = moving_scans(env,[0,.8])
        fixture["range_boundaries"] = bounded_ranges(env)
        fixture["cad_camera_chain"] = check_extrinsics(env)
        a = reconstruct_native_times(29998)
        b = reconstruct_native_times(1,a[0])
        assert b[0]>a[0] and abs(b[0]-30.001)<1e-12
        fixture["device_packet_wrap"] = [float(a[0]),float(b[0]),len(a)]
        fixture["tracking"] = tracking(env)
        assert fixture["tracking"]["visual_reacquired"]
    finally:
        env.close()
    (OUT/"specialized.json").write_text(json.dumps(fixture,indent=2,allow_nan=False))
    print(json.dumps(fixture,indent=2))


if __name__=="__main__":
    main()
