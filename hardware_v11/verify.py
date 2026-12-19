import copy
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.config import ROOT
from hardware_v11.clock import Scheduler
from hardware_v11.environment import HardwareEnv
from hardware_v11.fusion import deskew
from hardware_v11.model import TIMING
from hardware_v11.radar import ros_sample_view

OUT = ROOT/"outputs/hardware_v11"


def place(env,red=(0,0,0),blue=(.85,0,0),obstacle=None):
    env.reset(seed=8572)
    for q,(x,y,yaw) in [(env.red_q,red),(env.blue_q,blue)]:
        env.data.qpos[q:q+2] = [x,y]
        env.data.qpos[q+3:q+7] = [np.cos(yaw/2),0,0,np.sin(yaw/2)]
    if obstacle is not None:
        geom = env.obstacles[1]
        env.data.mocap_pos[env.obstacle_slots[1]] = obstacle
        env.model.geom_contype[geom] = 1
        env.model.geom_conaffinity[geom] = 6
        env.model.geom_group[geom] = 3
    env.configure()
    env.evader.command = lambda *_: np.zeros(2)
    mujoco.mj_forward(env.model,env.data)
    env.sample()


def run(env,action,steps):
    rows = []
    for _ in range(steps):
        obs,reward,done,truncated,info = env.step(action)
        cam = env.clock.latest.get("camera")
        scan = env.clock.latest.get("scan")
        rows.append(dict(t=env.data.time,obs=obs,info=info,cam=cam,scan=scan,reason=env.fusion.reason))
        for packet in (cam,scan):
            if packet is not None:
                assert packet.sample_timestamp <= packet.arrival_timestamp <= packet.processed_timestamp <= env.data.time+1e-8
        if done or truncated:
            break
    return rows


def scheduler_test():
    clock = Scheduler(np.random.default_rng(431))
    slow = clock.enqueue("x",.01,.01,"old",{"transport_s":.11},"camera")
    fresh = clock.enqueue("x",.02,.02,"new",{"transport_s":.01,"process_s":.01},"camera")
    clock.advance(.039)
    assert clock.current("x",.5) is None
    clock.advance(.041)
    assert clock.current("x",.5) == fresh
    clock.advance(.121)
    assert clock.late==1 and clock.current("x",.5)==fresh
    clock.advance(.25)
    assert clock.current("x",.1) is None
    dropped = clock.enqueue("x", .25,.25,"never",{"drop":1},"camera")
    clock.advance(.25)
    assert not dropped.valid and clock.current("x",.1) is None
    return dict(first_unreleased_before_s=.04,delivered=fresh.data,rejected_out_of_order=clock.late,
                newer_dropped=True,stale_expired=True,
                delayed_old_packet_completion=slow.processed_timestamp)


def radar_test():
    output = {}
    for hz in (7,10,15):
        cfg = copy.deepcopy(TIMING)
        cfg["lidar"]["rotation_hz"] = hz
        env = HardwareEnv(cfg,level=1,gimbal="fixed")
        place(env,blue=(0,1.8,0))
        rows = run(env,[0,0],20)
        scan = env.rotating.last_raw
        mode_count = [len(x.data.ranges) for x in env.clock.history["scan"]]
        error = scan.geometry_timestamps-scan.timestamps
        assert min(mode_count) >= np.floor(4500/hz) and max(mode_count) <= np.ceil(4500/hz)
        assert np.max(abs(np.diff(scan.timestamps)-1/4500))<1e-9
        assert error.min()>-1e-9 and error.max()<=env.dt+1e-9
        assert env.rotating.point_count==4501
        assert rows[0]["scan"] is None
        ray = env.rotating.local_rays(np.array([0.]))[0]
        assert ray[0]>0 and ray[2]>0
        ros = ros_sample_view(scan,env.data.time)
        assert len(ros["ranges"])==360 and ros["time_increment"] is None
        finite = scan.ranges[np.isfinite(scan.ranges)]
        assert len(finite)>100 and min(finite)>=.03 and max(finite)<=12
        points = np.column_stack([scan.timestamps,scan.geometry_timestamps,scan.angles,scan.ranges,scan.intensities])
        np.savez_compressed(OUT/f"sweep_{hz}hz.npz",samples=points,columns=["sample_s","geometry_s","angle_rad","range_m","intensity"])
        output[str(hz)] = dict(frame_counts=mode_count,period=1/hz,points_in_half_open_second=env.rotating.point_count-1,
                               point_interval_s=1/4500,max_geometry_timestamp_error_ms=float(error.max()*1000),
                               azimuth_step_deg=360*hz/4500,elevation_deg=float(np.degrees(np.arcsin(ray[2]))),
                               first_available_s=next(r["t"] for r in rows if r["scan"] is not None),
                               finite_range_minmax=[float(min(finite)),float(max(finite))])
        env.close()
    return output


def motor_test(env):
    report = {}
    for name,action in dict(forward=(.67,0),reverse=(-.67,0),left=(0,.65),
                            right=(0,-.65),arc=(.52,.36)).items():
        place(env,blue=(-1.65,1.45,0))
        run(env,action,26)
        pose = env.data.qpos[env.red_q:env.red_q+3].copy()
        yaw = env.yaw(env.data.xmat[env.red_body])
        qvel = env.data.qvel[env.wheel_vel_ids]*env.signs
        target = env.red.requested_rad_s.copy()
        speed = np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2])
        motor = env.red
        assert abs(motor.pwm).max() <= motor.hw["pwm_ticks"]
        assert np.max(abs(motor.pulses))>0
        enc, pid, pwm = motor.wheel_mps.copy(),motor.pid.copy(),motor.pwm.copy()
        run(env,[0,0],14)
        final = env.data.qpos[env.red_q:env.red_q+2]
        stop = np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2])
        ground = env.data.contact.geom
        contacts = {int(g) for pair in ground if env.floor in pair for g in pair if env.mask[g]==2}
        assert len(contacts)>=3
        report[name] = dict(position_m=pose.tolist(),yaw_rad=float(yaw),body_speed_mps=float(speed),
                            target_wheel_rad_s=target.tolist(),actual_wheel_rad_s=qvel.tolist(),
                            encoder_wheel_mps=enc.tolist(),pid_ticks=pid.tolist(),pwm_ticks=pwm.tolist(),
                            brake_displacement_m=float(np.linalg.norm(final-pose[:2])),
                            stopped_mps=float(stop),wheel_ground_count=len(contacts))
        assert stop < .09
    assert report["forward"]["position_m"][0]>.17 and report["reverse"]["position_m"][0]<-.17
    assert report["left"]["yaw_rad"]>.4 and report["right"]["yaw_rad"]<-.4
    assert report["arc"]["position_m"][1]>.03
    place(env,red=(2.03,0,0),blue=(-1.65,1.45,0))
    wall = run(env,[.9,0],34)[-1]
    assert wall["info"]["outcome"]=="red_collision"
    report["wall_collision"]=wall["t"]
    return report


def servo_test(env):
    env.gimbal_mode = "manual"
    place(env,blue=(-1.65,1.25,0))
    env.evader.command = lambda *_: np.array([.17,0])
    env.gimbal.manual_cmd = np.array([120,-110])
    first = run(env,[0,0],1)
    early = env.data.qpos[env.servo_joint].copy()
    run(env,[0,0],31)
    end = env.data.qpos[env.servo_joint].copy()
    limited = env.gimbal.request.copy()
    est = env.gimbal.estimated.copy()
    optical = env.data.site_xmat[env.optics].reshape(3,3)[:,0].copy()
    assert np.max(abs(early))<.08
    assert np.allclose(limited,[90,-90])
    assert np.degrees(end[0])>80 and np.degrees(end[1])>25
    assert np.linalg.norm(optical-[1,0,0])>.6
    env.gimbal.manual_cmd = np.array([0,-60])
    run(env,[0,0],30)
    neutral = env.data.qpos[env.servo_joint].copy()
    assert np.max(abs(neutral))<.06
    return dict(first_50ms_deg=np.degrees(early).tolist(),limited_cmd_deg=limited.tolist(),
                dual_actual_deg=np.degrees(end).tolist(),dual_estimate_deg=np.degrees(est).tolist(),
                optical_axis_world=optical.tolist(),returned_neutral_deg=np.degrees(neutral).tolist())


def fusion_test(env):
    report = {}
    for case,action,goal,command,manual,obstacle in [
            ("stationary",(0,0),(.85,0,0),(0,0),(0,-60),None),
            ("straight",(.31,0),(1.0,0,0),(0,0),(0,-60),None),
            ("red_rotation",(0,.17),(.91,0,0),(0,0),(0,-60),None),
            ("camera_only",(0,0),(.85,.12,0),(0,0),(12,-59),None),
            ("both_rotate",(0,.17),(.91,.08,0),(0,0),(-12,-60),None),
            ("moving_blue",(0,0),(.86,-.15,np.pi/2),(.26,0),(0,-60),None),
            ("beam_above_marker",(0,0),(2.15,0,0),(0,0),(0,-60),None),
            ("occluded",(0,0),(.98,0,0),(0,0),(0,-60),(.53,0,.22)),
        ]:
        place(env,blue=goal,obstacle=obstacle)
        env.gimbal.manual_cmd = np.asarray(manual)
        env.evader.command = lambda *_, c=command: np.array(c)
        errors, times, skews = [], [], []
        original = env.data.qpos[env.blue_q:env.blue_q+2].copy()
        for _ in range(20):
            row = run(env,action,1)[0]
            obs = row["obs"]
            if obs[28]:
                red = env.data.qpos[env.red_q:env.red_q+2]
                blue = env.data.qpos[env.blue_q:env.blue_q+2]
                matrix = env.data.xmat[env.red_body].reshape(3,3)
                rel = matrix[:2,:2].T@(blue-red)
                errors.append(np.linalg.norm(rel-obs[24:26]))
                times.append(row["t"])
                skews.append(abs(env.fusion.skew))
            if row["info"]["outcome"]:
                break
        report[case]=dict(valid_steps=len(times),first_valid=times[0] if times else None,
                          median_position_error_m=float(np.median(errors)) if errors else None,
                          max_abs_pair_skew_s=max(skews,default=None),
                          camera_only_at_end=bool(obs[36] and not obs[28]),
                          blue_displacement_m=float(np.linalg.norm(env.data.qpos[env.blue_q:env.blue_q+2]-original)))
    for case in ("stationary","straight","red_rotation","camera_only","both_rotate","moving_blue"):
        assert report[case]["valid_steps"]>0, report
    assert report["stationary"]["median_position_error_m"]<.15
    assert report["beam_above_marker"]["valid_steps"]==0 and report["beam_above_marker"]["camera_only_at_end"]
    assert report["occluded"]["valid_steps"]==0
    return report


def rendered_test(fast):
    rendered = HardwareEnv(level=1,vision="rendered",gimbal="manual")
    comparisons = []
    for bx,by in [(.75,0),(1.25,.15),(.9,-.22),(.86,.34),(.95,1.4)]:
        for env in (fast,rendered):
            place(env,blue=(bx,by,0))
        a = fast.vision.capture(fast.model,fast.data,fast.optics,np.random.default_rng(44))
        b = rendered.vision.capture(rendered.model,rendered.data,rendered.optics,np.random.default_rng(44))
        comparisons.append(dict(target=[bx,by],fast=a is not None,rendered=b is not None,
             angular_error_rad=float(abs(np.arctan(a.horizontal)-np.arctan(b.horizontal))) if a and b else None))
        if b and by==.15:
            from PIL import Image, ImageDraw
            image = Image.fromarray(rendered.vision.image)
            ImageDraw.Draw(image).rectangle(b.box,outline=(0,255,128),width=2)
            image.save(OUT/"onboard_opencv.png")
    rendered.close()
    assert sum(x["fast"]==x["rendered"] for x in comparisons)>=4
    return comparisons


def timings(env):
    rows = []
    env.reset(seed=8361)
    start = perf_counter()
    for _ in range(220):
        _,_,done,truncated,info = env.step([.10,.30])
        rows.append(info["step_ms"])
        if done or truncated:
            env.reset()
    duration = perf_counter()-start
    return dict(p95_control_ms=float(np.quantile(rows,.95)),mean_control_ms=float(np.mean(rows)),
                control_steps_per_s=len(rows)/duration,simulated_s_per_wall_s=len(rows)*.05/duration)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    env = HardwareEnv(level=1,gimbal="fixed",profile=False)
    check_env(env,skip_render_check=True)
    report = dict(gymnasium="pass",scheduler=scheduler_test(),radar=radar_test(),motor=motor_test(env),
                  servo=servo_test(env),fusion=fusion_test(env),vision=rendered_test(env))
    env.close()
    env = HardwareEnv(profile=True)
    report["fast_performance"] = timings(env)
    env.reset(seed=8361)
    for _ in range(20):
        env.step([0,0])
    report["clock_counts_inclusive_t0_to_1s"] = env.counts | dict(raw_lidar=env.rotating.point_count,
                                                                 motor_pid=env.red.update_count)
    report["package_versions"] = {"mujoco":mujoco.__version__,"numpy":np.__version__}
    (OUT/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))
    env.close()


if __name__ == "__main__":
    main()
