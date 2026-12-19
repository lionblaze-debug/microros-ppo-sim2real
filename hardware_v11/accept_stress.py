"""Seeded full-scene endurance and causal sensor checks."""
from collections import Counter
import json
from pathlib import Path

import mujoco
import numpy as np

from hardware_v11.environment import HardwareEnv
from hardware_v11.verify import OUT


def save(name,result):
    folder = OUT/"acceptance"
    folder.mkdir(exist_ok=True,parents=True)
    (folder/f"{name}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),
                                      encoding="utf-8")


class AuditEnv(HardwareEnv):
    def contacts(self):
        result = super().contacts()
        d = self.data
        if d.ncon:
            ids = d.contact.geom
            mask = (ids != self.floor).all(axis=1)
            self.max_body_depth = max(self.max_body_depth, float(np.max(-d.contact.dist[mask],initial=0)))
            self.max_ground_depth = max(self.max_ground_depth, float(np.max(-d.contact.dist[~mask],initial=0)))
        return result

    def reset(self,**kwargs):
        self.max_body_depth = self.max_ground_depth = 0.
        return super().reset(**kwargs)


def endurance(min_resets=1000,min_steps=11000):
    env = AuditEnv(gimbal="manual")
    rng = np.random.default_rng(482091)
    errors, examples, outcomes = Counter(),{},Counter()
    peaks = dict(pending=0,gimbal_pending=0,body_contact_m=0.,ground_contact_m=0.,
                 wheel_abs_rad_s=0.,blue_path_m=0.,pan_span_deg=0.,tilt_span_deg=0.,
                 motion_steps=0,positive_blue_speed_steps=0,rolling_sweeps=0)
    resets = steps = 0
    def fault(name,detail=None):
        errors[name] += 1
        examples.setdefault(name,{"seed":seed,"control_step":steps,"episode_time":round(env.data.time,6),
                                  "detail":detail})
    try:
        while resets<min_resets or steps<min_steps:
            seed = 673000+resets
            old_clock = getattr(env,"clock",None)
            obs,_ = env.reset(seed=seed)
            resets += 1
            if (old_clock is env.clock or env.clock.latest or env.clock.history or
                env.fusion.position is not None or env.fusion.valid or env.fusion.pair is not None or
                env.rotating.last_raw is not None or env.rotating.point_count!=1 or
                any(p.sample_timestamp!=0 for _,_,_,p in env.clock.pending) or
                obs[28] or obs[36] or np.any(obs[38:])):
                fault("reset_leakage")
            if env.contacts()[:3]!=(False,False,False):
                fault("illegal_spawn")
            p = np.array([env.data.qpos[q:q+2] for q in (env.red_q,env.blue_q)])
            if min(env.evader.clearances(p))<=.26 or np.linalg.norm(p[1]-p[0])<.80:
                fault("illegal_spawn_clearance")
            seen = {}
            n = 74 if resets%5==0 or resets>min_resets else 3
            for j in range(n):
                if j%6==0:
                    action = rng.uniform(-1.,1.,2)
                theta = j*.15+(resets%11)*.4
                env.gimbal.manual_cmd = np.asarray([65*np.sin(theta), -53+32*np.sin(theta*.73)])
                obs,reward,done,truncated,info = env.step(action)
                steps+=1
                d = env.data
                t = env.tick*env.dt
                if not env.observation_space.contains(obs) or not np.isfinite(reward) or not all(
                        np.isfinite(x).all() for x in (d.qpos,d.qvel,d.ctrl,d.sensordata)):
                    fault("nonfinite_or_invalid_observation")
                if any(w.number for w in d.warning):
                    fault("mujoco_warning",[int(w.number) for w in d.warning])
                if info["rollover"] or info["outcome"]=="invalid":
                    fault("invalid_or_rollover")
                if info["red_out"] or info["blue_out"]:
                    fault("wall_crossing")
                now_pos = np.array([d.qpos[q:q+2] for q in (env.red_q,env.blue_q)])
                if np.max(np.linalg.norm(now_pos-p,axis=1))>.09:
                    fault("vehicle_discontinuity")
                p = now_pos
                actual = d.qpos[env.servo_joint]
                limit = np.radians(env.hw["servo"]["sim_travel_deg"])
                if np.any(actual<limit[:,0]-.015) or np.any(actual>limit[:,1]+.015):
                    fault("gimbal_range",np.degrees(actual).tolist())
                if np.max(abs(d.qvel[env.wheel_vel_ids]))>65 or np.max(abs(env.red.pwm))>400:
                    fault("wheel_or_pwm_range")
                if env.max_body_depth>.025 or env.max_ground_depth>.012:
                    fault("deep_penetration", [env.max_body_depth,env.max_ground_depth])
                if info["target_contact"] and info["outcome"]=="capture":
                    fault("collision_counted_as_capture")
                if abs(d.time-t)>1e-8 or abs(env.clock.last_time-t)>1e-8:
                    fault("clock_disagreement")
                for channel,packet in env.clock.latest.items():
                    if (not packet.sample_timestamp<=packet.arrival_timestamp<=packet.processed_timestamp<=t+1e-8
                            or packet.sample_timestamp<seen.get(channel,-1.)):
                        fault("timestamp_order")
                    if channel=="scan" and packet.valid and packet.sample_timestamp!=seen.get(channel):
                        batch = packet.data
                        peaks["rolling_sweeps"] += 1
                        if (len(batch.timestamps)!=450 or
                            np.max(abs(np.diff(batch.timestamps)-1/4500))>1e-9 or
                            np.any(batch.geometry_timestamps<batch.timestamps-1e-9) or
                            np.max(batch.geometry_timestamps-batch.timestamps)>env.dt+1e-9 or
                            batch.end>packet.arrival_timestamp+1e-9 or np.isnan(batch.ranges).any() or
                            np.isneginf(batch.ranges).any()):
                            fault("scan_timing_or_invalid_range")
                    seen[channel] = packet.sample_timestamp
                for ready,_,_,packet in env.clock.pending:
                    if ready<=t-1e-8 or packet.sample_timestamp>t+1e-8:
                        fault("queue_causality")
                if len(env.clock.pending)>16 or len(env.gimbal.pending)>5:
                    fault("queue_growth")
                peaks["pending"] = max(peaks["pending"],len(env.clock.pending))
                peaks["gimbal_pending"] = max(peaks["gimbal_pending"],len(env.gimbal.pending))
                peaks["body_contact_m"] = max(peaks["body_contact_m"],env.max_body_depth)
                peaks["ground_contact_m"] = max(peaks["ground_contact_m"],env.max_ground_depth)
                peaks["wheel_abs_rad_s"] = max(peaks["wheel_abs_rad_s"],float(np.max(abs(d.qvel[env.wheel_vel_ids]))))
                peaks["blue_path_m"] += info["blue_speed"]*.05
                peaks["positive_blue_speed_steps"] += info["blue_speed"]>.035
                peaks["motion_steps"] += info["path"]>.001
                peaks["pan_span_deg"] = max(peaks["pan_span_deg"],abs(float(np.degrees(actual[0]))))
                peaks["tilt_span_deg"] = max(peaks["tilt_span_deg"],abs(float(np.degrees(actual[1]))))
                if done or truncated:
                    outcomes[info["outcome"]]+=1
                    break
            if resets%200==0:
                print("endurance",resets,steps,dict(errors),flush=True)
    finally:
        env.close()
    result = dict(status="PASS" if not errors else "FAIL",resets=resets,control_steps=steps,
                  simulated_seconds=steps*.05,normal_terminals=dict(outcomes),measurements=peaks,
                  findings=dict(errors),first_occurrences=examples)
    save("endurance",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    endurance()
