"""Paired, frozen-weight shield evaluation, with no changes to the environment reward."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from algorithm_v12.diagnose import OUT as OLD, freeze, save
from algorithm_v12.train import ResearchEnv
from algorithm_v12.viewer import load_bundle
from algorithm_v13.calibrate import OUT
from algorithm_v13.shield import Decision, limit
from deployment.action_adapter import saturate, twist
from scripts.train_hardware_v11 import DEV, digest

SPLIT = {770001: tuple(DEV), 770101: tuple(range(781000,781016))}
MOTION_EPS = .025


class SafetyMixin:
    safety_enabled = False
    last_result = None

    def reset(self, **kwargs):
        self.last_decision = Decision(np.zeros(2),np.zeros(2),"startup")
        self.interventions = 0
        return super().reset(**kwargs)

    def sample(self):
        if self.tick==0:
            # The inherited reset builds EncoderMotor before resetting MuJoCo qpos.
            # The first t=0 sample runs after the final physical spawn is installed.
            self.red.last_count = self.red.counts()
        return super().sample()

    def step(self, action):
        drive = self.cfg["red"]
        scales = np.array([drive["v_max"],drive["omega_max"]])
        command = saturate(twist(action,drive),drive)
        if self.safety_enabled:
            now = self.tick*self.dt
            odom = self.clock.latest.get("odom")
            imu = self.clock.latest.get("imu")
            ages = [now-p.sample_timestamp for p in (odom,imu) if p is not None and p.valid]
            odom_age = max(ages) if len(ages)==2 else None
            scan_age = None if self.scan is None else now-self.scan.time
            self.last_decision = limit(command,self.measured,self.scan,scan_age,odom_age)
            applied = self.last_decision.safe/scales if self.last_decision.intervened else action
        else:
            self.last_decision = Decision(command,command.copy(),"disabled")
            applied = action
        self.interventions += self.last_decision.intervened
        obs,reward,done,truncated,info = super().step(applied)
        if done or truncated:
            self.last_result = info["outcome"]
        d = self.last_decision
        info["safety"] = dict(intervened=d.intervened,brake=d.brake,reason=d.reason,
            distortion=float(np.linalg.norm((d.raw-d.safe)/scales)),command=d.raw.tolist(),
            applied=d.safe.tolist(), motor_command=self.red.last.tolist(),
            danger_deg=d.danger_deg,scan_age_s=d.scan_age_s,stop_m=d.stop_m)
        return obs,reward,done,truncated,info


class SafetyEnv(SafetyMixin,ResearchEnv):
    def __init__(self, enabled, **kwargs):
        self.safety_enabled = enabled
        super().__init__(**kwargs)


def episodes(model,norm,env,seed):
    obs,_=env.reset(seed=seed)
    graph = dict(obstacles=env.data.mocap_pos[env.obstacle_slots].tolist(),
                 spawn=env.data.qpos[np.r_[env.red_q:env.red_q+7,env.blue_q:env.blue_q+7]].tolist(),
                 target_config=env.cfg["blue"])
    valid,visual = [],[]
    reasons = Counter()
    interventions = brakes = stationary = shield_stationary = brake_edges = 0
    last_brake = False
    idle = max_idle = 0
    distortion = path = 0.
    nearest = np.inf
    invalid = overrun = False
    penetration = 0.
    while True:
        action,_ = model.predict(norm.normalize_obs(obs),deterministic=True)
        obs,_,done,truncated,info = env.step(action)
        d=info["safety"]
        interventions+=d["intervened"]
        brakes+=d["brake"]
        brake_edges+=d["brake"] and not last_brake
        last_brake=d["brake"]
        if d["intervened"]:
            reasons[d["reason"]]+=1
        valid.append(bool(obs[28]))
        visual.append(bool(obs[36]))
        distance = info["path"]
        path += distance
        stopped = distance < MOTION_EPS*env.cfg["control_dt"]
        stationary += stopped
        shield_stationary += stopped and d["intervened"]
        idle = idle+1 if stopped else 0
        max_idle=max(max_idle,idle)
        distortion += d["distortion"]
        nearest=min(nearest,info["distance"])
        invalid |= bool(info["rollover"] or info["outcome"]=="invalid")
        overrun |= bool(info["red_out"] or info["blue_out"])
        penetration=max(penetration,info["pole_depth"])
        if done or truncated:
            break
    losses = []
    started=False
    count=0
    for state in valid:
        if state:
            if started and count:
                losses.append((count,True))
            started=True
            count=0
        elif started:
            count+=1
    if count:
        losses.append((count,False))
    long = {str(t):[sum(n>=t*20 for n,_ in losses),sum(n>=t*20 and r for n,r in losses)]
            for t in (.5,1,2)}
    return dict(seed=seed,outcome=info["outcome"],steps=len(valid),graph=graph,fused=sum(valid),visual=sum(visual),
        invalid=invalid,out_of_bounds=overrun,max_pole_penetration_m=penetration,reasons=dict(reasons),
        shield_steps=interventions,brake_steps=brakes,brake_events=brake_edges,
        distortion_sum=distortion, min_distance_m=nearest,path_m=path,
        stationary_steps=stationary,shield_stationary_steps=shield_stationary,max_stationary_s=max_idle*.05,
        parking_timeout=bool(truncated and (stationary/len(valid)>=.5 or max_idle>=100)),
        long_losses=long)


def summarize(rows):
    size=len(rows)
    steps=sum(r["steps"] for r in rows)
    outcomes=Counter(r["outcome"] for r in rows)
    long={}
    for t in ("0.5","1","2"):
        n,k=map(sum,zip(*(r["long_losses"][t] for r in rows)))
        long[t]=dict(losses=n,reacquired=k,rate=k/n if n else None)
    return dict(episodes=size,steps=steps,outcomes=dict(outcomes), long_losses=long,
        capture_rate=outcomes["capture"]/size,obstacle_contact_rate=outcomes["red_collision"]/size,
        target_contact_rate=outcomes["target_contact"]/size,
        collision_rate=(outcomes["red_collision"]+outcomes["target_contact"])/size,
        timeout_rate=outcomes["timeout"]/size,
        parking_timeouts=sum(r["parking_timeout"] for r in rows),
        stationary_fraction=sum(r["stationary_steps"] for r in rows)/steps,
        intervention_rate=sum(r["shield_steps"] for r in rows)/steps,
        brake_events=sum(r["brake_events"] for r in rows),brake_steps=sum(r["brake_steps"] for r in rows),
        intervention_reasons=dict(sum((Counter(r["reasons"]) for r in rows),Counter())),
        distortion_per_step=sum(r["distortion_sum"] for r in rows)/steps,
        distortion_on_intervention=(sum(r["distortion_sum"] for r in rows)/sum(r["shield_steps"] for r in rows))
                                   if any(r["shield_steps"] for r in rows) else None,
        mean_min_distance_m=float(np.mean([r["min_distance_m"] for r in rows])),
        mean_path_m=float(np.mean([r["path_m"] for r in rows])),
        fusion_fraction=sum(r["fused"] for r in rows)/steps,visual_fraction=sum(r["visual"] for r in rows)/steps,
        invalid=sum(r["invalid"] for r in rows),out_of_bounds=sum(r["out_of_bounds"] for r in rows),
        max_pole_penetration_m=max(r["max_pole_penetration_m"] for r in rows))


def paired(job):
    weight,seed=job
    torch.set_num_threads(1)
    global models
    if "models" not in globals():
        models={}
    if weight not in models:
        models[weight]=load_bundle(OLD/"runs"/f"A_{weight}"/"step_0024576")
    model,norm=models[weight]
    result = {"weight":weight,"seed":seed}
    for arm,enabled in (("A0",False),("A1",True)):
        env=SafetyEnv(enabled=enabled,level=4)
        try:
            result[arm]=episodes(model,norm,env,seed)
        finally:
            env.close()
    assert result["A0"]["graph"]==result["A1"]["graph"],(weight,seed)
    return result


def main():
    locked=freeze()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(paired,[(weight,s) for weight,seeds in SPLIT.items() for s in seeds]))
    scores={arm:summarize([r[arm] for r in rows]) for arm in ("A0","A1")}
    a,b=scores["A0"],scores["A1"]
    no_collision=lambda r:r["outcome"] not in ("red_collision","target_contact")
    avoid=[r for r in rows if not no_collision(r["A0"]) and no_collision(r["A1"])]
    gate=dict(collision_drop_10pp=a["collision_rate"]-b["collision_rate"]>=.10,
        retain_75pct_captures=b["capture_rate"]>=.75*a["capture_rate"] and b["capture_rate"]>0,
        parking_timeout_increase_at_most_20pp=(b["parking_timeouts"]-a["parking_timeouts"])/len(rows)<=.20,
        most_avoided_collisions_not_parking=bool(avoid) and sum(not r["A1"]["parking_timeout"] for r in avoid)>len(avoid)/2,
        no_new_invalid=b["invalid"]<=a["invalid"] and b["out_of_bounds"]<=a["out_of_bounds"])
    weights={}
    for weight in SPLIT:
        p=OLD/"runs"/f"A_{weight}"/"step_0024576"
        weights[weight]=dict(bundle=str(p),model_sha256=digest(p/"model.zip"),vecnormalize_sha256=digest(p/"vecnormalize.pkl"))
    authorizes=all(gate.values())
    save(OUT/"paired_safety.json",dict(scores=scores,paired_results=rows,hardware_lock_sha256=locked,
        weights=weights,gate=gate,training_authorized_by_evidence=authorizes,final_holdout_used=False,
        parking_definition="timeout and either at least 50% stationary steps or 5 s continuous below .025 m/s",
        avoided_original_collisions=len(avoid),
        avoided_to_parking=sum(r["A1"]["parking_timeout"] for r in avoid)))
    print(dict(scores=scores,gate=gate),flush=True)


if __name__=="__main__":
    main()
