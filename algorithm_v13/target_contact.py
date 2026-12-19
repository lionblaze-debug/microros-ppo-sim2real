"""Replay shielded blue-car contacts and log the last second before termination."""
from collections import deque
import json

import numpy as np
import torch

from algorithm_v12.diagnose import OUT as OLD, Probe, clearance, relat, save
from algorithm_v12.viewer import load_bundle
from algorithm_v13.calibrate import OUT
from algorithm_v13.experiment import SafetyEnv


class ContactProbe(SafetyEnv):
    geometry=Probe.geometry
    ray=Probe.ray


def main():
    torch.set_num_threads(1)
    paired=json.loads((OUT/"paired_safety.json").read_text(encoding="utf-8"))
    results=[]
    for p in paired["paired_results"]:
        if p["A1"]["outcome"]!="target_contact":
            continue
        model,norm=load_bundle(OLD/"runs"/f"A_{p['weight']}"/"step_0024576")
        env=ContactProbe(enabled=True,level=4)
        tail=deque(maxlen=21)
        geom_before=env.geometry
        try:
            obs,_=env.reset(seed=p["seed"])
            while True:
                action,_=model.predict(norm.normalize_obs(obs),deterministic=True)
                obs,_,done,truncated,info=env.step(action)
                rel,velocity=relat(env)
                tail.append(dict(t=env.tick*env.dt,truth_clearance_m=clearance(env,4),
                         relative_position_m=rel.tolist(),relative_velocity_mps=velocity.tolist(),
                         actual_wheel_rad_s=env.data.qvel[env.wheel_vel_ids].tolist(),
                         encoder_velocity=env.measured.tolist(),safety=info["safety"],
                         fusion_valid=bool(obs[28]),camera_valid=bool(obs[36]),hold_s=env.hold,
                         geometry=geom_before(),outcome=info["outcome"]))
                if done or truncated:
                    break
            assert info["outcome"]==p["A1"]["outcome"]
            results.append(dict(weight=p["weight"],seed=p["seed"],unshielded=p["A0"]["outcome"],
                                steps=env.tick//env.substeps,last_second=list(tail)))
        finally:
            env.close()
            norm.close()
    save(OUT/"target_contact_replay.json",results)


if __name__=="__main__":
    main()
