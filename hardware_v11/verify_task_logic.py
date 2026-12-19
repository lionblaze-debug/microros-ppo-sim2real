"""Verify the unchanged 40D/2D PPO contract and capture/contact termination ordering."""
import json
from pathlib import Path

import numpy as np

from hardware_v11.environment import HardwareEnv
from hardware_v11.verify import OUT, place


def episode(env, blue_x, action, limit=40):
    place(env, blue=(blue_x, 0., 0.))
    env.evader.command = lambda *_: np.zeros(2)
    rows=[]
    for _ in range(limit):
        obs,reward,done,truncated,info=env.step(np.asarray(action,dtype=np.float32))
        if not env.observation_space.contains(obs) or not np.isfinite(reward):
            raise AssertionError("Invalid policy interface output")
        rows.append(dict(t=float(env.data.time),distance=info["distance"],closing=info.get("closing"),
                         outcome=info["outcome"],reward=reward,reward_terms=info["reward_terms"],
                         target_contact=info["target_contact"],red_contact=info["red_contact"]))
        if done or truncated:
            return rows[-1],rows
    return rows[-1],rows


def main():
    env=HardwareEnv(level=1,gimbal="fixed")
    try:
        obs,_=env.reset(seed=748001)
        if env.observation_space.shape!=(40,) or env.action_space.shape!=(2,):
            raise AssertionError("40D observation / 2D action contract mismatch")
        capture, capture_trace=episode(env,.33,[.20,0.],60)
        contact, contact_trace=episode(env,.16,[0.,0.],4)
        result=dict(observation_shape=list(env.observation_space.shape),action_shape=list(env.action_space.shape),
                    capture_case=capture,contact_case=contact,
                    capture_only_if_hold_reward=capture["reward_terms"]["capture"]>0,
                    contact_not_capture=contact["target_contact"] and contact["outcome"]!="capture",
                    capture_trace=capture_trace,contact_trace=contact_trace)
        result["status"]="PASS" if result["capture_only_if_hold_reward"] and result["contact_not_capture"] else "FAIL"
        dest=OUT/"acceptance"/"task_logic.json"
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if "trace" not in k},indent=2))
        if result["status"]!="PASS":
            raise AssertionError("Capture/contact task logic failed acceptance")
    finally:
        env.close()


if __name__=="__main__":
    main()
