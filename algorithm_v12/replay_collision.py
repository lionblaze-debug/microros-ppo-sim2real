"""Replay logged actions and intervene only in the final 0.20 simulated seconds."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np

from algorithm_v12.diagnose import OUT, clearance, freeze, save
from hardware_v11.environment import HardwareEnv


def replay(seed):
    with gzip.open(OUT/"traces/baseline"/f"{seed}.jsonl.gz","rt",encoding="utf-8") as stream:
        rows = [json.loads(l) for l in stream]
    outcome = rows[-1]["outcome"]
    if outcome not in ("red_collision","target_contact"):
        return None
    env = HardwareEnv()
    trials = {}
    try:
        for kind in ("recorded","zero_linear","zero_angular"):
            env.reset(seed=seed)
            intervention = max(0,len(rows)-4)
            limit = len(rows) + (0 if kind=="recorded" else 6)
            for i in range(limit):
                action = np.array(rows[min(i,len(rows)-1)]["action"])
                if i>=intervention and kind!="recorded":
                    action[0 if kind=="zero_linear" else 1] = 0
                obs,_,done,truncated,info = env.step(action)
                if done or truncated:
                    break
            trials[kind] = dict(outcome=info["outcome"] or "running_at_horizon",
                                 step=i+1, relevant_gap_m=clearance(env,1 if outcome=="red_collision" else 4))
    finally:
        env.close()
    return dict(seed=seed, traced=outcome, traced_steps=len(rows), trials=trials,
                reproducible=trials["recorded"]["outcome"]==outcome and trials["recorded"]["step"]==len(rows))


def main():
    freeze()
    seeds = sorted(int(p.name.split(".")[0]) for p in (OUT/"traces/baseline").glob("*.gz"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = [r for r in pool.map(replay,seeds) if r is not None]
    counts={}
    for outcome in ("red_collision","target_contact"):
        cohort = [r for r in results if r["traced"]==outcome and r["reproducible"]]
        counts[outcome] = dict(reproduced=len(cohort))
        for variant in ("zero_linear","zero_angular"):
            counts[outcome][variant] = sum(r["trials"][variant]["outcome"] not in
                                           ("red_collision","target_contact") for r in cohort)
    save(OUT/"collision_action_replay.json",dict(summary=counts,episodes=results,
        horizon="0.20 seconds before recorded terminal to 0.30 seconds after, or earlier episode termination",
        interpretation="Short replay window; disappearance of contact is not a claim of safe capture."))


if __name__=="__main__":
    main()
