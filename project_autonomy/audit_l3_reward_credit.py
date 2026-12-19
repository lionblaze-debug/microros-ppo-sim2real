"""Offline reward/hold audit for L3 successful and target-contact trajectories."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np


def run(files, output, hold_reward_rate=10.0, gamma=.99):
    episodes=[]
    for label,path in files:
        packet=json.loads(Path(path).read_text(encoding="utf-8"))
        for ep in packet["episodes"]:
            trace=ep["trace"]
            terms=defaultdict(float)
            for row in trace:
                for k,v in row.get("reward_terms",{}).items():terms[k]+=float(v)
            in_window=[r for r in trace if .20<=r["distance_m"]<=.34]
            hold_positive=[r for r in trace if r.get("capture_hold_s",0)>0]
            eligible=[i for i,r in enumerate(trace) if r.get("capture_hold_s",0)>0 and not r.get("outcome")]
            bonus_per_step=float(hold_reward_rate)*.05
            discounted_bonus=sum((gamma**i)*bonus_per_step for i in eligible)
            episodes.append({
                "candidate":label,"seed":ep["seed"],"outcome":ep["outcome"],
                "raw_return":float(ep["raw_return"]),"steps":int(ep["steps"]),
                "reward_component_sums":dict(terms),
                "distance_window_steps":len(in_window),
                "distance_window_closing_mean_mps":float(np.mean([r["radial_closing_mps"] for r in in_window])) if in_window else None,
                "distance_window_speed_mean_mps":float(np.mean([r["actual_speed_mps"] for r in in_window])) if in_window else None,
                "hold_positive_steps":len(hold_positive),
                "hold_positive_time_s":len(hold_positive)*.05,
                "eligible_nonterminal_hold_steps":len(eligible),
                "candidate_hold_reward_rate_per_s":float(hold_reward_rate),
                "candidate_undiscounted_hold_bonus":len(eligible)*bonus_per_step,
                "candidate_discounted_hold_bonus":discounted_bonus,
                "max_capture_hold_s":max((r.get("capture_hold_s",0) for r in trace),default=0),
                "stopped_fraction":float(ep["stopped_fraction"]),
                "camera_valid_fraction":float(ep["camera_valid_fraction"]),
                "fusion_valid_fraction":float(ep["fusion_valid_fraction"]),
            })
    groups={}
    for candidate in sorted(set(x["candidate"] for x in episodes)):
        for outcome in ("capture","target_contact","red_collision","timeout"):
            rows=[x for x in episodes if x["candidate"]==candidate and x["outcome"]==outcome]
            if not rows:continue
            keys=sorted(set(k for r in rows for k in r["reward_component_sums"]))
            groups[f"{candidate}_{outcome}"]={
                "n":len(rows),"mean_raw_return":float(np.mean([r["raw_return"] for r in rows])),
                "median_raw_return":float(np.median([r["raw_return"] for r in rows])),
                "mean_episode_steps":float(np.mean([r["steps"] for r in rows])),
                "mean_reward_component_sum":{k:float(np.mean([r["reward_component_sums"].get(k,0.) for r in rows])) for k in keys},
                "mean_distance_window_steps":float(np.mean([r["distance_window_steps"] for r in rows])),
                "mean_distance_window_closing_mps":float(np.mean([r["distance_window_closing_mean_mps"] for r in rows if r["distance_window_closing_mean_mps"] is not None])) if any(r["distance_window_closing_mean_mps"] is not None for r in rows) else None,
                "mean_distance_window_speed_mps":float(np.mean([r["distance_window_speed_mean_mps"] for r in rows if r["distance_window_speed_mean_mps"] is not None])) if any(r["distance_window_speed_mean_mps"] is not None for r in rows) else None,
                "mean_positive_hold_steps":float(np.mean([r["hold_positive_steps"] for r in rows])),
                "mean_eligible_nonterminal_hold_steps":float(np.mean([r["eligible_nonterminal_hold_steps"] for r in rows])),
                "mean_candidate_hold_bonus":float(np.mean([r["candidate_undiscounted_hold_bonus"] for r in rows])),
                "mean_candidate_discounted_hold_bonus":float(np.mean([r["candidate_discounted_hold_bonus"] for r in rows])),
                "mean_max_hold_s":float(np.mean([r["max_capture_hold_s"] for r in rows])),
                "mean_stopped_fraction":float(np.mean([r["stopped_fraction"] for r in rows])),
                "mean_camera_valid_fraction":float(np.mean([r["camera_valid_fraction"] for r in rows])),
                "mean_fusion_valid_fraction":float(np.mean([r["fusion_valid_fraction"] for r in rows])),
            }
    result={"experiment":"offline L3 reward credit audit", "groups":groups,"episodes":episodes,
        "candidate_hold_reward_rate_per_s":float(hold_reward_rate),"candidate_bonus_per_valid_step":float(hold_reward_rate)*.05,
        "candidate_gamma":float(gamma),"final_holdout_used":False}
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print(json.dumps(groups,indent=2,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--standard",type=Path,required=True);p.add_argument("--censored",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--hold-reward-rate",type=float,default=10.0);p.add_argument("--gamma",type=float,default=.99);a=p.parse_args()
    run([("standard",a.standard),("censored",a.censored)],a.output,a.hold_reward_rate,a.gamma)
