"""Summarize matched L0/L1 candidate screens; no formal gate is inferred."""
import json
from pathlib import Path

from project_autonomy.frozen_candidate_screen import CANDIDATES, OUT

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "outputs" / "project_autonomy"
SEED_BASE = 2_430_000
N = 64


def read(candidate, stage):
    path = OUT/f"{candidate}_L{stage}_n{N}_seed{SEED_BASE}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    rows = []
    for candidate, checkpoint in CANDIDATES.items():
        l0, l1 = read(candidate, 0), read(candidate, 1)
        if l0 is None or l1 is None:
            rows.append(dict(candidate=candidate, checkpoint=str(checkpoint), status="INCOMPLETE"))
            continue
        a, b = l0["summary"], l1["summary"]
        screen_ok = all(x["episodes"] == N and x["captures"] >= 58 and x["collisions"] <= 3
                        for x in (a,b))
        rows.append(dict(candidate=candidate, checkpoint=str(checkpoint), status="SCREEN_PASS" if screen_ok else "SCREEN_FAIL",
            l0={k:a[k] for k in ("episodes","captures","collisions","timeouts","capture_rate","collision_rate","stopped_fraction","capture_rate_wilson_95","collision_rate_wilson_95")},
            l1={k:b[k] for k in ("episodes","captures","collisions","timeouts","capture_rate","collision_rate","stopped_fraction","capture_rate_wilson_95","collision_rate_wilson_95")},
            optimizer_sidecar=(checkpoint/"optimizer_state.pkl").is_file(),
            vecnormalize=(checkpoint/"vecnormalize.pkl").is_file(),
            stage_screen_seeds={"L0": [SEED_BASE,SEED_BASE+N-1], "L1": [SEED_BASE+1000,SEED_BASE+1000+N-1]}))
    eligible=[r for r in rows if r["status"]=="SCREEN_PASS"]
    def rank(r):
        return (min(r["l0"]["captures"],r["l1"]["captures"]),
                -max(r["l0"]["collisions"],r["l1"]["collisions"]),
                -(r["l0"]["timeouts"]+r["l1"]["timeouts"]),
                -(r["l0"]["stopped_fraction"]+r["l1"]["stopped_fraction"]),
                bool(r["optimizer_sidecar"]))
    selected=max(eligible,key=rank)["candidate"] if eligible else None
    packet=dict(hardware_lock_sha256="a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959",
        seed_base=SEED_BASE,episodes_per_stage=N,stages=[0,1],selection_criteria="Both L0 and L1 screens require >=58/64 captures and <=3/64 collisions; tie-break by worst-stage captures, worst-stage collisions, timeouts, stop fraction, then resumable optimizer sidecar.",
        formal_stage_gate="NOT evaluated by this screen; formal gate remains 128 episodes, >=116 captures and <=6 collisions per stage, with all prior stages rechecked.",
        final_holdout_used=False,selected_for_confirmation=selected,candidates=rows)
    RESULT.mkdir(parents=True,exist_ok=True)
    (RESULT/"CANDIDATE_SCREEN_AUDIT.json").write_text(json.dumps(packet,indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["# Frozen PPO candidate screens: L0 and L1", "", "All candidates used matching deterministic seeds within each stage, frozen paired VecNormalize, and the locked 40D/2D PPO interface. Each row has 64 development episodes; these screens are not formal stage acceptance.", "", "| Candidate | L0 capture/collision/timeout | L1 capture/collision/timeout | Optimizer sidecar | Screen |", "|---|---:|---:|---|---|"]
    for r in rows:
        if r["status"]=="INCOMPLETE":
            lines.append(f"| {r['candidate']} | pending | pending | unknown | INCOMPLETE |")
        else:
            a,b=r["l0"],r["l1"]
            lines.append(f"| {r['candidate']} | {a['captures']}/{a['episodes']}, {a['collisions']}/{a['episodes']}, {a['timeouts']}/{a['episodes']} | {b['captures']}/{b['episodes']}, {b['collisions']}/{b['episodes']}, {b['timeouts']}/{b['episodes']} | {r['optimizer_sidecar']} | {r['status']} |")
    lines += ["", f"Selected frozen candidate for separate stage confirmation: **{selected or 'none'}**.", "", "The confirmation set is separate from these candidate screen seeds. A screen pass never authorizes curriculum advancement."]
    (RESULT/"CANDIDATE_SCREEN_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"selected":selected,"eligible":[r["candidate"] for r in eligible],"report":str(RESULT/"CANDIDATE_SCREEN_AUDIT.md")},ensure_ascii=False))


if __name__=="__main__":
    main()
