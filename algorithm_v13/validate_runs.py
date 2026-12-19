"""Verify paired starts, worker geometry, and all saved checkpoints."""
import gzip
import json

from algorithm_v12.diagnose import freeze, save
from algorithm_v13.calibrate import OUT
from algorithm_v13.curriculum import verify
from algorithm_v13.train import SEEDS, STEPS_PER_LEVEL
from scripts.train_hardware_v11 import DEV, digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    lock=freeze()
    rows=[]
    for seed in SEEDS:
        starts={}
        for arm in ("A","B"):
            root=OUT/"runs"/f"{arm}_{seed}"
            assert read(root/"completed.json")["steps"]==STEPS_PER_LEVEL*4
            history=read(root/"training.json")
            assert [r["steps"] for r in history]==[STEPS_PER_LEVEL*i for i in range(1,5)]
            starts[arm]=history[0]["workers_at_transition"]
            with gzip.open(root/"actions_level_1.jsonl.gz","rt",encoding="utf-8") as handle:
                sampled=json.loads(next(handle))["workers"]
                starts[arm+"_sampled"]=[(w["sampled"],w["log_prob"]) for w in sampled]
            for row in history:
                level=row["level"]
                assert row["rollouts_verified"]==6 and row["worker_transitions"]==3072
                verify(level,row["workers_at_transition"])
                verify(level,row["workers_at_end"])
                checkpoint=root/f"step_{row['steps']:07d}"
                m=read(checkpoint/"metadata.json")
                assert m["hardware_lock_sha256"]==lock and m["baseline_reward"]
                assert m["safety_enabled"]==(arm=="B")
                assert all(digest(checkpoint/name)==value for name,value in m["artifacts"].items())
                evaluation=read(checkpoint/"development.json")
                assert [e["seed"] for e in evaluation["episodes"]]==(DEV if level==4 else DEV[:4])
            rows.append(dict(arm=arm,seed=seed,steps=history[-1]["steps"],
                             rollouts_verified=sum(r["rollouts_verified"] for r in history)))
        assert starts["A"]==starts["B"]
        assert starts["A_sampled"]==starts["B_sampled"]
    save(OUT/"training_integrity.json",dict(status="PASS",runs=rows,
        paired_initial_worker_resets_and_actions=True,hardware_lock_sha256=lock,
        final_holdout_used=False))


if __name__=="__main__":
    main()
