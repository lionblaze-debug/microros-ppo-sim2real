"""Verify pairs, buffer audit counts, task lock and completed development maps."""
import gzip
import json

from algorithm_v12.diagnose import save
from algorithm_v13.curriculum import verify
from algorithm_v14.env import OUT
from algorithm_v14.train import SEEDS,STEPS,STAGES,lock,read
from scripts.train_hardware_v11 import DEV,digest


def main():
    frozen=lock()
    checks=[]
    for seed in SEEDS:
        starts=[]
        evaluations=[]
        for arm in ("A","B","C"):
            root=OUT/"runs"/f"{arm}_{seed}"
            assert read(root/"completed.json")["steps"]==len(STAGES)*STEPS
            cfg=read(root/"config.json")
            assert cfg["environment_lock"]==frozen and cfg["safety_enabled"]==(arm!="A")
            tr=read(root/"training.json")
            assert [r["steps"] for r in tr]==[(i+1)*STEPS for i in range(4)]
            with gzip.open(root/"actions_level_1.jsonl.gz","rt",encoding="utf-8") as f:
                sample=json.loads(next(f))
            starts.append((tr[0]["workers_start"],[(w["sampled"],w["log_prob"]) for w in sample["workers"]]))
            for level,r in zip(STAGES,tr):
                assert r["level"]==level and r["worker_steps"]==STEPS//4
                assert r["verified_rollouts"]==STEPS//2048
                verify(level,r["workers_start"])
                verify(level,r["workers_end"])
                folder=root/f"step_{r['steps']:07d}"
                metadata=read(folder/"metadata.json")
                assert all(digest(folder/file)==sha for file,sha in metadata["artifacts"].items())
            for mode in (("off",) if arm=="A" else ("off","on")):
                rows=read(OUT/"ablation_runs"/f"{arm}-{mode}_{seed}.json")["episodes"]
                assert [e["seed"] for e in rows]==DEV
                evaluations.append([e["graph"] for e in rows])
            checks.append(dict(arm=arm,seed=seed,steps=tr[-1]["steps"],
                               rollouts=sum(r["verified_rollouts"] for r in tr)))
        assert starts.count(starts[0])==len(starts)
        assert evaluations.count(evaluations[0])==len(evaluations)
    save(OUT/"formal_integrity.json",dict(status="PASS",runs=checks,environment_lock=frozen,
         paired_starts_and_raw_actions=True,paired_development_map_and_spawn=True,holdout_used=False))


if __name__=="__main__":
    main()
