"""Verify task exposures, matching checkpoints and new-development-only evaluations."""
from pathlib import Path

from algorithm_v12.diagnose import freeze,save
from algorithm_v14.train import ARCH,PARAMS,read
from algorithm_v15.env import DEV,OUT,TASKS,TRAIN_SEEDS
from algorithm_v15.learn import BLOCK,TOTAL
from scripts.train_hardware_v11 import digest


def main():
    frozen=freeze()
    assert set(DEV).isdisjoint(TRAIN_SEEDS)
    paths=[]
    for task,(count,_) in TASKS.items():
        for seed in TRAIN_SEEDS:
            run=OUT/"runs"/f"{task}_{seed}"
            cp=read(run/"done.json")
            assert cp["steps"]==TOTAL
            config=read(run/"config.json")
            assert config["hardware_lock_sha256"]==frozen and not config["holdout_used"]
            assert config["observation_shape"]==[40] and config["action_shape"]==[2]
            assert config["reward"]=="original" and not config["shield"]
            assert config["ppo"]==PARAMS and config["architecture"]==ARCH
            assert config["task"]==task and config["seed"]==seed and config["workers"]==4
            hist=read(run/"history.json")
            assert [r["steps"] for r in hist]==[0,BLOCK,TOTAL]
            checkpoint_artifacts=[]
            for stage in hist:
                step=stage["steps"]
                folder=run/f"step_{step:07d}"
                eval_rows=read(folder/"dev.json")["episodes"]
                assert [r["seed"] for r in eval_rows]==list(DEV if step==TOTAL else DEV[:4])
                assert {f.name for f in (folder/"trace").glob("*.jsonl.gz")}=={
                    f"{r['seed']}.jsonl.gz" for r in eval_rows}
                if step:
                    checked=stage["worker_spawn_records"]
                    assert len(checked)==4 and all(s["count"]==count and s["level"]==4 for s in checked)
                    meta=read(folder/"metadata.json")
                    assert meta["steps"]==step
                    assert set(meta["artifacts"])=={"model.zip","vecnormalize.pkl"}
                    assert all(digest(folder/file)==sha for file,sha in meta["artifacts"].items())
                    checkpoint_artifacts.append(dict(folder=folder.relative_to(OUT).as_posix(),
                                                     sha256=meta["artifacts"]))
            paths.append(dict(task=task,training_seed=seed,steps=cp["steps"],
                              paired_checkpoints=len(checkpoint_artifacts),
                              artifacts=checkpoint_artifacts,full_development_episodes=12))
    source=Path(__file__).parent
    save(OUT/"integrity.json",dict(status="PASS",hardware_lock_sha256=frozen,
        total_steps=sum(r["steps"] for r in paths),runs=paths,holdout_used=False,
        diagnostic_source_sha256={file.name:digest(file) for file in sorted(source.glob("*.py"))}))


if __name__=="__main__":
    main()
