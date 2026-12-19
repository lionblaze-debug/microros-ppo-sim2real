"""Verify the latest complete version and parity of the full diagnostic arm."""
import numpy as np

from algorithm_v12.diagnose import freeze,save
from algorithm_v14.env import ExperimentEnv,OUT as V14
from algorithm_v14.train import lock,read
from algorithm_v15.env import DiagnosticEnv,OUT,TASKS
from scripts.train_hardware_v11 import digest


def main():
    frozen=freeze()
    previous=read(V14/"formal_integrity.json")
    summary=read(V14/"summary.json")
    assert previous["status"]=="PASS" and previous["environment_lock"]==lock()
    assert summary["environment_lock"]==lock()
    assert summary["formal_steps"]==294912 and len(previous["runs"])==6
    assert not summary["final_holdout_used"]
    candidates=list((V14/"runs").rglob("metadata.json"))
    for path in candidates:
        for filename,sha in read(path)["artifacts"].items():
            assert digest(path.parent/filename)==sha
    rng=np.random.default_rng(861506)
    a=ExperimentEnv(enabled=False,level=4)
    b=DiagnosticEnv("dynamic_full")
    verified=0
    try:
        for seed in (786001,786005,786009):
            obs1,_=a.reset(seed=seed)
            obs2,_=b.reset(seed=seed)
            np.testing.assert_array_equal(obs1,obs2)
            assert a.spawn_record==b.spawn_record
            for _ in range(64):
                action=rng.uniform(-1.2,1.2,2)
                o,r,d,t,i=a.step(action)
                oo,rr,dd,tt,ii=b.step(action)
                np.testing.assert_array_equal(o,oo)
                np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
                assert (r,d,t,i["outcome"])==(rr,dd,tt,ii["outcome"])
                assert b.observation_space.contains(oo)
                verified+=1
                if d or t:
                    break
    finally:
        a.close()
        b.close()
    stages={}
    for name,(count,static) in TASKS.items():
        env=DiagnosticEnv(name)
        try:
            o,_=env.reset(seed=786003)
            assert env.spawn_record["count"]==count
            traces=[]
            for step in range(65):
                _,_,d,t,i=env.step(np.zeros(2))
                traces.append(i["diagnostic"]["blue_speed_mps"])
                assert i["outcome"]!="blue_stuck" if static else True
                if d or t:
                    break
            if static:
                assert max(traces)<1e-3
            stages[name]=dict(active_obstacles=count,stationary=static,
                              max_measured_blue_speed=float(max(traces)),observation_shape=list(o.shape))
        finally:
            env.close()
    save(OUT/"version_verification.json",dict(latest_previous_version="v1.4",
        v14_steps=summary["formal_steps"],verified_v14_checkpoint_pairs=len(candidates),
        hardware_lock_sha256=frozen,full_task_exact_parity_steps=verified,task_fixtures=stages,
        final_holdout_used=False))
    print(verified,stages,flush=True)


if __name__=="__main__":
    main()
