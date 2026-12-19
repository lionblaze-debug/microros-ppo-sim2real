"""Replay original sequential evaluation order and isolate reused reset behavior."""
from concurrent.futures import ProcessPoolExecutor

import torch

from algorithm_v12.diagnose import POLICY, freeze, save
from algorithm_v13.audit import recorded
from algorithm_v13.calibrate import OUT
from algorithm_v13.experiment import SafetyEnv
from hardware_v11.smoke import load_policy
from scripts.train_hardware_v11 import CourseEnv, DEV


def sequence(job):
    threads,corrected=job
    torch.set_num_threads(threads)
    model,norm=load_policy(POLICY)
    env=SafetyEnv(enabled=False,level=4) if corrected else CourseEnv(level=4)
    rows=[]
    try:
        for seed in DEV:
            obs,_=env.reset(seed=seed)
            while True:
                action,_=model.predict(norm.normalize_obs(obs),deterministic=True)
                obs,_,done,truncated,info=env.step(action)
                if done or truncated:
                    break
            rows.append(dict(seed=seed,outcome=info["outcome"],steps=env.tick//env.substeps))
    finally:
        env.close()
        norm.close()
    return dict(threads=threads,encoder_reset_corrected=corrected,rows=rows)


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(sequence,((1,False),(4,False),(1,True))))
    original={r["seed"]:r["historical"] for r in recorded()}
    fresh={r["seed"]:r["v12"] for r in recorded()}
    for run in runs:
        run["differences"]=[r for r in run["rows"] if r["outcome"]!=original[r["seed"]]]
        run["differences_vs_fresh_v12"]=[r for r in run["rows"] if r["outcome"]!=fresh[r["seed"]]]
    save(OUT/"historical_replay.json",dict(hardware_lock_sha256=freeze(),runs=runs))
    print([r["differences"] for r in runs],flush=True)


if __name__=="__main__":
    main()
