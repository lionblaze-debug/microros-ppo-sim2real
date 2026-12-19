"""Evaluate shield-trained policies with and without the execution constraint."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json

import torch

from algorithm_v12.diagnose import freeze, save
from algorithm_v12.viewer import load_bundle
from algorithm_v13.calibrate import OUT
from algorithm_v13.experiment import SafetyEnv, episodes, summarize
from algorithm_v13.train import SEEDS, STEPS_PER_LEVEL
from scripts.train_hardware_v11 import DEV


def job(item):
    seed,step,enabled = item
    torch.set_num_threads(1)
    bundle=OUT/"runs"/f"B_{seed}"/f"step_{step:07d}"
    model,norm=load_bundle(bundle)
    env=SafetyEnv(enabled=enabled,level=4)
    try:
        rows=[episodes(model,norm,env,s) for s in DEV]
    finally:
        env.close()
        norm.close()
    return dict(train_seed=seed,checkpoint_steps=step,safety_enabled=enabled,episodes=rows,
                summary=summarize(rows),bundle=str(bundle))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=("early","late","all"),default="all")
    args=parser.parse_args()
    locked=freeze()
    levels=(STEPS_PER_LEVEL,4*STEPS_PER_LEVEL)
    paths=[]
    for phase,step,enabled in (("early",levels[0],True),("late",levels[-1],False)):
        path=OUT/f"policy_audit_{phase}.json"
        paths.append(path)
        if args.phase not in (phase,"all"):
            continue
        with ProcessPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(job,[(seed,step,enabled) for seed in SEEDS]))
        save(path,results)
    if all(path.is_file() for path in paths):
        results=[r for path in paths for r in json.loads(path.read_text(encoding="utf-8"))]
        save(OUT/"policy_audit.json",dict(runs=results,hardware_lock_sha256=locked,
                                        final_holdout_used=False))


if __name__=="__main__":
    main()
