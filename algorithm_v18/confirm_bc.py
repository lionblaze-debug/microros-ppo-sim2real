"""Independent 64-scene confirmation for the two selected pure-BC policies."""
import json
import torch

from algorithm_v12.diagnose import save
from algorithm_v18.experiment import OUT,locked_manifest
from algorithm_v18.evaluate import evaluate
from hardware_v11.smoke import load_policy

CONFIRM_SEEDS=tuple(range(815001,815065))


def main():
    torch.set_num_threads(1)
    results=[]
    for seed in (818001,818101):
        folder=OUT/"bc"/f"seed_{seed}"/"selected"
        model,norm=load_policy(folder)
        try:
            result=evaluate(model,norm,CONFIRM_SEEDS,deterministic=True,
                save_traces_to=OUT/"bc"/f"seed_{seed}"/"selected"/"confirm64.json")
            s=result["summary"]
            results.append(dict(seed=seed,model=str(folder.relative_to(OUT)),summary=s,
                per_episode=result["episodes"],capture_gate=s["capture_rate"]>=.90,
                collision_gate=s["collision_rate"]<=.05))
            print(f"BC confirmation seed={seed} {s}",flush=True)
        finally: norm.close()
    passed=all(r["capture_gate"] and r["collision_gate"] for r in results)
    report=dict(lock=locked_manifest(),confirmation_seeds=list(CONFIRM_SEEDS),seeds=results,
        all_seeds_pass=passed,independent_of_model_selection_dev=True,final_holdout_used=False,
        scene_jitter=dict(distance_m="base grid +/- 0.035",bearing_rad="octant +/- 0.10"))
    save(OUT/"BC_INDEPENDENT_CONFIRMATION.json",report)
    print("independent confirmation gate",passed,flush=True)


if __name__=="__main__": main()
