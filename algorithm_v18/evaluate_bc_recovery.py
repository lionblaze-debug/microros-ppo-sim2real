"""Evaluate the two DAgger-augmented BC models on a fresh 64-scene dev set."""
import torch
from algorithm_v12.diagnose import save
from algorithm_v18.experiment import OUT,DEV_SEEDS,locked_manifest
from algorithm_v18.evaluate import evaluate
from hardware_v11.smoke import load_policy

SEEDS=(818201,818301)

def main():
    torch.set_num_threads(1); rows=[]
    for seed in SEEDS:
        folder=OUT/"bc"/f"seed_{seed}"/"selected"
        model,norm=load_policy(folder)
        try:
            result=evaluate(model,norm,DEV_SEEDS,deterministic=True,
                save_traces_to=folder/"dagger_dev64.json")
            s=result["summary"]
            rows.append(dict(seed=seed,model=str(folder.relative_to(OUT)),summary=s,
                episodes=result["episodes"],pass_capture=s["capture_rate"]>=.90,
                pass_collision=s["collision_rate"]<=.05))
            print(f"DAgger BC seed={seed} dev64={s}",flush=True)
        finally: norm.close()
    passed=all(r["pass_capture"] and r["pass_collision"] for r in rows)
    save(OUT/"BC_DAGGER_CLOSED_LOOP_DEV.json",dict(lock=locked_manifest(),seeds=rows,
        dev_seeds=list(DEV_SEEDS),all_seeds_pass=passed,holdout_used=False,
        demonstration_interactions=int(len(__import__("numpy").load(
            OUT/"demonstrations"/"dagger_recovery.npz")["observations"]))))
    print("DAgger BC dev gate",passed,flush=True)

if __name__=="__main__": main()
