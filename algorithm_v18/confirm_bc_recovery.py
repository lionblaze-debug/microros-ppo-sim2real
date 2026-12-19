"""Independent confirmation for DAgger-augmented BC on never-selected jitter scenes."""
import torch
from algorithm_v12.diagnose import save
from algorithm_v18.experiment import OUT,locked_manifest
from algorithm_v18.evaluate import evaluate
from hardware_v11.smoke import load_policy

SEEDS=(818201,818301)
CONFIRM_SEEDS=tuple(range(815001,815065))

def main():
    torch.set_num_threads(1); rows=[]
    for seed in SEEDS:
        folder=OUT/"bc"/f"seed_{seed}"/"selected"
        model,norm=load_policy(folder)
        try:
            result=evaluate(model,norm,CONFIRM_SEEDS,deterministic=True,
                save_traces_to=folder/"dagger_confirm64.json")
            s=result["summary"]
            rows.append(dict(seed=seed,model=str(folder.relative_to(OUT)),summary=s,
                episodes=result["episodes"],pass_capture=s["capture_rate"]>=.90,
                pass_collision=s["collision_rate"]<=.05))
            print(f"DAgger BC confirmation seed={seed}={s}",flush=True)
        finally: norm.close()
    passed=all(r["pass_capture"] and r["pass_collision"] for r in rows)
    save(OUT/"BC_DAGGER_INDEPENDENT_CONFIRMATION.json",dict(lock=locked_manifest(),
        confirmation_seeds=list(CONFIRM_SEEDS),seeds=rows,all_seeds_pass=passed,
        independent_of_model_selection_dev=True,holdout_used=False))
    print("DAgger BC confirmation gate",passed,flush=True)

if __name__=="__main__": main()
