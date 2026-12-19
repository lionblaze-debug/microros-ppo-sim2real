"""Run 64 independent Stage-1 development episodes for each selected pure-BC seed."""
import json
from pathlib import Path
import torch

from algorithm_v12.diagnose import save
from algorithm_v18.experiment import OUT,DEV_SEEDS,locked_manifest
from algorithm_v18.evaluate import evaluate
from hardware_v11.smoke import load_policy


def main():
    torch.set_num_threads(1)
    index=json.loads((OUT/"bc_training_index.json").read_text(encoding="utf-8"))
    results=[]
    for entry in index["seeds"]:
        folder=OUT/entry["selected"]
        model,norm=load_policy(folder)
        try:
            result=evaluate(model,norm,DEV_SEEDS,deterministic=True,
                save_traces_to=OUT/"bc"/f"seed_{entry['seed']}"/"selected"/"dev64.json")
            summary=result["summary"]
            results.append(dict(seed=entry["seed"],model=str(folder.relative_to(OUT)),summary=summary,
                per_episode=result["episodes"],capture_gate=summary["capture_rate"]>=.90,
                collision_gate=summary["collision_rate"]<=.05))
            print(f"pure BC seed={entry['seed']} dev64={summary}",flush=True)
        finally: norm.close()
    passed=all(row["capture_gate"] and row["collision_gate"] for row in results)
    report=dict(lock=locked_manifest(),seeds=results,dev_seed_list=list(DEV_SEEDS),
        all_seeds_basic_gate_pass=passed,stage1_final_holdout_used=False,
        note="This 64-scene set is for v1.8 development/model selection, not the final holdout.")
    save(OUT/"BC_CLOSED_LOOP_DEV.json",report)
    (OUT/"BC_TRAINING_REPORT.md").write_text(
        "# BC training and closed-loop validation\n\n"
        f"The two independently initialized BC seeds were evaluated on 64 paired Stage-1 development scenes each. Overall basic gate: **{'PASS' if passed else 'FAIL'}**.\n\n"
        +"|Seed|Captures|Collisions|Timeouts|Capture rate|Collision rate|Mean stopped fraction|Stage-1 basic gate|\n|---:|---:|---:|---:|---:|---:|---:|---|\n"
        +"\n".join(f"|{r['seed']}|{r['summary']['captures']}/64|{r['summary']['collisions']}/64|{r['summary']['timeouts']}/64|{r['summary']['capture_rate']:.1%}|{r['summary']['collision_rate']:.1%}|{r['summary']['stopped_fraction']:.1%}|{'PASS' if r['capture_gate'] and r['collision_gate'] else 'FAIL'}|" for r in results)
        +"\n\nPer-episode rows and full time-series traces are in `BC_CLOSED_LOOP_DEV.json` and each selected checkpoint's `dev64.json`. The 64 seeds are a new development set; no final holdout was read.\n",
        encoding="utf-8")
    print("BC basic gate",passed,flush=True)


if __name__=="__main__": main()
