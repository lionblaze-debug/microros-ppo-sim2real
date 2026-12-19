"""Complete the 64-condition paired deterministic checkpoint evaluation.

Full rollout cross-normalizer checks are retained for the seed that showed
collapse.  For seed 789101, the same raw 64-observation probes isolate
normalizer effects; sampled-policy outcomes are a 16-condition supplement.
"""
import json
import torch

from algorithm_v12.diagnose import save
from algorithm_v17.diagnostics import evaluate_policy
from algorithm_v17.env import DEV_SEEDS, OUT


def main():
    torch.set_num_threads(1)
    path = OUT / "CHECKPOINT_CROSS_EVALUATION.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    completed = {(x["train_seed"], x["model_step"], x["mode"])
                 for x in result["results"]}
    for step in (16384, 32768):
        key = (789101, step, "deterministic")
        if key not in completed:
            row = evaluate_policy(789101, step, step, "deterministic",
                                 seeds=DEV_SEEDS,
                                 trace_root=OUT / "traces" / f"789101_{step}_deterministic")
            result["results"].append(row)
            save(path, result)
            print("checkpoint-eval", 789101, step, "deterministic",
                  row["summary"]["outcomes"], flush=True)

        # A paired 16-scenario stochastic supplement is adequate here because
        # the deterministic checkpoint score and fixed-observation distribution
        # probes both use all 64 conditions.
        key = (789101, step, "stochastic")
        if key not in completed:
            row = evaluate_policy(789101, step, step, "stochastic",
                                 seeds=DEV_SEEDS[:16],
                                 trace_root=OUT / "traces" / f"789101_{step}_stochastic16")
            row["sample_scope"] = "first 16 paired development conditions; stochastic supplement"
            result["results"].append(row)
            save(path, result)
            print("checkpoint-eval", 789101, step, "stochastic16",
                  row["summary"]["outcomes"], flush=True)

    result["holdout_used"] = False
    result["evaluation_scope_note"] = (
        "All four seed/checkpoint pairs use 64 common new deterministic conditions. "
        "Seed 789001 has 64 stochastic episodes per checkpoint and full rollout "
        "cross-normalizer tests. Seed 789101 has 16 stochastic paired episodes "
        "per checkpoint; both seeds have 64-condition raw-observation cross-stat "
        "policy probes."
    )
    save(path, result)


if __name__ == "__main__":
    main()
