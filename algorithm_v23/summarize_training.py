"""Produce v2.3 A/B comparison plots and development-only checkpoint triage."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithm_v23.train_adaptive_collision import ROOT, OUT


SEED = 2_330_001


def read_history(variant):
    path = OUT / variant / f"seed_{SEED}" / "training_history.json"
    return json.loads(path.read_text(encoding="utf-8"))


def rank(row):
    ev = row["evaluation_l7_dev_16"]
    # Triage-only balanced count: capture rewarded, task collision and timeout penalized equally.
    # It is not the formal 90%/5% acceptance metric and cannot replace 64+ episode evaluation.
    score = int(ev["captures"]) - int(ev["collisions"]) - int(ev["timeouts"])
    return (score, float(ev["capture_rate"]), -float(ev["collision_rate"]),
            -float(ev["timeout_rate"]), -float(ev["stopped_fraction"]))


def main():
    A, B = read_history("A_original"), read_history("B_adaptive_collision")
    a_steps = {int(row["global_step"]): row for row in A}
    b_steps = {int(row["global_step"]): row for row in B}
    shared_steps = sorted(set(a_steps) & set(b_steps))
    if not shared_steps:
        raise RuntimeError("A/B do not have a shared checkpoint step")
    plots = OUT / "plots"; plots.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    colors = {"A_original":"#2563eb", "B_adaptive_collision":"#dc2626"}
    for variant, rows in (("A_original", A), ("B_adaptive_collision", B)):
        x = np.asarray([(r["global_step"]-708608)/1000 for r in rows])
        ev = [r["evaluation_l7_dev_16"] for r in rows]
        axes[0,0].plot(x,[v["capture_rate"] for v in ev],"o-",label=variant,color=colors[variant])
        axes[0,0].plot(x,[v["collision_rate"] for v in ev],"s--",alpha=.75,color=colors[variant])
        axes[0,1].plot(x,[v["timeout_rate"] for v in ev],"o-",label=variant,color=colors[variant])
        audit=[r["audit"] for r in rows]
        axes[1,0].plot(x,[a["raw_policy_action_clip_fraction"] for a in audit],"o-",label=variant,color=colors[variant])
        axes[1,1].plot(x,[r["training_fps"] for r in rows],"o-",label=variant,color=colors[variant])
    axes[0,0].set_title("L7 16-episode development screens"); axes[0,0].set_ylabel("Rate"); axes[0,0].set_ylim(0,1); axes[0,0].set_xlabel("Added PPO transitions (thousands)")
    axes[0,0].legend()
    axes[0,1].set_title("Timeout rate"); axes[0,1].set_ylim(0,1); axes[0,1].set_xlabel("Added PPO transitions (thousands)"); axes[0,1].legend()
    axes[1,0].set_title("Raw sampled action outside [-1,1] fraction"); axes[1,0].set_ylim(0,1); axes[1,0].set_xlabel("Added PPO transitions (thousands)"); axes[1,0].legend()
    axes[1,1].set_title("Measured CPU PPO training throughput"); axes[1,1].set_ylabel("Transitions/s"); axes[1,1].set_xlabel("Added PPO transitions (thousands)"); axes[1,1].legend()
    fig.suptitle("v2.3 paired A/B (small development screens, not final evaluation)")
    fig.savefig(plots/"adaptive_collision_ab.png",dpi=160); plt.close(fig)

    b_last = B[-1]
    schedule = b_last["audit"]["lambda_history"]
    fig, ax = plt.subplots(figsize=(9,4),constrained_layout=True)
    if schedule:
        x=[(s["global_step"]-708608)/1000 for s in schedule]
        ax.plot(x,[s["next_rollout_lambda"] for s in schedule],"o-",label="lambda for next rollout")
        ax2=ax.twinx(); ax2.plot(x,[s["recent_l7_collision_rate"] for s in schedule],"s--",color="#dc2626",label="recent training L7 collision rate")
        ax2.axhline(.05,color="#dc2626",alpha=.4,linestyle=":")
        h1,l1=ax.get_legend_handles_labels();h2,l2=ax2.get_legend_handles_labels();ax.legend(h1+h2,l1+l2,loc="best")
    ax.set_title("Training-only adaptive collision coefficient");ax.set_xlabel("Added PPO transitions (thousands)");ax.set_ylabel("lambda (raw reward units)")
    fig.savefig(plots/"lambda_schedule.png",dpi=160);plt.close(fig)

    candidates={}
    for name, rows in (("A_original",A),("B_adaptive_collision",B)):
        chosen=max(rows,key=rank)
        ev=chosen["evaluation_l7_dev_16"]
        candidates[name]=dict(global_step=int(chosen["global_step"]), added_steps=int(chosen["added_steps"]),
            path=str(OUT/name/f"seed_{SEED}"/"checkpoints"/f"step_{chosen['global_step']:08d}"),
            captures=int(ev["captures"]),collisions=int(ev["collisions"]),timeouts=int(ev["timeouts"]),
            capture_rate=float(ev["capture_rate"]),collision_rate=float(ev["collision_rate"]),
            timeout_rate=float(ev["timeout_rate"]),stopped_fraction=float(ev["stopped_fraction"]),
            development_triage_score=rank(chosen)[0], selection_rule="max(captures-collisions-timeouts), then capture, lower collision/timeout/stopped; 16-episode screens only")
    paired=[]
    for step in shared_steps:
        ar,br=a_steps[step],b_steps[step]
        av,bv=ar["evaluation_l7_dev_16"],br["evaluation_l7_dev_16"]
        paired.append(dict(global_step=step, dev_seed_base=2_330_000+((step-708608)//8192)*100,
            A={k:av[k] for k in ("captures","collisions","timeouts","capture_rate","collision_rate","timeout_rate","stopped_fraction")},
            B={k:bv[k] for k in ("captures","collisions","timeouts","capture_rate","collision_rate","timeout_rate","stopped_fraction")},
            lambda_B=float(br["audit"]["lambda_for_next_rollout"]),
            actual_stage_step_fractions_A=ar["audit"]["aggregate_stage_step_fractions"],
            actual_stage_step_fractions_B=br["audit"]["aggregate_stage_step_fractions"]))
    result=dict(source_checkpoint="outputs/algorithm_v22/best_model_step_00708608", source_global_step=708608,
        paired_training_seed=SEED, steps_per_branch=int(A[-1]["added_steps"]), paired_global_steps=shared_steps,
        screening_episodes=16, paired_development_screens=paired, candidate_checkpoints=candidates,
        lambda_update_history=schedule, final_holdout_used=False,
        interpretation="Candidates are development-only triage. 64-episode paired development evaluation and holdout decision remain separate.")
    (OUT/"paired_ab_comparison.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["# v2.3 adaptive collision PPO A/B comparison","",
        f"Both branches start from the same pure-PPO checkpoint at global step 708,608 with its paired optimizer, VecNormalize and RNG state. Each branch requested {A[-1]['added_steps']:,} online PPO transitions; the fixed-worker actual stage mixture was measured from every rollout.","",
        "## Matched development screens","",
        "Each row is 16 L7 development episodes per branch at the same global step and same generated seed block. These screens are noisy and are used only for triage.","",
        "| Added transitions | A capture/collision/timeout | B capture/collision/timeout | B lambda | A actual L7/L6 step share | B actual L7/L6 step share |","|---:|---:|---:|---:|---|---|"]
    for row in paired:
        a,b=row["A"],row["B"]
        lines.append(f"| {row['global_step']-708608:,} | {a['captures']}/16, {a['collisions']}/16, {a['timeouts']}/16 | {b['captures']}/16, {b['collisions']}/16, {b['timeouts']}/16 | {row['lambda_B']:.3f} | 75% / 25% | 75% / 25% |")
    lines += ["","## Candidate checkpoints","","The preliminary triage score is `captures - collisions - timeouts`, followed by capture rate and lower collision, timeout and stopped fractions. It is not the research acceptance metric. Candidate paths are provided to enable the next 64-episode common-seed development comparison.",""]
    for name,c in candidates.items():
        lines.append(f"- **{name}**: step {c['global_step']}, {c['captures']}/16 captures, {c['collisions']}/16 collisions, {c['timeouts']}/16 timeouts; [checkpoint]({c['path']}).")
    lines += ["","## Controls and interpretation","","The PPO architecture and hyperparameters remain those loaded from v2.2. Both groups share four workers assigned L7, L7, L6 transition and L7 hard-case; actual step shares are 75%/25%. The adaptive group updates lambda only from complete training L7 episodes and applies each value for a full PPO rollout. Both groups start with matched VecNormalize statistics and continue `norm_reward=true`; raw reward terms and return-RMS are saved per checkpoint.","","The online raw sampled-action clipping fraction is also logged. It is high in the source and both v2.3 branches; this indicates substantial Gaussian samples lie outside the executable Box range. It is a separate policy/action-distribution diagnostic and was not changed by this reward-only ablation.","","No final holdout was used. No branch is called passing unless a separate larger development evaluation and eventual locked final evaluation support that claim.",""]
    (OUT/"PPO_AB_COMPARISON.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"steps":len(shared_steps),"candidate_checkpoints":candidates,"lambda_updates":len(schedule),"plot":str(plots/"adaptive_collision_ab.png")},indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()

