"""Summarize completed, equal-budget v1.1 runs on the development distribution."""
import argparse
import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch

from envs.config import ROOT
from scripts.train import sha
from v11.analyze import read
from v11.audit import OUTPUT, write
from v11.environment import SETTINGS, ExperimentEnv
from v11.train import ARMS, paired_load


def profile(checkpoint):
    policy, norm, meta = paired_load(checkpoint)
    env = ExperimentEnv(meta["environment"], observation_dim=meta["observation_dim"], profile=True)
    rows = []
    try:
        start = SETTINGS["selection_seed_start"]
        for seed in range(start, start+SETTINGS["selection_episodes"]):
            obs, _ = env.reset(seed=seed)
            while True:
                begin = perf_counter()
                action, _ = policy.predict(norm.normalize_obs(obs), deterministic=True)
                inference = (perf_counter()-begin)*1000
                obs, _, done, cutoff, info = env.step(action)
                rows.append([inference, info["step_ms"], inference+info["step_ms"]])
                if done or cutoff:
                    break
    finally:
        env.close()
        norm.close()
    return dict(steps=len(rows), order=["policy_with_normalization","env_control","sum"],
                mean_ms=np.mean(rows,axis=0).tolist(), p95_ms=np.quantile(rows,.95,axis=0).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=49152)
    args = parser.parse_args()
    torch.set_num_threads(1)
    runs = OUTPUT/"runs"
    names = ("nominal_best_v10", "nominal_final_v10")
    report = {k:read(OUTPUT/"audit"/k/"summary.json") for k in names}
    arms = {}
    fig, axes = plt.subplots(2,1,figsize=(9.,6.4),sharex=True)
    for name in ARMS:
        root = runs/f"corrected_{name}"
        rows = [json.loads(line) for line in (root/"training.jsonl").read_text().splitlines()]
        if rows[-1]["steps"] != args.budget:
            raise SystemExit(f"{name} did not complete the shared budget")
        if sum(rows[-1]["actual_stage_steps"].values()) != args.budget:
            raise SystemExit(f"{name} is missing realized curriculum samples")
        best = read(root/"best.json")
        ck = root/best["checkpoint"]
        policy, norm, manifest = paired_load(ck)
        norm.close()
        row = dict(actual_steps=rows[-1]["steps"], best_steps=policy.num_timesteps, best=best["dev"],
                   final=rows[-1]["dev"], checkpoints=rows, checkpoint=ck.relative_to(ROOT).as_posix(),
                   weights_sha256=manifest["artifacts"]["model.zip"],
                   vecnormalize_sha256=manifest["artifacts"]["vecnormalize.pkl"],
                   gates=[dict(steps=r["steps"],stage=r["stage"],**r["gate"])
                          for r in rows if "gate" in r])
        arms[name] = row
        steps = [r["steps"] for r in rows]
        for metric, ax in zip(("capture","collision"),axes,strict=True):
            ax.plot(steps,[r["dev"][metric]*100 for r in rows], "o-", label=name)
    for metric, ax in zip(("capture","collision"),axes,strict=True):
        old_score = report["nominal_best_v10"][metric]*100
        ax.axhline(old_score,color="#555",linestyle="--",lw=1,label="v1.0 10,240")
        ax.set_ylabel(f"{metric.title()} (%)")
        ax.grid(alpha=.15)
        ax.legend(frameon=False,ncol=3,fontsize=8)
    axes[-1].set_xlabel("Cumulative training transitions")
    fig.suptitle("v1.1 | Equal-budget Standard PPO on the same 24 L4 development seeds")
    fig.tight_layout()
    fig.savefig(OUTPUT/"learning_curves.png",dpi=145)
    winner = max(arms,key=lambda k:(arms[k]["best"]["capture"],-arms[k]["best"]["collision"],
                                   -arms[k]["best"]["min_distance_m"]))
    report.update(arms=arms, winner=winner, selected_checkpoint=arms[winner]["checkpoint"],
                  total_training_steps=sum(a["actual_steps"] for a in arms.values()),
                  benchmarks={str(n):json.loads((runs/f"bench_{n}"/"training.jsonl").read_text()
                                                .splitlines()[-1])["fps_excluding_eval"]
                              for n in (1,2,4)})
    report["selected_development_timing"] = profile(ROOT/arms[winner]["checkpoint"])
    write(OUTPUT/"comparison.json", report)
    start = SETTINGS["holdout_seed_start"]
    write(OUTPUT/"holdout_reservation.json",dict(status="reserved_not_executed",
          seeds=list(range(start,start+SETTINGS["holdout_episodes"])), task="unmodified v1.0 nominal L4",
          selection_permitted=False, notes="Requires a frozen policy and configuration before execution"))
    files = sorted(p for p in (ROOT/"v11").iterdir() if p.suffix in {".py",".json"})
    write(OUTPUT/"v1.1_source_hashes.json",{p.relative_to(ROOT).as_posix():sha(p) for p in files})
    print(winner, arms[winner]["best"]["capture"], arms[winner]["best"]["collision"])


if __name__ == "__main__":
    main()
