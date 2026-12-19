"""Plot actual checkpoint evaluation rows without interpolating missing metrics."""
import json

import matplotlib.pyplot as plt

from envs.config import ROOT


def main():
    root = ROOT/"outputs/runs"
    rows = []
    for run in ("sanity_3201", "baseline_3201"):
        rows.extend(json.loads(line) for line in (root/run/"training.jsonl").read_text().splitlines())
    steps = [row["steps"] for row in rows]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.7, 6.4))
    ax, distance = axes
    for key, label, color in [("capture_rate", "L4 development capture", "#166c69"),
                              ("collision_rate", "L4 development collision", "#b03b3b")]:
        ax.plot(steps, [100*r["dev"][key] for r in rows], "o-", color=color, label=label)
    ax.plot(steps, [100*r["diagnostic"]["capture_rate"] for r in rows], "o--",
            color="#3f62a1", label="L1 diagnostic capture")
    ax.set_ylim(-4, 104)
    ax.set_ylabel("Episodes (%)")
    ax.legend(loc="upper left", frameon=False)
    distance.plot(steps, [r["dev"]["mean_min_distance"] for r in rows], "o-", color="#51467e")
    distance.set(ylabel="L4 mean minimum distance (m)", xlabel="Cumulative transitions")
    for plot in axes:
        for boundary in (16384, 32768, 40960):
            plot.axvline(boundary, color="#808080", lw=.8, alpha=.45)
        plot.grid(axis="y", alpha=.16)
    fig.suptitle("MicroROS-PPO v1.0 | training seed 3201")
    fig.tight_layout()
    fig.savefig(root/"standard_ppo_learning.png", dpi=150)


if __name__ == "__main__":
    main()
