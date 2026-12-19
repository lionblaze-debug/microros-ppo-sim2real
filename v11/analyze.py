import gzip
import json
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

from v11.audit import OUTPUT, write


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def traces(folder):
    for path in sorted((folder/"traces").glob("*.jsonl.gz")):
        with gzip.open(path,"rt",encoding="utf-8") as source:
            yield int(path.name.split(".")[0]),[json.loads(line) for line in source]


def detail(directory):
    dt = .05
    paths = sorted((directory/"episodes").glob("*.json"))
    episodes = [read(p) for p in paths]
    if not episodes:
        raise ValueError(f"No episodes in {directory}")
    aggregates, dwell = defaultdict(list), defaultdict(list)
    out_fov = Counter()
    age_counts = Counter()
    for _, series in traces(directory):
        step = 0
        previously_available = False
        previously_fused = False
        was_expired = True
        labels = []
        for row in series:
            reason = row["reason"]
            previously_available |= row["geometry"]=="detectable"
            previously_fused |= row["fusion"]
            expired = row["estimate_expired"]
            if expired:
                age_counts["expired_after_valid" if previously_fused else "never_acquired"] += 1
                age_counts["expiry_events"] += not was_expired
            elif row["historical"]:
                age_counts["coasting"] += 1
            was_expired = expired
            if reason == "out_of_fov":
                reason = ("out_of_fov_after_geometry_available" if previously_available else
                          "out_of_fov_before_first_geometry_available")
                out_fov[reason]+=1
            labels.append(reason)
        future = np.full(len(series)+1,len(series),dtype=np.int32)
        for i in range(len(series)-1,-1,-1):
            future[i] = i if series[i]["fusion"] else future[i+1]
        while step<len(series):
            reason = labels[step]
            end = step+1
            while end<len(series) and labels[end]==reason:
                end += 1
            if reason!="valid":
                nxt = int(future[end])
                dwell[reason].append((end-step)*dt)
                aggregates[reason].append((nxt-end+1)*dt if nxt<len(series) else None)
            step=end
    total = sum(row["steps"] for row in episodes)
    visibility = [row["valid_steps"]/row["steps"] for row in episodes]
    return dict(n=len(episodes), pooled_invalid=1-sum(row["valid_steps"] for row in episodes)/total,
                episode_mean_invalid=1-float(np.mean(visibility)),
                out_of_fov_before_after=dict(out_fov),
                estimate_age_counts=dict(age_counts),
                longest_motion={key:max([n for row in episodes for n in row["motion_spells"].get(key,[])] or [0])*dt
                                for key in ("stop","rotate")},
                by_reason={reason:dict(events=len(values), recovered=sum(x is not None for x in values),
                                       recover_within_2s=sum(x is not None and x<=2 for x in values),
                                       duration_p50_s=float(np.median(dwell[reason])),
                                       duration_max_s=max(dwell[reason]),
                                       recovery_after_spell_p50_s=float(np.median([x for x in values if x is not None]))
                                       if any(x is not None for x in values) else None)
                           for reason,values in aggregates.items()})


def plot_contacts(replay):
    colors = {"gap_m":"#134c71","braking_m":"#ab3d3d","red_v":"#386746",
              "closing_mps":"#cc6e11","hold_s":"#534786"}
    rows = [read(p) for p in sorted((replay/"episodes").glob("*.json"))]
    contacts = [row for row in rows if "contact_window" in row]
    fig, axes = plt.subplots(len(contacts), 2, figsize=(11,9), sharex=True)
    for i,row in enumerate(contacts):
        ax,speed_ax = axes[i]
        data = row["contact_window"]
        t = np.array([x["time"]-data[-1]["time"] for x in data])
        for key, label in (("gap_m","Body clearance"),("braking_m","Relative stop envelope")):
            ax.plot(t,[x[key] for x in data],label=label,color=colors[key], marker=".",ms=3)
        for key, label in (("red_v","Red signed speed"),("closing_mps","Relative closing")):
            speed_ax.plot(t,[x[key] for x in data],label=label,color=colors[key],marker=".",ms=3)
        for a in (ax,speed_ax):
            a.axhline(0,color="#888",lw=.6)
            a.grid(alpha=.15)
            lost = [k for k,x in enumerate(data) if not x["fusion"]]
            for k in lost:
                a.axvspan(t[k]-.025,t[k]+.025,color="#9c8cad",alpha=.13,lw=0)
        ax.set_ylabel(f"{row['seed']}\nDistance (m)")
        speed_ax.set_ylabel("Speed (m/s)")
    for a in axes[0]:
        a.legend(loc="upper left",frameon=False,fontsize=8)
    speed_ax.set_xlabel("Seconds before contact")
    ax.set_xlabel("Seconds before contact")
    fig.suptitle("Four reproduced red–blue contacts · purple shading: fusion invalid")
    fig.tight_layout()
    fig.savefig(OUTPUT/"audit/contact_windows.png",dpi=145)
    plt.close(fig)


def factor_effects(audit):
    cells = {}
    for k in "ABCD":
        cells[k] = {row["seed"]:row for p in sorted((audit/k/"episodes").glob("*.json")) if (row:=read(p))}
    pairs = (("A","B"),("C","D"),("A","C"),("B","D"))
    cn = dict()
    for left,right in pairs:
        seeds = sorted(cells[left].keys() & cells[right].keys())
        vals = {}
        for metric in ("capture","collision","min_distance"):
            diffs = np.asarray([float(cells[right][seed][metric])-float(cells[left][seed][metric]) for seed in seeds])
            rng = np.random.default_rng(8431)
            boots = rng.choice(diffs,(4000,len(diffs)),replace=True).mean(axis=1)
            vals[metric] = dict(delta=float(diffs.mean()), ci95=np.quantile(boots,[.025,.975]).tolist())
        cn[f"{right}-{left}"] = dict(n=len(seeds),**vals)
    return cn


if __name__ == "__main__":
    audit = OUTPUT/"audit"
    directories = [p for p in audit.iterdir() if p.is_dir() and (p/"summary.json").exists()]
    write(audit/"cause_recovery.json",{p.name:detail(p) for p in directories})
    replay = audit/"replay_v10_consumed"
    plot_contacts(replay)
    if all((audit/k/"summary.json").exists() for k in "ABCD"):
        write(audit/"factor_paired_effects.json",factor_effects(audit))
