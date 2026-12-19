"""Package algorithm_v2.0 audits, paired branch results, curves, and integrity hashes."""
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v20"
BRANCH_ROOT = OUT / "branches"
FROZEN_ROOT = OUT / "frozen_evaluation"
LOCK_PATH = ROOT / "outputs" / "hardware_v11" / "final_hardware_lock.json"
V19_LOCK = OUT / "HISTORICAL_AUDIT.json"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
BRANCH_NAMES = ["A_level0_only", "B_level1_only", "C_mix50", "D_adaptive", "E_continuous_distance"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def success(summary):
    return bool(summary and summary.get("capture_rate", 0) >= .90 and summary.get("collision_rate", 1) <= .05)


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0., mid - half), min(1., mid + half)]


def collect_branch(name):
    folder = BRANCH_ROOT / name
    history_path = folder / "training_history.json"
    if not history_path.exists():
        return None
    history = read(history_path)
    complete_path = folder / "completed.json"
    complete = read(complete_path) if complete_path.exists() else None
    return dict(name=name, history=history, complete=complete, folder=folder)


def branch_summary(record):
    if record is None:
        return None
    history = record["history"]
    last = history[-1] if history else {}
    paired = last.get("paired_dev", {})
    l0, l1 = paired.get("0", {}), paired.get("1", {})
    l0_adjacent = [success(r.get("paired_dev", {}).get("0")) for r in history[-2:]]
    l1_adjacent = [success(r.get("paired_dev", {}).get("1")) for r in history[-2:]]
    return dict(branch=record["name"], checkpoints=len(history), actual_branch_steps=last.get("branch_interactions", 0),
        global_step=last.get("global_step"), stage_step_counts=(record["complete"] or {}).get("actual_stage_step_counts", {}),
        stage_step_fractions=(record["complete"] or {}).get("actual_stage_step_fractions", {}),
        episode_counts=(record["complete"] or {}).get("actual_spawn_episode_counts", {}),
        final_level0=l0, final_level1=l1,
        level0_two_adjacent_screens_pass=(len(l0_adjacent) == 2 and all(l0_adjacent)),
        level1_two_adjacent_screens_pass=(len(l1_adjacent) == 2 and all(l1_adjacent)),
        both_tasks_stably_passed=(len(l0_adjacent) == 2 and all(l0_adjacent) and
                                  len(l1_adjacent) == 2 and all(l1_adjacent)),
        adaptive_next_fraction=last.get("adaptive_rule"), continuous_upper_m=last.get("continuous_distance_upper_m"),
        final_checkpoint=last.get("checkpoint"), ppo_metrics=last.get("ppo_metrics", {}),
        action_distribution=dict(log_std=last.get("action_log_std"), std=last.get("action_std"),
                                 raw_clip_fraction=last.get("rollout", {}).get("raw_action_clip_fraction")),
        advantage=last.get("rollout_advantages"), critic_values=last.get("rollout_value_estimates"),
        retention_confirmed=False, holdout_used=False)


def load_frozen_summary():
    path = FROZEN_ROOT / "summary.json"
    return read(path) if path.exists() else {"cells": {}}


def best_branch_checkpoint(records):
    candidates = []
    for record in records:
        if not record:
            continue
        for row in record["history"]:
            cells = row.get("paired_dev", {})
            if "0" not in cells or "1" not in cells:
                continue
            l0, l1 = cells["0"], cells["1"]
            min_capture = min(l0.get("capture_rate", 0.), l1.get("capture_rate", 0.))
            max_collision = max(l0.get("collision_rate", 1.), l1.get("collision_rate", 1.))
            total_timeout = l0.get("timeout_rate", 1.) + l1.get("timeout_rate", 1.)
            candidates.append(((min_capture, -max_collision, -total_timeout, int(row["global_step"])),
                               record, row))
    return max(candidates, key=lambda item: item[0]) if candidates else None


def write_plots(records, frozen, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    for record in records:
        if not record:
            continue
        xs = [r["branch_interactions"] for r in record["history"]]
        for stage, color in (("0", "tab:blue"), ("1", "tab:orange")):
            ys = [r.get("paired_dev", {}).get(stage, {}).get("capture_rate", np.nan) for r in record["history"]]
            ax.plot(xs, ys, marker="o", label=f"{record['name']} L{stage}", alpha=.8)
    ax.axhline(.90, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="branch PPO environment steps", ylabel="paired deterministic capture rate", ylim=(-.03, 1.03))
    ax.grid(True, alpha=.25); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(plot_dir / "branch_capture_retention.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    names, l0, l1 = [], [], []
    for record in records:
        if not record:
            continue
        names.append(record["name"])
        complete = record["complete"] or {}
        fractions = complete.get("actual_stage_step_fractions", {})
        l0.append(fractions.get("0", 0.)); l1.append(fractions.get("1", 0.))
    x = np.arange(len(names))
    ax.bar(x, l0, label="actual L0 environment steps")
    ax.bar(x, l1, bottom=l0, label="actual L1 environment steps")
    ax.set_xticks(x, names, rotation=20, ha="right"); ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of PPO interactions"); ax.legend(); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); fig.savefig(plot_dir / "actual_curriculum_step_mix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for record in records:
        if not record:
            continue
        rows = [r for r in record["history"] if r.get("ppo_metrics")]
        xs = [r["branch_interactions"] for r in rows]
        ys = [r["ppo_metrics"].get("train/approx_kl", np.nan) for r in rows]
        ax.plot(xs, ys, marker="o", label=record["name"])
    ax.set(xlabel="branch PPO environment steps", ylabel="Approx KL")
    ax.grid(True, alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(plot_dir / "branch_approx_kl.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    cells = frozen.get("cells", {})
    labels, cap_d, cap_s = [], [], []
    for model_name, stages in cells.items():
        for stage in ("0", "1"):
            d = stages.get(stage, {}).get("deterministic", {}).get("summary")
            s = stages.get(stage, {}).get("stochastic", {}).get("summary")
            if not d or not s:
                continue
            labels.append(f"{model_name.replace('seed','s')} L{stage}")
            cap_d.append(d["capture_rate"]); cap_s.append(s["capture_rate"])
    if labels:
        x = np.arange(len(labels)); width = .38
        ax.bar(x-width/2, cap_d, width, label="deterministic")
        ax.bar(x+width/2, cap_s, width, label="stochastic")
        ax.set_xticks(x, labels, rotation=35, ha="right"); ax.set_ylim(0,1.03)
        ax.set_ylabel("capture rate"); ax.legend(); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); fig.savefig(plot_dir / "frozen_checkpoint_capture.png", dpi=150); plt.close(fig)

    if selected:
        record, row = selected[1], selected[2]
        trace_path = Path(row["checkpoint"]) / "eval_level_0.json"
        if trace_path.exists():
            packet = read(trace_path)
            dist, speed, closing = [], [], []
            for ep in packet.get("episodes", []):
                for point in ep.get("trace", []):
                    dist.append(point["distance_m"]); speed.append(point["actual_speed_mps"])
                    closing.append(point["radial_closing_mps"])
            if dist:
                bins = np.array([0., .2, .34, .5, .7, 1., 1.5, 2., 3.5])
                ids = np.digitize(dist, bins)
                labels, vmeans, cmeans = [], [], []
                for i in range(1, len(bins)+1):
                    ix = np.flatnonzero(ids == i)
                    if ix.size:
                        lo = bins[i-1] if i-1 < len(bins) else bins[-1]
                        hi = bins[i] if i < len(bins) else float("inf")
                        labels.append(f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}")
                        vmeans.append(float(np.mean(np.asarray(speed)[ix])))
                        cmeans.append(float(np.mean(np.asarray(closing)[ix])))
                fig, ax = plt.subplots(figsize=(8, 4.5)); x=np.arange(len(labels)); w=.38
                ax.bar(x-w/2,vmeans,w,label="actual speed")
                ax.bar(x+w/2,cmeans,w,label="radial closing")
                ax.set_xticks(x, labels, rotation=30); ax.set_xlabel("target distance (m)")
                ax.set_ylabel("m/s"); ax.legend(); ax.grid(axis="y",alpha=.2); fig.tight_layout()
                fig.savefig(plot_dir / "distance_speed_relationship.png", dpi=150); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = [collect_branch(name) for name in BRANCH_NAMES]
    summaries = [branch_summary(record) for record in records if record]
    frozen = load_frozen_summary()
    selected = best_branch_checkpoint(records)
    best_meta = None
    if selected:
        _, record, row = selected
        source = Path(row["checkpoint"])
        target = OUT / "best_model"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        meta_path = target / "metadata.json"
        meta = read(meta_path)
        meta.update(dict(algorithm_version="algorithm_v20", source_algorithm_version="algorithm_v20",
            kind="best_diagnostic_same_start_pure_ppo_branch", diagnostic_only=True,
            branch=record["name"], selected_global_step=int(row["global_step"]),
            selection_metrics=row.get("paired_dev", {}), paired_level0_level1_gate=False,
            final_holdout_used=False, viewer_supported=True))
        write(meta_path, meta)
        best_meta = dict(path=str(target), source_checkpoint=str(source), branch=record["name"],
            global_step=int(row["global_step"]), metrics=row.get("paired_dev", {}),
            model_sha256=sha(target / "model.zip"), vecnormalize_sha256=sha(target / "vecnormalize.pkl"),
            diagnostic_only=True, passed_both_courses=False)
        write(OUT / "BEST_MODEL.json", best_meta)

    # Integrity: verify the immutable hardware lock and every file enumerated in v1.9 lock.
    live_lock_sha = sha(LOCK_PATH)
    historical = read(V19_LOCK)
    lock_meta = read(ROOT / "outputs" / "algorithm_v19" / "EXPERIMENT_LOCK.json")
    mismatches = []
    checked = {}
    for rel, expected in lock_meta.get("hardware_sources", {}).items():
        path = ROOT / Path(rel)
        actual = sha(path) if path.is_file() else None
        checked[rel] = dict(expected=expected, actual=actual, pass_hash=(actual == expected))
        if actual != expected:
            mismatches.append(rel)
    code = {}
    for path in sorted((ROOT / "algorithm_v20").glob("*.py")):
        if path.name == "__pycache__":
            continue
        code[path.relative_to(ROOT).as_posix()] = sha(path)
    integrity = dict(algorithm_version="algorithm_v20", expected_hardware_lock_sha256=LOCK_SHA,
        live_hardware_lock_sha256=live_lock_sha, hardware_lock_pass=(live_lock_sha == LOCK_SHA),
        v19_locked_hardware_source_mismatches=mismatches, hardware_sources=checked,
        v20_code_sha256=code, holdout_used=False)
    write(OUT / "CODE_INTEGRITY.json", integrity)

    # Wilson intervals are included as descriptive uncertainty bounds, not as holdout claims.
    for name, stages in frozen.get("cells", {}).items():
        for stage, modes in stages.items():
            for mode, packet in modes.items():
                s = packet.get("summary", {})
                n = int(packet.get("episodes", 0))
                for metric, count_key in (("capture_rate", "captures"), ("collision_rate", "collisions")):
                    k = int(s.get(count_key, 0))
                    s[metric + "_wilson95"] = wilson(k, n)
    write(OUT / "frozen_evaluation" / "summary.json", frozen)
    write_plots(records, frozen, selected)

    progress = dict(version="algorithm_v20", hardware_lock_sha256=live_lock_sha,
        holdout_used=False, frozen_evaluations=frozen.get("cells", {}), branches={},
        cross_seed_validation="NOT_STARTED; same-start branches are diagnostics, not independent random initializations",
        stages={str(i): dict(name=name, status="NOT_REACHED") for i, name in enumerate([
            "static_near_visible", "static_medium_visible", "static_random_visibility", "dynamic_low_speed",
            "dynamic_full_speed_empty", "dynamic_single_obstacle", "dynamic_multiple_obstacles",
            "dynamic_full_six_obstacles"])})
    for summary in summaries:
        progress["branches"][summary["branch"]] = summary
    if any(s.get("level0_two_adjacent_screens_pass") for s in summaries):
        progress["stages"]["0"]["status"] = "DIAGNOSTIC_BRANCH_PASS_ONLY"
    if any(s.get("both_tasks_stably_passed") for s in summaries):
        progress["stages"]["1"]["status"] = "SCREEN_PASS_PENDING_INDEPENDENT_CONFIRMATION_AND_SEEDS"
    else:
        progress["stages"]["1"]["status"] = "NOT_PASSED"
    write(OUT / "CURRICULUM_PROGRESS.json", progress)

    total_train = sum((r["complete"] or {}).get("actual_branch_steps", 0) for r in records if r)
    training_report = [
        "# v2.0 PPO训练稳定性报告", "",
        f"硬件锁 SHA-256：`{live_lock_sha}`（{'PASS' if live_lock_sha == LOCK_SHA else 'FAIL'}）。最终持出集未使用。",
        "", "## v1.9退化审计", "",
        "Level 1切换后名义80/20为episode-reset概率，而非环境步比例。实际rollout逐worker重算为正式切换后的L1占98.54%，延伸为95.28%；L0仅1.46%与4.72%。v1.9累计课程字段在历史行间共享可变引用，逐检查点不可用。",
        "KL未持续爆升；常数学习率3e-4；原始采样动作被Box裁剪比例由约64.7%升至77.1%。这些证据支持采样偏斜与动作边界饱和是需隔离的因素，但不能单独证明因果。",
        "", "## v2.0分支", "",
        f"已记录分支实际PPO环境交互：{total_train:,}步。所有分支共享v1.9 seed 919201的49,152步模型、Adam与VecNormalize；不是新的随机初始化seed。每4096步保存模型、配对归一化、RNG快照和worker课程审计。MuJoCo物理状态未序列化，续跑从环境reset开始。",
        "", "| 分支 | PPO步数 | 实际课程环境步占比 | Level 0最终筛查 | Level 1最终筛查 |",
        "|---|---:|---|---|---|",
    ]
    for s in summaries:
        mix = ", ".join(f"L{k} {v:.1%}" for k,v in s.get("stage_step_fractions",{}).items()) or "pending"
        l0, l1 = s.get("final_level0", {}), s.get("final_level1", {})
        training_report.append(f"| {s['branch']} | {s['actual_branch_steps']:,} | {mix} | "
            f"{l0.get('capture_rate','NA')} / {l0.get('collision_rate','NA')} | "
            f"{l1.get('capture_rate','NA')} / {l1.get('collision_rate','NA')} |")
    training_report += ["", "筛查每课程16局，指标用于分支诊断，不等同64局晋级确认或跨seed泛化。详细Approx KL、Clip Fraction、Explained Variance、Value Loss、Advantage/Value分布和动作标准差逐检查点保存在`branches/*/training_history.json`。"]
    (OUT / "TRAINING_STABILITY_REPORT.md").write_text("\n".join(training_report) + "\n", encoding="utf-8")

    branch_lines = ["# PPO课程分叉对照", "", "全部分支从同一已通过Level 0的v1.9 checkpoint分叉，初始Actor/Critic、Adam、VecNormalize、奖励和PPO超参数一致。每组新增on-policy PPO rollout，未复用历史rollout。", "",
        "| 分支 | 训练步数 | Level 0环境步 | Level 1环境步 | L0筛查 捕获/碰撞/超时 | L1筛查 捕获/碰撞/超时 | 连续双课程通过 |", "|---|---:|---:|---:|---|---|---|"]
    for s in summaries:
        counts=s.get("stage_step_counts",{}); l0=s.get("final_level0",{}); l1=s.get("final_level1",{})
        branch_lines.append(f"| {s['branch']} | {s['actual_branch_steps']:,} | {counts.get('0',0):,} | {counts.get('1',0):,} | "
            f"{l0.get('captures','NA')}/{l0.get('collisions','NA')}/{l0.get('timeouts','NA')} | "
            f"{l1.get('captures','NA')}/{l1.get('collisions','NA')}/{l1.get('timeouts','NA')} | {s['both_tasks_stably_passed']} |")
    branch_lines += ["", "Screen种子配对，16局/课程/检查点。Level 1最终确认仍需64局独立确认；只有一个起始训练seed的分叉不能证明跨seed稳定性。实际环境步比例优先于课程reset比例。"]
    (OUT / "PPO_BRANCH_COMPARISON.md").write_text("\n".join(branch_lines) + "\n", encoding="utf-8")

    retain = ["# Level 0能力保持", "", "门槛：Level 0捕获率≥90%，碰撞率≤5%。v1.9 Level 1延伸末筛查13/16捕获、3/16接触；本轮冻结复评和每分支每检查点结果均按paired dev seeds保存。", "",
        "## 同起点课程分支结果", "", "| 分支 | 最后Level 0屏测 | 最近两屏均通过 | 实际L0环境步比例 |", "|---|---|---:|---:|"]
    for s in summaries:
        l0=s.get("final_level0",{}); mix=s.get("stage_step_fractions",{}).get("0",0.)
        retain.append(f"| {s['branch']} | {l0.get('captures','NA')}/{l0.get('episodes','NA')} 捕获, "
            f"{l0.get('collisions','NA')}碰撞, {l0.get('timeouts','NA')}超时 | "
            f"{s['level0_two_adjacent_screens_pass']} | {mix:.1%} |")
    retain += ["", "同一训练起点用于分支归因；该结果不是独立初始化seed数。正式保留结论需在至少两个新随机初始化seed上复现。"]
    (OUT / "LEVEL0_RETENTION_REPORT.md").write_text("\n".join(retain) + "\n", encoding="utf-8")

    l1_lines = ["# Level 1验证", "", "Level 1完整开发分布保持0.700–2.150m初始距离、静止目标、无障碍、初始可见。所有最终评估按固定stage原始分布运行，课程训练中更窄的距离分布不用于成绩替代。", "",
        "## 冻结检查点配对评估", "", "| 检查点 | 模式 | n | 捕获 | 碰撞 | 超时 | 捕获率95% Wilson区间 |", "|---|---|---:|---:|---:|---:|---|"]
    for name, stages in frozen.get("cells",{}).items():
        for mode in ("deterministic","stochastic"):
            cell=stages.get("1",{}).get(mode)
            if not cell: continue
            s=cell["summary"]; n=cell["episodes"]
            ci=s.get("capture_rate_wilson95",[None,None])
            ci_text=f"{ci[0]:.1%}–{ci[1]:.1%}" if ci[0] is not None else "NA"
            l1_lines.append(f"| {name} | {mode} | {n} | {s['captures']} | {s['collisions']} | {s['timeouts']} | {ci_text} |")
    l1_lines += ["", "以上为开发诊断集，不是最终持出集。确定性与随机推理分开报告；VecNormalize冻结，reward normalization关闭。"]
    (OUT / "LEVEL1_VALIDATION.md").write_text("\n".join(l1_lines) + "\n", encoding="utf-8")

    integrity_lines=["# Hardware lock and code integrity", "",
        f"Expected final hardware lock SHA-256: `{LOCK_SHA}`",
        f"Live final hardware lock SHA-256: `{live_lock_sha}`",
        f"Lock status: **{'PASS' if live_lock_sha == LOCK_SHA else 'FAIL'}**",
        f"v1.9 locked hardware source mismatches: **{len(mismatches)}**",
        "", "All v1.9 hardware source hashes enumerated in `algorithm_v19/EXPERIMENT_LOCK.json` were checked against the current workspace.",
        "", "## v2.0 source hashes", ""]
    for rel,digest in code.items(): integrity_lines.append(f"- `{rel}` — `{digest}`")
    integrity_lines += ["", "The 40D observation, 2D action, 20Hz control, sensor timing, physical constants, capture rules, collision accounting, and final task distribution were not edited by algorithm_v20.",
        "Final holdout used: **No**."]
    (OUT / "HARDWARE_LOCK_AND_CODE_INTEGRITY.md").write_text("\n".join(integrity_lines)+"\n",encoding="utf-8")

    manifest=dict(version="algorithm_v20",hardware_lock_sha256=live_lock_sha,holdout_used=False,
        source_hashes=code,best_model=best_meta,
        outputs={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob("*") if p.is_file() and p.name!="RESULTS_MANIFEST.json"},
        actual_branch_training_steps=total_train,
        frozen_evaluation_cells={name:{stage:{mode:cell.get("episodes") for mode,cell in modes.items()}
                                     for stage,modes in stages.items()} for name,stages in frozen.get("cells",{}).items()})
    write(OUT / "RESULTS_MANIFEST.json", manifest)
    print(json.dumps(dict(actual_branch_training_steps=total_train,
        branch_status={s["branch"]:dict(steps=s["actual_branch_steps"],L0=s["final_level0"].get("capture_rate"),
             L1=s["final_level1"].get("capture_rate"),both=s["both_tasks_stably_passed"]) for s in summaries},
        best_model=best_meta,hardware_lock_pass=(live_lock_sha==LOCK_SHA),integrity_mismatches=mismatches),
        indent=2,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
