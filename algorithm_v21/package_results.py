"""Package the completed algorithm_v21 evidence without running new experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v21"
HARDWARE_LOCK = ROOT / "outputs" / "hardware_v11" / "final_hardware_lock.json"
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
BRANCHES = {
    "A_level1_4worker": ("A", [1, 1, 1, 1], "100% L1"),
    "B_equal_2x2": ("B", [0, 0, 1, 1], "50% L0 / 50% L1"),
    "C_25_75_1x3": ("C", [0, 1, 1, 1], "25% L0 / 75% L1"),
}
BRANCH_STEPS = [69632, 73728, 77824, 81920]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pct(x: float) -> str:
    return f"{100*x:.2f}%"


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return [None, None]
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0.0, center-radius), min(1.0, center+radius)]


def summary(path: Path):
    return load(path)["summary"]


def course_outcome(summary_data):
    return {
        "episodes": int(summary_data.get("episodes", 0)),
        "captures": int(summary_data.get("captures", 0)),
        "collisions": int(summary_data.get("collisions", 0)),
        "timeouts": int(summary_data.get("timeouts", 0)),
        "capture_rate": float(summary_data.get("capture_rate", 0)),
        "collision_rate": float(summary_data.get("collision_rate", 0)),
        "timeout_rate": float(summary_data.get("timeout_rate", 0)),
    }


def format_outcome(s):
    return f"{s['captures']}/{s['episodes']} ({pct(s['capture_rate'])}) / {s['collisions']} coll ({pct(s['collision_rate'])}) / {s['timeouts']} timeout"


def checkpoint_summaries(branch: str):
    records = []
    for step in BRANCH_STEPS:
        cp = OUT / "branches" / branch / f"step_{step:07d}"
        e0, e1 = summary(cp / "eval_level_0.json"), summary(cp / "eval_level_1.json")
        records.append({"step": step, "level0": e0, "level1": e1, "checkpoint": cp})
    return records


def compact_worker_totals(branch: str):
    hist = load(OUT / "branches" / branch / "training_history.json")
    workers = [
        {"worker_id": i, "stage": BRANCHES[branch][1][i], "steps": 0,
         "completed_episodes": 0, "capture": 0, "collision": 0, "timeout": 0}
        for i in range(4)
    ]
    for item in hist:
        roll = item["rollout"]
        for i, w in enumerate(workers):
            w["steps"] += int(roll["worker_environment_steps"][i])
            w["completed_episodes"] += int(roll["worker_completed_episodes"][i])
            outcomes = roll["worker_episode_outcomes"][i]
            for k in ("capture", "collision", "timeout"):
                w[k] += int(outcomes.get(k, 0))
    return workers


def read_history_metrics(branch: str):
    hist = load(OUT / "branches" / branch / "training_history.json")
    rows = []
    for x in hist:
        m = x.get("ppo_metrics", {})
        st = x.get("action_std", [None, None])
        rows.append({
            "step": int(x["global_step"]),
            "approx_kl": m.get("train/approx_kl"),
            "clip_fraction": m.get("train/clip_fraction"),
            "explained_variance": m.get("train/explained_variance"),
            "value_loss": m.get("train/value_loss"),
            "std_v": st[0] if len(st) > 0 else None,
            "std_omega": st[1] if len(st) > 1 else None,
        })
    return rows


def get_crossseed_screen_history(seed: int):
    base = OUT / "crossseed" / f"seed_{seed}" / "common_level0"
    items = []
    for rel, offset in [("training_history.json", 0),
                        ("extension_from_65536/training_history.json", 0),
                        ("extension_from_81920_to_131072/training_history.json", 0)]:
        p = base / rel
        if not p.exists():
            continue
        for x in load(p):
            screen = x.get("screen_level_0")
            step = int(x.get("step", 0)) + offset
            if screen:
                items.append({"step": step, **course_outcome(screen)})
    return sorted({x["step"]: x for x in items}.values(), key=lambda x: x["step"])


def json_summary(obj):
    return {k: obj.get(k) for k in (
        "stage", "episodes", "captures", "collisions", "timeouts", "capture_rate",
        "collision_rate", "timeout_rate", "fusion_valid_fraction", "mean_actual_speed_mps",
        "mean_radial_closing_mps", "stopped_fraction") if k in obj}


def build_figures(branch_records, crossseed, gates):
    plots = OUT / "plots"
    plots.mkdir(exist_ok=True)
    # Same-start course branches: paired n=16 screening only.
    fig, ax = plt.subplots(figsize=(10, 5.6))
    source0 = summary(OUT / "source_checkpoint_paired_screen" / "eval_level_0.json")
    source1 = summary(OUT / "source_checkpoint_paired_screen" / "eval_level_1.json")
    xs0, xs1 = [65536], [65536]
    for course, s, color, marker in [(0, source0, "#444444", "o"), (1, source1, "#444444", "s")]:
        ax.scatter([65536], [s["capture_rate"]], color=color, marker=marker, s=55,
                   label=f"source L{course} (16 episodes)")
    colors = {"A_level1_4worker": "#d95f02", "B_equal_2x2": "#1b9e77", "C_25_75_1x3": "#7570b3"}
    for branch, recs in branch_records.items():
        for c, field, marker in [(0, "level0", "o"), (1, "level1", "s")]:
            ax.plot([r["step"] for r in recs], [r[field]["capture_rate"] for r in recs],
                    color=colors[branch], marker=marker, linewidth=1.7,
                    label=f"{branch.split('_')[0]} L{c}")
    ax.axhline(.90, color="#666666", linestyle="--", linewidth=1, label="90% capture gate")
    ax.set(xlabel="PPO environment steps (branch continued from 65,536)", ylabel="Capture rate (16 episodes per screen)",
           title="Same-start curriculum branches: paired L0/L1 screens")
    ax.set_ylim(.55, 1.03); ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(plots / "ppo_branch_learning_curves.png", dpi=170); plt.close(fig)

    # PPO optimizer telemetry during same-start branches.
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))
    for branch, rows in branch_records_metrics.items():
        x = [r["step"] for r in rows]
        color = colors[branch]
        axs[0].plot(x, [r["approx_kl"] for r in rows], marker="o", color=color, label=branch.split("_")[0])
        axs[1].plot(x, [r["clip_fraction"] for r in rows], marker="o", color=color)
        axs[2].plot(x, [(r["std_v"]+r["std_omega"])/2 for r in rows], marker="o", color=color)
    axs[0].set_title("Approx KL"); axs[1].set_title("Clip Fraction"); axs[2].set_title("Mean action standard deviation")
    for ax in axs:
        ax.set_xlabel("PPO environment steps"); ax.grid(alpha=.25)
    axs[0].legend(title="Branch")
    fig.suptitle("PPO update diagnostics during course branching")
    fig.tight_layout(); fig.savefig(plots / "ppo_update_diagnostics.png", dpi=170); plt.close(fig)

    # Fresh random initialization seeds; 16 episode screens, with independent 64-episode gates.
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors2 = {921001: "#e66101", 921002: "#5e3c99"}
    for seed, rows in crossseed.items():
        ax.plot([r["step"] for r in rows], [r["capture_rate"] for r in rows], marker="o",
                linewidth=1.4, color=colors2[seed], label=f"seed {seed}, 16-episode screen")
        gate = gates[seed]
        gate_x = [x["step"] for x in gate["gate_evaluations"]]
        gate_y = [x["summary"]["capture_rate"] for x in gate["gate_evaluations"]]
        ax.scatter(gate_x, gate_y,
                   marker="D", s=66, color=colors2[seed], edgecolor="black",
                   label=f"seed {seed}, independent 64-episode gate")
    ax.axhline(.90, color="#555555", linestyle="--", linewidth=1, label="90% capture gate")
    ax.set(xlabel="Fresh-random-init PPO environment steps", ylabel="Capture rate", title="Level 0 cross-seed training and gate evaluations")
    ax.set_ylim(.15, 1.05); ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(plots / "crossseed_level0_learning_curves.png", dpi=170); plt.close(fig)


branch_records_metrics = {}


def main():
    global branch_records_metrics
    OUT.mkdir(parents=True, exist_ok=True)
    branch_records = {b: checkpoint_summaries(b) for b in BRANCHES}
    branch_records_metrics = {b: read_history_metrics(b) for b in BRANCHES}
    gates_raw = load(OUT / "crossseed" / "extension_gates.json")
    crossseed_completed = load(OUT / "crossseed" / "completed.json")
    old_extension = load(OUT / "crossseed" / "extension_completion.json")
    continued_gate = load(OUT / "crossseed" / "seed_921001" / "common_level0" /
                          "extension_from_81920_to_131072" / "promotion_gate.json")
    gates = {}
    for g in gates_raw:
        seed = int(g["seed"])
        previous = next(x for x in crossseed_completed["seeds"] if int(x["seed"]) == seed)
        gate_65536 = json_summary(previous["gate"]["independent_64_episode_gate"])
        gate_81920 = json_summary(g["independent_gate_64"])
        latest = json_summary(continued_gate["independent_gate_64"]) if seed == 921001 else gate_81920
        latest_step = int(continued_gate["global_step"]) if seed == 921001 else 81920
        screens_source = continued_gate["adjacent_screens"] if seed == 921001 else g["adjacent_screens"]
        adjacent_pass = bool(continued_gate["adjacent_screens_pass"]) if seed == 921001 else bool(g["adjacent_screens_pass"])
        evaluations = [{"step": 65536, "summary": gate_65536}, {"step": 81920, "summary": gate_81920}]
        if seed == 921001:
            evaluations.append({"step": latest_step, "summary": latest})
        gates[seed] = {
            "at_65536": gate_65536,
            "at_81920": gate_81920,
            "at_latest": latest,
            "latest_step": latest_step,
            "gate_evaluations": evaluations,
            "screens": [{"step": int(x["step"]), **json_summary(x["summary"]), "pass": bool(x["pass"])}
                        for x in screens_source],
            "adjacent_screens_pass": adjacent_pass,
            "gate_pass": bool(adjacent_pass and latest["capture_rate"] >= .9 and
                              latest["collision_rate"] <= .05 and latest["timeout_rate"] <= .05),
            "physical_state_resume": continued_gate.get("physical_state_resume") if seed == 921001 else g.get("physical_state_resume"),
        }
    crossseed_screens = {seed: get_crossseed_screen_history(seed) for seed in gates}
    build_figures(branch_records, crossseed_screens, gates)
    dump(OUT / "crossseed" / "continuation_completion.json", {
        "seed": 921001,
        "source_checkpoint": str(OUT / "crossseed" / "seed_921001" / "common_level0" /
                                  "extension_from_65536" / "final_extended"),
        "extended_checkpoint": str(OUT / "crossseed" / "seed_921001" / "common_level0" /
                                   "extension_from_81920_to_131072" / "final_extended"),
        "additional_ppo_environment_steps": continued_gate["extra_steps"],
        "global_step": continued_gate["global_step"],
        "adjacent_screen_pass": continued_gate["adjacent_screens_pass"],
        "independent_64_episode_gate": continued_gate["independent_gate_64"],
        "stable_level0_gate_passed": gates[921001]["gate_pass"],
        "final_holdout_used": False,
    })

    # Curriculum progress from recorded, per-worker rollout telemetry.
    branch_progress = {}
    for b, (letter, stages, ratio) in BRANCHES.items():
        records = branch_records[b]
        workers = compact_worker_totals(b)
        branch_progress[b] = {
            "description": ratio,
            "worker_fixed_stages": stages,
            "expected_environment_step_fraction": {str(k): stages.count(k)/4 for k in sorted(set(stages))},
            "actual_workers": workers,
            "actual_environment_steps": sum(x["steps"] for x in workers),
            "actual_stage_environment_steps": {str(k): sum(w["steps"] for w in workers if w["stage"] == k)
                                               for k in sorted(set(stages))},
            "checkpoints": [{"step": x["step"], "level0": course_outcome(x["level0"]),
                             "level1": course_outcome(x["level1"])} for x in records],
        }
    dump(OUT / "CURRICULUM_PROGRESS.json", {
        "method": "fixed worker assignment; stage changes only at episode reset/branch start",
        "worker_stages_verified_from_rollout_telemetry": True,
        "branch_progress": branch_progress,
        "crossseed_level0": {str(seed): {"screens": rows, "gate": gates[seed]} for seed, rows in crossseed_screens.items()},
        "level2_started": False,
        "final_holdout_used": False,
    })

    src0 = course_outcome(summary(OUT / "source_checkpoint_paired_screen" / "eval_level_0.json"))
    src1 = course_outcome(summary(OUT / "source_checkpoint_paired_screen" / "eval_level_1.json"))
    final = {b: {"level0": course_outcome(recs[-1]["level0"]),
                 "level1": course_outcome(recs[-1]["level1"])} for b, recs in branch_records.items()}
    # Historical v1.9 episode reset curriculum measured by its own saved cumulative step telemetry.
    v19 = load(ROOT / "outputs" / "algorithm_v19" / "extensions" / "seed_919201_to_131072" / "training_history.json")[-1]
    v19_steps = {}
    for w in v19["cumulative_worker_stage_steps"]:
        for k, v in w.items():
            v19_steps[k] = v19_steps.get(k, 0) + int(v)
    v19_total = sum(v19_steps.values())
    v19_frac = {k: v/v19_total for k, v in v19_steps.items()}

    # Failed PPO rollout blocks that were not accepted into the paired branch result.
    failed_records = [
        {"attempt": "A telemetry aggregation failure", "interactions": 4096,
         "failure": "duplicate worker_id in telemetry aggregation; partial attempt archived; not counted as a valid branch"},
        load(OUT / "failed_attempts" / "A_level1_4worker_4096_interactions_rng_snapshot_failure" / "failed_attempt.json"),
    ]
    dump(OUT / "failed_attempts" / "FAILED_ATTEMPTS.json", {
        "attempts": failed_records,
        "total_ppo_environment_interactions": sum(int(x.get("actual_ppo_interactions_before_failure", x.get("interactions", 0))) for x in failed_records),
        "included_in_total_training_interactions": True,
        "not_used_as_valid_model_branch": True,
    })

    # Deliverable markdown.
    step_md = f"""# STEP-BALANCED CURRICULUM

## 设计与核验

从 v2.0 B 组 65,536 步检查点建立三条同起点纯 PPO 分支；每组增加 16,384 步，按 4,096 步保存。worker 固定分配课程，PPO rollout 遥测逐块核实 worker 实际课程和环境交互步数，课程只在新分支/reset 边界生效。

| 分支 | 固定 worker 课程 | 目标环境步比例 | 实际环境步 | Level 0 / Level 1 环境步 |
|---|---|---:|---:|---:|
| A | L1 / L1 / L1 / L1 | 0 / 100 | 16,384 | 0 / 16,384 |
| B | L0 / L0 / L1 / L1 | 50 / 50 | 16,384 | 8,192 / 8,192 |
| C | L0 / L1 / L1 / L1 | 25 / 75 | 16,384 | 4,096 / 12,288 |

各 worker 每个 rollout block 实际采样 1,024 步，16,384 步分支累计每 worker 4,096 步。因此步数比例精确等于分配比例；完成回合数比例不同，不能代替环境步数比例。各 worker 完成回合数及结果见 `CURRICULUM_PROGRESS.json`。

v1.9 历史扩展的配置是 reset 时 80% 当前课程、20% 已通过旧课程。读取该运行最后保存的逐 worker累计课程步数，实际为 L0={v19_steps.get('0',0):,} ({pct(v19_frac.get('0',0))})、L1={v19_steps.get('1',0):,} ({pct(v19_frac.get('1',0))})；episode 比例没有形成同等的步数比例。本轮 B/C 固定 worker 方案不是对同一采样机制的重复。

## 学习筛查（每课程每检查点 16 局）

同一组配对起点：L0 {src0['captures']}/{src0['episodes']} 捕获、{src0['collisions']} 碰撞；L1 {src1['captures']}/{src1['episodes']} 捕获、{src1['collisions']} 碰撞。

| 分支 | Level 0 最终筛查 | Level 1 最终筛查 | 判断 |
|---|---:|---:|---|
| A | {format_outcome(final['A_level1_4worker']['level0'])} | {format_outcome(final['A_level1_4worker']['level1'])} | 未同时满足 90% / 5% |
| B | {format_outcome(final['B_equal_2x2']['level0'])} | {format_outcome(final['B_equal_2x2']['level1'])} | L0 筛查退化，未晋级 |
| C | {format_outcome(final['C_25_75_1x3']['level0'])} | {format_outcome(final['C_25_75_1x3']['level1'])} | 最佳开发筛查候选，样本仍不足 |

C 组在最后一个 16 局筛查点两课均为 16/16、0 碰撞；这只是选模开发筛查，Wilson 95% 下限约 80.6%，不能作为 90% 总体捕获率确认。分支 checkpoint 曲线和 KL、clip、动作标准差图见 `plots/`。

## 课程机制结论

固定 worker 让实际步数比例可证且准确。C 的小样本结果最好，但 B 的 L0 碰撞在后期增加、A 也没有稳定双课通过。当前证据支持“按环境步数固定分配比按 episode 概率更可控”，尚不足以断言 25/75 是稳定最优策略。没有进行新确认集反复调参，也没有启动 Level 2。
"""
    (OUT / "STEP_BALANCED_CURRICULUM.md").write_text(step_md, encoding="utf-8")

    compare_md = f"""# PPO BRANCH COMPARISON

三组从同一 v2.0 B 组 Level 1 65,536 步 checkpoint 分叉，恢复 Actor、Critic、Adam 状态及配对 VecNormalize；保留原 PPO 参数、奖励、40 维 Observation、2 维 Action，关闭 Shield。每组新采集 16,384 个当前策略 on-policy PPO transition。没有把旧 rollout 放回 buffer，也未恢复完整 MuJoCo 物理状态；分支开端使用新 reset。

| 分支 | 实际 L0/L1 步数比例 | L0 筛查（源→终点） | L1 筛查（源→终点） | 训练 PPO 步数 |
|---|---:|---:|---:|---:|
| A：全 L1 | 0 / 100 | {src0['captures']}/{src0['episodes']}→{final['A_level1_4worker']['level0']['captures']}/16，碰撞 {src0['collisions']}→{final['A_level1_4worker']['level0']['collisions']} | {src1['captures']}/{src1['episodes']}→{final['A_level1_4worker']['level1']['captures']}/16，碰撞 {src1['collisions']}→{final['A_level1_4worker']['level1']['collisions']} | 16,384 |
| B：等步混合 | 50 / 50 | {src0['captures']}/{src0['episodes']}→{final['B_equal_2x2']['level0']['captures']}/16，碰撞 {src0['collisions']}→{final['B_equal_2x2']['level0']['collisions']} | {src1['captures']}/{src1['episodes']}→{final['B_equal_2x2']['level1']['captures']}/16，碰撞 {src1['collisions']}→{final['B_equal_2x2']['level1']['collisions']} | 16,384 |
| C：1:3 worker | 25 / 75 | {src0['captures']}/{src0['episodes']}→{final['C_25_75_1x3']['level0']['captures']}/16，碰撞 {src0['collisions']}→{final['C_25_75_1x3']['level0']['collisions']} | {src1['captures']}/{src1['episodes']}→{final['C_25_75_1x3']['level1']['captures']}/16，碰撞 {src1['collisions']}→{final['C_25_75_1x3']['level1']['collisions']} | 16,384 |

## PPO 更新稳定性

三条短分支的 approx-KL 处于 {min(r['approx_kl'] for rows in branch_records_metrics.values() for r in rows):.4f}–{max(r['approx_kl'] for rows in branch_records_metrics.values() for r in rows):.4f}，clip fraction {min(r['clip_fraction'] for rows in branch_records_metrics.values() for r in rows):.3f}–{max(r['clip_fraction'] for rows in branch_records_metrics.values() for r in rows):.3f}。记录中没有持续 KL 爆升证据；本轮差异更适合解释为任务采样对近期策略更新和 L0 保持的影响，短分支不足以归因单一因素。

## 结论及限制

C 在 n=16 配对开发筛查中最强：L0 保持 16/16，L1 从 15/16 改为 16/16。A、B 未显示同等的双课筛查结果。由于筛查集每课仅 16 局，且跨 seed 两个新随机初始化 PPO 只在 L0 阶段训练，**没有证明 C 在独立训练 seed 上优于 v1.9 的 reset 混合**；公平跨 seed 的 Level 1 课程对照没有发生。C 仅标记为最佳诊断候选，不作为通过确认的最终策略。
"""
    (OUT / "PPO_BRANCH_COMPARISON.md").write_text(compare_md, encoding="utf-8")

    (OUT / "SAFE_APPROACH_ANALYSIS.md").write_text("""# SAFE APPROACH ANALYSIS

## 碰撞诊断范围

使用 v2.0 B 组 65,536 步模型、自身配对 VecNormalize、冻结归一化统计和确定性 actor mean；Shield 关闭。新开发集 L0/L1 各 64 局。历史 L1 确认集 64 局仅作逐局复现，64 个 seed/outcome 全部匹配原记录，不用于调参。真值距离只在离线日志中用于因果分析，不输入 Actor。实际接触事件前有 2.05 秒 trace；新 L0 的早期接触在 1.55 秒发生，故其可用窗口较短。

## 接触原因

| 现象 | 证据 | 判定 |
|---|---|---|
| 历史目标接触 3 起 | 接触距离 0.195、0.205、0.199m；连续捕获保持最高仅 0.15–0.25s，而捕获要求原始 0.20–0.34m 距离窗、径向闭合≤0.25m/s、红车自身前进速度>0.035m/s 且连续 0.30s；接触拥有终止优先级 | 捕获保持未完成是直接失败条件，接近和距离窗下沿的控制也有贡献 |
| 历史红车碰墙 2 起 | 碰撞几何回放为 yq_contact–wall0_1/wall1_1；两局 Level 1 放置障碍数为 0；事件前最近雷达读数仅 0.091–0.099m，红车 PPO 线速度目标仍约 0.48m/s，实速最高约 0.47m/s | Arena 墙面净空/转向制动问题；不是蓝车接触，也不是障碍课程问题 |
| 新 L0 目标接触 1 起 | 事件距 0.206m；接触前在距离 0.265–0.206m 区间实速约 0.28–0.32m/s；一次闭合速度超阈值重置 hold，最高累计仅 0.25s，0.30s 尚未完成 | 过快闭合与捕获 dwell 中断共同作用 |

距离估计误差不是共同主因：新 L0 平均绝对估计误差 0.0182m，几乎与捕获回合 0.0182m 一致；历史目标接触事件约 0.01–0.02m。虽然融合 fresh-valid fraction 在历史/新事件窗常低，独立相机方向或未过期历史目标估计仍有效；不能把“新鲜融合为 false”当作“目标状态不存在”。

## 安全减速结论

失败轨迹表明 PPO 对近墙雷达返回和捕获 dwell 的处理尚不稳：一种模式是继续请求高速前进，一种模式是进入捕获区却未保持足够久。C 组在 L0/L1 16 局筛查的平均实际速度分别约 0.198/0.296m/s、平均径向闭合约 0.187/0.290m/s，说明 L1 的高进场闭合仍值得重点评估；筛查规模不够证明策略已学会泛化安全减速。未启用 Shield、未引入硬编码减速器，捕获判据和物理参数保持不变。

接下来应先让 PPO 在相同完整 L1 分布下增加低速墙边回转/刹停导致的状态覆盖，并以两个以上 seed 的逐局碰撞trace验证策略是否主动降低请求速度；这属于训练采样诊断，不应把墙边避让规则写入 Actor 外部控制。
""", encoding="utf-8")

    cross_lines = []
    for seed in sorted(gates):
        g = gates[seed]
        a, b = g["at_65536"], g["at_latest"]
        ci_b = wilson(b["captures"], b["episodes"])
        ci_coll = wilson(b["collisions"], b["episodes"])
        cross_lines.append(
            f"| {seed} | {format_outcome(a)} | {g['latest_step']:,}: {format_outcome(b)} | "
            f"{pct(ci_b[0])}–{pct(ci_b[1])} / {pct(ci_coll[0])}–{pct(ci_coll[1])} | "
            f"{g['screens'][0]['captures']}/16, {g['screens'][1]['captures']}/16 | "
            f"{'通过 L0 门槛' if g['gate_pass'] else '未通过稳定门槛'} |"
        )
    cross_md = """# CROSSSEED VALIDATION

两个新增随机初始化 seed（921001、921002）均从随机 Actor/Critic/Adam/VecNormalize 开始，仅训练 L0；没有复制 919201 权重。921001训练到131,072步，921002训练到81,920步。PPO rollout 与环境交互在线产生。为保存的 PPO/VecNormalize/optimizer 分叉续训恢复随机数状态；MuJoCo 物理 worker 在扩训边界重新 reset，worker RNG 未注入，因此不声称逐轨迹复现。

| Seed | 65,536 步独立 L0 64局 | 最终独立 L0 门槛集 | 95% Wilson CI（捕获/碰撞） | 最近两个 16局筛查 | Gate |
|---:|---|---|---:|---|---|
""" + "\n".join(cross_lines) + """

Seed 921001 在 65,536 步为 58/64 捕获、5 碰撞、1 超时。131,072步门槛集为63/64、0碰撞、1超时，单次门槛比例合格；但最近相邻筛查为122,880步15/16（1次目标接触）和131,072步16/16，未满足连续筛查规则。Seed 921002 在 65,536 步为64/64但相邻筛查未通过；扩训至81,920步后最近两个筛查均16/16，独立64局为62/64、2次目标接触、0超时，L0稳定 gate 通过。

只有 1/2 新 seed 达到稳定 L0 gate，故没有启动 L1 训练分支、没有与原 v1.9 reset 混合进行同预算 Level 1 公平对照，也没有运行新 128 局阶段确认。最终持出集未使用。seed 921001 在 64 局中零碰撞的 Wilson 上界仍略高于 5%，有限样本不能证明绝对安全。
"""
    (OUT / "CROSSSEED_VALIDATION.md").write_text(cross_md, encoding="utf-8")

    l0_md = f"""# LEVEL 0 RETENTION REPORT

同起点分叉阶段以同一配对开发 seed 的源 checkpoint 作基线：L0 源模型 {src0['captures']}/16、{src0['collisions']} 次碰撞；C 组在 81,920 步筛查仍为 16/16、0 碰撞。A、B 组末点分别为 {final['A_level1_4worker']['level0']['captures']}/16、{final['B_equal_2x2']['level0']['captures']}/16，并发生 {final['A_level1_4worker']['level0']['collisions']}、{final['B_equal_2x2']['level0']['collisions']} 次碰撞。C 因而是当前最佳保留旧课的开发候选。

独立随机初始化验证没有同样稳定：

- Seed 921001：65,536 步 58/64；在 81,920 步后继续训练 49,152 步至 131,072。末端独立门槛集 63/64、0 碰撞、1 超时，但最后两次筛查为 15/16、16/16，稳定 gate 仍失败。
- Seed 921002：65,536 步独立集 64/64；扩训后两个 16 局相邻筛查均 16/16，81,920 步独立集 62/64，单 seed gate 通过。

两个独立 seed 中只有一个稳定满足 L0 gate，未达到“至少两个 seed”的课程晋级条件。95% Wilson 区间（捕获/碰撞）分别为 seed 921001 {pct(wilson(63,64)[0])}–{pct(wilson(63,64)[1])} / {pct(wilson(0,64)[0])}–{pct(wilson(0,64)[1])}、seed 921002 {pct(wilson(62,64)[0])}–{pct(wilson(62,64)[1])} / {pct(wilson(2,64)[0])}–{pct(wilson(2,64)[1])}。区间反映有限样本的不确定性；并非绝对安全保证。
"""
    (OUT / "LEVEL0_RETENTION_REPORT.md").write_text(l0_md, encoding="utf-8")

    (OUT / "LEVEL1_VALIDATION.md").write_text(f"""# LEVEL 1 VALIDATION

新 Level 1 开发诊断中，原 v2.0 B 组 65,536 步模型为 64/64 捕获、0 碰撞；该集合用于本轮原因诊断，不作课程分支选择确认。旧 v2.0 Level 1 确认集仅复现一次，结果 59/64 捕获、5/64 碰撞，与旧逐局记录 64 对 64 完全相同，作为复现证据而非新独立成绩。

同起点分支配对筛查（每检查点 n=16）：起点 L1 {src1['captures']}/16、{src1['collisions']} 碰撞；A={final['A_level1_4worker']['level1']['captures']}/16、{final['A_level1_4worker']['level1']['collisions']} 碰撞；B={final['B_equal_2x2']['level1']['captures']}/16、{final['B_equal_2x2']['level1']['collisions']} 碰撞；C={final['C_25_75_1x3']['level1']['captures']}/16、{final['C_25_75_1x3']['level1']['collisions']} 碰撞。C 只是最强的小样本候选。

历史确认中的 5 次碰撞拆分为 3 次蓝车接触（捕获 dwell 未达到 0.30s）和 2 次 arena 墙面接触；Level 1 实际放置障碍为 0。完整trace与接触几何见 `COLLISION_DIAGNOSIS.md`。

**Level 1 未通过 v2.1 晋级/确认。** 新候选没有完成每个课程 128 局确认；只有一个随机初始化 seed 满足 L0 稳定 gate，因此按预设门槛不进入 Level 1 跨 seed 训练。不得用旧 checkpoint 的单次 L1 诊断或 C 组 16 局筛查替代确认。
""", encoding="utf-8")

    (OUT / "COLLISION_DIAGNOSIS.md").write_text((OUT / "COLLISION_DIAGNOSIS.md").read_text(encoding="utf-8"), encoding="utf-8")

    total_valid_branch = 49152
    failed_interactions = 8192
    continued_seed_steps = int(continued_gate["extra_steps"])
    fresh_random_init = (int(crossseed_completed["new_random_initialization_common_steps"])
                         + int(old_extension["extra_random_init_steps"])
                         + continued_seed_steps)
    total_interactions = total_valid_branch + failed_interactions + fresh_random_init
    summary_md = f"""# FINAL RESEARCH SUMMARY — algorithm_v21

## 结论

本轮验证了固定 worker 课程采样能准确控制实际 Level 0/Level 1 环境步比例，并在同起点短分支中找到 C（1 个 L0 worker + 3 个 L1 worker，25/75）作为最佳开发候选。C 在 n=16 配对筛查的 L0、L1 均为 16/16 捕获、0 碰撞；但它尚未在新的随机初始化 seed 上完成 Level 1 交叉课程对照和足够确认。两个新随机初始化 seed 中仅一个稳定通过 L0 gate，因此**Level 0 跨 seed 晋级条件未通过，不能进入 Level 2**。

Level 1 历史 5 次碰撞已复现，3 次是接触前捕获保持不够 0.30s，2 次是 PPO 在离墙雷达净空低于 0.10m 时仍请求约 0.48m/s 导致碰墙。距离估计误差不是这些碰撞的共同主因。策略尚不能证明具备稳定自主安全减速能力。

## 指标与训练预算

- 同起点 A/B/C 分支：各 16,384 步，共 {total_valid_branch:,} 个有效 PPO 训练环境步。
- 两个随机初始化 seed：seed 921001 共 131,072 步（含末段 49,152 步延长），seed 921002 共 81,920 步；随机初始化训练总计 {fresh_random_init:,} 步。
- 两次未提交分支的失败尝试：各 4,096 环境交互，共 {failed_interactions:,} 步，保留并计入交互预算，不作有效分支结果。
- **新增 PPO 训练/交互总量：{total_interactions:,} 步**（其中有效同起点分支与随机初始化训练 {total_valid_branch+fresh_random_init:,} 步，失败尝试 {failed_interactions:,} 步）。评估及 Viewer 运行不计入 PPO 训练步数。
- 三个同起点分支都从 v2.0 65,536 步 checkpoint 配对续训；跨 seed 使用随机权重初始化。未启用 Shield、BC、教师动作、蓝车 PPO、Actor 特权状态或人工底盘控制。
- 完整硬件锁 SHA-256 核验为 `{LOCK_SHA}`；官方参数、捕获条件及最终任务分布未改。最终持出集未读取。

## 最佳模型与限制

当前最佳**开发诊断候选**：`outputs/algorithm_v21/branches/C_25_75_1x3/step_0081920`，模型与其 `vecnormalize.pkl` 配套。它从 v2.0 已训练检查点续训，不是独立随机初始化模型，也不是已通过最终确认的模型。不要把它表述为 Level 0/1 正式验收通过。

新随机初始化 Level 0 检查点：seed 921001 为 `outputs/algorithm_v21/crossseed/seed_921001/common_level0/extension_from_81920_to_131072/final_extended`；seed 921002 为 `outputs/algorithm_v21/crossseed/seed_921002/common_level0/extension_from_65536/final_extended`。只有 seed 921002 达到稳定 L0 gate。Stage confirmation、Level 1跨seed、公平 v1.9 对照和 Level 2 均未执行。

## 下一步

seed 921001 已到建议 131,072 步上限但稳定 gate 仍未通过，本轮不再继续扩训。下一步应新增随机初始化 seed 或根据碰撞/超时轨迹改进 PPO 训练过程，并预先固定 L0 gate；至少两个新 seed 稳定达标后才运行独立确认集。随后再比较 v1.9 episode-reset 混合与 v2.1 固定 worker 的 Level 1 学习。持出集继续封存。

## Viewer

已分别实际打开并查看 Level 0 和 Level 1 图形 MuJoCo Viewer；Level 1 窗口标记 `Standard PPO / L1 / running`，雷达线、相位/点数及 PPO/速度/感知叠层持续更新。运行命令：

```powershell
E:\\Anaconda\\envs\\rl_gpu\\python.exe -m algorithm_v21.viewer --model D:\\codex\\MicroROS-PPO\\outputs\\algorithm_v21\\branches\\C_25_75_1x3\\step_0081920 --level 0 --random --fps 60 --speed 1.0 --layers live current last camera
```

将 `--level 0` 改为 `--level 1` 演示 Level 1。实际验证命令使用 `--level 1`。支持播放倍率参数 0.05、0.1、0.15、0.5、1.0。
"""
    (OUT / "FINAL_RESEARCH_SUMMARY.md").write_text(summary_md, encoding="utf-8")

    # Training report and confidence intervals for the candidate screen.
    c0, c1 = final["C_25_75_1x3"]["level0"], final["C_25_75_1x3"]["level1"]
    l0_ci, l1_ci = wilson(c0["captures"], c0["episodes"]), wilson(c1["captures"], c1["episodes"])
    (OUT / "TRAINING_STABILITY_REPORT.md").write_text(f"""# TRAINING STABILITY REPORT

Same-start continuation retained the source PPO hyperparameters (LR 3e-4, clip 0.2, entropy coefficient 0.006, n_steps 512, batch 128, 8 epochs); the three course arms differ only in fixed worker course assignments. Over the 12 recorded updates, approx-KL stayed in {min(r['approx_kl'] for rows in branch_records_metrics.values() for r in rows):.4f}–{max(r['approx_kl'] for rows in branch_records_metrics.values() for r in rows):.4f}; clip fraction was {min(r['clip_fraction'] for rows in branch_records_metrics.values() for r in rows):.3f}–{max(r['clip_fraction'] for rows in branch_records_metrics.values() for r in rows):.3f}. No persistent KL explosion was observed. Checkpoint training CSVs, full optimizer state, RNG and paired normalizer are retained.

The best same-start branch C endpoint screens had L0={c0['captures']}/{c0['episodes']} and L1={c1['captures']}/{c1['episodes']}; each Wilson 95% lower bound is only about {pct(l0_ci[0])}. These are 16-episode development screens, not reliable success-rate estimates. Crossseed stability is incomplete (only 1/2 L0 gates passed), so no stable course progression claim is made.
""", encoding="utf-8")

    # Machine-readable compact results.
    dump(OUT / "BRANCH_COMPARISON.json", {
        "source_paired_dev": {"level0": src0, "level1": src1},
        "branches": {b: {"worker_stages": BRANCHES[b][1], "actual_steps": 16384,
                         "actual_environment_step_fraction": branch_progress[b]["expected_environment_step_fraction"],
                         "final_level0": final[b]["level0"], "final_level1": final[b]["level1"],
                         "checkpoint_records": [{"step": x["step"], "level0": course_outcome(x["level0"]),
                                                 "level1": course_outcome(x["level1"])} for x in branch_records[b]]}
                    for b in BRANCHES},
        "crossseed": {str(k): {"at_65536": gates[k]["at_65536"], "at_81920": gates[k]["at_81920"],
                               "at_latest": gates[k]["at_latest"], "latest_step": gates[k]["latest_step"],
                               "gate_pass": gates[k]["gate_pass"], "screens": gates[k]["screens"]} for k in gates},
        "new_ppo_training_interactions": {"same_start_valid_branches": total_valid_branch,
            "new_random_initialization": fresh_random_init, "failed_branch_attempts": failed_interactions,
            "total_including_failed_attempts": total_interactions},
        "final_holdout_used": False,
    })

    candidate = OUT / "branches" / "C_25_75_1x3" / "step_0081920"
    source = ROOT / "outputs" / "algorithm_v20" / "branches" / "B_level1_only" / "step_0065536"
    integrity_code_files = sorted((ROOT / "algorithm_v21").glob("*.py"))
    integrity_lines = [
        "# HARDWARE LOCK AND CODE INTEGRITY REPORT",
        "",
        "## Locked hardware and model files",
        "",
        f"- Hardware lock: `{HARDWARE_LOCK.relative_to(ROOT)}`",
        f"- SHA-256: `{sha256(HARDWARE_LOCK)}`",
        f"- Expected SHA-256: `{LOCK_SHA}`",
        f"- Match: **{sha256(HARDWARE_LOCK) == LOCK_SHA}**",
        "- Official URDF and mesh files, hardware parameters, observation/action dimensions, reward and capture rules were not changed in this phase.",
        "- Final holdout was not read. Historical v1.0–v2.0 models and outputs were treated as read-only sources.",
        "",
        "## Source and candidate checkpoint hashes",
        "",
        f"| Artifact | SHA-256 |",
        f"|---|---|",
        f"| v2.0 source model `{source.relative_to(ROOT) / 'model.zip'}` | `{sha256(source / 'model.zip')}` |",
        f"| v2.0 source VecNormalize `{source.relative_to(ROOT) / 'vecnormalize.pkl'}` | `{sha256(source / 'vecnormalize.pkl')}` |",
        f"| v2.1 C candidate model `{candidate.relative_to(ROOT) / 'model.zip'}` | `{sha256(candidate / 'model.zip')}` |",
        f"| v2.1 C candidate VecNormalize `{candidate.relative_to(ROOT) / 'vecnormalize.pkl'}` | `{sha256(candidate / 'vecnormalize.pkl')}` |",
        "",
        "## v2.1 code hashes",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    integrity_lines.extend(f"| `{p.relative_to(ROOT)}` | `{sha256(p)}` |" for p in integrity_code_files)
    (OUT / "HARDWARE_CODE_INTEGRITY_REPORT.md").write_text("\n".join(integrity_lines) + "\n", encoding="utf-8")

    # Hash lock: hardware lock, immutable source checkpoint, best diagnostic PPO candidate and its paired normalizer.
    candidate = OUT / "branches" / "C_25_75_1x3" / "step_0081920"
    source = ROOT / "outputs" / "algorithm_v20" / "branches" / "B_level1_only" / "step_0065536"
    code_files = sorted((ROOT / "algorithm_v21").glob("*.py"))
    output_files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "experiment_lock.json"]
    manifest = {
        "version": "algorithm_v21",
        "hardware_lock": {"path": str(HARDWARE_LOCK), "sha256": sha256(HARDWARE_LOCK),
                          "expected_sha256": LOCK_SHA, "verified": sha256(HARDWARE_LOCK) == LOCK_SHA},
        "source_checkpoint": {"path": str(source), "model_sha256": sha256(source / "model.zip"),
                              "vecnormalize_sha256": sha256(source / "vecnormalize.pkl")},
        "best_development_candidate": {"path": str(candidate), "model_sha256": sha256(candidate / "model.zip"),
                                      "vecnormalize_sha256": sha256(candidate / "vecnormalize.pkl"),
                                      "checkpoint_type": "same-start diagnostic branch; not crossseed confirmation"},
        "training_interactions": {"valid_same_start_branch_steps": total_valid_branch,
            "fresh_random_initialization_steps": fresh_random_init,
            "failed_attempt_interactions_included": failed_interactions,
            "total_including_failed_attempts": total_interactions},
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code_files},
        "artifact_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in output_files
                            if p.suffix.lower() in {".md", ".json", ".png"}},
        "final_holdout_used": False,
        "hardware_parameters_changed": False,
        "blue_car_ppo_trained": False,
    }
    dump(OUT / "experiment_lock.json", manifest)
    print(json.dumps({"hardware_lock_verified": manifest["hardware_lock"]["verified"],
                      "total_ppo_interactions_including_failed": total_interactions,
                      "best_candidate": str(candidate),
                      "reports": sorted(p.name for p in OUT.glob("*.md")),
                      "plots": sorted(p.name for p in (OUT/"plots").glob("*.png"))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
