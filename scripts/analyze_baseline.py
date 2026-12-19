from __future__ import annotations

import json
import statistics as stats
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "baseline" / "L6_static_target_step794624_confirmation_L6_n128.json"
OUT = ROOT / "outputs" / "algorithm_l6_optimization"


def mean(rows, key):
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(stats.mean(values), 4) if values else None


def main():
    data = json.loads(INPUT.read_text(encoding="utf-8"))
    episodes = data["episodes_data"]
    fail = [e for e in episodes if e["outcome"] != "capture"]
    collisions = [e for e in episodes if e["outcome"] == "red_collision"]
    timeouts = [e for e in episodes if e["outcome"] == "timeout"]
    contacts = Counter(c for e in collisions for c in e.get("red_contact_types", []))
    metric_keys = ("min_distance_m", "mean_actual_speed_mps", "mean_radial_closing_mps",
                   "fusion_valid_fraction", "camera_valid_fraction", "action_clip_fraction",
                   "stopped_fraction", "raw_return")
    by_outcome = {}
    for label, rows in (("capture", [e for e in episodes if e["outcome"] == "capture"]),
                        ("red_collision", collisions), ("timeout", timeouts)):
        by_outcome[label] = {k: mean(rows, k) for k in metric_keys}
    trace_rows = [r for e in episodes for r in e.get("trace", [])]
    reward_means = {}
    for outcome in ("capture", "red_collision", "timeout"):
        rows = [r for e in episodes if e["outcome"] == outcome for r in e.get("trace", [])]
        keys = sorted({k for r in rows for k in r.get("reward_terms", {})})
        reward_means[outcome] = {k: round(stats.mean(float(r.get("reward_terms", {}).get(k, 0.0))
                                                        for r in rows), 5) for k in keys}
    last_second = []
    for e in collisions:
        tr = e.get("trace", [])
        if not tr:
            continue
        end = float(tr[-1]["time_s"])
        window = [r for r in tr if end - 1.0 <= float(r["time_s"]) <= end]
        if window:
            last_second.append({"seed": int(e["seed"]), "contact_types": e.get("red_contact_types", []),
                "nearest_lidar_sector_m": mean(window, "nearest_lidar_sector_m"),
                "actual_speed_mps": mean(window, "actual_speed_mps"),
                "radial_closing_mps": mean(window, "radial_closing_mps"),
                "camera_valid_fraction": round(sum(bool(r.get("camera_valid")) for r in window)/len(window), 4),
                "fusion_valid_fraction": round(sum(bool(r.get("fusion_valid")) for r in window)/len(window), 4),
                "action_clipped_fraction": round(sum(bool(r.get("wheel_speed_limited")) for r in window)/len(window), 4),
                "ticks": len(window)})
    summary = data["summary"]
    diagnosis = {
        "source": str(INPUT), "candidate_model_sha256": data["candidate_model_sha256"],
        "candidate_vecnormalize_sha256": data["candidate_vecnormalize_sha256"],
        "hardware_lock_sha256": data["hardware_lock_sha256"],
        "static_target": data["task_integrity"].get("stationary_target_policy"),
        "obstacle_shape_policy_sha256": data["task_integrity"].get("obstacle_shape_policy_sha256"),
        "episodes": len(episodes), "outcomes": summary["outcomes"],
        "obstacle_collisions": summary["obstacle_metrics_v1"]["obstacle_collisions"],
        "boundary_collisions": summary["obstacle_metrics_v1"]["boundary_collisions"],
        "target_contacts": summary["obstacle_metrics_v1"]["target_contacts"],
        "active_avoidance": summary["obstacle_metrics_v1"]["active_avoidance"],
        "reacquisition": summary["obstacle_metrics_v1"]["reacquisition"],
        "by_outcome_episode_means": by_outcome,
        "reward_component_mean_per_control_step": reward_means,
        "collision_final_second": last_second,
        "all_trace_rows": len(trace_rows), "final_holdout_used": False,
    }
    (OUT / "diagnostics").mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostics" / "baseline_diagnosis.json").write_text(
        json.dumps(diagnosis, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# L6 静态目标基线根因诊断",
        "",
        f"源评估：`{INPUT}`。原项目只读；未调用最终持出集。",
        f"模型SHA-256：`{data['candidate_model_sha256']}`；VecNormalize SHA-256：`{data['candidate_vecnormalize_sha256']}`。",
        f"硬件锁：`{data['hardware_lock_sha256']}`。场景：3个锁定方形障碍；目标静止；128局。",
        "",
        "## 结果与可证实的失败类型",
        "",
        f"捕获 {summary['captures']}/128；碰撞 {summary['collisions']}/128；超时 {summary['timeouts']}/128。正式L6门槛103捕获、最多25碰撞：碰撞项通过，捕获项差3局。",
        f"碰撞分解：障碍物 {summary['obstacle_metrics_v1']['obstacle_collisions']}，边界 {summary['obstacle_metrics_v1']['boundary_collisions']}，目标接触 {summary['obstacle_metrics_v1']['target_contacts']}。",
        f"需绕行事件42次、成功12次（28.6%）；遮挡/失联后的重获9/21（42.9%）。这些指标支持优先改善主动避障和重获，但不证明唯一因果根因。",
        "",
        "## 传感器、控制与失败回合证据",
        "",
        f"整体相机有效率 {summary['camera_valid_fraction']:.1%}，融合有效率 {summary['fusion_valid_fraction']:.1%}；Actor动作环境裁剪率 {summary['action_clip_fraction']:.1%}（两维分别见原始JSON）；停止步占比 {summary['stopped_fraction']:.1%}，不支持把失败主要归结为长期停车。",
        f"14个非捕获回合均值：相机有效率 {by_outcome['red_collision']['camera_valid_fraction'] if collisions else None}（碰撞）及 {by_outcome['timeout']['camera_valid_fraction'] if timeouts else None}（超时）；融合有效率分别 {by_outcome['red_collision']['fusion_valid_fraction']} 与 {by_outcome['timeout']['fusion_valid_fraction']}。失败里既有观测长时间缺失，也有观测较好仍碰撞的个案。",
        f"碰撞终止前1秒分回合窗口已记录 {len(last_second)} 条；窗口内最近激光距离、实际速度、闭合速度、融合/视觉有效率及限速标记写入JSON，避免把全回合均值当作碰撞因果证据。",
        "",
        "## Reward审计与候选依据",
        "",
        "环境原奖励量纲为：距离进展 `5.0 × 每控制步距离减少量(m)`；成功捕获 `+18`；红车碰撞 `-12`；目标接触 `-14`；越界/非法 `-12`；每步时间 `-0.012`；动作平滑 `-0.025 × 归一化动作变化`。本批失败轨迹仍包含正负progress和time成本；仅凭个别正progress步不能推断回合总回报诱导碰撞。",
        "A只增加基于当前真实激光扫描的净空势函数差值，扣除已锁定红车外形半径；新奖励为势函数变化，无持续停车奖励，不改变Actor观测/动作。",
        "B只增加新鲜相机+融合观测支持的相对距离势函数及有上限的真实重获事件奖励；不读取蓝车全局状态、不延长有效位、不改传感器或任务。",
        f"奖励分量按结果类别的逐控制步均值详见 `{OUT / 'diagnostics' / 'baseline_diagnosis.json'}`。",
        "",
        "## 结论边界",
        "",
        "现有证据最明确的是障碍碰撞占绝大多数、绕行/重获专项指标偏低、超时常伴低观测有效率，以及动作裁剪频繁。缺少逐步反事实和候选配对结果前，不将其宣称为唯一根因。A/B均从step794624的完整PPO/Optimizer/VecNormalize/RNG副本独立分叉；开发比较使用同一64个seed，单支预算最多32768步。",
    ]
    (OUT / "diagnostics" / "ROOT_CAUSE_DIAGNOSIS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"episodes": len(episodes), "outcomes": summary["outcomes"],
                      "obstacle_collisions": summary["obstacle_metrics_v1"]["obstacle_collisions"],
                      "timeout": summary["timeouts"], "output": str(OUT / "diagnostics")}, indent=2))


if __name__ == "__main__":
    main()
