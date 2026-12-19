"""Build reward, ablation, and learning reports from measured v1.6 results."""
import json
import gzip
import pickle
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v14.train import PARAMS
from algorithm_v16.env import CaptureAwareEnv, OUT
from algorithm_v16.train import ARMS, DEV_SEEDS, TRAIN_SEEDS, TOTAL_STEPS
from envs.config import load_config


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(name, contents):
    (OUT / name).write_text(contents.strip() + "\n", encoding="utf-8")


def reward_audit():
    probe = read(OUT / "reward_trajectories.json")
    cfg = load_config()
    gamma = PARAMS["gamma"]
    lo, hi = .20, cfg["capture_center_m"]
    original = {r["name"]: r for r in probe["trajectories"] if r["reward_arm"] == "original"}
    rows = ["# 原始 Reward 数学审计", "",
        f"当前有效锁定为硬件哈希 {freeze()}。任务配置中捕获上界为 {hi:.2f} m。"
        f"捕获下界 {lo:.2f} m 来自捕获判定代码的显式常量，配置文件没有独立字段。"
        "两项均只读审计，没有改动任务判据。", "",
        "## 每控制步完整表达式", "",
        "- 进展 5.0 × (||b[t+1] − r[t]|| − ||b[t+1] − r[t+1]||)，单位为米乘系数。"
        "这是红车前后位置相对本步末蓝车的位置变化。蓝车移动会改变两项距离的共同参考点。", "",
        "- 捕获 +18 × 指示函数，仅成功终止拍给一次奖励。", "",
        "- 障碍碰撞 −12 × 指示函数。", "",
        "- 红蓝车接触 −14 × 指示函数，并按环境优先级先于捕获结束。", "",
        "- 越界或无效物理状态 −12 × 指示函数。", "",
        "- 存活时间 −0.012 每个 50 ms 控制步。整个 24 s 回合最多 480 步，未折扣累计为 −5.76。", "",
        "- 平滑项 −0.025 × ||(u[t]−u[t−1]) / [0.48 m/s, 3 rad/s]||₂。"
        "输入为电机接口速度指令的相邻拍差，归一化后无量纲。", "",
        "当前观测器返回的其他 Reward 项逐步数值为 0。终止只发生一个原因，"
        "碰撞、目标接触和非法状态不会同时叠加终止罚分。", "",
        "## 原始轨迹累计量", "",
        f"下表来自固定动作物理回放。折扣回报按每控制步 γ={gamma:.2f} 计算。"
        "对不同初始距离的情形不直接比较回报大小。A、B、D 的起始中心距配对为 0.60 m。", "",
        "|轨迹|结局|步数|红车速／蓝车速／径向闭合 m/s|进展|捕获|障碍碰撞|红蓝接触|非法／越界|时间|平滑|折扣原始回报|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names = dict(A_low_speed_capture="A 低速成功", B_fast_collision="B 高速接触",
                 C_stationary_in_window="C 窗口内停车", D_long_stop="D 远处停车",
                 E_target_lost_search="E 失目标搜索", F_approach_then_match_speed="F 接近后匹配速度",
                 G_moving_target_relative_closure="G 蓝车迎面运动")
    for name, row in original.items():
        terms = row["cumulative_original_terms"]
        speeds=row["steps_trace"]
        speed_text="/".join(f"{float(np.median([x[key] for x in speeds])):.3f}"
                            for key in ("actual_speed_mps","blue_speed_mps","closing_mps"))
        rows.append(f"|{names[name]}|{row['outcome']}|{row['steps']}|{speed_text}|{terms['progress']:.3f}|"
                    f"{terms['capture']:.1f}|{terms['collision']:.1f}|{terms['target_contact']:.1f}|"
                    f"{terms['illegal']:.1f}|{terms['time']:.3f}|{terms['smooth']:.3f}|"
                    f"{row['discounted_original_return']:.3f}|")
    rows += ["", "## 固定动作逐步数值范围", "",
        "范围按七条固定动作轨迹的控制拍汇总。终止奖励偶发，因此同时给出完整范围。", "",
        "|Reward 分量|最小|最大|单位／解释|", "|---|---:|---:|---|"]
    term_values = {key: [step["original_terms"][key] for row in original.values()
                         for step in row["steps_trace"]]
                   for key in next(iter(original.values()))["steps_trace"][0]["original_terms"]}
    units = dict(progress="m × 5.0", capture="一次性成功奖励", collision="一次性障碍碰撞罚分",
                 target_contact="一次性红蓝接触罚分", illegal="一次性无效／越界罚分",
                 time="每 50 ms", smooth="归一化指令差")
    for key, values in term_values.items():
        rows.append(f"|{key}|{min(values):.4f}|{max(values):.4f}|{units[key]}|")
    norm = probe["vecnormalize_snapshot"]
    rows += ["", "## VecNormalize 对奖励尺度的影响", "",
        "训练时 VecNormalize(norm_reward=True) 以同一 γ 对每环境的折扣回报维护运行均值与方差，"
        "每步输入 PPO 的奖励为 clip(r / sqrt(var), −10, 10)，不减去均值。"
        f"v1.5 静止空场 16,384 步快照为均值 {norm['ret_mean']:.3f}、"
        f"方差 {norm['ret_var']:.3f}、标准差 {norm['ret_std']:.3f}。"
        "这只是历史快照尺度，v1.6 每个消融单独从新 VecNormalize 开始，"
        "其统计随各自训练动态更新，并与模型成对保存。", "",
        "## 判断", "",
        "固定动作配对中，高速接触回报低于低速捕获回报。低速捕获和接近后减速成功均获得正总回报。"
        "因此目前证据没有显示原始累计回报在整体上偏好碰撞。"
        "但原进展项只奖励中心距变短，即使闭合速度超过捕获上限也会正向计分，"
        "奖励没有给捕获区内的合格速度匹配提供直接逐步反馈。"]
    shaped = {r["name"]:r for r in probe["trajectories"] if r["reward_arm"]=="window_potential"}
    rows += ["", "R1 用势函数替换进展分量后，同一固定动作轨迹仍有以下折扣回报：", "",
        "|轨迹|结局|原回报|R1 回报|", "|---|---|---:|---:|"]
    for name,row in original.items():
        rows.append(f"|{names[name]}|{row['outcome']}|{row['discounted_original_return']:.3f}|"
                    f"{shaped[name]['discounted_window_potential_return']:.3f}|")
    rows += ["", "A、B、D 的起始中心距相同。G 是单独的相对运动诊断：蓝车按 0.16 m/s 朝红车行驶，"
             "这只固定诊断指令不进入训练蓝车控制配置。R1 下停车回报高于原奖励，但仍低于成功捕获，"
             "而高速接触仍低于成功捕获。固定动作台架只能检验数值方向；随机权重 PPO 对照显示，"
             "R1 目前没有带来学习改善。"]
    emit("REWARD_AUDIT.md", "\n".join(rows))
    return names, original


def design_report():
    cfg = load_config()
    emit("CAPTURE_AWARE_REWARD_DESIGN.md", f"""# 捕获区间感知奖励候选

捕获判据保持原样。中心距区间 [0.20, {cfg['capture_center_m']:.2f}] m，闭合速度 ≤{cfg['capture_max_closing_mps']:.2f} m/s，红车自身推进 >0.035 m/s，持续 {cfg['capture_hold_s']:.2f} s。距离下界来自原任务判断代码。

定义区间外距离误差 e_d = max(d − d_max, d_min − d, 0)。

候选势函数取 Φ(s)=−e_d(s)。R1 使用 F=γΦ(s')−Φ(s)，γ={PARAMS['gamma']:.2f}，尺度沿用原进展系数 5.0。成功或碰撞等真正 terminated 状态将势设为零。时间截断保留终态势，使 PPO 可对 time-limit truncation 继续 bootstrap。Actor 输入、捕获阈值、环境运动和蓝车控制均不变。

势函数奖励作为 potential-based shaping 实现。若把 F 当作唯一的进展回报，固定初始状态下折扣累计势函数会望远镜抵消，不能单独成为可靠的追捕目标。v1.6 的 R1 用势函数替换原进展分量，同时保留原有捕获、碰撞、接触、时间和平滑项。因而静止在窗口外不会获得任务成功回报，捕获终止仍由原条件决定。跨不同出生距离的总回报不可直接比较。

阶段顺序：

- R1：区间距离势函数，只改进展奖励。
- R2：仅在 R1 配对结果通过后，在近距离增加基于相对径向闭合速度的代价。闭合速度由每拍中心距变化除以 0.05 s 得到，蓝车运动包含在内。红车绝对速度、蓝车速度和径向闭合分别记录。远距离不施加此项。
- R3：仅在 R2 有效后，研究合格捕获条件连续成立时的保持时间增量。不能重复支付累计时间或循环进出奖励。

当前 R1 与原奖励的静止可见目标 2×2 对照已完成，每组 2 个随机权重 seed、16,384 步/seed、每 seed 12 个开发回合。真实感知下原奖励捕获 14/24，R1 捕获 1/24；理想观测下原奖励 13/24，R1 为 6/24。R1 两组均显著落后，且 R1 真实感知策略平均最小距离更大，未显示有效减速或保持改善。因此没有执行 R2、R3，也没有把新奖励带入复杂课程。后续应先保留原进展项，仅对捕获窗内径向相对速度项做单因素台架验证，再决定是否训练。候选奖励仅用于训练环境，真值奖励字段不进入 40 维 Actor 观测。""")


def collect_runs():
    results = {}
    for arm in ARMS:
        per_seed = {}
        flat = []
        for seed in TRAIN_SEEDS:
            folder = OUT / "runs" / f"{arm}_{seed}"
            if not (folder / "done.json").is_file():
                continue
            dev = read(folder / f"step_{TOTAL_STEPS:07d}" / "dev.json")
            per_seed[str(seed)] = dev["summary"]
            flat.extend(dev["episodes"])
        if per_seed:
            outcomes = {}
            for episode in flat:
                outcomes[episode["outcome"]] = outcomes.get(episode["outcome"], 0) + 1
            results[arm] = dict(seeds=per_seed, pooled_episodes=len(flat), outcomes=outcomes,
                captures=outcomes.get("capture", 0), collisions=sum(e["collision"] for e in flat),
                timeouts=outcomes.get("timeout", 0),
                capture_rate=outcomes.get("capture", 0) / max(1, len(flat)),
                collision_rate=sum(e["collision"] for e in flat) / max(1, len(flat)),
                timeout_rate=outcomes.get("timeout", 0) / max(1, len(flat)),
                mean_discounted_return=float(np.mean([e["discounted_return"] for e in flat])),
                mean_reward_terms={key:float(np.mean([e["reward_terms"][key] for e in flat]))
                                   for key in flat[0]["reward_terms"]},
                mean_min_distance_m=float(np.mean([e["min_distance_m"] for e in flat])),
                mean_fusion_fraction=float(sum(e["fusion_steps"] for e in flat) /
                                           max(1, sum(e["steps"] for e in flat))),
                mean_camera_fraction=float(sum(e["camera_steps"] for e in flat) /
                                           max(1, sum(e["steps"] for e in flat))),
                near_fast_steps=sum(e["near_fast_steps"] for e in flat),
                near_no_own_progress_steps=sum(e["near_no_own_progress_steps"] for e in flat))
    return results


def normalization_audit():
    output = {}
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            run = OUT / "runs" / f"{arm}_{seed}"
            done_path = run / "done.json"
            if not done_path.is_file():
                continue
            step = json.loads(done_path.read_text(encoding="utf-8"))["steps"]
            norm_path = run / f"step_{step:07d}" / "vecnormalize.pkl"
            with norm_path.open("rb") as stream:
                norm = pickle.load(stream)
            mean = norm.obs_rms.mean
            var = norm.obs_rms.var

            def normalized(index, raw):
                value = (raw - mean[index]) / np.sqrt(var[index] + norm.epsilon)
                return float(np.clip(value, -norm.clip_obs, norm.clip_obs))

            output[f"{arm}_{seed}"] = dict(steps=step, gamma=norm.gamma,
                reward_rms_mean=float(norm.ret_rms.mean), reward_rms_var=float(norm.ret_rms.var),
                reward_rms_std=float(np.sqrt(norm.ret_rms.var)),
                clip_reward=float(norm.clip_reward), norm_reward=bool(norm.norm_reward),
                observation_fields=dict(
                    fusion_valid_index=28,
                    fusion_valid_raw_zero_normalized=normalized(28, 0.0),
                    fusion_valid_raw_one_normalized=normalized(28, 1.0),
                    fusion_age_index=29,
                    fusion_age_invalid_raw_055_normalized=normalized(29, .55),
                    camera_ray_indices=[34, 35],
                    camera_valid_index=36,
                    camera_valid_raw_zero_normalized=normalized(36, 0.0),
                    camera_valid_raw_one_normalized=normalized(36, 1.0),
                    camera_age_index=37))
    save(OUT / "OBSERVATION_NORMALIZATION.json", dict(groups=output,
        note="Values computed from each saved paired VecNormalize. Actor still receives only 40 normalized sensor fields.",
        final_holdout_used=False))
    return output


def control_behavior(arm, seed, step):
    folder = OUT / "runs" / f"{arm}_{seed}" / f"step_{step:07d}"
    dev = read(folder / "dev.json")
    rows = []
    for trace in sorted((folder / "trace").glob("*.jsonl.gz")):
        with gzip.open(trace, "rt", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream)
    window = [row for row in rows if .20 <= row["distance_m"] <= .34]
    raw = [np.asarray(row["raw_action"], dtype=float) for row in rows]
    clipped_v = [float(np.clip(row["raw_action"][0], -1., 1.) * .48) for row in window]
    clipped_w = [float(np.clip(row["raw_action"][1], -1., 1.) * 3.) for row in window]
    summary = dev["summary"]
    return dict(arm=arm, seed=seed, steps=step,
        outcomes=summary["outcomes"], episodes=summary["episodes"],
        mean_fusion_fraction=summary["mean_fusion_fraction"],
        mean_min_distance_m=summary["mean_min_distance_m"],
        deterministic_mean_action_clip_fraction=float(sum(np.any(np.abs(a) > 1.) for a in raw) / max(1, len(raw))),
        capture_window_steps=len(window),
        capture_window_too_fast_steps=sum(row["closing_mps"] > .25 for row in window),
        capture_window_insufficient_red_progress_steps=sum(row["own_progress_mps"] <= .035 for row in window),
        capture_window_v_command_median_mps=float(np.median(clipped_v)) if clipped_v else None,
        capture_window_omega_command_median_radps=float(np.median(clipped_w)) if clipped_w else None,
        capture_window_red_speed_median_mps=float(np.median([row["actual_speed_mps"] for row in window])) if window else None,
        capture_window_radial_closing_median_mps=float(np.median([row["closing_mps"] for row in window])) if window else None,
        capture_window_max_hold_s=max((row["hold_s"] for row in window), default=0.))


def ablation_report():
    results = collect_runs()
    matrix = dict(hardware_lock_sha256=freeze(), design="static_empty_visible_start",
        training_steps_per_seed=TOTAL_STEPS, train_seeds=list(TRAIN_SEEDS),
        dev_seeds=list(DEV_SEEDS), groups=results, effects={}, holdout_used=False,
        ideal_observation_fields="24:30 only; diagnostic truth-only")
    for reward in ("original", "window"):
        real, ideal = results.get(f"real_{reward}"), results.get(f"ideal_{reward}")
        if real and ideal:
            matrix["effects"][f"ideal_minus_real_{reward}"] = dict(
                capture_rate=ideal["capture_rate"] - real["capture_rate"],
                collision_rate=ideal["collision_rate"] - real["collision_rate"],
                fusion_fraction=ideal["mean_fusion_fraction"] - real["mean_fusion_fraction"])
    for perception in ("real", "ideal"):
        old, new = results.get(f"{perception}_original"), results.get(f"{perception}_window")
        if old and new:
            matrix["effects"][f"window_minus_original_{perception}"] = dict(
                capture_rate=new["capture_rate"] - old["capture_rate"],
                collision_rate=new["collision_rate"] - old["collision_rate"],
                timeout_rate=new["timeout_rate"] - old["timeout_rate"])
    save(OUT / "PERCEPTION_REWARD_MATRIX.json", matrix)
    lines=["# 静止空场感知 × 奖励 2×2 对照", "",
        f"初始朝向目标的 12 个配对开发出生全部通过相机检测预检。真实与理想组保持雷达、底盘、蓝车静止状态和其他 34 个观测字段一致。理想组只替换目标相对状态索引 24–29。硬件锁 SHA-256 为 {freeze()}。", "",
        "|感知|奖励|训练 seed 1 捕获／碰撞／超时|训练 seed 2 捕获／碰撞／超时|合计捕获／碰撞／超时|融合有效|未归一化折扣回报均值|平均最小距离 m|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for perception in ("real", "ideal"):
        for reward in ("original", "window"):
            arm = f"{perception}_{reward}"
            if arm not in results:
                continue
            row = results[arm]
            per_seed = []
            for seed in TRAIN_SEEDS:
                s = row["seeds"].get(str(seed), {})
                per_seed.append("—" if not s else
                    f"{s.get('captures','?')}/{s.get('collisions','?')}/{s.get('timeouts','?')}")
            lines.append(f"|{perception}|{reward}|{per_seed[0]}|{per_seed[1]}|"
                         f"{row['captures']}/{row['collisions']}/{row['timeouts']}|"
                         f"{row['mean_fusion_fraction']:.1%}|{row['mean_discounted_return']:.3f}|"
                         f"{row['mean_min_distance_m']:.3f}|")
    lines += ["", "各组两次独立随机权重训练，每次 16,384 步、四个 CPU worker，最终各以 12 个开发 seed 评估。捕获／碰撞／超时保留分项。理想组不能作为部署模型。",
        "真实感知原奖励两 seed 合计 14/24 捕获、1/24 碰撞、9/24 超时；理想观测原奖励为 13/24、2/24、9/24。初始目标几何上可见时，理想观测没有提高原奖励捕获率。R1 真实感知为 1/24 捕获、23/24 超时；理想观测为 6/24 捕获、1/24 碰撞、17/24 超时。这个小样本表明 R1 奖励替换的负面影响较稳定，感知改善对 R1 有部分帮助，但不足以恢复基础追捕。种子方差和 24 个回合限制了效应精度。",
        "R1 的未归一化折扣回报均值高于原奖励（真实感知约 5.355 对 4.726，理想观测约 6.451 对 2.916），但捕获率明显更低、超时更多。固定初始状态轨迹中，R1 的远处停车回报由原奖励 −1.189 变为 +0.099，而成功捕获仍为约 +14。势函数在理论条件下具有策略不变性；本结果不证明理论冲突，但表明有限预算 PPO 加独立 VecNormalize 的训练里，塑形回报数值不再是捕获能力的可靠代理，且此 R1 实现必须弃用。"]
    emit("REWARD_ABLATION.md", "\n".join(lines))

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    plotted = False
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            folder = OUT / "runs" / f"{arm}_{seed}"
            if not (folder / "history.json").is_file():
                continue
            history = read(folder / "history.json")
            axes[0].plot([h["step"] for h in history],
                [h["summary"]["capture_rate"] for h in history], marker="o",
                label=f"{arm} · {seed%1000}")
            axes[1].plot([h["step"] for h in history],
                [h["summary"]["mean_min_distance_m"] for h in history], marker="o")
            plotted = True
    fig.suptitle("Paired development curves · interim n=4, budget endpoint n=12")
    axes[0].set_ylabel("Capture rate")
    axes[1].set_ylabel("Min distance (m)")
    axes[1].set_xlabel("PPO environment steps")
    if plotted:
        axes[0].legend(ncol=2, fontsize=7)
    for ax in axes:
        ax.grid(alpha=.3)
    fig.savefig(OUT / "learning_curves.png", dpi=155)
    plt.close(fig)
    return matrix


def append_training_reward_audit(matrix):
    rows = ["", "## PPO 开发评估的折扣回报与任务结局", "",
        "下表按两训练 seed、每 seed 12 个相同开发 seed 的未归一化 γ 折扣回报计算。"
        "这是环境原始奖励合计，不是 VecNormalize 输入值。", "",
        "|感知／奖励|捕获／碰撞／超时|折扣回报均值|平均最小距离 m|",
        "|---|---:|---:|---:|"]
    for arm in ("real_original", "real_window", "ideal_original", "ideal_window"):
        row = matrix["groups"][arm]
        perception, reward = arm.split("_")
        rows.append(f"|{perception}／{reward}|{row['captures']}/{row['collisions']}/{row['timeouts']}|"
                    f"{row['mean_discounted_return']:.3f}|{row['mean_min_distance_m']:.3f}|")
    rows += ["", "R1 在两种观测下的平均折扣回报都更高，但实际捕获更少，真实感知 R1 的平均最小距离也更大。"
             "这说明本次 PPO 学到的轨迹没有把候选 shaping return 转化为任务成功。"
             "不能仅凭这个观察说 PBRS 数学形式必然奖励停车；应按捕获、接触、超时和控制行为共同判定。"]
    norm = read(OUT / "OBSERVATION_NORMALIZATION.json")["groups"]
    rows += ["", "## v1.6 最终 VecNormalize 回报统计快照", "",
        "以下是每个策略独立 VecNormalize 在各自最终检查点维护的 discounted-return RMS；训练期间会持续变化。",
        "|策略／seed|γ|回报均值|方差|标准差|reward normalization|", "|---|---:|---:|---:|---:|---|"]
    for arm in ("real_original", "real_window", "ideal_original", "ideal_window"):
        for seed in TRAIN_SEEDS:
            row = norm[f"{arm}_{seed}"]
            rows.append(f"|{arm}／{seed}|{row['gamma']:.2f}|{row['reward_rms_mean']:.3f}|"
                        f"{row['reward_rms_var']:.3f}|{row['reward_rms_std']:.3f}|"
                        f"{row['norm_reward']} / clip ±{row['clip_reward']:.0f}|")
    path = OUT / "REWARD_AUDIT.md"
    path.write_text(path.read_text(encoding="utf-8").rstrip() + "\n\n" + "\n".join(rows) + "\n",
                    encoding="utf-8")


def viewer_commands():
    emit("VIEWER_COMMANDS.md", r"""# v1.6 MuJoCo 实时 Viewer

PowerShell 命令（Windows，60 FPS，随机出生并循环）：

```powershell
E:\Anaconda\envs\rl_gpu\python.exe -m algorithm_v16.viewer `
  --model D:\codex\MicroROS-PPO\outputs\algorithm_v16\best_stage1_real `
  --obstacles 0 --static-target --random --loop --speed 1 --fps 60
```

`best_stage1_real` 是静止目标、空场阶段的真实感知 PPO 与配对 VecNormalize。`--speed 0.25` 可慢放；`--fps` 控制 Viewer 渲染频率。可添加 `--layers live current last sectors camera` 查看传感器和点云图层。

用于界面诊断的动态目标示例（省略 `--static-target`）：

```powershell
E:\Anaconda\envs\rl_gpu\python.exe -m algorithm_v16.viewer `
  --model D:\codex\MicroROS-PPO\outputs\algorithm_v16\best_stage1_real `
  --obstacles 1 --random --loop --speed 1 --fps 60
```

完整障碍数显示可将 `--obstacles 1` 改为 `--obstacles 6`。此候选模型只在静止空场阶段训练，动态蓝车及障碍场景命令仅用于查看环境与策略行为，不能视为这些任务上的已验证模型成绩。窗口关闭可手动退出。""")


def main():
    reward_audit()
    design_report()
    viewer_commands()
    normalization_audit()
    matrix = ablation_report()
    append_training_reward_audit(matrix)
    if (len(matrix["groups"]) < len(ARMS)
            or any(len(group["seeds"]) < len(TRAIN_SEEDS) for group in matrix["groups"].values())):
        (OUT / "BASIC_LEARNING_REPORT.md").unlink(missing_ok=True)
        return
    candidates = [arm for arm in ("real_original", "real_window") if arm in matrix["groups"]]
    checkpoints=[]
    for arm in candidates:
        for seed in TRAIN_SEEDS:
            run=OUT/"runs"/f"{arm}_{seed}"
            if not (run/"done.json").is_file():
                continue
            history=read(run/"history.json")
            for entry in history:
                if entry["summary"]["episodes"] != 12:
                    continue
                step=entry["step"]
                folder=run/f"step_{step:07d}"
                dev=read(folder/"dev.json")
                episodes=dev["episodes"]
                captures=sum(e["outcome"]=="capture" for e in episodes)
                collisions=sum(e["collision"] for e in episodes)
                timeouts=sum(e["outcome"]=="timeout" for e in episodes)
                checkpoints.append((captures,-collisions,-timeouts,arm,seed,step,folder))
    _,_,_,best,best_seed,best_step,best_folder=max(checkpoints)
    destination=OUT/"best_stage1_real"
    destination.mkdir(parents=True,exist_ok=True)
    for filename in ("model.zip","vecnormalize.pkl","metadata.json"):
        shutil.copy2(best_folder/filename,destination/filename)
    best_dev=read(best_folder/"dev.json")
    row=best_dev["summary"]
    new_steps=sum(read(OUT/"runs"/f"{arm}_{seed}"/"done.json")["steps"]
                  for arm in ARMS for seed in TRAIN_SEEDS
                  if (OUT/"runs"/f"{arm}_{seed}"/"done.json").is_file())
    report=["# v1.6 基础追捕阶段报告", "",
        f"本轮静止目标、无障碍、初始目标可见的 2×2 对照新增训练 {new_steps} 步。"
        "所有正式策略组从随机权重开始，各自使用独立 VecNormalize。最终持出集未使用。", "",
        "|指标|静止可见目标阶段建议值|实际最佳真实感知模型|", "|---|---:|---:|",
        f"|捕获率|≥90%|{row['captures']}/{row['episodes']} ({row['capture_rate']:.1%})|",
        f"|碰撞率|≤5%|{row['collisions']}/{row['episodes']} ({row['collision_rate']:.1%})|",
        f"|超时率|—|{row['timeouts']}/{row['episodes']} ({row['timeout_rate']:.1%})|",
        f"|融合有效率|—|{row['mean_fusion_fraction']:.1%}|", "",
        f"开发集筛出的真实感知候选为 {best}，训练 seed {best_seed}，步数 {best_step}。"
        f"配对模型与 VecNormalize 位于 best_stage1_real。该模型仅是静止目标可见阶段的开发候选；"
        "同一开发集参与了多个检查点筛选，11/12 不等于独立验证成绩。", "",
        "## 2×2 因素结果", "",
        "原奖励真实感知在 16,384 步/seed 合计 14/24 捕获、1/24 碰撞、9/24 超时；理想观测原奖励 13/24 捕获、2/24 碰撞、9/24 超时。真实感知原奖励的融合有效步约 46.5%，但几何可见的初始目标在预检 12/12 可被相机识别。将目标状态换成理想真值没有提高原奖励组的捕获率，说明静止可见目标的主要缺口目前不是初始获取，也没有证据证明把理想距离交给 Actor 就足以解决问题。",
        "R1 真实感知 1/24 捕获、0/24 碰撞、23/24 超时；理想观测 R1 为 6/24 捕获、1/24 碰撞、17/24 超时。R1 组频繁停在较远位置（真实感知的平均最小距离高于原奖励），因此未显示出有效的捕获窗接近或减速保持能力。理想观测在 R1 下的正向差异提示策略会受目标状态质量影响，但无法抵消 R1 的奖励学习退化。",
        f"按 2×2 的两 seed 合计，R1 相对原奖励在真实感知下捕获率差 {100*matrix['effects']['window_minus_original_real']['capture_rate']:+.1f} 个百分点，理想观测下 {100*matrix['effects']['window_minus_original_ideal']['capture_rate']:+.1f} 个百分点；理想观测相对真实感知在原奖励下为 {100*matrix['effects']['ideal_minus_real_original']['capture_rate']:+.1f} 个百分点，在 R1 下为 {100*matrix['effects']['ideal_minus_real_window']['capture_rate']:+.1f} 个百分点。当前样本中奖励替换的负向差异更大，感知作用随奖励而变；这只是 2 个训练 seed × 12 个开发回合的诊断估计。", "",
        "## 配对延长到 32,768 步", "",
        "只延长真实感知原奖励的两个相同训练 seed，其他 2×2 组保持 16,384 步作为公平的筛选比较。开发 seed 与 16,384 步评估完全配对：", "",
        "|训练 seed|16,384 步捕获／碰撞／超时|32,768 步捕获／碰撞／超时|",
        "|---|---:|---:|"]
    for seed in TRAIN_SEEDS:
        dev16 = read(OUT / "runs" / f"real_original_{seed}" / "step_0016384" / "dev.json")["summary"]
        dev32 = read(OUT / "runs" / f"real_original_{seed}" / "step_0032768" / "dev.json")["summary"]
        report.append(f"|{seed}|{dev16['captures']}/{dev16['collisions']}/{dev16['timeouts']}|"
                      f"{dev32['captures']}/{dev32['collisions']}/{dev32['timeouts']}|")
    real16 = matrix["groups"]["real_original"]
    real32_eps = [e for seed in TRAIN_SEEDS for e in read(OUT / "runs" / f"real_original_{seed}" /
                  "step_0032768" / "dev.json")["episodes"]]
    cap32 = sum(e["outcome"] == "capture" for e in real32_eps)
    col32 = sum(e["collision"] for e in real32_eps)
    tout32 = sum(e["outcome"] == "timeout" for e in real32_eps)
    control_rows = [control_behavior("real_original", seed, step)
                    for step in (16384, 32768) for seed in TRAIN_SEEDS]
    control = {(row["seed"], row["steps"]): row for row in control_rows}
    save(OUT / "CONTROL_BEHAVIOR_ANALYSIS.json", dict(
        hardware_lock_sha256=freeze(), evaluation="deterministic development policy means; action clipped to Box",
        rows=control_rows, final_holdout_used=False))
    report += [f"|合计|{real16['captures']}/{real16['collisions']}/{real16['timeouts']}|"
               f"{cap32}/{col32}/{tout32}|", "",
        f"32,768 步合计 {cap32}/24 捕获、{col32}/24 碰撞、{tout32}/24 超时。seed {TRAIN_SEEDS[0]} 从 11 次捕获退化为 12 次红蓝车接触；另一 seed 仍为 3 次捕获并出现 2 次接触。增加预算没有稳定改善，且一个 seed 明显退化。故停止扩训，不把步数不足作为现阶段解释。", "",
        "## 原始奖励、动作与观察", "",
        "原进展奖励按本步蓝车位置为参考计算红车中心距离缩短，能量纲上反映接近，但不区分合格捕获闭合速度与过快闭合。固定动作台架中，0.48 m/s 指令接触的折扣回报低于低速捕获；因此没有证据说明完整累计原回报偏好碰撞。窗口内闭合速度合格的移动保持轨迹成功，而单纯停车超时。策略必须同时满足径向闭合 ≤0.25 m/s、红车朝目标的几何推进 >0.035 m/s，并持续 0.30 s。", "",
        f"确定性评估动作轨迹显示 32,768 步后策略分化：seed {TRAIN_SEEDS[0]} 在捕获窗 {control[(TRAIN_SEEDS[0],32768)]['capture_window_too_fast_steps']}/{control[(TRAIN_SEEDS[0],32768)]['capture_window_steps']} 步闭合过快，红车速度中位数 {control[(TRAIN_SEEDS[0],32768)]['capture_window_red_speed_median_mps']:.3f} m/s、径向闭合 {control[(TRAIN_SEEDS[0],32768)]['capture_window_radial_closing_median_mps']:.3f} m/s，确定性策略均值被动作盒裁剪的全程比例 {control[(TRAIN_SEEDS[0],32768)]['deterministic_mean_action_clip_fraction']:.1%}，12/12 回合都以红蓝接触结束；seed {TRAIN_SEEDS[1]} 有 {control[(TRAIN_SEEDS[1],32768)]['capture_window_insufficient_red_progress_steps']}/{control[(TRAIN_SEEDS[1],32768)]['capture_window_steps']} 捕获窗步红车朝目标推进不足，窗内红车速度中位数 {control[(TRAIN_SEEDS[1],32768)]['capture_window_red_speed_median_mps']:.3f} m/s、径向闭合 {control[(TRAIN_SEEDS[1],32768)]['capture_window_radial_closing_median_mps']:.3f} m/s，7/12 回合超时。一个策略过快，另一个近窗停车；没有学到稳定的主动减速与保持策略。16,384 步 seed {TRAIN_SEEDS[0]} 则有 {control[(TRAIN_SEEDS[0],16384)]['capture_window_steps']} 个捕获窗步，其中 {control[(TRAIN_SEEDS[0],16384)]['capture_window_too_fast_steps']} 步过快、{control[(TRAIN_SEEDS[0],16384)]['capture_window_insufficient_red_progress_steps']} 步红车推进不足。精确统计见 `CONTROL_BEHAVIOR_ANALYSIS.json`。", "",
        "Actor 接收 hardware v1.1 的 40 维观测：24 个雷达扇区、24–29 目标相对状态/融合有效位/年龄、30–33 里程计/IMU 与上一拍速度指令、34–37 独立摄像头方位/有效位/年龄、38–39 云台估计角。理想消融只将 24–29 替换成仿真真值，仍保持 40 维；其余传感器、物理和动作不变。每组独立 VecNormalize 会对有效位、年龄一起做 running normalization；检查点记录表明真实感知模型中的相机和融合有效位零/一仍可区分，但在理想组恒为 1 的融合位因零方差归一化接近 0，作为常量时不提供额外分割信息。训练推理只传感器观测，真值没有泄漏进 Actor。", "",
        "动作仍为 PPO 原始二维 `[-1,1]`，经既有 adapter 映射到 `v ∈ [-0.48,0.48] m/s` 与 `ω ∈ [-3,3] rad/s`，随后经过原硬件驱动饱和和 PID；没有写入手动追捕控制器或改变底盘限值。", "",
        "## 阶段判定", "",
        "本轮只训练阶段 1：静止目标、空场、相机几何朝向目标。四个并行 worker 每次检查实际课程等级为 1、障碍数为 0，并记录出生位姿与蓝车参数。两个 seed 的复测和 32,768 步配对延长都未形成稳定能力。静止空场阶段没有通过建议的双 seed 晋级门槛，因此不启动阶段 2 随机可见目标、阶段 3 动态目标或任何障碍课程。预算增加未带来一致改善，当前不能以训练步数不足解释。", "",
        "课程下一步不应推进到复杂环境。建议先保持原奖励，仅做一个新的捕获窗径向闭合速度单因素离线轨迹/短训消融；同时为 16k 与 32k 原奖励策略增加更细的动作、实际轮速、相对速度和 hold 诊断。只有独立开发回合上捕获、碰撞和超时同时满足阶段门槛后再晋级。Shield、LSTM、Lagrangian 和最终持出集本轮均未使用。"]
    emit("BASIC_LEARNING_REPORT.md", "\n".join(report))
    save(OUT / "summary.json", dict(hardware_lock_sha256=freeze(), groups=matrix["groups"],
        effects=matrix["effects"], best_real_perception_candidate=best,
        best_real_checkpoint=dict(seed=best_seed,steps=best_step,path="best_stage1_real",
            captures=row["captures"],episodes=row["episodes"],collisions=row["collisions"]),
        new_training_steps=new_steps, holdout_used=False))


if __name__ == "__main__":
    main()
