"""Package measured results and figures without consulting holdout data."""
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithm_v12.diagnose import save
from algorithm_v13.experiment import summarize
from algorithm_v14.ablation import aggregate
from algorithm_v14.env import OUT
from algorithm_v14.train import read,lock
from scripts.train_hardware_v11 import digest


def md(name,lines):
    (OUT/name).write_text("\n".join(lines)+"\n",encoding="utf-8")


def maybe(name):
    file=OUT/name
    return read(file) if file.is_file() else None


def diagnostics(fusion,contact,dynamic,verification,weight):
    if fusion:
        lines=["# 视觉雷达关联回放","",
               "16 个开发回合使用完全相同的已录制动作和物理轨迹。新旧关联器在线共享同一批相机、激光、里程计以及云台输入。几何身份仅离线核验。",
               "",
               "|关联器|有效步|接受圈无蓝车回波|所选簇多数为蓝车|定位误差≤0.30 m|拒绝／有及时回波|距离 MAE|",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for key,r in fusion["comparison"].items():
            lines.append(f"|{key}|{r['valid']}/{r['steps']}|{r['no_blue_in_accepted_sweep']}|"
                         f"{r['selected_blue_majority']}/{r['selected_cluster_truth_available']}|"
                         f"{r['correct_within_0p30m']}|{r['rejected_timely_blue']}/{r['valid_timely_blue']}|"
                         f"{r['mean_distance_error_m']:.3f} m|")
        lines+=["","原版的方位与表观尺度门限较宽，短墙边或柱簇可以与相机方向重叠并进入深度窗口。原先 86 步属于无蓝车回波却接受的测距圈。原先 40 步及时回波拒绝属于簇缺失或歧义；表中更宽口径也统计了有效相机已丢失但记录配对仍可追溯的步。",
                "",
                "新版增加动态光学外参垂直投影、表观深度及短时运动创新门限，对多候选用分数间隔去歧义。0.40 置信阈值由无置信阈版本的开发回放折中选取，详见 fusion_replay_before_confidence.json。拒绝时停用融合有效位，仍可保留合法历史估计和独立相机方向。观测维度和时序不变。低矮目标仍可能低于雷达平面。"]
        ticks=[row for episode in fusion["episodes"] for row in episode["rows"]]
        originally_bad=[r for r in ticks if r["legacy"]["valid"] and not r["legacy"].get("blue_finite",True)]
        still_bad=sum(r["proposed"]["valid"] and not r["proposed"].get("blue_finite",True) for r in originally_bad)
        lines+=["",f"按同一控制步配对，历史 {len(originally_bad)} 个错误步中仍有 {still_bad} 个在新版作出同类误判。两版本的错误步集合并不完全相同。"]
        md("FUSION_ASSOCIATION_REPORT.md",lines)
    if contact:
        counts=Counter(r["classification"] for r in contact["contacts"])
        before=[r["trace"][-2] for r in contact["contacts"]]
        lines=["# 动态目标接触与安全接近","",
            f"复查 v1.3 接触末拍，方向分类 {dict(counts)}。{sum(r['instantaneous_laser'] for r in before)}/{len(before)} 局的当前几何探针可打到蓝车，融合有效 {sum(r['valid'] for r in before)} 局，捕获计时为零 {sum(r['hold_s']==0 for r in before)} 局。瞬时真值探针不代表线上交付扫描。",
            "",
            "|红车指令 m/s|蓝车朝向|捕获累计峰值 s|结局|","|---:|---:|---:|---|"]
        lines.extend(f"|{r['red_command']:.2f}|{r['relative_yaw_deg']:.0f}°|{r['peak_hold_s']:.2f}|{r['outcome'] or '窗口结束'}|"
                     for r in contact["fixtures"])
        lines += ["","夹具使用锁定动力学与捕获条件，并以固定蓝车指令隔离相对方向。正式实验使用原蓝车控制。每拍数据包括实际速度、双方沿连线速度贡献、车体距离、闭合速度、传感器状态及制动触发。",
                  "捕获要求距离 0.20–0.34 m、闭合速度不超过锁定上限，且红车自身推进贡献成立，连续保持 0.30 s。夹具中较快红车追赶或横移交会可达条件。迎面运动还会在红车已停止的情况下造成接触。",
                  "单目方向缺乏可信尺度时仍不输出测距。"]
        if dynamic:
            lines+=["","## 固定权重的独立动态约束","",
                     "两组使用同一 v1.3 权重与新版感知。动态限制只基于具有置信度且够新的有效融合测距、闭合速度与 PPO 指令。"]
            for enabled in (False,True):
                r=summarize([e for run in dynamic["runs"] if run["dynamic"]==enabled for e in run["episodes"]])
                changed=sum(n for reason,n in r["intervention_reasons"].items() if reason.startswith("dynamic_measured_closing"))
                lines.append(f"- 动态限幅 {'开' if enabled else '关'}，结局 {r['outcomes']}，停车超时 {r['parking_timeouts']} 局，干预 {r['intervention_rate']:.1%}，动态修正 {changed} 步。")
            lines.append("动态限幅作为独立因素，不参与 A/B/C。")
        md("TARGET_CONTACT_REPORT.md",lines)
    if verification:
        grad=verification["observed_gradient"]
        lines=["# Shield-Consistency PPO","",
               "原始高斯采样动作与其 old_log_prob 保存在原 PPO buffer，并用于 PPO importance ratio。环境用 SB3 裁剪后的动作，经原轮速上限和同一个 Minimal Shield 后得到安全指令。安全指令转回归一化动作空间并作为停止梯度的目标。实际电机下发因一拍延迟而单列。奖励和转移来自实际安全执行。",
               "",
               "总损失是 PPO 损失加 λ 乘干预样本上的不可裁剪高斯均值与安全动作的均方差。无干预为零，不对历史安全目标反传。λ=0 直接使用 SB3 的原实现。实际仿真验证参数及归一化完全一致，非零权重有辅助梯度。",
               "",
               f"384 步冒烟中 PPO 梯度范数 {grad['ppo']:.6f}，未加权辅助梯度范数 {grad['aux_unweighted']:.6f}。0.01 的理论缩放记录在 gradient_tests.json，权重筛选实测 0、0.05、0.1。"]
        if weight:
            lines+=["",f"选定 λ={weight['selected']:g}。选择规则为 {weight['rule']}。","",
                     "|λ|步数|捕获|碰撞|停车超时|干预|加权辅助梯度／PPO 梯度|",
                     "|---:|---:|---:|---:|---:|---:|---:|"]
            for k,r in weight["pilots"].items():
                g=r["initial_gradient_probe"]
                ratio=f"{g['aux_weighted']/g['ppo']:.6f}" if g else "—"
                s=r["dev"]
                lines.append(f"|{k}|{r['steps']}|{s['capture_rate']:.1%}|{s['collision_rate']:.1%}|"
                             f"{s['parking_timeouts']}|{s['intervention_rate']:.1%}|{ratio}|")
        md("SHIELD_CONSISTENCY_DESIGN.md",lines)


def comparison():
    evals=[read(p) for p in sorted((OUT/"ablation_runs").glob("*.json"))]
    runs={}
    for root in sorted((OUT/"runs").glob("*")):
        if (root/"training.json").is_file():
            runs[root.name]=dict(config=read(root/"config.json"),stages=read(root/"training.json"),
                                 completed=(root/"completed.json").is_file())
    scores={k:aggregate([e for r in evals if r["arm"]==k for e in r["episodes"]])
            for k in sorted({r["arm"] for r in evals})}
    entries={name:{(run["train_seed"],e["seed"]):e for run in evals if run["arm"]==name
                   for e in run["episodes"]} for name in scores}
    switches={}
    col={"red_collision","target_contact"}
    for mode in ("on","off"):
        b,c=entries.get(f"B-{mode}",{}),entries.get(f"C-{mode}",{})
        ids=b.keys()&c.keys()
        switches[mode]=dict(pairs=len(ids),
            removed_collisions=sum(b[k]["outcome"] in col and c[k]["outcome"] not in col for k in ids),
            new_collisions=sum(b[k]["outcome"] not in col and c[k]["outcome"] in col for k in ids),
            gained_captures=sum(b[k]["outcome"]!="capture" and c[k]["outcome"]=="capture" for k in ids),
            lost_captures=sum(b[k]["outcome"]=="capture" and c[k]["outcome"]!="capture" for k in ids))
    shielded=[r for r in evals if r["arm"].endswith("-on")]
    possible=[r for r in shielded if r["score"]["capture_rate"]>0] or shielded
    best=min(possible,key=lambda r:(r["score"]["collision_rate"],-r["score"]["capture_rate"],
             r["score"]["parking_timeouts"],r["score"]["intervention_rate"])) if possible else None
    cols=["|方案|局数|捕获|碰撞|目标接触|超时|停车超时|危险原始步|实干预|实际动作失真/步|制动事件|平移 m/s|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,r in scores.items():
        cols.append(f"|{arm}|{r['episodes']}|{r['capture_rate']:.1%}|{r['collision_rate']:.1%}|"
                    f"{r['target_contact_rate']:.1%}|{r['timeout_rate']:.1%}|{r['parking_timeouts']}|"
                    f"{r['dangerous_raw_fraction']:.1%}|{r['intervention_rate']:.1%}|{r['distortion_per_step']:.3f}|"
                    f"{r['brake_events']}|{r['mean_motion_speed_mps']:.3f}|")
    if runs:
        fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,layout="constrained")
        for name,r in runs.items():
            for ax,field in zip(axes,("capture_rate","collision_rate")):
                ax.plot([x["steps"] for x in r["stages"]],[x["dev"][field] for x in r["stages"]],"o-",label=name)
                ax.set(ylabel=field.replace("_"," "),ylim=(-.04,1.04))
                ax.grid(alpha=.3)
        axes[0].legend(ncol=2)
        axes[1].set_xlabel("Training transitions (4-episode intermediate development scores)")
        fig.savefig(OUT/"training_curves.png",dpi=150)
        plt.close(fig)
    if any(name.startswith("C_") for name in runs):
        fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,layout="constrained")
        for name in runs:
            if not name.startswith("C_"):
                continue
            with (OUT/"runs"/name/"progress.csv").open(newline="",encoding="utf-8") as f:
                rows=[r for r in csv.DictReader(f) if r.get("gradient/ppo") and r.get("gradient/aux_weighted")]
            if not rows:
                continue
            steps=[int(r["time/total_timesteps"]) for r in rows]
            axes[0].plot(steps,[float(r["gradient/ppo"]) for r in rows],label=f"{name} PPO")
            axes[0].plot(steps,[float(r["gradient/aux_weighted"]) for r in rows],"--",label=f"{name} weighted safe")
            axes[1].plot(steps,[float(r["gradient/safety_loss"]) for r in rows],label=name)
        axes[0].set_ylabel("Gradient L2 norm")
        axes[0].set_yscale("log")
        axes[1].set_ylabel("Safe MSE")
        axes[1].set_xlabel("Training transitions at logging")
        for ax in axes:
            if ax.lines:
                ax.legend()
                ax.grid(alpha=.25)
        fig.savefig(OUT/"optimization_curves.png",dpi=150)
        plt.close(fig)
    md("ALGORITHM_COMPARISON.md",["# 正式对照","",
        f"完整训练 {sum(x['completed'] for x in runs.values())} 次。A 无 Shield，B/C 使用相同 Minimal Shield。"
        "两训练 seed，各四 worker，四等级分别 12,288 步。各组随机权重及新的 VecNormalize，原始奖励、关联、观测、动作和 MLP 结构保持一致。",
        "最终完整任务按每个训练 seed 的 16 个共同开发 seed 评估。最终持出集封存。","",*cols])
    lines=["# Shield 开关消融","","关盾评估仅在 MuJoCo。危险步只统计与车身扫掠风险有关的干预，"
           "排除数据缺失、过期和扫描覆盖不足。关盾时独立旁路调用同一限幅器计算风险，但旁路动作不执行。"
           "停车时间按平移速度低于 0.025 m/s 计。","",*cols]
    if {"B-on","B-off","C-on","C-off"}<=scores.keys():
        for mode in ("on","off"):
            b,c=scores[f"B-{mode}"],scores[f"C-{mode}"]
            lines.append(f"- {mode} 下 B→C，捕获 {b['capture_rate']:.1%}→{c['capture_rate']:.1%}，"
                         f"碰撞 {b['collision_rate']:.1%}→{c['collision_rate']:.1%}，停车超时 {b['parking_timeouts']}→{c['parking_timeouts']}。")
        lines.append(f"- 逐局配对的结果变化为 {switches}。两组在各自轨迹上产生的危险步和制动步按实际步数加权，终止率按局统计。")
        b,c=scores["B-on"],scores["C-on"]
        lines.append(f"- 开盾时 C 的动作失真每步从 {b['distortion_per_step']:.3f} 变为 {c['distortion_per_step']:.3f}，"
                     f"干预从 {b['intervention_rate']:.1%} 变为 {c['intervention_rate']:.1%}，"
                     f"归零制动事件从 {b['brake_events']} 变为 {c['brake_events']}。"
                     f"累计低速平移时间从 {b['parking_time_seconds']:.2f} s 变为 {c['parking_time_seconds']:.2f} s，"
                     f"实测平均平移速度从 {b['mean_motion_speed_mps']:.3f} m/s 变为 {c['mean_motion_speed_mps']:.3f} m/s。"
                     "停车超时与低速时间须分别判断。")
        if scores["C-off"]["collision_rate"]>.05:
            lines.append("- C 关盾后的碰撞率仍高于研究目标。若开盾表现改善，只能说明当前外部保护下的收益，不能据此认定已达到自主安全目标。")
        if scores["C-off"]["collision_rate"]>=scores["B-off"]["collision_rate"]:
            lines.append("- 关盾 C 没有降低总碰撞率。危险原始步也未同步改善时，当前辅助项不支持扩大训练预算。")
    if best:
        lines+=["",f"在开盾组优先保留有捕获的权重，再按碰撞、捕获、停车超时和干预率排序。演示模型为 {best['bundle']}，并与 vecnormalize.pkl 配对。","",
                "~~~powershell","Set-Location 'D:/codex/MicroROS-PPO'",
                f"& 'E:/Anaconda/envs/rl_gpu/python.exe' -m algorithm_v14.viewer --mode ppo --model '{best['bundle']}' --safety on --layers live current last camera --details --random --fps 60",
                "~~~"]
    md("ABLATION_REPORT.md",lines)
    return dict(training_runs=runs,ablation=evals,pooled=scores,paired_outcome_switches=switches,
                formal_steps=sum(r["stages"][-1]["steps"] for r in runs.values()),
                best=dict(bundle=best["bundle"],arm=best["arm"],seed=best["train_seed"],score=best["score"],
                    model_sha256=digest(Path(best["bundle"])/"model.zip"),
                    vecnormalize_sha256=digest(Path(best["bundle"])/"vecnormalize.pkl")) if best else None)


def main():
    fusion,contact,dynamic,verification,weight=(maybe(name) for name in ("fusion_replay.json",
        "target_contact.json","dynamic_target_ablation.json","gradient_tests.json","weight_selection.json"))
    diagnostics(fusion,contact,dynamic,verification,weight)
    save(OUT/"summary.json",dict(environment_lock=lock(),fusion=fusion["comparison"] if fusion else None,
         gradient_tests=verification,weight_selection=weight,
         targets=dict(Counter(r["classification"] for r in contact["contacts"])) if contact else None,
         final_holdout_used=False,**comparison()))


if __name__=="__main__":
    main()
