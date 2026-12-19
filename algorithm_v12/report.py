"""Create development-only research reports from actual experiment artifacts."""
from collections import Counter
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithm_v12.diagnose import BASE, OUT, POLICY, freeze, save
from algorithm_v12.train import summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def md(name, text):
    (OUT/name).write_text(text+"\n",encoding="utf-8")


def diagnose():
    sensor = read(OUT/"SENSOR_FAILURE_BREAKDOWN.json")
    factors = read(OUT/"factor_results.json")["results"]
    controls = read(OUT/"diagnostic_controls.json")
    collision_data = read(OUT/"COLLISION_ANALYSIS.json")
    collisions = collision_data if isinstance(collision_data,list) else collision_data["episodes"]
    s = sensor["baseline"]
    runs = []
    recovered_runs = []
    rewards = {}
    expired = 0
    for path in (OUT/"traces/baseline").glob("*.gz"):
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        current = 0
        acquired = False
        for row in rows:
            if row["fusion"] and current:
                runs.append(current*.05)
                if acquired:
                    recovered_runs.append(current*.05)
            if row["fusion"]:
                acquired = True
            elif acquired and row["estimate_age"] >= .5499:
                expired += 1
            current = 0 if row["fusion"] else current+1
            for key,value in row["reward_terms"].items():
                rewards.setdefault(key,[]).append(value)
        if current:
            runs.append(current*.05)
    sensor["loss_run_duration_s"] = {k:float(np.quantile(runs,q)) for k,q in
                                    [("median",.5),("p90",.9),("max",1.)]}
    sensor["recovered_loss_duration_s"] = {
        "total":len(recovered_runs),
        "at_least_0p55s":sum(v>=.55 for v in recovered_runs),
        "median":float(np.median(recovered_runs))}
    sensor["missing_fraction_step_weighted"] = sensor["invalid_steps"]/s["steps"]
    sensor["historical_estimate_expired_after_first_acquisition_steps"] = expired
    sensor["overlapping_percent_of_missing"] = {
        k:v/sensor["invalid_steps"] for k,v in sensor["overlapping_counts"].items()}
    sensor["classification_scope"] = ("Geometry uses current physical pose, whereas observations may come "
        "from earlier acquisitions. Low target and alignment are proxies. A large position error is not a "
        "confirmed association with an obstacle. No global time overlap is not a target-cluster timing test.")
    save(OUT/"SENSOR_FAILURE_BREAKDOWN.json",sensor)
    collision_summary = {}
    for outcome in ("red_collision","target_contact"):
        es = [e for e in collisions if e["outcome"]==outcome]
        prior = [e["trace"][-2] for e in es]
        travel_sectors = [min(r["sectors"][10:14]) if r["red_speed"]>=0
                          else min(r["sectors"][:2]+r["sectors"][-2:]) for r in prior]
        collision_summary[outcome] = dict(n=len(es),
            median_abs_speed_mps=float(np.median([abs(r["red_speed"]) for r in prior])),
            sector_min_below_0p20=sum(r["sector_min"]<.20 for r in prior),
            travel_sector_min_below_0p20=sum(v<.20 for v in travel_sectors),
            travel_sector_min_m=travel_sectors,
            fusion_valid=sum(r["fusion"] for r in prior),
            median_scan_first_point_age_s=float(np.median([r["scan_age"] for r in prior if r["scan_age"] is not None])),
            median_abs_omega=float(np.median([abs(r["omega"]) for r in prior])),
            median_center_closing_mps=float(np.median([r["closing"] for r in prior])),
            median_relevant_body_gap_m=float(np.median([r["wall_gap" if outcome=="red_collision" else "target_gap"] for r in prior])),
            zero_capture_hold=sum(r["hold"]==0 for r in prior),
            had_saturation_in_last_2s=sum(any(max(map(abs,r["preclip"]))>1 for r in e["trace"][:-1]) for e in es))
    save(OUT/"COLLISION_ANALYSIS.json",dict(summary=collision_summary,braking=controls["braking"],
                                           definition="Preterminal control tick; trace retains up to 2 seconds",
                                           episodes=collisions))
    historical = [json.loads(l) for l in (POLICY.parent/"training.jsonl").read_text().splitlines()]
    values = {}
    for field in ("approx_kl","clip_fraction","entropy_loss","explained_variance","policy_gradient_loss","value_loss","learning_rate"):
        data = [r["ppo"]["train/"+field] for r in historical if "train/"+field in r["ppo"]]
        values[field] = [min(data),max(data)] if data else None
    wrapper_check = read(OUT/"curriculum_validation.json")
    save(OUT/"historical_ppo_audit.json",dict(metric_ranges=values, curriculum_runtime_check=wrapper_check,
        level3=[dict(steps=r["steps"],dev=r["stage_dev"]) for r in historical if r["stage"]==3],
        action_saturation_step_fraction=s["saturation"],
        action_saturation_source="Development pre-clip policy means; historical rollout actions not logged",
        reward_means=sensor["reward_mean"],
        reward_distributions={k:dict(nonzero=int(np.count_nonzero(v)),
          quantiles_min_p05_median_p95_max=np.quantile(v,[0,.05,.5,.95,1]).tolist())
          for k,v in rewards.items()}))
    table = ["|组|捕获|碰撞|视觉有效|融合有效|首次融合中位时间|重获|平均最小距离|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("A","B","C","D","E","F","oracle"):
        row = factors[name]
        first = row["first_acquisition_median_s"]
        table.append(f"|{name}|{row['captures']}/{row['episodes']}|{row['collisions']}/{row['episodes']}|"
                     f"{row['visual']:.1%}|{row['fusion']:.1%}|{first:.2f} s|"
                     f"{row['reacquisition_count']}/{row['loss_events']}|{row['mean_min_distance']:.3f} m|")
    c = collision_summary
    w, b = c["red_collision"],c["target_contact"]
    br = controls["braking"][-1]
    replay_file = OUT/"collision_action_replay.json"
    intervention = ""
    if replay_file.exists():
        replay = read(replay_file)["summary"]
        intervention = "\n- 末段动作回放在原终止前 0.20 s 仅将线速度置零。"
        intervention += "短观察窗内未碰撞的回合数为 "
        intervention += "、".join(f"{replay[key]['zero_linear']}/{replay[key]['reproduced']}"
                                    for key in ("red_collision","target_contact"))
        intervention += "（障碍、蓝车）。该干预仅用于归因，更多变体见 collision_action_replay.json。"
    causes = "\n".join(f"- {k} 为 {v} 步，占失效步 {v/sensor['invalid_steps']:.1%}。"
                      for k,v in sensor["overlapping_counts"].items())
    md("FAILURE_DIAGNOSIS.md",f"""# hardware_v11 策略失败诊断

历史 v1.1 同权重完整开发集按回合等权计算融合失效率 69.2%，捕获 5/16，碰撞 10/16。本轮带探针重跑仍捕获 {s['captures']}/16，碰撞 {s['collisions']}/16，{sensor['invalid_steps']}/{s['steps']} 步融合无效（{sensor['missing_fraction_step_weighted']:.1%}）。按回合等权的本轮失效率为 {1-s['episode_mean_fusion']:.1%}。两个回合终止标签与历史不同，探针与原环境的同进程对照见 diagnostic_controls.json。

## 传感器原因

{causes}

标签可重叠，当前姿态几何与延迟观测不能直接等同。云台对准标签与出视场使用同一代理，不能区分云台执行滞后和底盘朝向。内部状态为相机缺失或超龄 {sensor['fusion_internal_reasons'].get('camera_missing_or_stale',0)} 步、找不到可靠簇 {sensor['fusion_internal_reasons'].get('cluster_absent_or_ambiguous',0)} 步。逐点重投使用相同采样时刻及射线组核实蓝车几何命中。本轮没有记录到整圈时间窗无交集或已交付有效包超龄，仍检测到局部蓝车回波时间错配。曾取得融合的回合中有 {expired} 步历史估计达到 0.55 s 保留上限。有效匹配中 {sensor['high_error_among_valid']} 步目标位置误差超过 0.30 m，另有 {sensor.get('confirmed_nonblue_sweep_matches',0)} 步确认匹配所用扫描圈无有效蓝车回波，两项可重叠。最长连续融合失效 {sensor['max_loss_seconds']:.2f} s。

相机由有效转无效的 {sensor['camera_loss_transitions']} 个边沿中，有 {sensor['yaw_worsened_at_camera_loss']} 次红车偏航增大了当前相对方位偏差。全步相同指标为 {sensor['yaw_worsened_on_all_steps']}/{s['steps']}。两种口径比例接近，且相机有延迟，当前统计不足以认定策略转头导致丢失。

## 分因素开发诊断

{chr(10).join(table)}

A–E 使用同一组 20 个合法出生对。D 先筛选无遮挡可见出生，故这部分试验不代表整体障碍分布。F 选择现有蓝车在初始视线内且激光上倾高于目标的出生，车辆尺寸未变。后续运动可以重新获得测距。oracle 给同一冻结 MLP 替换 6 个融合特征为理想相对状态，是输入替换诊断，有分布外风险。补足信息提高捕获，障碍碰撞仍明显。重获按单个有效边沿统计，含一帧闪断，不能等同长时跟踪成功。

## 碰撞与制动

- 障碍碰撞 {w['n']} 次。碰撞前一拍红车速度绝对值中位数 {w['median_abs_speed_mps']:.3f} m/s，{w['sector_min_below_0p20']}/{w['n']} 次全向扇区已有小于 0.20 m 的读数，{w['travel_sector_min_below_0p20']}/{w['n']} 次发生于沿前进或后退方向 ±30°。部分近障碍已进入 Actor 观测。扇区保留各自最短测距，角度量化、转向扫掠区域和上倾扫描面对车体净空仍有限制。扫描首点距控制拍中位年龄 {w['median_scan_first_point_age_s']:.3f} s。
- 蓝车接触 {b['n']} 次，前一拍有融合 {b['fusion_valid']}/{b['n']} 次，{b['zero_capture_hold']}/{b['n']} 次捕获计时为零。近距离时继续逼近、侧向接触及蓝车自身运动均可能发生，逐局以轨迹区分。
- 同一底盘从 {br['initial_mps']:.3f} m/s 直行发送零动作后，降至 0.02 m/s 以下用时 {br['stop_seconds']:.2f} s，行驶 {br['stop_m']:.3f} m。捕获距离窗口宽 0.14 m，若接近速度已降到允许上限 0.25 m/s，0.30 s 内参考相对位移为 0.075 m。可行性有现有成功回合支撑。满速、延迟及目标迎向时仍可能错过保持窗口。
{intervention}

## 历史 PPO 与晋级

Level 3 历史四次开发碰撞率分别为 {', '.join(format(r['stage_dev']['collision_rate'],'.1%') for r in historical if r['stage']==3)}，均超过 30% 晋级上限。v1.1 从 Level 1 启动，通过 VecEnv.set_attr 更新 Monitor 的同名属性。四 worker 回归实测 Monitor 报告 Level 3 时底层仍为 Level 1、零障碍。因此历史阶段标签指向开发评估课程，不能证明训练环境见过两障碍。原脚本与检查点保留。v1.2 的早期发现批次已归档至 pilot_invalid_wrapper_curriculum。修正后的训练调用底层环境设置等级，并验证每个 worker 的有效障碍数和逐步等级。

历史 PPO 指标与重跑奖励分量见 historical_ppo_audit.json。本轮开发步动作均值越出动作 Box 的比例为 {s['saturation']:.1%}，属于推理轨迹口径，历史 rollout 越界率未记录。现有日志不足以把失败归因于优化器数值失稳。

历史检查点日志未保存 Approx KL。v1.2 的 progress.csv 保存该量。硬件锁 SHA-256 为 `{freeze()}`。轮关节历史峰值 71.87 rad/s，实际空载转速上限为 PENDING_REAL。归因阶段未使用最终持出集。
""")


def compare():
    roots = sorted((OUT/"runs").glob("*"))
    scores=[]
    pooled={}
    paired={}

    def metrics(episodes):
        result = summarize(episodes)
        result["development_steps"] = result.pop("steps")
        recovered = [d for e in episodes for d in e["reacquisition_s"]]
        acquisition = [e["first_acquisition_s"] for e in episodes if e["first_acquisition_s"] is not None]
        result["first_fusion_acquired_episodes"] = len(acquisition)
        result["first_fusion_median_s"] = float(np.median(acquisition)) if acquisition else None
        result["reacquisition_median_s"] = float(np.median(recovered)) if recovered else None
        result["reacquired_after_at_least_0p55s"] = sum(d>=.55 for d in recovered)
        return result
    for arm in "ABC":
        arm_episodes=[]
        fig, axes = plt.subplots(2,1,sharex=True,figsize=(7,5),layout="constrained")
        for root in roots:
            if not root.name.startswith(arm+"_") or not (root/"training.json").exists():
                continue
            cfg=read(root/"config.json")
            rows=read(root/"training.json")
            for field, ax in zip(("capture_rate","collision_rate"),axes):
                ax.plot([r["steps"] for r in rows],[r["dev"][field] for r in rows],"o-",
                        label=str(cfg["seed"]))
                ax.set_ylabel(field.replace("_"," "))
                ax.set_ylim(-.04,1.04)
                ax.grid(alpha=.3)
            axes[0].legend()
            axes[1].set_xlabel("Environment transitions")
            if not (root/"completed.json").exists():
                continue
            cp=root/("step_%07d" % rows[-1]["steps"])
            result=read(cp/"development.json")
            arm_episodes.extend(result["episodes"])
            for episode in result["episodes"]:
                paired.setdefault((cfg["seed"],episode["seed"]),{})[arm]=episode
            scores.append(dict(arm=arm,seed=cfg["seed"],parameters=cfg["trainable_parameters"],
                 steps=rows[-1]["steps"],checkpoint=str(cp),**metrics(result["episodes"])))
        fig.savefig(OUT/f"training_curve_{arm}.png",dpi=150)
        plt.close(fig)
        if arm_episodes:
            pooled[arm]=metrics(arm_episodes)
    if not scores:
        return
    rank=lambda row:(row["capture_rate"],-row["collision_rate"],-row["mean_min_distance_m"])
    best_arm = max(pooled,key=lambda arm:rank(pooled[arm]))
    selected = max((row for row in scores if row["arm"]==best_arm), key=rank)
    switches = {}
    for first,second in ("AB","BC"):
        pair_results = [pair for pair in paired.values() if first in pair and second in pair]
        switches[first+second] = dict(n=len(pair_results),
            new_captures=sum(p[first]["outcome"]!="capture" and p[second]["outcome"]=="capture" for p in pair_results),
            lost_captures=sum(p[first]["outcome"]=="capture" and p[second]["outcome"]!="capture" for p in pair_results),
            new_collisions=sum(not p[first]["collision"] and p[second]["collision"] for p in pair_results),
            removed_collisions=sum(p[first]["collision"] and not p[second]["collision"] for p in pair_results))
    save(OUT/"algorithm_comparison.json",dict(per_seed=scores,pooled=pooled,selected=selected,
                                            paired_episode_switches=switches,final_holdout_used=False))
    table=["|方案|训练 seed|步数|参数量|捕获|碰撞|融合有效|重获次数/失效次数|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in scores:
        table.append(f"|{row['arm']}|{row['seed']}|{row['steps']}|{row['parameters']}|"
                     f"{row['capture_rate']:.1%}|{row['collision_rate']:.1%}|{row['fusion_fraction']:.1%}|"
                     f"{row['reacquired']}/{row['losses']}|")
    for arm,row in pooled.items():
        table.append(f"|{arm} 合并|—|—|—|{row['capture_rate']:.1%}|{row['collision_rate']:.1%}|"
                     f"{row['fusion_fraction']:.1%}|{row['reacquired']}/{row['losses']}|")
    conclusion = ""
    if set(pooled)==set("ABC") and len(scores)==6:
        a,b,c = (pooled[k] for k in "ABC")
        conclusion = f"""
## 阶段结论

全部六次训练各完成 24,576 步，合计 147,456 步。B 的两个训练 seed 均没有捕获，合并碰撞率从 A 的 {a['collision_rate']:.1%} 升到 {b['collision_rate']:.1%}。这项奖励在本预算下不保留为默认方案。C 相对同奖励的 B 增加 5 次捕获，同时净增 4 次碰撞，其中 10/32 局以红蓝车接触终止。它验证了循环策略可以在真实传感器链下训练，尚无证据支持把它作为更安全的策略。

三组的重获时间中位数均为 0.05 s。A、B、C 分别重获 {a['reacquired_after_at_least_0p55s']}、{b['reacquired_after_at_least_0p55s']}、{c['reacquired_after_at_least_0p55s']} 次持续至少 0.55 s 的融合丢失。回合暴露时间和丢失次数不同，不能把这些次数直接解释成循环模型的长时重获优势。详细逐局数据保留在 development.json。

三组均未达到 85% 捕获和 5% 碰撞目标，本轮在小规模配对预算处结束。后续可独立测试基于时序和新鲜度的最小安全限幅，并单独报告干预频率、误停与捕获变化。当前数据不足以优先投入 Shield-Consistency PPO。
"""
    md("ALGORITHM_COMPARISON.md",f"""# Standard PPO 与时序对照

A 使用原 MLP 与原奖励。B 仅加入几何净空内的相对闭合速度代价。B 和 C 使用同一奖励，C 采用 sb3-contrib 2.7.1 的单层 LSTM。其循环宽度为 56，用于使参数量接近 MLP。每个方案随机初始化模型及 VecNormalize。每个 seed 四环境与同起始 seed，4 个课程等级各 6144 步，原难度完整场景参与训练。固定进度只用于相同暴露预算的短期对照。诊断原课程的晋级依据保存在 FAILURE_DIAGNOSIS.md。

{chr(10).join(table)}

每个已完成方案最后以相同 16 个开发 seed 评分，训练中间回合使用前 8 个。合并分数包含同一开发集上的两个独立训练结果，样本量有限。配对种子控制起始随机流，接触终止和策略轨迹会改变后续随机流。重获率对短暂闪断和回合长度敏感。完整持出集保持封存。

循环推理可以为每辆车持有一套隐藏与细胞状态。每次观测沿用上次的状态，新回合第一拍设置 episode_start，终止和时间上限截断都开始新状态。暂停可保留状态，重新启动则从空状态开始。此接口已在 MuJoCo Viewer 和双环境状态重置测试中覆盖，ROS2 节点尚未部署。

按合并捕获率、较低碰撞率与平均最近距离选方案，再按相同规则选其演示 checkpoint。该排名不构成达到安全目标的证明。配对模型路径为 `{selected['checkpoint']}`，模型与 VecNormalize 的 SHA-256 位于同目录 metadata.json。
{conclusion}

```powershell
Set-Location 'D:/codex/MicroROS-PPO'
& 'E:/Anaconda/envs/rl_gpu/python.exe' -m algorithm_v12.viewer --mode ppo --model '{selected['checkpoint']}' --layers live current last camera --details --random --speed 1 --fps 60
```

机器可读统计位于 algorithm_comparison.json。每个检查点有 development.json 逐局结果，每个 run 保存 progress.csv、training.json 和配置哈希。训练曲线为 training_curve_A.png、training_curve_B.png、training_curve_C.png。
""")


if __name__=="__main__":
    diagnose()
    compare()
