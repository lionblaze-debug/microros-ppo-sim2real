"""Report new observations separately from historical input checkpoints."""
from collections import Counter
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithm_v12.diagnose import freeze,save
from algorithm_v14.train import read
from algorithm_v15.env import DEV,OUT,TASKS,TRAIN_SEEDS
from algorithm_v15.learn import TOTAL,summarize


def emit(name,text):
    (OUT/name).write_text(text.strip()+"\n",encoding="utf-8")


def maybe(name):
    p=OUT/name
    return read(p) if p.is_file() else None


def terminal_collision_metrics(episodes):
    groups={}
    for outcome in ("red_collision","target_contact"):
        windows=[e["terminal_trace"] for e in episodes
                 if e["outcome"]==outcome and len(e["terminal_trace"])>=2]
        if not windows:
            continue
        preceding=[w[-2] for w in windows]
        groups[outcome]=dict(
            episodes=len(windows),
            median_red_speed_mps=float(np.median([r["red_speed_mps"] for r in preceding])),
            median_requested_v_mps=float(np.median([r["clipped_twist"][0] for r in preceding])),
            median_applied_v_mps=float(np.median([r["motor_twist"][0] for r in preceding])),
            median_relative_closing_mps=float(np.median([r["closing_mps"] for r in preceding])),
            zero_hold_count=sum(r["hold_s"]==0 for r in preceding),
            fusion_valid_count=sum(r["fusion"] for r in preceding),
            front_20cm_warning_count=sum(any(r["min_front_m"]<.20 for r in w[:-1]) for w in windows))
    return groups


def physics_report(physical,reward):
    if physical:
        maps=physical["map_connectivity"]
        rows=physical["witnesses"]
        snap=max(max(r["spawn_grid_snap_m"]) for r in maps)
        lines=["# 物理可达性与奖励台架","",
               f"完整地图进行 {len(maps)} 个新种子的几何检查，其中 {sum(r['connected'] for r in maps)} 张地图两车起点位于同一可通分量。"
               f"栅格 {physical['grid_m']:.3f} m，按 {physical['footprint_inflation_m']:.3f} m 膨胀障碍，"
               f"起点投影到可通栅格的最大位移为 {snap:.3f} m。"
               "该检查覆盖静态几何连通性。动态捕获还要求满足转向、速度、制动和捕获持续时间。",
               "",
               "|诊断场景|回合|捕获|碰撞|超时|结局|","|---|---:|---:|---:|---:|---|"]
        for task in TASKS:
            s=physical["outcomes"][task]
            lines.append(f"|{task}|{sum(s.values())}|{s.get('capture',0)}|{s.get('red_collision',0)+s.get('target_contact',0)}|{s.get('timeout',0)}|{s}|")
        full=[e for e in rows if e["task"]=="dynamic_full"]
        speeds=[x["blue_speed_mps"] for e in full for x in e["trace"]]
        failed=[e["trace"][-2] for e in full if e["outcome"]=="target_contact"]
        lines+=["","可达性见证使用真值导航和测量，仅在独立诊断中通过原动作接口驱动 MuJoCo。"
            "成功回合证明存在满足原捕获及碰撞条件的物理轨迹。失败回合不能证明无解。正式 PPO 不获得此信息或控制逻辑。",
            f"完整场景见证中蓝车实测速率 P50/P95/峰值为 {np.median(speeds):.3f}/{np.quantile(speeds,.95):.3f}/{max(speeds):.3f} m/s。",
            "","|红车归一化指令|初始实测 m/s|5%响应 s|停至0.02 m/s s|位移 m|","|---:|---:|---:|---:|---:|"]
        for r in physical["braking"]:
            lines.append(f"|{r['action']:.2f}|{r['peak_speed_mps']:.3f}|{r['response_s']:.2f}|{r['stop_s']:.2f}|{r['stop_m']:.3f}|")
        if failed:
            lines+=["",f"见证的 {len(failed)} 次蓝车接触前一拍闭合速度为 "
                      + "、".join(f"{r['closing_mps']:.3f}" for r in failed)
                      +" m/s。正迎面的一阶近似下，蓝车沿连线接近若达到 0.215 m/s，"
                      "再叠加规定红车推进大于 0.035 m/s 就不能同时满足 0.25 m/s 的闭合上限。"
                      "需要相对方向变化，或等待目标结束这种运动状态。几何连通不能消除这一限制。"]
        turns=maybe("turn_braking.json")
        if turns:
            pure=[r for r in turns["rows"] if r["action"][0]==0.]
            arc=[r for r in turns["rows"] if r["action"][0]!=0.]
            lines+=["",f"转向台架纯转动残余扫掠最大 {max(r['angular_sweep_rad'] for r in pure):.3f} rad。"
                        f"45%线速与45%角速的弧线停稳残余扫掠最大 {max(r['angular_sweep_rad'] for r in arc):.3f} rad，"
                        f"最大平移 {max(r['translation_m'] for r in arc):.3f} m。逐拍数据见 turn_braking.json。"]
        lines+=["","真实底盘制动及轮速仍为 PENDING_REAL。"]
    else:
        lines=["# 物理可达性与奖励台架"]
    if reward:
        lines+=["","## 捕获与奖励台架","",
                "锁定捕获区间 0.20–0.34 m，闭合速度上限 0.25 m/s，红车推进贡献大于 0.035 m/s，并连续满足 0.30 s。"
                "奖励进展使用红车自身引起的距离变化。区间内持续向目标行驶可得到正进展奖励，即使过快导致持续时间清零。"
                "动力学及终止判据按当前锁定环境运行。",
                "",
                "|红车 m/s|蓝车 m/s|蓝车航向|结局|保持峰值 s|过快仍有进展奖励步|",
                "|---:|---:|---:|---|---:|---:|"]
        for r in reward["fixtures"]:
            lines.append(f"|{r['red_command_mps']:.2f}|{r['blue_command_mps']:.2f}|{r['blue_heading_deg']:.0f}°|"
                f"{r['outcome']}|{r['max_hold_s']:.2f}|{r['positive_progress_but_too_fast']}|")
    emit("PHYSICAL_REACHABILITY.md","\n".join(lines))


def sensor_report(fusion,mono):
    lines=["# 融合残留误判与单目测距",""]
    if fusion:
        old=fusion["old_cases"]
        d=fusion["new_counts"]
        lines+=["## 残留误判专项","",f"复现 {len(old)} 个错误有效步、{fusion['previous_trace_unique_pairs']} 个配对。"
            f"所选簇点按真值来源分为 {fusion['selected_point_counts']}。"
            "簇点次数包含重复控制拍，点身份只在离线分析使用。",
            f"12 个新开发回合中，共 {d['steps']} 步、{d['valid']} 步融合有效，"
            f"{d.get('accepted_no_blue_return',0)} 步所用扫描圈无有效蓝车回波。"
            "采用冻结 v1.4 策略在关闭 Shield 的仿真中复跑，目标身份没有作为策略输入。",
            f"残留误判的置信度中位数 {np.median([r['confidence'] for r in old]):.3f}，"
            f"相机年龄中位数 {np.median([r['camera_age_s'] for r in old]):.3f} s。"
            "静态返回落入视觉与深度约束仍会骗过融合。缩小时间窗口本身不能识别回波来源。"]
    if mono:
        lines+=["","## 单目盒高与独立被动标记","",
            "原蓝车帽形/尺寸保持原样，盒高使用 Fast Sensor Mode 清晰帧，各退化条件复用同一盒高读数。"
            "60 mm ArUco 使用独立合成透视图、"
            "锁定分辨率和 IPPE 方形 PnP。合成图没有汽车模型材质、真实曝光、照明、真实畸变等影响。"
            "里程计、双车捕获和正式 Actor 都未使用候选单目范围。盒高误差相对于原蓝车标识中心深度，标记误差相对于标签平面深度。",
            "",
            "|条件|名义位姿|标记成功|标记绝对误差中位 m|清晰盒高成功|原盒高误差中位 m|",
            "|---|---:|---:|---:|---:|---:|"]
        for name,r in mono["statistics"].items():
            a=r["passive_tag_absolute_depth_error_m"]["median"]
            b=r["existing_box_absolute_depth_error_m"]["median"]
            lines.append(f"|{name}|{r['views']}|{r['passive_tag_found']}|{f'{a:.3f}' if a is not None else '—'}|"
                         f"{r['existing_box_found']}|{f'{b:.3f}' if b is not None else '—'}|")
        lines+=["","尽管标记命中后的近距误差较小，成功率仍不足以作为唯一距离传感源。遮挡、投影过窄和距离会导致不可用，实际性能尚待实车校准。"]
    emit("PERCEPTION_DIAGNOSIS.md","\n".join(lines))


def learning():
    runs=[]
    pooled={}
    bottlenecks={}
    geometry=maybe("development_geometry.json")
    for task in TASKS:
        completed=[]
        trace_folders=[]
        for seed in TRAIN_SEEDS:
            root=OUT/"runs"/f"{task}_{seed}"
            if not (root/"history.json").is_file():
                continue
            history=read(root/"history.json")
            runs.append(dict(task=task,seed=seed,history=history,done=(root/"done.json").is_file()))
            if (root/"done.json").is_file():
                completed.append(read(root/f"step_{TOTAL:07d}"/"dev.json")["episodes"])
                trace_folders.append(root/f"step_{TOTAL:07d}"/"trace")
        if completed:
            flat=[e for r in completed for e in r]
            pooled[task]=summarize(flat)
            terminal=[e["terminal_trace"][-2] for e in flat if e["collision"] and len(e["terminal_trace"])>=2]
            bottlenecks[task]=dict(no_capture_window=sum(e["near_steps"]==0 for e in flat),
                no_camera=sum(e["vision"]==0 for e in flat),
                has_camera_no_fusion=sum(e["vision"]>0 and not e["fusion"] for e in flat),
                timeouts_without_window=sum(e["outcome"]=="timeout" and e["near_steps"]==0 for e in flat),
                collisions_with_hold_already_reset=sum(r["hold_s"]==0 for r in terminal),
                collisions_median_preterminal_speed_mps=float(np.median([r["red_speed_mps"] for r in terminal]))
                    if terminal else None)
            acquisition={"camera":[],"fusion":[]}
            for folder in trace_folders:
                for seed in DEV:
                    first={}
                    with gzip.open(folder/f"{seed}.jsonl.gz","rt",encoding="utf-8") as stream:
                        for line in stream:
                            row=json.loads(line)
                            for key in acquisition:
                                if row[key] and key not in first:
                                    first[key]=row["time_s"]
                            if len(first)==len(acquisition):
                                break
                    for key,value in first.items():
                        acquisition[key].append(value)
            bottlenecks[task]["first_acquisition"]={
                key:dict(episodes=len(values),median_s=float(np.median(values)) if values else None)
                for key,values in acquisition.items()}
            bottlenecks[task]["terminal_collision_metrics"]=terminal_collision_metrics(flat)
            if geometry:
                geometry_by_seed={row["seed"]:row for row in geometry["rows"][task]}
                split={}
                for name,clear in (("clear",True),("blocked",False)):
                    members=[e for e in flat if geometry_by_seed[e["seed"]]["direct_center_path_clear"]==clear]
                    split[name]=dict(episodes=len(members),capture=sum(e["outcome"]=="capture" for e in members),
                                     collisions=sum(e["collision"] for e in members),
                                     never_entered_capture_window=sum(e["near_steps"]==0 for e in members))
                bottlenecks[task]["initial_center_corridor"]=split
    columns=["|阶段|局数|捕获|碰撞|蓝车接触|超时|最小距离 m|相机有效|融合有效|从未融合|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task,s in pooled.items():
        frac=s["step_fractions"]
        columns.append(f"|{task}|{s['episodes']}|{s['capture']}|{s['collisions']}|"
                       f"{s['outcomes'].get('target_contact',0)}|{s['outcomes'].get('timeout',0)}|"
                       f"{s['mean_min_distance_m']:.3f}|{frac['vision']:.1%}|{frac['fusion']:.1%}|{s['never_fusion']}|")
    lines=["# 五类基础任务等预算学习诊断","",
           "每类单独从随机权重训练，无参数续接。相同 Standard PPO、原奖励与 40/2 维接口。"
           "两组训练 seed，各四 worker。五类任务同一随机初始化种子，动态与静止在相同地图密度下配对。"
           "静止任务仅在自己的环境层停止蓝车指令并绕过有意停车的卡滞终止。完整任务逐拍校验保持原任务行为。",
           "",
           f"每 run 正式诊断预算 {TOTAL} 步。当前已评估采样步数 {sum(r['history'][-1]['steps'] for r in runs)}。"
           "基线及中间四局与最终十二局中前四局配对，可用于趋势。完整最终评价用每种策略 12 个开发 seed。",
           "",*columns,"","## 动作、捕获窗口和奖励",""]
    visibility=maybe("visibility_probe.json")
    if geometry and visibility:
        lines+=["","|任务|初始中心直线受阻（12局）|复位瞬间可检测|静止红车2 s内相机／融合获取|",
                "|---|---:|---:|---:|"]
        for task in TASKS:
            m=geometry["rows"][task]
            v=visibility["rows"][task]
            lines.append(f"|{task}|{sum(not s['direct_center_path_clear'] for s in m)}|"
                         f"{sum(s['visually_detectable_at_reset'] for s in v)}|"
                         f"{sum(s['first_camera_s'] is not None for s in v)}/{sum(s['first_fusion_s'] is not None for s in v)}|")
        lines+=["","相同障碍密度下静止与动态两组的地图和出生位姿逐种子相同。"
                "不同密度共享随机种子，各自进行合法出生筛选。单障碍组只有少数初始直线受阻，结论按这些实际覆盖解释。",""]
    if geometry and pooled:
        lines+=["|任务|初始直线通畅捕获／碰撞／总局|初始直线受阻捕获／碰撞／总局|",
                "|---|---:|---:|"]
        for task in pooled:
            split=bottlenecks[task]["initial_center_corridor"]
            cells=["/".join(str(split[group][name]) for name in ("capture","collisions","episodes"))
                   for group in ("clear","blocked")]
            lines.append(f"|{task}|{'|'.join(cells)}|")
        lines+=["","此处只按复位中心连线分组。蓝车运动后视线与行驶路径可以变化。",""]
    for task,s in pooled.items():
        f=s["step_fractions"]
        b=bottlenecks[task]
        lines.append(f"- {task} 原始动作越界 {f['raw_saturation']:.1%}，轮速映射压缩 {f['mapped_saturation']:.1%}，"
            f"捕获距离窗口内 {s['near_steps']} 步，其中闭合过快 {s['near_fast_steps']}、自主推进不足 {s['near_no_own_motion']}。"
            f"{b['no_capture_window']} 局始终未进入距离窗口，{b['has_camera_no_fusion']} 局有相机方向但整局无融合。"
            f"回合均值奖励分量 { {k:round(v,3) for k,v in s['mean_reward_terms'].items()} }。")
    lines+=["","动作日志保留高斯均值、Box 裁剪后的物理指令、轮速约束后的指令和一拍延迟后实际下发。"
            "归一化尺度 0.48 m/s 与 3.0 rad/s。差速合成后两轮侧速度共同压缩，使峰值不超过仿真轮速对应的 0.576 m/s。"
            "障碍碰撞与蓝车接触仍采用原环境统计。逐步 gzip 文件保留距离、传感器位、帧龄、实际运动、奖励分量及捕获计时。"]
    if pooled:
        lines+=["","## 目标获取与重获","",
                "首次获取时间仅统计曾获取的回合。重获统计首次融合后持续至少 1 秒的失效段，"
                "包含回合结束前仍未重获的失效段。","",
                "|任务|曾获取视觉/融合回合|首次视觉/融合中位秒|≥1 s 重获/失效段|",
                "|---|---:|---:|---:|"]
        for task,s in pooled.items():
            a=bottlenecks[task]["first_acquisition"]
            lost,found=s["loss_reacquisition"]["1"]
            times="/".join(f"{a[key]['median_s']:.2f}" if a[key]["median_s"] is not None else "—"
                           for key in ("camera","fusion"))
            lines.append(f"|{task}|{a['camera']['episodes']}/{a['fusion']['episodes']}|{times}|{found}/{lost}|")
        lines+=["","## 碰撞前动作和感知","",
                "速度取终止前一拍的中位数。前扇区预警注明碰撞前 1 秒内读数曾小于 0.20 m 的回合数，"
                "扇区距离是测量值。","",
                "|任务／终止|局|红车速 m/s|请求／实际下发 v m/s|闭合 m/s|计时为零|融合有效|前扇区预警|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for task in pooled:
            for cause,group in bottlenecks[task]["terminal_collision_metrics"].items():
                lines.append(f"|{task}／{cause}|{group['episodes']}|{group['median_red_speed_mps']:.3f}|"
                             f"{group['median_requested_v_mps']:.3f}/{group['median_applied_v_mps']:.3f}|"
                             f"{group['median_relative_closing_mps']:.3f}|{group['zero_hold_count']}|"
                             f"{group['fusion_valid_count']}|{group['front_20cm_warning_count']}|")
    if len(pooled)==len(TASKS) and all(s["episodes"]==24 for s in pooled.values()):
        a=pooled["static_empty"]
        b=bottlenecks["static_empty"]
        lines+=["","## 阶段判读","",
                f"困难最早在静止空场出现。捕获 {a['capture']}/24，"
                f"{b['timeouts_without_window']} 局超时始终未进入距离窗口，"
                f"窗口内 {a['near_fast_steps']}/{a['near_steps']} 步闭合过快。"
                "静态台架可以按原判据捕获，学习轨迹同时暴露了目标获取、进入捕获区和速度匹配问题。","",
                "以下曲线统计用同一批四个开发种子，两个训练种子合计每格八局。"
                "最右一列使用每个策略全部十二个开发种子，可见训练种子波动。","",
                "|任务|随机策略捕获|8192 步捕获|16384 步捕获|最终分训练 seed 捕获|",
                "|---|---:|---:|---:|---:|"]
        for task in TASKS:
            task_runs=[r for r in runs if r["task"]==task]
            runs_by_step=[]
            for step in (0,TOTAL//2,TOTAL):
                wins=sum(sum(e["outcome"]=="capture" for e in read(
                            OUT/"runs"/f"{task}_{r['seed']}"/f"step_{step:07d}"/"dev.json")["episodes"][:4])
                         for r in task_runs)
                runs_by_step.append(f"{wins}/8")
            per_seed=", ".join(f"{r['history'][-1]['capture']}/12" for r in task_runs)
            lines.append(f"|{task}|{'|'.join(runs_by_step)}|{per_seed}|")
        lines+=["","等预算用于定位瓶颈。样本为两个训练种子，"
                "同密度静止和动态可配对解释，不同密度同时改变合法出生位姿。"
                "PPO-Lagrangian 应等到基本获取、接近与速度保持稳定后再评估。"]
    emit("LEARNING_DIAGNOSIS.md","\n".join(lines))
    if runs:
        fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
        for r in runs:
            name=f"{r['task']} · {r['seed']%1000}"
            folder=OUT/"runs"/f"{r['task']}_{r['seed']}"
            pairs=[]
            for h in r["history"]:
                n=h["steps"]
                e=read(folder/f"step_{n:07d}"/"dev.json")["episodes"][:4]
                s=summarize(e)
                pairs.append((n,s["capture"]/len(e),s["mean_min_distance_m"]))
            ax[0].plot([x[0] for x in pairs],[x[1] for x in pairs],"o-",label=name)
            ax[1].plot([x[0] for x in pairs],[x[2] for x in pairs],"o-",label=name)
        ax[0].set_ylabel("Capture rate (paired 4 development seeds)")
        ax[1].set_ylabel("Mean nearest target distance (m)")
        ax[1].set_xlabel("PPO environment transitions")
        ax[0].legend(ncol=2,fontsize=8)
        for a in ax:
            a.grid(alpha=.3)
        fig.savefig(OUT/"learning_curves.png",dpi=155)
        plt.close(fig)
    return runs,pooled,bottlenecks


def main():
    p,r,f,m,v=(maybe(n) for n in ("physics.json","reward_probe.json","fusion_audit.json","monocular.json","version_verification.json"))
    physics_report(p,r)
    sensor_report(f,m)
    runs,pooled,bottlenecks=learning()
    save(OUT/"summary.json",dict(version_verification=v,hardware_lock_sha256=freeze(),
        physical_outcomes=p["outcomes"] if p else None,monocular=m["statistics"] if m else None,
        fusion_new_counts=f["new_counts"] if f else None,diagnostic_sampled_steps=sum(x["history"][-1]["steps"] for x in runs),
        completed_runs=sum(x["done"] for x in runs),runs=runs,final_development=pooled,
        learning_bottlenecks=bottlenecks,holdout_used=False))


if __name__=="__main__":
    main()
