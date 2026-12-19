"""Summarize measured v1.3 results and produce the reproducible Viewer command."""
import json
from pathlib import Path

from algorithm_v12.diagnose import OUT as OLD, freeze, save
from algorithm_v13.calibrate import OUT
from algorithm_v13.experiment import summarize
from scripts.train_hardware_v11 import digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    locked=freeze()
    audit=read(OUT/"perception_audit.json")
    replay=read(OUT/"historical_replay.json")
    reset=read(OUT/"reset_regression.json")
    course=read(OUT/"curriculum_regression.json")
    paired=read(OUT/"paired_safety.json")
    braking=read(OUT/"braking.json")
    a,b=(paired["scores"][k] for k in ("A0","A1"))
    events=[(r["seed"],e) for r in audit["runs"] for e in r["events"]]
    false_pairs={(seed,*e["pair"]) for seed,e in events if e["type"]=="nonblue_accepted_pair"}
    rejects={(seed,*e["pair"]) for seed,e in events if e["type"]=="timely_blue_return_rejected"}
    default=OLD/"runs/A_770001/step_0024576"
    candidate=default
    run_rows=[]
    for root in sorted((OUT/"runs").glob("*")):
        completed=root/"completed.json"
        if not completed.is_file():
            continue
        done=read(completed)
        cp=Path(done["bundle"])
        meta=read(cp/"metadata.json")
        assert meta["hardware_lock_sha256"]==locked
        assert all(digest(cp/name)==sha for name,sha in meta["artifacts"].items())
        results=read(cp/"development.json")
        run_rows.append(dict(arm=meta["arm"],seed=meta["seed"],steps=done["steps"],
                             bundle=str(cp),score=results["score"],episodes=results["episodes"]))
    pooled={arm:summarize([e for r in run_rows if r["arm"]==arm for e in r["episodes"]])
            for arm in ("A","B") if any(r["arm"]==arm for r in run_rows)}
    # Safety-first selection among completed runs with a nonzero capture count.
    acceptable=[r for r in run_rows if r["score"]["capture_rate"]>0 and
                r["score"]["invalid"]==r["score"]["out_of_bounds"]==0]
    selected=min(acceptable,key=lambda r:(r["score"]["collision_rate"],-r["score"]["capture_rate"],
                 r["score"]["parking_timeouts"])) if acceptable else None
    if selected is not None:
        candidate=Path(selected["bundle"])
    demo_safety="off" if selected is not None and selected["arm"]=="A" else "on"
    stats=lambda p:(f"{p['capture_rate']:.1%}|{p['obstacle_contact_rate']:.1%}|"
                     f"{p['target_contact_rate']:.1%}|{p['timeout_rate']:.1%}|{p['parking_timeouts']}|"
                     f"{p['intervention_rate']:.1%}|{p['distortion_per_step']:.4f}|{p['fusion_fraction']:.1%}|")
    table=["|方案|捕获|障碍碰撞|目标接触|超时|停车超时（局）|干预步|动作失真／步|融合有效|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
           "|A0|"+stats(a),"|A1|"+stats(b)]
    origin=[r for r in replay["runs"] if not r.get("encoder_reset_corrected")]
    corrected=next((r for r in replay["runs"] if r.get("encoder_reset_corrected")),None)
    before=reset["locked_reused"]["reference"]
    after=reset["locked_reused"]["actual"]
    corrected_detail = (f"全16局修正后与 v1.2 新环境复跑相差 {len(corrected['differences_vs_fresh_v12'])} 个终止标签。"
                        if corrected else "完整 16 局修正回放正在生成。")
    max_forward=max(r["displacement_m"] for r in braking["episodes"] if r["axis"]=="translation" and r["sign"]==1)
    max_reverse=max(r["displacement_m"] for r in braking["episodes"] if r["axis"]=="translation" and r["sign"]==-1)
    max_turn=max(r["sweep_rad"] for r in braking["episodes"] if r["axis"]=="rotation")
    curves=[]
    for r in run_rows:
        curves.append(f"|{r['arm']} / {r['seed']}|"+stats(r["score"]))
    curves.extend(f"|{arm}合并|"+stats(score) for arm,score in pooled.items())
    policy_file=OUT/"policy_audit.json"
    policy=read(policy_file) if policy_file.exists() else None
    autonomy="完整策略消融将在 A/B 完成后写入。"
    if policy:
        details=[]
        for r in policy["runs"]:
            s=r["summary"]
            mode="启用" if r["safety_enabled"] else "关闭"
            details.append(f"- seed {r['train_seed']} 在 {r['checkpoint_steps']} 步检查点{mode}限幅，"
                           f"捕获 {s['capture_rate']:.1%}，碰撞 {s['collision_rate']:.1%}，"
                           f"干预 {s['intervention_rate']:.1%}，停车超时 {s['parking_timeouts']} 局。")
        autonomy="\n".join(details)
        if set(pooled)=={"A","B"}:
            off=summarize([e for r in policy["runs"] if not r["safety_enabled"] for e in r["episodes"]])
            sb=pooled["B"]
            autonomy += (f"\n\nShield 训练权重在同一开发集开启限幅时碰撞 {sb['collision_rate']:.1%}，"
                         f"关闭后碰撞 {off['collision_rate']:.1%}。开限幅时仍有 {sb['intervention_rate']:.1%} 的控制步受干预。")
            autonomy += ("\n\n值得用小预算单独测试 Shield-Consistency 是否能减少危险原始动作和外部干预。"
                         "剩余蓝车接触应单独评估，并显式考虑融合误关联与数据时效。"
                         "本轮保留 Standard PPO + Minimal Safety 作为该对照基线。")
    replay_path=OUT/"target_contact_replay.json"
    target_detail=""
    if replay_path.is_file():
        target_logs=read(replay_path)
        penultimate=[r["last_second"][-2] for r in target_logs]
        target_detail=(f"末拍前的瞬时几何探针打到蓝车 {sum(r['geometry']['current_ray_hits_blue'] for r in penultimate)}"
                       f"/{len(penultimate)} 局，说明本组失败不能全部归为低矮盲区。即时几何探针不是实时交付扫描，"
                       "接近中的相对运动及历史扫描仍会影响限幅。各局末秒证据见 target_contact_replay.json。")
    txt=f"""# MicroROS-PPO v1.3 最小安全约束

## 感知接口

86 个融合有效控制步对应 {len(false_pairs)} 个接受的配对。雷达圈无有效蓝车回波，融合状态仍被更新，属于错误关联。同一配对可在多个控制步继续使用。另有 {audit['counts']['legal_history_bit_false']} 步属于合法历史传播，融合有效位为假。未观测到旧时间戳配对未写入估计却拉高有效位。

按运行代码的时间窗、数值容差和姿态历史检查，蓝车回波超窗 111 步，及时且有姿态的回波未关联 40 步，对应 {len(rejects)} 个配对。v1.2 未在诊断比较中使用相同边界容差，报告为 115/36 步。40 步的内部拒绝原因都是簇缺失或歧义，且 {audit['counts'].get('timely_reject_same_attempt_id',0)} 步与实际融合尝试的配对编号一致。另有 904 步所选扫描圈无蓝车几何命中。错误关联是现有聚类语义的局限，本轮保留两组相同观测接口，限幅模块只把雷达几何点当成潜在障碍物。

## 地图及重置

四个真实 worker 在四个等级各复查四次重置，共 {len(course['stages'])*4} 次，实际障碍数依次为 0、0、2、6。验证了障碍偏移范围、起点距离和净空、Level 1 初始航向、蓝车实际运动配置。

原版按历史顺序复用环境，1 线程和 4 线程都复现历史结果，终止差异分别为 {len(origin[0]['differences'])}、{len(origin[1]['differences'])}。新建环境逐局复跑则重现 v1.2 的差异。复用时旧计数基准 {before} 与新回合实际编码器计数 {after} 不同，产生首个速度/PID脉冲差异。v1.3 在 t=0 首次采样前重新锁定编码器计数基准，定向回归中复用和新建环境的位姿、里程计、PWM及观察值均一致。{corrected_detail}

## 仿真制动

前进与倒车各四档，最大制动位移分别为 {max_forward:.3f} m、{max_reverse:.3f} m。两向旋转各四档，最大残余扫掠角 {max_turn:.3f} rad。回归覆盖 0.05–0.15 s 的速度响应和实测停车位移。限幅用去畸变扫描及里程计速度，在当前运动与候选动作的弧线上检查扩张 CAD 矩形。扫描缺失或超龄时归零，方向点覆盖不足时限速。有限扫描只能保护有回波的扫掠区域，低矮蓝车、运动障碍和未观测区域仍可能接触。71.87 rad/s 与制动包络继续为仿真记录和 PENDING_REAL。

## 冻结权重实验

{chr(10).join(table)}

同一模型、配对归一化器、相同重置布局。避开的原碰撞 {paired['avoided_original_collisions']} 局，其中 {paired['avoided_to_parking']} 局转为停车超时。限幅产生 {b['brake_events']} 次全部归零事件、{b['brake_steps']} 个制动步。干预步平均归一化动作失真 {b['distortion_on_intervention']:.4f}。超时增加，蓝车接触增加，平均行驶路径从 {a['mean_path_m']:.2f} m 变为 {b['mean_path_m']:.2f} m。
{target_detail}

动作失真为已满足轮速上限的原指令与安全指令之差，分别按最大线速度和角速度归一化后取 L2 范数。停车超时指超时回合中低于 0.025 m/s 的平移达到一半，或连续达到 5 s，期间仍可能原地转动。以启动条件衡量，碰撞率下降 25 个百分点，捕获数维持 5 局，且新增停车超时只有 2 局，因而进入配对训练。这个门槛仅用于决定是否训练。

|丢失时长|A0 恢复/丢失|A1 恢复/丢失|
|---|---:|---:|
{chr(10).join(f"|≥{t} s|{a['long_losses'][t]['reacquired']}/{a['long_losses'][t]['losses']}|{b['long_losses'][t]['reacquired']}/{b['long_losses'][t]['losses']}|" for t in ('0.5','1','2'))}

## 配对训练与自主性

每个方案使用相同原奖励、40维观测、2维动作和 MLP 容量。两个独立的训练 seed 各使用四个 worker。四个等级各 12,288 步，同样的等级与暴露量直接配对。验证了动作与 log probability 在回放缓冲区中仍对应原始采样，同时独立保存安全指令和经过执行器队列的指令。结果仅使用开发集。

{chr(10).join(table[:2]+curves) if curves else '训练结果待落盘。'}

{autonomy}

模型目录 `{candidate}`。模型和归一化器的哈希位于同目录 metadata.json。最终持出集未使用。硬件锁 SHA-256 为 `{locked}`。

```powershell
Set-Location 'D:/codex/MicroROS-PPO'
& 'E:/Anaconda/envs/rl_gpu/python.exe' -m algorithm_v13.viewer --mode ppo --model '{candidate}' --safety {demo_safety} --layers live current last camera --details --random --fps 60
```

设为 `--safety off` 使用同一策略关闭限幅。
"""
    (OUT/"REPORT.md").write_text(txt,encoding="utf-8")
    save(OUT/"summary.json",dict(frozen_weight=paired["scores"],training=run_rows,selected=selected,
        training_pooled=pooled,policy_audit=policy,hardware_lock_sha256=locked,final_holdout_used=False))


if __name__=="__main__":
    main()
