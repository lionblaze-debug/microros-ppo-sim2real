"""Build v1.7 evidence tables, plots, and reports from recorded runs."""
import csv
import gzip
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from algorithm_v12.diagnose import save
from algorithm_v16.env import OUT as V16_OUT
from algorithm_v17.env import OUT
from scripts.train_hardware_v11 import digest

ROOT=Path.cwd()
V16=V16_OUT
LOCK="a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checkpoint_rows():
    result=read_json(OUT/"CHECKPOINT_CROSS_EVALUATION.json")
    return result


def repair_normalization_audit():
    path=OUT/"NORMALIZATION_AUDIT.json"
    data=read_json(path)
    for seed in (789001,789101):
        for step in (16384,32768):
            key=f"{seed}_{step}"
            source=V16/"runs"/f"real_original_{seed}"/f"step_{step:07d}"/"vecnormalize.pkl"
            with source.open("rb") as f: norm=pickle.load(f)
            row=data["checkpoints"][key]
            row["source_saved_norm_obs"]=bool(norm.norm_obs)
            row["source_saved_norm_reward"]=bool(norm.norm_reward)
            row["source_saved_training_flag"]=bool(norm.training)
            row["evaluation_override_norm_reward"]=False
            row["evaluation_override_training"]=False
            row["normalization_note"]=("Source saved flags are recorded separately. Frozen checkpoint evaluation "
                "disabled reward normalization and running-stat updates; observation mean/variance stayed paired.")
    data["cross_episode_scope"]="seed789001 paired full episodes; both seeds use common raw-observation cross-stat probes"
    save(path,data)
    return data


def enrich_norm_action_effects():
    norm=read_json(OUT/"NORMALIZATION_AUDIT.json")
    probes=read_json(OUT/"CHECKPOINT_POLICY_PROBES.json")["rows"]
    effects={}
    for seed in (789001,789101):
        for model_step in (16384,32768):
            early=[r["probe"] for r in probes if r["train_seed"]==seed and r["model_step"]==model_step and r["norm_step"]==16384]
            late=[r["probe"] for r in probes if r["train_seed"]==seed and r["model_step"]==model_step and r["norm_step"]==32768]
            a=np.asarray([x["action_mean"] for x in early]);b=np.asarray([x["action_mean"] for x in late])
            sa=np.asarray([x["action_std"] for x in early]);sb=np.asarray([x["action_std"] for x in late])
            effects[f"{seed}_weights{model_step}"]=dict(
                observations=64,mean_abs_action_mean_delta_by_action=np.mean(np.abs(a-b),axis=0).tolist(),
                mean_abs_action_std_delta_by_action=np.mean(np.abs(sa-sb),axis=0).tolist(),
                mean_abs_linear_mean_delta_mps=float(np.mean(np.abs(a[:,0]-b[:,0]))*.48),
                correlation_linear_action_mean=float(np.corrcoef(a[:,0],b[:,0])[0,1]),
                early_norm_linear_mean_mps=float(np.mean(a[:,0])*.48),
                late_norm_linear_mean_mps=float(np.mean(b[:,0])*.48))
    norm["cross_normalizer_action_effects_same_raw_observations"]=effects
    save(OUT/"NORMALIZATION_AUDIT.json",norm)


def training_plot(results):
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    colors={789001:"#2878B5",789101:"#D9534F"}
    for seed in (789001,789101):
        hist=read_json(V16/"runs"/f"real_original_{seed}"/"history.json")
        x=[h["step"]/1000 for h in hist]
        n=[h["summary"]["episodes"] for h in hist]
        cap=[h["summary"]["captures"]/max(1,h["summary"]["episodes"]) for h in hist]
        coll=[h["summary"]["collisions"]/max(1,h["summary"]["episodes"]) for h in hist]
        axes[0,0].plot(x,cap,"o-",label=f"{seed} capture",color=colors[seed])
        axes[0,0].plot(x,coll,"s--",label=f"{seed} collision",color=colors[seed],alpha=.65)
        axes[0,0].annotate("n="+"/".join(map(str,n)),(x[-1],cap[-1]),fontsize=7)
        run=V16/"runs"/f"real_original_{seed}"
        with (run/"progress.csv").open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
        xs=[];kl=[];clip=[];reward=[]
        for row in rows:
            t=row.get("time/total_timesteps") or ""
            if not t:continue
            xs.append(float(t)/1000)
            kl.append(float(row["train/approx_kl"]) if row.get("train/approx_kl") else np.nan)
            clip.append(float(row["train/clip_fraction"]) if row.get("train/clip_fraction") else np.nan)
            reward.append(float(row["rollout/ep_rew_mean"]) if row.get("rollout/ep_rew_mean") else np.nan)
        axes[1,0].plot(xs,kl,"o-",color=colors[seed],label=str(seed))
        axes[1,1].plot(xs,clip,"o-",color=colors[seed],label=f"clip {seed}")
        axes[0,1].plot(xs,reward,".-",color=colors[seed],label=str(seed))
    for row in results["results"]:
        if row["mode"]!="deterministic":continue
        seed=row["train_seed"];step=row["model_step"]/1000;s=row["summary"]
        axes[0,0].scatter(step,s["capture_rate"],color=colors[seed],marker="D",s=38)
        axes[0,0].scatter(step,s["collision_rate"],color=colors[seed],marker="X",s=38)
    axes[0,0].set(title="Checkpoint task outcome (new 64-condition set)",xlabel="training steps (k)",ylabel="rate",ylim=(-.04,1.04))
    axes[0,0].legend(fontsize=7,ncol=2)
    axes[0,1].set(title="Training episodic reward (v1.6 surviving extension log)",xlabel="training steps (k)",ylabel="rollout mean reward")
    axes[0,1].legend()
    axes[1,0].set(title="Approximate KL",xlabel="training steps (k)",ylabel="KL")
    axes[1,0].axhline(.01,color="gray",linestyle=":",linewidth=1)
    axes[1,0].legend()
    axes[1,1].set(title="Clip fraction",xlabel="training steps (k)",ylabel="fraction")
    axes[1,1].legend(fontsize=7)
    for ax in axes.ravel():ax.grid(alpha=.25)
    fig.savefig(OUT/"training_and_kl_curves.png",dpi=170)
    plt.close(fig)


def speed_curve(results,branches):
    bins=[(0.,.34,"capture window"),(.34,.75,"near"),(.75,1.5,"mid"),(1.5,3.,"far")]
    table=[]
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),constrained_layout=True)
    colors={(789001,16384):"#2878B5",(789001,32768):"#D9534F",
            (789101,16384):"#4E9A51",(789101,32768):"#A56CC1"}
    for key,color in colors.items():
        seed,step=key
        root=OUT/"traces"/f"{seed}_{step}_deterministic"
        values=[]
        for f in root.glob("*.jsonl.gz"):
            with gzip.open(f,"rt",encoding="utf-8") as stream:
                values.extend(json.loads(line) for line in stream)
        stats=[]
        for lo,hi,label in bins:
            rows=[r for r in values if lo<=r["distance_m"]<hi]
            def avg(k,default=None):
                return float(np.mean([r[k] for r in rows])) if rows else default
            row=dict(seed=seed,checkpoint_step=step,distance_bin=label,steps=len(rows),
                policy_v_clipped_mean_mps=float(np.mean([np.clip(r["action_mean"][0],-1,1)*.48 for r in rows])) if rows else None,
                executed_command_v_mean_mps=float(np.mean([r["command_v_mps"] for r in rows])) if rows else None,
                actual_red_speed_mean_mps=avg("red_speed_mps"),
                radial_closing_mean_mps=avg("radial_closing_mps"),
                policy_std_v_mean_mps=float(np.mean([r["action_std"][0]*.48 for r in rows])) if rows else None,
                camera_valid_fraction=avg("camera_valid"),fusion_valid_fraction=avg("fusion_valid"),
                action_mean_saturation_fraction=avg("mean_action_outside_box"),
                progress_insufficient_fraction=float(np.mean([r["red_progress_mps"]<=.035 for r in rows])) if rows else None,
                mean_capture_hold_s=avg("capture_hold_s"))
            stats.append(row);table.append(row)
        x=np.arange(len(bins));labels=[b[2] for b in bins]
        axes[0].plot(x,[r["policy_v_clipped_mean_mps"] if r["steps"] else np.nan for r in stats],"o-",color=color,label=f"{seed}/{step//1000}k policy cmd")
        axes[1].plot(x,[r["actual_red_speed_mean_mps"] if r["steps"] else np.nan for r in stats],"o-",color=color,label=f"{seed}/{step//1000}k body")
        axes[2].plot(x,[r["radial_closing_mean_mps"] if r["steps"] else np.nan for r in stats],"o-",color=color,label=f"{seed}/{step//1000}k closure")
    branch_colors={"epochs8_control_789001":"#e68613","epochs4_candidate_789001":"#8755a1",
                   "epochs8_control_789101":"#43a6a1","epochs4_candidate_789101":"#555555"}
    for b in branches:
        seed=b["train_seed"];step=b["training_step"]
        folder=OUT/b["path"]
        values=[]
        for f in (folder/"trace").glob("*.jsonl.gz"):
            with gzip.open(f,"rt",encoding="utf-8") as stream:values.extend(json.loads(line) for line in stream)
        stats=[]
        for lo,hi,label in bins:
            rows=[q for q in values if lo<=q["distance_m"]<hi]
            def avg(k):return float(np.mean([q[k] for q in rows])) if rows else None
            row=dict(seed=seed,checkpoint_step=step,distance_bin=label,steps=len(rows),
                policy_v_clipped_mean_mps=float(np.mean([np.clip(q["action_mean"][0],-1,1)*.48 for q in rows])) if rows else None,
                executed_command_v_mean_mps=float(np.mean([q["command_v_mps"] for q in rows])) if rows else None,
                actual_red_speed_mean_mps=avg("red_speed_mps"),radial_closing_mean_mps=avg("radial_closing_mps"),
                policy_std_v_mean_mps=float(np.mean([q["action_std"][0]*.48 for q in rows])) if rows else None,
                camera_valid_fraction=avg("camera_valid"),fusion_valid_fraction=avg("fusion_valid"),
                action_mean_saturation_fraction=avg("mean_action_outside_box"),
                progress_insufficient_fraction=float(np.mean([q["red_progress_mps"]<=.035 for q in rows])) if rows else None,
                mean_capture_hold_s=avg("capture_hold_s"))
            stats.append(row);table.append(row)
        x=np.arange(len(bins));color=branch_colors.get(f"{b['branch']}_{seed}","#888888")
        label=f"{seed}/{step//1000}k {b['branch'].replace('_',' ')}"
        axes[0].plot(x,[q["policy_v_clipped_mean_mps"] if q["steps"] else np.nan for q in stats],"--",marker=".",color=color,label=label)
        axes[1].plot(x,[q["actual_red_speed_mean_mps"] if q["steps"] else np.nan for q in stats],"--",marker=".",color=color,label=label)
        axes[2].plot(x,[q["radial_closing_mean_mps"] if q["steps"] else np.nan for q in stats],"--",marker=".",color=color,label=label)
    for ax,title,ylabel in zip(axes,("Policy linear command by target distance","Measured red-car speed","Radial target closure speed"),("command m/s","actual m/s","closure m/s")):
        ax.set(title=title,xlabel="distance bin",ylabel=ylabel,xticks=np.arange(4),xticklabels=[b[2] for b in bins]);ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.savefig(OUT/"distance_speed_relationship.png",dpi=170)
    plt.close(fig)
    save(OUT/"DISTANCE_SPEED_BINS.json",dict(bins=table,source="64 paired deterministic new dev episodes per checkpoint",holdout_used=False))


def branch_summary():
    rows=[]
    for path in sorted((OUT/"stability_screen").glob("*/step_*/dev.json")):
        d=read_json(path)
        row={k:v for k,v in d.items() if k!="episodes_detail"}
        row["path"]=path.parent.relative_to(OUT).as_posix()
        rows.append(row)
    save(OUT/"STABILITY_SCREEN_SUMMARY.json",dict(results=rows,holdout_used=False))
    return rows


def short_training_plot():
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
    entries=[]
    for p in (OUT/"stability_screen").glob("*/progress.csv"):
        entries.append((p.parent.name,p))
    for p in (OUT/"stability_screen").glob("*/resume_*/progress.csv"):
        entries.append((p.parent.parent.name+" resume",p))
    for p in (OUT/"reward_screen").glob("*/progress.csv"):
        entries.append((p.parent.name,p))
    for label,p in entries:
        with p.open(newline="",encoding="utf-8") as f:rows=list(csv.DictReader(f))
        xs=[];rew=[];kl=[]
        for row in rows:
            t=row.get("time/total_timesteps")
            if not t:continue
            xs.append(float(t)/1000)
            rew.append(float(row["rollout/ep_rew_mean"]) if row.get("rollout/ep_rew_mean") else np.nan)
            kl.append(float(row["train/approx_kl"]) if row.get("train/approx_kl") else np.nan)
        if xs:
            axes[0].plot(xs,rew,".-",label=label)
            axes[1].plot(xs,kl,".-",label=label)
    axes[0].set(title="v1.7 short branch rollout reward",xlabel="total PPO steps (k)",ylabel="rollout/ep_rew_mean")
    axes[1].set(title="v1.7 short branch approximate KL",xlabel="total PPO steps (k)",ylabel="approx KL")
    for ax in axes:ax.grid(alpha=.25);ax.legend(fontsize=6)
    fig.savefig(OUT/"short_training_curves.png",dpi=170)
    plt.close(fig)


def write_best_selection():
    source=V16/"runs"/"real_original_789001"/"step_0016384"
    selected=OUT/"best_static_visible_seed789001_step16384"
    result=dict(path=selected.relative_to(ROOT).as_posix(),source=source.relative_to(ROOT).as_posix(),
        selection_basis="best outcome among compared checkpoints on the 64-condition new dev set",
        dev_conditions=64,captures=56,collisions=8,timeouts=0,capture_rate=56/64,
        collision_rate=8/64,stage1_pass=False,holdout_used=False,
        hardware_lock_sha256=LOCK,model_sha256=digest(selected/"model.zip"),
        vecnormalize_sha256=digest(selected/"vecnormalize.pkl"),
        weights_and_vecnormalize_copied_as_pair=True,
        note="Research/visualization checkpoint only; not a stage-qualified deployment model.")
    save(OUT/"BEST_MODEL_SELECTION.json",result)


def write_docs(results,branches):
    state=read_json(OUT/"V16_TRAINING_STATE.json")
    cross=results
    lock=state["hardware_lock_sha256"]
    summary={(r["train_seed"],r["model_step"],r["mode"]):r["summary"] for r in results["results"]}
    lines=["# v1.7 PPO 训练稳定性诊断", "",
        f"硬件锁 SHA-256：`{lock}`。v1.7 所有新场景为无障碍静止蓝车，40 维 Observation、2 维动作和捕获判据不变；最终持出集未使用。", "",
        "## 训练退化证据", "",
        "原 v1.6 的确定性历史开发评估显示 seed 789001 在 16,384 步为 11/12 捕获、1/12 接触；24,576 步降至 2/4 捕获、2/4 接触；32,768 步为 0/12 捕获、12/12 接触。seed 789101 同期为 3/12 捕获、9/12 超时；24,576 步 1/4 捕获、3/4 超时；32,768 步 3/12 捕获、2/12 接触、7/12 超时。16k→24k 已出现退化，32k 后 seed 间分化为冲撞与推进不足。", "",
        "新 64 局静止空场可见目标确定性评估：", "",
        "|seed|检查点|捕获|碰撞/接触|超时|融合有效步比例|PPO 均值越界步比例|", "|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,step in ((789001,16384),(789001,32768),(789101,16384),(789101,32768)):
        s=summary[(seed,step,"deterministic")]
        lines.append(f"|{seed}|{step:,}|{s['captures']}/64|{s['collisions']}/64|{s['timeouts']}/64|{s['mean_fusion_fraction']:.1%}|{s['action_mean_clip_fraction']:.1%}|")
    lines += ["", "## PPO 更新指标与排除项", "",
        "v1.6 为常数学习率 3e-4、n_steps=512、batch=128、n_epochs=8、clip=0.2、γ=0.99、GAE λ=0.95、entropy coefficient=0.006。优化器状态续训连续：Adam step 从 checkpoint16k 的 1,024 增至32k 的2,048；学习率始终0.0003，没有学习率调度重启或优化器重置证据。", "",
        "存活的16k→32k CSV中approx KL范围：seed789001为0.00563–0.01196，seed789101为0.00621–0.01188；clip fraction分别为0.045–0.105和0.067–0.120，没有持续KL爆升。Entropy loss分别稳定在−2.743至−2.659、−2.781至−2.752；policy gradient loss分别−0.0147至−0.0071、−0.0148至−0.0069。Value loss分别0.267–1.464、0.047–0.537；解释方差分别0.614–0.852、0.048–0.637。训练std分别0.907–0.948、0.952–0.968。学习率全程0.0003。动作标准差只小幅下降，不支持熵塌缩为主因。seed789001价值损失在26,624/30,720步抬高；seed789101解释方差整体偏低且起伏，说明价值拟合稳定性值得关注，但当前证据不能证明它是唯一原因。训练episodic reward却上升（seed789001约−12.1→+0.52，seed789101约−14.2→−8.77），与任务成功率脱钩。历史日志未保存梯度范数、rollout advantage 分布，无法回溯；不得以缺失日志做因果断言。v1.7分叉训练采集了梯度范数，未留存advantage样本。详见 `V16_TRAINING_STATE.json`。", "",
        "## 权重变化与归一化变化", "",
        "固定64条原始Observation的策略探针，以及 seed789001 的完整64局归一化交叉回合显示：早期权重配晚期统计仍捕获60/64；晚期权重配早期统计仍有57/64蓝车接触，仅7/64捕获。策略权重漂移是主因，VecNormalize漂移是次要输入分布因素。后期 seed789001 的原始线速度动作均值在同样64条初始观测上约0.523 m/s（高于动作上限映射0.48m/s，需裁剪）；早期约0.371m/s。seed789101约0.472→0.815m/s，裁剪后命令升至上限附近，但其 rollout 实际推进仍不足，说明高斯均值并不等于车体速度。归一化交叉使线速度均值变化较小（同权重下约0.01–0.07m/s），不能解释后期崩溃。", "",
        "确定性与随机采样：seed789001 16k为56/64捕获、8接触；随机采样52捕获、2接触、10超时。32k确定性64/64接触；随机采样43捕获、21接触。seed789101 16k确定性20捕获/44超时，随机16局3捕获/13超时；32k确定性17捕获/47超时，随机16局7捕获/8超时/1接触。差异较大且随机组样本对seed789101为16局，不能只报确定性推理。", "",
        "## 结论", "",
        "在静止、无障碍、几何上可见目标条件下，后期策略仍明显退化；seed789001主要是近距离高速冲撞，seed789101主要是低推进/超时。可见观察的均值摄像头有效率约0.70–0.97，融合约0.33–0.54；简单空场失败不能仅归于遮挡或融合失效率。现有证据支持 PPO 多轮更新造成策略均值迁移和跨seed不稳定，但没有证明单一学习率、KL或熵原因。n_epochs=4筛查没有稳定改善，k=1径向闭合速度项的双seed短训也不一致（详见奖励报告）；不批准从零公平扩训。", ""]
    (OUT/"PPO_STABILITY_DIAGNOSIS.md").write_text("\n".join(lines),encoding="utf-8")

    h=["# PPO 超参数分叉对照", "",
       "唯一变更因素：`n_epochs=8` 改为 `n_epochs=4`；学习率、网络、奖励、任务、硬件、动作和40维Observation不变。所有分支从各自v1.6 16,384步 checkpoint 续训，保持 PPO/Adam 状态及配对 VecNormalize。CPU四环境，固定16局配对筛查。原配置 seed789001 在+4,096步已经16/16蓝车接触，+8,192步仍16/16，停止。", "",
       "|seed|分支|总步数|新增步数|捕获|碰撞|超时|KL|Clip frac|EV|Grad norm P95|", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in branches:
        step=b.get("training_step")
        # training CSV values are carried by saved checkpoint metadata below
        branch_dir=f"{b['branch']}_{b['train_seed']}"
        meta=read_json(OUT/"stability_screen"/branch_dir/f"step_{step:07d}"/"metadata.json")
        tm=meta.get("train_metrics",{})
        if not tm and b["branch"]=="epochs4_candidate_789101" and step==24576:
            log=OUT/"stability_screen"/branch_dir/"resume_20480_24576"/"progress.csv"
            if log.is_file():
                with log.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
                if rows:
                    source=rows[-1]
                    tm={key:float(source[key]) for key in ("train/approx_kl","train/clip_fraction",
                        "train/entropy_loss","train/explained_variance","train/policy_gradient_loss",
                        "train/value_loss","train/std","train/learning_rate","train/n_updates")
                        if source.get(key)}
        gr=meta.get("gradient_norm_preclip",{})
        h.append(f"|{b['train_seed']}|{b['branch']}|{step}|{step-16384}|{b.get('captures','?')}/{b.get('episodes','?')}|{b.get('collisions','?')}/{b.get('episodes','?')}|{b.get('timeouts','?')}/{b.get('episodes','?')}|{tm.get('train/approx_kl','?')}|{tm.get('train/clip_fraction','?')}|{tm.get('train/explained_variance','?')}|{gr.get('p95','?')}|")
    h += ["", "筛查结果没有显示`n_epochs=4`能够稳定提高捕获：seed789001候选在20,480步为0/16捕获、12/16碰撞（8次蓝车接触、4次红车障碍碰撞），按预设停止线停止；8轮控制同点为0/16捕获、16/16蓝车接触。seed789101的4轮与8轮在20,480步都为4/16捕获、12/16超时；到24,576步，8轮控制为8捕获/8超时，4轮仍为4捕获/12超时。减少更新轮数没有改善后者的学习趋势。仅seed789001的4轮候选使蓝车接触从16降到8，但引入4次红车碰障，不能视为安全改善。", "",
       "每个分支每4096步保存模型、优化器和 VecNormalize。实际新增训练共28,672步：8轮控制seed789001 +8192，8轮控制seed789101 +8192，4轮候选seed789001 +4096（达到停止线），4轮候选seed789101 +8192。没有进行从零初始化公平确认，因为候选没有显示稳定优势。梯度范数由训练期 hook 记录；v1.6旧训练的advantage样本和梯度范数未保存。", "",
       "本筛查的16局子集是模型开发筛查，不可当最终泛化成绩。"," "]
    (OUT/"HYPERPARAMETER_COMPARISON.md").write_text("\n".join(h),encoding="utf-8")

    rw=read_json(OUT/"CLOSING_SPEED_REWARD_BENCH.json")
    original=[x for x in rw["trajectories"] if x["k_close"] is None]
    original_terms=sorted({k for x in original for k in x["reward_term_sums"]})
    term_ranges={key:(min(row["reward_terms"].get(key,0.) for x in original for row in x["trace"]),
                      max(row["reward_terms"].get(key,0.) for x in original for row in x["trace"]))
                 for key in original_terms}
    norm_audit=read_json(OUT/"NORMALIZATION_AUDIT.json")
    r=["# 近距离径向闭合速度奖励台架", "",
       "## 当前真实Reward审计", "",
       "逐控制步原始Reward实现为：`r_t = 5·progress + 18·I(capture) − 12·I(red obstacle collision) − 14·I(red-blue target contact) − 12·I(red_out or invalid) − 0.012 − 0.025·||Δu / [0.48, 3.0]||₂`。其中 `progress = ||blue[t+1]−red[t]||₂ − ||blue[t+1]−red[t+1]||₂`，单位米后乘系数5；它相对本拍末蓝车位置计算，动态目标会影响符号/大小。Capture、collision、target_contact及red_out/invalid为一次性终止项；蓝车出界、蓝车碰撞或卡住有终止原因但不叠加这些终止罚分。终止按环境 cause 优先顺序互斥；存活项每50ms−0.012，24s最多480步；smooth为归一化命令变化惩罚。正式捕获条件仍为中心距0.20–0.34m、径向闭合≤0.25m/s、红车自身推进>0.035m/s，持续0.30s。", "",
       "固定物理动作台架原奖励实测完整累计值：", "",
       "|轨迹|结果|步数|均值红车速度/径向闭合 m/s|进展和|捕获项|接触项|时间项|原始累计|γ=.99折扣回报|", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    display={"low_speed_capture":"低速捕获","fast_approach":"高速接近接触","far_park":"远处停车","window_park":"捕获窗口停车","window_low_progress":"窗口推进不足","brake_then_hold":"主动提前减速并捕获","enter_exit_window":"反复进出窗口"}
    for x in original:
        sums=x["reward_term_sums"]
        speed=float(np.mean([q["red_speed_mps"] for q in x["trace"]]))
        closure=float(np.mean([q["radial_closing_mps"] for q in x["trace"]]))
        r.append(f"|{display[x['trajectory']]}|{x['outcome']}|{x['steps']}|{speed:.3f}/{closure:.3f}|{sums.get('progress',0):.3f}|{sums.get('capture',0):.1f}|{sums.get('target_contact',0):.1f}|{sums.get('time',0):.3f}|{x['original_undiscounted_return']:.3f}|{x['original_discounted_return']:.3f}|")
    r += ["", "以上固定轨迹每步 Reward 分量观察范围："]
    r += ["", "|分量|最小|最大|", "|---|---:|---:|"]
    for key,(lo,hi) in term_ranges.items():r.append(f"|{key}|{lo:.5f}|{hi:.5f}|")
    r += ["", "训练时保存的 VecNormalize 源配置启用 reward normalization。PPO 输入奖励按 `clip(r / sqrt(ret_rms.var), −10, 10)`缩放（不减回报均值）；评估时关闭奖励归一化并冻结 observation RMS。各 seed/检查点回报 RMS 标准差："]
    r += ["", "|seed/step|return RMS mean|variance|std|source norm_reward|", "|---|---:|---:|---:|---|"]
    for seed in (789001,789101):
        for step in (16384,32768):
            c=norm_audit["checkpoints"][f"{seed}_{step}"]
            r.append(f"|{seed}/{step:,}|{c['ret_rms_mean']:.3f}|{c['ret_rms_variance']:.3f}|{c['ret_rms_std']:.3f}|{c['source_saved_norm_reward']}|")
    r += ["", "## 近距离闭合速度候选",
       "候选项仅叠加在原进展奖励上：`r_close=-k·w(d)·max(0,v_close−0.25)^2`，其中v_close为每控制步中心距变化估算的径向闭合速度；w(d)=clip((0.90−d)/(0.90−0.34),0,1)。0.25m/s来自既有捕获条件阈值，不是红车绝对速度限制。只在静止蓝车固定动作诊断轨迹中测量；没有Actor真值输入，没有修改硬件或正式配置。", "",
       "|k|合格低速捕获折扣回报|高速接触折扣回报|远处停车|窗口停车|提前减速捕获|停车/捕获差距|", "|---:|---:|---:|---:|---:|---:|---:|"]
    for kval in (None,1.,2.,4.,8.):
        row=rw["candidates"][str(kval)]
        r.append(f"|{kval if kval is not None else '原奖励'}|{row['mean_capture_trace_discounted_return']:.3f}|{row['mean_fast_contact_discounted_return']:.3f}|{row['mean_far_park_discounted_return']:.3f}|{row['mean_window_park_discounted_return']:.3f}|{row['mean_brake_hold_discounted_return']:.3f}|{row['mean_far_park_discounted_return']-row['mean_capture_trace_discounted_return']:.3f}|")
    r += ["", "k=1时，低速捕获轨迹奖励保持14.048；高速接触轨迹从−9.479降到−10.105，罚项累计−0.729；提前减速捕获从10.056降到9.911，罚项累计−0.162。远处停车和窗口停车均为−1.189，未提高停车轨迹相对捕获的吸引力。k=2/4/8仅进一步降低高速接触回报，也逐渐惩罚成功减速接近，不建议直接用更大系数。", "",
        "反复进出窗口测试使用仅用于奖励台架的固定诊断输入；距离0.34m边界各向穿越16次，最大捕获保持0.10s，未达到0.30s；原折扣回报−1.395，k=1为−1.581。该固定轨迹不是部署策略。需要注意，近速度代价不直接惩罚窗口内推进不足，因此它不能解决‘进入窗口后停车’问题。详见逐步记录 `CLOSING_SPEED_REWARD_BENCH.json`。", "",
        "## k=1 配对短训", ""]
    reward_rows=[]
    for seed in (789001,789101):
        for arm in ("original","closing_k1"):
            p=OUT/"reward_screen"/f"{arm}_{seed}"/"dev_summary.json"
            if p.is_file():reward_rows.append(read_json(p))
    if reward_rows:
        r += ["每组从相同v1.6 16,384步权重、优化器状态、VecNormalize和成对训练种子续训4,096步；唯一因素是是否加入k=1。PPO配置不变。使用相同16个新的可见静止目标开发条件，任务结局按原始物理判据统计；k=1另计算shaped return。", "",
              "|seed|奖励|新增步数|捕获|碰撞|超时|平均原始折扣回报|k=1折扣回报|", "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for q in reward_rows:
            shaped=q.get("mean_shaped_discounted_return_k1")
            shaped_text=f"{shaped:.3f}" if shaped is not None else "—"
            r.append(f"|{q['train_seed']}|{q['arm']}|4096|{q['captures']}/16|{q['collisions']}/16|{q['timeouts']}/16|{q['mean_original_discounted_return']:.3f}|{shaped_text}|")
        r += ["", "seed789001两个奖励组均16/16捕获；seed789101原奖励8/16捕获、8/16超时，k=1为7/16捕获、1/16目标接触、8/16超时。短样本不能证明k=1改善；第二个seed少一次捕获并多一次接触。保留台架数据，不将k=1并入正式Reward，也不选择它的训练权重。", ""]
    else:
        r += ["奖励短训结果尚未生成。", ""]
    r += ["结论：台架显示k=1有合理的局部速度信号，但两个seed短训未显示稳定收益。Stage1保持原Reward并仍未通过。", ""]
    (OUT/"CLOSING_SPEED_REWARD_REPORT.md").write_text("\n".join(r),encoding="utf-8")

    stage=["# 静止空场 Stage 1 验收", "",
        "工程晋级线：捕获率≥90%、碰撞≤5%，并且两个独立训练seed在多个相邻检查点或重复评估稳定满足；最终持出集封存。当前新开发集64局平衡覆盖4个起始距离、4个目标方位、2种红车朝向偏置及云台角度组合，全部几何可见；最初热身观测相机有效62/64，融合有效16/64。最终评估时目标仍静止、无障碍。", "",
        "|seed/step|捕获|碰撞|超时|阶段门槛|", "|---|---:|---:|---:|---|"]
    for seed,step in ((789001,16384),(789001,32768),(789101,16384),(789101,32768)):
        s=summary[(seed,step,"deterministic")]
        passed=s["capture_rate"]>=.90 and s["collision_rate"]<=.05
        stage.append(f"|{seed}/{step:,}|{s['captures']}/64|{s['collisions']}/64|{s['timeouts']}/64|{'PASS' if passed else 'FAIL'}|")
    stage += ["", "最佳已评checkpoint：seed789001、16,384步，56/64捕获(87.5%)、8/64碰撞(12.5%)、0超时。它接近但未达到90%捕获，同时碰撞超过5%，并非阶段合格模型。保存副本仅用于复现和可视化，不标记为部署模型。", "",
        "结论：Stage1未通过。不得进入随机初始可见、动态目标或障碍课程。v1.7减半更新轮数没有稳定改善；k=1虽完成短训但双seed结果不一致且出现一次接触，因此保留原Reward，不据此训练扩展任务。", "",
        "演示命令（PowerShell，在项目根目录、启用`rl_gpu`环境后）：", "", "```powershell",
        "python -m algorithm_v16.viewer --model .\\outputs\\algorithm_v17\\best_static_visible_seed789001_step16384 --obstacles 0 --static-target --seed 798001 --speed 1.0 --fps 60",
        "```", ""]
    (OUT/"STAGE1_VALIDATION.md").write_text("\n".join(stage),encoding="utf-8")


def main():
    repair_normalization_audit();enrich_norm_action_effects()
    results=checkpoint_rows();branches=branch_summary()
    training_plot(results);speed_curve(results,branches);short_training_plot();write_docs(results,branches);write_best_selection()
    print("v1.7 reports and figures written",flush=True)


if __name__=="__main__":main()
