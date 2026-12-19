"""Finalize the executed Standard PPO phase and publish its evidence summary."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt

from envs.config import ROOT


OUT=ROOT/"outputs"/"hardware_v11"
PKG=ROOT/"hardware_v11"
RUN=OUT/"training"/"standard_fullaction_100k_restart_20261127"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selection=json.loads((RUN/"dev16_model_selection.json").read_text(encoding="utf-8"))
    dev=json.loads((RUN/"final_dev_16.json").read_text(encoding="utf-8"))
    run=json.loads((RUN/"run.json").read_text(encoding="utf-8"))
    rows=[json.loads(line) for line in (RUN/"training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert selection["final_holdout_used"] is False and dev["final_holdout_used"] is False
    selected=RUN/"best_dev16"
    meta=json.loads((selected/"metadata.json").read_text(encoding="utf-8"))
    assert meta["steps"]==selection["selected_steps"]
    assert sha(selected/"model.zip")==selection["model_sha256"]
    assert sha(selected/"vecnormalize.pkl")==selection["vecnormalize_sha256"]

    xs=[r["steps"] for r in rows]
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
    ax[0].plot(xs,[r["stage_dev"]["capture_rate"] for r in rows],"o-",label="Current curriculum level")
    ax[0].plot(xs,[r["full_task_dev"]["capture_rate"] for r in rows],"s-",label="Full-scene development")
    ax[0].set_ylabel("Capture rate")
    ax[0].set_ylim(-.05,1.05)
    ax[0].grid(alpha=.25)
    ax[0].legend()
    ax[1].plot(xs,[r["stage_dev"]["collision_rate"] for r in rows],"o-",label="Current curriculum level")
    ax[1].plot(xs,[r["full_task_dev"]["collision_rate"] for r in rows],"s-",label="Full-scene development")
    ax[1].set_ylabel("Collision rate")
    ax[1].set_xlabel("PPO environment transitions")
    ax[1].set_ylim(-.05,1.05)
    ax[1].grid(alpha=.25)
    ax[1].legend()
    curve=RUN/"training_curve.png"
    fig.savefig(curve,dpi=160)
    plt.close(fig)

    # Include the model selection tool in the final versioned provenance lock.
    lock_path=OUT/"final_hardware_lock.json"
    lock=json.loads(lock_path.read_text(encoding="utf-8"))
    lock["source_hashes"]["scripts/select_hardware_v11_best.py"]=sha(ROOT/"scripts/select_hardware_v11_best.py")
    lock["source_hashes"]["scripts/complete_hardware_v11_training.py"]=sha(Path(__file__))
    lock_path.write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding="utf-8")
    lock_digest=sha(lock_path)
    validation=json.loads((OUT/"final_validation.json").read_text(encoding="utf-8"))
    validation["locked_hardware_hash"]=str(lock_path)
    validation["final_hardware_lock_sha256"]=lock_digest
    validation["final_holdout_used"]=False
    validation["training_start"]={"status":"COMPLETED_DIAGNOSTIC_BASELINE",
        "planned_algorithm":"fresh Standard PPO, full-action, CPU, four parallel environments",
        "planned_budget_steps":100000,"new_train_split":run["training_seeds"],
        "development_split":run["development_seeds"],"final_holdout_split":run["final_holdout_seeds"],
        "final_holdout_is_metadata_only":True}
    validation["training_result"]={
        "initial_user_requested_run":{"status":"interrupted_by_user_restart_request",
            "completed_steps":71680,"last_complete_checkpoint":str(OUT/"training"/"standard_fullaction_100k"/"checkpoints"/"step_0071680")},
        "fresh_run":str(RUN),"actual_steps":int(meta["steps"]),
        "training_wall_seconds_including_periodic_dev_evaluations":rows[-1]["elapsed_s"],
        "effective_end_to_end_fps":int(meta["steps"])/rows[-1]["elapsed_s"],
        "benchmark_sample_fps_cpu_4_env":198.78246516516253,
        "final_curriculum_stage":int(meta["stage"]),
        "promotions":[{"at_step":40960,"from_level":1,"to_level":2},
                      {"at_step":61440,"from_level":2,"to_level":3}],
        "level4_or_5_reached":False,
        "checkpoint_count":len(list((RUN/"checkpoints").glob("step_*/model.zip"))),
        "selected_checkpoint":str(selected),"model_sha256":sha(selected/"model.zip"),
        "paired_vecnormalize":str(selected/"vecnormalize.pkl"),
        "vecnormalize_sha256":sha(selected/"vecnormalize.pkl"),
        "development_16":selection["selected_dev16"],
        "final_holdout_used":False,
        "research_target_met":False,
        "continue_to_300k_500k":"NO; investigate perception loss and safe approach learning first"}
    validation["evidence_paths"].extend([str(RUN/"training.jsonl"),str(RUN/"episodes.jsonl"),
        str(RUN/"dev16_model_selection.json"),str(RUN/"final_dev_16.json"),str(curve)])
    (OUT/"final_validation.json").write_text(json.dumps(validation,indent=2,ensure_ascii=False),encoding="utf-8")

    report=PKG/"docs"/"FINAL_VALIDATION_REPORT.md"
    text=report.read_text(encoding="utf-8")
    text=text.replace("- 最终硬件锁：`outputs/hardware_v11/final_hardware_lock.json`（SHA-256 `"+
                      text.split("SHA-256 `",1)[1].split("`",1)[0]+"`）。",
                      f"- 最终硬件锁：`outputs/hardware_v11/final_hardware_lock.json`（SHA-256 `{lock_digest}`）。")
    text += f"""

## 正式 Standard PPO 训练结果

- 首次run由用户要求更换模型并重启时中止，保留到71680步的完整配对检查点；不用于最终选模。
- 全新run：`{RUN}`。从随机初始化Actor、Critic、Optimizer和VecNormalize开始，未加载冒烟权重或34维模型。
- 实际转换数 **{meta['steps']}**；CPU×4；PPO采样基准198.8 transitions/s；包含阶段性开发评估的全程有效吞吐约{int(meta['steps'])/rows[-1]['elapsed_s']:.1f} FPS。
- 晋级：Level 1→2在40960步，Level 2→3在61440步；最终停在Level 3。Level 4和Level 5没有通过门槛，不能宣称完成课程学习。
- 全部10个训练检查点均在完整16个开发seed上评估。开发集排名最佳为`{selection['selected_checkpoint']}`（{meta['steps']}步）：捕获{selection['selected_dev16']['capture_rate']:.1%}、碰撞{selection['selected_dev16']['collision_rate']:.1%}、超时{selection['selected_dev16']['timeout_rate']:.1%}、平均最小距离{selection['selected_dev16']['mean_min_distance_m']:.3f}m。16局结果为捕获5、红车碰撞7、目标接触3、超时1。
- 最佳模型：`{selected}`；VecNormalize：`{selected/'vecnormalize.pkl'}`。模型SHA-256 `{sha(selected/'model.zip')}`；VecNormalize SHA-256 `{sha(selected/'vecnormalize.pkl')}`。
- 最终目标（捕获≥85%、碰撞≤5%）未达到。约{selection['selected_dev16']['invalid_observation_fraction']:.1%}的控制步没有有效融合目标估计；Actor仍能获得独立相机方向和各有效位，不能把该比例理解为完全没有相机信息。
- 不继续扩展到30万～50万步；先诊断目标有效观测缺失和目标接触/安全接近的学习问题。最终持出seed没有用于训练、评估或选模。
- 训练曲线：`outputs/hardware_v11/training/standard_fullaction_100k_restart_20261127/training_curve.png`。

Viewer演示命令（正式策略在MuJoCo仿真中运行，不驱动实体机器人）：

```powershell
& 'E:/Anaconda/envs/rl_gpu/python.exe' -m hardware_v11.viewer --mode ppo --model outputs\\hardware_v11\\training\\standard_fullaction_100k_restart_20261127\\best_dev16 --layers live current last sectors --timing --speed 0.1 --fps 60
```
"""
    report.write_text(text,encoding="utf-8")
    summary=OUT/"training_summary.json"
    summary.write_text(json.dumps(validation["training_result"],indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(dict(status="COMPLETED_DIAGNOSTIC_BASELINE",steps=meta["steps"],
        dev16=selection["selected_dev16"],best=str(selected),curve=str(curve),
        holdout_used=False,hardware_lock_sha256=lock_digest),indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
