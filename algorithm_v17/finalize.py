"""Write final v1.7 summary and code/config/model hash manifest."""
import json
from pathlib import Path

from algorithm_v12.diagnose import freeze, save
from algorithm_v17.env import DEV_SEEDS, OUT, TRAIN_SEEDS
from scripts.train_hardware_v11 import digest

ROOT=Path.cwd()


def j(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    best=j(OUT/"BEST_MODEL_SELECTION.json")
    stability=[]
    for path in sorted((OUT/"stability_screen").glob("*/step_*/metadata.json")):
        meta=j(path)
        if path.parent.name!=max(p.parent.name for p in path.parent.parent.glob("step_*/metadata.json")):
            continue
        stability.append(dict(seed=meta["train_seed"],branch=meta["branch"],
            total_steps=meta["current_total_steps"],added_steps=meta["added_training_steps"],
            n_epochs=meta["n_epochs"],checkpoint=path.parent.relative_to(OUT).as_posix(),
            model_sha256=meta["model_sha256"],vecnormalize_sha256=meta["vecnormalize_sha256"]))
    reward=[]
    for path in sorted((OUT/"reward_screen").glob("*/step_*/metadata.json")):
        meta=j(path)
        reward.append(dict(seed=meta["train_seed"],arm=meta["arm"],added_steps=meta["added_training_steps"],
            checkpoint=path.parent.relative_to(OUT).as_posix(),model_sha256=meta["model_sha256"],
            vecnormalize_sha256=meta["vecnormalize_sha256"]))
    stability_steps=sum(x["added_steps"] for x in stability)
    reward_steps=sum(x["added_steps"] for x in reward)
    summary=dict(version="algorithm_v17",hardware_lock_sha256=freeze(),
        dev_seed_range=[DEV_SEEDS[0],DEV_SEEDS[-1]],training_seeds=list(TRAIN_SEEDS),
        final_holdout_used=False,final_holdout_remains_sealed=True,
        evaluation_task="stationary blue target, empty map, geometrically visible initial target",
        stable_stage1_pass=False,actual_new_training_steps=stability_steps+reward_steps,
        stability_fork_training_steps=stability_steps,reward_ablation_training_steps=reward_steps,
        stability_branches=stability,reward_branches=reward,best_checkpoint=best,
        stability_conclusion="n_epochs 8->4 did not produce a stable paired improvement; no from-scratch fair expansion",
        reward_conclusion="k_close=1 benchmark passed its limited return-shape screen but paired short training showed no consistent benefit",
        next_stage_allowed=False,holdout_used=False)
    save(OUT/"V17_EXPERIMENT_SUMMARY.json",summary)

    files={}
    for path in sorted((ROOT/"algorithm_v17").glob("*.py")):
        files[path.relative_to(ROOT).as_posix()]=digest(path)
    configs=("hardware_v11/final_hardware_lock.json","configs/environment_config.yaml",
             "configs/action_spec.json","configs/observation_spec.json")
    config_hashes={name:digest(ROOT/name) for name in configs if (ROOT/name).is_file()}
    model_hashes={}
    for branch in stability:
        d=OUT/branch["checkpoint"]
        model_hashes[branch["checkpoint"]]=dict(model=branch["model_sha256"],vecnormalize=branch["vecnormalize_sha256"])
    for branch in reward:
        d=OUT/branch["checkpoint"]
        model_hashes[branch["checkpoint"]]=dict(model=branch["model_sha256"],vecnormalize=branch["vecnormalize_sha256"])
    model_hashes[best["path"]]=dict(model=best["model_sha256"],vecnormalize=best["vecnormalize_sha256"])
    save(OUT/"V17_ARTIFACT_HASHES.json",dict(hardware_lock_sha256=freeze(),code_sha256=files,
        config_sha256=config_hashes,model_and_vecnormalize_sha256=model_hashes,holdout_used=False))

    report=["# MicroROS-PPO v1.7 阶段总结", "",
        f"锁定硬件哈希：`{freeze()}`。本轮仅在 `outputs/algorithm_v17` 建立诊断与实验产物，未修改硬件、Observation、Action、捕获判据或最终任务配置；最终 holdout 未使用。", "",
        "## 主要发现", "",
        "- v1.6从16,384到32,768步的退化已在64个新静止空场可见目标条件上复现。seed789001晚期策略64/64目标接触；seed789101则以超时为主。训练KL、clip fraction和熵没有持续爆炸，Adam/学习率续训连续。", 
        "- 归一化交叉对照显示权重变化是主因：早期权重换晚期统计仍有60/64捕获，晚期权重换早期统计仍57/64接触。后期动作均值明显向高速饱和漂移，且不同seed也出现低推进策略。", 
        "- n_epochs 8→4同起点分叉短训没有跨seed稳定改善，未启动从零公平扩训。", 
        "- k=1近距离径向闭合速度代价台架使高速接触轨迹更差回报，同时不改变停车回报；但两seed配对短训结果不一致，seed789101少一次捕获并多一次接触，因此不采纳新奖励。", 
        "- 64局最佳旧检查点是seed789001/16,384步（56/64捕获、8/64碰撞），未达到阶段晋级线。两个seed均未达到连续稳定晋级要求，仍停留在静止空场。", "",
        f"## 实际训练", "",
        f"本轮实际新增PPO交互步数：**{stability_steps+reward_steps:,}**（稳定性分叉{stability_steps:,}，Reward配对短训{reward_steps:,}）。分支检查点、优化器、配对VecNormalize及逐局评估均在 `stability_screen/` 和 `reward_screen/` 保存。", "",
        "## 文件", "",
        "- `PPO_STABILITY_DIAGNOSIS.md`、`CHECKPOINT_CROSS_EVALUATION.json`、`NORMALIZATION_AUDIT.json`。",
        "- `CLOSING_SPEED_REWARD_REPORT.md`、`HYPERPARAMETER_COMPARISON.md`、`STAGE1_VALIDATION.md`。",
        "- `training_and_kl_curves.png`、`short_training_curves.png`、`distance_speed_relationship.png`。",
        "- `V17_EXPERIMENT_SUMMARY.json`、`V17_ARTIFACT_HASHES.json`。", "",
        "## 当前可视化候选", "",
        "```powershell",
        "python -m algorithm_v16.viewer --model .\\outputs\\algorithm_v17\\best_static_visible_seed789001_step16384 --obstacles 0 --static-target --seed 798001 --speed 1.0 --fps 60",
        "```", "",
        "此候选仅用于研究和Viewer复现，不是Stage1合格或部署模型。"]
    (OUT/"ALGORITHM_V17_FINAL_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(json.dumps(dict(stability_steps=stability_steps,reward_steps=reward_steps,
        total=stability_steps+reward_steps),indent=2),flush=True)


if __name__=="__main__":main()
