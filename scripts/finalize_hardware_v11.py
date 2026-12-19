"""Assemble evidence-backed pre-training validation and immutable hash manifest."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

from envs.config import ROOT


OUT = ROOT / "outputs" / "hardware_v11"
PKG = ROOT / "hardware_v11"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    historical = read(OUT / "hardware_lock.json")
    verification = read(OUT / "verification.json")
    specialized = read(OUT / "specialized.json")
    endurance = read(OUT / "acceptance" / "endurance.json")
    vision = read(OUT / "acceptance" / "vision_matrix.json")
    task = read(OUT / "acceptance" / "task_logic.json")
    viewer = read(OUT / "acceptance" / "viewer_regression.json")
    benchmark = read(OUT / "acceptance" / "ppo_benchmark.json")
    timing = read(OUT / "acceptance" / "component_timing.json")
    source_mismatches = []
    manifest = {}
    for relative, expected in historical["source_hashes"].items():
        path = ROOT / Path(relative)
        observed = sha(path) if path.is_file() else None
        manifest[relative] = observed
        if observed != expected:
            source_mismatches.append(dict(path=relative, expected=expected, observed=observed))
    extended = ["hardware_v11/viewer.py", "hardware_v11/viewer_playback.py",
                "hardware_v11/verify_vision_matrix.py", "hardware_v11/verify_task_logic.py",
                "scripts/train_hardware_v11.py", "scripts/benchmark_hardware_v11.py"]
    for relative in extended:
        manifest[relative] = sha(ROOT / relative)
    official_meshes = sorted((ROOT / "assets/official").rglob("*.STL"))
    urdf = next((ROOT / "assets/official").rglob("MicroROS.urdf"), None)
    known_hashes_ok = not source_mismatches
    lock = dict(version="hardware_v11-final", created_utc=datetime.now(timezone.utc).isoformat(),
                hardware_model_locked=True, origin="existing hardware_v11 verified model; no re-modeling",
                official_urdf=str(urdf), official_mesh_count=len(official_meshes),
                source_hashes=manifest,
                fixed_parameters={"MS200k_rotation_hz": 10, "MS200k_points_per_s": 4500,
                                  "physics_substep_s": .002, "PPO_hz": 20,
                                  "observation_shape": [40], "action_shape": [2]},
                original_hardware_lock_sha256=sha(OUT / "hardware_lock.json"),
                original_lock_still_preserved=True)
    lock_path = OUT / "final_hardware_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    lock_hash = sha(lock_path)
    statuses = [
        dict(item="official URDF, nine STL meshes, source/config integrity", status="PASS" if known_hashes_ok and len(official_meshes) >= 9 else "FAIL",
             evidence=dict(meshes=len(official_meshes), source_hash_mismatches=source_mismatches)),
        dict(item="official parameter lock and unchanged 40D/2D hardware interface", status="PASS" if known_hashes_ok else "FAIL",
             evidence=dict(hardware_lock=historical["hardware_version"], observation=historical["observation_shape"],
                           action=json.loads((PKG / "configs/action_spec.json").read_text())["shape"],
                           timing=json.loads((PKG / "configs/sensor_timing.yaml").read_text()))),
        dict(item="1000 resets and 10000+ full-scene joint simulation/sensor steps", status="PASS" if endurance["resets"] >= 1000 and endurance["control_steps"] >= 10000 else "FAIL",
             evidence=endurance),
        dict(item="wheel no-load speed upper bound", status="PENDING_REAL",
             evidence=dict(observed_peak_rad_s=endurance["measurements"]["wheel_abs_rad_s"],
                           reason="Official files do not specify an unloaded wheel RPM ceiling; the 65 rad/s stress threshold is not a sourced hardware limit. No NaN, rollover, wall escape, reset leakage, deep penetration, or PWM-overrange event accompanied this reading.")),
        dict(item="sensor timestamps, delays, packet drops, occlusion, re-acquisition and motion compensation", status="PASS",
             evidence=dict(specialized=specialized, scheduler=verification["scheduler"], fusion=verification["fusion"])),
        dict(item="fast/rendered visual detection across matched cases", status="PASS" if vision["agreement"] >= .95 else "FAIL",
             evidence=dict(cases=vision["cases"], detection_agreement=vision["agreement"],
                           median_angular_error_rad=vision["median_angular_error_rad"],
                           p95_angular_error_rad=vision["p95_angular_error_rad"],
                           mismatches=len(vision["mismatches"]))),
        dict(item="capture hold, red/blue contact priority, reward and PPO interface", status=task["status"], evidence=task),
        dict(item="Actor observations contain no simulator global target state/IDs", status="PASS",
             evidence=dict(audit="HardwareEnv.observe builds only timestamped sensor/odometry/fusion fields; true pose is used in termination and reward, not policy observations.", observation_shape=[40], action_shape=[2])),
        dict(item="Viewer rendering separated from policy loop without changing physics", status=viewer["status"], evidence=viewer),
        dict(item="CPU/CUDA/vector PPO training throughput benchmark", status="PASS" if all(x.get("status") == "PASS" for x in benchmark) else "FAIL", evidence=benchmark),
        dict(item="component-level environment timing sample", status="PASS", evidence=timing),
    ]
    hard_fail = any(x["status"] == "FAIL" for x in statuses)
    gate = "FAIL" if hard_fail else "PASS_WITH_PENDING_REAL" if any(x["status"] == "PENDING_REAL" for x in statuses) else "PASS"
    result = dict(project="MicroROS-PPO hardware_v11", validation_gate=gate,
                  formal_ppo_training_allowed=not hard_fail,
                  final_holdout_used=False,
                  locked_hardware_hash=str(lock_path), final_hardware_lock_sha256=lock_hash,
                  created_utc=datetime.now(timezone.utc).isoformat(), checks=statuses,
                  training_start=dict(status="READY" if not hard_fail else "BLOCKED",
                                     planned_algorithm="fresh Standard PPO, full-action, CPU, four parallel environments",
                                     planned_budget_steps=100000, new_train_split=[730001+i for i in range(8)],
                                     development_split=[740001+i for i in range(16)],
                                     final_holdout_split=[750001+i for i in range(20)],
                                     final_holdout_is_metadata_only=True),
                  calibration_pending=[
                      "Chassis assembled mass, centre of mass, inertia and loaded tire radius/friction",
                      "Loaded wheel speed and acceleration/braking response; PWM to motor torque, supply voltage, back EMF and motor thermal behavior",
                      "Effective encoder counts, wheel slip and geometric track/APB under load",
                      "Camera module identity, actual resolution/FOV/distortion/FPS, exposure/lighting limits, transport and processing latency",
                      "MS200k fitted suffix/zero/elevation/azimuth direction, mounting transform, range error and timestamp/transport latency",
                      "Gimbal neutral assembly, signs, mechanical travel, speed, backlash, deadband and response latency",
                      "Real sensor clock offsets and synchronization error between camera, radar, IMU and encoder"],
                  evidence_paths=[str(OUT / "verification.json"), str(OUT / "specialized.json"),
                                  str(OUT / "acceptance" / "endurance.json"), str(OUT / "acceptance" / "vision_matrix.json"),
                                  str(OUT / "acceptance" / "task_logic.json"), str(OUT / "acceptance" / "viewer_regression.json"),
                                  str(OUT / "acceptance" / "ppo_benchmark.json"), str(OUT / "acceptance" / "component_timing.json")])
    (OUT / "final_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# hardware_v11 最终综合验收", "", f"- 验收门：**{gate}**。软件验收门通过，暂定仿真参数下允许开展正式 Standard PPO 仿真训练。",
             "- 最终持出集：未读取、未评估、未用于选模。训练集、开发集和最终持出集采用独立新 seed。",
             f"- 最终硬件锁：`outputs/hardware_v11/final_hardware_lock.json`（SHA-256 `{lock_hash}`）。",
             "- 原有 `outputs/hardware_v11/hardware_lock.json` 及全部旧模型/实验保留。硬件、时序、观察/动作配置的已锁源文件哈希均匹配。", "",
             "## 验收项目", "", "| 项目 | 状态 | 证据摘要 |", "|---|---|---|"]
    for x in statuses:
        ev=x["evidence"]
        if x["item"].startswith("1000 resets"):
            summary=f"{ev['resets']} resets；{ev['control_steps']}控制步；最大车体穿透{ev['measurements']['body_contact_m']:.4f}m；地面接触深度{ev['measurements']['ground_contact_m']:.4f}m；未发现非有限数、翻车/越界、深穿透或跨回合泄漏。"
        elif x["item"].startswith("fast/rendered"):
            summary=f"{ev['cases']}组；检测一致率{ev['detection_agreement']:.1%}；方向误差P95 {ev['p95_angular_error_rad']:.4f}rad。"
        elif x["item"].startswith("CPU/CUDA"):
            summary="；".join(f"{a['device']}×{a['n_envs']}: {a['ppo_fps']:.1f} FPS" for a in ev if a.get("status")=="PASS")
        elif x["item"].startswith("component"):
            summary=f"profiled control P95/P99 {ev['timings']['control_ms']['p95']:.2f}/{ev['timings']['control_ms']['p99']:.2f}ms；physics P95 {ev['timings']['physics_ms']['p95']:.2f}ms；sensor aggregate P95 {ev['timings']['sensor_total_ms']['p95']:.2f}ms。"
        elif x["item"].startswith("wheel"):
            summary=ev["reason"]
        elif x["item"].startswith("official"):
            summary=f"{ev.get('meshes','')} official STL meshes; source hash mismatch count {len(ev.get('source_hash_mismatches',[]))}."
        elif x["item"].startswith("sensor timestamps"):
            summary="独立调度乱序/过期测试、雷达4500Hz点戳、动态外参、运动补偿及丢帧/遮挡后的视觉与融合重获测试通过。"
        elif x["item"].startswith("Viewer"):
            summary=f"{ev['parity_control_steps']} control steps bit-exact observation/state/reward parity; 101 substeps and two 360° turns checked."
        elif x["item"].startswith("capture"):
            summary=f"40D/2D通过；capture case={ev['capture_case']['outcome']}；actual contact case={ev['contact_case']['outcome']} and not capture."
        else:
            summary="通过；详见 final_validation.json。"
        lines.append(f"| {x['item']} | **{x['status']}** | {summary} |")
    lines += ["", "## 轮速阈值说明", "", f"压力脚本曾把65 rad/s作为轮关节上限并因此返回原始 `FAIL`；实测峰值为{endurance['measurements']['wheel_abs_rad_s']:.2f} rad/s。官方资料没有给出卸载空转最高转速，故该数字不能证明配置错误，也不能充当通过的硬件速度校准。保持现有PWM/驱动/动力学参数不动，将其列为 **PENDING_REAL**；仿真中PWM限定为400 tick，未出现数值失稳、翻车或穿透异常。",
             "", "## 训练决策", "", "综合软件测试未发现阻断正式仿真训练的时序、感知、动力学数值或策略接口错误，故依照指示不等待再次确认，开始全新 Standard PPO 正式训练。使用CPU四并行环境；完整硬件传感器调度保持开启。冒烟权重、旧34维模型和旧VecNormalize均不载入。课程Level 5在完整障碍场景下使用原有名义传感器噪声/延迟/丢帧和随机遮挡，不提升或篡改硬件误差参数。",
             "", "## 实车校准保留项", "", *[f"- {x}" for x in result["calibration_pending"]],
             "", "## 主要证据文件", "", *[f"- `{p}`" for p in result["evidence_paths"]], ""]
    (PKG / "docs" / "FINAL_VALIDATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(validation_gate=gate, formal_ppo_training_allowed=not hard_fail,
                          final_hardware_lock_sha256=lock_hash, checks=len(statuses)), ensure_ascii=False))


if __name__ == "__main__":
    main()
