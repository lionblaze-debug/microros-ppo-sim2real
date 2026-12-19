# hardware_v11 最终综合验收

- 验收门：**PASS_WITH_PENDING_REAL**。软件验收门通过，暂定仿真参数下允许开展正式 Standard PPO 仿真训练。
- 最终持出集：未读取、未评估、未用于选模。训练集、开发集和最终持出集采用独立新 seed。
- 最终硬件锁：`outputs/hardware_v11/final_hardware_lock.json`（SHA-256 `a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959`）。
- 原有 `outputs/hardware_v11/hardware_lock.json` 及全部旧模型/实验保留。硬件、时序、观察/动作配置的已锁源文件哈希均匹配。

## 验收项目

| 项目 | 状态 | 证据摘要 |
|---|---|---|
| official URDF, nine STL meshes, source/config integrity | **PASS** | 9 official STL meshes; source hash mismatch count 0. |
| official parameter lock and unchanged 40D/2D hardware interface | **PASS** | hardware_lock v1.1 parameter/source hashes match; 40D observation, 2D action, 10Hz/4500pt/s lidar, 2ms physics and 20Hz policy preserved. |
| 1000 resets and 10000+ full-scene joint simulation/sensor steps | **PASS** | 1000 resets；16905控制步；最大车体穿透0.0033m；地面接触深度0.0016m；未发现非有限数、翻车/越界、深穿透或跨回合泄漏。 |
| wheel no-load speed upper bound | **PENDING_REAL** | Official files do not specify an unloaded wheel RPM ceiling; the 65 rad/s stress threshold is not a sourced hardware limit. No NaN, rollover, wall escape, reset leakage, deep penetration, or PWM-overrange event accompanied this reading. |
| sensor timestamps, delays, packet drops, occlusion, re-acquisition and motion compensation | **PASS** | 独立调度乱序/过期测试、雷达4500Hz点戳、动态外参、运动补偿及丢帧/遮挡后的视觉与融合重获测试通过。 |
| fast/rendered visual detection across matched cases | **PASS** | 28组；检测一致率100.0%；方向误差P95 0.0553rad。 |
| capture hold, red/blue contact priority, reward and PPO interface | **PASS** | 40D/2D通过；capture case=capture；actual contact case=target_contact and not capture. |
| Actor observations contain no simulator global target state/IDs | **PASS** | 通过；详见 final_validation.json。 |
| Viewer rendering separated from policy loop without changing physics | **PASS** | 135 control steps bit-exact observation/state/reward parity; 101 substeps and two 360° turns checked. |
| CPU/CUDA/vector PPO training throughput benchmark | **PASS** | cpu×1: 87.7 FPS；cpu×2: 139.6 FPS；cpu×4: 198.8 FPS；cuda×1: 72.0 FPS |
| component-level environment timing sample | **PASS** | profiled control P95/P99 27.07/29.69ms；physics P95 10.85ms；sensor aggregate P95 15.31ms。 |

## 轮速阈值说明

压力脚本曾把65 rad/s作为轮关节上限并因此返回原始 `FAIL`；实测峰值为71.87 rad/s。官方资料没有给出卸载空转最高转速，故该数字不能证明配置错误，也不能充当通过的硬件速度校准。保持现有PWM/驱动/动力学参数不动，将其列为 **PENDING_REAL**；仿真中PWM限定为400 tick，未出现数值失稳、翻车或穿透异常。

## 训练决策

综合软件测试未发现阻断正式仿真训练的时序、感知、动力学数值或策略接口错误，故依照指示不等待再次确认，开始全新 Standard PPO 正式训练。使用CPU四并行环境；完整硬件传感器调度保持开启。冒烟权重、旧34维模型和旧VecNormalize均不载入。课程Level 5在完整障碍场景下使用原有名义传感器噪声/延迟/丢帧和随机遮挡，不提升或篡改硬件误差参数。

## 实车校准保留项

- Chassis assembled mass, centre of mass, inertia and loaded tire radius/friction
- Loaded wheel speed and acceleration/braking response; PWM to motor torque, supply voltage, back EMF and motor thermal behavior
- Effective encoder counts, wheel slip and geometric track/APB under load
- Camera module identity, actual resolution/FOV/distortion/FPS, exposure/lighting limits, transport and processing latency
- MS200k fitted suffix/zero/elevation/azimuth direction, mounting transform, range error and timestamp/transport latency
- Gimbal neutral assembly, signs, mechanical travel, speed, backlash, deadband and response latency
- Real sensor clock offsets and synchronization error between camera, radar, IMU and encoder

## 主要证据文件

- `D:\codex\MicroROS-PPO\outputs\hardware_v11\verification.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\specialized.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\acceptance\endurance.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\acceptance\vision_matrix.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\acceptance\task_logic.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\acceptance\viewer_regression.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\acceptance\ppo_benchmark.json`
- `D:\codex\MicroROS-PPO\outputs\hardware_v11\acceptance\component_timing.json`


## 正式 Standard PPO 训练结果

- 首次run由用户要求更换模型并重启时中止，保留到71680步的完整配对检查点；不用于最终选模。
- 全新run：`D:\codex\MicroROS-PPO\outputs\hardware_v11\training\standard_fullaction_100k_restart_20261127`。从随机初始化Actor、Critic、Optimizer和VecNormalize开始，未加载冒烟权重或34维模型。
- 实际转换数 **100352**；CPU×4；PPO采样基准198.8 transitions/s；包含阶段性开发评估的全程有效吞吐约99.5 FPS。
- 晋级：Level 1→2在40960步，Level 2→3在61440步；最终停在Level 3。Level 4和Level 5没有通过门槛，不能宣称完成课程学习。
- 全部10个训练检查点均在完整16个开发seed上评估。开发集排名最佳为`step_0100352`（100352步）：捕获31.2%、碰撞62.5%、超时6.2%、平均最小距离0.742m。16局结果为捕获5、红车碰撞7、目标接触3、超时1。
- 最佳模型：`D:\codex\MicroROS-PPO\outputs\hardware_v11\training\standard_fullaction_100k_restart_20261127\best_dev16`；VecNormalize：`D:\codex\MicroROS-PPO\outputs\hardware_v11\training\standard_fullaction_100k_restart_20261127\best_dev16\vecnormalize.pkl`。模型SHA-256 `d7cae2dbd75dcd2ce0001995649985160fdfb7e4914defe3232a55fa039a91a4`；VecNormalize SHA-256 `875eede0239cfd5f67a2190f60d44726ffb0d5857e837e3989174f4df1c1cb38`。
- 最终目标（捕获≥85%、碰撞≤5%）未达到。约69.2%的控制步没有有效融合目标估计；Actor仍能获得独立相机方向和各有效位，不能把该比例理解为完全没有相机信息。
- 不继续扩展到30万～50万步；先诊断目标有效观测缺失和目标接触/安全接近的学习问题。最终持出seed没有用于训练、评估或选模。
- 训练曲线：`outputs/hardware_v11/training/standard_fullaction_100k_restart_20261127/training_curve.png`。

Viewer演示命令（正式策略在MuJoCo仿真中运行，不驱动实体机器人）：

```powershell
& 'E:/Anaconda/envs/rl_gpu/python.exe' -m hardware_v11.viewer --mode ppo --model outputs\hardware_v11\training\standard_fullaction_100k_restart_20261127\best_dev16 --layers live current last sectors --timing --speed 0.1 --fps 60
```
