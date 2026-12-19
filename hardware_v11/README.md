# 硬件与真实时序版 v1.1

在 `D:\codex\MicroROS-PPO` 根目录执行。快速视觉模式复用现有 Python，Rendered Vision 使用工作区隔离的 OpenCV 依赖。必要时可用 `& $py -m pip install --target hardware_v11/vendor --no-deps opencv-python==5.1.0.95` 重新部署此依赖。

```powershell
$py = 'E:/Anaconda/envs/rl_gpu/python.exe'
& $py -m hardware_v11.sources
& $py -m hardware_v11.parameters
& $py -m hardware_v11.verify
& $py -m hardware_v11.verify_extra
& $py -m hardware_v11.handoff
& $py -m hardware_v11.smoke --steps 512 --name local_smoke
```

实时与调试视图：

```powershell
# 单独机器人，近景及双轴控制
& $py -m hardware_v11.viewer --mode solo --gimbal manual --layers camera --timing
# 手动底盘和云台，完整场景
& $py -m hardware_v11.viewer --mode manual --gimbal manual --layers live current last camera --timing
# 第一人称，MuJoCo 渲染和 OpenCV 识别
& $py -m hardware_v11.viewer --mode scene --view onboard --vision rendered --layers camera --timing
# 慢放激光，分别显示当前射线、当前圈和交付历史
& $py -m hardware_v11.viewer --mode scene --layers live current last sectors --timing --speed 0.15 --fps 60
# 512 步集成测试 PPO，带配对的 40 维归一化
& $py -m hardware_v11.viewer --mode ppo --model outputs/hardware_v11/checkpoints/smoke_00512_ros --random --timing
```

W/S 前后、A/D 左右旋转、空格停、方向键调云台、R 回中。手动按键在手动和单车模式启用。触发回合终止后自动重置，`--random` 让下一局采用新的初始状态。Viewer 默认以 60 Hz 为墙钟同步目标，从 2 ms 仿真子步读取激光结果。可用 `--speed 0.05`、`0.1`、`0.15`、`0.5`、`1`，极慢速时画面可重复显示同一子步的最新样本。HUD 显示实测 Viewer 同步 FPS。激光红线为当前采样方向和实测模拟距离，无回波时缺省该线；橙点为当前圈，蓝点为最近完成圈，紫线为策略扇区。点云按每隔三个有效回波绘制以控制绘制开销，各层可单独选择。最近完成圈是调试视图，策略仍在相应扫描帧交付后读取。第一人称的框展示目前交付的识别像素框，随数据年龄可能与当前画面错开。快模式在训练时不创建渲染器。

当前版本已通过软件专项与 PPO 接口测试，实体参数校准和真机外部时钟链仍是正式 Sim-to-Real 训练前的工作。冒烟权重仅用于验证接口，旧 34/38 维权重与这一环境不兼容。

最终快模式单环境约 100.5 控制步/s，控制 P95 为 11.78 ms。锁定后的 512 步 PPO 冒烟训练约 76.6 步/s，权重更新与 40 维配对归一化重载通过。[配置锁](../outputs/hardware_v11/hardware_lock.json) · [冒烟结果](../outputs/hardware_v11/ppo_smoke.json)

[硬件对齐](docs/HARDWARE_ALIGNMENT_V1_1.md) · [雷达](docs/LIDAR_MODEL_REPORT.md) · [云台](docs/GIMBAL_MODEL_REPORT.md) · [电机](docs/MOTOR_CONTROL_REPORT.md) · [时序](docs/SENSOR_TIMING_REPORT.md) · [融合](docs/SENSOR_FUSION_REPORT.md)
