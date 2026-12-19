# ROS2 回放和部署接口

本轮桥接层提供离线数据适配、输出限速和可独立加载的 CPU Actor。实车链路拟在 Ubuntu ROS2 + micro-ROS Agent 中运行。实物接通前以 rosbag 和 dry-run 测试发布端。

| 输入 | 协议 / 帧 | 接线 |
|---|---|---|
| 雷达 | scan，sensor_msgs/msg/LaserScan，laser_frame | 将有效束按雷达安装朝向转换到 base_link，保留密集扫描用于关联，并计算 24 个等角扇区 |
| 里程计 | odom_raw，nav_msgs/msg/Odometry，odom_frame → base_footprint | 按源时间戳插值到视觉和雷达采样时刻，供 ego-motion 补偿 |
| IMU | imu，sensor_msgs/msg/Imu，imu_frame | 标定姿态和偏置，使用转换后的 angular_velocity.z |
| 图像 | Yahboom Wi‑Fi 图传；若另接 ROS 图像桥使用 sensor_msgs/msg/Image | OpenCV HSV 阈值、轮廓和像素包围盒。标定去畸变后计算视线及角尺寸 |
| 下发 | cmd_vel，geometry_msgs/msg/Twist | 20 Hz 目标周期，linear.x m/s，angular.z rad/s，其他分量为 0 |

名称为样例裸话题，实机按命名空间解析。时间戳统一到机器人时钟或同步后的单调时基。相机与雷达变换通过标定写入 TF，约 51 ms 仅为仿真关联容差。旧帧、坏帧及超容差的配对标记无效。目标丢失时可短时外推，visible=0，age 最大 0.55 s，之后清零目标运动量。传感器故障使用独立 watchdog，正常视野内无目标仍允许策略搜索。

调用顺序为构建 [34 维原始 Observation](../configs/observation_spec.json)，传给 TorchScript Actor，输出 2 维归一化动作。Actor 内置匹配归一化参数。若直接加载 SB3，需要手动调用对应 VecNormalize 的 normalize_obs。再用 action_adapter 的 twist/saturate 进行同单位映射和轮速限制，部署低速限幅初值 0.12 m/s、0.7 rad/s。

watchdog 默认 scan 0.25 s、odom 0.15 s、命令 0.15 s 最大年龄，断线、时间戳非法或急停时输出零命令。底盘侧需独立验证无消息停车，避免主机离线后保留上一条命令。部署前需接入明确的急停来源、联动复位和连接健康状态，实车通信和零速制动行为待验证。蓝车由人工遥控，无 ROS 数据通道。

离线加载示例为 `torch.jit.load("standard_ppo_actor.pt", map_location="cpu")`，传入 float32 的形状 (N,34) 张量。推理端仅依赖 PyTorch。导出对照验证以 SB3 的确定性动作为参考。
