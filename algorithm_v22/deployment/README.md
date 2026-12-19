# SACurr-PPO ROS 2 deployment boundary

## Official interface facts checked locally

The official firmware topic sheet and the local `twist_subscriber` / `odom_publisher` sources identify `/cmd_vel` as `geometry_msgs/msg/Twist`, `/odom_raw` as `nav_msgs/msg/Odometry`, `/imu` as `sensor_msgs/msg/Imu`, and `/scan` as `sensor_msgs/msg/LaserScan`. The camera and target-fusion producer for this 40D contract is not exposed as a single official ROS message in those sources.

The policy node therefore consumes `/micro_ros_ppo/observation40` (`std_msgs/msg/Float32MultiArray`) from a separate sensor-fusion adapter and verifies `/scan` and `/odom_raw` arrival freshness. The adapter must implement the locked 40D field semantics and timestamp/age rules before any supervised motion test. This node does not synthesize missing sensor fields or infer them from simulator truth.

## Safe default

`enable_motion` defaults to `false`; `/cmd_vel` is continuously zero. Motion is refused unless `hardware_calibrated=true`, `enable_motion=true`, and a positive `supervised_speed_cap_mps` is explicitly configured. The emergency-stop topic is `/micro_ros_ppo/emergency_stop` (`std_msgs/msg/Bool`); `true` forces zero output. Stale observation, scan, or odometry also forces zero output. The software watchdog defaults are starting safeguards, not calibrated physical limits.

No real robot, micro-ROS Agent, Wi-Fi transport, or actuator was contacted during v2.2 preparation. The candidate is not yet authorized for movement. Unknown actuator response, wheel-speed peak, braking, and camera calibration remain PENDING_REAL.

## Commands

Offline export from a paired checkpoint:

```powershell
E:\Anaconda\envs\rl_gpu\python.exe -m algorithm_v22.deployment.export_torchscript --checkpoint outputs\algorithm_v22\sacurr_main\checkpoints\step_00106496 --output outputs\algorithm_v22\deployment
```

ROS 2 inference, stopped by default:

```bash
python -m algorithm_v22.deployment.ros2_policy_node --actor outputs/algorithm_v22/deployment/sacurr_ppo_actor40.pt
```

Use the official `/cmd_vel` route only after the upstream 40D observation adapter, physical calibration, e-stop and supervised low-speed procedure are independently confirmed. Keep `--enable-motion` absent until then. Enabling motion requires explicit calibration plus measured linear and angular caps: `--enable-motion --hardware-calibrated --supervised-speed-cap-mps <measured-value> --supervised-angular-cap-radps <measured-value>`. Caps must come from an approved calibration procedure, not from the simulator.
