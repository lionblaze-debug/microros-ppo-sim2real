# Archived: Gazebo Harmonic (gz-sim 8) variant

This folder is the **previous** version of the L6 scene assets, generated for
**ROS 2 Jazzy + Gazebo Harmonic (gz-sim 8)** (SDF 1.11, `gz-sim-*` system
plugins, `gpu_lidar`, `JointController`, `ros_gz_bridge`).

It is **not used for ROS 2 Humble + Gazebo Classic 11.10.2**. The active
Humble/Classic materials are:

- `../gazebo_classic/build_gazebo_assets.py` (generator)
- `../ros2_ws/src/microros_ppo_gz/{models,worlds,launch,config}` (assets + node + launch)
- `../ros2_ws/src/microros_ppo_gz_plugins` (C++ Gazebo Classic velocity plugin)

Kept only for reference in case you later move to ROS 2 Jazzy.
