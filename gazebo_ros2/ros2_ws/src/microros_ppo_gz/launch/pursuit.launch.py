"""Launch Gazebo Classic 11 + ONNX policy node for the L6 pursuit scene.

Target: Ubuntu 22.04, ROS 2 Humble, Gazebo 11.10.2 (ros-humble-gazebo-ros-pkgs).

Chain:
  gazebo_ros/gazebo.launch.py
      -> gzserver  <world>  --ros-args --params-file config/gazebo_params.yaml
         (loads libgazebo_ros_init.so -> /clock @500 Hz + /reset_world,
                 libgazebo_ros_factory.so, libgazebo_ros_force_system.so)
         world includes model://microros_red and model://blue_target; their own
         plugins publish /red/scan, /red/image, /red/ground_truth, /red/joint_state
         and subscribe /red/ctrl/* (no ros_gz_bridge needed on Gazebo Classic)
      -> gzclient  (skipped when headless:=true, i.e. gui:=false)
  microros_ppo_gz_policy  (this package: 40D obs -> actor40.onnx -> wheel targets)
"""
from __future__ import annotations

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _ensure_gazebo_resource_path() -> None:
    """Make gzserver's OGRE render engine find Gazebo's media (shaders, fonts,
    `Gazebo/*` materials), otherwise the camera sensor cannot be created.

    gazebo_ros' gzserver.launch.py builds GAZEBO_RESOURCE_PATH from
    package exports + os.environ. A shell that only sourced ROS (not
    /usr/share/gazebo-11/setup.sh) leaves it empty, gzserver then logs
    `[Err] [RenderEngine.cc] Failed to initialize scene` /
    `[Err] [CameraSensor.cc] Unable to create CameraSensor.`, /red/image never
    appears and the policy (camera_valid=0, fusion never initialised, target
    block all zeros) just spins in place. gzserver.launch.py reads os.environ
    when its launch description is generated (later in this process), so
    prepending the system media dir here reaches gzserver's environment.
    """
    system = Path("/usr/share/gazebo-11")
    parts = [p for p in os.environ.get("GAZEBO_RESOURCE_PATH", "").split(os.pathsep) if p]
    if system.is_dir() and str(system) not in parts:
        os.environ["GAZEBO_RESOURCE_PATH"] = os.pathsep.join([str(system)] + parts)


def generate_launch_description() -> LaunchDescription:
    _ensure_gazebo_resource_path()
    pkg_share = Path(get_package_share_directory("microros_ppo_gz"))
    gz_share = Path(get_package_share_directory("gazebo_ros"))

    world_default = str(pkg_share / "worlds" / "pursuit_L6.world")
    world_moving = str(pkg_share / "worlds" / "pursuit_L6_moving.world")
    onnx_default = str(pkg_share / "onnx" / "actor40.onnx")
    gazebo_params = str(pkg_share / "config" / "gazebo_params.yaml")
    policy_params = str(pkg_share / "config" / "pursuit.yaml")

    if not Path(world_default).is_file():
        raise RuntimeError(
            f"world not found: {world_default}; did you build the workspace "
            "(colcon build) and is gazebo_classic/build_gazebo_assets.py generated into models/ and worlds/?")
    if not Path(onnx_default).is_file():
        raise RuntimeError(
            f"ONNX actor not found: {onnx_default}; run onnx/export_onnx.py or pass onnx_model:=/path/actor40.onnx")

    headless = LaunchConfiguration("headless")
    gui = PythonExpression(["'false' if '", headless, "'.strip().lower() == 'true' else 'true'"])
    target_mode = LaunchConfiguration("target_mode")
    # moving target (Stage-2 demo): kinematic blue target + gazebo_ros_state truth
    world_for_mode = PythonExpression([
        "'", world_moving, "' if '", target_mode, "'.strip().lower() == 'moving' else '", world_default, "'"])

    declared = [
        DeclareLaunchArgument("target_mode", default_value="static",
                              description="static = L6 static blue target; moving = kinematic blue target driven "
                                          "by the blue_evader node"),
        DeclareLaunchArgument("world", default_value=world_for_mode,
                              description="Gazebo Classic .world file (default: pursuit_L6[_moving].world by target_mode)"),
        DeclareLaunchArgument("onnx_model", default_value=onnx_default, description="actor40.onnx path"),
        DeclareLaunchArgument("auto_reset", default_value="false",
                              description="call /reset_world after each episode"),
        DeclareLaunchArgument("max_episodes", default_value="1", description="episodes before stopping"),
        DeclareLaunchArgument("headless", default_value="false",
                              description="true -> start gzserver only (gui:=false), e.g. on a server with xvfb"),
        DeclareLaunchArgument("verbose", default_value="false", description="gzserver/gzclient verbose output"),
        DeclareLaunchArgument("gimbal_mode", default_value="track",
                              description="track = 2-axis gimbal follows the target (hardware_v11 training config), "
                                          "fixed = rigid camera / obs[38:40]=0 (old baseline for A/B)"),
        DeclareLaunchArgument("blue_speed_min", default_value="0.16",
                              description="moving target: minimum speed (m/s)"),
        DeclareLaunchArgument("blue_speed_max", default_value="0.24",
                              description="moving target: maximum speed (m/s)"),
        DeclareLaunchArgument("blue_start_delay_s", default_value="0.0",
                              description="moving target: stay at spawn for this many simulated seconds"),
        DeclareLaunchArgument("blue_goal_hold_min_s", default_value="2.2",
                              description="moving target: minimum time before picking a new waypoint"),
        DeclareLaunchArgument("blue_goal_hold_max_s", default_value="4.0",
                              description="moving target: maximum time before picking a new waypoint"),
        DeclareLaunchArgument("blue_escape_radius_m", default_value="1.15",
                              description="moving target: red distance below which the target flees harder"),
        DeclareLaunchArgument("blue_pause_s", default_value="0.0",
                              description="moving target: pause (s, sim time) at each reached waypoint"),
        DeclareLaunchArgument("blue_seed", default_value="20261227",
                              description="moving target: RNG seed of the waypoint evader"),
        DeclareLaunchArgument("fusion_mode", default_value="stage2",
                              description="stage2 = camera bearing + LiDAR point-cluster range (non-privileged, "
                                          "moving target); stage1 = privileged ground-truth target range"),
    ]

    # gazebo_ros/gazebo.launch.py -> gzserver.launch.py + gzclient.launch.py.
    # gzserver.launch.py defaults: init:=true (libgazebo_ros_init.so), factory:=true,
    # force_system:=true; world / verbose / params_file / server_required are
    # forwarded to it through the shared launch configuration.
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(gz_share / "launch" / "gazebo.launch.py")),
        launch_arguments={
            "world": LaunchConfiguration("world"),
            "gui": gui,
            "verbose": LaunchConfiguration("verbose"),
            "params_file": gazebo_params,
            "server_required": "true",
        }.items(),
    )

    policy = Node(
        package="microros_ppo_gz",
        executable="policy_node",
        name="microros_ppo_gz_policy",
        output="screen",
        parameters=[policy_params, {
            "onnx_model": LaunchConfiguration("onnx_model"),
            "auto_reset": ParameterValue(LaunchConfiguration("auto_reset"), value_type=bool),
            "max_episodes": ParameterValue(LaunchConfiguration("max_episodes"), value_type=int),
            "gimbal_mode": LaunchConfiguration("gimbal_mode"),
            "fusion_mode": LaunchConfiguration("fusion_mode"),
        }],
    )

    evader = Node(
        package="microros_ppo_gz",
        executable="blue_evader",
        name="blue_evader",
        output="screen",
        parameters=[{
            "use_sim_time": True,
            "speed_min": ParameterValue(LaunchConfiguration("blue_speed_min"), value_type=float),
            "speed_max": ParameterValue(LaunchConfiguration("blue_speed_max"), value_type=float),
            "start_delay_s": ParameterValue(LaunchConfiguration("blue_start_delay_s"), value_type=float),
            "goal_hold_min_s": ParameterValue(LaunchConfiguration("blue_goal_hold_min_s"), value_type=float),
            "goal_hold_max_s": ParameterValue(LaunchConfiguration("blue_goal_hold_max_s"), value_type=float),
            "escape_radius_m": ParameterValue(LaunchConfiguration("blue_escape_radius_m"), value_type=float),
            "pause_s": ParameterValue(LaunchConfiguration("blue_pause_s"), value_type=float),
            "seed": ParameterValue(LaunchConfiguration("blue_seed"), value_type=int),
        }],
        condition=IfCondition(PythonExpression(["'", target_mode, "'.strip().lower() == 'moving'"])),
    )

    return LaunchDescription([*declared, gazebo, policy, evader])
