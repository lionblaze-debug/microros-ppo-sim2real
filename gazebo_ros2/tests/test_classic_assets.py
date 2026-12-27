#!/usr/bin/env python3
"""Static consistency checks for the Gazebo Classic 11 (ROS 2 Humble) assets.

No ROS 2 / Gazebo needed - just parses the generated SDF/world, the ROS config
and the plugin sources, and verifies that they agree with each other:

    python tests/test_classic_assets.py
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]                   # gazebo_ros2
PKG = ROOT / "ros2_ws" / "src" / "microros_ppo_gz"
PLUGINS = ROOT / "ros2_ws" / "src" / "microros_ppo_gz_plugins"
WORLD = PKG / "worlds" / "pursuit_L6.world"
RED_SDF = PKG / "models" / "microros_red" / "model.sdf"
BLUE_SDF = PKG / "models" / "blue_target" / "model.sdf"
LAYOUT = ROOT / "gazebo_classic" / "layout.json"

PASS = 0


def check(condition: bool, message: str) -> None:
    global PASS
    if not condition:
        raise AssertionError(message)
    PASS += 1
    print(f"  ok  {message}")


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol


def floats(text: str):
    return [float(v) for v in (text or "").split()]


def all_elements(root, xpath: str):
    return root.findall(xpath)


def ros_info(plugin):
    """(namespace, {from: to}) from a plugin's <ros> block."""
    ros = plugin.find("ros")
    namespace = ros.findtext("namespace").strip() if ros is not None else ""
    mapping = {}
    if ros is not None:
        for remap in ros.findall("remapping"):
            source, _, target = (remap.text or "").partition(":=")
            mapping[source.strip()] = target.strip()
    return namespace, mapping


def main() -> None:
    cfg = yaml.safe_load((PKG / "config" / "pursuit.yaml").read_text(encoding="utf-8"))
    params = cfg["microros_ppo_gz_policy"]["ros__parameters"]
    layout_doc = yaml.safe_load((LAYOUT).read_text(encoding="utf-8"))
    layout = layout_doc["layout"]

    # ---------------------------------------------------------------- structure
    print("[structure]")
    for path in (WORLD, RED_SDF, BLUE_SDF, LAYOUT, ROOT / "onnx/actor40.onnx",
                 PKG / "models/microros_red/model.config", PKG / "models/blue_target/model.config",
                 PKG / "config/gazebo_params.yaml", PLUGINS / "CMakeLists.txt",
                 PLUGINS / "package.xml", PLUGINS / "src/joint_velocity_command.cpp"):
        check(path.is_file(), f"exists: {path.relative_to(ROOT)}")
    check(not (PKG / "config/gz_bridge.yaml").exists(), "no ros_gz bridge config (not used on Gazebo Classic)")

    # ---------------------------------------------------------------- SDF version
    print("[SDF 1.6 / classic-only]")
    world_root = ET.parse(WORLD).getroot()
    red_root = ET.parse(RED_SDF).getroot()
    blue_root = ET.parse(BLUE_SDF).getroot()
    for name, root in (("world", world_root), ("microros_red", red_root), ("blue_target", blue_root)):
        check(root.tag == "sdf" and root.get("version") == "1.6", f"{name}: <sdf version='1.6'>")
        text = ET.tostring(root, encoding="unicode")
        for token in ("gz-sim", "gz::sim", "gpu_lidar", "visibility_mask", "relative_to", "relative-to"):
            check(token not in text, f"{name}: does not contain '{token}'")
        for pose in root.iter("pose"):
            check(len(floats(pose.text)) == 6, f"{name}: pose '{pose.text}' has 6 numbers")
        for plugin in root.iter("plugin"):
            filename = plugin.get("filename", "")
            check(filename.endswith(".so") and not filename.startswith("gz-sim"),
                  f"{name}: plugin filename is a Gazebo Classic library ({filename})")

    # ---------------------------------------------------------------- red robot
    print("[microros_red: links / joints / collisions]")
    model = red_root.find("model")
    links = {link.get("name"): link for link in model.findall("link")}
    check(set(links) == {"base_link", "zq_Link", "zh_Link", "yq_Link", "yh_Link",
                         "imu_Link", "radar_Link", "jq1_Link", "jq2_Link"},
          "9 links as in the official URDF/MJCF")
    joints = {j.get("name"): j for j in model.findall("joint")}
    check(set(joints) == {"zq", "zh", "yq", "yh", "pan", "tilt", "imu_Link_fixed", "radar_Link_fixed"},
          "4 revolute wheel joints + 2 revolute gimbal joints + 2 fixed attachments")
    axes = {name: floats(joints[name].findtext("axis/xyz")) for name in ("zq", "zh", "yq", "yh")}
    check(axes == {"zq": [0, 1, 0], "zh": [0, 1, 0], "yq": [0, -1, 0], "yh": [0, -1, 0]},
          "wheel axes: left (zq, zh) +y, right (yq, yh) -y")
    for name in ("zq", "zh", "yq", "yh"):
        joint = joints[name]
        check(joint.get("type") == "revolute", f"{name}: revolute")
        check(close(joint.findtext("axis/limit/effort"), 0.12), f"{name}: effort 0.12 N*m")
    # 2-axis tracking gimbal: pan = jq1_Link on base_link about +z, tilt = jq2_Link on
    # jq1_Link about ~ -y (URDF jq1_Joint / jq2_Joint), travel = hardware_v11 sim_travel_deg
    check(joints["pan"].get("type") == "revolute"
          and joints["pan"].findtext("parent") == "base_link"
          and joints["pan"].findtext("child") == "jq1_Link"
          and floats(joints["pan"].findtext("axis/xyz")) == [0, 0, 1],
          "pan: revolute jq1_Link on base_link about +z")
    check(joints["tilt"].get("type") == "revolute"
          and joints["tilt"].findtext("parent") == "jq1_Link"
          and joints["tilt"].findtext("child") == "jq2_Link"
          and floats(joints["tilt"].findtext("axis/xyz")) == [0.0037845, -0.99999, 0],
          "tilt: revolute jq2_Link on jq1_Link about (0.0037845, -0.99999, 0)")
    check(close(joints["pan"].findtext("axis/limit/lower"), -math.pi / 2, 1e-6)
          and close(joints["pan"].findtext("axis/limit/upper"), math.pi / 2, 1e-6),
          "pan travel -90..+90 deg")
    check(close(joints["tilt"].findtext("axis/limit/lower"), math.radians(-60.0), 1e-6)
          and close(joints["tilt"].findtext("axis/limit/upper"), math.radians(30.0), 1e-6),
          "tilt travel -60..+30 deg")
    for name in ("pan", "tilt"):
        check(close(joints[name].findtext("axis/limit/effort"), 0.13), f"{name}: effort 0.13 N*m (servo)")
        check(close(joints[name].findtext("axis/limit/velocity"), 3.0), f"{name}: velocity limit 3 rad/s")
    check(close(links["zq_Link"].findtext("collision/geometry/cylinder/radius"), 0.024)
          and close(links["zh_Link"].findtext("collision/geometry/cylinder/radius"), 0.024)
          and close(links["yq_Link"].findtext("collision/geometry/cylinder/radius"), 0.024)
          and close(links["yh_Link"].findtext("collision/geometry/cylinder/radius"), 0.024),
          "wheel collision radius 0.024 m")
    # wheel centres: base_link (0.0455, +-0.0675, -0.02125) / (-0.0495, +-0.0675, -0.02125)
    expected_centres = {"zq_Link": (0.0455, 0.0675, -0.02125), "yq_Link": (0.0455, -0.0675, -0.02125),
                        "zh_Link": (-0.0495, 0.0675, -0.02125), "yh_Link": (-0.0495, -0.0675, -0.02125)}
    for name, xyz in expected_centres.items():
        got = floats(links[name].findtext("pose"))
        check(all(close(a, b) for a, b in zip(got[:3], xyz)) and all(v == 0 for v in got[3:]),
              f"{name}: absolute model-frame pose {xyz}")
    # every collision has friction + ODE soft contact
    for collision in model.iter("collision"):
        check(collision.find("surface/friction/ode/mu") is not None
              and collision.find("surface/contact/ode/kp") is not None,
              f"collision {collision.get('name')}: friction + contact block")
    # meshes referenced exist in the package models dir
    uris = [m.findtext("uri") for m in model.iter("mesh")]
    check(len(uris) == 9 and all(u.startswith("model://microros_red/meshes/") for u in uris),
          "9 mesh visuals use model://microros_red/meshes/<file>")
    mesh_dir = PKG / "models" / "microros_red" / "meshes"
    check(all((mesh_dir / u.rsplit("/", 1)[1]).is_file() for u in uris), "all referenced mesh files exist")

    # ---------------------------------------------------------------- sensors
    print("[sensors + classic ROS plugins]")
    lidar_sensor = links["radar_Link"].find("sensor")
    check(lidar_sensor.get("type") == "ray" and lidar_sensor.get("name") == "lidar",
          "radar_Link: <sensor type='ray' name='lidar'>")
    check(close(lidar_sensor.findtext("update_rate"), 10) and lidar_sensor.findtext("always_on") == "true",
          "lidar 10 Hz always_on")
    horiz = lidar_sensor.find("ray/scan/horizontal")
    samples = int(horiz.findtext("samples"))
    check(samples == 450 and close(horiz.findtext("min_angle"), -math.pi, 1e-6)
          and close(horiz.findtext("max_angle"), math.pi - 2 * math.pi / 450, 1e-6)
          and int(horiz.findtext("resolution")) == 1,
          "lidar: 450 samples, -pi .. pi - 2pi/450, resolution 1")
    check(close(lidar_sensor.findtext("ray/range/min"), 0.03)
          and close(lidar_sensor.findtext("ray/range/max"), 12.0)
          and close(lidar_sensor.findtext("ray/range/resolution"), 0.001),
          "lidar range 0.03-12 m, resolution 0.001")
    check(close(lidar_sensor.findtext("ray/noise/stddev"), 0.01)
          and lidar_sensor.findtext("ray/noise/type") == "gaussian",
          "lidar gaussian noise sigma 0.01 m inside <ray>")
    lidar_plugin = lidar_sensor.find("plugin")
    check(lidar_plugin.get("filename") == "libgazebo_ros_ray_sensor.so",
          "lidar plugin libgazebo_ros_ray_sensor.so")
    check(lidar_plugin.findtext("output_type") == "sensor_msgs/LaserScan"
          and lidar_plugin.findtext("frame_name") == "radar_Link",
          "lidar outputs sensor_msgs/LaserScan in frame radar_Link")
    ns, mapping = ros_info(lidar_plugin)
    check(ns == "/red" and mapping == {"~/out": "scan"}, "lidar: /red + ~/out:=scan -> /red/scan")

    cam_sensor = links["jq2_Link"].find("sensor")
    check(cam_sensor.get("type") == "camera" and cam_sensor.get("name") == "optics",
          "jq2_Link: <sensor type='camera' name='optics'>")
    check(floats(cam_sensor.findtext("pose")) == [0.027, 0.0, 0.006, 0.0, 0.0, 0.0],
          "camera mounted at optics site (0.027, 0, 0.006) of jq2_Link")
    check(int(cam_sensor.findtext("camera/image/width")) == 320
          and int(cam_sensor.findtext("camera/image/height")) == 206
          and cam_sensor.findtext("camera/image/format") == "R8G8B8",
          "camera 320x206 R8G8B8")
    check(close(cam_sensor.findtext("update_rate"), 15), "camera 15 Hz")
    check(close(cam_sensor.findtext("camera/clip/near"), 0.01)
          and close(cam_sensor.findtext("camera/clip/far"), 3.5), "camera clip 0.01-3.5 m")
    hfov_expected = 2 * math.atan(320 / 206 * math.tan(math.radians(55.0) / 2))
    check(close(cam_sensor.findtext("camera/horizontal_fov"), hfov_expected, 1e-6),
          f"camera HFOV {hfov_expected:.6f} rad from 320x206 VFOV 55 deg")
    cam_plugin = cam_sensor.find("plugin")
    check(cam_plugin.get("filename") == "libgazebo_ros_camera.so"
          and cam_plugin.findtext("camera_name") == "optics"
          and cam_plugin.findtext("frame_name") == "jq2_Link",
          "camera plugin libgazebo_ros_camera.so, camera_name optics, frame jq2_Link")
    ns, mapping = ros_info(cam_plugin)
    check(ns == "/red" and mapping == {"optics/image_raw": "image", "optics/camera_info": "camera_info"},
          "camera: /red + optics/image_raw:=image, optics/camera_info:=camera_info -> /red/image")

    imu_sensor = links["imu_Link"].find("sensor")
    check(imu_sensor.get("type") == "imu" and close(imu_sensor.findtext("update_rate"), 20),
          "imu_Link: imu sensor at 20 Hz")
    imu_plugin = imu_sensor.find("plugin")
    check(imu_plugin.get("filename") == "libgazebo_ros_imu_sensor.so"
          and imu_plugin.findtext("frame_name") == "imu_Link", "imu plugin libgazebo_ros_imu_sensor.so")
    ns, mapping = ros_info(imu_plugin)
    check(ns == "/red" and mapping == {"~/out": "imu"}, "imu: /red + ~/out:=imu -> /red/imu")

    # ---------------------------------------------------------------- model plugins
    print("[model plugins]")
    plugins = {p.get("name"): p for p in model.findall("plugin")}
    check(set(plugins) == {"wheel_velocity_controller", "gimbal_controller",
                           "ground_truth_p3d", "joint_state_publisher"},
          "4 model plugins: wheel velocity / gimbal / p3d / joint state")

    wheel = plugins["wheel_velocity_controller"]
    check(wheel.get("filename") == "libmicroros_ppo_gz_joint_velocity.so",
          "wheel plugin filename libmicroros_ppo_gz_joint_velocity.so")
    check([e.text for e in wheel.findall("joint_name")] and
          set(e.text for e in wheel.findall("joint_name")) == {"zq", "zh", "yq", "yh"},
          "wheel plugin lists all four wheel joints")
    ns, mapping = ros_info(wheel)
    check(ns == "/red" and mapping == {}, "wheel plugin namespace /red -> subscribes /red/ctrl/<joint>")
    check(close(wheel.findtext("max_torque"), 0.12), "wheel plugin max_torque 0.12 N*m")

    gimbal = plugins["gimbal_controller"]
    check(gimbal.get("filename") == "libmicroros_ppo_gz_joint_velocity.so"
          and [e.text for e in gimbal.findall("joint_name")] and
          set(e.text for e in gimbal.findall("joint_name")) == {"pan", "tilt"},
          "gimbal_controller: same joint velocity plugin on pan/tilt")
    ns, mapping = ros_info(gimbal)
    check(ns == "/red" and mapping == {}, "gimbal plugin namespace /red -> subscribes /red/ctrl/{pan,tilt}")
    check(close(gimbal.findtext("max_torque"), 0.13), "gimbal plugin max_torque 0.13 N*m (servo budget)")

    p3d = plugins["ground_truth_p3d"]
    check(p3d.get("filename") == "libgazebo_ros_p3d.so"
          and p3d.findtext("body_name") == "base_link"
          and p3d.findtext("frame_name") == "world"
          and close(p3d.findtext("update_rate"), 40)
          and close(p3d.findtext("gaussian_noise"), 0.0),
          "p3d: base_link pose in world, 40 Hz, no noise")
    ns, mapping = ros_info(p3d)
    check(ns == "/red" and mapping == {"odom": "ground_truth"}, "p3d: /red + odom:=ground_truth -> /red/ground_truth")

    jsp = plugins["joint_state_publisher"]
    check(jsp.get("filename") == "libgazebo_ros_joint_state_publisher.so"
          and close(jsp.findtext("update_rate"), 100)
          and set(e.text for e in jsp.findall("joint_name")) == {"zq", "zh", "yq", "yh", "pan", "tilt"},
          "joint_state_publisher: 4 wheels + 2 gimbal joints @ 100 Hz")
    ns, mapping = ros_info(jsp)
    check(ns == "/red" and mapping == {"joint_states": "joint_state"},
          "joint state: /red + joint_states:=joint_state -> /red/joint_state")

    # ---------------------------------------------------------------- C++ plugin package
    print("[C++ plugin package]")
    cpp = (PLUGINS / "src" / "joint_velocity_command.cpp").read_text(encoding="utf-8")
    cmake = (PLUGINS / "CMakeLists.txt").read_text(encoding="utf-8")
    pkg_xml = (PLUGINS / "package.xml").read_text(encoding="utf-8")
    check("GZ_REGISTER_MODEL_PLUGIN(MicrorosJointVelocity)" in cpp, "plugin registered with GZ_REGISTER_MODEL_PLUGIN")
    check('SetParam("vel", 0' in cpp and 'SetParam("fmax", 0' in cpp,
          "plugin drives joints via SetParam('fmax'/'vel') like gazebo_ros_diff_drive")
    check('"ctrl/" + joint_name' in cpp, "plugin subscribes relative topic ctrl/<joint> in its /red namespace")
    check("add_library(microros_ppo_gz_joint_velocity SHARED" in cmake,
          "CMake builds libmicroros_ppo_gz_joint_velocity.so")
    check("plugin_path" in pkg_xml and "gazebo_ros" in pkg_xml, "plugin package exports gazebo_ros plugin_path")

    # ---------------------------------------------------------------- world
    print("[world]")
    world = world_root.find("world")
    check(world.get("name") == "pursuit", "world name pursuit")
    check(close(world.findtext("physics/max_step_size"), 0.002)
          and close(world.findtext("physics/real_time_update_rate"), 500),
          "ODE physics: 2 ms step, 500 updates/s")
    # Gazebo 11.10.2/ODE 0.16.2 caps body angular speed to this world value:
    # 10.0 stalls every wheel above 10 rad/s (car spins in place), 100.0 is clean.
    check(float(world.findtext("physics/ode/constraints/contact_max_correcting_vel")) >= 100.0,
          "contact_max_correcting_vel >= 100 (must exceed the 24 rad/s wheel ceiling)")
    check(world.find("light") is not None and world.find("light").get("type") == "directional",
          "inline directional light (no online model://sun needed)")
    models = {m.get("name"): m for m in world.findall("model")}
    check("floor" in models and "obstacle0" in models and "obstacle1" in models and "obstacle2" in models
          and {"wall0_-1", "wall0_1", "wall1_-1", "wall1_1"} <= set(models),
          "floor + 4 walls + 3 obstacle boxes are inline models")
    check(models["floor"].findtext("link/collision/geometry/plane/size") == "6 6", "floor plane 6x6 m")
    for index, (x, y) in enumerate(layout["obstacles"]):
        obstacle = models[f"obstacle{index}"]
        pose = floats(obstacle.findtext("pose"))
        size = floats(obstacle.findtext("link/collision/geometry/box/size"))
        check(close(pose[0], x) and close(pose[1], y) and close(pose[2], 0.22)
              and size == [0.46, 0.46, 0.44],
              f"obstacle{index} at ({x}, {y}) size 0.46x0.46x0.44")
    wall_size = floats(models["wall0_1"].findtext("link/collision/geometry/box/size"))
    check(close(models["wall0_1"].findtext("pose").split()[0], 2.48) and wall_size == [0.1, 5.0, 0.36],
          "walls: 0.1 thick, 5.0 long, 0.36 high, centred at +-2.48")

    includes = {i.findtext("name"): floats(i.findtext("pose")) for i in world.findall("include")}
    check(set(includes) == {"microros_red", "blue_target"}, "world includes microros_red and blue_target")
    red_pose, blue_pose = includes["microros_red"], includes["blue_target"]
    check(close(red_pose[0], layout["red_xy"][0]) and close(red_pose[1], layout["red_xy"][1])
          and close(red_pose[2], layout["red_base_z"]) and close(red_pose[5], layout["red_yaw_rad"]),
          "red spawn pose == layout (0.011505, 1.430783, z 0.04525, yaw -1.242319)")
    check(close(blue_pose[0], layout["blue_xy"][0]) and close(blue_pose[1], layout["blue_xy"][1])
          and all(v == 0 for v in blue_pose[2:]),
          "blue spawn pose == layout (0.562651, 0.102049), yaw 0")

    blue_link = blue_root.find("model/link")
    shell = floats(blue_link.find("collision[@name='blue_shell']/geometry/box/size").text)
    marker = floats(blue_link.find("collision[@name='blue_marker']/geometry/box/size").text)
    check(shell == [0.174, 0.112, 0.058] and marker == [0.09, 0.10, 0.07],
          "blue target boxes 0.174x0.112x0.058 + 0.09x0.10x0.07")

    # ---------------------------------------------------------------- yaml <-> sdf <-> layout
    print("[config / layout consistency]")
    check(params["scan_topic"] == layout_doc["topics"]["scan"] == "/red/scan", "pursuit.yaml scan_topic")
    check(params["image_topic"] == layout_doc["topics"]["image"] == "/red/image", "pursuit.yaml image_topic")
    check(params["odom_topic"] == layout_doc["topics"]["ground_truth"] == "/red/ground_truth", "pursuit.yaml odom_topic")
    check(params["joint_state_topic"] == layout_doc["topics"]["joint_state"] == "/red/joint_state",
          "pursuit.yaml joint_state_topic")
    check(layout_doc["topics"]["ctrl_prefix"] == "/red/ctrl/", "ctrl prefix /red/ctrl/")
    check(close(params["blue_x"], layout["blue_xy"][0]) and close(params["blue_y"], layout["blue_xy"][1]),
          "pursuit.yaml blue target == layout")
    check(all(close(params[f"obstacle{i}_x"], layout["obstacles"][i][0])
              and close(params[f"obstacle{i}_y"], layout["obstacles"][i][1]) for i in range(3)),
          "pursuit.yaml obstacles == layout")
    check(params["camera_width"] == layout["camera"]["width"] == 320
          and params["camera_height"] == layout["camera"]["height"] == 206
          and close(params["camera_vfov_deg"], layout["camera"]["vfov_deg"]),
          "pursuit.yaml camera == layout")
    check(close(layout_doc["red"]["camera_hfov_rad"], hfov_expected, 1e-6), "layout.json hfov matches SDF")
    check(close(params["episode_seconds"], 24.0) and close(params["control_hz"], 20.0)
          and close(params["motor_hz"], 100.0), "pursuit.yaml rates: 20 Hz control, 100 Hz motor, 24 s episode")
    check(params["reset_world_service"] == "/reset_world", "reset service /reset_world")
    gazebo_params = yaml.safe_load((PKG / "config/gazebo_params.yaml").read_text(encoding="utf-8"))
    check(close(gazebo_params["gazebo"]["ros__parameters"]["publish_rate"], 500.0),
          "gazebo_params.yaml: gazebo publish_rate 500 Hz for /clock")

    # ---------------------------------------------------------------- packaging & launch
    print("[packaging / launch]")
    setup_py = (PKG / "setup.py").read_text(encoding="utf-8")
    for token in ("config/gazebo_params.yaml", "models/microros_red/model.sdf", "models/blue_target/model.sdf",
                  "actor40.onnx", "glob(\"worlds/*.world\")", "glob(\"models/microros_red/meshes/*\")"):
        check(token in setup_py, f"setup.py installs {token}")
    pkg_xml = (PKG / "package.xml").read_text(encoding="utf-8")
    check('gazebo_model_path="${prefix}/models"' in pkg_xml, "package.xml exports models as gazebo_model_path")
    check("ros_gz" not in pkg_xml, "package.xml has no ros_gz dependency")
    launch = (PKG / "launch/pursuit.launch.py").read_text(encoding="utf-8")
    for token in ('get_package_share_directory("gazebo_ros")', '"gazebo.launch.py"', '"params_file": gazebo_params',
                  '"worlds" / "pursuit_L6.world"', '"onnx" / "actor40.onnx"', "headless",
                  "_ensure_gazebo_resource_path", "GAZEBO_RESOURCE_PATH", "/usr/share/gazebo-11"):
        check(token in launch, f"launch uses {token}")
    check("parameter_bridge" not in launch and "ros_gz_bridge" not in launch.replace(
        "no ros_gz_bridge needed", ""), "launch does not start a ros_gz bridge")

    node_src = (PKG / "microros_ppo_gz/policy_node.py").read_text(encoding="utf-8")
    check("def camera_alive" in node_src and "waiting for fresh /red/image" in node_src,
          "policy_node gates closed loop on a live /red/image stream")
    check("camera_alive(now_sim)" in node_src, "motor watchdog also covers camera staleness")
    check("ExternalShutdownException" in node_src, "policy_node handles SIGINT shutdown cleanly")

    # ---------------------------------------------------------------- gimbal tracking (hardware_v11 "track")
    print("[gimbal tracking camera]")
    check(params["gimbal_mode"] == "track" and close(params["servo_hz"], 50.0),
          "pursuit.yaml: gimbal_mode track, servo_hz 50")
    check('DeclareLaunchArgument("gimbal_mode"' in launch and '"gimbal_mode": LaunchConfiguration("gimbal_mode")' in launch,
          "launch exposes gimbal_mode:=track|fixed and forwards it to the policy node")
    check(set(layout_doc["red"]["gimbal_joints"]) == {"pan", "tilt"},
          "layout.json lists the pan/tilt gimbal joints")
    for token, label in (("GimbalModel", "core.GimbalModel ported from hardware_v11"),
                         ("CameraChain", "core.CameraChain camera geometry"),
                         ("detect_target_full", "detector output: deviation + normalized bbox size"),
                         ("on_servo_tick", "50 Hz gimbal servo update timer"),
                         ("def _publish_gimbal", "gimbal joint velocity publisher"),
                         ("gimbal.at(stamp)", "bearing composed with the gimbal at capture time"),
                         ("set_gimbal_angles", "obs[38:40] filled from the gimbal estimate")):
        check(token in node_src, f"policy_node: {label}")
    core_src = (PKG / "microros_ppo_gz/core.py").read_text(encoding="utf-8")
    for token in ("class GimbalModel", "class CameraChain", "GIMBAL_KP_DEG = 45.0",
                  "GIMBAL_DELAY_S = 0.035", "GIMBAL_SCAN_DEG = 53.0",
                  "GIMBAL_SPAWN_RAD = np.array([-0.007530603549132903, -0.03510065285126908])"):
        check(token in core_src, f"core.py: {token}")
    for token, label in (("reset_to", "gimbal state re-seeded from pan/tilt joint_state after /reset_world"),
                         ("_current_gimbal_pos", "velocity reference held at the measured joint angle when idle"),
                         ("_stow_until", "gimbal stowed to the training spawn pose between episodes"),
                         ("_reset_pending_at", "deferred /reset_world request after the stow ramp")):
        check(token in node_src, f"policy_node: {label}")

    # blue shell visual must stay outside the blue HSV band (training fast vision sees only blue_marker)
    shell_visual = blue_link.find("visual[@name='blue_shell']")
    rgb = floats(shell_visual.findtext("material/diffuse"))[:3]
    saturation = (max(rgb) - min(rgb)) / max(rgb) * 255.0 if max(rgb) > 0 else 0.0
    check(saturation < float(params["hsv_low_s"]),
          f"blue_shell visual saturation {saturation:.0f} < hsv_low_s {params['hsv_low_s']} (marker-only detection)")
    marker_rgb = floats(blue_link.find("visual[@name='blue_marker']/material/diffuse").text)[:3]
    check(marker_rgb[2] > 0.9 and (marker_rgb[2] - marker_rgb[0]) / marker_rgb[2] * 255.0 > float(params["hsv_low_s"]),
          "blue_marker visual stays inside the blue HSV band")

    # ---------------------------------------------------------------- Stage-2: non-privileged range + moving target
    print("[stage-2: LiDAR-cluster fusion + moving blue target]")
    moving_world = PKG / "worlds" / "pursuit_L6_moving.world"
    moving_sdf = PKG / "models" / "blue_target_moving" / "model.sdf"
    check(moving_world.is_file() and moving_sdf.is_file(),
          "moving target world and blue_target_moving model are generated")
    check("world_moving" in layout_doc and "blue_moving" in layout_doc,
          "layout.json records the moving world and moving target")
    mw = ET.parse(moving_world).getroot().find("world")
    state = mw.find("plugin[@name='gazebo_ros_state']")
    check(state is not None and state.get("filename") == "libgazebo_ros_state.so",
          "moving world loads libgazebo_ros_state.so (/gazebo/model_states truth)")
    mincs = {i.findtext("name"): i for i in mw.findall("include")}
    check(set(mincs) == {"microros_red", "blue_target"}
          and mincs["blue_target"].findtext("uri") == "model://blue_target_moving",
          "moving world includes the kinematic blue_target_moving model")
    bm = ET.parse(moving_sdf).getroot().find("model")
    check(close(floats(mincs["blue_target"].findtext("pose"))[2], 0.03)
          and bm.findtext("link/gravity") == "false",
          "moving blue floats at z=0.03 (gravity off) so the lidar plane still hits its marker")
    check(bm.get("name") == "blue_target_moving" and bm.findtext("static") == "false"
          and bm.find("link/inertial") is not None,
          "blue_target_moving is dynamic with an inertial block")
    pm = bm.find("plugin[@name='planar_move']")
    check(pm is not None and pm.get("filename") == "libgazebo_ros_planar_move.so",
          "blue_target_moving uses libgazebo_ros_planar_move.so")
    ns, remap = ros_info(pm) if pm is not None else ("", {})
    check(ns == "/blue" and remap.get("cmd_vel") == "cmd_vel" and remap.get("odom") == "ground_truth",
          "planar_move: /blue/cmd_vel in, /blue/ground_truth out")
    check(pm is not None and pm.findtext("publish_odom") == "true"
          and pm.findtext("publish_odom_tf") == "false",
          "planar_move publishes odometry only (truth pose comes from model_states)")
    # geometry must stay identical to the static target (the policy was trained on it)
    static_boxes = {e.get("name"): e.findtext("geometry/box/size")
                    for e in blue_root.find("model/link").findall("collision")}
    moving_boxes = {e.get("name"): e.findtext("geometry/box/size")
                    for e in bm.find("link").findall("collision")}
    check(static_boxes == moving_boxes, "moving target collision boxes == static target boxes")
    check(params["fusion_mode"] == "stage2", "pursuit.yaml: fusion_mode stage2 (non-privileged range)")
    check(params["model_states_topic"] == "/gazebo/model_states" and params["blue_model_name"] == "blue_target",
          "pursuit.yaml: model_states truth topic + blue model name")
    for token in ('DeclareLaunchArgument("fusion_mode"', 'DeclareLaunchArgument("target_mode"',
                  'DeclareLaunchArgument("blue_speed_min"', 'DeclareLaunchArgument("blue_start_delay_s"',
                  'DeclareLaunchArgument("blue_pause_s"', 'DeclareLaunchArgument("blue_seed"',
                  'executable="blue_evader"', "pursuit_L6_moving.world", 'IfCondition('):
        check(token in launch, f"launch: {token}")
    for token in ("blue_target_moving/model.config", "blue_target_moving/model.sdf",
                  "blue_evader = microros_ppo_gz.blue_evader:main"):
        check(token in setup_py, f"setup.py: {token}")
    for token in ("<exec_depend>gazebo_msgs</exec_depend>", "<exec_depend>geometry_msgs</exec_depend>"):
        check(token in pkg_xml, f"package.xml: {token}")
    for token, label in (("detect_target_full", "bbox detector output (width/height normalized)"),
                         ("FusionTracker", "Stage-2 camera + LiDAR cluster tracker"),
                         ("FUSION_SCAN_SLOP_S = 0.075", "scan-camera pairing window"),
                         ("FUSION_SCORE_MARGIN = 0.12", "ambiguous cluster rejection margin"),
                         ("FUSION_DEPTH_RATIO = (0.38, 2.0)", "apparent-size depth gate"),
                         ("def camera_missing", "coasting when the camera misses"),
                         ("set_blue_truth", "monitor accepts live blue truth")):
        check(token in core_src, f"core.py: {label}")
    for token, label in (("fusion_mode", "fusion_mode parameter"),
                         ("on_camera_frame(", "stage2 camera frame path"),
                         ("on_model_states", "blue truth subscription"),
                         ("camera_pos_base", "camera optical centre passed to fusion"),
                         ("distance_m=", "true distance in status")):
        check(token in node_src, f"policy_node: {label}")
    evader_src = (PKG / "microros_ppo_gz/blue_evader.py").read_text(encoding="utf-8")
    check("pause_s" in evader_src and "pause_until" in evader_src and "def choose_goal" in evader_src
          and "clearances" in evader_src,
          "blue_evader: waypoint evader with clearance probes + optional waypoint pauses")
    check("blue_target_moving" not in WORLD.read_text(encoding="utf-8")
          and "gazebo_ros_state" not in WORLD.read_text(encoding="utf-8"),
          "static L6 world is unchanged (Stage-1 A/B still reproducible)")

    print(f"\nALL {PASS} CLASSIC ASSET CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("FAILED:", exc)
        sys.exit(1)
