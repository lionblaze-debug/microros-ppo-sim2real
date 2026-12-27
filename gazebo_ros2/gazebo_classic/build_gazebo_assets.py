#!/usr/bin/env python3
"""Generate Gazebo Classic 11 (SDF 1.6) assets for the L6 static-target scene.

This is the Gazebo **Classic** (ROS 2 Humble) variant of the L6 rebuild. It
replaces ``gazebo_gz_harmonic_reference/build_gazebo_assets.py`` (gz-sim 8,
used with ROS 2 Jazzy). Differences from the gz-sim version:

  * SDF 1.6 (sdformat9 / Gazebo 11), no ``gz::sim`` plugins, no
    ``gpu_lidar``/``visibility_mask`` and no ``<lidar>`` element;
  * lidar is a CPU ``<sensor type="ray">`` (450 rays @ 10 Hz, sigma 0.01 m)
    published by ``libgazebo_ros_ray_sensor.so`` (LaserScan) on /red/scan;
  * camera (320x206, 15 Hz, VFOV 55 deg, R8G8B8) published by
    ``libgazebo_ros_camera.so`` on /red/image (rgb8, like the gz bridge);
  * IMU published by ``libgazebo_ros_imu_sensor.so`` on /red/imu;
  * wheel joint velocities are commanded through ``std_msgs/Float64`` on
    /red/ctrl/<joint> (libmicroros_ppo_gz_joint_velocity.so, shipped in
    ros2_ws/src/microros_ppo_gz_plugins);
  * ground-truth base pose (world frame) is published by libgazebo_ros_p3d.so
    on /red/ground_truth (40 Hz);
  * wheel joint states are published by libgazebo_ros_joint_state_publisher.so
    on /red/joint_state (100 Hz, position + velocity, wheels + pan/tilt);
  * the camera sits on a 2-axis gimbal: jq1_Link/jq2_Link are revolute `pan`
    (+z, +-90 deg) and `tilt` (~ -y, -60..+30 deg) joints driven through
    /red/ctrl/pan, /red/ctrl/tilt by a second instance of the joint velocity
    plugin (torque 0.13 N*m), mirroring hardware_v11's tracking camera;
  * link poses are written as absolute model-frame poses (no pose relative_to),
    which keeps the file readable by every sdformat9 version;
  * every collision surface carries ODE soft-contact parameters
    (kp/kd/max_vel/min_depth) tuned for the 24 mm wheels at a 2 ms step.

Layout (defaults, from checkpoints/step_000794624/rollout_audit.json and the
L4 spawn rule in envs/pursuit_env.py):
  arena interior half-width 2.43 m, walls 0.36 m tall centred at +-2.48 m
  red   : (0.011505, 1.430783), yaw -1.242319 rad, base_link z = 0.04525
  blue  : (0.562651, 0.102049), static target (shell + marker boxes)
  3 square obstacles 0.46 x 0.46 x 0.44 m at (-1.18,-1.12) (-0.49,0) (1.15,-1.08)

Outputs (inside the ROS 2 package so they are installed automatically):
  ros2_ws/src/microros_ppo_gz/models/microros_red/{model.sdf,model.config,meshes/*}
  ros2_ws/src/microros_ppo_gz/models/blue_target/{model.sdf,model.config}
  ros2_ws/src/microros_ppo_gz/worlds/pursuit_L6.world
  gazebo_classic/layout.json (informational; must match config/pursuit.yaml)

Usage:
    python build_gazebo_assets.py [-q]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # gazebo_ros2/gazebo_classic
GZ2 = HERE.parent                                # gazebo_ros2
ROOT = GZ2.parent                                # project root
PKG = GZ2 / "ros2_ws" / "src" / "microros_ppo_gz"
MJ = ROOT / "assets" / "mujoco"
OFFICIAL_MESHES = ROOT / "assets/official/yahboomcar_ws/src/yahboomcar_description/meshes"
OUT_MODELS = PKG / "models"
OUT_WORLDS = PKG / "worlds"

SDF_VERSION = "1.6"

# 2-axis tracking gimbal (hardware_v11 camera chain): pan = jq1_Link on base_link
# about +z, tilt = jq2_Link on jq1_Link about (0.0037845, -0.99999, 0). Travel
# limits are hardware_v11 servo sim_travel_deg = [[-90, 90], [-60, 30]]; the
# torque budget is the servo forcerange (+-0.13 N*m). The camera rides on jq2_Link.
GIMBAL_JOINTS = {
    "jq1_Link": dict(name="pan", axis="0 0 1",
                     lower=-math.pi / 2, upper=math.pi / 2),
    "jq2_Link": dict(name="tilt", axis="0.0037845 -0.99999 0",
                     lower=math.radians(-60.0), upper=math.radians(30.0)),
}
GIMBAL_EFFORT = 0.13
GIMBAL_VELOCITY = 3.0        # above the 125 deg/s (2.18 rad/s) servo slew limit

# --- layout (keep in sync with ros2_ws/.../config/pursuit.yaml) --------------
LAYOUT = dict(
    arena_half=2.43,
    red_xy=[0.011505182791445634, 1.430782635270711],
    red_base_z=0.04525,
    red_yaw_rad=-1.2423190543783444,
    blue_xy=[0.5626508136391164, 0.10204923139010136],
    blue_yaw_rad=0.0,
    obstacles=[[-1.18, -1.12], [-0.49, 0.0], [1.15, -1.08]],
    obstacle_size=[0.46, 0.46, 0.44],
    wall_offset=2.48, wall_half_thickness=0.05, wall_half_length=2.5, wall_half_height=0.18,
    control_dt=0.05, physics_dt=0.002,
    red=dict(radius=0.024, half_track=0.115, v_max=0.48, omega_max=3.0, wheel_max=24.0, torque=0.12),
    blue=dict(radius=0.03),
    lidar=dict(hz=10, count=450, min=0.03, max=12.0, noise=0.01),
    camera=dict(hz=15, width=320, height=206, vfov_deg=55.0, range=3.5),
    imu_hz=20,
    odom_hz=40,
    joint_state_hz=100,
    # ODE soft-contact parameters for the 2 ms step (28 mm wheels, 0.355 kg robot)
    ode_contact=dict(kp=1e7, kd=100.0, max_vel=0.1, min_depth=0.001),
)

# ROS topics published by the classic plugins (must match config/pursuit.yaml)
TOPICS = dict(
    scan="/red/scan",
    image="/red/image",
    camera_info="/red/camera_info",
    imu="/red/imu",
    ground_truth="/red/ground_truth",
    joint_state="/red/joint_state",
    ctrl_prefix="/red/ctrl/",
)


def num(value: float) -> str:
    return format(float(value), ".10g")


def vec(values) -> str:
    return " ".join(num(v) for v in values)


def add(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if text is not None:
        node.text = str(text)
    return node


def pose(parent, xyz="0 0 0", rpy="0 0 0"):
    return add(parent, "pose", f"{xyz} {rpy}")


def save(path: Path, root: ET.Element) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.tostring(root)  # sanity: serialisable before writing
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def parse_rgba(text, default=(0.5, 0.5, 0.5, 1.0)):
    if not text:
        return tuple(float(v) for v in default)
    values = [float(v) for v in text.split()]
    return tuple(values) if len(values) == 4 else tuple(float(v) for v in default)


def material(visual, rgba):
    """Gazebo Classic fixed-function material (ambient + diffuse + specular)."""
    text = " ".join(num(v) for v in rgba)
    node = add(visual, "material")
    add(node, "ambient", text)
    add(node, "diffuse", text)
    add(node, "specular", "0.1 0.1 0.1 1")
    return node


def surface(collision, mu: float) -> None:
    """ODE friction + soft-contact parameters for one collision element."""
    node = add(collision, "surface")
    friction = add(add(node, "friction"), "ode")
    add(friction, "mu", num(mu))
    add(friction, "mu2", num(mu))
    contact = add(add(node, "contact"), "ode")
    add(contact, "kp", num(LAYOUT["ode_contact"]["kp"]))
    add(contact, "kd", num(LAYOUT["ode_contact"]["kd"]))
    add(contact, "max_vel", num(LAYOUT["ode_contact"]["max_vel"]))
    add(contact, "min_depth", num(LAYOUT["ode_contact"]["min_depth"]))


def ros_block(plugin, namespace: str, remappings=()) -> None:
    ros = add(plugin, "ros")
    add(ros, "namespace", namespace)
    for source, target in remappings:
        add(ros, "remapping", f"{source}:={target}")


def model_config(name: str, description: str) -> ET.Element:
    config = ET.Element("model")
    add(config, "name", name)
    add(config, "version", "1.0")
    add(config, "sdf", "model.sdf", version=SDF_VERSION)
    add(add(config, "author"), "name", "MicroROS-PPO export")
    add(add(config, "description"), "text", description)
    return config


# --------------------------------------------------------------------------- #
# Red robot from MJCF (assets/mujoco/microros_robot.xml)
# --------------------------------------------------------------------------- #
def build_red() -> dict:
    xml = ET.parse(MJ / "microros_robot.xml").getroot()
    main = xml.find("worldbody/body")
    mesh_files = {m.get("name"): Path(m.get("file")).name for m in xml.findall("asset/mesh")}
    actuators = {a.get("joint"): a for a in xml.findall("actuator/velocity")}
    cameras = LAYOUT["camera"]
    lidar = LAYOUT["lidar"]
    hfov = 2 * math.atan(cameras["width"] / cameras["height"]
                         * math.tan(math.radians(cameras["vfov_deg"] / 2)))

    root = ET.Element("sdf", version=SDF_VERSION)
    model = add(root, "model", name="microros_red")
    pose(model)
    add(model, "static", "false")
    add(model, "self_collide", "false")

    sources = {}
    for mesh_name, filename in mesh_files.items():
        if filename.endswith(".obj"):
            sources[filename] = MJ / filename          # imu_Link.obj
        else:
            sources[filename] = OFFICIAL_MESHES / filename
    for filename, source in sources.items():
        if not source.is_file():
            raise FileNotFoundError(source)

    joints = []
    gimbal_joints = []
    copied = set()

    def add_lidar_sensor(link):
        sensor = add(link, "sensor", name="lidar", type="ray")
        pose(sensor)
        add(sensor, "always_on", "true")
        add(sensor, "visualize", "false")
        add(sensor, "update_rate", num(lidar["hz"]))
        ray = add(sensor, "ray")
        horiz = add(add(ray, "scan"), "horizontal")
        add(horiz, "samples", str(lidar["count"]))
        add(horiz, "resolution", "1")
        add(horiz, "min_angle", num(-math.pi))
        add(horiz, "max_angle", num(math.pi - 2 * math.pi / lidar["count"]))
        limits = add(ray, "range")
        add(limits, "min", num(lidar["min"]))
        add(limits, "max", num(lidar["max"]))
        add(limits, "resolution", "0.001")
        noise = add(ray, "noise")
        add(noise, "type", "gaussian")
        add(noise, "mean", "0")
        add(noise, "stddev", num(lidar["noise"]))
        plugin = add(sensor, "plugin", name="lidar_ros", filename="libgazebo_ros_ray_sensor.so")
        ros_block(plugin, "/red", [("~/out", "scan")])
        add(plugin, "output_type", "sensor_msgs/LaserScan")
        add(plugin, "frame_name", "radar_Link")

    def add_camera_sensor(link, body):
        optics = next(s for s in body.findall("site") if s.get("name") == "optics")
        sensor = add(link, "sensor", name="optics", type="camera")
        pose(sensor, vec([float(v) for v in optics.get("pos", "0 0 0").split()]))
        add(sensor, "always_on", "true")
        add(sensor, "visualize", "false")
        add(sensor, "update_rate", num(cameras["hz"]))
        camera = add(sensor, "camera", name="optics")
        add(camera, "horizontal_fov", num(hfov))
        image = add(camera, "image")
        add(image, "width", str(cameras["width"]))
        add(image, "height", str(cameras["height"]))
        add(image, "format", "R8G8B8")
        clip = add(camera, "clip")
        add(clip, "near", "0.01")
        add(clip, "far", num(cameras["range"]))
        plugin = add(sensor, "plugin", name="camera_ros", filename="libgazebo_ros_camera.so")
        # camera_name defaults to the sensor name ("optics") -> topics optics/image_raw,
        # optics/camera_info; remap them to /red/image and /red/camera_info.
        ros_block(plugin, "/red", [("optics/image_raw", "image"), ("optics/camera_info", "camera_info")])
        add(plugin, "camera_name", "optics")
        add(plugin, "frame_name", "jq2_Link")

    def add_imu_sensor(link):
        sensor = add(link, "sensor", name="imu", type="imu")
        pose(sensor)
        add(sensor, "always_on", "true")
        add(sensor, "update_rate", num(LAYOUT["imu_hz"]))
        imu = add(sensor, "imu")
        angular = add(imu, "angular_velocity")
        for axis in ("x", "y", "z"):
            noise = add(add(angular, axis), "noise", type="gaussian")
            add(noise, "mean", "0")
            add(noise, "stddev", "0.0002")
        linear = add(imu, "linear_acceleration")
        for axis in ("x", "y", "z"):
            noise = add(add(linear, axis), "noise", type="gaussian")
            add(noise, "mean", "0")
            add(noise, "stddev", "0.017")
        plugin = add(sensor, "plugin", name="imu_ros", filename="libgazebo_ros_imu_sensor.so")
        ros_block(plugin, "/red", [("~/out", "imu")])
        add(plugin, "frame_name", "imu_Link")

    def emit(body, origin: np.ndarray):
        name = body.get("name")
        link = add(model, "link", name=name)
        pose(link, vec(origin))
        inertial = body.find("inertial")
        if inertial is not None:
            node = add(link, "inertial")
            pose(node, inertial.get("pos", "0 0 0"))
            add(node, "mass", inertial.get("mass"))
            ixx, iyy, izz, ixy, ixz, iyz = (float(v) for v in inertial.get("fullinertia").split())
            inertia = add(node, "inertia")
            for tag, value in zip(("ixx", "iyy", "izz", "ixy", "ixz", "iyz"),
                                  (ixx, iyy, izz, ixy, ixz, iyz)):
                add(inertia, tag, num(value))
        for geom in body.findall("geom"):
            gtype = geom.get("type")
            rgba = parse_rgba(geom.get("rgba")) if geom.get("rgba") else None
            if gtype == "mesh":
                filename = mesh_files[geom.get("mesh")]
                copied.add(filename)
                visual = add(link, "visual", name=geom.get("name") or f"{name}_mesh")
                pose(visual, geom.get("pos", "0 0 0"), geom.get("euler", "0 0 0"))
                mesh = add(add(visual, "geometry"), "mesh")
                add(mesh, "uri", f"model://microros_red/meshes/{filename}")
                material(visual, rgba or (0.5, 0.5, 0.5, 1.0))
            else:
                sizes = [float(v) for v in geom.get("size").split()]
                rpy = "1.5707963267948966 0 0" if geom.get("quat") else geom.get("euler", "0 0 0")
                collision = add(link, "collision", name=geom.get("name"))
                pose(collision, geom.get("pos", "0 0 0"), rpy)
                geometry = add(collision, "geometry")
                if gtype == "box":
                    add(add(geometry, "box"), "size", vec([2 * v for v in sizes]))
                elif gtype == "cylinder":
                    add(add(geometry, "cylinder"), "radius", num(sizes[0]))
                    add(geometry[-1], "length", num(2 * sizes[1]))
                else:
                    raise ValueError(f"Unsupported geom type: {gtype}")
                friction_text = geom.get("friction")
                mu = float(friction_text.split()[0]) if friction_text else 0.8
                surface(collision, mu)
                if rgba and rgba[3] > 0:               # visible proxy geom -> also visual
                    visual = add(link, "visual", name=geom.get("name"))
                    pose(visual, geom.get("pos", "0 0 0"), rpy)
                    geometry = add(visual, "geometry")
                    if gtype == "box":
                        add(add(geometry, "box"), "size", vec([2 * v for v in sizes]))
                    else:
                        add(add(geometry, "cylinder"), "radius", num(sizes[0]))
                        add(geometry[-1], "length", num(2 * sizes[1]))
                    material(visual, rgba)

        # sensors attached to specific links (same sites as the MJCF)
        if name == "radar_Link":
            add_lidar_sensor(link)
        elif name == "jq2_Link":
            add_camera_sensor(link, body)
        elif name == "imu_Link":
            add_imu_sensor(link)

        for child in body.findall("body"):
            euler = child.get("euler")
            if euler and any(abs(float(v)) > 1e-12 for v in euler.split()):
                raise ValueError(f"non-zero body euler not supported: {child.get('name')} {euler}")
            offset = np.array([float(v) for v in child.get("pos", "0 0 0").split()], dtype=np.float64)
            child_name = child.get("name")
            emit(child, origin + offset)
            source = child.find("joint")
            if source is None:                      # fixed attachment in the MJCF (jq1/jq2/imu/radar)
                gimbal = GIMBAL_JOINTS.get(child_name)
                if gimbal is not None:
                    # pan/tilt gimbal joints of the tracking camera (hardware_v11 "track" mode)
                    joint = add(model, "joint", name=gimbal["name"], type="revolute")
                    add(joint, "parent", name)
                    add(joint, "child", child_name)
                    axis = add(joint, "axis")
                    add(axis, "xyz", gimbal["axis"])
                    limit = add(axis, "limit")
                    add(limit, "lower", num(gimbal["lower"]))
                    add(limit, "upper", num(gimbal["upper"]))
                    add(limit, "effort", num(GIMBAL_EFFORT))
                    add(limit, "velocity", num(GIMBAL_VELOCITY))
                    add(add(axis, "dynamics"), "damping", "0.002")
                    gimbal_joints.append(gimbal["name"])
                    continue
                joint = add(model, "joint", name=f"{child_name}_fixed", type="fixed")
                add(joint, "parent", name)
                add(joint, "child", child_name)
                continue
            joint_name = source.get("name")
            actuator = actuators[joint_name]
            effort = abs(float(actuator.get("forcerange").split()[1]))
            damping = float(source.get("damping", "0.0001"))
            joint = add(model, "joint", name=joint_name, type="revolute")
            add(joint, "parent", name)
            add(joint, "child", child_name)
            axis = add(joint, "axis")
            add(axis, "xyz", source.get("axis"))
            limit = add(axis, "limit")
            add(limit, "lower", "-1e6")
            add(limit, "upper", "1e6")
            add(limit, "effort", num(effort))
            add(limit, "velocity", "1000")
            add(add(axis, "dynamics"), "damping", num(damping))
            joints.append(joint_name)

    emit(main, np.zeros(3))

    # --- model plugins (Gazebo Classic / ROS 2 Humble) ----------------------
    # 1) four-wheel velocity command: /red/ctrl/<joint> (std_msgs/Float64, rad/s,
    #    signed joint velocity) applied at every physics step.
    plugin = add(model, "plugin", name="wheel_velocity_controller",
                 filename="libmicroros_ppo_gz_joint_velocity.so")
    ros_block(plugin, "/red")
    add(plugin, "max_torque", num(LAYOUT["red"]["torque"]))
    for joint_name in joints:
        add(plugin, "joint_name", joint_name)

    # 1b) pan/tilt gimbal: same velocity-motor plugin, torque budget 0.13 N*m.
    #     /red/ctrl/pan, /red/ctrl/tilt carry the slew-limited joint velocity that
    #     follows the hardware_v11 Gimbal("track") position trajectory.
    plugin = add(model, "plugin", name="gimbal_controller",
                 filename="libmicroros_ppo_gz_joint_velocity.so")
    ros_block(plugin, "/red")
    add(plugin, "max_torque", num(GIMBAL_EFFORT))
    for joint_name in gimbal_joints:
        add(plugin, "joint_name", joint_name)

    # 2) ground-truth base_link pose in world -> /red/ground_truth (nav_msgs/Odometry)
    plugin = add(model, "plugin", name="ground_truth_p3d", filename="libgazebo_ros_p3d.so")
    ros_block(plugin, "/red", [("odom", "ground_truth")])
    add(plugin, "body_name", "base_link")
    add(plugin, "frame_name", "world")
    add(plugin, "update_rate", num(LAYOUT["odom_hz"]))
    add(plugin, "gaussian_noise", "0")

    # 3) wheel joint states -> /red/joint_state (sensor_msgs/JointState, pos + vel)
    plugin = add(model, "plugin", name="joint_state_publisher",
                 filename="libgazebo_ros_joint_state_publisher.so")
    ros_block(plugin, "/red", [("joint_states", "joint_state")])
    add(plugin, "update_rate", num(LAYOUT["joint_state_hz"]))
    for joint_name in list(joints) + list(gimbal_joints):
        add(plugin, "joint_name", joint_name)

    directory = OUT_MODELS / "microros_red"
    save(directory / "model.sdf", root)
    save(directory / "model.config",
         model_config("microros_red", "MicroROS 4-wheel differential robot with lidar/camera/imu"))
    mesh_dir = directory / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for filename in sorted(copied):
        shutil.copyfile(sources[filename], mesh_dir / filename)
    return dict(joints=joints, gimbal_joints=gimbal_joints, meshes=sorted(copied),
                camera_hfov_rad=hfov)


# --------------------------------------------------------------------------- #
# Static blue target (two boxes, same footprint/height as evader_robot.xml)
# --------------------------------------------------------------------------- #
def build_blue() -> dict:
    root = ET.Element("sdf", version=SDF_VERSION)
    model = add(root, "model", name="blue_target")
    pose(model)
    add(model, "static", "true")
    add(model, "self_collide", "false")
    link = add(model, "link", name="blue_body")
    pose(link)

    def box(name, center_z, size, rgba, mu=0.8):
        for kind in ("collision", "visual"):
            node = add(link, kind, name=name)
            pose(node, f"0 0 {num(center_z)}")
            add(add(add(node, "geometry"), "box"), "size", vec(size))
            if kind == "collision":
                surface(node, mu)
            else:
                material(node, rgba)

    # evader_robot.xml: shell half (0.087,0.056,0.029) at body z=+0.02; marker half (0.045,0.05,0.035) at +0.078
    # body origin is at world z=0.039 -> shell centre 0.059, marker centre 0.117
    # The training stack uses hardware_v11 "fast" vision, which ray-casts only the
    # blue_marker box (blue_shell is ignored). The Gazebo node detects the target
    # from the rendered image by HSV, so the shell visual is kept out of the blue
    # HSV band (neutral slate, saturation ~50 < low_s 75); otherwise the blob
    # merges shell + marker and its centre drops by ~2.7 cm, biasing the vertical
    # image deviation and the gimbal tilt estimate. Collision is unchanged.
    box("blue_shell", 0.059, (0.174, 0.112, 0.058), (0.20, 0.21, 0.25, 1.0))
    box("blue_marker", 0.117, (0.09, 0.10, 0.07), (0.03, 0.4, 1.0, 1.0))

    directory = OUT_MODELS / "blue_target"
    save(directory / "model.sdf", root)
    save(directory / "model.config", model_config("blue_target", "Static blue target of the L6 pursuit scene"))
    return dict(shell_size=[0.174, 0.112, 0.058], marker_size=[0.09, 0.10, 0.07])


# --------------------------------------------------------------------------- #
# Moving blue target (Stage-2): same boxes, driven kinematically by
# libgazebo_ros_planar_move.so (/blue/cmd_vel -> /blue/ground_truth)
# --------------------------------------------------------------------------- #
def build_blue_moving() -> dict:
    root = ET.Element("sdf", version=SDF_VERSION)
    model = add(root, "model", name="blue_target_moving")
    pose(model)
    add(model, "static", "false")
    add(model, "self_collide", "false")
    link = add(model, "link", name="blue_body")
    pose(link)
    # gravity off: keep the target at the same height as the static target (body z=0.03,
    # shell bottom 0.06 m above the floor -> marker spans z 0.112-0.182 m). A resting
    # dynamic body settles with its shell on the floor and its marker top at 0.122 m,
    # 2 mm below the red lidar plane (z~0.124 m), which made the moving target invisible
    # to /red/scan. With gravity disabled planar_move still drives the body kinematically.
    add(link, "gravity", "false")
    inertial = add(link, "inertial")
    pose(inertial, "0 0 0.06")
    add(inertial, "mass", "1.2")
    inertia = add(inertial, "inertia")
    for key, value in (("ixx", 0.004), ("iyy", 0.004), ("izz", 0.006),
                       ("ixy", 0.0), ("ixz", 0.0), ("iyz", 0.0)):
        add(inertia, key, num(value))

    def box(name, center_z, size, rgba):
        for kind in ("collision", "visual"):
            node = add(link, kind, name=name)
            pose(node, f"0 0 {num(center_z)}")
            add(add(add(node, "geometry"), "box"), "size", vec(size))
            if kind == "collision":
                # low sliding friction: planar_move drives the body kinematically and a
                # collision with the red car must not make the target snag on the floor
                surface(node, 0.15)
            else:
                material(node, rgba)

    box("blue_shell", 0.059, (0.174, 0.112, 0.058), (0.20, 0.21, 0.25, 1.0))
    box("blue_marker", 0.117, (0.09, 0.10, 0.07), (0.03, 0.4, 1.0, 1.0))

    plugin = add(model, "plugin", name="planar_move", filename="libgazebo_ros_planar_move.so")
    ros_block(plugin, "/blue", [("cmd_vel", "cmd_vel"), ("odom", "ground_truth")])
    add(plugin, "update_rate", "50.0")
    add(plugin, "publish_odom", "true")
    add(plugin, "publish_odom_tf", "false")
    add(plugin, "publish_wheel_tf", "false")
    add(plugin, "odometry_frame", "odom")
    add(plugin, "robot_base_frame", "blue_body")

    directory = OUT_MODELS / "blue_target_moving"
    save(directory / "model.sdf", root)
    save(directory / "model.config",
         model_config("blue_target_moving", "Kinematic moving blue target (Stage-2 pursuit scene)"))
    return dict(shell_size=[0.174, 0.112, 0.058], marker_size=[0.09, 0.10, 0.07])


# --------------------------------------------------------------------------- #
# World (Gazebo Classic .world, SDF 1.6)
# --------------------------------------------------------------------------- #
def build_world(moving: bool = False) -> dict:
    root = ET.Element("sdf", version=SDF_VERSION)
    world = add(root, "world", name="pursuit")
    add(world, "gravity", "0 0 -9.8")

    physics = add(world, "physics", type="ode")
    add(physics, "max_step_size", num(LAYOUT["physics_dt"]))
    add(physics, "real_time_update_rate", num(round(1.0 / LAYOUT["physics_dt"])))
    ode = add(physics, "ode")
    solver = add(ode, "solver")
    add(solver, "type", "quick")
    add(solver, "iters", "100")
    add(solver, "sor", "1.3")
    constraints = add(ode, "constraints")
    add(constraints, "cfm", "0.0")
    add(constraints, "erp", "0.2")
    # Gazebo 11's ODE wrapper caps every rigid body's angular velocity at this
    # value (verified on 11.10.2/ODE 0.16.2: 10.0 -> wheels stall/flip above
    # 10 rad/s, 100.0 -> wheels track commands up to at least 16 rad/s). The
    # 24 rad/s wheel ceiling needs headroom, so keep it well above 24.
    add(constraints, "contact_max_correcting_vel", "100.0")
    add(constraints, "contact_surface_layer", "0.001")

    scene = add(world, "scene")
    add(scene, "ambient", "0.55 0.55 0.55 1")
    add(scene, "background", "0.7 0.7 0.7 1")
    add(scene, "shadows", "false")

    light = add(world, "light", name="sun", type="directional")
    add(light, "cast_shadows", "false")
    add(light, "pose", "0 0 10 0 0 0")
    add(light, "diffuse", "0.8 0.8 0.8 1")
    add(light, "specular", "0.2 0.2 0.2 1")
    add(light, "direction", "0 0 -1")

    def static_box(name, center, size, rgba, mu=1.0):
        model = add(world, "model", name=name)
        add(model, "static", "true")
        pose(model, vec(center))
        link = add(model, "link", name="body")
        pose(link)
        for kind in ("collision", "visual"):
            node = add(link, kind, name=name)
            add(add(add(node, "geometry"), "box"), "size", vec(size))
            if kind == "collision":
                surface(node, mu)
            else:
                material(node, rgba)

    # floor (explicit model, no dependency on online model://ground_plane)
    floor = add(world, "model", name="floor")
    add(floor, "static", "true")
    link = add(floor, "link", name="body")
    pose(link)
    for kind in ("collision", "visual"):
        node = add(link, kind, name="floor")
        plane = add(add(node, "geometry"), "plane")
        add(plane, "normal", "0 0 1")
        add(plane, "size", "6 6")
        if kind == "collision":
            surface(node, 1.0)
        else:
            material(node, (0.74, 0.76, 0.78, 1.0))

    o, t, l, h = (LAYOUT["wall_offset"], LAYOUT["wall_half_thickness"],
                  LAYOUT["wall_half_length"], LAYOUT["wall_half_height"])
    walls = [("wall0_-1", (-o, 0, h), (2 * t, 2 * l, 2 * h)),
             ("wall0_1", (o, 0, h), (2 * t, 2 * l, 2 * h)),
             ("wall1_-1", (0, -o, h), (2 * l, 2 * t, 2 * h)),
             ("wall1_1", (0, o, h), (2 * l, 2 * t, 2 * h))]
    for name, center, size in walls:
        static_box(name, center, size, (0.32, 0.37, 0.43, 1.0))

    size = LAYOUT["obstacle_size"]
    for index, (x, y) in enumerate(LAYOUT["obstacles"]):
        static_box(f"obstacle{index}", (x, y, size[2] / 2), size, (0.48, 0.38, 0.31, 1.0))

    rx, ry = LAYOUT["red_xy"]
    include = add(world, "include")
    add(include, "uri", "model://microros_red")
    add(include, "name", "microros_red")
    add(include, "pose", f"{num(rx)} {num(ry)} {num(LAYOUT['red_base_z'])} 0 0 {num(LAYOUT['red_yaw_rad'])}")

    bx, by = LAYOUT["blue_xy"]
    include = add(world, "include")
    add(include, "uri", "model://blue_target_moving" if moving else "model://blue_target")
    add(include, "name", "blue_target")
    # moving target floats at z=0.03 (gravity off in its SDF) so its marker still
    # intersects the red lidar plane, exactly like the static target geometry
    add(include, "pose", f"{num(bx)} {num(by)} {0.03 if moving else 0} 0 0 {num(LAYOUT['blue_yaw_rad'])}")

    if moving:
        # libgazebo_ros_state.so: /gazebo/model_states (true model poses -> referee truth)
        state = add(world, "plugin", name="gazebo_ros_state", filename="libgazebo_ros_state.so")
        ros = add(state, "ros")
        add(ros, "namespace", "/gazebo")
        add(state, "update_rate", "40.0")

    path = OUT_WORLDS / ("pursuit_L6_moving.world" if moving else "pursuit_L6.world")
    save(path, root)
    return dict(world=str(path)) if not moving else dict(world_moving=str(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    red = build_red()
    blue = build_blue()
    blue_moving = build_blue_moving()
    world = build_world(False)
    world_moving = build_world(True)
    for path in (OUT_MODELS / "microros_red/model.sdf", OUT_MODELS / "blue_target/model.sdf",
                 OUT_MODELS / "blue_target_moving/model.sdf",
                 OUT_WORLDS / "pursuit_L6.world", OUT_WORLDS / "pursuit_L6_moving.world"):
        ET.parse(path)
    info = dict(sdf_version=SDF_VERSION, layout=LAYOUT, topics=TOPICS, red=red, blue=blue,
                blue_moving=blue_moving, **world, **world_moving)
    (HERE / "layout.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
