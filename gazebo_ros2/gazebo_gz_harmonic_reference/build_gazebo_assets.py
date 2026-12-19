#!/usr/bin/env python3
"""Generate Gazebo Harmonic (gz-sim 8, SDF 1.11) assets for the L6 static-target scene.

This is a self-contained re-implementation of scripts/build_gazebo.py from the
original project. Differences:
  * no MuJoCo / vendor zip needed - inertials are read directly from the MJCF;
  * red robot uses velocity-mode JointController per wheel (gz.msgs.Double),
    so ROS 2 can drive it with plain std_msgs/Float64 through ros_gz_bridge;
  * blue target is exported as a static model (L6 uses a stationary target);
  * camera matches the hardware_v11 onboard camera (320x206, 15 Hz, ~78x55 deg).

Layout (defaults, from checkpoints/step_000794624/rollout_audit.json and the
L4 spawn rule in envs/pursuit_env.py):
  arena interior half-width 2.43 m, walls 0.36 m tall centred at +-2.48 m
  red   : (0.011505, 1.430783), yaw -1.242319 rad, base_link z = 0.04525
  blue  : (0.562651, 0.102049), static target (shell + marker boxes)
  3 square obstacles 0.46 x 0.46 x 0.44 m at (-1.18,-1.12) (-0.49,0) (1.15,-1.08)

Usage:
    python build_gazebo_assets.py            # writes ../gazebo/{models,worlds}
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # gazebo_ros2/gazebo
GZ2 = HERE.parent                                # gazebo_ros2
ROOT = GZ2.parent                                # project root
MJ = ROOT / "assets" / "mujoco"
OFFICIAL_MESHES = ROOT / "assets/official/yahboomcar_ws/src/yahboomcar_description/meshes"
OUT_MODELS = HERE / "models"
OUT_WORLDS = HERE / "worlds"

# --- layout (keep in sync with ros2 package config/pursuit.yaml) -------------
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
    red=dict(radius=0.024, half_track=0.115, v_max=0.48, omega_max=3.0, wheel_max=24.0),
    blue=dict(radius=0.03),
    lidar=dict(hz=10, count=450, min=0.03, max=12.0, noise=0.01),
    camera=dict(hz=15, width=320, height=206, vfov_deg=55.0, range=3.5),
    imu_hz=20,
    odom_hz=40,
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


def pose(parent, xyz="0 0 0", rpy="0 0 0", relative_to=None):
    attrs = {"relative_to": relative_to} if relative_to else {}
    return add(parent, "pose", f"{xyz} {rpy}", **attrs)


def save(path: Path, root: ET.Element) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def material(visual, rgba: str, ambient=None):
    node = add(visual, "material")
    add(node, "ambient", ambient or rgba)
    add(node, "diffuse", rgba)
    add(node, "specular", "0.1 0.1 0.1 1")
    return node


# --------------------------------------------------------------------------- #
# Red robot from MJCF (assets/mujoco/microros_robot.xml)
# --------------------------------------------------------------------------- #
def build_red() -> dict:
    xml = ET.parse(MJ / "microros_robot.xml").getroot()
    main = xml.find("worldbody/body")
    mesh_files = {m.get("name"): Path(m.get("file")).name for m in xml.findall("asset/mesh")}
    actuators = {a.get("joint"): a for a in xml.findall("actuator/velocity")}
    cameras = LAYOUT["camera"]
    hfov = 2 * math.atan(cameras["width"] / cameras["height"] * math.tan(math.radians(cameras["vfov_deg"] / 2)))

    root = ET.Element("sdf", version="1.11")
    model = add(root, "model", name="microros_red")
    pose(model, f"0 0 {LAYOUT['red_base_z']}")
    add(model, "static", "false")
    add(model, "self_collide", "false")

    # mesh asset name -> (source file, files are copied to models/microros_red/meshes/)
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
    copied = set()

    def emit(body, parent_name):
        name = body.get("name")
        link = add(model, "link", name=name)
        if parent_name:
            pose(link, body.get("pos", "0 0 0"), body.get("euler", "0 0 0"), relative_to=parent_name)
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
            rgba = geom.get("rgba")
            if gtype == "mesh":
                filename = mesh_files[geom.get("mesh")]
                copied.add(filename)
                visual = add(link, "visual", name=geom.get("name") or f"{name}_mesh")
                pose(visual, geom.get("pos", "0 0 0"), geom.get("euler", "0 0 0"))
                mesh = add(add(visual, "geometry"), "mesh")
                add(mesh, "uri", f"model://microros_red/meshes/{filename}")
                add(visual, "visibility_flags", "1")
                material(visual, rgba or ".5 .5 .5 1")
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
                surface = add(collision, "surface")
                ode = add(add(surface, "friction"), "ode")
                add(ode, "mu", num(mu))
                add(ode, "mu2", num(mu))
                if rgba and float(rgba.split()[-1]) > 0:     # visible proxy geom -> also visual
                    visual = add(link, "visual", name=geom.get("name"))
                    pose(visual, geom.get("pos", "0 0 0"), rpy)
                    geometry = add(visual, "geometry")
                    if gtype == "box":
                        add(add(geometry, "box"), "size", vec([2 * v for v in sizes]))
                    else:
                        add(add(geometry, "cylinder"), "radius", num(sizes[0]))
                        add(geometry[-1], "length", num(2 * sizes[1]))
                    add(visual, "visibility_flags", "1")
                    material(visual, rgba)

        # sensors attached to specific links (same sites as the MJCF)
        if name == "radar_Link":
            lidar = LAYOUT["lidar"]
            sensor = add(link, "sensor", name="lidar", type="gpu_lidar")
            pose(sensor)
            add(sensor, "topic", "/red/scan")
            add(sensor, "update_rate", str(lidar["hz"]))
            add(sensor, "always_on", "true")
            node = add(sensor, "lidar")
            add(node, "visibility_mask", "2")
            scan = add(node, "scan")
            horizontal = add(scan, "horizontal")
            add(horizontal, "samples", str(lidar["count"]))
            add(horizontal, "min_angle", num(-math.pi))
            add(horizontal, "max_angle", num(math.pi - 2 * math.pi / lidar["count"]))
            add(horizontal, "resolution", "1")
            limits = add(node, "range")
            add(limits, "min", num(lidar["min"]))
            add(limits, "max", num(lidar["max"]))
            add(limits, "resolution", "0.001")
            noise = add(node, "noise", type="gaussian")
            add(noise, "mean", "0")
            add(noise, "stddev", num(lidar["noise"]))
        elif name == "jq2_Link":
            optics = next(s for s in body.findall("site") if s.get("name") == "optics")
            sensor = add(link, "sensor", name="optics", type="camera")
            pose(sensor, optics.get("pos", "0 0 0"))
            add(sensor, "topic", "/red/image")
            add(sensor, "update_rate", str(cameras["hz"]))
            add(sensor, "always_on", "true")
            node = add(sensor, "camera")
            add(node, "horizontal_fov", num(hfov))
            add(node, "visibility_mask", "6")
            image = add(node, "image")
            add(image, "width", str(cameras["width"]))
            add(image, "height", str(cameras["height"]))
            add(image, "format", "R8G8B8")
            clip = add(node, "clip")
            add(clip, "near", "0.01")
            add(clip, "far", num(cameras["range"]))
        elif name == "imu_Link":
            sensor = add(link, "sensor", name="imu", type="imu")
            pose(sensor)
            add(sensor, "topic", "/red/imu")
            add(sensor, "update_rate", str(LAYOUT["imu_hz"]))
            add(sensor, "always_on", "true")
            add(sensor, "imu")

        for child in body.findall("body"):
            emit(child, name)
            source = child.find("joint")
            child_name = child.get("name")
            if source is None:                      # fixed attachment (e.g. jq2_Link on jq1_Link)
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

    emit(main, None)

    # wheel velocity controllers (gz.msgs.Double on /red/ctrl/<joint>, rad/s, signed joint velocity)
    for joint_name in joints:
        plugin = add(model, "plugin", filename="gz-sim-joint-controller-system",
                     name="gz::sim::systems::JointController")
        add(plugin, "joint_name", joint_name)
        add(plugin, "topic", f"/red/ctrl/{joint_name}")
    odom = add(model, "plugin", filename="gz-sim-odometry-publisher-system",
               name="gz::sim::systems::OdometryPublisher")
    add(odom, "odom_frame", "world")
    add(odom, "robot_base_frame", "red/base_link")
    add(odom, "odom_publish_frequency", str(LAYOUT["odom_hz"]))
    add(odom, "odom_topic", "/red/ground_truth")
    add(odom, "tf_topic", "/red/ground_truth_tf")
    state = add(model, "plugin", filename="gz-sim-joint-state-publisher-system",
                name="gz::sim::systems::JointStatePublisher")
    add(state, "topic", "/red/joint_state")
    for joint_name in joints:
        add(state, "joint_name", joint_name)

    directory = OUT_MODELS / "microros_red"
    save(directory / "model.sdf", root)
    config = ET.Element("model")
    add(config, "name", "microros_red")
    add(config, "version", "1.0")
    add(config, "sdf", "model.sdf", version="1.11")
    add(add(config, "author"), "name", "MicroROS-PPO export")
    add(add(config, "description"), "text", "MicroROS 4-wheel differential robot with lidar/camera/imu")
    save(directory / "model.config", config)

    mesh_dir = directory / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for filename in sorted(copied):
        shutil.copyfile(sources[filename], mesh_dir / filename)
    return dict(joints=joints, meshes=sorted(copied), camera_hfov_rad=hfov)


# --------------------------------------------------------------------------- #
# Static blue target (two boxes, same footprint/height as evader_robot.xml)
# --------------------------------------------------------------------------- #
def build_blue() -> dict:
    root = ET.Element("sdf", version="1.11")
    model = add(root, "model", name="blue_target")
    add(model, "static", "true")
    add(model, "self_collide", "false")
    link = add(model, "link", name="blue_body")

    def box(name, center_z, size, rgba, mu=0.8):
        for kind in ("collision", "visual"):
            node = add(link, kind, name=name)
            pose(node, f"0 0 {num(center_z)}")
            add(add(add(node, "geometry"), "box"), "size", vec(size))
            if kind == "collision":
                ode = add(add(add(node, "surface"), "friction"), "ode")
                add(ode, "mu", num(mu))
                add(ode, "mu2", num(mu))
            else:
                add(node, "visibility_flags", "2")
                material(node, rgba)

    # evader_robot.xml: shell half (0.087,0.056,0.029) at body z=+0.02; marker half (0.045,0.05,0.035) at +0.078
    # body origin is at world z=0.039 -> shell centre 0.059, marker centre 0.117
    box("blue_shell", 0.059, (0.174, 0.112, 0.058), ".05 .25 .9 1")
    box("blue_marker", 0.117, (0.09, 0.10, 0.07), ".03 .4 1 1")

    directory = OUT_MODELS / "blue_target"
    save(directory / "model.sdf", root)
    config = ET.Element("model")
    add(config, "name", "blue_target")
    add(config, "version", "1.0")
    add(config, "sdf", "model.sdf", version="1.11")
    save(directory / "model.config", config)
    return dict(shell_size=[0.174, 0.112, 0.058], marker_size=[0.09, 0.10, 0.07])


# --------------------------------------------------------------------------- #
# World
# --------------------------------------------------------------------------- #
def build_world() -> dict:
    root = ET.Element("sdf", version="1.11")
    world = add(root, "world", name="pursuit")
    physics = add(world, "physics", name="mujoco_timestep", type="ignored")
    add(physics, "max_step_size", num(LAYOUT["physics_dt"]))
    add(physics, "real_time_factor", "1")
    for library, name in (("physics", "Physics"), ("user-commands", "UserCommands"),
                          ("scene-broadcaster", "SceneBroadcaster"), ("imu", "Imu")):
        add(world, "plugin", filename=f"gz-sim-{library}-system", name=f"gz::sim::systems::{name}")
    sensors = add(world, "plugin", filename="gz-sim-sensors-system", name="gz::sim::systems::Sensors")
    add(sensors, "render_engine", "ogre2")

    light = add(world, "light", name="overhead", type="directional")
    pose(light, "0 0 5")
    add(light, "direction", "0 0 -1")
    add(light, "diffuse", "0.85 0.85 0.85 1")
    add(light, "specular", "0.15 0.15 0.15 1")
    add(add(world, "scene"), "ambient", "0.55 0.55 0.55 1")

    def static_box(name, center, size, rgba, visibility, mu=1.0):
        model = add(world, "model", name=name)
        add(model, "static", "true")
        pose(model, vec(center))
        link = add(model, "link", name="body")
        for kind in ("collision", "visual"):
            node = add(link, kind, name=name)
            add(add(add(node, "geometry"), "box"), "size", vec(size))
            if kind == "collision":
                ode = add(add(add(node, "surface"), "friction"), "ode")
                add(ode, "mu", num(mu))
                add(ode, "mu2", num(mu))
            else:
                add(node, "visibility_flags", str(visibility))
                material(node, rgba)

    # floor
    floor = add(world, "model", name="floor")
    add(floor, "static", "true")
    link = add(floor, "link", name="body")
    for kind in ("collision", "visual"):
        node = add(link, kind, name="floor")
        plane = add(add(node, "geometry"), "plane")
        add(plane, "normal", "0 0 1")
        add(plane, "size", "6 6")
        if kind == "collision":
            ode = add(add(add(node, "surface"), "friction"), "ode")
            add(ode, "mu", "1.0")
            add(ode, "mu2", "1.0")
        else:
            add(node, "visibility_flags", "4")
            material(node, ".74 .76 .78 1")

    o, t, l, h = (LAYOUT["wall_offset"], LAYOUT["wall_half_thickness"],
                  LAYOUT["wall_half_length"], LAYOUT["wall_half_height"])
    walls = [("wall0_-1", (-o, 0, h), (2 * t, 2 * l, 2 * h)),
             ("wall0_1", (o, 0, h), (2 * t, 2 * l, 2 * h)),
             ("wall1_-1", (0, -o, h), (2 * l, 2 * t, 2 * h)),
             ("wall1_1", (0, o, h), (2 * l, 2 * t, 2 * h))]
    for name, center, size in walls:
        static_box(name, center, size, ".32 .37 .43 1", visibility=2)

    size = LAYOUT["obstacle_size"]
    for index, (x, y) in enumerate(LAYOUT["obstacles"]):
        static_box(f"obstacle{index}", (x, y, size[2] / 2), size, ".48 .38 .31 1", visibility=2)

    rx, ry = LAYOUT["red_xy"]
    include = add(world, "include")
    add(include, "uri", "model://microros_red")
    add(include, "name", "microros_red")
    add(include, "pose", f"{num(rx)} {num(ry)} {num(LAYOUT['red_base_z'])} 0 0 {num(LAYOUT['red_yaw_rad'])}")

    bx, by = LAYOUT["blue_xy"]
    include = add(world, "include")
    add(include, "uri", "model://blue_target")
    add(include, "name", "blue_target")
    add(include, "pose", f"{num(bx)} {num(by)} 0 0 0 {num(LAYOUT['blue_yaw_rad'])}")

    path = OUT_WORLDS / "pursuit_L6.sdf"
    save(path, root)
    return dict(world=str(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    red = build_red()
    blue = build_blue()
    world = build_world()
    # syntax check
    for path in (OUT_MODELS / "microros_red/model.sdf", OUT_MODELS / "blue_target/model.sdf",
                 OUT_WORLDS / "pursuit_L6.sdf"):
        ET.parse(path)
    info = dict(layout=LAYOUT, red=red, blue=blue, **world)
    (HERE / "layout.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
