"""Export the project's baseline MuJoCo cars and arena to Gazebo Harmonic SDF."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.pursuit_env import PursuitEnv

MJ = ROOT / "assets/mujoco"
OUT = ROOT / "assets/gazebo"
ZERO = "0 0 0"


def add(parent, tag, value=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if value is not None:
        node.text = str(value)
    return node


def vector(values):
    return " ".join(format(float(value), ".16g") for value in values)


def pose(parent, xyz=ZERO, rpy=ZERO, relative_to=None):
    attrs = {"relative_to": relative_to} if relative_to else {}
    return add(parent, "pose", f"{xyz} {rpy}", **attrs)


def system(parent, library, name):
    return add(parent, "plugin", filename=f"gz-sim-{library}-system",
               name=f"gz::sim::systems::{name}")


def save(path, root):
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def geometry(parent, geom, uri=None):
    shape = add(add(parent, "geometry"), geom.get("type"))
    sizes = list(map(float, geom.get("size", "0").split()))
    if uri:
        add(shape, "uri", uri)
    elif geom.get("type") == "box":
        add(shape, "size", vector(2 * np.array(sizes)))
    elif geom.get("type") == "cylinder":
        add(shape, "radius", sizes[0])
        add(shape, "length", 2 * sizes[1])
    elif geom.get("type") == "plane":
        add(shape, "normal", "0 0 1")
        add(shape, "size", vector(2 * np.array(sizes[:2])))
    else:
        raise ValueError(geom.attrib)


def shapes(link, geom, flags, uri=None, friction=1.0):
    name = geom.get("name") or geom.get("mesh")
    xyz = geom.get("pos", ZERO)
    # This project's only geom quaternion is a 90-degree wheel-cylinder roll.
    if geom.get("quat"):
        assert np.allclose(np.fromstring(geom.get("quat"), sep=" "),
                           [math.sqrt(.5), math.sqrt(.5), 0, 0])
    rpy = f"{math.pi / 2} 0 0" if geom.get("quat") else geom.get("euler", ZERO)
    if geom.get("contype") != "0":
        collision = add(link, "collision", name=name)
        pose(collision, xyz, rpy)
        geometry(collision, geom)
        ode = add(add(add(collision, "surface"), "friction"), "ode")
        mu = float(geom.get("friction", str(friction)).split()[0])
        add(ode, "mu", mu)
        add(ode, "mu2", mu)
    rgba = geom.get("rgba")
    if rgba and float(rgba.split()[-1]) > 0:
        visual = add(link, "visual", name=name)
        pose(visual, xyz, rpy)
        geometry(visual, geom, uri)
        add(visual, "visibility_flags", flags)
        material = add(visual, "material")
        add(material, "ambient", rgba)
        add(material, "diffuse", rgba)


def inertial(link, source, compiled):
    node = add(link, "inertial")
    if source is not None and source.get("fullinertia"):
        pose(node, source.get("pos"))
        mass = source.get("mass")
        values = source.get("fullinertia").split()
    elif source is not None and source.get("diaginertia"):
        pose(node, source.get("pos"))
        mass = source.get("mass")
        values = source.get("diaginertia").split() + [0, 0, 0]
    else:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, compiled.iquat)
        rotation = rotation.reshape(3, 3)
        tensor = rotation @ np.diag(compiled.inertia) @ rotation.T
        pose(node, vector(compiled.ipos))
        mass = compiled.mass.item()
        values = [tensor[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    add(node, "mass", mass)
    inertia = add(node, "inertia")
    for key, value in zip(("ixx", "iyy", "izz", "ixy", "ixz", "iyz"), values):
        add(inertia, key, value)


def make_sensors(links, cfg, sites):
    def sensor(link, name, kind, topic, hz):
        node = add(links[link], "sensor", name=name, type=kind)
        pose(node, sites[name].get("pos", ZERO))
        add(node, "topic", f"/red/{topic}")
        add(node, "update_rate", hz)
        add(node, "always_on", "true")
        return node

    scan = cfg["lidar"]
    lidar = add(sensor("radar_Link", "lidar", "gpu_lidar", "scan", scan["hz"]), "lidar")
    horizontal = add(add(lidar, "scan"), "horizontal")
    add(horizontal, "samples", scan["count"])
    add(horizontal, "min_angle", -math.pi)
    add(horizontal, "max_angle", math.pi - 2 * math.pi / scan["count"])
    limits = add(lidar, "range")
    add(limits, "min", scan["min"])
    add(limits, "max", scan["max"])
    add(limits, "resolution", "0.001")
    add(lidar, "visibility_mask", 2)
    noise = add(lidar, "noise")
    add(noise, "type", "gaussian")
    add(noise, "mean", 0)
    add(noise, "stddev", scan["noise"])

    cam = cfg["camera"]
    camera = add(sensor("jq2_Link", "optics", "camera", "image", cam["hz"]), "camera")
    add(camera, "horizontal_fov", math.radians(cam["hfov_deg"]))
    add(camera, "visibility_mask", 6)
    image = add(camera, "image")
    height = 480
    width = round(height * math.tan(math.radians(cam["hfov_deg"] / 2)) /
                  math.tan(math.radians(cam["vfov_deg"] / 2)))
    add(image, "width", width)
    add(image, "height", height)
    add(image, "format", "R8G8B8")
    clip = add(camera, "clip")
    add(clip, "near", "0.01")
    add(clip, "far", cam["range"])
    sensor("imu_Link", "imu", "imu", "imu", cfg["odom"]["hz"])


def make_car(env, color, filename):
    xml = ET.parse(MJ / filename).getroot()
    main = xml.find("worldbody/body")
    canonical = main.get("name")
    name = f"microros_{color}"
    root = ET.Element("sdf", version="1.11")
    model = add(root, "model", name=name, canonical_link=canonical)
    pose(model, main.get("pos"))
    add(model, "self_collide", "false")
    meshes = {item.get("name"): Path(item.get("file")).name for item in xml.findall("asset/mesh")}
    links, sites = {}, {}
    actuators = {item.get("joint"): item for item in xml.findall("actuator/velocity")}
    order = ("zq", "zh", "yq", "yh") if color == "red" else tuple(f"blue_w{i}" for i in range(4))

    def make_link(body, parent=None):
        link_name = body.get("name")
        link = links[link_name] = add(model, "link", name=link_name)
        if parent:
            pose(link, body.get("pos", ZERO), body.get("euler", ZERO), parent)
        inertial(link, body.find("inertial"), env.model.body(link_name))
        for geom in body.findall("geom"):
            uri = None
            if geom.get("mesh"):
                uri = f"model://{name}/meshes/{meshes[geom.get('mesh')]}"
            shapes(link, geom, 1 if color == "red" else 2, uri,
                   friction=env.cfg[color]["friction"])
        sites.update({site.get("name"): site for site in body.findall("site")})
        if parent:
            source = body.find("joint")
            joint_name = source.get("name") if source is not None else f"{link_name}_fixed"
            joint = add(model, "joint", name=joint_name,
                        type="revolute" if source is not None else "fixed")
            add(joint, "parent", parent)
            add(joint, "child", link_name)
            if source is not None:
                axis = add(joint, "axis")
                add(axis, "xyz", source.get("axis"))
                add(add(axis, "dynamics"), "damping", source.get("damping"))
                add(add(axis, "limit"), "effort", actuators[joint_name].get("forcerange").split()[1])
        for child in body.findall("body"):
            make_link(child, link_name)

    make_link(main)
    for index, joint_name in enumerate(order):
        act = actuators[joint_name]
        low, high = act.get("forcerange").split()
        controller = system(model, "joint-controller", "JointController")
        add(controller, "joint_name", joint_name)
        add(controller, "use_force_commands", "true")
        add(controller, "use_actuator_msg", "true")
        add(controller, "actuator_number", index)
        add(controller, "topic", f"/{color}/wheel_targets")
        add(controller, "p_gain", act.get("kv"))
        add(controller, "cmd_min", low)
        add(controller, "cmd_max", high)
    odom = system(model, "odometry-publisher", "OdometryPublisher")
    add(odom, "odom_frame", "world")
    add(odom, "robot_base_frame", f"{color}/{canonical}")
    add(odom, "odom_publish_frequency", env.cfg["odom"]["hz"])
    add(odom, "odom_topic", f"/{color}/ground_truth")
    add(odom, "tf_topic", f"/{color}/ground_truth_tf")
    if color == "red":
        make_sensors(links, env.cfg, sites)
        state = system(model, "joint-state-publisher", "JointStatePublisher")
        add(state, "topic", "/red/joint_state")
        for joint_name in order:
            add(state, "joint_name", joint_name)
    directory = OUT / "models" / name
    save(directory / "model.sdf", root)
    config = ET.Element("model")
    add(config, "name", name)
    add(config, "version", "1.0")
    add(config, "sdf", "model.sdf", version="1.11")
    save(directory / "model.config", config)
    return meshes


def make_world(env, filename, seeded):
    xml = ET.parse(MJ / "scene.xml").getroot()
    root = ET.Element("sdf", version="1.11")
    world = add(root, "world", name=filename)
    add(world, "gravity", vector(env.model.opt.gravity))
    physics = add(world, "physics", name="mujoco_timestep", type="ignored")
    add(physics, "max_step_size", env.dt)
    add(physics, "real_time_factor", 1)
    for library, name in (("physics", "Physics"), ("user-commands", "UserCommands"),
                          ("scene-broadcaster", "SceneBroadcaster"), ("imu", "Imu")):
        system(world, library, name)
    add(system(world, "sensors", "Sensors"), "render_engine", "ogre2")
    light = add(world, "light", name="overhead", type="directional")
    pose(light, "0 0 5")
    add(light, "direction", "0 0 -1")
    add(light, "diffuse", "0.85 0.85 0.85 1")
    add(light, "specular", "0.15 0.15 0.15 1")
    add(add(world, "scene"), "ambient", "0.55 0.55 0.55 1")

    def static(geom, xyz=None):
        model = add(world, "model", name=geom.get("name"))
        add(model, "static", "true")
        if xyz is not None:
            pose(model, vector(xyz))
        shapes(add(model, "link", name="body"), geom, 4 if geom.get("type") == "plane" else 2)

    for geom in xml.findall("worldbody/geom"):
        static(geom)
    if seeded:
        for index, body in enumerate(xml.findall("worldbody/body")):
            static(body.find("geom"), env.data.mocap_pos[env.obstacle_slots[index]])
    for color, index in (("red", env.red_q), ("blue", env.blue_q)):
        if not seeded and color == "blue":
            continue
        model = f"microros_{color}"
        include = add(world, "include")
        add(include, "uri", f"model://{model}")
        add(include, "name", model)
        if seeded:
            qpos = env.data.qpos[index:index + 7]
            yaw = 2 * math.atan2(qpos[6], qpos[3])
            pose(include, vector(qpos[:3]), vector([0, 0, yaw]))
        else:
            pose(include, "0 0 0.04525")
    save(OUT / "worlds" / f"{filename}.sdf", root)


def verify_vendor(vendor, meshes):
    archive_path, = vendor.rglob("yahboomcar_ws.zip")
    description = "src/yahboomcar_description/"
    files = ["urdf/MicroROS.urdf", "package.xml"]
    files += [f"meshes/{name}.STL" for name in meshes]
    hashes = {}
    package = ROOT / "assets/official/yahboomcar_ws/src/yahboomcar_description"
    with ZipFile(archive_path) as archive:
        for file in files:
            entry, = (name for name in archive.namelist() if name.endswith(description + file))
            data = archive.read(entry)
            if data != (package / file).read_bytes():
                raise ValueError(f"Vendor file differs from the project copy: {file}")
            hashes[file] = hashlib.sha256(data).hexdigest()
    dest = OUT / "models/microros_red/meshes"
    dest.mkdir(parents=True, exist_ok=True)
    for mesh, name in meshes.items():
        source = MJ / name if name.endswith(".obj") else package / "meshes" / name
        shutil.copyfile(source, dest / name)
    return {"archive": archive_path.relative_to(vendor).as_posix(),
            "sha256": hashes, "imu_obj_sha256": hashlib.sha256((dest / "imu_Link.obj").read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5201)
    args = parser.parse_args()
    env = PursuitEnv(level=4)
    env.reset(seed=args.seed)
    meshes = make_car(env, "red", "microros_robot.xml")
    vendor = verify_vendor(args.vendor, meshes)
    make_car(env, "blue", "evader_robot.xml")
    make_world(env, "pursuit", seeded=True)
    make_world(env, "red_bench", seeded=False)
    sources = [MJ / name for name in ("scene.xml", "microros_robot.xml", "evader_robot.xml")]
    sources.append(ROOT / "configs/environment_config.yaml")
    (OUT / "provenance.json").write_text(json.dumps({
        "vendor": vendor, "seed": args.seed, "level": 4,
        "project_sha256": {file.relative_to(ROOT).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                           for file in sources},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "drive_config.json").write_text(json.dumps({
        "physics_dt": env.dt, "control_dt": env.cfg["control_dt"],
        "red": env.cfg["red"], "blue": env.cfg["blue"],
    }, indent=2) + "\n", encoding="utf-8")
    for file in ("envs/drive.py", "deployment/action_adapter.py"):
        target = OUT / file
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / file, target)


if __name__ == "__main__":
    main()
