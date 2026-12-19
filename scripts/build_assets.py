"""Rebuild local, traceable Yahboom assets and the physical scene."""
import hashlib
import json
import math
import sys
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("D:/MicroROS Robot")
OFFICIAL = ROOT / "assets/official"
MJ = ROOT / "assets/mujoco"
PRODUCT = "Yahboom MicroROS Robot ESP32 视觉进阶版"
WHEELS = ("zq", "zh", "yq", "yh")


def xyz(node, key="xyz"):
    return np.fromstring(node.get(key, "0 0 0"), sep=" ")


def stl_bounds(data):
    count = struct.unpack_from("<I", data, 80)[0]
    triangles = np.frombuffer(data, offset=84, count=count,
                              dtype=[("floats", "<f4", 12), ("attr", "<u2")])
    return triangles["floats"][:, 3:].reshape(-1, 3)


def main(inventory_only=False):
    files = sorted(p for p in SOURCE.rglob("*") if p.is_file())
    archive = next(p for p in files if p.name == "yahboomcar_ws.zip")
    manifest = []

    def copy(relative, source, data, usage, version, license_info=None):
        out = OFFICIAL / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        manifest.append(dict(original_path=str(source), relative_path=relative,
                             sha256=hashlib.sha256(data).hexdigest(), product=PRODUCT,
                             version=version, usage=usage, license=license_info))

    package = "yahboomcar_ws/src/yahboomcar_description/"
    with ZipFile(archive) as zf:
        names = zf.namelist()
        urdf_name = package + "urdf/MicroROS.urdf"
        urdf = ET.fromstring(zf.read(urdf_name))
        pkg = ET.fromstring(zf.read(package + "package.xml"))
        license_info = pkg.findtext("license")
        for name in dict.fromkeys([urdf_name, package + "package.xml"] +
                                   [package + "meshes/" + x.get("filename").split("/")[-1]
                                    for x in urdf.findall(".//mesh")]):
            copy(name, f"{archive}!/{name}", zf.read(name), "MJCF provenance",
                 urdf.get("name"), license_info)
        for name in names:
            if "/yahboom_esp32ai_car/yahboom_esp32ai_car/" in name and name.endswith(
                    ("/colorHSV.py", "/colorTracker.py", "/mono_Tracker.py",
                     "/astra_common.py", "/follow_common.py")):
                copy(name, f"{archive}!/{name}", zf.read(name), "camera transport and HSV evidence", None)
        standalone = next(p for p in files if p.name == "MicroROS.urdf")
        inventory = dict(total_files=len(files), archive_members=len(names),
                         description_package_version=pkg.findtext("version"),
                         standalone_urdf_same=standalone.read_bytes() == zf.read(urdf_name),
                         archives={}, wifi_relevant_members=[
                             n for n in names if any(term in n.lower()
                             for term in ("colortracker.py", "colorhsv.py", "mono_tracker",
                                          "bringup", "ms200")) and n.endswith((".py", ".yaml", ".cpp"))])
    import tarfile
    for p in files:
        if p.suffix.lower() == ".zip":
            with ZipFile(p) as zf:
                inventory["archives"][str(p.relative_to(SOURCE))] = len(zf.namelist())
        elif p.name.endswith(".tar.gz"):
            with tarfile.open(p) as tf:
                inventory["archives"][str(p.relative_to(SOURCE))] = len(tf.getmembers())
    for p in files:
        rel = p.relative_to(SOURCE).as_posix()
        if ("/esp32_samples/car_motion/" in rel and p.name in
            {"car_motion.c", "car_motion.h", "motor.c", "motor.h", "encoder.c", "encoder.h"}
            or any(rel.endswith(f"/microros_samples/{sample}/main/main.c")
                   for sample in ("lidar_publisher", "imu_publisher", "twist_subscriber", "odom_publisher"))
            or "/esp32_samples/read_lidar/components/lidar_ms200/" in rel and p.suffix in {".h", ".c"}
            or "/22.硬件相关资料/" in "/" + rel and p.suffix.lower() == ".pdf"
            and ("MS200" in p.name or "310电机" in p.name)):
            copy(rel, p, p.read_bytes(), "hardware parameter evidence", None)
    (OFFICIAL / "SOURCE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OFFICIAL / "INVENTORY.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    if not inventory_only:
        build(urdf, package)


def frame(root, name, pos, **attrs):
    return ET.SubElement(root, "body", name=name, pos=fmt(pos), **attrs)


def fmt(v):
    return " ".join(f"{x:.12g}" for x in v)


def write_xml(root, name):
    ET.indent(root)
    ET.ElementTree(root).write(MJ / name, encoding="unicode")


def collision(body, name, kind, pos, size, mask, affinity, **attrs):
    ET.SubElement(body, "geom", name=name, type=kind, pos=fmt(pos), size=fmt(size),
                  contype=str(mask), conaffinity=str(affinity), group="3", **attrs)


def wheel(body, name, radius, width, roll_sign, mask, affinity):
    collision(body, name + "_contact", "cylinder", (0, 0, 0), (radius, width),
              mask, affinity, quat="0.7071067812 0.7071067812 0 0",
              friction="0.8 0.005 0.0001", priority="1", rgba=".2 .2 .2 0")
    if mask == 2:
        body.find("geom[@name='" + name + "_contact']").set("group", "1")
    ET.SubElement(body, "joint", name=name, axis=f"0 {roll_sign} 0",
                  damping="0.0001", armature="0.00001")


def build(urdf, package):
    MJ.mkdir(parents=True, exist_ok=True)
    parts = {link.get("name"): link for link in urdf.findall("link")}
    base = ET.Element("mujocoinclude")
    assets = ET.SubElement(base, "asset")
    world = ET.SubElement(base, "worldbody")
    motors = ET.SubElement(base, "actuator")
    bounds = {}
    bodies = {}

    def attach(name, parent, origin, rpy):
        link = parts[name]
        body = frame(parent, name, origin, euler=fmt(rpy))
        bodies[name] = body
        inertial = link.find("inertial")
        inertia = inertial.find("inertia")
        if np.any(xyz(inertial.find("origin"), "rpy")):
            raise ValueError("URDF inertial frame requires rotation")
        ET.SubElement(body, "inertial", pos=fmt(xyz(inertial.find("origin"))),
                      mass=inertial.find("mass").get("value"),
                      fullinertia=" ".join(inertia.get(k) for k in
                                           ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        mesh = link.find("visual/geometry/mesh")
        if mesh.get("scale", "1 1 1") != "1 1 1":
            raise ValueError("Unexpected URDF mesh scale")
        path = package + "meshes/" + mesh.get("filename").split("/")[-1]
        vertices = stl_bounds((OFFICIAL / path).read_bytes())
        bounds[name] = (vertices.min(0), vertices.max(0))
        file = "../official/" + path
        if len(vertices) > 600000:
            unique, index = np.unique(vertices, axis=0, return_inverse=True)
            file = name + ".obj"
            with (MJ / file).open("w", encoding="ascii") as out:
                np.savetxt(out, unique, fmt="v %.9g %.9g %.9g")
                np.savetxt(out, index.reshape(-1, 3)+1, fmt="f %d %d %d")
        ET.SubElement(assets, "mesh", name=name, file=file)
        vis_origin = link.find("visual/origin")
        color = ".71 .095 .085 1" if name in ("base_link", "jq1_Link") else ".16 .17 .19 1"
        ET.SubElement(body, "geom", type="mesh", mesh=name, pos=fmt(xyz(vis_origin)),
                      euler=fmt(xyz(vis_origin, "rpy")), contype="0", conaffinity="0",
                      group="2", rgba=color)
        return body

    root = attach("base_link", world, (0, 0, .04525), (0, 0, 0))
    ET.SubElement(root, "freejoint", name="red_root")
    lo, hi = bounds["base_link"]
    collision(root, "red_shell", "box", (lo+hi)/2, (hi-lo)/2, 2, 1, rgba=".7 .1 .1 0")
    root.find("geom[@name='red_shell']").set("group", "1")
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    for name, joint in joints.items():
        origin = joint.find("origin")
        body = attach(name, bodies[joint.find("parent").get("link")],
                      xyz(origin), xyz(origin, "rpy"))
        prefix = name.split("_")[0]
        if prefix in WHEELS:
            axis = int(xyz(joint.find("axis"))[1])
            wheel(body, prefix, .024, float(np.diff(np.stack(bounds[name]), axis=0)[0, 1]/2),
                  axis, 2, 1)
            ET.SubElement(motors, "velocity", name=prefix, joint=prefix,
                          kv=".025", forcerange="-.12 .12")
    for site, link, pos in [("lidar", "radar_Link", "0 0 0"),
                            ("imu", "imu_Link", "0 0 0"),
                            ("optics", "jq2_Link", ".027 0 .006")]:
        ET.SubElement(bodies[link], "site", name=site, pos=pos, size=".002")
    write_xml(base, "microros_robot.xml")

    blue = ET.Element("mujocoinclude")
    body = frame(ET.SubElement(blue, "worldbody"), "blue", (1, 0, .039))
    ET.SubElement(body, "freejoint", name="blue_root")
    collision(body, "blue_shell", "box", (0, 0, .02), (.087, .056, .029),
              4, 3, rgba=".05 .25 .9 1", mass=".27")
    collision(body, "blue_marker", "box", (0, 0, .078), (.045, .05, .035),
              4, 3, rgba=".03 .4 1 1", mass=".035")
    motors = ET.SubElement(blue, "actuator")
    for i, (x, y) in enumerate([(x, y) for y in (.064, -.064) for x in (.055, -.055)]):
        name = f"blue_w{i}"
        child = frame(body, name + "_body", (x, y, -.009))
        ET.SubElement(child, "inertial", pos="0 0 0", mass=".016", diaginertia=".000007 .000008 .000007")
        wheel(child, name, .03, .009, 1, 4, 3)
        child.find("geom").set("rgba", ".13 .14 .16 1")
        ET.SubElement(motors, "velocity", name=name, joint=name, kv=".020", forcerange="-.1 .1")
    write_xml(blue, "evader_robot.xml")

    scene = ET.Element("mujoco", model="MicroROS-PPO-v1")
    ET.SubElement(scene, "compiler", angle="radian", autolimits="true")
    ET.SubElement(scene, "option", timestep=".005", integrator="implicitfast", iterations="18")
    for file in ("microros_robot.xml", "evader_robot.xml"):
        ET.SubElement(scene, "include", file=file)
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "light", pos="0 0 5", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .05",
                  contype="1", conaffinity="6", rgba=".74 .76 .78 1")
    for axis in range(2):
        for sign in (-1, 1):
            pos = [0, 0, .18]
            pos[axis] = sign*2.48
            size = [2.5, 2.5, .18]
            size[axis] = .05
            collision(world, f"wall{axis}_{sign}", "box", pos, size, 1, 6, rgba=".32 .37 .43 1")
    for i in range(6):
        shape = "cylinder" if i % 2 else "box"
        size = (.16, .22) if i % 2 else (.23, .16, .22)
        obstacle = frame(world, f"obstacle_body{i}", (0, 0, -2), mocap="true")
        collision(obstacle, f"obstacle{i}", shape, (0, 0, 0), size, 1, 6, rgba=".48 .38 .31 1")
    write_xml(scene, "scene.xml")
    metrics = {name: [lo.tolist(), hi.tolist()] for name, (lo, hi) in bounds.items()}
    (MJ / "mesh_bounds.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(inventory_only="--inventory-only" in sys.argv[1:])
