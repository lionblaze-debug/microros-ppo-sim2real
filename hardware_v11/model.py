import json
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from envs.config import ROOT

PACKAGE = ROOT/"hardware_v11"
SOURCE = ROOT/"assets/mujoco"
TIMING = json.loads((PACKAGE/"configs/sensor_timing.yaml").read_text())


def robot_model(config):
    scene = ET.parse(SOURCE/"scene.xml").getroot()
    scene.set("model","MicroROS hardware timing v1.1")
    scene.find("option").set("timestep",str(config["physics_dt"]))
    official = next((ROOT/"assets/official").rglob("MicroROS.urdf"))
    urdf = ET.parse(official).getroot()
    robot = ET.parse(SOURCE/"microros_robot.xml").getroot()
    objects = {"microros_robot.xml":robot,
               "evader_robot.xml":ET.parse(SOURCE/"evader_robot.xml").getroot()}
    for include in scene.findall("include"):
        index = list(scene).index(include)
        for node in reversed(list(objects[include.get("file")])):
            scene.insert(index,deepcopy(node))
        scene.remove(include)
    for mesh in scene.findall(".//mesh"):
        mesh.set("file",str((SOURCE/mesh.get("file")).resolve()))
    actuators = scene.find("actuator")
    for actuator in actuators:
        actuator.tag = "motor"
        actuator.attrib.pop("kv")
        actuator.set("ctrlrange",actuator.get("forcerange"))
    # Blue's standard wheel controls remain velocity servos with unchanged parameters.
    for actuator in scene.findall("actuator")[1]:
        assert actuator.tag == "velocity"
    limits = np.radians(config["servo"]["sim_travel_deg"])
    for index,(name,link) in enumerate((("pan","jq1"),("tilt","jq2"))):
        joint = urdf.find(f"joint[@name='{link}_Joint']")
        body = scene.find(f".//body[@name='{link}_Link']")
        ET.SubElement(body,"joint",name=name,axis=joint.find("axis").get("xyz"),
                      range=" ".join(map(str,limits[index])),limited="true",
                      damping=".002",armature=".00015")
        ET.SubElement(actuators,"position",name="servo_"+name,joint=name,kp="1.4",kv=".032",
                      ctrlrange=" ".join(map(str,limits[index])),forcerange="-.13 .13")
    optics = scene.find(".//site[@name='optics']")
    tilt = scene.find(".//body[@name='jq2_Link']")
    ET.SubElement(tilt,"camera",name="onboard",pos=optics.get("pos"),
                  xyaxes="0 -1 0 0 0 1",fovy=str(config["camera"]["vfov_deg"]))
    lidar = scene.find(".//site[@name='lidar']")
    lidar.set("pos"," ".join(map(str,config["lidar"]["emitter_local_xyz"])))
    sensors = ET.SubElement(scene,"sensor")
    ET.SubElement(sensors,"gyro",name="board_gyro",site="imu")
    ET.SubElement(sensors,"accelerometer",name="board_accel",site="imu")
    xml = ET.tostring(scene,encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml),xml
