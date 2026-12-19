"""Create a machine-readable parameter inventory from local CAD and source review."""
import json
import xml.etree.ElementTree as ET

import numpy as np

from envs.config import ROOT, load_config


def item(value, unit, kind, source):
    return dict(value=value, unit=unit, category=kind, source=source)


def main():
    src, nominal, calc, temp, measurement = ("OFFICIAL_SOURCE", "OFFICIAL_NOMINAL",
                                            "DERIVED", "ASSUMED", "TO_MEASURE")
    urdf_path = "assets/official/yahboomcar_ws/src/yahboomcar_description/urdf/MicroROS.urdf"
    urdf = ET.parse(ROOT/urdf_path)
    config = load_config()
    bounds = json.loads((ROOT/"assets/mujoco/mesh_bounds.json").read_text())
    records, poses, low, high = {}, {"base_link": np.zeros(3)}, [], []
    for joint in urdf.findall("joint"):
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        origin = joint.find("origin")
        offset = np.fromstring(origin.get("xyz"), sep=" ")
        poses[child] = poses[parent]+offset
        records[joint.get("name")] = item(
            dict(parent=parent, child=child, xyz=offset.tolist(),
                 rpy=np.fromstring(origin.get("rpy"), sep=" ").tolist(),
                 type=joint.get("type"), axis=np.fromstring(joint.find("axis").get("xyz"), sep=" ").tolist()),
            "m, rad, unit vector", src, urdf_path)
    links = {}
    for link in urdf.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        links[name] = item(dict(mass=float(inertial.find("mass").get("value")),
                               com=np.fromstring(inertial.find("origin").get("xyz"), sep=" ").tolist(),
                               inertia={k:float(v) for k,v in inertial.find("inertia").attrib.items()}),
                           "kg, m, kg*m^2", src, urdf_path)
        lo, hi = np.asarray(bounds[name])+poses[name]
        low.append(lo)
        high.append(hi)
    d = {
        "vehicle": {
            "structure":item("four-wheel skid-steer", None, src, "car_motion.c/Motion_Ctrl"),
            "cad_dimensions":item((np.max(high,axis=0)-np.min(low,axis=0)).tolist(),
                                  "m L/W/H", calc, "STL bounds transformed by URDF at neutral gimbal"),
            "cad_mass_sum":item(sum(x["value"]["mass"] for x in links.values()), "kg", calc, urdf_path),
            "true_mass":item(None, "kg", measurement, "weigh ready-to-run vehicle"),
            "wheel_radius":item(.024, "m", calc, "STL and MOTOR_WHEEL_CIRCLE 150.8 mm"),
            "wheelbase":item(.095, "m", calc, urdf_path),
            "geometric_track":item(.135, "m", calc, urdf_path),
            "controller_half_track":item(.115, "m", src, "car_motion.h ROBOT_APB"),
            "effective_track":item(None, "m", measurement, "fit surface-dependent skid-steer response"),
            "joints":records, "links":links,
            "collision":item("chassis STL AABB and four cylinders", None, temp, "MJCF collision geoms")},
        "drive": {
            "motor_nominal":item(dict(model="MD310Z20_7.4V", voltage_V=7.4, gear_ratio=20,
                                        output_speed_rpm=[440,460], rated_torque_kgf_cm=.4,
                                        rated_current_max_A=.65, stall_current_max_A=1.4),
                                 None, nominal, "310电机参数.pdf pp.1–3, verify installed label"),
            "wheel_speed_clamp":item(1.0, "m/s per wheel", src, "motor.h MOTOR_MAX_SPEED"),
            "wheel_speed_clamp_equivalent":item(1/.024, "rad/s", calc, "firmware clamp / nominal radius"),
            "command_limits":item(None, "m/s, rad/s", measurement, "firmware variant and loaded motor capability"),
            "encoder":item(1040, "counts per output revolution", src, "motor.h MOTOR_ENCODER_CIRCLE"),
            "encoder_nominal":item("13 ppr per motor channel, Hall quadrature, 20:1 and x4 yield 1040",
                                  None, nominal, "310电机参数.pdf p.3"),
            "pid":item({"kp":1.0,"ki":.2,"kd":.2,"mode":"incremental","period_ms":10},
                       None, src, "motor.c and motor.h, sample"),
            "sim_settings":item(config["red"], "SI except delay_steps and friction", temp,
                                "environment_config.yaml, including motor lag, limits and acceleration"),
            "bench":item(None, None, measurement, "motor dead zone, asymmetry, delay, acceleration and braking")},
        "lidar": {
            "series":item("ORADAR MS200, package includes MS200e and MS200k", None, src, "MS200 driver and local manuals"),
            "actual_suffix":item(None, None, measurement, "unit label"),
            "range":item([.03,12.], "m", nominal, "MS200e A0 and MS200k A1, p5, 90% reflectance"),
            "scan":item({"deg":360,"hz":10,"resolution_deg":.8,"points_per_second":4500},
                        None, nominal, "MS200e A0 and MS200k A1, p5"),
            "accuracy_typical":item([.010,.020], "m absolute, near/far", nominal, "both manuals p5"),
            "beam_elevation_nominal":item([.5,2.], "deg from sensor base", nominal, "both manuals p5"),
            "mount_xyz":item(poses["radar_Link"].tolist(), "m relative to base_link", calc, urdf_path),
            "sim_scan_height":item(float(poses["radar_Link"][2]+.04525), "m", calc, "MJCF at spawn"),
            "sim_settings":item(config["lidar"], "SI", temp, "planar horizontal scan, noise and queue delay"),
            "bench":item(None, None, measurement, "installed scanner height, tilt/noise, real frame latency")},
        "camera": {
            "method":item("Wi-Fi camera feed and HSV color tracking", None, src,
                          "Wi-Fi yahboomcar_ws.zip colorHSV.py, colorTracker.py, mono_Tracker.py"),
            "sim_optical_center":item((poses["jq2_Link"]+[.027,0,.006]).tolist(), "m relative to base_link",
                                      temp, "neutral gimbal and approximate optical center"),
            "sim_settings":item(config["camera"], "degrees, Hz, m, rad, seconds", temp, "environment_config.yaml"),
            "bench":item(None, None, measurement, "module, active resolution/FPS, intrinsics/distortion, range, extrinsics and network delay")},
        "imu": {
            "mount_xyz":item(poses["imu_Link"].tolist(), "m relative to base_link", calc, urdf_path),
            "sim_settings":item(config["odom"], "SI", temp, "environment_config.yaml"),
            "bench":item(None, None, measurement, "bias, noise, latency, mounting angles")},
        "blue":item(config["blue"], "SI", measurement, "simulation placeholders until actual target is selected"),
        "ros2_sample": {
            "twist": item(["cmd_vel", "geometry_msgs/msg/Twist"], None, src, "twist_subscriber/main.c"),
            "odom": item(["odom_raw","nav_msgs/msg/Odometry","odom_frame","base_footprint",50],
                         "publish period ms", src, "odom_publisher/main.c"),
            "imu": item(["imu","sensor_msgs/msg/Imu","imu_frame",50],
                        "publish period ms", src, "imu_publisher/main.c"),
            "scan": item(["scan","sensor_msgs/msg/LaserScan","laser_frame",90,.12,8.],
                         "publish period ms, min/max m", src, "lidar_publisher/main.c")}}
    (ROOT/"configs/hardware_parameters.yaml").write_text(json.dumps(d, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
