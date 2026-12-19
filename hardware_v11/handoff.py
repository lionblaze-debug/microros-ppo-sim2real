import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from envs.config import ROOT
from hardware_v11.environment import HardwareEnv
from hardware_v11.ros_contract import gimbal_tf, imu_message, laser_sample_message, odom_message, servo_degrees
from hardware_v11.verify import OUT,place,run
from scripts.train import sha


def main():
    env = HardwareEnv(level=1,gimbal="fixed")
    try:
        place(env)
        run(env,[0,0],8)
        raw = env.clock.latest["odom_raw"]
        imu = env.clock.latest["imu"]
        scan = env.clock.latest["scan"]
        message = laser_sample_message(scan,env.data.time)
        assert len(message["ranges"])==360 and message["time_increment"]==0.
        assert imu_message(imu)["orientation_covariance"][0]==-1
        assert odom_message(raw)["child_frame_id"]=="base_footprint"
        assert servo_degrees(246,80).tolist()==[-10,20]
        try:
            laser_sample_message(scan,scan.processed_timestamp-.001)
        except ValueError:
            causal = True
        else:
            raise AssertionError("Unprocessed scan was turned into a ROS message")
        imu_origin = env.model.body("imu_Link").pos
        tf = gimbal_tf(env.chain,env.gimbal.estimated,env.radar_origin,imu_origin)
        assert tf[-1]["child"]=="camera_optical_frame"
        xml = ET.fromstring(env.xml)
        for mesh in xml.findall(".//mesh"):
            mesh.set("file",os.path.relpath(mesh.get("file"),OUT).replace("\\","/"))
        ET.indent(xml)
        path = OUT/"aligned_scene.xml"
        ET.ElementTree(xml).write(path,encoding="utf-8")
        check = mujoco.MjModel.from_xml_path(str(path))
        assert (check.nq,check.ngeom,check.nu)==(env.model.nq,env.model.ngeom,env.model.nu)
        candidates = []
        # This is a conservative geometry warning, not a claim of self-clearance.
        # Compare the visual head and radar enclosing mesh radii throughout its command envelope.
        m,d = env.model,env.data
        head = next(i for i in range(m.ngeom) if m.geom_bodyid[i]==m.body("jq2_Link").id)
        radar = next(i for i in range(m.ngeom) if m.geom_bodyid[i]==m.body("radar_Link").id)
        for pan in (-90,-45,0,45,90):
            for tilt in (-60,-30,0,15,30):
                d.qpos[env.servo_joint] = np.radians([pan,tilt])
                mujoco.mj_forward(m,d)
                gap = (np.linalg.norm(d.geom_xpos[head]-d.geom_xpos[radar])
                       - m.geom_rbound[head]-m.geom_rbound[radar])
                candidates.append(float(gap))
        report = dict(valid_offline_ros=True,early_ros_scan_rejected=causal,scan_bins=len(message["ranges"]),
                      tf=tf,compiled_scene_sha256=sha(path),joints=m.njnt,actuators=m.nu,
                      conservative_cad_screen=dict(poses=len(candidates),min_enclosing_sphere_gap_m=min(candidates),
                           overlap_candidates=sum(x<0 for x in candidates)))
        (OUT/"handoff.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report["conservative_cad_screen"]))
    finally:
        env.close()


if __name__=="__main__":
    main()
