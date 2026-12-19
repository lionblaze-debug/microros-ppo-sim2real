"""Offline ROS2 message/TF conversion. No ROS node, transport or actuator publishing."""
import numpy as np

from hardware_v11.fusion import axis_rotation
from hardware_v11.radar import ros_sample_view
from hardware_v11.vision import OPTICAL_XY


def stamp(seconds):
    integral = round(seconds*1_000_000_000)
    sec,nanosec = divmod(integral,1_000_000_000)
    return {"sec":sec,"nanosec":nanosec}


def xyz(data):
    return dict(zip(("x","y","z"),map(float,data),strict=True))


def header(packet):
    return {"stamp":stamp(packet.sample_timestamp),"frame_id":packet.frame_id}


def imu_message(packet):
    if not packet.valid:
        return None
    return dict(header=header(packet),angular_velocity=xyz(packet.data[:3]),
                linear_acceleration=xyz(packet.data[3:]),orientation=dict(x=0,y=0,z=0,w=1),
                orientation_covariance=[-1.,0.,0.,0.,0.,0.,0.,0.,0.])


def odom_message(packet):
    if not packet.valid:
        return None
    x,y,yaw,v,omega = map(float,packet.data)
    return dict(header=header(packet),child_frame_id="base_footprint",
                pose={"pose":dict(position=xyz((x,y,0)),orientation=dict(x=0,y=0,
                               z=float(np.sin(yaw/2)),w=float(np.cos(yaw/2))))},
                twist={"twist":dict(linear=xyz((v,0,0)),angular=xyz((0,0,omega)))})


def laser_sample_message(packet,publish_time):
    if not packet.valid:
        return None
    if publish_time+1e-9<packet.processed_timestamp:
        raise ValueError("Scan has not completed simulated processing")
    frame = ros_sample_view(packet.data,publish_time)
    frame["header"] = {"stamp":stamp(frame.pop("header_stamp")),"frame_id":frame.pop("frame_id")}
    # These fields are zero-initialized in the audited sample.
    frame["time_increment"] = frame["scan_time"] = 0.
    frame["ranges"] = frame["ranges"].tolist()
    frame["intensities"] = frame["intensities"].tolist()
    return frame


def servo_degrees(s1,s2):
    raw = ((np.asarray([s1,s2],dtype=np.int64)+128)%256)-128
    return np.clip(raw,[-90,-90],[90,20])


def gimbal_tf(chain,estimated_angles,laser_xyz,imu_xyz):
    """CAD/estimated extrinsics. Frame aliases laser_frame and imu_frame match sample publishers."""
    def row(parent,child,translation,rotation):
        return dict(parent=parent,child=child,xyz=np.asarray(translation).tolist(),
                    rotation_matrix=np.asarray(rotation).tolist())
    eye = np.eye(3)
    return [row("base_link","laser_frame",laser_xyz,eye),
            row("base_link","imu_frame",imu_xyz,eye),
            row("base_link","gimbal_pan_link",chain.pan,axis_rotation(chain.pan_axis,estimated_angles[0])),
            row("gimbal_pan_link","gimbal_tilt_link",chain.tilt,axis_rotation(chain.tilt_axis,estimated_angles[1])),
            row("gimbal_tilt_link","camera_link",chain.optics,eye),
            row("camera_link","camera_optical_frame",[0,0,0],OPTICAL_XY)]
