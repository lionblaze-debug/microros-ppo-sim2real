from dataclasses import dataclass

import numpy as np

from envs.evader import wrap
from sensors.lidar import rotation


def axis_rotation(axis,theta):
    axis = np.array(axis,dtype=float)
    axis /= np.linalg.norm(axis)
    x,y,z = axis
    wedge = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(theta)*wedge+(1-np.cos(theta))*(wedge@wedge)


def z_rotation(yaw):
    output = np.eye(3)
    output[:2,:2] = rotation(yaw)
    return output


@dataclass(frozen=True)
class CameraChain:
    pan: np.ndarray
    tilt: np.ndarray
    optics: np.ndarray
    pan_axis: np.ndarray
    tilt_axis: np.ndarray

    def base_transform(self,angles):
        pan = axis_rotation(self.pan_axis,angles[0])
        tilt = pan@axis_rotation(self.tilt_axis,angles[1])
        return self.pan+pan@self.tilt+tilt@self.optics,tilt


def deskew(frame,lidar,origin,poses):
    points = lidar.local_rays(frame.angles)*np.where(np.isfinite(frame.ranges),frame.ranges,0.)[:,None]
    local = points+origin
    odom,valid = poses.at(frame.timestamps)
    cos,sin = np.cos(odom[:,2]),np.sin(odom[:,2])
    world = np.column_stack([odom[:,0]+cos*local[:,0]-sin*local[:,1],
                             odom[:,1]+sin*local[:,0]+cos*local[:,1]])
    return world,valid & np.isfinite(frame.ranges)


class Fusion:
    def __init__(self,cfg,chain,poses,gimbal,lidar,origin):
        self.cfg,self.chain,self.poses,self.gimbal,self.lidar,self.origin = cfg,chain,poses,gimbal,lidar,origin
        self.position = None
        self.velocity = np.zeros(2)
        self.timestamp = -np.inf
        self.valid = False
        self.pair = None
        self.skew = None
        self.reason = "waiting"

    def camera_geometry(self,packet):
        t = packet.sample_timestamp
        angles = self.gimbal.at(t)
        body,good = self.poses.at(t)
        if angles is None or not good[0]:
            return None
        pos,r = self.chain.base_transform(angles)
        yaw = z_rotation(body[0,2])
        center = np.r_[body[0,:2],0.] + yaw@pos
        ray = yaw@r@packet.data.unit_ray()
        return center, float(np.arctan2(ray[1],ray[0]))

    def update(self,camera,scans,now):
        if camera is None:
            self.valid,self.reason = False,"camera_missing_or_stale"
            return
        if not scans:
            self.valid,self.reason = False,"scan_missing_or_stale"
            return
        geometry = self.camera_geometry(camera)
        if geometry is None:
            self.valid,self.reason = False,"pose_missing"
            return
        tc = camera.sample_timestamp
        best_scan = min(scans,key=lambda p:max(p.data.timestamps[0]-tc,tc-p.data.timestamps[-1],0.))
        if (camera.sequence_id,best_scan.sequence_id)==self.pair:
            return
        self.pair = (camera.sequence_id,best_scan.sequence_id)
        self.valid = False
        self.skew = None
        frame = best_scan.data
        world,valid = deskew(frame,self.lidar,self.origin,self.poses)
        delta = frame.timestamps-tc
        valid &= abs(delta)<=self.cfg["max_point_skew_s"]+1e-10
        if not valid.any():
            self.reason = "point_time_or_no_range"
            return
        discontinuity = np.r_[True, (~valid[1:])|(~valid[:-1])|
                               (np.linalg.norm(np.diff(world,axis=0),axis=1)>.11)]
        starts = np.flatnonzero(discontinuity)
        segments = np.split(np.arange(len(world)),starts[1:])
        if (len(segments)>1 and valid[0] and valid[-1] and
                np.linalg.norm(world[0]-world[-1]) < .11):
            segments = [np.r_[segments[-1],segments[0]],*segments[1:-1]]
        origin,bearing = geometry
        scale_depth = .070/max(camera.data.height,.008)
        candidates = []
        prior = self.position is not None and now-self.timestamp<self.cfg["track_expiry_s"]
        for indices in segments:
            if len(indices)<2 or not valid[indices].all():
                continue
            points = world[indices]
            width = np.linalg.norm(np.ptp(points,axis=0))
            if not .012<width<.29:
                continue
            # Prior target velocity is only applied to tentative target clusters.
            aligned = points-self.velocity*delta[indices,None] if prior else points
            surface = np.median(aligned,axis=0)
            v = surface-origin[:2]
            depth = np.linalg.norm(v)
            if depth<.02:
                continue
            offset = wrap(np.arctan2(v[1],v[0])-bearing)
            az_error = abs(offset)
            if az_error>max(.050,camera.data.width*.6) or not .38*scale_depth<=depth<=2*scale_depth:
                continue
            # Use the camera bearing to reduce lateral bias from a half-visible lidar face.
            angle = bearing+.25*offset
            center = origin[:2]+(depth+.06)*np.array([np.cos(angle),np.sin(angle)])
            score = az_error/max(.06,camera.data.width)+.6*abs(np.log(depth/scale_depth))
            if prior:
                score += min(1.,np.linalg.norm(center-self.position-self.velocity*(tc-self.timestamp)))*.6
            candidates.append((score,center,float(np.median(delta[indices]))))
        candidates.sort(key=lambda x:x[0])
        if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.12):
            self.reason = "cluster_absent_or_ambiguous"
            return
        _,position,self.skew = candidates[0]
        dt = tc-self.timestamp
        if prior and dt>.025:
            velocity = (position-self.position)/dt
            velocity *= min(1.,self.cfg["max_target_speed"]/max(np.linalg.norm(velocity),1e-9))
            self.velocity = .65*self.velocity+.35*velocity
        elif not prior:
            self.velocity[:] = 0
        if dt>=0.:
            self.position,self.timestamp = position,tc
        self.valid,self.reason = True,"matched"

    def observation(self,now,base,twist):
        age = now-self.timestamp
        expiry = self.cfg["track_expiry_s"]
        if self.position is None or age>=expiry:
            return np.array([0,0,0,0,0,expiry])
        inv = rotation(base[2]).T
        rel = inv@(self.position+self.velocity*age-base[:2])
        dv = inv@self.velocity-np.array([twist[0],0.])-twist[1]*np.array([-rel[1],rel[0]])
        return np.r_[rel,dv,float(self.valid),age]
