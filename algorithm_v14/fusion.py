"""Camera-gated LiDAR cluster association using only timestamped sensor data."""
import numpy as np

from envs.evader import wrap
from hardware_v11.fusion import Fusion, deskew, z_rotation


class Association(Fusion):
    def __init__(self,*args):
        super().__init__(*args)
        self.confidence=0.
        self.chosen_indices=()

    def update(self,camera,scans,now):
        geom=self.camera_geometry(camera) if camera is not None else None
        if geom is None or not scans:
            self.valid=False
            self.confidence=0.
            self.reason="camera_pose_or_scan_missing"
            return
        tc=camera.sample_timestamp
        packet=min(scans,key=lambda p:max(p.data.timestamps[0]-tc,tc-p.data.timestamps[-1],0.))
        key=(camera.sequence_id,packet.sequence_id)
        if key==self.pair:
            return
        self.pair=key
        self.valid=False
        self.confidence=0.
        self.skew=None
        self.chosen_indices=()
        if tc<self.timestamp:
            self.reason="nonmonotonic_camera_stamp"
            return
        frame=packet.data
        points,valid=deskew(frame,self.lidar,self.origin,self.poses)
        delta=frame.timestamps-tc
        valid &= abs(delta)<=self.cfg["max_point_skew_s"]+1e-10
        origin,bearing=geom
        vector=points-origin[:2]
        depth=np.linalg.norm(vector,axis=1)
        offset=wrap(np.arctan2(vector[:,1],vector[:,0])-bearing)
        # The detection's apparent dimensions are plausibility cues, not measurements.
        box=camera.data
        scale=.070/max(box.height,.008)
        half_angle=max(.022,np.arctan(box.width*.5)+.020)
        near=(abs(offset)<=half_angle)&(depth>=.60*scale)&(depth<=1.58*scale)
        pose,_=self.poses.at(tc)
        _,optics_rotation=self.chain.base_transform(self.gimbal.at(tc))
        optical_to_world=z_rotation(pose[0,2])@optics_rotation
        heights=self.origin[2]+self.lidar.local_rays(frame.angles)[:,2]*np.where(np.isfinite(frame.ranges),frame.ranges,0.)
        optical=np.column_stack([vector,heights-origin[2]])@optical_to_world
        projected_vertical=optical[:,2]/np.maximum(optical[:,0],1e-6)
        near &= (optical[:,0]>0.) & (abs(projected_vertical-box.vertical)<=.5*box.height+.022)
        cut=np.r_[True,(~valid[:-1])|(~valid[1:])|(np.linalg.norm(np.diff(points,axis=0),axis=1)>.085)]
        pieces=np.split(np.arange(len(depth)),np.flatnonzero(cut)[1:])
        if len(pieces)>1 and valid[0] and valid[-1] and np.linalg.norm(points[0]-points[-1])<.085:
            pieces=[np.r_[pieces[-1],pieces[0]],*pieces[1:-1]]
        prior_age=tc-self.timestamp
        prior=self.position is not None and prior_age<.34
        prediction=self.position+self.velocity*prior_age if prior else None
        candidates=[]
        for part in pieces:
            keep=part[valid[part]&near[part]]
            if not keep.size or np.linalg.norm(np.ptp(points[part],axis=0))>.25:
                continue
            if len(keep)==1 and (not prior or prior_age>.18):
                continue
            corrected=points[keep]-self.velocity*delta[keep,None] if prior else points[keep]
            surface=np.median(corrected,axis=0)
            radius=float(np.linalg.norm(surface-origin[:2]))
            angle=bearing+.24*float(np.median(offset[keep]))
            center=origin[:2]+(radius+.06)*np.array([np.cos(angle),np.sin(angle)])
            innovation=np.linalg.norm(center-prediction) if prior else 0.
            bound=.13+.65*prior_age if prior else 1.
            if innovation>bound or (len(keep)==1 and innovation>.08):
                continue
            score=(abs(float(np.median(offset[keep])))/half_angle
                   +abs(np.log(radius/scale))+.55*innovation/bound+.15*float(np.mean(abs(delta[keep])))/.06)
            candidates.append((score,center,keep))
        candidates.sort(key=lambda c:c[0])
        if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.16):
            self.reason="cluster_absent_or_ambiguous"
            return
        score,center,keep=candidates[0]
        confidence=float(np.exp(-score))
        if confidence<.40:
            self.confidence=confidence
            self.reason="cluster_confidence_below_floor"
            return
        if prior and prior_age>.025:
            dv=(center-self.position)/prior_age
            dv*=min(1.,self.cfg["max_target_speed"]/max(np.linalg.norm(dv),1e-9))
            self.velocity=.65*self.velocity+.35*dv
        elif not prior:
            self.velocity[:]=0.
        self.position,self.timestamp=center,tc
        self.valid,self.reason=True,"matched"
        self.skew=float(np.median(delta[keep]))
        self.confidence=confidence
        self.chosen_indices=tuple(int(i) for i in keep)
