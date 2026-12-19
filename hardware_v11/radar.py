from dataclasses import dataclass

import mujoco
import numpy as np

from hardware_v11.clock import Periodic

RAY_GEOMS = np.array([1,0,0,1,0,0],dtype=np.uint8)


@dataclass(frozen=True)
class Sweep:
    timestamps: np.ndarray
    geometry_timestamps: np.ndarray
    angles: np.ndarray
    ranges: np.ndarray
    intensities: np.ndarray
    end: float


class RotatingLidar:
    def __init__(self,cfg):
        if not 7 <= cfg["rotation_hz"] <= 15:
            raise ValueError("MS200k rotation must be within 7–15 Hz")
        self.cfg = cfg
        self.point_timer = Periodic(cfg["point_hz"])
        self.hz = cfg["rotation_hz"]
        self.angle_zero = np.radians(cfg["zero_deg"])
        self.elevation = np.radians(cfg["elevation_deg"])
        self.seq = 0
        self.parts = []
        self.point_count = 0
        self.last_raw = None

    def phase(self,t):
        return self.angle_zero+self.cfg["direction"]*(2*np.pi*self.hz*t % (2*np.pi))

    def local_rays(self, angles):
        elev = self.elevation
        return np.column_stack([np.cos(angles)*np.cos(elev), np.sin(angles)*np.cos(elev),
                                np.full(len(angles),np.sin(elev))])

    def batch(self,m,d,site,now,scheduler,rng):
        indices = self.point_timer.due(now)
        if not indices:
            return
        stamps = np.array(indices,dtype=float)/self.cfg["point_hz"]
        turns = np.floor(stamps*self.hz + 1e-9).astype(int)
        angles = self.phase(stamps)
        directions = self.local_rays(angles)@d.site_xmat[site].reshape(3,3).T
        hit = np.empty(len(stamps),np.int32)
        ranges = np.empty(len(stamps))
        near,far = self.cfg["range"]
        mujoco.mj_multiRay(m,d,d.site_xpos[site],directions.ravel(),RAY_GEOMS,True,-1,
                          hit,ranges,len(stamps),far)
        band = (ranges>=2).astype(int)
        valid = (ranges>=near) & (ranges<=far) & (rng.random(len(stamps))>=self.cfg["point_drop"])
        ranges += np.asarray(self.cfg["bias_m"])[band]+rng.normal(0,np.asarray(self.cfg["sigma_m"])[band])
        ranges = np.where(valid,np.clip(np.rint(ranges*1000)/1000,near,far),np.inf)
        intensity = np.where(valid,np.rint(230/(1.+.5*ranges**2)),0).astype(np.uint8)
        for i in np.split(np.arange(len(turns)),np.flatnonzero(np.diff(turns))+1):
            if turns[i[0]] != self.seq:
                self.complete(now,scheduler)
                self.seq = turns[i[0]]
            self.parts.append(np.column_stack([stamps[i],np.full(len(i),now),angles[i],ranges[i],intensity[i]]))
        self.point_count += len(stamps)

    def complete(self,now,scheduler):
        data = np.concatenate(self.parts,axis=0)
        end = (self.seq+1)/self.hz
        frame = Sweep(data[:,0],data[:,1],data[:,2],data[:,3],data[:,4].astype(np.uint8),end)
        self.last_raw = frame
        scheduler.enqueue("scan",float(data[0,0]),now,frame,self.cfg,"laser_frame")
        self.parts.clear()


def ros_sample_view(sweep, publication_timestamp):
    """ESP32 sample-style 360 bins. This view discards the raw point-time mapping."""
    # Sample driver indexes device angles in clockwise degrees, then reverses/offsets bins.
    device = np.floor(np.mod(-np.degrees(sweep.angles),360)+1e-8).astype(int)%360
    index = (180-device)%360
    ranges = np.zeros(360)
    intensities = np.zeros(360)
    for i,r,intensity in zip(index,sweep.ranges,sweep.intensities,strict=True):
        ranges[i] = r if np.isfinite(r) else 0.
        intensities[i] = intensity
    return dict(frame_id="laser_frame",header_stamp=publication_timestamp,angle_min=-np.pi,
                angle_max=np.pi,angle_increment=np.pi/180,time_increment=None,scan_time=None,
                range_min=.12,range_max=8.,ranges=ranges,intensities=intensities)


def reconstruct_native_times(first_ms, preceding_first_s=None, count=12, point_hz=4500):
    """Unwrap a manual A1 packet stamp, then estimate the remaining point times."""
    if not 0 <= first_ms < 30000 or count < 1 or point_hz <= 0:
        raise ValueError("Invalid MS200k packet timing")
    first = first_ms/1000
    if preceding_first_s is not None:
        first += 30*round((preceding_first_s-first)/30)
    return first+np.arange(count)/point_hz
