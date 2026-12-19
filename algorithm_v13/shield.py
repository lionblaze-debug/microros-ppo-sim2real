"""Local, sensor-only command limits for the locked simulator."""
from dataclasses import dataclass

import numpy as np


# CAD envelope in the base plane, conservatively centered at base_link.
HALF_BODY = np.array([.102,.078])
MAX_SCAN_AGE = .22  # newest point of the already deskewed scan
MAX_ODOM_AGE = .15
MARGIN = .016


def linear_stop(speed):
    v = abs(speed)
    return .16*v + .16*v*v


def angular_stop(speed):
    return .25*abs(speed)


@dataclass(frozen=True)
class Decision:
    raw: np.ndarray
    safe: np.ndarray
    reason: str
    stop_m: float = 0.
    danger_deg: float | None = None
    scan_age_s: float | None = None

    @property
    def intervened(self):
        return bool(np.max(abs(self.raw-self.safe))>1e-7)

    @property
    def brake(self):
        return self.intervened and bool(np.any(self.raw!=0) and np.all(self.safe==0))


def arc(distance, theta):
    fractions = np.linspace(1/10,1,10)
    yaw = theta*fractions
    if abs(theta)<1e-8:
        return distance*fractions, np.zeros_like(fractions), yaw
    return distance*np.sin(yaw)/theta, distance*(1-np.cos(yaw))/theta, yaw


def intrusion(points, half, distance, yaw):
    """Point index entering the inflated swept rectangle or worsening an existing overlap."""
    x,y,theta = arc(distance,yaw)
    dx,dy = points[:,0,None]-x,points[:,1,None]-y
    c,s = np.cos(theta),np.sin(theta)
    future = np.maximum(abs(c*dx+s*dy)-half[0],abs(-s*dx+c*dy)-half[1])
    current = np.max(abs(points)-half,axis=1)
    inside = np.min(future,axis=1)<np.minimum(current-.001,0)
    indices = np.flatnonzero(inside)
    return int(indices[np.argmin(np.linalg.norm(points[indices],axis=1))]) if indices.size else None


def limit(raw, measured, scan, scan_age, odom_age):
    raw = np.asarray(raw,dtype=float)
    v,w = measured
    diagnostic_stop=float(linear_stop(v))
    if (scan is None or scan_age is None or not 0<=scan_age<=MAX_SCAN_AGE or odom_age is None
            or not 0<=odom_age<=MAX_ODOM_AGE):
        return Decision(raw,np.zeros(2),"stale_or_missing_scan_odom",diagnostic_stop,scan_age_s=scan_age)
    finite = np.isfinite(scan.ranges) & (scan.ranges>0)
    if not finite.any():
        return Decision(raw,np.zeros(2),"no_usable_returns",diagnostic_stop,scan_age_s=scan_age)
    angles = scan.angles[finite]
    ranges = scan.ranges[finite]
    xy = np.column_stack([np.cos(angles),np.sin(angles)])*ranges[:,None]
    points = xy[ranges<.48]
    # Scan deskew is already in the vehicle frame. Inflate for residual scene motion and odometry error.
    half = HALF_BODY + MARGIN + .08*(scan_age+.05)
    d = float(np.copysign(linear_stop(v), v)) if abs(v)>.025 else 0.
    turn = float(np.copysign(angular_stop(w), w)) if abs(w)>.12 else 0.
    momentum = intrusion(points,half,d,turn) if (d or turn) else None
    if momentum is not None:
        p=points[momentum]
        return Decision(raw,np.zeros(2),"braking_sweep_risk",diagnostic_stop,
                        float(np.degrees(np.arctan2(p[1],p[0]))),scan_age)

    forward_coverage = np.count_nonzero((np.cos(angles) if raw[0]>=0 else -np.cos(angles))>.866)
    sampled_quadrants = len(np.unique(np.floor((angles+np.pi)/(np.pi/2)).clip(0,3)))
    target = raw.copy()
    if forward_coverage<3:
        target[0] = np.clip(target[0],-.07,.07)
    if sampled_quadrants<4:
        target[1] = np.clip(target[1],-.35,.35)

    def candidate(command):
        v,w = command
        distance = np.copysign(linear_stop(v)+.05*abs(v),v)
        theta = np.copysign(angular_stop(w)+.05*abs(w),w)
        return intrusion(points,half,distance,theta)

    hit = candidate(target)
    if hit is None:
        reason = "limited_scan_coverage" if np.any(raw!=target) else "clear"
        return Decision(raw,target,reason,diagnostic_stop,scan_age_s=scan_age)
    p=points[hit]
    angle = float(np.degrees(np.arctan2(p[1],p[0])))
    for scale in (.75,.5,.25):
        safe = target*scale
        if candidate(safe) is None:
            return Decision(raw,safe,"swept_footprint_limit",diagnostic_stop,angle,scan_age)
    rotate = target*np.array([0.,1.])
    if rotate[1] and candidate(rotate) is None:
        return Decision(raw,rotate,"linear_blocked",diagnostic_stop,angle,scan_age)
    return Decision(raw,np.zeros(2),"swept_footprint_stop",diagnostic_stop,angle,scan_age)
