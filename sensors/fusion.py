import numpy as np

from envs.evader import wrap
from sensors.lidar import direction, rotation


class Fusion:
    def __init__(self, cfg):
        self.cfg = cfg
        self.estimate = None
        self.velocity = np.zeros(2)
        self.stamp = -np.inf
        self.valid = False

    def associate(self, detection, scan):
        self.valid = False
        if detection is None or scan is None or abs(detection.time-scan.time) > self.cfg["sync_slop"]:
            return
        ranges = scan.ranges
        good = np.isfinite(ranges)
        # Join adjacent returns only when their surface depth is continuous.
        delta = np.ones(len(ranges), dtype=bool)
        both = good[1:] & good[:-1]
        delta[1:][both] = abs(ranges[1:][both]-ranges[:-1][both]) > .095
        starts = np.flatnonzero(delta)
        clusters = np.split(np.arange(len(ranges)), starts[1:])
        scan_r = rotation(scan.pose[2])
        cam_r = rotation(detection.pose[2])
        cam_at = detection.pose[:2] + cam_r @ detection.origin
        scale_depth = self.cfg["marker_height"] / (2*np.tan(detection.angular_height/2))
        candidates = []
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            p = scan.origin + ranges[cluster, None] * np.column_stack(
                (np.cos(scan.angles[cluster]), np.sin(scan.angles[cluster])))
            world = p @ scan_r.T + scan.pose[:2]
            width = np.linalg.norm(np.ptp(world, axis=0))
            if not .019 <= width <= .29:
                continue
            surface = np.median(world, axis=0)
            center = surface + self.cfg["target_radius"] * direction(
                np.arctan2(*(surface-(scan.pose[:2]+scan_r @ scan.origin))[::-1]))
            rel = cam_r.T @ (center-cam_at)
            depth = np.linalg.norm(rel)
            error = abs(wrap(np.arctan2(rel[1], rel[0])-detection.bearing))
            if error > max(.042, detection.angular_width*.58) or not .42*scale_depth <= depth <= 1.65*scale_depth:
                continue
            score = error/max(.035, detection.angular_width) + abs(np.log(depth/scale_depth))
            if detection.time-self.stamp <= self.cfg["max_age"]:
                prediction = self.estimate + self.velocity*(detection.time-self.stamp)
                score += min(1., np.linalg.norm(center-prediction))*.55
            candidates.append((score, center))
        if not candidates:
            return
        candidates.sort(key=lambda item: item[0])
        if len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .19:
            return
        center = candidates[0][1]
        dt = scan.time-self.stamp
        if dt <= 0:
            self.valid = True
            return
        if .02 < dt <= self.cfg["max_age"]:
            vel = (center-self.estimate)/dt
            vel /= max(1., np.linalg.norm(vel)/self.cfg["max_target_speed"])
            self.velocity = .65*self.velocity+.35*vel
        else:
            self.velocity = np.zeros(2)
        self.estimate, self.stamp, self.valid = center, scan.time, True

    def observation(self, time, pose, twist):
        age = min(time-self.stamp, self.cfg["max_age"])
        if self.estimate is None or time-self.stamp >= self.cfg["max_age"]:
            return np.array([0, 0, 0, 0, 0, self.cfg["max_age"]])
        rot = rotation(pose[2])
        rel = rot.T @ (self.estimate + self.velocity*age - pose[:2])
        velocity = rot.T @ self.velocity - [twist[0], 0] - twist[1]*np.array([-rel[1], rel[0]])
        return np.r_[rel, velocity, float(self.valid), age]
