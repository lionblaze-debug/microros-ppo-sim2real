from dataclasses import dataclass
import mujoco
import numpy as np

RAY_GROUP = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)


@dataclass
class Scan:
    time: float
    origin: np.ndarray
    angles: np.ndarray
    ranges: np.ndarray
    pose: np.ndarray
    max_range: float


def direction(yaw):
    return np.array([np.cos(yaw), np.sin(yaw)])


def rotation(yaw):
    c, s = direction(yaw)
    return np.array([[c, -s], [s, c]])


class Lidar:
    def __init__(self, cfg):
        self.cfg = cfg
        self.angles = np.linspace(-np.pi, np.pi, cfg["count"], endpoint=False)
        self.ids = np.empty(len(self.angles), dtype=np.int32)

    def capture(self, model, data, origin, base, yaw, pose, rng):
        angles = self.angles+yaw
        rays = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
        ranges = np.empty(len(angles))
        mujoco.mj_multiRay(model, data, origin, rays.ravel(), RAY_GROUP, True, -1,
                          self.ids, ranges, len(ranges), self.cfg["max"])
        valid = (ranges >= self.cfg["min"]) & (rng.random(len(ranges)) >= self.cfg["drop"])
        noisy = np.clip(ranges + rng.normal(0, self.cfg["noise"], len(ranges)),
                        self.cfg["min"], self.cfg["max"])
        return Scan(data.time, rotation(yaw).T @ (origin[:2]-base[:2]),
                    self.angles, np.where(valid, noisy, np.inf), pose.copy(), self.cfg["max"])


def sectors(scan, maximum=12.):
    if scan is None:
        return np.full(24, maximum)
    indices = ((scan.angles + np.pi) * 24 / (2*np.pi)).astype(int).clip(0, 23)
    result = np.full(24, scan.max_range)
    np.minimum.at(result, indices, scan.ranges)
    return result
