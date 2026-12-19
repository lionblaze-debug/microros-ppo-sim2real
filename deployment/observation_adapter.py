import numpy as np

from sensors.lidar import sectors

LOW = np.array([0]*24 + [-12, -12, -40, -40, 0, 0, -2, -12, -.48, -3], np.float32)
HIGH = np.array([12]*24 + [12, 12, 40, 40, 1, .55, 2, 12, .48, 3], np.float32)


def observation(scan, target, twist, last_command):
    features = np.r_[sectors(scan), target, twist, last_command].astype(np.float32)
    return np.clip(features, LOW, HIGH)
