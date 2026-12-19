import numpy as np


def limit_motion(command, ranges, measured_speed, enabled):
    if not enabled:
        return command, False
    v, omega = command
    if v < 0:
        nearby = np.r_[ranges[:2], ranges[-2:]]
    else:
        nearby = ranges[10:14]
    stopping = .12+.11*abs(measured_speed)+measured_speed**2/(2*.65)
    emergency = bool(abs(v) > 1e-6 and np.min(nearby) < stopping)
    return np.array([0. if emergency else v, omega]), emergency
