"""Physical command conversion shared by simulation and offline deployment."""
import numpy as np


def twist(action, drive):
    return np.clip(action, -1, 1) * [drive["v_max"], drive["omega_max"]]


def saturate(command, drive):
    v, omega = command
    differential = omega * drive["half_track"]
    peak = max(abs(v - differential), abs(v + differential))
    return np.asarray(command) / max(1., peak / (drive["radius"] * drive["wheel_max"]))


def watchdog(command, *, scan_age, odom_age, command_age, connected, emergency,
             speed_limit=.12, yaw_limit=.7):
    ages = np.asarray([scan_age, odom_age, command_age])
    if emergency or not connected or not np.all(np.isfinite(ages)) or np.any(ages < 0):
        return np.zeros(2)
    if np.any(ages > [.25, .15, .15]) or not np.all(np.isfinite(command)):
        return np.zeros(2)
    return np.clip(command, [-speed_limit, -yaw_limit], [speed_limit, yaw_limit])
