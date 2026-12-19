"""Offline-only extraction of the v1.5 geometric witness for static-empty data labels."""
import numpy as np

from envs.evader import wrap


def reference_action(env):
    """Return the v1.5 witness law; privileged truth is label-generation only.

    The original witness uses FreeMap clearance and waypoint selection. Stage 1
    has zero obstacles, so its direct branch is always the corresponding path.
    This function is never called by BC/PPO inference.
    """
    data = env.data
    red = data.qpos[env.red_q:env.red_q+2]
    blue = data.qpos[env.blue_q:env.blue_q+2]
    rel = blue-red
    distance = float(np.linalg.norm(rel))
    blue_v = env.model.joint("blue_root").dofadr.item()
    target_velocity = data.qvel[blue_v:blue_v+2]
    red_yaw = env.yaw(data.xmat[env.red_body])
    waypoint = blue + min(.31, max(0., distance-.34))*target_velocity
    err = wrap(float(np.arctan2(*(waypoint-red)[::-1]))-red_yaw)
    radial = float(target_velocity @ rel / max(distance,1e-9))
    speed = float(np.clip(radial+.09+1.65*(distance-.31),.065,.46))
    speed *= max(0.,float(np.cos(err)))**4
    omega = float(np.clip(4.*err,-2.7,2.7))
    return np.asarray([speed/env.cfg["red"]["v_max"],
                       omega/env.cfg["red"]["omega_max"]],dtype=np.float32)

