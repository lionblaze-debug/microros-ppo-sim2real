from dataclasses import dataclass

import mujoco
import numpy as np

from sensors.lidar import RAY_GROUP, rotation


@dataclass
class Detection:
    time: float
    origin: np.ndarray
    bearing: float
    angular_width: float
    angular_height: float
    fraction: float
    pose: np.ndarray


class Camera:
    def __init__(self, cfg, marker_geom):
        self.cfg, self.marker_geom = cfg, marker_geom
        self.fov = np.radians([cfg["hfov_deg"], cfg["vfov_deg"]])/2
        self.samples = np.array([[x, y, z] for x in [-.98, 0, .98]
                                 for y in [-.98, 0, .98] for z in [-.98, 0, .98]
                                 if max(abs(x), abs(y), abs(z)) > 0])

    def capture(self, model, data, site, base, yaw, pose, rng):
        origin = data.site_xpos[site]
        attitude = data.site_xmat[site].reshape(3, 3)
        marker = self.marker_geom
        marker_matrix = data.geom_xmat[marker].reshape(3, 3)
        offsets = self.samples * model.geom_size[marker]
        rays = offsets @ marker_matrix.T + data.geom_xpos[marker] - origin
        local = rays @ attitude
        angles = np.column_stack((np.arctan2(local[:, 1], local[:, 0]),
                                  np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1))))
        distances = np.linalg.norm(rays, axis=1)
        candidates = np.flatnonzero((np.abs(angles) <= self.fov).all(axis=1)
                                    & (distances <= self.cfg["range"]) & (local[:, 0] > 0))
        if len(candidates) < 3 or rng.random() < self.cfg["drop"]:
            return None
        geom_id = np.empty(1, np.int32)
        visible = []
        for index in candidates:
            mujoco.mj_ray(model, data, origin, rays[index]/distances[index], RAY_GROUP,
                          True, -1, geom_id)
            if geom_id[0] == marker:
                visible.append(index)
        if len(visible) < 3:
            return None
        pixel_angles = angles[visible]
        spans = np.ptp(pixel_angles, axis=0)
        if np.min(spans) < .004:
            return None
        sensor_yaw = np.arctan2(attitude[1, 0], attitude[0, 0])
        bearing = (pixel_angles[:, 0].max()+pixel_angles[:, 0].min())/2
        bearing += sensor_yaw-yaw + rng.normal(0, self.cfg["angle_noise"])
        return Detection(data.time, rotation(yaw).T @ (origin[:2]-base[:2]), bearing,
                         *spans, len(visible)/len(self.samples), pose.copy())
