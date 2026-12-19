import numpy as np


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


class Evader:
    """Seeded waypoint controller using arena geometry exclusively."""
    def __init__(self, rng, config, half, obstacles):
        self.rng, self.config, self.half, self.obstacles = rng, config, half, obstacles
        self.until = 0.

    def clearances(self, points):
        wall = self.half - np.max(np.abs(points), axis=-1)
        for obstacle in self.obstacles:
            center = np.asarray(obstacle[0], dtype=float)
            if len(obstacle) == 2:
                # Legacy callers with circular obstacles retain their original
                # radius semantics; v2.7 square prisms use exact box distance.
                radius = float(obstacle[1])
                clearance = np.linalg.norm(points-center, axis=-1)-radius
            else:
                half_extents = np.asarray(obstacle[1:3], dtype=float)
                delta = np.abs(points-center)-half_extents
                clearance = (np.linalg.norm(np.maximum(delta, 0.0), axis=-1)
                             + np.minimum(np.max(delta, axis=-1), 0.0))
            wall = np.minimum(wall, clearance)
        return wall

    def command(self, time, position, yaw):
        if time >= self.until or np.linalg.norm(self.goal-position) < .26:
            candidates = self.rng.uniform(-self.half+.38, self.half-.38, size=(32, 2))
            distance = np.linalg.norm(candidates-position, axis=-1)
            valid = candidates[(self.clearances(candidates) > .34) & (distance > .75)]
            self.goal = valid[0] if len(valid) else -position
            self.speed = self.rng.uniform(self.config["speed_min"], self.config["speed_max"])
            self.until = time + self.rng.uniform(3.5, 8.)
        desired = np.arctan2(*(self.goal-position)[::-1])
        headings = yaw + np.linspace(-np.pi, np.pi, 25)
        forward = np.stack([np.cos(headings), np.sin(headings)], axis=-1)
        probes = position + forward[:, None, :] * np.array([.20, .38])[None, :, None]
        clearance = np.min(self.clearances(probes), axis=1)
        cost = abs(wrap(headings-desired)) + .22*abs(wrap(headings-yaw))
        cost += 25 * np.maximum(.20-clearance, 0)
        turn = wrap(headings[np.argmin(cost)]-yaw)
        return np.array([self.speed * max(0., np.cos(turn))**2,
                         np.clip(4*turn, -self.config["omega_max"], self.config["omega_max"])])
