"""Reset sampling and offline scoring for square-obstacle pursuit."""
import numpy as np


def boxes(env):
    return [(int(g), env.data.mocap_pos[slot, :2].copy(), env.model.geom_size[g, :2].copy())
            for g, slot in zip(env.obstacles, env.obstacle_slots) if env.model.geom_contype[g]]


def intersections(start, end, geometry, padding=0.0):
    """Return obstacle IDs whose (optionally expanded) square intersects the segment."""
    delta = end - start
    hits = set()
    for geom, center, half in geometry:
        enter, leave = 0., 1.
        for axis in range(2):
            lo, hi = center[axis] - half[axis] - padding, center[axis] + half[axis] + padding
            if abs(delta[axis]) < 1e-10:
                if not lo <= start[axis] <= hi:
                    break
            else:
                bounds = sorted(((lo - start[axis]) / delta[axis], (hi - start[axis]) / delta[axis]))
                enter, leave = max(enter, bounds[0]), min(leave, bounds[1])
                if enter > leave:
                    break
        else:
            hits.add(geom)
    return hits


class ObstacleAudit:
    """v1 rubric, computed after policy actions from simulator geometry.

    Encounter: within 0.65 m of a square surface when it intersects the
    pursuit segment widened by 0.115 m. Count each square once per episode.
    Pass: move 0.35 m and cross the far side on the original approach axis
    within 8 s, outside the inflated square. Collision invalidates a pass
    made on the terminal tick. A sequence requires at least two such passes.
    Reacquisition: three visible camera ticks within 5 s after a geometry-
    occluded camera outage lasting at least 0.30 s following prior detection.
    """

    def __init__(self, env):
        self.geometry = boxes(env)
        self.pending = {}
        self.passed = set()
        self.seen = False
        self.visible_ticks = 0
        self.occluded = 0.
        self.recovery_start = None
        self.outages = self.recovered = 0

    def step(self, red, blue, time, dt, camera, collision):
        blocked = intersections(red, blue, self.geometry, .115)
        for geom, center, half in self.geometry:
            offset = center - red
            clearance = np.linalg.norm(np.maximum(np.abs(offset) - half, 0.))
            if geom in blocked and clearance <= .65 and geom not in self.pending:
                axis = offset / max(np.linalg.norm(offset), 1e-9)
                self.pending[geom] = (red.copy(), axis, time, np.linalg.norm(blue - red))
            if geom not in self.pending or collision:
                continue
            start, axis, began, pursuit_distance = self.pending[geom]
            if (time - began <= 8. and np.linalg.norm(red - start) >= .35
                    and (red - center) @ axis >= np.abs(axis) @ half + .115
                    and np.linalg.norm(blue - red) <= pursuit_distance + .25):
                self.passed.add(geom)
        if camera:
            self.seen = True
            self.occluded = 0.
            self.visible_ticks += 1
        else:
            self.visible_ticks = 0
            if self.seen and intersections(red, blue, self.geometry):
                self.occluded += dt
                if self.occluded + 1e-9 >= .30 and self.recovery_start is None:
                    self.outages += 1
                    self.recovery_start = time
                    self.seen = False
                    self.occluded = 0.
            else:
                self.occluded = 0.
        if self.recovery_start is not None:
            if time - self.recovery_start > 5.:
                self.recovery_start = None
            elif self.visible_ticks >= 3:
                self.recovered += 1
                self.recovery_start = None

    def result(self):
        return dict(encounters=len(self.pending), passes=len(self.passed),
                    sequence_eligible=len(self.pending) >= 2, sequence_passed=len(self.passed) >= 2,
                    occlusions=self.outages, reacquisitions=self.recovered)
