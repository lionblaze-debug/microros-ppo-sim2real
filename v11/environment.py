import json
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from envs.config import ROOT, load_config
from envs.pursuit_env import PursuitEnv
from sensors.lidar import RAY_GROUP

SETTINGS = json.loads((ROOT/"v11/config.json").read_text(encoding="utf-8"))
CELLS = {"A": (0, "visible"), "B": (0, "hidden"),
         "C": (6, "visible"), "D": (6, "hidden")}
CAM_AGE = SETTINGS["camera_max_age_s"]


def camera_geometry(env):
    """Audit-only geometric label. It never enters policy input or control."""
    m, d = env.model, env.data
    cam, mark = env.optics, env.marker
    origin = d.site_xpos[cam]
    rays = ((env.camera.samples*m.geom_size[mark]) @ d.geom_xmat[mark].reshape(3, 3).T
            + d.geom_xpos[mark] - origin)
    local = rays @ d.site_xmat[cam].reshape(3, 3)
    angles = np.column_stack((np.arctan2(local[:, 1], local[:, 0]),
                              np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1))))
    in_view = (np.abs(angles) <= env.camera.fov).all(axis=1) & (local[:, 0] > 0)
    distance = np.linalg.norm(rays, axis=1)
    candidates = np.flatnonzero(in_view & (distance <= env.camera.cfg["range"]))
    if in_view.sum() < 3:
        return "out_of_fov"
    if len(candidates) < 3:
        return "out_of_range"
    hit = np.empty(len(candidates), dtype=np.int32)
    ranges = np.empty(len(candidates))
    unit = rays[candidates]/distance[candidates, None]
    mujoco.mj_multiRay(m, d, origin, unit.ravel(), RAY_GROUP, True, -1, hit, ranges,
                      len(candidates), env.camera.cfg["range"]+.5)
    visible = candidates[hit == mark]
    if len(visible) < 3:
        return "obstacle_occlusion" if np.isin(hit, env.obstacles).any() else "other_occlusion"
    return "detectable" if np.min(np.ptp(angles[visible], axis=0)) >= .004 else "insufficient_extent"


class ExperimentEnv(PursuitEnv):
    def __init__(self, config=None, observation_dim=34, cell=None, stage=None, risk=False,
                 audit=False, profile=False, level=4):
        self.dim, self.cell, self.stage = observation_dim, cell, stage
        self.risk, self.audit = risk, audit
        super().__init__(config if config is not None else load_config(), level=level, profile=profile)
        if self.dim == 38:
            space = self.observation_space
            self.observation_space = gym.spaces.Box(np.r_[space.low, [-1,-1,0,0]].astype("float32"),
                                                    np.r_[space.high, [1,1,1,CAM_AGE]].astype("float32"))
        self.red_shell = self.model.geom("red_shell").id
        self.blue_shell = self.model.geom("blue_shell").id
        self.blue_dof = self.model.joint("blue_root").dofadr.item()
        self.red_collision = np.flatnonzero(self.mask == 2)
        self.blue_collision = np.flatnonzero(self.mask == 4)

    def configure(self):
        super().configure()
        self.last_detection = None
        self.scan_labels = {}
        self.camera_label_pending = None
        self.camera_label_delivered = None
        self.scan_target_returns = 0
        self.scan_vertical_overlap = True

    def reset(self, *, seed=None, options=None):
        if self.stage is not None:
            if self.stage == 1:
                self.level = 1
            elif self.stage == 2:
                self.level = 2
            elif self.stage == 3:
                self.level = 2
            else:
                self.level = 4
        self.initial_geometry = None
        if self.cell is not None:
            return self.paired_reset(seed)
        if self.stage == 4:
            for attempt in range(48):
                obs, info = self.paired_reset(seed if attempt == 0 else None)
                if info["admissible"]:
                    return obs, info
            raise RuntimeError("Could not sample a visible spawn in full L4")
        if self.stage == 2:
            # Keep the original all-heading position sampler, with zero obstacles.
            original = self.base_config["levels"]["2"]
            self.base_config["levels"]["2"] = 0
            try:
                obs, info = super().reset(seed=seed, options=options)
            finally:
                self.base_config["levels"]["2"] = original
        else:
            obs, info = super().reset(seed=seed, options=options)
        if self.audit:
            self.initial_geometry = camera_geometry(self)
        return obs, info

    def paired_reset(self, seed):
        self.level = 4
        count, orientation = CELLS[self.cell] if self.cell else (6, "visible")
        # Use the L4 reset as the common map, spawn positions and blue heading generator.
        super().reset(seed=seed)
        base_rng_state = self.np_random.bit_generator.state
        red = self.data.qpos[self.red_q:self.red_q+2]
        blue = self.data.qpos[self.blue_q:self.blue_q+2]
        delta = blue-red
        angle = np.arctan2(delta[1], delta[0])
        # Geometry test is always with the full map, including for A/B seed admission.
        self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
        mujoco.mj_forward(self.model, self.data)
        admissible = camera_geometry(self) == "detectable"
        if orientation == "hidden":
            angle += np.pi
            self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
        if not count:
            self.model.geom_group[self.obstacles] = 5
            self.model.geom_contype[self.obstacles] = self.model.geom_conaffinity[self.obstacles] = 0
            self.data.mocap_pos[self.obstacle_slots] = [0,0,-2]
            self.evader.obstacles = []
        # Use a distinct, paired motion RNG for the blue controller in the factorial study.
        # Gated training resets with no seed use the existing evolving RNG.
        if seed is not None:
            self.evader.rng = np.random.default_rng(seed + 177231)
        self.np_random.bit_generator.state = base_rng_state
        self.configure()
        mujoco.mj_forward(self.model, self.data)
        self.initial_geometry = camera_geometry(self)
        self.sample()
        return self.observe(), dict(admissible=admissible)

    def sample(self):
        if self.audit and self.tick % self.period["camera"] == 0:
            self.camera_label_pending = (self.tick*self.dt + self.cfg["camera"]["delay"],
                                         camera_geometry(self))
        if self.audit and self.camera_label_pending and self.camera_label_pending[0] <= self.tick*self.dt+1e-9:
            self.camera_label_delivered = self.camera_label_pending[1]
            self.camera_label_pending = None
        super().sample()
        if self.detection is not None:
            self.last_detection = self.detection
        if self.audit and self.tick % self.period["lidar"] == 0:
            returns = int(np.isin(self.lidar.ids, self.blue_collision).sum())
            z = self.data.site_xpos[self.lidar_site, 2]
            matrix = abs(self.data.geom_xmat[[self.blue_shell,self.marker]].reshape(-1,3,3)[:,2,:])
            half = np.sum(matrix*self.model.geom_size[[self.blue_shell,self.marker]], axis=1)
            centers = self.data.geom_xpos[[self.blue_shell,self.marker],2]
            overlap = bool(np.any(abs(z-centers) <= half))
            self.scan_labels[round(self.data.time, 6)] = (returns, overlap)
        if self.audit and self.scan is not None:
            key = round(self.scan.time, 6)
            self.scan_target_returns, self.scan_vertical_overlap = self.scan_labels[key]
            self.scan_labels = {k:v for k,v in self.scan_labels.items() if k >= key}

    def observe(self):
        base = super().observe()
        if self.dim == 34:
            return base
        current = self.detection
        reference = self.last_detection
        age = CAM_AGE if reference is None else np.clip(self.data.time-reference.time,0,CAM_AGE)
        valid = current is not None and self.data.time-current.time < CAM_AGE
        # Camera bearing is a body-frame measurement at acquisition time.
        # Rotation to the current body frame uses delayed gyro/odometry only.
        bearing = current.bearing+current.pose[2]-self.pose[2] if valid else 0.
        return np.r_[base, [np.sin(bearing) if valid else 0.,
                            np.cos(bearing) if valid else 0., float(valid), age]].astype(np.float32)

    def kinematics(self):
        data = self.data
        red = data.qpos[self.red_q:self.red_q+2]
        blue = data.qpos[self.blue_q:self.blue_q+2]
        delta = blue-red
        distance = np.linalg.norm(delta)
        line = delta/max(float(distance), 1e-9)
        vr = data.qvel[self.red_v:self.red_v+2]
        vb = data.qvel[self.blue_dof:self.blue_dof+2]
        local = data.xmat[self.red_body].reshape(3,3)[:,0]
        return delta, float(distance), float(vr @ local[:2]), float((vr-vb) @ line)

    def clearance(self):
        return min(mujoco.mj_geomDistance(self.model, self.data, int(i), int(j), .75, None)
                   for i in self.red_collision for j in self.blue_collision)

    def step(self, action):
        obs, reward, done, cutoff, info = super().step(action)
        if not self.audit and not self.risk:
            return obs, reward, done, cutoff, info
        delta, distance, speed, closing = self.kinematics()
        risk = SETTINGS["risk"]
        closing_pos = max(0., closing)
        stop = closing_pos*risk["actuation_delay_s"] + closing_pos**2/(2*risk["deceleration"])
        gap = self.clearance() if self.audit or distance < risk["range_m"] else .75
        risk_cost = 0.
        if self.risk and distance < risk["range_m"]:
            # Continuous cost on closing too fast for available bumper-to-bumper distance.
            safe_closing = np.sqrt(2*risk["deceleration"]*max(0., gap-risk["buffer_m"]
                                                             - closing_pos*risk["actuation_delay_s"]))
            risk_cost = -risk["weight"]*max(0., closing_pos-safe_closing)
            reward += risk_cost
        info["reward_terms"]["approach_risk"] = risk_cost
        if self.audit:
            now = self.data.time
            cam = self.detection
            scan = self.scan
            observed = bool(obs[28])
            geometry = self.camera_label_delivered or "camera_pending"
            sync = None if cam is None or scan is None else abs(cam.time-scan.time)
            stale = (scan is not None and now-scan.time > .16) or (cam is not None and now-cam.time > CAM_AGE)
            if observed:
                reason = "valid"
            elif stale:
                reason = "stale_packet"
            elif cam is None:
                reason = geometry if geometry != "detectable" else "camera_dropout"
            elif scan is None:
                reason = "scan_pending"
            elif sync > self.cfg["fusion"]["sync_slop"]:
                reason = "timestamp_pair_mismatch"
            elif not self.scan_vertical_overlap:
                reason = "below_or_above_scan_plane"
            elif not self.scan_target_returns:
                reason = "no_target_ray_or_blocked_at_scan"
            else:
                reason = "association_rejected_with_target_rays"
            estimate_live = obs[29] < self.cfg["fusion"]["max_age"]-1e-6
            yaw = self.yaw(self.data.xmat[self.red_body])
            angle = np.arctan2(delta[1], delta[0])-yaw
            ranges = np.array([]) if scan is None else scan.ranges[
                abs((scan.angles-angle+np.pi)%(2*np.pi)-np.pi) < .055]
            nearby = np.min(ranges, initial=np.inf)
            info["audit"] = dict(reason=reason, geometry=geometry, time=float(now), center_m=distance,
                gap_m=float(gap), red_v=speed, closing_mps=closing,
                red_omega=float(self.data.qvel[self.red_v+5]), blue_v=info["blue_speed"],
                radar_m=float(nearby) if np.isfinite(nearby) else None,
                cam_bearing=float(cam.bearing) if cam else None,
                cam_age_s=float(now-cam.time) if cam else None,
                scan_age_s=float(now-scan.time) if scan else None, sync_s=sync,
                estimate_age_s=float(obs[29]), historical=bool(estimate_live and not observed),
                estimate_expired=bool(not estimate_live), fusion=observed,
                fused_m=float(np.linalg.norm(obs[24:26])) if estimate_live else None,
                position_error_m=info["estimate_error"],
                suspect_association=bool(observed and info["estimate_error"] > .25),
                action=np.asarray(action).tolist(), drive_command=self.red.last.tolist(),
                motor_rad_s=self.data.ctrl[self.red_act].tolist(), braking_m=float(stop), hold_s=float(self.hold))
        return obs, reward, done, cutoff, info
