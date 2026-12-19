import copy
import math
from collections import deque
from time import perf_counter

import gymnasium as gym
import mujoco
import numpy as np

from deployment.action_adapter import twist
from deployment.observation_adapter import HIGH, LOW, observation
from envs.config import ROOT, load_config
from envs.drive import Drive
from envs.evader import Evader
from envs.obstacle_policy import validate_active_placements, validate_obstacle_model
from envs.safety import limit_motion
from sensors.camera import Camera
from sensors.fusion import Fusion
from sensors.lidar import Lidar, rotation, sectors
from sensors.odometry import Odometry


class PursuitEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config=None, level=4, shield=False, render_mode=None, follow=False,
                 profile=False):
        self.base_config = copy.deepcopy(config if config is not None else load_config())
        self.level, self.shield, self.follow = level, shield, follow
        self.profile = profile
        self.render_mode = render_mode
        self.renderer = None
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.substeps = round(self.base_config["control_dt"] / self.dt)
        assert math.isclose(self.substeps*self.dt, self.base_config["control_dt"])
        self.red_body = self.model.body("base_link").id
        self.blue_body = self.model.body("blue").id
        self.red_q = self.model.joint("red_root").qposadr.item()
        self.blue_q = self.model.joint("blue_root").qposadr.item()
        self.red_v = self.model.joint("red_root").dofadr.item()
        self.signs = np.array([1, 1, -1, -1])
        self.joints = [self.model.joint(n).qposadr.item() for n in ("zq", "zh", "yq", "yh")]
        self.red_act = [self.model.actuator(n).id for n in ("zq", "zh", "yq", "yh")]
        self.blue_act = [self.model.actuator(f"blue_w{i}").id for i in range(4)]
        self.obstacles = [self.model.geom(f"obstacle{i}").id for i in range(6)]
        self.obstacle_slots = self.model.body_mocapid[self.model.geom_bodyid[self.obstacles]]
        self.obstacle_geometry_fingerprint = validate_obstacle_model(self.model, self.obstacles)
        self.optics = self.model.site("optics").id
        self.lidar_site = self.model.site("lidar").id
        self.marker = self.model.geom("blue_marker").id
        self.mask = self.model.geom_contype.copy()
        self.affinity = self.model.geom_conaffinity.copy()
        self.floor = self.model.geom("floor").id
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.observation_space = gym.spaces.Box(LOW, HIGH, dtype=np.float32)

    def configure(self):
        self.cfg = copy.deepcopy(self.base_config)
        cfg = self.cfg
        if cfg["randomization"]["enabled"]:
            lo, hi = cfg["randomization"]["scale"]
            for kind, keys in dict(red=("half_track", "wheel_max", "accel", "brake", "tau", "friction"),
                                    blue=("speed_min", "speed_max", "tau", "friction"),
                                    lidar=("noise", "drop", "delay"),
                                    camera=("angle_noise", "drop", "delay"),
                                    odom=("wheel_noise", "gyro_noise", "delay")).items():
                scale = self.np_random.uniform(lo, hi)
                for key in keys:
                    cfg[kind][key] *= scale
            cfg["red"]["bias"] = self.np_random.uniform(.95, 1.05, 4)
            cfg["red"]["delay_steps"] = int(self.np_random.integers(0, 3))
        self.model.geom_friction[self.mask == 2, 0] = cfg["red"]["friction"]
        self.model.geom_friction[self.mask == 4, 0] = cfg["blue"]["friction"]
        self.red = Drive(cfg["red"], self.signs)
        self.blue = Drive(cfg["blue"], np.ones(4))
        self.lidar, self.camera = Lidar(cfg["lidar"]), Camera(cfg["camera"], self.marker)
        self.odom = Odometry(cfg["odom"], cfg["red"]["radius"], self.signs)
        self.fusion = Fusion(cfg["fusion"])
        self.period = {k: round(1/(cfg[k]["hz"]*self.dt)) for k in ("lidar", "camera", "odom")}
        self.pending = {k: deque() for k in self.period}
        self.sensor_counts = dict.fromkeys(self.period, 0)
        self.scan = self.detection = None
        self.pose = np.zeros(3)
        self.measured = np.zeros(2)

    def map(self):
        count = self.cfg["levels"][str(self.level)]
        geometry = []
        self.model.geom_group[self.obstacles] = 5
        for index, geom in enumerate(self.obstacles):
            if index >= count:
                self.data.mocap_pos[self.obstacle_slots[index]] = [0, 0, -2]
                self.model.geom_contype[geom] = self.model.geom_conaffinity[geom] = 0
                continue
            self.model.geom_group[geom] = 3
            self.model.geom_contype[geom] = self.mask[geom]
            self.model.geom_conaffinity[geom] = self.affinity[geom]
            size = self.model.geom_size[geom]
            height = float(size[2])
            cells = [(-1.18, -1.12), (0, -1.03), (1.15, -1.08),
                     (-1.13, 1.08), (0, .84), (1.15, 1.08)]
            point = np.asarray(cells[index]) + self.np_random.uniform(-.23, .23, 2)
            if self.level == 4 and index in (1, 4):
                point = np.array([-.49 if index == 1 else .49, 0.])
                point += self.np_random.uniform(-.045, .045, 2)
            self.data.mocap_pos[self.obstacle_slots[index]] = [*point, height]
            geometry.append((point, float(size[0]), float(size[1])))
        validate_active_placements(self.model, self.data, self.obstacles, self.obstacle_slots)
        return geometry

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.configure()
        self.tick = 0
        self.hold = 0.
        self.stuck = self.no_translation = 0.
        mujoco.mj_resetData(self.model, self.data)
        geometry = self.map()
        half = self.cfg["arena_half"]
        self.evader = Evader(self.np_random, self.cfg["blue"], half, geometry)
        for _ in range(200):
            p = self.np_random.uniform(-half+.35, half-.35, (2, 2))
            distance = np.linalg.norm(p[1]-p[0])
            if .82 < distance < (2.9 if self.level == 1 else 3.6) and min(self.evader.clearances(p)) > .27:
                break
        else:
            raise RuntimeError("No legal initial poses")
        bearing = np.arctan2(*(p[1]-p[0])[::-1])
        yaw = bearing+self.np_random.uniform(-.42, .42) if self.level == 1 else self.np_random.uniform(-np.pi, np.pi)
        for index, point, heading in [(self.red_q, p[0], yaw),
                                      (self.blue_q, p[1], self.np_random.uniform(-np.pi, np.pi))]:
            self.data.qpos[index:index+2] = point
            self.data.qpos[index+3:index+7] = [np.cos(heading/2), 0, 0, np.sin(heading/2)]
        mujoco.mj_forward(self.model, self.data)
        self.sample()
        return self.observe(), {}

    @staticmethod
    def yaw(matrix):
        return np.arctan2(matrix[3], matrix[0])

    def sample(self):
        d, m = self.data, self.model
        time = self.tick * self.dt
        for name in self.period:
            if self.tick % self.period[name] != 0:
                continue
            if name == "odom":
                sample = self.odom.sample(time, d.qpos[self.joints], d.qvel[self.red_v+5], self.np_random)
            else:
                base = d.xpos[self.red_body]
                yaw = self.yaw(d.xmat[self.red_body])
                if name == "lidar":
                    sample = self.lidar.capture(m, d, d.site_xpos[self.lidar_site], base, yaw,
                                                self.odom.pose, self.np_random)
                else:
                    sample = self.camera.capture(m, d, self.optics, base, yaw, self.odom.pose, self.np_random)
            self.pending[name].append((time+self.cfg[name]["delay"], sample))
            self.sensor_counts[name] += 1
        changed = False
        for name, queue in self.pending.items():
            while queue and queue[0][0] <= time+1e-9:
                _, sample = queue.popleft()
                if name == "odom":
                    self.pose, self.measured = sample
                elif name == "lidar":
                    self.scan = sample
                    changed = True
                else:
                    self.detection = sample
                    changed = True
        if changed:
            self.fusion.associate(self.detection, self.scan)

    def observe(self):
        target = self.fusion.observation(self.data.time, self.pose, self.measured)
        return observation(self.scan, target, self.measured, self.red.last)

    def contacts(self):
        if not self.data.ncon:
            return False, False, False, 0.
        contacts = self.data.contact
        pair = contacts.geom
        rows = (pair != self.floor).all(axis=1) & (contacts.dist <= 0)
        flags = self.mask[pair[rows]].sum(axis=1)
        obstacle = pair[rows]
        poles = np.isin(obstacle, self.obstacles[1::2]).any(axis=1)
        depth = float(np.max(-contacts.dist[rows][poles], initial=0.))
        return bool(np.any(flags == 3)), bool(np.any(flags == 5)), bool(np.any(flags == 6)), depth

    def step(self, action):
        start = perf_counter() if self.profile else 0.
        if not np.all(np.isfinite(action)):
            raise ValueError("Action must be finite")
        d, cfg = self.data, self.cfg
        initial = d.qpos[self.red_q:self.red_q+2].copy()
        blue_initial = d.qpos[self.blue_q:self.blue_q+2].copy()
        previous = self.red.last.copy()
        raw = twist(action, cfg["red"])
        safety_start = perf_counter() if self.profile else 0.
        safe, intervention = limit_motion(raw, sectors(self.scan), self.measured[0], self.shield)
        safety_time = perf_counter()-safety_start if self.profile else 0.
        self.red.command(safe)
        self.blue.command(self.evader.command(d.time, blue_initial, self.yaw(d.xmat[self.blue_body])))
        red_hit = blue_hit = contact = False
        penetration = sensor_time = physics_time = 0.
        for _ in range(self.substeps):
            sub_start = perf_counter() if self.profile else 0.
            d.ctrl[self.red_act] = self.red.step(self.dt)
            d.ctrl[self.blue_act] = self.blue.step(self.dt)
            mujoco.mj_step(self.model, d)
            self.tick += 1
            hit_r, hit_b, hit_c, depth = self.contacts()
            red_hit |= hit_r
            blue_hit |= hit_b
            contact |= hit_c
            penetration = max(depth, penetration)
            if self.profile:
                physics_time += perf_counter()-sub_start
                sub_start = perf_counter()
            self.sample()
            if self.profile:
                sensor_time += perf_counter()-sub_start

        red = d.qpos[self.red_q:self.red_q+2]
        blue = d.qpos[self.blue_q:self.blue_q+2]
        distance = np.linalg.norm(blue-red)
        dt = cfg["control_dt"]
        closing = (np.linalg.norm(blue_initial-initial)-distance)/dt
        blue_speed = np.linalg.norm(blue-blue_initial)/dt
        path = np.linalg.norm(red-initial)
        blue_dof = self.model.joint("blue_root").dofadr.item()
        blue_turning = abs(d.qvel[blue_dof+5]) > .25
        self.no_translation = self.no_translation+dt if blue_speed < .035 else 0.
        self.stuck = self.stuck+dt if blue_speed < .035 and not blue_turning else 0.
        blue_stuck = self.stuck >= 2.2 or self.no_translation >= 5.0
        blue_out = bool(np.max(abs(blue)) > cfg["arena_half"])
        red_out = bool(np.max(abs(red)) > cfg["arena_half"])
        tipped = bool(min(d.xmat[self.red_body, 8], d.xmat[self.blue_body, 8]) < .55)
        invalid = not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel))
        progress = np.linalg.norm(blue-initial)-distance
        close = .20 <= distance <= cfg["capture_center_m"] and closing <= cfg["capture_max_closing_mps"]
        close &= progress/dt > .035
        self.hold = self.hold+dt if close else 0.
        cause = ("invalid" if invalid or tipped else "red_out" if red_out else
                 "target_contact" if contact else "red_collision" if red_hit else
                 "blue_out" if blue_out else "blue_collision" if blue_hit else
                 "blue_stuck" if blue_stuck else
                 "capture" if not self.follow and self.hold+1e-9 >= cfg["capture_hold_s"] else "")
        truncated = not cause and self.tick*self.dt >= cfg["episode_seconds"]-1e-9
        smoothness = np.linalg.norm((self.red.last-previous)/[cfg["red"]["v_max"], cfg["red"]["omega_max"]])
        weights = cfg["reward"]
        components = dict(progress=weights["progress"] * progress,
                          capture=weights["capture"] * (cause == "capture"),
                          collision=-weights["collision"] * (cause == "red_collision"),
                          target_contact=-weights["target_contact"] * (cause == "target_contact"),
                          illegal=-weights["illegal"] * (cause in ("red_out", "invalid")),
                          time=-weights["time"], smooth=-weights["smooth"] * smoothness)
        obs = self.observe()
        rel = rotation(self.yaw(d.xmat[self.red_body])).T @ (blue-red)
        info = dict(outcome=cause or ("timeout" if truncated else ""), distance=float(distance),
                    path=float(path), blue_speed=float(blue_speed), pole_depth=penetration,
                    red_out=red_out, blue_out=blue_out, rollover=tipped, red_contact=red_hit,
                    blue_contact=blue_hit, blue_stuck=blue_stuck, target_contact=contact,
                    smoothness=float(smoothness), follow=bool(close and not cause),
                    follow_error=abs(float(distance)-.30),
                    vision=self.detection is not None, fusion=bool(obs[28]),
                    estimate_error=float(np.linalg.norm(obs[24:26]-rel)) if obs[28] else None,
                    intervention=intervention, distortion=float(np.linalg.norm(raw-safe)),
                    reward_terms=components, physics_ms=physics_time*1000, sensor_ms=sensor_time*1000,
                    safety_ms=safety_time*1000,
                    step_ms=(perf_counter()-start)*1000 if self.profile else 0.)
        return obs, float(sum(components.values())), bool(cause), bool(truncated), info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 0]
        camera.distance, camera.elevation, camera.azimuth = 6.1, -80, 90
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
