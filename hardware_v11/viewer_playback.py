"""Presentation-only access to samples already produced by the hardware environment."""
from time import perf_counter, sleep

import mujoco
import numpy as np

from hardware_v11.environment import HardwareEnv


class DisplayEnv(HardwareEnv):
    on_display_sample = None

    def sample(self):
        super().sample()
        if self.tick and self.on_display_sample is not None:
            self.on_display_sample(self)


class LaserDisplay:
    def __init__(self):
        self.origin = np.zeros(3)
        self.endpoint = None
        self.phase = 0.
        self.range_m = None
        self.turn = self.total = self.count = 0
        self.current = []
        self.last = []
        self.completed = None
        self.latest_stamp = -1.

    def update(self, env):
        lidar, data = env.rotating, env.data
        t = env.tick * env.dt
        self.origin = data.site_xpos[env.lidar_site].copy()
        orientation = data.site_xmat[env.lidar_site].reshape(3, 3)

        def record(angles, ranges, cloud):
            rays = lidar.local_rays(angles) @ orientation.T
            valid = np.isfinite(ranges)
            cloud.extend(self.origin + rays[valid] * ranges[valid, None])

        completed = lidar.last_raw
        if completed is not None and completed is not self.completed:
            new = completed.timestamps > self.latest_stamp
            if new.any():
                record(completed.angles[new], completed.ranges[new], self.current)
                self.latest_stamp = float(completed.timestamps[-1])
            self.last, self.current = self.current, []
            self.completed = completed
        # The newest part contains the points in the current turn acquired at this substep.
        if not lidar.parts:
            return
        batch = lidar.parts[-1]
        new = batch[:, 0] > self.latest_stamp
        if new.any():
            record(batch[new, 2], batch[new, 3], self.current)
            self.latest_stamp = float(batch[-1, 0])
        if abs(batch[-1, 1] - t) > 1e-9:
            return
        self.phase = float(batch[-1, 2])
        measured = float(batch[-1, 3])
        self.range_m = measured if np.isfinite(measured) else None
        self.endpoint = (None if self.range_m is None else
                         self.origin + (lidar.local_rays(batch[-1:, 2]) @ orientation.T)[0] * measured)
        self.turn, self.total = lidar.seq, lidar.point_count
        self.count = round(self.latest_stamp * lidar.cfg["point_hz"]) + 1
        if lidar.last_raw is not None:
            self.count -= round(lidar.last_raw.timestamps[-1] * lidar.cfg["point_hz"]) + 1


class Playback:
    def __init__(self, viewer, display_data, speed, fps, draw_frame, overlay, trace=False):
        self.viewer, self.data = viewer, display_data
        self.speed, self.interval = speed, 1 / fps
        self.draw_frame, self.overlay = draw_frame, overlay
        self.trace = [] if trace else None
        self.frames = 0
        self.first_sync = self.last_sync = None
        self.smoothed_fps = 0.
        self.laser = LaserDisplay()
        self.origin = self.next_frame = perf_counter()
        self.drawn_tick = None
        self.episode = 0

    def begin_episode(self, env):
        self.episode += 1
        self.control_substeps = env.substeps
        self.laser = LaserDisplay()
        self.origin = self.next_frame = perf_counter()
        self.drawn_tick = None
        self.on_sample(env)

    def on_sample(self, env):
        if not self.viewer.is_running():
            return
        self.laser.update(env)
        end = self.origin + (env.tick + 1) * env.dt / self.speed
        while self.viewer.is_running():
            now = perf_counter()
            if now >= self.next_frame:
                self.publish(env)
                # Preserve a fixed wall-clock frame cadence, dropping missed deadlines.
                missed = int((now - self.next_frame) / self.interval)
                self.next_frame += (missed + 1) * self.interval
                now = perf_counter()
            until = min(end, self.next_frame) - now
            if now >= end:
                return
            if until > 0:
                sleep(until)

    def publish(self, env):
        if self.drawn_tick != env.tick:
            with self.viewer.lock():
                dest, source = self.data, env.data
                dest.time = source.time
                for name in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat"):
                    getattr(dest, name)[:] = getattr(source, name)
                mujoco.mj_forward(env.model, dest)
                self.draw_frame(self.viewer, env, self.laser)
                self.drawn_tick = env.tick
        if self.overlay is not None:
            self.viewer.set_texts(self.overlay(env, self.laser, self.smoothed_fps))
        self.viewer.sync()
        now = perf_counter()
        if self.last_sync is not None:
            current = 1 / max(now - self.last_sync, 1e-6)
            self.smoothed_fps = current if not self.smoothed_fps else .9 * self.smoothed_fps + .1 * current
        self.last_sync = now
        if self.first_sync is None:
            self.first_sync = now
        self.frames += 1
        if self.trace is not None:
            laser = self.laser
            self.trace.append((self.episode, env.tick, laser.phase, laser.count,
                               len(laser.current), len(laser.last), laser.total, laser.range_m))

    def summary(self):
        if not self.trace:
            return {}
        poses = np.asarray([x[:7] for x in self.trace])
        distinct = np.r_[True, np.any(np.diff(poses[:, :2], axis=0) != 0, axis=1)]
        samples = poses[distinct]
        progression = np.diff(np.unwrap(samples[:, 2]))[np.diff(samples[:, 0]) == 0]
        return dict(frames=self.frames, distinct_substeps=int(distinct.sum()),
                    sim_last_tick=int(poses[-1, 1]), render_sync_fps=round(
                        (self.frames - 1) / max(self.last_sync - self.first_sync, 1e-6), 2),
                    largest_phase_step_deg=float(np.degrees(np.max(abs(progression), initial=0))),
                    observed_sweep_deg=float(np.degrees(abs(progression.sum()))),
                    frames_inside_ppo_step=int(np.count_nonzero(poses[:, 1] % self.control_substeps)),
                    max_current_scan_points=int(poses[:, 3].max()),
                    max_completed_returns=int(poses[:, 5].max()),
                    frames_with_range=sum(x[-1] is not None for x in self.trace))
