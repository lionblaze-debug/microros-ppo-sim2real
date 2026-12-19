from collections import deque

import numpy as np

from deployment.action_adapter import saturate


class Drive:
    def __init__(self, config, signs):
        self.config = config
        self.signs = np.asarray(signs)
        self.reset()

    def reset(self):
        self.queue = deque(np.zeros(2) for _ in range(self.config["delay_steps"]))
        self.last = np.zeros(2)
        self.target = np.zeros(4)
        self.motor = np.zeros(4)

    def command(self, requested):
        self.queue.append(saturate(requested, self.config))
        self.last = self.queue.popleft()
        v, omega = self.last
        differential = self.config["half_track"] * omega
        self.target = np.repeat([v-differential, v+differential], 2) / self.config["radius"]

    def step(self, dt):
        error = self.target - self.motor
        limit = np.where(self.motor * error < 0, self.config["brake"], self.config["accel"])
        change = error * -np.expm1(-dt / self.config["tau"])
        self.motor += np.clip(change, -limit*dt, limit*dt)
        wheel_max = self.config["wheel_max"]
        return self.signs * np.clip(self.motor * self.config["bias"], -wheel_max, wheel_max)
