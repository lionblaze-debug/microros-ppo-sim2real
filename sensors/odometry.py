import numpy as np

from sensors.lidar import direction


class Odometry:
    def __init__(self, cfg, radius, signs):
        self.cfg, self.radius, self.signs = cfg, radius, np.asarray(signs)
        self.pose = np.zeros(3)
        self.twist = np.zeros(2)
        self.time = 0.
        self.wheel_speed = np.zeros(4)
        self.encoder_counts = np.zeros(4, dtype=np.int64)

    def sample(self, time, wheel_angles, gyro, rng):
        counts = np.rint(wheel_angles * self.signs * (1040/(2*np.pi))).astype(np.int64)
        dt = time-self.time
        if dt > 0:
            self.wheel_speed = (counts-self.encoder_counts) * (2*np.pi/1040/dt)
            self.wheel_speed += rng.normal(0, self.cfg["wheel_noise"], 4)
            v = self.radius * self.wheel_speed.mean()
            omega = gyro + rng.normal(0, self.cfg["gyro_noise"])
            self.pose[:2] += dt*v*direction(self.pose[2]+.5*dt*omega)
            self.pose[2] += dt*omega
            self.twist = np.array([v, omega])
        self.encoder_counts = counts
        self.time = time
        return self.pose.copy(), self.twist.copy()
