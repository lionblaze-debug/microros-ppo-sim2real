from collections import deque

import numpy as np

from envs.drive import Drive


class EncoderMotor(Drive):
    """100 Hz incremental PID in encoder counts per interval, with PWM plant."""
    def __init__(self,drive,signs,data,joints,velocity_ids,config):
        self.data,self.joints,self.velocity_ids,self.hw = data,joints,velocity_ids,config
        super().__init__(drive,signs)
        self.last_count = self.counts()
        self.pulses = np.zeros(4)
        self.wheel_mps = np.zeros(4)
        self.requested_rad_s = np.zeros(4)
        self.errors = np.zeros((2,4))
        self.pid = np.zeros(4)
        self.pwm = np.zeros(4)
        self.torque = np.zeros(4)
        self.prev_time = 0.
        self.update_count = 0

    def counts(self):
        return np.rint(self.data.qpos[self.joints]*self.signs*self.hw["counts_per_rev"]/(2*np.pi)).astype(int)

    def update(self,now):
        h = self.hw
        elapsed = now-self.prev_time
        if elapsed+1e-10 >= 1/h["hz"]:
            count = self.counts()
            self.pulses = count-self.last_count
            self.wheel_mps = self.pulses*h["circumference_m"]/h["counts_per_rev"]/elapsed
            error = self.requested_rad_s*elapsed*h["counts_per_rev"]/(2*np.pi)-self.pulses
            old, older = self.errors
            delta = h["kp"]*(error-old)+h["ki"]*error+h["kd"]*(error-2*old+older)
            limit = h["pwm_ticks"]-h["dead_ticks"]
            self.pid = np.clip(self.pid+delta,-limit,limit)
            integer = np.trunc(self.pid)
            self.pwm = np.sign(integer)*(abs(integer)+h["dead_ticks"])
            self.last_count = count
            self.errors = np.stack((error,old))
            self.prev_time = now
            self.update_count += 1

    def step(self,dt):
        h = self.hw
        self.requested_rad_s = super().step(dt)*self.signs
        omega = self.data.qvel[self.velocity_ids]*self.signs
        effective = np.sign(self.pwm)*np.maximum(abs(self.pwm)-h["dead_ticks"],0.)/(h["pwm_ticks"]-h["dead_ticks"])
        demand = h["torque_limit_nm"]*effective - h["back_emf_nm_per_rad_s"]*omega*(self.pwm!=0)
        self.torque += (demand-self.torque)*-np.expm1(-dt/h["tau_s"])
        torque = self.torque-h["inertia_viscous_nm_per_rad_s"]*omega
        return np.clip(torque,-h["torque_limit_nm"],h["torque_limit_nm"])*self.signs


def slew(current,target,dt,tau,max_speed):
    return current+np.clip((target-current)*-np.expm1(-dt/tau),-dt*max_speed,dt*max_speed)


class Gimbal:
    def __init__(self,cfg,mode):
        self.cfg,self.mode = cfg,mode
        self.zero = np.asarray(cfg["zero_cmd_deg"])
        self.limits = np.asarray(cfg["command_limits_deg"])
        self.travel = np.asarray(cfg["sim_travel_deg"])
        self.sign = np.asarray(cfg["cmd_to_joint_sign"])
        self.pending = deque()
        self.manual_cmd = self.zero.copy()
        self.request = self.zero.copy()
        self.applied = np.zeros(2)
        self.setpoint = np.zeros(2)
        self.estimated = np.zeros(2)
        self.backlash_center = np.zeros(2)
        self.previous = None
        self.last_detection = None
        self.history = deque(maxlen=350)

    def update(self,now,packet):
        cfg = self.cfg
        if self.mode=="manual":
            self.request = self.manual_cmd.copy()
        elif self.mode=="track":
            if packet is not None and packet.sequence_id != self.last_detection:
                detection = packet.data
                deviation = np.array([detection.horizontal,detection.vertical])
                derivative = np.zeros(2)
                if self.previous is not None:
                    dt = packet.sample_timestamp-self.previous[0]
                    if 0.<dt<.25:
                        derivative = (deviation-self.previous[1])/dt
                captured = self.at(packet.sample_timestamp)
                if captured is not None:
                    anchor = np.degrees(captured)
                    correction = (cfg["kp_deg_per_normalized_pixel"]*deviation
                                  + cfg["kd_deg_per_normalized_pixel_per_s"]*derivative)
                    self.request = self.zero+self.sign*(anchor+correction)
                self.previous = (packet.sample_timestamp,deviation)
                self.last_detection = packet.sequence_id
            elif packet is None and now>.35 and (self.previous is None or now-self.previous[0]>.35):
                self.request = self.zero+np.array([cfg["scan_deg"]*np.sin(2*np.pi*now/cfg["scan_period_s"]),0])
        self.request = np.clip(self.request,self.limits[:,0],self.limits[:,1])
        angles = np.clip((np.rint(self.request)-self.zero)*self.sign,self.travel[:,0],self.travel[:,1])
        self.pending.append((now+cfg["delay_s"],np.radians(angles)))

    def step(self,now,dt):
        while self.pending and self.pending[0][0]<=now+1e-10:
            self.applied = self.pending.popleft()[1]
        cfg = self.cfg
        dead = np.radians(cfg["deadband_deg"])
        backlash = np.radians(cfg["backlash_deg"])/2
        requested = np.where(abs(self.applied-self.backlash_center)>dead,self.applied,self.backlash_center)
        self.backlash_center = np.clip(self.backlash_center,requested-backlash,requested+backlash)
        speed = np.radians(cfg["speed_deg_s"])
        self.setpoint = slew(self.setpoint,self.backlash_center,dt,cfg["tau_s"],speed)
        self.estimated = slew(self.estimated,self.applied,dt,cfg["estimated_tau_s"],speed)
        self.history.append((now,self.estimated.copy()))

    def at(self,stamp):
        if not self.history:
            return np.zeros(2)
        t = np.array([x[0] for x in self.history])
        angles = np.array([x[1] for x in self.history])
        if stamp < t[0]-1e-9 or stamp > t[-1]+1e-9:
            return None
        return np.array([np.interp(stamp,t,angles[:,i]) for i in range(2)])
