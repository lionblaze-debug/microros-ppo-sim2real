from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np


class Periodic:
    def __init__(self, hz):
        if hz <= 0:
            raise ValueError("Frequency must be positive")
        self.hz, self.index = hz, 0

    def due(self, now):
        last = int(np.floor(now*self.hz + 1e-8))
        if last < self.index:
            return range(0)
        result = range(self.index,last+1)
        self.index = last+1
        return result


@dataclass(frozen=True)
class Packet:
    sample_timestamp: float
    arrival_timestamp: float
    processed_timestamp: float
    sequence_id: int
    frame_id: str
    valid: bool
    data: object

    def age(self, now):
        return now-self.sample_timestamp


class Scheduler:
    def __init__(self, rng):
        self.rng = rng
        self.pending = []
        self.latest = {}
        self.history = {}
        self.sequence = 0
        self.last_time = -1.
        self.late = 0

    def enqueue(self, channel, stamp, acquired, data, config, frame, valid=True):
        jitter = config.get("jitter_s",0.)
        transport = max(0.,config.get("transport_s",0.) + (self.rng.uniform(-jitter,jitter) if jitter else 0.))
        valid = bool(valid and self.rng.random() >= config.get("drop",0.))
        arrival = acquired + transport
        ready = arrival+config.get("process_s",0.)
        if acquired+1e-9 < stamp or ready < arrival or acquired+1e-9 < self.last_time:
            raise ValueError("Noncausal packet")
        packet = Packet(stamp,arrival,ready,self.sequence,frame,valid,data if valid else None)
        heappush(self.pending,(ready,self.sequence,channel,packet))
        self.sequence += 1
        return packet

    def advance(self, now):
        if now+1e-10 < self.last_time:
            raise ValueError("Time reversed")
        self.last_time = now
        while self.pending and self.pending[0][0] <= now+1e-10:
            _,_,channel,packet = heappop(self.pending)
            previous = self.latest.get(channel)
            if previous is not None and packet.sample_timestamp <= previous.sample_timestamp+1e-10:
                self.late += 1
                continue
            self.latest[channel] = packet
            self.history.setdefault(channel,deque(maxlen=96)).append(packet)

    def current(self, channel, max_age):
        item = self.latest.get(channel)
        if item is None or not item.valid or item.age(self.last_time)>max_age+1e-10:
            return None
        return item


class PoseHistory:
    def __init__(self, scheduler, max_prediction):
        self.scheduler, self.max_prediction = scheduler,max_prediction

    def at(self, stamps):
        times = np.atleast_1d(stamps)
        history = [p for p in self.scheduler.history.get("odom",()) if p.valid]
        if not history:
            return np.zeros((len(times),3)), np.zeros(len(times),dtype=bool)
        x = np.array([p.sample_timestamp for p in history])
        y = np.array([p.data for p in history])
        good = ((times >= x[0]-1e-9) & (times <= x[-1]+self.max_prediction)
                & (times <= self.scheduler.last_time+1e-9))
        pose = np.column_stack([np.interp(times,x,y[:,col]) for col in range(3)])
        dt = np.maximum(times-x[-1],0.)
        v, omega = y[-1,3:]
        imu = self.scheduler.current("imu",.1)
        if imu is not None and imu.sample_timestamp>=x[-1]:
            omega = imu.data[2]
        middle = pose[:,2]+.5*dt*omega
        pose[:,:2] += (v*dt)[:,None]*np.column_stack([np.cos(middle),np.sin(middle)])
        pose[:,2] += omega*dt
        return pose,good
