import copy

import gymnasium as gym
import mujoco
import numpy as np

from deployment.observation_adapter import HIGH, LOW, observation
from envs.config import load_config
from envs.pursuit_env import PursuitEnv
from hardware_v11.clock import Periodic, PoseHistory, Scheduler
from hardware_v11.control import EncoderMotor, Gimbal
from hardware_v11.fusion import CameraChain, Fusion, deskew
from hardware_v11.model import TIMING, robot_model
from hardware_v11.radar import RotatingLidar
from hardware_v11.vision import Vision
from sensors.lidar import Scan, rotation


class HardwareEnv(PursuitEnv):
    def __init__(self,timing=None,level=4,vision="fast",gimbal="track",lidar="rotating",
                 render_mode=None,profile=False,solo=False):
        self.hw = copy.deepcopy(TIMING if timing is None else timing)
        self.vision_mode,self.gimbal_mode,self.lidar_mode,self.solo = vision,gimbal,lidar,solo
        self.vision = None
        base = load_config()
        super().__init__(base,level=level,render_mode=render_mode,profile=profile)
        self.model,self.xml = robot_model(self.hw)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.substeps = round(1/self.hw["policy_hz"]/self.dt)
        if abs(self.substeps*self.dt-base["control_dt"])>1e-12:
            raise ValueError("Hardware physics and policy clocks must evenly divide the existing action interval")
        self.red_q,self.blue_q = [self.model.joint(n).qposadr.item() for n in ("red_root","blue_root")]
        self.red_v = self.model.joint("red_root").dofadr.item()
        self.joints = [self.model.joint(n).qposadr.item() for n in ("zq","zh","yq","yh")]
        self.wheel_vel_ids = [self.model.joint(n).dofadr.item() for n in ("zq","zh","yq","yh")]
        # The extra gimbal actuators precede the blue actuator include.
        self.blue_act = [self.model.actuator(f"blue_w{i}").id for i in range(4)]
        self.servo_act = [self.model.actuator("servo_"+n).id for n in ("pan","tilt")]
        self.servo_joint = [self.model.joint(n).qposadr.item() for n in ("pan","tilt")]
        self.imu_gyro = self.model.sensor("board_gyro").adr.item()
        self.imu_accel = self.model.sensor("board_accel").adr.item()
        m = self.model
        self.chain = CameraChain(m.body("jq1_Link").pos.copy(),m.body("jq2_Link").pos.copy(),
                                 m.site("optics").pos.copy(),m.joint("pan").axis.copy(),
                                 m.joint("tilt").axis.copy())
        self.radar_origin = m.body("radar_Link").pos.copy()+m.site("lidar").pos
        self.observation_space = gym.spaces.Box(
            np.r_[LOW,[-1,-1,0,0,-np.pi,-np.pi]].astype(np.float32),
            np.r_[HIGH,[1,1,1,self.hw["fusion"]["max_camera_age_s"],np.pi,np.pi]].astype(np.float32))

    def configure(self):
        super().configure()
        self.red = EncoderMotor(self.cfg["red"],self.signs,self.data,self.joints,self.wheel_vel_ids,self.hw["motor"])
        if self.vision is not None:
            self.vision.close()
        self.vision = Vision(self.hw["camera"],self.vision_mode,self.marker)
        self.gimbal = Gimbal(self.hw["servo"],self.gimbal_mode)
        self.clock = Scheduler(self.np_random)
        self.poses = PoseHistory(self.clock,self.hw["fusion"]["pose_prediction_s"])
        self.rotating = RotatingLidar(self.hw["lidar"])
        self.fusion = Fusion(self.hw["fusion"],self.chain,self.poses,self.gimbal,self.rotating,self.radar_origin)
        self.devices = {name:Periodic(freq) for name,freq in
                        dict(camera=self.hw["camera"]["hz"],imu=self.hw["imu"]["odr_hz"],
                             imu_tx=self.hw["imu"]["publish_hz"],odom=self.hw["odom"]["publish_hz"],
                             servo=self.hw["servo"]["hz"],firmware=self.hw["motor"]["hz"],
                             fusion=self.hw["fusion"]["hz"],snapshot=self.hw["lidar"]["rotation_hz"]).items()}
        self.counts = dict.fromkeys(self.devices,0)
        self.raw_imu = np.zeros(6)
        self.imu_stamp = 0.
        self.odom_local = np.zeros(5)
        self.odom_raw_local = np.zeros(5)
        self.previous_odom_time = 0.
        self.estimator_time = 0.
        self.last_raw_sequence = None
        self.scan = self.detection = None
        self.last_visual_success = -np.inf
        self.latest_image = None

    def reset(self,*,seed=None,options=None):
        obs,info = super().reset(seed=seed,options=options)
        if self.solo:
            self.data.qpos[self.red_q:self.red_q+2] = [0,0]
            self.data.qpos[self.red_q+3:self.red_q+7] = [1,0,0,0]
            self.data.qpos[self.blue_q:self.blue_q+2] = [2.20,2.20]
            self.model.geom_group[self.mask==4] = 5
            self.model.geom_conaffinity[self.mask==4] = 1
            self.evader.command = lambda *_: np.zeros(2)
            self.configure()
            for index in self.obstacles:
                self.data.mocap_pos[self.model.body_mocapid[self.model.geom_bodyid[index]]] = [0,0,-2]
                self.model.geom_group[index] = 5
            mujoco.mj_forward(self.model,self.data)
            self.sample()
            obs = self.observe()
        return obs,info

    def step(self,action):
        if self.solo:
            self.stuck = self.no_translation = 0.
        return super().step(action)

    def sample(self):
        t = self.tick*self.dt
        h = self.hw
        d,m = self.data,self.model
        mujoco.mj_kinematics(m,d)
        due = {key:timer.due(t) for key,timer in self.devices.items()}
        for key,events in due.items():
            self.counts[key] += len(events)
        self.gimbal.step(t,0. if self.tick==0 else self.dt)
        d.ctrl[self.servo_act] = self.gimbal.setpoint
        if due["imu"]:
            imu = h["imu"]
            data = np.r_[d.sensordata[self.imu_gyro:self.imu_gyro+3],
                         d.sensordata[self.imu_accel:self.imu_accel+3]]
            data[2] += imu["gyro_bias_z"]
            data += self.np_random.normal(0,[imu["gyro_sigma"]]*3+[imu["accel_sigma"]]*3)
            limits = np.repeat([np.radians(imu["gyro_range_dps"]),imu["accel_range_g"]*9.80665],3)
            self.raw_imu = np.rint(np.clip(data/limits,-1,1)*32767)*limits/32767
            self.imu_stamp = t
        if due["imu_tx"]:
            self.clock.enqueue("imu",self.imu_stamp,t,self.raw_imu.copy(),h["imu"],"imu_frame")
        if due["firmware"]:
            self.red.update(t)
        if due["odom"]:
            left,right = self.red.wheel_mps.reshape(2,2).mean(axis=1)
            omega = (right-left)/(2*self.cfg["red"]["half_track"])
            delta = t-self.previous_odom_time
            self.previous_odom_time = t
            self.integrate(self.odom_raw_local,(left+right)/2,omega,delta)
            self.clock.enqueue("odom_raw",t,t,self.odom_raw_local.copy(),h["odom"],"odom_frame")
        if due["camera"]:
            result = self.vision.capture(m,d,self.optics,self.np_random)
            self.latest_image = self.vision.image
            self.clock.enqueue("camera",t,t,result,h["camera"],"camera_optical_frame",valid=result is not None)
        if self.lidar_mode=="rotating":
            self.rotating.batch(m,d,self.lidar_site,t,self.clock,self.np_random)
        elif due["snapshot"]:
            self.instant_scan(t)
        self.clock.advance(t)
        self.publish_estimate(t)
        if due["servo"]:
            self.gimbal.update(t,self.clock.current("camera",h["fusion"]["max_camera_age_s"]))
        if due["fusion"]:
            self.update_fusion(t)

    @staticmethod
    def integrate(state,v,omega,dt):
        heading = state[2]+.5*omega*dt
        state[:2] += v*dt*np.array([np.cos(heading),np.sin(heading)])
        state[2] += omega*dt
        state[3:] = [v,omega]

    def publish_estimate(self,t):
        packet = self.clock.current("odom_raw",.15)
        if packet is None or packet.sequence_id==self.last_raw_sequence:
            return
        sample = packet.sample_timestamp
        gyro = next((p for p in reversed(self.clock.history.get("imu",()))
                     if p.valid and 0<=sample-p.sample_timestamp<=.085),None)
        omega = gyro.data[2] if gyro is not None else packet.data[4]
        velocity = packet.data[3]
        self.integrate(self.odom_local,(velocity+self.odom_local[3])/2,
                       (omega+self.odom_local[4])/2,sample-self.estimator_time)
        self.odom_local[3:] = [velocity,omega]
        self.estimator_time,self.last_raw_sequence = sample,packet.sequence_id
        self.clock.enqueue("odom",sample,t,self.odom_local.copy(),{},"odom_frame")
        self.clock.advance(t)

    def instant_scan(self,t):
        from hardware_v11.radar import Sweep
        d = self.data
        base = d.xpos[self.red_body]
        scan = self.lidar.capture(self.model,d,d.site_xpos[self.lidar_site],base,
                                  self.yaw(d.xmat[self.red_body]),np.zeros(3),self.np_random)
        fill = np.full(len(scan.ranges),t)
        frame = Sweep(fill,fill,scan.angles,scan.ranges,np.zeros_like(scan.ranges),t)
        self.clock.enqueue("scan",t,t,frame,self.hw["lidar"],"laser_frame")

    def update_fusion(self,t):
        h = self.hw["fusion"]
        camera = self.clock.current("camera",h["max_camera_age_s"])
        self.detection = camera.data if camera is not None else None
        if camera is not None:
            self.last_visual_success = camera.sample_timestamp
        scans = [p for p in self.clock.history.get("scan",())
                 if p.valid and t-p.data.end<=h["max_scan_age_s"]]
        pose,good = self.poses.at(t)
        if good[0]:
            self.pose = pose[0]
        odom = self.clock.current("odom",.14)
        gyro = self.clock.current("imu",.14)
        self.measured = np.array([odom.data[3] if odom is not None else 0.,
                                  gyro.data[2] if gyro is not None else 0.])
        self.scan = None
        current = self.clock.latest.get("scan")
        if scans and good[0] and current is not None and current.valid:
            scan = scans[-1].data
            points,valid = deskew(scan,self.rotating,self.radar_origin,self.poses)
            xy = (points-self.pose[:2])@rotation(self.pose[2])
            angles = np.arctan2(xy[:,1],xy[:,0])
            ranges = np.where(valid,np.linalg.norm(xy,axis=1),np.inf)
            self.scan = Scan(scan.end,np.zeros(2),angles,ranges,self.pose.copy(),self.hw["lidar"]["range"][1])
        if current is not None and not current.valid:
            scans = []
        self.fusion.update(camera,scans,t)

    def observe(self):
        t = self.tick*self.dt
        config = self.hw["fusion"]
        target = self.fusion.observation(t,self.pose,self.measured)
        camera = self.clock.current("camera",config["max_camera_age_s"])
        geometry = self.fusion.camera_geometry(camera) if camera is not None else None
        ray = [0,0,0] if geometry is None else [
            np.sin(geometry[1]-self.pose[2]),np.cos(geometry[1]-self.pose[2]),1]
        age = min(t-self.last_visual_success,config["max_camera_age_s"])
        base = observation(self.scan,target,self.measured,self.red.last)
        return np.r_[base,ray,age,self.gimbal.estimated].astype(np.float32)

    def close(self):
        super().close()
        if self.vision is not None:
            self.vision.close()
