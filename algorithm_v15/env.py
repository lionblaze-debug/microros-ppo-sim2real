"""Diagnostic tasks with a separate, unmodified full-task arm."""
import numpy as np

from algorithm_v14.env import ExperimentEnv, OUT as V14
from deployment.action_adapter import saturate, twist
from envs.pursuit_env import PursuitEnv

OUT=V14.parent/"algorithm_v15"
TASKS={"static_empty":(0,True),"dynamic_empty":(0,False),
       "static_one":(1,True),"dynamic_one":(1,False),"dynamic_full":(6,False)}
TRAIN_SEEDS=(785001,785101)
DEV=tuple(range(786001,786013))


class DiagnosticEnv(ExperimentEnv):
    def __init__(self,task="dynamic_full",**kwargs):
        self.task=task
        self.count,self.stationary=TASKS[task]
        super().__init__(enabled=False,level=4,**kwargs)

    def map(self):
        self.cfg["levels"]["4"]=self.count
        return PursuitEnv.map(self)

    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        if self.stationary:
            self.evader.command=lambda *_:np.zeros(2)
        assert self.spawn_record["count"]==self.count
        return obs,info

    def step(self,action):
        if self.stationary:
            # A deliberately stationary diagnostic target cannot fail the evader watchdog.
            self.no_translation=self.stuck=0.
        d=self.data
        red=d.qpos[self.red_q:self.red_q+2].copy()
        blue=d.qpos[self.blue_q:self.blue_q+2].copy()
        before=red-blue
        drive=self.cfg["red"]
        clipped=twist(action,drive)
        mapped=saturate(clipped,drive)
        obs,reward,done,truncated,info=super().step(action)
        info["reward_terms"]={key:float(value) for key,value in info["reward_terms"].items()}
        red_now=d.qpos[self.red_q:self.red_q+2]
        blue_now=d.qpos[self.blue_q:self.blue_q+2]
        dt=self.cfg["control_dt"]
        own_progress=(np.linalg.norm(blue_now-red)-info["distance"])/dt
        info["diagnostic"]=dict(
            clipped_twist=clipped.tolist(),mapped_twist=mapped.tolist(),
            motor_twist=self.red.last.tolist(),
            red_speed_mps=float(np.linalg.norm(red_now-red)/dt),
            blue_speed_mps=float(np.linalg.norm(blue_now-blue)/dt),
            closing_mps=float((np.linalg.norm(before)-info["distance"])/dt),
            red_progress_mps=float(own_progress), hold_s=float(self.hold),
            fusion=bool(obs[28]),camera=bool(obs[36]), fusion_age=float(obs[29]),
            min_front_m=float(min(obs[10:14])),
            mapped_saturated=bool(not np.allclose(mapped,clipped)),
            range_window=bool(.20<=info["distance"]<=self.cfg["capture_center_m"]),
            capture_closing_ok=bool((np.linalg.norm(before)-info["distance"])/dt<=self.cfg["capture_max_closing_mps"]),
            capture_progress_ok=bool(own_progress>.035))
        return obs,reward,done,truncated,info
