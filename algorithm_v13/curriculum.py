"""Measure what each subprocess actually resets into."""
from contextlib import closing

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from algorithm_v12.diagnose import freeze, save
from algorithm_v13.calibrate import OUT
from algorithm_v13.experiment import SafetyEnv
from envs.config import load_config
from envs.evader import wrap

COUNT={1:0,2:0,3:2,4:6}
CELLS=np.array([[-1.18,-1.12],[0,-1.03],[1.15,-1.08],[-1.13,1.08],[0,.84],[1.15,1.08]])


class CourseAuditEnv(SafetyEnv):
    def reset(self, *, seed=None, options=None):
        result=super().reset(seed=seed,options=options)
        red=self.data.qpos[self.red_q:self.red_q+2].copy()
        blue=self.data.qpos[self.blue_q:self.blue_q+2].copy()
        active=np.flatnonzero(self.model.geom_contype[self.obstacles])
        self.spawn_record=dict(level=self.level,count=len(active),seed=seed,red=red.tolist(),blue=blue.tolist(),
            closest_spawn_clearance=float(min(self.evader.clearances(np.array([red,blue])))),
            spawn_distance=float(np.linalg.norm(blue-red)),
            relative_heading=float(wrap(self.yaw(self.data.xmat[self.red_body])-np.arctan2(*(blue-red)[::-1]))),
            layout=self.data.mocap_pos[self.obstacle_slots[active]].tolist(),
            live_evader_config=dict(self.evader.config))
        return result

    def audited_spawn(self):
        return self.spawn_record


def verify(level,records):
    reference=load_config()
    for state in records:
        assert state["level"]==level and state["count"]==COUNT[level]
        assert state["live_evader_config"]==reference["blue"]
        assert .82<state["spawn_distance"]<(2.9 if level==1 else 3.6)
        assert state["closest_spawn_clearance"]>.27
        assert max(abs(x) for x in state["red"]+state["blue"])<=reference["arena_half"]-.35
        if level==1:
            assert abs(state["relative_heading"])<=.42001
        for index,position in enumerate(state["layout"]):
            special=level==4 and index in (1,4)
            center=[-.49 if index==1 else .49,0.] if special else CELLS[index]
            assert np.all(abs(np.asarray(position[:2])-center)<=(.045 if special else .23)+1e-9)
    return records


def main():
    reports=[]
    with closing(SubprocVecEnv([lambda:Monitor(CourseAuditEnv(enabled=False,level=1)) for _ in range(4)],
                              start_method="spawn")) as env:
        for level in COUNT:
            assert env.env_method("set_course_level",level)==[level]*4
            for repeat in range(4):
                env.seed(782000+level*100+repeat*4)
                env.reset()
                records=verify(level,env.env_method("audited_spawn"))
                _,_,_,info=env.step(np.zeros((4,2),dtype=np.float32))
                assert all(i["curriculum_level"]==level for i in info)
                reports.append(dict(level=level,worker_samples=records,verification_steps_per_worker=1,
                                    training_steps=0))
    save(OUT/"curriculum_regression.json",dict(status="PASS",hardware_lock_sha256=freeze(),stages=reports))
    print(f"Verified {len(reports)*4} live worker resets",flush=True)


if __name__=="__main__":
    main()
