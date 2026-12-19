"""Offline geometric checks and physical witnesses; never used as a PPO controller."""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
import heapq

import mujoco
import numpy as np

from algorithm_v12.diagnose import freeze,save
from algorithm_v15.env import DiagnosticEnv,OUT
from envs.evader import wrap
from hardware_v11.verify import place

RES=.055
RADIUS=.135


class FreeMap:
    def __init__(self,env):
        half=env.cfg["arena_half"]
        self.axis=np.arange(-half,half+RES*.1,RES)
        x,y=np.meshgrid(self.axis,self.axis,indexing="ij")
        self.field=np.stack([x,y],axis=-1)
        self.clearance=half-np.max(abs(self.field),axis=-1)
        d,m=env.data,env.model
        for geom in env.obstacles:
            if not m.geom_contype[geom]:
                continue
            p=(self.field-d.geom_xpos[geom,:2])@d.geom_xmat[geom].reshape(3,3)[:2,:2]
            size=m.geom_size[geom]
            if m.geom_type[geom]==mujoco.mjtGeom.mjGEOM_BOX:
                z=abs(p)-size[:2]
                gap=np.linalg.norm(np.maximum(z,0),axis=-1)+np.minimum(np.max(z,axis=-1),0)
            else:
                gap=np.linalg.norm(p,axis=-1)-size[0]
            self.clearance=np.minimum(self.clearance,gap)
        self.free=self.clearance>=RADIUS
        self.labels=np.zeros(self.free.shape,np.int16)
        self.components=0
        width=len(self.axis)
        for i,j in np.argwhere(self.free):
            if self.labels[i,j]:
                continue
            self.components+=1
            self.labels[i,j]=self.components
            unseen=deque([(i,j)])
            while unseen:
                a,b=unseen.popleft()
                for x,y in ((a+1,b),(a-1,b),(a,b+1),(a,b-1)):
                    if 0<=x<width and 0<=y<width and self.free[x,y] and not self.labels[x,y]:
                        self.labels[x,y]=self.components
                        unseen.append((x,y))
        self.safe_points=self.field[self.free]
        self.safe_indices=np.argwhere(self.free)

    def cell(self,p):
        i=np.rint((p-self.axis[0])/RES).astype(int).clip(0,len(self.axis)-1)
        if self.free[tuple(i)]:
            return tuple(i)
        return tuple(self.safe_indices[np.argmin(np.linalg.norm(self.safe_points-p,axis=1))])

    def clear(self,a,b):
        n=max(2,int(np.ceil(np.linalg.norm(a-b)/(.5*RES))))
        cells=np.rint((np.linspace(a,b,n)-self.axis[0])/RES).astype(int)
        return bool((cells>=0).all() and (cells<len(self.axis)).all() and self.free[cells[:,0],cells[:,1]].all())

    def waypoint(self,a,b):
        if self.clear(a,b):
            return b
        start,goal=self.cell(a),self.cell(b)
        if start==goal:
            return self.field[goal]
        queue=[(0.,0.,start)]
        parent={}
        dist={start:0.}
        n=len(self.axis)
        for _ in range(n*n):
            if not queue:
                return a
            _,cost,cur=heapq.heappop(queue)
            if cost!=dist[cur]:
                continue
            if cur==goal:
                path=[cur]
                while path[-1]!=start:
                    path.append(parent[path[-1]])
                for node in path:
                    p=self.field[node]
                    if self.clear(a,p):
                        return p
                return self.field[path[-2]]
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
                i,j=cur[0]+dx,cur[1]+dy
                if not(0<=i<n and 0<=j<n and self.free[i,j] and self.free[i,cur[1]] and self.free[cur[0],j]):
                    continue
                t=(i,j)
                nd=cost+(1.414 if dx and dy else 1.)
                if nd<dist.get(t,np.inf):
                    dist[t]=nd
                    parent[t]=cur
                    h=np.hypot(i-goal[0],j-goal[1])
                    heapq.heappush(queue,(nd+h,nd,t))
        return a


def witness(job):
    task,seed=job
    env=DiagnosticEnv(task)
    try:
        env.reset(seed=seed)
        route=FreeMap(env)
        data=env.data
        blue_v=env.model.joint("blue_root").dofadr.item()
        red0=data.qpos[env.red_q:env.red_q+2].copy()
        blue0=data.qpos[env.blue_q:env.blue_q+2].copy()
        start_connected=bool(route.labels[route.cell(red0)]==route.labels[route.cell(blue0)])
        trace=[]
        for tick in range(round(env.cfg["episode_seconds"]/.05)):
            red=data.qpos[env.red_q:env.red_q+2]
            blue=data.qpos[env.blue_q:env.blue_q+2]
            rel=blue-red
            distance=np.linalg.norm(rel)
            bv=data.qvel[blue_v:blue_v+2]
            direct=route.clear(red,blue)
            if direct:
                waypoint=blue+(min(.31,max(0.,distance-.34)))*bv
            elif tick%4==0 or tick==0:
                waypoint=route.waypoint(red,blue)
            err=wrap(np.arctan2(*(waypoint-red)[::-1])-env.yaw(data.xmat[env.red_body]))
            radial=float(bv@rel/max(distance,1e-9))
            speed=.43 if not direct else float(np.clip(radial+.09+1.65*(distance-.31),.065,.46))
            speed*=max(0.,np.cos(err))**4
            omega=float(np.clip(4*err,-2.7,2.7))
            obs,reward,done,truncated,info=env.step([speed/env.cfg["red"]["v_max"],omega/env.cfg["red"]["omega_max"]])
            trace.append(dict(t=(tick+1)*.05,distance=info["distance"],action=[speed,omega],
                              outcome=info["outcome"],reward=reward,**info["diagnostic"]))
            if done or truncated:
                break
        return dict(task=task,seed=seed,initial_grid_connected=start_connected,grid_components=route.components,
                    outcome=trace[-1]["outcome"],minimum_distance=min(r["distance"] for r in trace),
                    peak_hold_s=max(r["hold_s"] for r in trace),trace=trace)
    finally:
        env.close()


def brakes():
    env=DiagnosticEnv("static_empty")
    result=[]
    try:
        for fraction in (.25,.5,.75,1.,-.5,-1.):
            place(env,red=(0,0,0),blue=(1.6,1.4,0))
            for _ in range(26):
                env.step([fraction,0.])
            initial=env.data.qpos[env.red_q:env.red_q+2].copy()
            speed=float(np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2]))
            response=None
            for k in range(1,31):
                _,_,_,_,info=env.step([0.,0.])
                actual=info["diagnostic"]["red_speed_mps"]
                if response is None and actual<.95*speed:
                    response=k*.05
                if actual<.02:
                    break
            stop=float(np.linalg.norm(env.data.qpos[env.red_q:env.red_q+2]-initial))
            result.append(dict(action=fraction,peak_speed_mps=speed,response_s=response,stop_s=k*.05,stop_m=stop))
    finally:
        env.close()
    return result


def maps():
    env=DiagnosticEnv("dynamic_full")
    cases=[]
    try:
        for seed in range(787000,787064):
            env.reset(seed=seed)
            grid=FreeMap(env)
            d=env.data
            xy=[d.qpos[q:q+2] for q in (env.red_q,env.blue_q)]
            cells=[grid.cell(p) for p in xy]
            labels=[int(grid.labels[cell]) for cell in cells]
            bins=np.bincount(grid.labels[grid.free])
            cases.append(dict(seed=seed,connected=labels[0]==labels[1],components=grid.components,
                fraction_largest_component=float(bins.max()/grid.free.sum()),
                spawn_grid_snap_m=[float(np.linalg.norm(p-grid.field[cell])) for p,cell in zip(xy,cells)],
                spawn_clearance=env.spawn_record["closest_spawn_clearance"],layout=env.spawn_record["layout"]))
    finally:
        env.close()
    return cases


def main():
    b=brakes()
    m=maps()
    jobs=[("dynamic_full",s) for s in range(787000,787024)]
    jobs.extend((task,s) for task in ("static_empty","dynamic_empty","static_one","dynamic_one")
                for s in range(787000,787004))
    with ProcessPoolExecutor(max_workers=4) as pool:
        events=list(pool.map(witness,jobs))
    outcome={k:dict(Counter(e["outcome"] for e in events if e["task"]==k)) for k,_ in jobs}
    save(OUT/"physics.json",dict(hardware_lock_sha256=freeze(),grid_m=RES,footprint_inflation_m=RADIUS,
        map_connectivity=m,braking=b,witnesses=events,outcomes=outcome,
        witness_truth_only=True,final_holdout_used=False))
    print(outcome,flush=True)


if __name__=="__main__":
    main()
