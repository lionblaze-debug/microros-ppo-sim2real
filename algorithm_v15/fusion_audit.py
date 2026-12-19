"""Resolve residual matched-scan errors to actual offline LiDAR return classes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import mujoco
import numpy as np
import torch

from algorithm_v12.diagnose import OUT as V12, Probe, freeze, save
from algorithm_v12.viewer import load_bundle
from algorithm_v14.association_audit import Replay, assess
from algorithm_v14.env import FusionMixin,OUT as V14
from algorithm_v15.env import OUT, DEV
from hardware_v11.radar import RAY_GEOMS


class ReturnIDs:
    record_ray_ids=True

    def configure(self):
        super().configure()
        self.return_ids={}
        self.return_order=[]
        self.recording=False
        base=self.rotating.batch

        def batch(*args):
            self.recording=True
            try:
                return base(*args)
            finally:
                self.recording=False
        self.rotating.batch=batch

    def ray(self,origin,directions,group):
        ids,distances=super().ray(origin,directions,group)
        if self.recording and np.array_equal(group,RAY_GEOMS):
            stop=self.rotating.point_count
            for i,g in enumerate(ids,start=stop-len(ids)):
                self.return_ids[i]=int(g)
            self.return_order.extend(range(stop-len(ids),stop))
            if len(self.return_order)>3600:
                for i in self.return_order[:900]:
                    self.return_ids.pop(i,None)
                del self.return_order[:900]
        return ids,distances


class OldTrace(ReturnIDs,Replay):
    pass


class NewTrace(ReturnIDs,FusionMixin,Probe):
    def sample(self):
        if self.tick==0:
            self.red.last_count=self.red.counts()
        return super().sample()


def source(env,f):
    row=assess(env,f)
    if not row["valid"] or row["pair"] is None:
        return row
    camera_id,scan_id=row["pair"]
    scan=next((p for p in env.clock.history.get("scan",[]) if p.sequence_id==scan_id),None)
    cam=next((p for p in env.clock.history.get("camera",[]) if p.sequence_id==camera_id),None)
    if scan is None or cam is None or not f.chosen_indices:
        return row
    frame=scan.data
    indices=np.asarray(f.chosen_indices)
    point_indices=np.rint(frame.timestamps[indices]*env.hw["lidar"]["point_hz"]).astype(int)
    ids=[env.return_ids.get(int(i),-1) for i in point_indices]
    names=[]
    for gid in ids:
        if gid<0:
            names.append("unknown")
        elif env.mask[gid]==4:
            names.append("blue")
        else:
            name=mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,gid) or "unnamed"
            names.append("wall" if name.startswith("wall") else "obstacle" if name.startswith("obstacle") else name)
    row.update(returns=dict(Counter(names)),estimated_range=float(np.linalg.norm(f.position-env.pose[:2])),
              camera_age_s=env.tick*env.dt-cam.sample_timestamp,
              pair_skew_s=float(f.skew),camera_height_normalized=float(cam.data.height),
              range_prior_m=.070/max(cam.data.height,.008))
    return row


def old(seed):
    env=OldTrace()
    rows=[]
    try:
        env.reset(seed=seed)
        with gzip.open(V12/"traces/baseline"/f"{seed}.jsonl.gz","rt",encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                _,_,done,trunc,info=env.step(np.asarray(r["action"]))
                diagnostic=source(env,env.shadow)
                if diagnostic["valid"] and diagnostic.get("blue_finite") is False:
                    rows.append(dict(seed=seed,t=env.tick*env.dt,**diagnostic))
                if done or trunc:
                    break
    finally:
        env.close()
    return rows


def new(seed):
    torch.set_num_threads(1)
    global model,norm
    if "model" not in globals():
        model,norm=load_bundle(V14/"runs/C_784101/step_0049152")
    env=NewTrace(level=4)
    examples=[]
    totals=Counter()
    try:
        obs,_=env.reset(seed=seed)
        while True:
            a,_=model.predict(norm.normalize_obs(obs),deterministic=True)
            obs,_,done,trunc,info=env.step(a)
            d=source(env,env.fusion)
            totals["steps"]+=1
            totals["valid"]+=d["valid"]
            totals["camera"]+=bool(obs[36])
            totals["timely_rejected"]+=bool(d.get("blue_timely") and not d["valid"])
            if d["valid"] and d.get("blue_finite") is False:
                totals["accepted_no_blue_return"]+=1
                examples.append(dict(t=env.tick*env.dt,**d))
            if done or trunc:
                break
        return dict(seed=seed,outcome=info["outcome"],counts=dict(totals),errors=examples)
    finally:
        env.close()


def main():
    lock=freeze()
    from scripts.train_hardware_v11 import DEV as LEGACY_DEV
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases=[r for rows in pool.map(old,LEGACY_DEV) for r in rows]
        novel=list(pool.map(new,DEV))
    assert len(cases)==60,len(cases)
    classes=Counter()
    for r in cases:
        classes.update(r["returns"])
    pairs=len({(r["seed"],*r["pair"]) for r in cases})
    total=Counter()
    for e in novel:
        total.update(e["counts"])
    save(OUT/"fusion_audit.json",dict(hardware_lock_sha256=lock,previous_trace_error_steps=len(cases),
        previous_trace_unique_pairs=pairs,selected_point_counts=dict(classes),old_cases=cases,
        new_frozen_policy_development=novel,new_counts=dict(total),truth_only_offline=True,holdout_used=False))
    print(len(cases),pairs,dict(classes),dict(total),flush=True)


if __name__=="__main__":
    main()
