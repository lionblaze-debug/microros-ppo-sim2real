"""Side-by-side association on exactly the same replayed sensor streams."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import sys

import numpy as np

from algorithm_v12.diagnose import OUT as V12, Probe, freeze, relat, save
from algorithm_v14.env import OUT
from algorithm_v14.fusion import Association
from hardware_v11.fusion import deskew
from scripts.train_hardware_v11 import DEV


class Replay(Probe):
    record_ray_ids=True

    def configure(self):
        super().configure()
        self.shadow=Association(self.hw["fusion"],self.chain,self.poses,self.gimbal,self.rotating,self.radar_origin)
        legacy=self.fusion.update
        self.fusion.chosen_indices=()

        def update(camera,scans,now):
            self._legacy_with_provenance(legacy,camera,scans,now)
            self.shadow.update(camera,scans,now)
        self.fusion.update=update

    def _legacy_with_provenance(self,legacy,camera,scans,now):
        # Read-only tracing of the old implementation. The actual candidate selection is untouched.
        selected={}
        previous=sys.gettrace()
        pair=self.fusion.pair
        def lines(frame,event,arg):
            loc=frame.f_locals
            candidates=loc.get("candidates")
            indices=loc.get("indices")
            if candidates and indices is not None and event=="line" and "score" in loc:
                selected.setdefault(id(candidates[-1]),tuple(int(i) for i in indices))
            if event=="return" and self.fusion.pair!=pair:
                self.fusion.chosen_indices=selected.get(id(candidates[0]),()) if self.fusion.valid and candidates else ()
            return lines
        def trace(frame,event,arg):
            return lines if frame.f_code is legacy.__func__.__code__ else None
        try:
            sys.settrace(trace)
            legacy(camera,scans,now)
        finally:
            sys.settrace(previous)


def assess(env,fusion):
    rel, _=relat(env)
    target=fusion.observation(env.tick*env.dt,env.pose,env.measured)
    valid=bool(target[4])
    err=float(np.linalg.norm(target[:2]-rel)) if valid else None
    distance_error=abs(float(np.linalg.norm(target[:2])-np.linalg.norm(rel))) if valid else None
    data=dict(valid=valid,error=err,distance_error=distance_error,reason=fusion.reason,pair=fusion.pair,
              confidence=getattr(fusion,"confidence",None))
    pair=fusion.pair
    if pair is not None:
        scan=next((p for p in env.clock.history.get("scan",()) if p.sequence_id==pair[1]),None)
        cam=next((p for p in env.clock.history.get("camera",()) if p.sequence_id==pair[0]),None)
        if scan is not None and cam is not None and scan.valid:
            frame=scan.data
            ids=np.rint(frame.timestamps*env.hw["lidar"]["point_hz"]).astype(int)
            known=all(i in env.radar_hits for i in ids)
            if known:
                hits=np.array([env.radar_hits[i] for i in ids])
                blue=hits&np.isfinite(frame.ranges)
                _,pose=deskew(frame,env.rotating,env.radar_origin,env.poses)
                timely=abs(frame.timestamps-cam.sample_timestamp)<=env.hw["fusion"]["max_point_skew_s"]+1e-10
                data.update(blue_geometry=bool(hits.any()),blue_finite=bool(blue.any()),
                            blue_timely=bool((blue&pose&timely).any()),blue_timely_points=int((blue&pose&timely).sum()))
                if valid and hasattr(fusion,"chosen_indices") and fusion.chosen_indices:
                    data["chosen_cluster_blue_majority"]=float(np.mean(blue[list(fusion.chosen_indices)]))>.5
    return data


def replay(seed):
    file=V12/"traces/baseline"/f"{seed}.jsonl.gz"
    env=Replay()
    rows=[]
    try:
        env.reset(seed=seed)
        with gzip.open(file,"rt",encoding="utf-8") as traces:
            for line in traces:
                original=json.loads(line)
                _,_,done,truncated,info=env.step(np.asarray(original["action"]))
                rows.append(dict(t=env.tick*env.dt,legacy=assess(env,env.fusion),
                                 proposed=assess(env,env.shadow)))
                if done or truncated:
                    assert info["outcome"]==original["outcome"],(seed,info["outcome"],original["outcome"])
                    break
    finally:
        env.close()
    return dict(seed=seed,rows=rows)


def summary(episodes,arm):
    data=[r[arm] for e in episodes for r in e["rows"]]
    valid=[r for r in data if r["valid"]]
    eligible=[r for r in data if r.get("blue_timely")]
    false=sum("blue_finite" in r and not r["blue_finite"] for r in valid)
    return dict(steps=len(data),valid=len(valid),valid_rate=len(valid)/len(data),
        no_blue_in_accepted_sweep=false,no_blue_in_accepted_sweep_fraction=false/max(1,len(valid)),
        errors_gt_0p30m=sum(r["error"]>.30 for r in valid),
        correct_within_0p30m=sum(r["error"]<=.30 for r in valid),
        valid_timely_blue=len(eligible),rejected_timely_blue=sum(not r["valid"] for r in eligible),
        rejection_rate=sum(not r["valid"] for r in eligible)/max(1,len(eligible)),
        mean_distance_error_m=float(np.mean([r["distance_error"] for r in valid])) if valid else None,
        median_distance_error_m=float(np.median([r["distance_error"] for r in valid])) if valid else None,
        selected_blue_majority=sum(r.get("chosen_cluster_blue_majority",False) for r in valid),
        selected_cluster_truth_available=sum("chosen_cluster_blue_majority" in r for r in valid),
        rejection_reasons=dict(Counter(r["reason"] for r in eligible if not r["valid"])))


def main():
    locked=freeze()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(replay,DEV))
    result={arm:summary(rows,arm) for arm in ("legacy","proposed")}
    save(OUT/"fusion_replay.json",dict(comparison=result,episodes=rows,hardware_lock_sha256=locked,
        paired_same_sensor_trajectory=True,truth_only_offline=True))
    print(result,flush=True)


if __name__=="__main__":
    main()
