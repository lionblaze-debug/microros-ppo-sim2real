"""Audit fusion provenance and replay disputed historical outcomes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np
import torch

from algorithm_v12.diagnose import OUT as OLD, POLICY, Probe, freeze, save
from algorithm_v13.calibrate import OUT
from hardware_v11.fusion import deskew
from hardware_v11.smoke import load_policy
from scripts.train_hardware_v11 import CourseEnv, DEV, digest


class AuditProbe(Probe):
    record_ray_ids = True

    def configure(self):
        super().configure()
        self.source = None
        f = self.fusion
        update = f.update
        def record(camera,scans,now):
            pair, stamp, pos = f.pair, f.timestamp, f.position
            update(camera,scans,now)
            if f.pair!=pair:
                self.source = dict(new_pair_s=now, prior_timestamp=stamp,
                    overwritten=f.position is not pos, before_valid_timestamp_regression=f.timestamp<stamp,
                    valid_without_write=bool(f.valid and f.position is pos))
        f.update = record


def replay(job):
    seed,mode = job
    torch.set_num_threads(1 if mode!="legacy_threads" else 4)
    model,norm = load_policy(POLICY)
    env = AuditProbe() if mode=="probe" else CourseEnv(level=4)
    counts, events = Counter(), []
    try:
        obs,_ = env.reset(seed=seed)
        while True:
            normalized = norm.normalize_obs(obs)
            action,_ = model.predict(normalized, deterministic=True)
            if mode=="probe":
                other,_ = model.policy.predict(normalized,deterministic=True)
                np.testing.assert_array_equal(action,other)
            obs,_,done,truncated,info = env.step(action)
            if mode=="probe":
                f = env.fusion
                now = env.tick*env.dt
                cam = env.clock.current("camera",f.cfg["max_camera_age_s"])
                latest = env.clock.latest.get("scan")
                scans = [p for p in env.clock.history.get("scan",())
                         if p.valid and now-p.data.end<=f.cfg["max_scan_age_s"]]
                if cam is not None and scans and latest is not None and latest.valid:
                    pkt = min(scans,key=lambda p:max(p.data.timestamps[0]-cam.sample_timestamp,
                                        cam.sample_timestamp-p.data.timestamps[-1],0.))
                    if obs[28] and f.pair is not None:
                        pkt = next((p for p in scans if p.sequence_id==f.pair[1]),pkt)
                    frame = pkt.data
                    ids = np.rint(frame.timestamps*env.rotating.cfg["point_hz"]).astype(int)
                    hit = np.array([env.radar_hits.get(i,False) for i in ids])
                    finite = hit & np.isfinite(frame.ranges)
                    timely = abs(frame.timestamps-cam.sample_timestamp)<=f.cfg["max_point_skew_s"]+1e-10
                    _,pose_ok = deskew(frame,env.rotating,env.radar_origin,env.poses)
                    if obs[28] and not finite.any() and all(i in env.radar_hits for i in ids):
                        kind = "nonblue_accepted_pair" if env.source and env.source["overwritten"] else "historical_ambiguity"
                        if env.source and env.source["valid_without_write"]:
                            kind = "older_pair_marked_valid_without_write"
                        counts[kind] += 1
                        events.append(dict(t=now,type=kind,pair=f.pair,estimate_age=float(obs[29]),
                            pair_age=now-env.source["new_pair_s"], skew=f.skew,reason=f.reason))
                    elif not obs[28]:
                        label = ("no_blue_geometry_hit" if not hit.any() else
                                 "blue_hit_no_range" if not finite.any() else
                                 "outside_point_time_window" if not (finite&timely).any() else
                                 "pose_unavailable_for_blue" if not (finite&timely&pose_ok).any() else
                                 "timely_blue_return_rejected")
                        counts[label] += 1
                        if label=="timely_blue_return_rejected":
                            actual_pair = f.pair==(cam.sequence_id,pkt.sequence_id)
                            counts["timely_reject_same_attempt_id"] += actual_pair
                            events.append(dict(t=now,type=label,blue_timely_points=int((finite&timely&pose_ok).sum()),
                                               reason=f.reason,pair=f.pair, inspected_pair=[cam.sequence_id,pkt.sequence_id],
                                               matches_last_attempt=actual_pair))
                if not obs[28] and np.any(obs[24:28]) and obs[29]<.55:
                    counts["legal_history_bit_false"] += 1
                if obs[28] and env.source and env.source["valid_without_write"]:
                    counts["all_nonwriting_valid"] += 1
            if done or truncated:
                break
        return dict(seed=seed,mode=mode,outcome=info["outcome"],steps=env.tick//env.substeps,
                    normalized_action_adapter="SB3 deterministic predict",counts=dict(counts),events=events)
    finally:
        env.close()
        norm.close()


def recorded():
    p = POLICY.parent/"evaluations/dev16_step_0100352/episodes.jsonl"
    old = {r["seed"]:r["outcome"] for r in map(json.loads,p.read_text().splitlines())}
    result = []
    for seed in DEV:
        with gzip.open(OLD/"traces/baseline"/f"{seed}.jsonl.gz","rt") as handle:
            rows=list(map(json.loads,handle))
        result.append(dict(seed=seed,historical=old[seed],v12=rows[-1]["outcome"]))
    return result


def main():
    locked=freeze()
    history=recorded()
    disputed=[r["seed"] for r in history if r["historical"]!=r["v12"]]
    jobs=[(s,"probe") for s in DEV]+[(s,m) for s in disputed for m in ("plain","legacy_threads")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs=list(pool.map(replay,jobs))
    summary=Counter()
    for run in runs:
        if run["mode"]=="probe":
            summary.update(run["counts"])
    save(OUT/"perception_audit.json",dict(counts=dict(summary),runs=runs,comparisons=history,
        model_sha256=digest(POLICY/"model.zip"), vecnormalize_sha256=digest(POLICY/"vecnormalize.pkl"),
        hardware_lock_sha256=locked, threading_cases={"plain":1,"legacy_threads":4},
        note="A pair can be reused over several control ticks. Fresh accepted pair is not a fresh measurement on every tick. Geometry IDs are diagnostic only."))
    print(dict(summary),flush=True)


if __name__=="__main__":
    main()
