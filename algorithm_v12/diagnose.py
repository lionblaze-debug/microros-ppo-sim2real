"""Read-only probes on the frozen simulation. Truth is only used by diagnostics."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from envs.config import ROOT
from envs.evader import Evader, wrap
from hardware_v11.environment import HardwareEnv
from hardware_v11.fusion import deskew
from hardware_v11.radar import RAY_GEOMS
from hardware_v11.smoke import load_policy
from scripts.train_hardware_v11 import DEV, digest
from sensors.lidar import RAY_GROUP

OUT = ROOT / "outputs/algorithm_v12"
BASE = ROOT / "outputs/hardware_v11"
POLICY = BASE / "training/standard_fullaction_100k_restart_20261127/best_dev16"
GROUPS = "ABCDEF"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def freeze():
    path = BASE / "final_hardware_lock.json"
    lock = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in lock["source_hashes"].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Frozen file mismatch: {name}")
    return digest(path)


class Probe(HardwareEnv):
    def configure(self):
        super().configure()
        self.dropped = set()
        self.radar_hits = {}
        self.recorded_indices = deque()
        batch = self.rotating.batch
        enqueue = self.clock.enqueue

        def record(channel, stamp, acquired, data, config, frame, valid=True):
            p = enqueue(channel, stamp, acquired, data, config, frame, valid)
            if channel in ("camera", "scan") and valid and not p.valid:
                self.dropped.add(p.sequence_id)
            return p

        self.clock.enqueue = record
        if getattr(self,"record_ray_ids",False):
            def record_batch(model,data,site,now,scheduler,rng):
                first = self.rotating.point_count
                batch(model,data,site,now,scheduler,rng)
                indices = range(first,self.rotating.point_count)
                if indices:
                    stamps = np.asarray(indices)/self.rotating.cfg["point_hz"]
                    directions = self.rotating.local_rays(self.rotating.phase(stamps))
                    directions = directions @ data.site_xmat[site].reshape(3,3).T
                    ids,_ = self.ray(data.site_xpos[site],directions,RAY_GEOMS)
                    for index,geom in zip(indices,ids):
                        if len(self.recorded_indices)==2700:
                            del self.radar_hits[self.recorded_indices.popleft()]
                        self.recorded_indices.append(index)
                        self.radar_hits[index] = bool(geom>=0 and self.mask[geom]==4)
            self.rotating.batch = record_batch

    def ray(self, origin, directions, group):
        ids = np.empty(len(directions), np.int32)
        distances = np.empty(len(directions))
        mujoco.mj_multiRay(self.model, self.data, origin, directions.ravel(), group, True, -1,
                          ids, distances, len(ids), 12.)
        return ids, distances

    def geometry(self):
        d, m = self.data, self.model
        marker = d.geom_xpos[self.marker]
        pos = d.site_xpos[self.optics]
        points = (self.vision.samples[::4] * m.geom_size[self.marker]
                  @ d.geom_xmat[self.marker].reshape(3, 3).T + marker - pos)
        distance = np.linalg.norm(points, axis=1)
        local = points @ d.site_xmat[self.optics].reshape(3, 3)
        half = np.array([self.vision.width, self.vision.height]) / (2 * self.vision.f)
        in_image = (local[:, 0] > 0) & (abs(local[:, 1:]) <= local[:, :1] * half).all(axis=1)
        in_range = distance <= self.hw["camera"]["range"]
        visible = in_image & in_range
        ids, _ = self.ray(pos, points / distance[:, None], RAY_GROUP)
        hit = visible & (ids == self.marker)
        origin = d.site_xpos[self.lidar_site]
        orient = d.site_xmat[self.lidar_site].reshape(3, 3)
        local_ray = orient.T @ (marker - origin)
        bearing = np.arctan2(local_ray[1], local_ray[0])
        rays = self.rotating.local_rays(bearing + np.linspace(-.10, .10, 15)) @ orient.T
        lidar_ids, _ = self.ray(origin, rays, RAY_GEOMS)
        probe_top = max(d.geom_xpos[g, 2] + abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                        for g in (self.marker, m.geom("blue_shell").id))
        projected_z = origin[2] + np.linalg.norm((marker-origin)[:2]) * rays[7, 2] / np.linalg.norm(rays[7, :2])
        return dict(in_fov=bool(in_image.any()), in_camera_range=bool(in_range.any()),
                    visible=bool(hit.any()), occluded=bool(visible.any() and not hit.any()
                    and any(self.mask[g] == 1 for g in ids[visible] if g >= 0)),
                    low_target_proxy=bool(projected_z > probe_top + .01),
                    current_ray_hits_blue=bool(any(self.mask[g] == 4 for g in lidar_ids if g >= 0)))

    def reset_case(self, seed, case):
        obs, _ = self.reset(seed=seed)
        if case in ("baseline", "oracle"):
            return obs
        # Same full-map legal positions for A–E. Only heading and active obstacles differ.
        if case in ("A", "B", "C"):
            count = 2 if case == "C" else 0
            for index, geom in enumerate(self.obstacles[count:], count):
                self.data.mocap_pos[self.obstacle_slots[index]] = [0, 0, -2]
                self.model.geom_contype[geom] = self.model.geom_conaffinity[geom] = 0
                self.model.geom_group[geom] = 5
            self.evader = Evader(self.np_random, self.cfg["blue"], self.cfg["arena_half"],
                                 self.evader.obstacles[:count])
        relative = self.data.qpos[self.blue_q:self.blue_q+2] - self.data.qpos[self.red_q:self.red_q+2]
        yaw = np.arctan2(relative[1], relative[0]) + (np.pi if case in ("B", "E") else 0.)
        self.data.qpos[self.red_q+3:self.red_q+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        self.configure()
        mujoco.mj_forward(self.model, self.data)
        self.sample()
        return self.observe()


def packet_age(env, name):
    pkt = env.clock.latest.get(name)
    return None if pkt is None else env.data.time - pkt.sample_timestamp


def clearance(env, mask):
    m, d = env.model, env.data
    ids = np.flatnonzero((env.mask == mask) & (m.geom_contype != 0))
    return min((mujoco.mj_geomDistance(m, d, int(a), int(b), .6, None)
                for a in np.flatnonzero(env.mask == 2) for b in ids if b != env.floor), default=.6)


def oracle_input(obs, rel, vel, yaw_rate):
    ideal = obs.copy()
    ideal[24:30] = [*rel, *(vel-yaw_rate*np.array([-rel[1], rel[0]])), 1., 0.]
    return ideal


def relat(env):
    d = env.data
    red = d.qpos[env.red_q:env.red_q+2]
    blue = d.qpos[env.blue_q:env.blue_q+2]
    head = d.xmat[env.red_body].reshape(3, 3)[:2, :2]
    blue_v = env.model.joint("blue_root").dofadr.item()
    return (blue-red) @ head, (d.qvel[blue_v:blue_v+2]-d.qvel[env.red_v:env.red_v+2]) @ head


def reasons(env, obs, geometry, error):
    t = env.data.time
    camera = env.clock.current("camera", env.hw["fusion"]["max_camera_age_s"])
    scan = env.clock.latest.get("scan")
    cam = env.clock.latest.get("camera")
    labels = []
    if not geometry["in_fov"]:
        labels.append("outside_camera_fov")
        labels.append("gimbal_not_aligned_proxy")
    if not geometry["in_camera_range"]:
        labels.append("outside_camera_range")
    if geometry["occluded"]:
        labels.append("occluded_by_scene")
    if obs[36] and not obs[28]:
        labels.append("camera_without_fusion")
    if geometry["low_target_proxy"]:
        labels.append("beam_above_target_proxy")
    if any(p is not None and p.sequence_id in env.dropped for p in (cam, scan)):
        labels.append("latest_packet_dropped")
    if ((cam is not None and cam.valid and t-cam.sample_timestamp > env.hw["fusion"]["max_camera_age_s"])
        or (scan is not None and scan.valid and t-scan.data.end > env.hw["fusion"]["max_scan_age_s"])):
        labels.append("stale_packet")
    if camera is not None and scan is not None and scan.valid and not obs[28]:
        scans = [p.data for p in env.clock.history.get("scan",())
                 if p.valid and t-p.data.end <= env.hw["fusion"]["max_scan_age_s"]]
        frame = (min(scans,key=lambda x:max(x.timestamps[0]-camera.sample_timestamp,
                     camera.sample_timestamp-x.timestamps[-1],0)) if scans else scan.data)
        _, valid = deskew(frame, env.rotating, env.radar_origin, env.poses)
        in_time = abs(frame.timestamps-camera.sample_timestamp) <= env.hw["fusion"]["max_point_skew_s"]
        if valid.any() and not (valid & in_time).any():
            labels.append("latest_scan_point_time_no_overlap")
        if env.radar_hits and scans:
            indices = np.rint(frame.timestamps*env.rotating.cfg["point_hz"]).astype(int)
            hits = np.array([env.radar_hits.get(i,False) for i in indices])
            actual = hits & np.isfinite(frame.ranges)
            if not hits.any():
                labels.append("selected_turn_no_blue_geometry_hits")
            elif not actual.any():
                labels.append("blue_geometry_hit_no_valid_range")
            elif not (actual & in_time).any():
                labels.append("blue_range_outside_camera_time_window")
            elif not (actual & in_time & valid).any():
                labels.append("timely_blue_range_no_usable_pose")
            else:
                labels.append("timely_blue_range_but_no_fusion")
    if error is not None and error > .30:
        labels.append("matched_position_error_gt_0p30m_proxy")
    if obs[28] and env.radar_hits and env.fusion.pair is not None:
        seq = env.fusion.pair[1]
        paired = next((p.data for p in reversed(env.clock.history.get("scan",()))
                       if p.valid and p.sequence_id==seq),None)
        if paired is not None:
            indices = np.rint(paired.timestamps*env.rotating.cfg["point_hz"]).astype(int)
            if all(i in env.radar_hits for i in indices) and not any(
                    env.radar_hits[i] and np.isfinite(r) for i,r in zip(indices,paired.ranges)):
                labels.append("matched_sweep_without_valid_blue_return")
    return labels


def run(job):
    case, seed = job
    torch.set_num_threads(1)
    global model, norm
    if "model" not in globals():
        model, norm = load_policy(POLICY)
    env = Probe()
    env.record_ray_ids = case=="baseline"
    try:
        obs = env.reset_case(seed, case)
        initial = env.geometry()
        if case in ("D", "F") and (not initial["visible"] or
                (case == "F" and (not initial["low_target_proxy"] or initial["current_ray_hits_blue"]))):
            return None
        rows = []
        lost = 0
        while True:
            rel, vel = relat(env)
            source = oracle_input(obs, rel, vel, env.data.qvel[env.red_v+5]) if case == "oracle" else obs
            raw, _ = model.policy.predict(norm.normalize_obs(source), deterministic=True)
            # SB3 predict clips Box actions. Read the pre-clip distribution mean too.
            with torch.no_grad():
                tensor, _ = model.policy.obs_to_tensor(norm.normalize_obs(source))
                preclip = model.policy.get_distribution(tensor).mode().cpu().numpy()[0]
            previous_camera = bool(obs[36])
            previous_bearing = float(np.arctan2(rel[1], rel[0]))
            previous_yaw = env.yaw(env.data.xmat[env.red_body])
            obs, reward, done, trunc, info = env.step(raw)
            rel, vel = relat(env)
            body_v = env.data.qvel[env.red_v:env.red_v+2] @ env.data.xmat[env.red_body].reshape(3,3)[:2,0]
            yaw_delta = wrap(env.yaw(env.data.xmat[env.red_body])-previous_yaw)
            bearing = np.arctan2(rel[1], rel[0])
            lost = 0 if obs[28] else lost+1
            geometry = env.geometry()
            rows.append(dict(t=env.tick*env.dt, action=raw.tolist(), preclip=preclip.tolist(),
                applied=env.red.last.tolist(), red_speed=float(body_v), omega=float(env.data.qvel[env.red_v+5]),
                wheels=(env.data.qvel[env.wheel_vel_ids]*env.signs).tolist(),
                sector_min=float(min(obs[:24])), sectors=obs[:24].tolist(), camera=bool(obs[36]),
                fusion=bool(obs[28]), association=env.fusion.valid, fusion_reason=env.fusion.reason,
                skew=env.fusion.skew, camera_age=packet_age(env,"camera"), scan_age=packet_age(env,"scan"),
                estimate_age=float(obs[29]), gimbal_deg=np.degrees(env.data.qpos[env.servo_joint]).tolist(),
                estimated_bearing=float(np.arctan2(obs[34], obs[35])) if obs[36] else None,
                estimated_distance=float(np.linalg.norm(obs[24:26])) if obs[29] < .5499 else None,
                bearing=float(bearing), yaw_delta=float(yaw_delta),
                yaw_worsened_bearing=bool(abs(bearing)>abs(wrap(bearing+yaw_delta))+.005),
                previous_camera=previous_camera, bearing_change=float(wrap(bearing-previous_bearing)),
                distance=info["distance"], relative_speed=vel.tolist(), closing=float(-rel@vel/max(np.linalg.norm(rel),1e-8)),
                wall_gap=clearance(env,1), target_gap=clearance(env,4),
                hold=env.hold, loss_seconds=lost*.05, reward=reward, reward_terms=info["reward_terms"],
                outcome=info["outcome"], red_contact=info["red_contact"], target_contact=info["target_contact"],
                geometry=geometry, causes=reasons(env,obs,geometry,info["estimate_error"]),
                estimate_error=info["estimate_error"]))
            if done or trunc:
                break
        folder = OUT/"traces"/case
        folder.mkdir(parents=True,exist_ok=True)
        with gzip.open(folder/f"{seed}.jsonl.gz","wt",encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row,allow_nan=False)+"\n")
        return {"case":case,"seed":seed,"initial":initial,"rows":rows}
    finally:
        env.close()


def summary(episodes):
    num = len(episodes)
    rows = [r for e in episodes for r in e["rows"]]
    ends = [e["rows"][-1] for e in episodes]
    acquired, re_acq = [], []
    for e in episodes:
        valid = np.array([r["fusion"] for r in e["rows"]])
        first = np.flatnonzero(valid)
        if len(first):
            acquired.append((first[0]+1)*.05)
        re_acq.extend(bool(valid[i:].any()) for i in np.flatnonzero(valid[:-1]&~valid[1:])+1)
    return dict(episodes=num, steps=len(rows), captures=sum(r["outcome"]=="capture" for r in ends),
                collisions=sum(r["red_contact"] or r["target_contact"] for r in ends),
                outcomes=dict(Counter(r["outcome"] for r in ends)),
                visual=float(np.mean([r["camera"] for r in rows])),
                fusion=float(np.mean([r["fusion"] for r in rows])),
                episode_mean_fusion=float(np.mean([np.mean([r["fusion"] for r in e["rows"]]) for e in episodes])),
                first_acquisition_median_s=float(np.median(acquired)) if acquired else None,
                acquisition_count=len(acquired), reacquisition_count=sum(re_acq), loss_events=len(re_acq),
                mean_min_distance=float(np.mean([min(r["distance"] for r in e["rows"]) for e in episodes])),
                saturation=float(np.mean([max(map(abs,r["preclip"]))>1 for r in rows])),
                initial_visible=sum(e["initial"]["visible"] for e in episodes))


def analyze(episodes):
    rows = [r for e in episodes for r in e["rows"]]
    missing = [r for r in rows if not r["fusion"]]
    lost_camera = [r for r in rows if r["previous_camera"] and not r["camera"]]
    save(OUT/"SENSOR_FAILURE_BREAKDOWN.json",dict(
        baseline=summary(episodes), invalid_steps=len(missing),
        overlapping_counts=dict(Counter(k for r in missing for k in r["causes"])),
        fusion_internal_reasons=dict(Counter(r["fusion_reason"] for r in missing)),
        no_label=sum(not r["causes"] for r in missing),
        high_error_among_valid=sum("matched_position_error_gt_0p30m_proxy" in r["causes"] for r in rows),
        confirmed_nonblue_sweep_matches=sum("matched_sweep_without_valid_blue_return" in r["causes"] for r in rows),
        max_loss_seconds=max(r["loss_seconds"] for r in rows),
        camera_loss_transitions=len(lost_camera),
        yaw_worsened_at_camera_loss=sum(r["yaw_worsened_bearing"] for r in lost_camera),
        yaw_worsened_on_all_steps=sum(r["yaw_worsened_bearing"] for r in rows),
        reward_mean={k:float(np.mean([r["reward_terms"][k] for r in rows])) for k in rows[0]["reward_terms"]}))
    collisions = []
    for e in episodes:
        terminal = e["rows"][-1]
        if terminal["red_contact"] or terminal["target_contact"]:
            collisions.append(dict(seed=e["seed"], outcome=terminal["outcome"], trace=e["rows"][-41:]))
    save(OUT/"COLLISION_ANALYSIS.json",collisions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("baseline","factors"), required=True)
    args = parser.parse_args()
    locked = freeze()
    with ProcessPoolExecutor(max_workers=4) as pool:
        if args.phase == "baseline":
            episodes = list(pool.map(run,[("baseline",seed) for seed in DEV]))
            analyze(episodes)
            print(summary(episodes),flush=True)
        else:
            # Screen D to obtain paired genuinely visible starts across A–E.
            candidates = range(761000,761080)
            d = []
            for start in range(0,len(candidates),8):
                d.extend(e for e in pool.map(run,[("D",s) for s in candidates[start:start+8]]) if e)
                if len(d)>=20:
                    break
            d = d[:20]
            paired = [e["seed"] for e in d]
            all_scores = {"D":summary(d)}
            for case in ("A","B","C","E","F","oracle"):
                seeds = DEV if case=="oracle" else paired
                episodes = [e for e in pool.map(run,[(case,s) for s in seeds]) if e]
                if case=="F" and len(episodes)<20:
                    for start in range(0,len(candidates),8):
                        episodes.extend(e for e in pool.map(run,[("F",s) for s in candidates[start:start+8]
                                        if s not in paired]) if e)
                        if len(episodes)>=20:
                            break
                if episodes:
                    all_scores[case] = summary(episodes[:20])
                print(case,all_scores.get(case),flush=True)
                save(OUT/"factor_results.json",dict(paired_seeds=paired, results=all_scores,
                     hardware_lock_sha256=locked, oracle="diagnostic-only truth substitution into frozen MLP"))


if __name__ == "__main__":
    main()
