"""Closed-loop evaluation on fixed, non-holdout course scenarios."""
import json
from pathlib import Path

import numpy as np
import torch

from algorithm_v19.env import ProgressivePPOEnv
from deployment.action_adapter import saturate, twist
from project_autonomy.obstacle_skills import ObstacleAudit
from sensors.lidar import sectors


def run_episode(model, norm, seed, stage, *, deterministic=True, env_cls=ProgressivePPOEnv):
    env = env_cls(fixed_stage=int(stage))
    try:
        obs, _ = env.reset(seed=int(seed))
        spawn = dict(env.spawn_record)
        obstacle_audit = ObstacleAudit(env) if stage >= 5 else None
        red_contacts = set()
        if obstacle_audit is not None:
            original_contacts = env.contacts
            obstacle_ids = set(map(int, env.obstacles))

            def record_contacts():
                result = original_contacts()
                if result[0]:
                    contact = env.data.contact
                    for pair in contact.geom[contact.dist <= 0]:
                        if env.floor not in pair and env.mask[pair].sum() == 3:
                            other = next(int(g) for g in pair if env.mask[g] == 1)
                            name = env.model.geom(other).name.lower()
                            red_contacts.add("obstacle" if other in obstacle_ids else
                                             "boundary" if "wall" in name else "other")
                return result

            env.contacts = record_contacts
        distance, fusion, camera, speed, closing = [], [], [], [], []
        clipped, clipped_dims, mean_saturated, mean_saturated_dims = [], [], [], []
        trace = []
        raw_return = 0.0
        equivalence_checked = False
        while True:
            normalized = norm.normalize_obs(np.asarray(obs, dtype=np.float32))
            # Keep the latent policy action before Box clipping. SB3's public
            # predict() clips a Gaussian action internally, so measuring
            # out-of-range actions after predict() always reported zero.
            obs_tensor, _ = model.policy.obs_to_tensor(normalized)
            with torch.no_grad():
                distribution = model.policy.get_distribution(obs_tensor)
                latent_action = distribution.get_actions(deterministic=deterministic)
                latent_mean = getattr(getattr(distribution, "distribution", None), "mean", None)
                actor_mean = (latent_mean.detach().cpu().numpy().reshape(2).copy()
                              if isinstance(latent_mean, torch.Tensor) else None)
            raw_action = latent_action.detach().cpu().numpy().reshape(2).astype(np.float32, copy=True)
            if bool(getattr(model.policy, "squash_output", False)):
                executed_action = np.asarray(model.policy.unscale_action(raw_action), dtype=np.float32).reshape(2)
            else:
                executed_action = np.clip(raw_action, model.action_space.low,
                                          model.action_space.high).astype(np.float32)
            if deterministic and not equivalence_checked:
                # Low-cost equivalence guard: the audit path must execute the
                # same action as SB3 inference before any logging is trusted.
                reference_action, _ = model.predict(normalized, deterministic=True)
                if not np.allclose(executed_action, np.asarray(reference_action).reshape(2), atol=1e-7, rtol=0):
                    raise RuntimeError("audited deterministic action differs from SB3 predict()")
                equivalence_checked = True
            requested_twist = twist(executed_action, env.cfg["red"])
            wheel_limited_twist = saturate(requested_twist, env.cfg["red"])
            before = float(np.linalg.norm(env.data.xpos[env.blue_body, :2] - env.data.xpos[env.red_body, :2]))
            obs, reward, terminated, truncated, info = env.step(executed_action)
            # Offline evaluator telemetry only. These simulator-truth fields are
            # deliberately recorded after the Actor has acted and are never added
            # to the policy observation or training input.
            red_velocity_world = np.asarray(env.data.qvel[env.red_v:env.red_v+2], dtype=float).copy()
            blue_dof = int(env.model.joint("blue_root").dofadr.item())
            blue_velocity_world = np.asarray(env.data.qvel[blue_dof:blue_dof+2], dtype=float).copy()
            relative_world = (np.asarray(env.data.xpos[env.blue_body, :2], dtype=float)
                              - np.asarray(env.data.xpos[env.red_body, :2], dtype=float))
            body_rotation_full = np.asarray(env.data.xmat[env.red_body], dtype=float).reshape(3, 3)
            body_rotation = body_rotation_full[:2, :2]
            true_red_yaw = float(env.yaw(env.data.xmat[env.red_body]))
            relative_body = body_rotation.T @ relative_world
            omega = float(env.data.qvel[env.red_v+5])
            relative_velocity_body = (body_rotation.T @ (blue_velocity_world-red_velocity_world)
                                      - omega*np.array([-relative_body[1], relative_body[0]]))
            relative_position_estimate = np.asarray(obs[24:26], dtype=float).copy()
            relative_velocity_estimate = np.asarray(obs[26:28], dtype=float).copy()
            raw_return += float(reward)
            distance.append(float(info["distance"]))
            fusion.append(bool(obs[28])); camera.append(bool(obs[36]))
            speed.append(float(np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2])))
            closing.append(float((before-info["distance"])/env.cfg["control_dt"]))
            action_oob = np.abs(raw_action) > 1.0+1e-8
            clipped.append(bool(np.any(action_oob)))
            clipped_dims.append(action_oob.astype(float))
            if actor_mean is not None:
                mean_saturated.append(bool(np.any(np.abs(actor_mean) >= 1.0)))
                mean_saturated_dims.append((np.abs(actor_mean) >= 1.0).astype(float))
            diagnostic = info.get("diagnostic", {})
            if obstacle_audit is not None:
                obstacle_audit.step(env.data.xpos[env.red_body, :2], env.data.xpos[env.blue_body, :2],
                                    float(env.data.time), env.cfg["control_dt"], bool(obs[36]),
                                    bool(info.get("red_contact") or info.get("target_contact")))
            trace.append(dict(time_s=float(env.data.time), distance_m=float(info["distance"]),
                nearest_lidar_sector_m=float(np.min(sectors(env.scan))),
                radial_closing_mps=float((before-info["distance"])/env.cfg["control_dt"]),
                raw_action=raw_action.astype(float).tolist(),
                actor_mean_action=(actor_mean.astype(float).tolist() if actor_mean is not None else None),
                executed_action=executed_action.astype(float).tolist(),
                requested_twist=requested_twist.astype(float).tolist(),
                wheel_limited_twist=wheel_limited_twist.astype(float).tolist(),
                applied_drive_command=env.red.last.astype(float).tolist(),
                wheel_speed_limited=bool(np.max(np.abs(requested_twist-wheel_limited_twist)) > 1e-8),
                actual_velocity=[float(env.data.qvel[env.red_v]), float(env.data.qvel[env.red_v+5])],
                actual_speed_mps=float(np.linalg.norm(env.data.qvel[env.red_v:env.red_v+2])),
                actual_body_forward_mps=float(np.dot(
                    env.data.qvel[env.red_v:env.red_v+2],
                    [np.cos(float(env.yaw(env.data.xmat[env.red_body]))),
                     np.sin(float(env.yaw(env.data.xmat[env.red_body])))])),
                # Truth is retained for post-hoc diagnosis only; actor input stays 40D.
                diagnostic_true_blue_velocity_world_mps=blue_velocity_world.tolist(),
                diagnostic_true_red_velocity_world_mps=red_velocity_world.tolist(),
                diagnostic_true_blue_velocity_body_mps=(body_rotation.T @ blue_velocity_world).tolist(),
                diagnostic_true_red_velocity_body_mps=(body_rotation.T @ red_velocity_world).tolist(),
                diagnostic_true_red_yaw_rad=true_red_yaw,
                diagnostic_true_relative_position_body_m=relative_body.tolist(),
                diagnostic_estimated_relative_position_body_m=relative_position_estimate.tolist(),
                diagnostic_position_estimation_error_m=(float(np.linalg.norm(relative_position_estimate-relative_body))
                                                        if bool(obs[28]) else None),
                diagnostic_true_relative_velocity_body_mps=relative_velocity_body.tolist(),
                diagnostic_estimated_relative_velocity_body_mps=relative_velocity_estimate.tolist(),
                diagnostic_relative_velocity_estimation_error_mps=(float(np.linalg.norm(relative_velocity_estimate-relative_velocity_body))
                                                                   if bool(obs[28]) else None),
                camera_valid=bool(obs[36]), fusion_valid=bool(obs[28]),
                fusion_age_s=float(obs[29]), camera_age_s=float(obs[37]),
                capture_hold_s=float(diagnostic.get("hold_s", env.hold)),
                reward=float(reward), reward_terms={k:float(v) for k,v in info.get("reward_terms",{}).items()},
                outcome=info.get("outcome", "")))
            if terminated or truncated:
                break
        outcome = info["outcome"] or "timeout"
        return dict(seed=int(seed), stage=int(stage), outcome=outcome,
            capture=outcome == "capture", collision=outcome in ("red_collision", "target_contact"),
            timeout=outcome == "timeout", steps=len(distance), raw_return=raw_return,
            episode_time_s=float(env.data.time),
            min_distance_m=float(min(distance)), mean_actual_speed_mps=float(np.mean(speed)),
            mean_radial_closing_mps=float(np.mean(closing)), stopped_fraction=float(np.mean(np.asarray(speed)<.035)),
            fusion_valid_fraction=float(np.mean(fusion)), camera_valid_fraction=float(np.mean(camera)),
            action_clip_fraction=float(np.mean(clipped)),
            action_clip_fraction_by_dimension=np.mean(clipped_dims, axis=0).tolist() if clipped_dims else [0., 0.],
            actor_mean_saturation_fraction=(float(np.mean(mean_saturated)) if mean_saturated else None),
            actor_mean_saturation_fraction_by_dimension=(
                np.mean(mean_saturated_dims, axis=0).tolist() if mean_saturated_dims else None),
            initial_condition=spawn, trace=trace, red_contact_types=sorted(red_contacts),
            obstacle_skills=obstacle_audit.result() if obstacle_audit else None)
    finally:
        env.close()


def evaluate(model, norm, seeds, stage, *, deterministic=True, output=None, env_cls=ProgressivePPOEnv):
    rows = [run_episode(model, norm, seed, stage, deterministic=deterministic, env_cls=env_cls) for seed in seeds]
    return summarize(rows, stage, deterministic=deterministic, output=output)


def summarize(rows, stage, *, deterministic=True, output=None):
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    n = max(1, len(rows))
    result = dict(stage=int(stage), episodes=len(rows), outcomes=outcomes,
        captures=outcomes.get("capture", 0), collisions=outcomes.get("red_collision", 0)+outcomes.get("target_contact", 0),
        timeouts=outcomes.get("timeout", 0), capture_rate=outcomes.get("capture", 0)/n,
        collision_rate=(outcomes.get("red_collision", 0)+outcomes.get("target_contact", 0))/n,
        timeout_rate=outcomes.get("timeout", 0)/n,
        fusion_valid_fraction=float(np.mean([r["fusion_valid_fraction"] for r in rows])) if rows else 0.,
        camera_valid_fraction=float(np.mean([r["camera_valid_fraction"] for r in rows])) if rows else 0.,
        mean_min_distance_m=float(np.mean([r["min_distance_m"] for r in rows])) if rows else None,
        mean_actual_speed_mps=float(np.mean([r["mean_actual_speed_mps"] for r in rows])) if rows else None,
        mean_radial_closing_mps=float(np.mean([r["mean_radial_closing_mps"] for r in rows])) if rows else None,
        stopped_fraction=float(np.mean([r["stopped_fraction"] for r in rows])) if rows else None,
        action_clip_fraction=float(np.mean([r["action_clip_fraction"] for r in rows])) if rows else None,
        action_clip_fraction_by_dimension=(np.mean(
            [r["action_clip_fraction_by_dimension"] for r in rows], axis=0).tolist() if rows else [0., 0.]),
        actor_mean_saturation_fraction=(
            float(np.mean([r["actor_mean_saturation_fraction"] for r in rows
                           if r["actor_mean_saturation_fraction"] is not None]))
            if any(r["actor_mean_saturation_fraction"] is not None for r in rows) else None),
        actor_mean_saturation_fraction_by_dimension=(
            np.mean([r["actor_mean_saturation_fraction_by_dimension"] for r in rows
                     if r["actor_mean_saturation_fraction_by_dimension"] is not None], axis=0).tolist()
            if any(r["actor_mean_saturation_fraction_by_dimension"] is not None for r in rows) else None))
    if rows and all(r.get("obstacle_skills") is not None for r in rows):
        skills = [r["obstacle_skills"] for r in rows]
        def rate(num, den):
            return dict(successes=num, opportunities=den, rate=num / den if den else None)
        result["obstacle_metrics_v1"] = dict(
            target_contacts=outcomes.get("target_contact", 0),
            target_contact_rate=outcomes.get("target_contact", 0) / n,
            obstacle_collisions=sum("obstacle" in r["red_contact_types"] for r in rows),
            boundary_collisions=sum("boundary" in r["red_contact_types"] for r in rows),
            other_red_contacts=sum("other" in r["red_contact_types"] for r in rows),
            collision_free_rate=1 - result["collision_rate"],
            active_avoidance=rate(sum(s["passes"] for s in skills), sum(s["encounters"] for s in skills)),
            consecutive_avoidance=rate(sum(s["sequence_passed"] for s in skills),
                                       sum(s["sequence_eligible"] for s in skills)),
            reacquisition=rate(sum(s["reacquisitions"] for s in skills), sum(s["occlusions"] for s in skills)),
            mean_capture_time_s=(float(np.mean([r["episode_time_s"] for r in rows if r["capture"]]))
                                 if result["captures"] else None))
        for kind in ("obstacle", "boundary"):
            result["obstacle_metrics_v1"][f"{kind}_collision_rate"] = result["obstacle_metrics_v1"][f"{kind}_collisions"] / n
    packet = dict(summary=result, episodes=rows, deterministic=bool(deterministic), holdout_used=False)
    if output:
        p = Path(output); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return packet


def selection_key(summary):
    # Predeclared lexicographic preference: capture first, then fewer collisions/timeouts,
    # then less parking. This is an exploratory selector, not a claim of generalization.
    return (summary["capture_rate"], -summary["collision_rate"], -summary["timeout_rate"],
            -summary["stopped_fraction"], -summary["mean_min_distance_m"])
