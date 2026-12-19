"""Project-autonomy task sampler extensions; hardware and Actor interface stay locked."""
from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path

import numpy as np

from algorithm_v22.env import SACurrPPOEnv
from algorithm_v19.env import STAGES
from project_autonomy.obstacle_skills import boxes, intersections
from sensors.lidar import sectors


def l6_reward_shaping_config():
    """Training-only reward settings; the evaluator disables the wrapper rewards."""
    def value(name, default):
        return float(os.environ.get(name, default))
    return {
        "exploration_novelty_reward_per_cell": value("PROJECT_AUTONOMY_L6_EXPLORE_REWARD", "0"),
        "exploration_cell_size_m": value("PROJECT_AUTONOMY_L6_EXPLORE_CELL_M", "0.30"),
        "exploration_bonus_cap_per_episode": value("PROJECT_AUTONOMY_L6_EXPLORE_CAP", "2.0"),
        "last_seen_progress_reward_per_m": value("PROJECT_AUTONOMY_L6_LAST_SEEN_REWARD", "0"),
        "last_seen_guidance_ttl_s": value("PROJECT_AUTONOMY_L6_LAST_SEEN_TTL", "1.20"),
        "geometric_obstacle_cost_per_step": value("PROJECT_AUTONOMY_L6_OBSTACLE_COST", "0"),
        "geometric_clearance_margin_m": value("PROJECT_AUTONOMY_L6_CLEARANCE_MARGIN", "0.16"),
        "in_place_spin_cost_per_step": value("PROJECT_AUTONOMY_L6_SPIN_COST", "0"),
        "spin_window_s": value("PROJECT_AUTONOMY_L6_SPIN_WINDOW", "0.45"),
        "spin_min_yaw_rad": value("PROJECT_AUTONOMY_L6_SPIN_MIN_YAW", "0.75"),
        "spin_max_translation_m": value("PROJECT_AUTONOMY_L6_SPIN_MAX_TRANSLATION", "0.18"),
        "lidar_clearance_potential_coef": value("PROJECT_AUTONOMY_L6_LIDAR_POTENTIAL", "0"),
        "lidar_clearance_margin_m": value("PROJECT_AUTONOMY_L6_LIDAR_MARGIN_M", "0.30"),
        "fused_approach_potential_coef": value("PROJECT_AUTONOMY_L6_FUSED_APPROACH_POTENTIAL", "0"),
        "reacquisition_event_reward": value("PROJECT_AUTONOMY_L6_REACQUISITION_EVENT", "0"),
        "reacquisition_min_loss_s": value("PROJECT_AUTONOMY_L6_REACQUISITION_MIN_LOSS_S", "0.50"),
        "reacquisition_event_cap": value("PROJECT_AUTONOMY_L6_REACQUISITION_EVENT_CAP", "2"),
        "actor_input_changed": False,
        "action_override": False,
        "training_only": True,
    }


class ProjectAutonomyEnv(SACurrPPOEnv):
    """Adds reset-only L3 focused sampling and training-only reward ablations.

    The optional L3 capture-band profile is an auxiliary within-stage training task;
    formal evaluation always uses the unmodified L3 spawn distribution.
    The optional target-contact scale changes only the terminal training reward term;
    it does not change physics, the task outcome, observations, actions, or evaluation.
    """

    L3_HARD_PROFILES = {
        "near_dynamic_approach": (0.82, 1.25),
        # Auxiliary dynamic-target holding practice. This is reset-only and is never
        # used by the formal L3 evaluator, which constructs ProgressivePPOEnv directly.
        "capture_band_entry": (0.365, 0.62),
        "dynamic_braking": (0.82, 1.40),
        # L4-only failure-focused subset; remains inside the original L4 distance range.
        "head_on_dynamic": (0.82, 1.40),
        "mined_dynamic_contacts": STAGES[3]["distance"],
        "l5_capture_approach": (0.365, 0.62),
        # Train-only capture-window practice, sampled from legal L5 reset poses.
        # Formal L5 evaluation retains its original spawn distribution.
        "l5_capture_window": (0.25, 0.33),
        # Train-only dynamic encounter subset: same legal L5 spawn and blue
        # motion model, but oversample headings that close on the red robot.
        # Formal L5 evaluation retains the original spawn distribution.
        "l5_target_closing": STAGES[5]["distance"],
    }

    def __init__(self, *args, l3_warmup_speed_scale=None,
                 l3_hard_profile="near_dynamic_approach", target_contact_penalty_scale=1.0,
                 capture_hold_potential_scale=0.0, capture_hold_potential_gamma=0.99,
                 capture_valid_step_reward_rate=0.0, capture_band_risk_cost_coef=0.0,
                 l3_capture_terminal_reward_scale=1.0, l4_ttc_risk_cost_coef=0.0,
                 **kwargs):
        self.l3_warmup_speed_scale = (None if l3_warmup_speed_scale is None
                                      else float(l3_warmup_speed_scale))
        fixed_stage = kwargs.get("fixed_stage")
        self.l6_training_speed = None
        self.l6_training_seconds = None
        self.l6_training_stationary = False
        if fixed_stage == 6:
            stationary_flag = os.environ.get("PROJECT_AUTONOMY_L6_TARGET_STATIONARY", "0").strip().lower()
            if stationary_flag not in ("0", "1", "false", "true", "no", "yes"):
                raise ValueError("PROJECT_AUTONOMY_L6_TARGET_STATIONARY must be a boolean flag")
            self.l6_training_stationary = stationary_flag in ("1", "true", "yes")
            worker = str(kwargs.get("worker_id", 0))
            slow_workers = os.environ.get("PROJECT_AUTONOMY_L6_SLOW_WORKERS", "0,1,2,3").split(",")
            if worker in slow_workers and "PROJECT_AUTONOMY_L6_TRAIN_SPEED" in os.environ:
                self.l6_training_speed = float(os.environ["PROJECT_AUTONOMY_L6_TRAIN_SPEED"])
                if not 0.0 < self.l6_training_speed <= STAGES[6]["speed_scale"]:
                    raise ValueError("L6 training speed must be positive and at most the normal speed")
            if "PROJECT_AUTONOMY_L6_TRAIN_SECONDS" in os.environ:
                self.l6_training_seconds = float(os.environ["PROJECT_AUTONOMY_L6_TRAIN_SECONDS"])
                if not np.isfinite(self.l6_training_seconds) or self.l6_training_seconds <= 0.0:
                    raise ValueError("L6 training episode duration must be positive and finite")
        self.obstacle_specialty = "standard"
        if fixed_stage in (6, 7) and os.environ.get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") == "1":
            self.obstacle_specialty = {2: "dynamic_capture", 3: "avoid_reacquire"}.get(
                kwargs.get("worker_id"), "standard")
        if self.l3_warmup_speed_scale is not None:
            if fixed_stage == 3:
                valid_speed = 0.0 < self.l3_warmup_speed_scale < float(STAGES[3]["speed_scale"])
            elif fixed_stage == 4:
                valid_speed = (float(STAGES[3]["speed_scale"]) < self.l3_warmup_speed_scale
                               < float(STAGES[4]["speed_scale"]))
            else:
                valid_speed = False
            if not valid_speed:
                raise ValueError("speed transition override must stay between the fixed L3/L4 training speeds")
        if l3_hard_profile not in self.L3_HARD_PROFILES:
            raise ValueError(f"unsupported L3 hard profile {l3_hard_profile!r}")
        if (l3_hard_profile in ("l5_capture_approach", "l5_capture_window", "l5_target_closing") and fixed_stage != 5
                and bool(kwargs.get("hard_resampling", False))):
            raise ValueError(f"{l3_hard_profile} is training-only for L5")
        self.l3_hard_profile = str(l3_hard_profile)
        self.contact_seeds = ()
        if self.l3_hard_profile == "mined_dynamic_contacts" and kwargs.get("hard_resampling"):
            bank = Path(os.environ["PROJECT_AUTONOMY_L3_CONTACT_BANK"])
            data = json.loads(bank.read_text(encoding="utf-8"))
            if (data.get("evaluation_kind") != "training_seed_mining" or data.get("stage") != 3
                    or data.get("final_holdout_used") is not False):
                raise ValueError("contact bank must be a separate L3 training-seed mining run")
            self.contact_seeds = tuple(int(row["seed"]) for row in data["episodes_data"]
                                       if row["outcome"] == "target_contact")
            if (len(set(self.contact_seeds)) != len(self.contact_seeds) or len(self.contact_seeds) < 4
                    or not all(82_000_000 <= seed < 83_000_000 for seed in self.contact_seeds)):
                raise ValueError("contact bank needs at least four contact scenes from the reserved training block")
        self.target_contact_penalty_scale = float(target_contact_penalty_scale)
        if self.target_contact_penalty_scale <= 0:
            raise ValueError("target_contact_penalty_scale must be positive")
        self.capture_hold_potential_scale = float(capture_hold_potential_scale)
        self.capture_hold_potential_gamma = float(capture_hold_potential_gamma)
        self.capture_valid_step_reward_rate = float(capture_valid_step_reward_rate)
        self.capture_band_risk_cost_coef = float(capture_band_risk_cost_coef)
        self.l3_capture_terminal_reward_scale = float(l3_capture_terminal_reward_scale)
        self.l4_ttc_risk_cost_coef = float(l4_ttc_risk_cost_coef)
        self.l4_ttc_safe_horizon_s = 0.45
        # Sensor-only potential shaping for L4.  The Actor still receives the
        # locked 40D observation; no simulator state or target truth is consumed.
        self.l4_match_potential_scale = float(os.environ.get(
            "PROJECT_AUTONOMY_L4_MATCH_POTENTIAL_SCALE", "0"))
        self.l4_match_potential_gamma = float(os.environ.get(
            "PROJECT_AUTONOMY_L4_MATCH_POTENTIAL_GAMMA", "0.99"))
        self._previous_l4_match_potential = 0.0
        self._previous_distance_m = None
        self.l6_reward_config = l6_reward_shaping_config()
        for key, value in self.l6_reward_config.items():
            if key in ("actor_input_changed", "action_override", "training_only"):
                continue
            if not np.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"L6 reward-shaping parameter {key} must be finite and nonnegative")
        if (self.l6_reward_config["exploration_cell_size_m"] <= 0
                or self.l6_reward_config["last_seen_guidance_ttl_s"] <= 0
                or self.l6_reward_config["geometric_clearance_margin_m"] <= 0
                or self.l6_reward_config["lidar_clearance_margin_m"] <= 0
                or self.l6_reward_config["reacquisition_min_loss_s"] <= 0
                or self.l6_reward_config["spin_window_s"] <= 0):
            raise ValueError("L6 reward-shaping distances and time windows must be positive")
        self._clear_l6_reward_state()
        if self.capture_hold_potential_scale < 0 or not 0 <= self.capture_hold_potential_gamma <= 1:
            raise ValueError("invalid capture-hold potential configuration")
        if self.capture_valid_step_reward_rate < 0:
            raise ValueError("capture-valid-step reward rate must be nonnegative")
        if self.capture_band_risk_cost_coef < 0:
            raise ValueError("capture-band risk cost coefficient must be nonnegative")
        if not np.isfinite(self.l4_ttc_risk_cost_coef) or self.l4_ttc_risk_cost_coef < 0:
            raise ValueError("L4 TTC risk cost coefficient must be finite and nonnegative")
        if self.l4_ttc_risk_cost_coef > 0 and fixed_stage != 4:
            raise ValueError("L4 TTC risk shaping is available only on L4 training workers")
        if (not np.isfinite(self.l4_match_potential_scale) or self.l4_match_potential_scale < 0
                or not 0 <= self.l4_match_potential_gamma <= 1):
            raise ValueError("invalid L4 sensor relative-velocity potential configuration")
        if not 0.0 < self.l3_capture_terminal_reward_scale <= 10.0:
            raise ValueError("L3 capture terminal reward scale must be in (0, 10]")
        self.training_reward_enabled = True
        super().__init__(*args, **kwargs)

    def set_training_reward_enabled(self, enabled):
        self.training_reward_enabled = bool(enabled)
        return self.training_reward_enabled

    def _choose_lesson(self, seed):
        rng = super()._choose_lesson(seed)
        if self.lesson_stage == 6 and self.l6_training_speed is not None:
            self.lesson = dict(self.lesson, speed_scale=self.l6_training_speed)
        if self.lesson_stage == 6 and self.l6_training_stationary:
            # Explicit stationary-target training subcourse. The base reset
            # installs a zero twist command when `stationary` is true. The
            # variable is scoped to the training process; formal evaluators
            # run without it and retain the normal dynamic L6 target.
            self.lesson = dict(self.lesson, stationary=True, speed_scale=0.0,
                               name="static_target_L6_training")
        if (self.l3_warmup_speed_scale is not None
                and self.lesson_stage == int(getattr(self, "fixed_stage", -1))
                and self.lesson_stage in (3, 4)):
            self.lesson = dict(self.lesson)
            self.lesson["speed_scale"] = self.l3_warmup_speed_scale
            self.lesson["name"] = f"dynamic_speed_transition_{self.l3_warmup_speed_scale:.4f}"
        if (self.hard_resampling and self.lesson_stage in (3, 4)
                and self.l3_hard_profile in ("near_dynamic_approach", "dynamic_braking", "head_on_dynamic")):
            self.hard_profile = f"l{self.lesson_stage}_{self.l3_hard_profile}"
            self.lesson = dict(self.lesson)
            self.lesson["distance"] = self.L3_HARD_PROFILES[self.l3_hard_profile]
            self.hard_profile_satisfied = True
            self.hard_profile_attempts = 1
        return rng

    def _select_spawn(self, rng, requested_visible):
        if self.hard_profile not in ("l3_dynamic_braking", "l4_dynamic_braking", "l4_head_on_dynamic"):
            return super()._select_spawn(rng, requested_visible)
        # Draw from legal reset poses. The blue controller and initial speed
        # distributions are unchanged. Balance head-on and crossing approaches.
        mode = ("head_on" if self.hard_profile == "l4_head_on_dynamic" else
                ("head_on", "crossing", "head_on", "unrestricted")[self.v22_episode % 4])
        for attempt in range(1, 25):
            spawn = super()._select_spawn(rng, requested_visible)
            q = self.data.qpos[self.blue_q + 3:self.blue_q + 7]
            blue_yaw = 2.0 * float(np.arctan2(q[3], q[0]))
            toward_red = -float(np.cos(blue_yaw - spawn["bearing"]))
            matched = (mode == "unrestricted" or (mode == "head_on" and toward_red >= .55)
                       or (mode == "crossing" and abs(toward_red) <= .35))
            if matched:
                break
        self.hard_profile_satisfied = bool(matched)
        self.hard_profile_attempts = attempt
        self.braking_spawn = dict(requested_heading_group=mode, initial_blue_toward_red_cos=toward_red)
        return spawn

    def _select_spawn(self, rng, requested_visible):
        if (self.hard_resampling and self.lesson_stage == 5
                and self.l3_hard_profile == "l5_target_closing"):
            # Oversample the adverse dynamic encounters identified in L5
            # failures. Poses are still generated by the regular reset sampler;
            # only the legal blue-heading relation is stratified. Do not use
            # this subset during development/confirmation evaluation.
            mode = ("head_on", "head_on", "crossing", "head_on")[self.v22_episode % 4]
            matched = False
            for attempt in range(1, 25):
                spawn = super()._select_spawn(rng, requested_visible)
                q = self.data.qpos[self.blue_q + 3:self.blue_q + 7]
                blue_yaw = 2.0 * float(np.arctan2(q[3], q[0]))
                toward_red = -float(np.cos(blue_yaw - spawn["bearing"]))
                matched = ((mode == "head_on" and toward_red >= .55)
                           or (mode == "crossing" and abs(toward_red) <= .35))
                if matched:
                    break
            spawn["l5_hard_profile"] = self.l3_hard_profile
            spawn["requested_heading_group"] = mode
            spawn["initial_blue_toward_red_cos"] = toward_red
            spawn["hard_profile_satisfied"] = bool(matched)
            spawn["hard_profile_attempts"] = attempt
            return spawn
        if (self.hard_resampling and self.lesson_stage == 5
                and self.l3_hard_profile in ("l5_capture_approach", "l5_capture_window")):
            original_distance = self.lesson["distance"]
            self.lesson = dict(self.lesson)
            self.lesson["distance"] = self.L3_HARD_PROFILES[self.l3_hard_profile]
            try:
                spawn = super()._select_spawn(rng, requested_visible)
            finally:
                self.lesson["distance"] = original_distance
            spawn["l5_hard_profile"] = self.l3_hard_profile
            spawn["requested_distance_range_m"] = list(self.L3_HARD_PROFILES[self.l3_hard_profile])
            return spawn
        if self.obstacle_specialty == "standard":
            return super()._select_spawn(rng, requested_visible)
        geometry = boxes(self)
        # Sample legal poses using the original reset. Only the distribution of
        # accepted poses changes; all velocities, obstacles and sensor timing are native.
        for attempt in range(1, 33):
            spawn = super()._select_spawn(rng, requested_visible)
            red, blue = spawn["red"], spawn["blue"]
            direct = intersections(red, blue, geometry)
            corridor = intersections(red, blue, geometry, .18)
            if self.obstacle_specialty == "dynamic_capture":
                matched = spawn["distance"] <= 1.55 and not corridor
            else:
                mode = self.v22_episode % 3
                matched = (bool(direct) if mode == 0 else
                           bool(corridor - direct) if mode == 1 else len(corridor) >= 2)
            if matched:
                break
        self.hard_profile = self.obstacle_specialty
        self.hard_profile_satisfied = matched
        self.hard_profile_attempts = attempt
        return spawn

    def reset(self, *, seed=None, options=None):
        mined_seed = None
        if self.contact_seeds and self.fixed_stage == 3:
            episode = self.v22_episode
            if episode % 2 == 0:
                mined_seed = self.contact_seeds[(episode // 2) % len(self.contact_seeds)]
        observation, info = super().reset(seed=mined_seed if mined_seed is not None else seed, options=options)
        self._clear_l6_reward_state()
        self._mark_last_seen(observation)
        self._mark_explored_cell()
        self._initialize_sensor_reward_state(observation)
        self._spin_trace.append((float(self.data.time), self.pose[:2].copy(), 0.0))
        if self.lesson_stage == 6 and self.l6_training_seconds is not None:
            self.cfg["episode_seconds"] = self.l6_training_seconds
        self.spawn_record["episode_seconds"] = float(self.cfg["episode_seconds"])
        self._previous_l4_match_potential = self._l4_match_potential(observation)
        self._previous_distance_m = float(np.linalg.norm(
            self.data.xpos[self.blue_body, :2] - self.data.xpos[self.red_body, :2]))
        if self.spawn_record:
            self.spawn_record["requested_distance_range_m"] = list(map(float, self.lesson["distance"]))
            profile_key = f"l{self.lesson_stage}_hard_profile"
            self.spawn_record[profile_key] = (
                self.l3_hard_profile if self.hard_resampling and self.lesson_stage in (3, 4)
                and self.l3_hard_profile in ("near_dynamic_approach", "dynamic_braking", "head_on_dynamic") else "standard")
            if (self.hard_resampling and self.lesson_stage == 5
                    and self.l3_hard_profile in ("l5_capture_approach", "l5_capture_window", "l5_target_closing")):
                self.spawn_record[profile_key] = self.l3_hard_profile
                self.spawn_record["requested_distance_range_m"] = list(self.L3_HARD_PROFILES[self.l3_hard_profile])
            if self.spawn_record[profile_key] in ("dynamic_braking", "head_on_dynamic"):
                self.spawn_record.update(self.braking_spawn)
            if self.spawn_record.get("l3_hard_profile") == "mined_dynamic_contacts":
                self.spawn_record["mined_training_seed"] = mined_seed
        packet = info.get("sacurr_v22")
        if packet is not None and isinstance(packet.get("spawn_record"), dict):
            packet["spawn_record"].update(
                requested_distance_range_m=self.spawn_record["requested_distance_range_m"],
                **{k:v for k,v in self.spawn_record.items() if k in ("l3_hard_profile", "l4_hard_profile", "l5_hard_profile", "requested_heading_group", "initial_blue_toward_red_cos", "hard_profile_satisfied", "hard_profile_attempts")})
        return observation, info

    def step(self, action):
        hold_before = float(getattr(self, "hold", 0.0))
        obs, reward, terminated, truncated, info = super().step(action)
        if not self.training_reward_enabled:
            return obs, float(reward), terminated, truncated, info
        terms = info.setdefault("reward_terms", {})
        if self.lesson_stage >= 6:
            extra, shaped = self._l6_search_clearance_rewards(obs, terminated, truncated)
            reward = float(reward) + extra
            terms.update(shaped)
        if self.l4_match_potential_scale > 0 and self.lesson_stage == 4:
            # Relative radial velocity from the same fused sensor estimate used
            # by the policy. Positive means closing. A bounded potential rewards
            # entering/staying near a feasible capture-range relative speed; the
            # gamma-consistent difference avoids per-step parking rewards.
            current_phi = (0.0 if terminated or truncated else
                           self._l4_match_potential(obs))
            shaping = (self.l4_match_potential_gamma * current_phi
                       - self._previous_l4_match_potential)
            reward = float(reward) + shaping
            terms["l4_relative_velocity_potential"] = float(shaping)
            info["l4_relative_velocity_potential"] = dict(
                previous_phi=float(self._previous_l4_match_potential),
                current_phi=float(current_phi), shaping=float(shaping),
                scale=float(self.l4_match_potential_scale),
                gamma=float(self.l4_match_potential_gamma), source="40D_fused_observation",
                actor_input_changed=False)
            self._previous_l4_match_potential = current_phi
        if self.l4_ttc_risk_cost_coef > 0 and self.lesson_stage == 4:
            distance = float(info.get("distance", self._previous_distance_m or 0.0))
            dt = float(self.cfg["control_dt"])
            previous = distance if self._previous_distance_m is None else self._previous_distance_m
            radial_closing = (previous - distance) / max(dt, 1e-9)
            self._previous_distance_m = distance
            ttc = ((distance - 0.20) / radial_closing
                   if 0.20 < distance < 0.90 and radial_closing > 1e-6 else float("inf"))
            risk = (max(0.0, (self.l4_ttc_safe_horizon_s - ttc)
                        / self.l4_ttc_safe_horizon_s) ** 2
                    if np.isfinite(ttc) else 0.0)
            cost = -self.l4_ttc_risk_cost_coef * risk
            reward = float(reward) + cost
            terms["l4_ttc_risk"] = float(cost)
            info["l4_ttc_risk"] = dict(distance_m=distance,
                radial_closing_mps=float(radial_closing), ttc_s=(float(ttc) if np.isfinite(ttc) else None),
                horizon_s=self.l4_ttc_safe_horizon_s, coefficient=self.l4_ttc_risk_cost_coef,
                cost=float(cost))
        if self.target_contact_penalty_scale != 1.0 and info.get("outcome") == "target_contact":
            original = float(terms.get("target_contact", 0.0))
            adjusted = original * self.target_contact_penalty_scale
            terms["target_contact"] = adjusted
            reward = float(reward) + adjusted - original
            info["project_autonomy_reward_adjustment"] = dict(
                term="target_contact", original=original, adjusted=adjusted,
                scale=self.target_contact_penalty_scale)
        if (self.l3_capture_terminal_reward_scale != 1.0 and self.lesson_stage == 3
                and info.get("outcome") == "capture"):
            original = float(terms.get("capture", 0.0))
            adjusted = original * self.l3_capture_terminal_reward_scale
            terms["capture"] = adjusted
            reward = float(reward) + adjusted - original
            info["project_autonomy_reward_adjustment"] = dict(
                term="capture", original=original, adjusted=adjusted,
                scale=self.l3_capture_terminal_reward_scale)
        if self.capture_hold_potential_scale > 0 and self.lesson_stage == 3:
            horizon = .30
            phi_before = self.capture_hold_potential_scale * max(0.0, min(1.0, hold_before / horizon))
            hold_after = 0.0 if terminated or truncated else float(getattr(self, "hold", 0.0))
            phi_after = self.capture_hold_potential_scale * max(0.0, min(1.0, hold_after / horizon))
            shaping = self.capture_hold_potential_gamma * phi_after - phi_before
            reward = float(reward) + shaping
            terms["capture_hold_potential"] = float(shaping)
            info["capture_hold_potential"] = dict(phi_before=phi_before, phi_after=phi_after,
                gamma=self.capture_hold_potential_gamma, scale=self.capture_hold_potential_scale)
        if self.capture_valid_step_reward_rate > 0 and self.lesson_stage == 3 and info.get("follow", False):
            bonus = self.capture_valid_step_reward_rate * float(self.cfg["control_dt"])
            reward = float(reward) + bonus
            terms["capture_valid_step"] = float(bonus)
            info["capture_valid_step_reward"] = dict(rate_per_s=self.capture_valid_step_reward_rate,
                control_dt_s=float(self.cfg["control_dt"]), bonus=float(bonus))
        if self.capture_band_risk_cost_coef > 0 and self.lesson_stage == 3 and "distance" in info:
            # Training-only soft cost inside the capture window. It does not change the
            # capture predicate or the action; evaluation disables all wrapper rewards.
            distance = float(info["distance"])
            dt = float(self.cfg["control_dt"])
            penetration = max(0.0, 0.26 - distance)
            cost = -self.capture_band_risk_cost_coef * penetration * penetration * dt
            reward = float(reward) + cost
            terms["capture_band_penetration_risk"] = float(cost)
            info["capture_band_penetration_risk"] = dict(
                boundary_m=0.26, distance_m=distance, penetration_m=penetration,
                coefficient=float(self.capture_band_risk_cost_coef), cost=float(cost))
        return obs, float(reward), terminated, truncated, info

    def _clear_l6_reward_state(self):
        self._last_seen_world = None
        self._last_seen_timestamp = None
        self._last_lost_distance = None
        self._explored_cells = set()
        self._exploration_bonus_total = 0.0
        self._spin_trace = deque()
        self._spin_abs_yaw = 0.0
        self._l6_prev_lidar_phi = None
        self._l6_prev_fused_phi = None
        self._l6_lost_since = None
        self._l6_reacquisition_rewards = 0

    def _fresh_camera_fusion(self, observation):
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        return bool(obs.size == 40 and obs[28] >= 0.5 and obs[36] >= 0.5
                    and np.isfinite(obs[29]) and 0.0 <= float(obs[29]) <= 0.20
                    and np.isfinite(obs[37]) and 0.0 <= float(obs[37]) <= 0.20
                    and np.all(np.isfinite(obs[24:26])))

    def _lidar_clearance_phi(self, observation):
        """Bounded obstacle-risk potential from the real scan, never geom truth."""
        scan = self.scan
        if scan is None or float(self.data.time) - float(scan.time) > 0.20:
            return None
        ranges = np.asarray(scan.ranges, dtype=float).copy()
        angles = np.asarray(scan.angles, dtype=float)
        valid = np.isfinite(ranges) & (ranges > 0.0) & (ranges < float(scan.max_range))
        # If a fresh fused target return is identifiable, omit only the small
        # sensor-space cluster around that measured target so capture approach
        # is not trained as obstacle repulsion.
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if self._fresh_camera_fusion(obs):
            target_rel = np.asarray(obs[24:26], dtype=float) - np.asarray(scan.origin, dtype=float)
            target_range = float(np.linalg.norm(target_rel))
            target_bearing = float(np.arctan2(target_rel[1], target_rel[0]))
            delta = np.arctan2(np.sin(angles-target_bearing), np.cos(angles-target_bearing))
            target_echo = (np.abs(delta) <= 0.11) & (np.abs(ranges-target_range) <= 0.22)
            valid &= ~target_echo
        if not np.any(valid):
            return None
        shell = np.asarray(self.model.geom("red_shell").size[:2], dtype=float)
        body_radius = float(np.hypot(shell[0], shell[1]))
        clearance = max(0.0, float(np.min(ranges[valid])) - body_radius)
        margin = float(self.l6_reward_config["lidar_clearance_margin_m"])
        risk = float(np.clip((margin-clearance)/margin, 0.0, 1.0))
        return -(risk*risk)

    def _initialize_sensor_reward_state(self, observation):
        self._l6_prev_lidar_phi = self._lidar_clearance_phi(observation)
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if self._fresh_camera_fusion(obs):
            self._l6_prev_fused_phi = -min(float(np.linalg.norm(obs[24:26])), 2.5)
            self._l6_lost_since = None
        else:
            self._l6_prev_fused_phi = None
            self._l6_lost_since = float(self.data.time)

    def _mark_last_seen(self, observation):
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        if obs.size >= 40 and bool(obs[28]) and self.fusion.position is not None:
            self._last_seen_world = np.asarray(self.fusion.position, dtype=float).copy()
            self._last_seen_timestamp = float(self.fusion.timestamp)

    def _mark_explored_cell(self):
        size = float(self.l6_reward_config["exploration_cell_size_m"])
        half = float(self.cfg["arena_half"])
        xy = np.asarray(self.pose[:2], dtype=float)
        cell = tuple(np.floor((xy + half) / size).astype(int))
        if cell in self._explored_cells:
            return False
        self._explored_cells.add(cell)
        return True

    def _l6_search_clearance_rewards(self, observation, terminated, truncated):
        """Small training-only shaping from sensor history, odometry and lidar.

        No reward term changes the Actor observation or replaces its action.
        The lost-target goal is the last *fused sensor estimate*, never blue truth.
        The obstacle clearance uses the real red shell's circumscribed radius so
        the full body remains covered while it rotates near square corners.
        """
        cfg = self.l6_reward_config
        obs = np.asarray(observation, dtype=np.float32).reshape(-1)
        camera_valid = bool(obs.size >= 40 and obs[36] >= 0.5)
        fusion_valid = bool(obs.size >= 29 and obs[28] >= 0.5)
        self._mark_last_seen(obs)
        reward = 0.0
        terms = {
            "exploration_novelty": 0.0,
            "last_seen_progress": 0.0,
            "geometric_obstacle_repulsion": 0.0,
            "in_place_spin_penalty": 0.0,
            "lidar_clearance_potential": 0.0,
            "fused_approach_potential": 0.0,
            "sensor_reacquisition_event": 0.0,
        }

        # Reward one-time entry into a new 30 cm cell only while the camera has
        # no target detection. Repeated spinning inside a cell earns nothing.
        if not camera_valid:
            new_cell = self._mark_explored_cell()
            coef = float(cfg["exploration_novelty_reward_per_cell"])
            cap = float(cfg["exploration_bonus_cap_per_episode"])
            if new_cell and coef > 0 and self._exploration_bonus_total + coef <= cap + 1e-12:
                terms["exploration_novelty"] = coef
                self._exploration_bonus_total += coef
                reward += coef

        # A short-lived distance-progress signal points toward the most recent
        # sensor-derived fused target location after visual loss. Its baseline
        # is initialized on loss, so merely stopping near the point earns zero.
        guide_coef = float(cfg["last_seen_progress_reward_per_m"])
        if (not camera_valid and self._last_seen_world is not None
                and self._last_seen_timestamp is not None and guide_coef > 0):
            now = float(self.data.time)
            age = max(0.0, now - self._last_seen_timestamp)
            ttl = float(cfg["last_seen_guidance_ttl_s"])
            if age <= ttl:
                distance = float(np.linalg.norm(np.asarray(self.pose[:2]) - self._last_seen_world))
                if self._last_lost_distance is None:
                    self._last_lost_distance = distance
                else:
                    max_step = float(self.cfg["red"]["v_max"]) * float(self.cfg["control_dt"])
                    progress = float(np.clip(self._last_lost_distance - distance, -max_step, max_step))
                    freshness = max(0.0, 1.0 - age / ttl)
                    terms["last_seen_progress"] = guide_coef * progress * freshness
                    reward += terms["last_seen_progress"]
                    self._last_lost_distance = distance
            else:
                self._last_lost_distance = None
        else:
            self._last_lost_distance = None

        # Lidar distances are relative to the red base after motion compensation.
        # Subtract the physical shell's circumscribed radius (orientation-invariant
        # swept envelope), not just a point-robot margin.
        obstacle_coef = float(cfg["geometric_obstacle_cost_per_step"])
        if obstacle_coef > 0 and self.scan is not None:
            ranges = np.asarray(self.scan.ranges, dtype=float)
            finite = ranges[np.isfinite(ranges) & (ranges > 0)]
            if finite.size:
                shell = np.asarray(self.model.geom("red_shell").size[:2], dtype=float)
                body_radius = float(np.hypot(shell[0], shell[1]))
                clearance = float(np.min(finite) - body_radius)
                margin = float(cfg["geometric_clearance_margin_m"])
                penetration = max(0.0, margin - clearance)
                ratio = min(1.0, penetration / margin)
                terms["geometric_obstacle_repulsion"] = -obstacle_coef * ratio * ratio
                reward += terms["geometric_obstacle_repulsion"]

        # Candidate A: gamma-consistent potential difference on the nearest
        # measured scan clearance after subtracting the locked red footprint.
        # It has no action override and is disabled unless explicitly selected.
        lidar_coef = float(cfg["lidar_clearance_potential_coef"])
        if lidar_coef > 0:
            phi = self._lidar_clearance_phi(obs)
            if phi is not None:
                if self._l6_prev_lidar_phi is not None:
                    shaping = lidar_coef * (0.99 * phi - self._l6_prev_lidar_phi)
                    terms["lidar_clearance_potential"] = float(shaping)
                    reward += float(shaping)
                self._l6_prev_lidar_phi = phi
            else:
                self._l6_prev_lidar_phi = None

        # Candidate B: bounded sensor-distance potential plus a capped event
        # after a real camera+fusion outage. The actor input and action remain
        # unchanged; this uses no simulator target state.
        approach_coef = float(cfg["fused_approach_potential_coef"])
        event_coef = float(cfg["reacquisition_event_reward"])
        now = float(self.data.time)
        fresh = self._fresh_camera_fusion(obs)
        if fresh:
            if self._l6_lost_since is not None:
                lost_for = max(0.0, now - float(self._l6_lost_since))
                cap = int(cfg["reacquisition_event_cap"])
                if (event_coef > 0 and lost_for >= float(cfg["reacquisition_min_loss_s"])
                        and self._l6_reacquisition_rewards < cap):
                    terms["sensor_reacquisition_event"] = event_coef
                    reward += event_coef
                    self._l6_reacquisition_rewards += 1
            self._l6_lost_since = None
            if approach_coef > 0:
                phi = -min(float(np.linalg.norm(obs[24:26])), 2.5)
                if self._l6_prev_fused_phi is not None:
                    shaping = approach_coef * (0.99 * phi - self._l6_prev_fused_phi)
                    terms["fused_approach_potential"] = float(shaping)
                    reward += float(shaping)
                self._l6_prev_fused_phi = phi
        elif self._l6_lost_since is None:
            self._l6_lost_since = now

        # Detect sustained rotation with little odometric translation over a
        # short window. This penalizes spinning in place, not normal cornering.
        spin_coef = float(cfg["in_place_spin_cost_per_step"])
        if spin_coef > 0:
            dt = float(self.cfg["control_dt"])
            self._spin_abs_yaw += abs(float(self.measured[1])) * dt
            self._spin_trace.append((float(self.data.time), self.pose[:2].copy(), self._spin_abs_yaw))
            cutoff = float(self.data.time) - float(cfg["spin_window_s"])
            while len(self._spin_trace) > 2 and self._spin_trace[1][0] <= cutoff:
                self._spin_trace.popleft()
            if len(self._spin_trace) >= 2:
                old_t, old_xy, old_yaw = self._spin_trace[0]
                duration = float(self.data.time) - old_t
                translation = float(np.linalg.norm(self.pose[:2] - old_xy))
                yaw = self._spin_abs_yaw - old_yaw
                if duration >= 0.35 and yaw >= float(cfg["spin_min_yaw_rad"]):
                    displacement_limit = float(cfg["spin_max_translation_m"])
                    rotation_factor = min(1.0, (yaw - float(cfg["spin_min_yaw_rad"])) / 1.25)
                    translation_factor = max(0.0, min(1.0, (displacement_limit - translation)
                                                     / displacement_limit))
                    terms["in_place_spin_penalty"] = -spin_coef * rotation_factor * translation_factor
                    reward += terms["in_place_spin_penalty"]
        return float(reward), terms

    def _l4_match_potential(self, observation):
        obs = np.asarray(observation, dtype=float).reshape(-1)
        if (obs.size != 40 or not bool(obs[28]) or not np.all(np.isfinite(obs[24:30]))):
            return 0.0
        xy = obs[24:26]
        rel_v = obs[26:28]
        distance = float(np.linalg.norm(xy))
        age = max(0.0, float(obs[29]))
        if distance <= 0.20 or distance >= 0.90:
            return 0.0
        closing = -float(np.dot(xy, rel_v)) / max(distance, 1e-6)
        # Capture requires positive progress and <=0.25 m/s radial closing.
        # Center the shaping target in that feasible band, with smooth tails.
        speed_quality = float(np.exp(-0.5 * ((closing - 0.12) / 0.12) ** 2))
        distance_quality = float(np.exp(-0.5 * ((distance - 0.30) / 0.18) ** 2))
        age_quality = float(np.exp(-age / 0.25))
        return float(self.l4_match_potential_scale * speed_quality * distance_quality * age_quality)

