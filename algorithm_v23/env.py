"""Reward-only collision cost wrapper; no action or observation intervention."""
from __future__ import annotations

import copy

import numpy as np

from algorithm_v22.env import SACurrPPOEnv


PPO_COLLISION_OUTCOMES = frozenset({"red_collision", "target_contact"})


def apply_collision_cost(reward: float, info: dict, penalty: float, already_charged: bool = False):
    """Subtract one episode-terminal PPO collision cost and return auditable terms."""
    outcome = str(info.get("outcome", "") or "")
    charge = float(penalty) if outcome in PPO_COLLISION_OUTCOMES and not already_charged else 0.0
    terms = dict(info.get("reward_terms", {}))
    terms["adaptive_collision"] = -charge
    new_info = dict(info)
    new_info["reward_terms"] = terms
    return float(reward) - charge, new_info, bool(already_charged or charge > 0.0), charge


class CollisionCostEnv(SACurrPPOEnv):
    """SACurr-PPO task wrapper with a bounded, per-episode terminal collision cost."""

    def __init__(self, *, collision_lambda: float = 0.0, sensor_risk_weight: float = 0.0, **kwargs):
        self.collision_lambda = 0.0
        self.collision_cost_charged = False
        self.sensor_risk_weight = float(sensor_risk_weight)
        if not 0.0 <= self.sensor_risk_weight <= 0.05:
            raise ValueError("sensor risk reward weight must be within [0, 0.05]")
        self._risk_observation = None
        self.set_collision_lambda(collision_lambda)
        super().__init__(**kwargs)

    def set_collision_lambda(self, value):
        value = float(value)
        if not 0.0 <= value <= 1.5:
            raise ValueError(f"collision lambda outside locked v2.3 range [0, 1.5]: {value}")
        self.collision_lambda = value
        return value

    def get_collision_lambda(self):
        return float(self.collision_lambda)

    def reset(self, *, seed=None, options=None):
        self.collision_cost_charged = False
        obs, info = super().reset(seed=seed, options=options)
        self._risk_observation = obs.copy()
        return obs, info

    @staticmethod
    def _angle_difference(a, b):
        return float(np.arctan2(np.sin(a-b), np.cos(a-b)))

    def sensor_risk_score(self, obs):
        """Sensor-only stopping-envelope risk; diagnostic/reward only, never an action shield.

        Uses the v1.3 simulation-identified stopping envelope and the current
        hardware scan/odom/target fields. A missing/stale scan is unknown and is
        charged in proportion to measured motion rather than treated as clear.
        """
        speed = float(obs[30]) if len(obs) >= 34 else 0.0
        omega = float(obs[31]) if len(obs) >= 34 else 0.0
        scan = getattr(self, "scan", None)
        now = float(getattr(self, "tick", 0) * getattr(self, "dt", 0.0))
        if scan is None:
            age = None
            scan_fresh = False
        else:
            age = max(0.0, now - float(scan.time))
            max_age = float(self.hw["fusion"].get("max_scan_age_s", 0.22))
            scan_fresh = bool(np.isfinite(age) and age <= max_age)
        if not scan_fresh:
            motion = min(1.0, abs(speed) / 0.48 + abs(omega) / 3.0)
            return dict(score=motion, scan_fresh=False, scan_age_s=age,
                        valid_sector_count=0, masked_target_sectors=0,
                        minimum_footprint_clearance_m=None, maximum_risk=motion,
                        source="stale_or_missing_sensor_unknown")

        ranges = np.asarray(scan.ranges, dtype=np.float64)
        angles = np.asarray(scan.angles, dtype=np.float64)
        if ranges.shape != angles.shape or ranges.size == 0:
            return dict(score=1.0, scan_fresh=False, scan_age_s=age,
                        valid_sector_count=0, masked_target_sectors=0,
                        minimum_footprint_clearance_m=None, maximum_risk=1.0,
                        source="invalid_scan_shape_unknown")
        bins = np.floor((angles + np.pi) * (24.0 / (2.0*np.pi))).astype(int).clip(0, 23)
        sector_ranges = np.full(24, float(scan.max_range), dtype=np.float64)
        valid_rays = np.isfinite(ranges) & (ranges > 0.0) & (ranges <= float(scan.max_range))
        if np.any(valid_rays):
            np.minimum.at(sector_ranges, bins[valid_rays], ranges[valid_rays])
        coverage = int(np.unique(bins[valid_rays]).size)
        if coverage < 12:
            motion = min(1.0, abs(speed) / 0.48 + abs(omega) / 3.0)
            return dict(score=motion, scan_fresh=False, scan_age_s=float(age),
                        valid_sector_count=coverage, masked_target_sectors=0,
                        minimum_footprint_clearance_m=None, maximum_risk=motion,
                        source="partial_scan_coverage_unknown")
        sector_angles = -np.pi + (np.arange(24) + 0.5) * (2.0*np.pi/24.0)

        # Mask only the narrow sensor-observed target direction when camera or
        # fusion is fresh. This avoids treating a legal target approach as an
        # obstacle; no object ID or simulator target pose is read.
        masked = np.zeros(24, dtype=bool)
        camera_fresh = bool(obs[36] > 0.5 and obs[37] <= 0.20)
        fusion_fresh = bool(obs[28] > 0.5 and obs[29] <= 0.20)
        if camera_fresh:
            target_bearing = float(np.arctan2(obs[34], obs[35]))
            masked |= np.abs(np.asarray([self._angle_difference(a, target_bearing)
                                         for a in sector_angles])) <= np.radians(8.0)
        elif fusion_fresh:
            target_bearing = float(np.arctan2(obs[25], obs[24]))
            target_range = float(np.hypot(obs[24], obs[25]))
            delta = np.abs(np.asarray([self._angle_difference(a, target_bearing)
                                       for a in sector_angles]))
            masked |= (delta <= np.radians(8.0)) & (np.abs(sector_ranges-target_range) <= 0.14)

        # CAD/model footprint half dimensions from the locked v1.3 safety
        # config. The measured simulator stopping envelope is d=.16|v|+.16v^2;
        # add current scan age, one policy horizon, margin and rotation sweep.
        half_length, half_width = 0.102, 0.078
        margin, policy_horizon, age_inflation = 0.016, 0.05, 0.08
        max_age = float(self.hw["fusion"].get("max_scan_age_s", 0.22))
        age = min(float(age), max_age)
        radius = float(np.hypot(half_length, half_width))
        risks, footprint_clearances = [], []
        for index, (distance, theta) in enumerate(zip(sector_ranges, sector_angles)):
            if masked[index] or distance >= float(scan.max_range):
                continue
            projected_speed = max(0.0, speed*np.cos(theta))
            rotational_sweep = radius * abs(omega) * (0.25 + policy_horizon + age)
            stopping = 0.16*projected_speed + 0.16*projected_speed*projected_speed
            delay = projected_speed * (policy_horizon + age)
            required = stopping + delay + margin + age_inflation*age + rotational_sweep
            support = half_length*abs(np.cos(theta)) + half_width*abs(np.sin(theta))
            clearance = float(distance - support)
            footprint_clearances.append(clearance)
            if required <= 0.020:
                continue
            risks.append(float(np.clip((required-clearance)/required, 0.0, 1.0)))
        score = max(risks, default=0.0)
        return dict(score=float(score), scan_fresh=True, scan_age_s=float(age),
                    valid_sector_count=coverage,
                    masked_target_sectors=int(masked.sum()),
                    minimum_footprint_clearance_m=(min(footprint_clearances)
                        if footprint_clearances else None), maximum_risk=float(score),
                    source="lidar_odom_braking_envelope")

    def step(self, action):
        risk = self.sensor_risk_score(self._risk_observation) if self.sensor_risk_weight else None
        obs, reward, terminated, truncated, info = super().step(action)
        reward, info, self.collision_cost_charged, cost = apply_collision_cost(
            reward, info, self.collision_lambda, self.collision_cost_charged)
        risk_cost = self.sensor_risk_weight * float(risk["score"]) if risk is not None else 0.0
        reward -= risk_cost
        terms = dict(info.get("reward_terms", {}))
        terms["sensor_risk"] = -risk_cost
        info["reward_terms"] = terms
        info["sacurr_v23"] = dict(
            collision_lambda=float(self.collision_lambda),
            adaptive_collision_cost=float(cost),
            sensor_risk_weight=float(self.sensor_risk_weight),
            sensor_risk_cost=float(risk_cost),
            sensor_risk_score=float(risk["score"]) if risk is not None else 0.0,
            sensor_risk_diagnostics=risk,
            collision_cost_charged=bool(self.collision_cost_charged),
            active_stage=int(info.get("sacurr_v22", {}).get("active_stage", -1)),
        )
        self._risk_observation = obs.copy()
        return obs, reward, terminated, truncated, info

