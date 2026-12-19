"""PPO policy for the clipped-action distribution induced by a diagonal Gaussian.

The action interface remains the hardware-locked normalized Box [-1, 1]^2.
Samples are censored at the bounds, and the boundary likelihood is the Gaussian
tail mass. This matches the action actually passed to the environment while
preserving the original deterministic mapping clip(mean, -1, 1).
"""
from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.policies import ActorCriticPolicy


class CensoredDiagGaussianDistribution(DiagGaussianDistribution):
    """Pushforward of a diagonal Gaussian through elementwise clipping."""

    def __init__(self, action_dim: int):
        super().__init__(action_dim)
        self.last_raw_actions: torch.Tensor | None = None

    def sample(self) -> torch.Tensor:
        raw = self.distribution.sample()
        self.last_raw_actions = raw
        return raw.clamp(-1.0, 1.0)

    def mode(self) -> torch.Tensor:
        raw = self.distribution.mean
        self.last_raw_actions = raw
        return raw.clamp(-1.0, 1.0)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("call proba_distribution before log_prob")
        mean = self.distribution.mean
        std = self.distribution.stddev
        interior_log_prob = self.distribution.log_prob(actions)
        # P(clip(Z)=+1) = P(Z >= 1); P(clip(Z)=-1) = P(Z <= -1).
        upper_log_mass = torch.special.log_ndtr((mean - 1.0) / std)
        lower_log_mass = torch.special.log_ndtr((-1.0 - mean) / std)
        component_log_prob = torch.where(
            actions >= 1.0,
            upper_log_mass,
            torch.where(actions <= -1.0, lower_log_mass, interior_log_prob),
        )
        return component_log_prob.sum(dim=1)

    def entropy(self) -> None:
        # PPO uses a Monte Carlo self-information estimate from sampled clipped
        # actions, which includes the boundary tail masses above.
        return None


class CensoredPPOPolicy(ActorCriticPolicy):
    """ActorCriticPolicy whose sampled action and PPO likelihood share clipping."""

    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        if not isinstance(action_space, spaces.Box):
            raise TypeError("CensoredPPOPolicy requires a continuous Box action space")
        low = np.asarray(action_space.low, dtype=np.float64)
        high = np.asarray(action_space.high, dtype=np.float64)
        if low.shape != high.shape or not np.allclose(low, -1.0) or not np.allclose(high, 1.0):
            raise ValueError("the locked PPO action space must be normalized to [-1, 1]")
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        if self.use_sde:
            raise ValueError("CensoredPPOPolicy uses a diagonal Gaussian, not gSDE")
        self.action_dist = CensoredDiagGaussianDistribution(get_action_dim(action_space))
