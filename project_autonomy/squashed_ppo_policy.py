"""Bounded Gaussian PPO policy for the locked normalized continuous action space.

Standard SB3 PPO samples an unbounded diagonal Gaussian for Box actions.  Its
rollout collector clips those samples for execution but stores the unclipped
samples and their log probabilities.  This policy uses a tanh-transformed
diagonal Gaussian so sampled, stored, and executed actions share one bounded
distribution.  The environment action interface remains the same [-1, 1]^2.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.policies import ActorCriticPolicy


class SquashedPPOPolicy(ActorCriticPolicy):
    """ActorCriticPolicy with tanh-squashed Gaussian actions for PPO."""

    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        if not isinstance(action_space, spaces.Box):
            raise TypeError("SquashedPPOPolicy requires a continuous Box action space")
        low = np.asarray(action_space.low, dtype=np.float64)
        high = np.asarray(action_space.high, dtype=np.float64)
        if low.shape != high.shape or not np.allclose(low, -1.0) or not np.allclose(high, 1.0):
            raise ValueError("the locked PPO action space must be normalized to [-1, 1]")
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        if self.use_sde:
            raise ValueError("SquashedPPOPolicy uses a diagonal Gaussian, not gSDE")
        # Both distributions expose the same mean/log_std parameterization, so
        # the existing PPO actor, critic, and optimizer state remain compatible.
        self.action_dist = SquashedDiagGaussianDistribution(get_action_dim(action_space))
        # SB3 then unscales the already bounded output to the Box range. For the
        # locked [-1, 1] range this is an identity map, while preventing clipping.
        self._squash_output = True
