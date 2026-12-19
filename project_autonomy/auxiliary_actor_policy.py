"""PPO policy with a removable training-only privileged prediction head.

The deployable Actor is the original 40->128->128->2 MLP. The extra Dict key is
used only as an auxiliary regression target by the PPO trainer; neither the
Actor nor the ordinary value function reads it.
"""
from __future__ import annotations
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from gymnasium import spaces

from project_autonomy.asymmetric_ppo import ActorOnlyFeatures


class AuxiliaryActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, auxiliary_dim: int = 5, **kwargs):
        if not isinstance(kwargs.get("observation_space", args[0] if args else None), spaces.Dict):
            raise TypeError("auxiliary PPO training requires Dict(actor, critic-labels) observations")
        kwargs["features_extractor_class"] = ActorOnlyFeatures
        kwargs["features_extractor_kwargs"] = {}
        kwargs["share_features_extractor"] = True
        self.auxiliary_dim = int(auxiliary_dim)
        super().__init__(*args, **kwargs)
        latent_dim = int(self.mlp_extractor.latent_dim_pi)
        self.auxiliary_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.Tanh(), nn.Linear(64, self.auxiliary_dim))
        # Keep a single Adam group and identical PPO optimizer settings.
        self.optimizer.param_groups[0]["params"].extend(list(self.auxiliary_head.parameters()))

    def auxiliary_prediction(self, observations):
        features = self.extract_features(observations)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self.auxiliary_head(latent_pi)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data["auxiliary_dim"] = self.auxiliary_dim
        return data
