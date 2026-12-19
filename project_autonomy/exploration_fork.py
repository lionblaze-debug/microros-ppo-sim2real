"""Training-only PPO forks from a paired, deployable checkpoint."""

import copy
import math

import torch
from stable_baselines3.common.distributions import StateDependentNoiseDistribution


def fork_policy(source, env, mode, seed):
    use_sde = mode == "gsde"
    reset_head = mode == "reset-head"
    if not use_sde and not reset_head:
        raise ValueError(f"Unknown exploration fork {mode}")
    if source.use_sde and use_sde:
        return source, {"mode": mode, "migrated": False}
    if type(source.policy).__name__ != "ActorCriticPolicy" or source.policy.squash_output:
        raise ValueError("Exploration fork requires the original unsquashed Actor")

    policy_kwargs = copy.deepcopy(source.policy_kwargs)
    if use_sde:
        # A unit-scale latent with roughly half its energy active gives
        # marginal initial noise around 0.55 per normalized action axis.
        width = source.policy.mlp_extractor.latent_dim_pi
        policy_kwargs["log_std_init"] = math.log(0.55 / math.sqrt(width / 2))
    target = type(source)(
        source.policy_class, env, device="cpu", seed=seed, policy_kwargs=policy_kwargs,
        use_sde=use_sde, sde_sample_freq=4 if use_sde else -1,
        learning_rate=source.learning_rate, n_steps=source.n_steps,
        batch_size=source.batch_size, n_epochs=source.n_epochs,
        gamma=source.gamma, gae_lambda=source.gae_lambda, clip_range=source.clip_range,
        clip_range_vf=source.clip_range_vf, normalize_advantage=source.normalize_advantage,
        ent_coef=source.ent_coef, vf_coef=source.vf_coef,
        max_grad_norm=source.max_grad_norm, target_kl=source.target_kl,
    )
    excluded = {"log_std"}
    if reset_head:
        excluded.update(("action_net.weight", "action_net.bias"))
    old_parameters = dict(source.policy.named_parameters())
    new_parameters = dict(target.policy.named_parameters())
    target.policy.load_state_dict(
        {name: value for name, value in source.policy.state_dict().items() if name not in excluded},
        strict=False,
    )
    for name, parameter in new_parameters.items():
        if name not in excluded:
            moments = source.policy.optimizer.state.get(old_parameters[name])
            if moments:
                target.policy.optimizer.state[parameter] = copy.deepcopy(moments)
    target.num_timesteps = source.num_timesteps
    target._n_updates = source._n_updates
    if use_sde and not isinstance(target.policy.action_dist, StateDependentNoiseDistribution):
        raise RuntimeError("SB3 did not construct a native gSDE distribution")
    return target, {"mode": mode, "migrated": True, "reset_parameters": sorted(excluded)}
