"""Standard PPO with an optional frozen pure-PPO reference-policy KL term.

The reference policy never acts in the environment. The clipped PPO objective,
rollout actions, log probabilities, value loss, and optimizer remain SB3 PPO.
"""
from __future__ import annotations

import os
import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from torch.distributions import kl_divergence


class ReferenceKLPPO(PPO):
    def __init__(self, *args, reference_kl_coef: float = 0.0, action_mean_penalty_coef: float = 0.0,
                 auxiliary_coef: float = 0.0, **kwargs):
        self.reference_kl_coef = float(reference_kl_coef)
        self.action_mean_penalty_coef = float(action_mean_penalty_coef)
        self.auxiliary_coef = float(auxiliary_coef)
        self.reference_kl_checkpoint = None
        self._reference_policy = None
        super().__init__(*args, **kwargs)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_reference_policy"]

    def train(self) -> None:
        if self.reference_kl_coef > 0 and self._reference_policy is None:
            raise RuntimeError("positive reference_kl_coef requires an attached frozen PPO policy")
        if self.action_mean_penalty_coef > 0:
            if not isinstance(self.action_space, spaces.Box):
                raise TypeError("action-mean bound penalty is defined only for continuous Box actions")
            if not (np.allclose(self.action_space.low, -1.0) and np.allclose(self.action_space.high, 1.0)):
                raise ValueError("action-mean bound penalty expects the locked normalized [-1,1] action box")
        if not np.isfinite(self.auxiliary_coef) or self.auxiliary_coef < 0:
            raise ValueError("auxiliary_coef must be finite and nonnegative")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses, pg_losses, value_losses = [], [], []
        clip_fractions, reference_kls, mean_penalties, mean_overbounds, auxiliary_losses = [], [], [], [], []
        continue_training = True
        gradient_audit = None
        audit_observations = None
        audit_before = None
        audit_specialty = os.environ.get("PROJECT_AUTONOMY_OBSTACLE_SPECIALTIES") == "1"
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = -th.min(
                    advantages * ratio,
                    advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range),
                ).mean()
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())
                entropy_loss = (-th.mean(-log_prob) if entropy is None else -th.mean(entropy))
                entropy_losses.append(entropy_loss.item())

                reference_kl = th.zeros((), device=rollout_data.actions.device)
                action_mean_penalty = th.zeros((), device=rollout_data.actions.device)
                auxiliary_loss = th.zeros((), device=rollout_data.actions.device)
                current_dist = None
                if self.reference_kl_coef > 0 or self.action_mean_penalty_coef > 0:
                    current_dist = self.policy.get_distribution(rollout_data.observations).distribution
                if self.reference_kl_coef > 0:
                    with th.no_grad():
                        reference_obs = (rollout_data.observations["actor"]
                                         if isinstance(rollout_data.observations, dict)
                                         else rollout_data.observations)
                        ref_dist = self._reference_policy.get_distribution(reference_obs).distribution
                    if not isinstance(current_dist, th.distributions.Normal) or not isinstance(
                            ref_dist, th.distributions.Normal):
                        raise TypeError("reference KL currently requires the locked diagonal-Gaussian PPO")
                    reference_kl = kl_divergence(ref_dist, current_dist).sum(dim=-1).mean()
                    if not th.isfinite(reference_kl):
                        raise FloatingPointError("non-finite reference-policy KL")
                    reference_kls.append(float(reference_kl.detach().cpu()))
                if self.action_mean_penalty_coef > 0:
                    if not isinstance(current_dist, th.distributions.Normal):
                        raise TypeError("action-mean bound penalty requires a diagonal Gaussian policy")
                    overflow = F.relu(th.abs(current_dist.mean) - 1.0)
                    action_mean_penalty = th.square(overflow).mean()
                    if not th.isfinite(action_mean_penalty):
                        raise FloatingPointError("non-finite action-mean bound penalty")
                    mean_penalties.append(float(action_mean_penalty.detach().cpu()))
                    mean_overbounds.append(float((overflow > 0).float().mean().detach().cpu()))

                if self.auxiliary_coef > 0:
                    if not isinstance(rollout_data.observations, dict) or "critic" not in rollout_data.observations:
                        raise RuntimeError("auxiliary loss requires paired causal training labels")
                    if not hasattr(self.policy, "auxiliary_prediction"):
                        raise RuntimeError("auxiliary_coef requires a removable auxiliary prediction head")
                    critic_labels = rollout_data.observations["critic"]
                    target_scale = th.as_tensor([2.43, 2.43, 0.60, 0.60, 0.60],
                                                dtype=critic_labels.dtype, device=critic_labels.device)
                    prediction = self.policy.auxiliary_prediction(rollout_data.observations)
                    auxiliary_loss = F.smooth_l1_loss(prediction, critic_labels[:, :5] / target_scale)
                    if not th.isfinite(auxiliary_loss):
                        raise FloatingPointError("non-finite auxiliary prediction loss")
                    auxiliary_losses.append(float(auxiliary_loss.detach().cpu()))

                loss = (policy_loss + self.ent_coef * entropy_loss
                        + self.vf_coef * value_loss
                        + self.reference_kl_coef * reference_kl
                        + self.action_mean_penalty_coef * action_mean_penalty
                        + self.auxiliary_coef * auxiliary_loss)
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break
                self.policy.optimizer.zero_grad()
                if gradient_audit is None and self.reference_kl_coef > 0 and audit_specialty:
                    actor = (*self.policy.mlp_extractor.policy_net.parameters(),
                             *self.policy.action_net.parameters(), self.policy.log_std)
                    ppo_grad = th.autograd.grad(policy_loss, actor, retain_graph=True)
                    kl_grad = th.autograd.grad(self.reference_kl_coef * reference_kl, actor, retain_graph=True)
                    ppo_flat = th.cat([g.flatten() for g in ppo_grad])
                    kl_flat = th.cat([g.flatten() for g in kl_grad])
                    gradient_audit = {
                        "actor_ppo_grad_norm": ppo_flat.norm().item(),
                        "actor_reference_kl_grad_norm": kl_flat.norm().item(),
                        "actor_kl_cosine": F.cosine_similarity(ppo_flat, kl_flat, dim=0).item(),
                    }
                if audit_before is None and audit_specialty and self._vec_normalize_env is not None:
                    raw_obs = self._vec_normalize_env.unnormalize_obs(
                        rollout_data.observations.detach().cpu().numpy())
                    distance = np.linalg.norm(raw_obs[:, 24:26], axis=1)
                    closing = -(raw_obs[:, 24:26] * raw_obs[:, 26:28]).sum(axis=1) / np.maximum(distance, 1e-9)
                    near_closing = (raw_obs[:, 28] > .5) & (distance < .65) & (closing > .22)
                    if np.any(near_closing):
                        audit_observations = rollout_data.observations[near_closing]
                        audit_before = self._forward_action_audit(audit_observations)
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())
        self.logger.record("train/reference_kl", np.mean(reference_kls) if reference_kls else 0.0)
        self.logger.record("train/reference_kl_coef", self.reference_kl_coef)
        for key, value in (gradient_audit or {}).items():
            self.logger.record(f"train/{key}", value)
        if audit_before is not None:
            audit_after = self._forward_action_audit(audit_observations)
            for key, value in audit_before.items():
                self.logger.record(f"train/near_closing_{key}_before", value)
                self.logger.record(f"train/near_closing_{key}_after", audit_after[key])
            self.logger.record("train/near_closing_audit_samples", len(audit_observations))
        self.logger.record("train/action_mean_bound_penalty", np.mean(mean_penalties) if mean_penalties else 0.0)
        self.logger.record("train/action_mean_out_of_bounds_fraction", np.mean(mean_overbounds) if mean_overbounds else 0.0)
        self.logger.record("train/action_mean_penalty_coef", self.action_mean_penalty_coef)
        self.logger.record("train/auxiliary_prediction_loss", np.mean(auxiliary_losses) if auxiliary_losses else 0.0)
        self.logger.record("train/auxiliary_coef", self.auxiliary_coef)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

    @th.no_grad()
    def _forward_action_audit(self, observations):
        distribution = self.policy.get_distribution(observations).distribution
        mean = distribution.mean[:, 0]
        std = distribution.stddev[:, 0]
        forward = th.distributions.Normal(mean, std)
        return {
            "forward_mean": mean.mean().item(),
            "clipped_forward_mean": mean.clamp(-1., 1.).mean().item(),
            "high_forward_probability": (1. - forward.cdf(th.full_like(mean, .625))).mean().item(),
        }
