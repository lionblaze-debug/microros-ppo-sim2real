"""PPO with a separate terminal-collision cost critic and adaptive Lagrangian weight.

The Actor remains the ordinary 40D -> 2D Full-Action PPO policy. The cost is an
episode-terminal diagnostic from the environment; it never changes observations,
actions, task physics, the base reward or capture/collision rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F

from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.vec_env import VecEnv
from gymnasium import spaces


@dataclass
class CostRolloutSamples:
    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    cost_advantages: th.Tensor
    cost_returns: th.Tensor


class CostCriticActorCriticPolicy(ActorCriticPolicy):
    """Unchanged Gaussian PPO Actor plus one scalar cost-value head."""

    def _build(self, lr_schedule: Schedule) -> None:
        super()._build(lr_schedule)
        self.cost_value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        # Start from the neutral expected-cost estimate.  This avoids injecting
        # random cost advantages before the separate critic sees terminal data.
        nn.init.zeros_(self.cost_value_net.weight)
        nn.init.zeros_(self.cost_value_net.bias)
        base_group = self.optimizer.param_groups[0]
        extra_group = {k: v for k, v in base_group.items() if k not in ("params", "initial_lr")}
        extra_group["params"] = list(self.cost_value_net.parameters())
        self.optimizer.add_param_group(extra_group)

    def predict_cost_values(self, obs: th.Tensor) -> th.Tensor:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_vf = self.mlp_extractor.forward_critic(features)
        else:
            _pi_features, vf_features = features
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        return self.cost_value_net(latent_vf)


class CostRolloutBuffer(RolloutBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = (self.buffer_size, self.n_envs)
        self.costs = np.zeros(shape, dtype=np.float32)
        self.cost_values = np.zeros(shape, dtype=np.float32)
        self.cost_advantages = np.zeros(shape, dtype=np.float32)
        self.cost_returns = np.zeros(shape, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        # RolloutBuffer.get() flattens arrays in place.  Reallocate these
        # auxiliary arrays at each rollout boundary, just as the base buffer
        # recreates its own arrays, or a second rollout would retain the
        # flattened [time * env] layout.
        shape = (self.buffer_size, self.n_envs)
        self.costs = np.zeros(shape, dtype=np.float32)
        self.cost_values = np.zeros(shape, dtype=np.float32)
        self.cost_advantages = np.zeros(shape, dtype=np.float32)
        self.cost_returns = np.zeros(shape, dtype=np.float32)

    def add(self, obs, action, reward, episode_start, value, log_prob, *, costs, cost_values) -> None:
        pos = self.pos
        super().add(obs, action, reward, episode_start, value, log_prob)
        self.costs[pos] = np.asarray(costs, dtype=np.float32).reshape(self.n_envs)
        if isinstance(cost_values, th.Tensor):
            cost_values = cost_values.detach().cpu().numpy()
        self.cost_values[pos] = np.asarray(cost_values, dtype=np.float32).reshape(self.n_envs)

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray,
                                      last_cost_values: th.Tensor) -> None:
        super().compute_returns_and_advantage(last_values, dones)
        last_cost = last_cost_values.detach().cpu().numpy().reshape(self.n_envs)
        gae = np.zeros(self.n_envs, dtype=np.float32)
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                nonterminal = 1.0 - dones.astype(np.float32)
                next_values = last_cost
            else:
                nonterminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.cost_values[step + 1]
            delta = self.costs[step] + self.gamma * next_values * nonterminal - self.cost_values[step]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            self.cost_advantages[step] = gae
        self.cost_returns = self.cost_advantages + self.cost_values

    def get(self, batch_size: Optional[int] = None) -> Generator[CostRolloutSamples, None, None]:
        assert self.full, ""
        total = self.buffer_size * self.n_envs
        indices = np.random.permutation(total)
        if not self.generator_ready:
            names = ("observations", "actions", "values", "log_probs", "advantages", "returns",
                     "cost_values", "cost_advantages", "cost_returns")
            for name in names:
                self.__dict__[name] = self.swap_and_flatten(self.__dict__[name])
            self.generator_ready = True
        if batch_size is None:
            batch_size = total
        for start in range(0, total, batch_size):
            yield self._get_samples(indices[start:start + batch_size])

    def _get_samples(self, batch_inds: np.ndarray) -> CostRolloutSamples:
        return CostRolloutSamples(
            observations=self.to_torch(self.observations[batch_inds]),
            actions=self.to_torch(self.actions[batch_inds].astype(np.float32, copy=False)),
            old_values=self.to_torch(self.values[batch_inds].flatten()),
            old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
            advantages=self.to_torch(self.advantages[batch_inds].flatten()),
            returns=self.to_torch(self.returns[batch_inds].flatten()),
            cost_advantages=self.to_torch(self.cost_advantages[batch_inds].flatten()),
            cost_returns=self.to_torch(self.cost_returns[batch_inds].flatten()),
        )


class LagrangianPPO(PPO):
    """Clipped PPO with reward and terminal-collision critics.

    The multiplier is fixed during each training block, then updated from recent
    completed L3 training episodes only. This is a PPO variant, not a safety
    guarantee; the original reward and environment transitions are unchanged.
    """

    def __init__(self, *args, cost_lambda: float = 0.5, cost_target_rate: float = 0.05,
                 cost_eta: float = 2.0, cost_lambda_max: float = 5.0,
                 cost_value_coef: float = 0.5, cost_window_min_episodes: int = 16,
                 cost_recent_l3_outcomes=None,
                 rollout_buffer_class=None, **kwargs):
        self.cost_lambda = float(cost_lambda)
        self.cost_target_rate = float(cost_target_rate)
        self.cost_eta = float(cost_eta)
        self.cost_lambda_max = float(cost_lambda_max)
        self.cost_value_coef = float(cost_value_coef)
        self.cost_window_min_episodes = int(cost_window_min_episodes)
        if self.cost_window_min_episodes < 1:
            raise ValueError("cost_window_min_episodes must be positive")
        self.cost_recent_l3_outcomes = list(cost_recent_l3_outcomes or [])[-64:]
        if rollout_buffer_class not in (None, CostRolloutBuffer):
            raise ValueError("LagrangianPPO requires CostRolloutBuffer")
        super().__init__(*args, rollout_buffer_class=CostRolloutBuffer, **kwargs)

    def update_lagrange(self) -> dict:
        if len(self.cost_recent_l3_outcomes) < self.cost_window_min_episodes:
            return dict(updated=False, recent_episodes=len(self.cost_recent_l3_outcomes), collision_rate=None,
                        lambda_before=self.cost_lambda, lambda_after=self.cost_lambda)
        before = self.cost_lambda
        rate = float(np.mean(self.cost_recent_l3_outcomes))
        self.cost_lambda = float(np.clip(before + self.cost_eta * (rate - self.cost_target_rate),
                                         0., self.cost_lambda_max))
        return dict(updated=True, recent_episodes=len(self.cost_recent_l3_outcomes),
                    collision_rate=rate, target_rate=self.cost_target_rate,
                    lambda_before=before, lambda_after=self.cost_lambda)

    def collect_rollouts(self, env: VecEnv, callback, rollout_buffer: CostRolloutBuffer,
                         n_rollout_steps: int) -> bool:
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)
        callback.on_rollout_start()
        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)
            with th.no_grad():
                obs_tensor = self.policy.obs_to_tensor(self._last_obs)[0]
                actions, values, log_probs = self.policy(obs_tensor)
                cost_values = self.policy.predict_cost_values(obs_tensor)
            actions_np = actions.cpu().numpy()
            executed = actions_np
            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    executed = self.policy.unscale_action(executed)
                else:
                    executed = np.clip(actions_np, self.action_space.low, self.action_space.high)
            new_obs, rewards, dones, infos = env.step(executed)
            self.num_timesteps += env.num_envs
            costs = np.zeros(env.num_envs, dtype=np.float32)
            for i, done in enumerate(dones):
                info = infos[i]
                if not done:
                    continue
                active = info.get("sacurr_v22", {}).get("active_stage")
                if active is None:
                    active = info.get("algorithm_v20", {}).get("active_stage")
                outcome = info.get("outcome", "")
                # Match the project's established red-robot collision metric.
                # A blue-only collision is not a red PPO safety violation.
                collision = outcome in ("red_collision", "target_contact")
                if int(active if active is not None else -1) == 3:
                    costs[i] = float(collision)
                    self.cost_recent_l3_outcomes.append(float(collision))
                    self.cost_recent_l3_outcomes = self.cost_recent_l3_outcomes[-64:]
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            n_steps += 1
            if isinstance(self.action_space, spaces.Discrete):
                actions_np = actions_np.reshape(-1, 1)
            for idx, done in enumerate(dones):
                if (done and infos[idx].get("terminal_observation") is not None
                        and infos[idx].get("TimeLimit.truncated", False)):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value
            rollout_buffer.add(self._last_obs, actions_np, rewards, self._last_episode_starts,
                               values, log_probs, costs=costs, cost_values=cost_values)
            self._last_obs = new_obs
            self._last_episode_starts = dones
        with th.no_grad():
            obs_tensor = self.policy.obs_to_tensor(new_obs)[0]
            values = self.policy.predict_values(obs_tensor)
            last_cost_values = self.policy.predict_cost_values(obs_tensor)
        rollout_buffer.compute_returns_and_advantage(values, dones, last_cost_values)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf is not None else None
        entropy_losses, pg_losses, value_losses, cost_losses, cost_surrogates, clip_fractions = [], [], [], [], [], []
        approx_kl_last = []
        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl = []
            for data in self.rollout_buffer.get(self.batch_size):
                actions = data.actions.long().flatten() if isinstance(self.action_space, spaces.Discrete) else data.actions
                values, log_prob, entropy = self.policy.evaluate_actions(data.observations, actions)
                values = values.flatten()
                cost_values = self.policy.predict_cost_values(data.observations).flatten()
                adv_r = data.advantages
                # Keep the constraint advantage in its physical episode-cost
                # scale.  Independently standardizing it would silently change
                # the meaning of the Lagrange multiplier from batch to batch.
                adv_c = data.cost_advantages
                if self.normalize_advantage and len(adv_r) > 1:
                    adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
                ratio = th.exp(log_prob - data.old_log_prob)
                policy_loss = -th.min(adv_r * ratio, adv_r * th.clamp(ratio, 1-clip_range, 1+clip_range)).mean()
                # The policy is minimizing collision cost.  The conservative
                # clipped surrogate therefore uses max(), the upper bound on
                # the cost objective, rather than PPO's reward-oriented min().
                clipped_ratio = th.clamp(ratio, 1-clip_range, 1+clip_range)
                cost_surrogate = th.maximum(adv_c * ratio, adv_c * clipped_ratio).mean()
                combined_policy_loss = policy_loss + self.cost_lambda * cost_surrogate
                clip_fractions.append(th.mean((th.abs(ratio-1) > clip_range).float()).item())
                pg_losses.append(combined_policy_loss.item())
                cost_surrogates.append(float(cost_surrogate.detach().cpu()))
                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = data.old_values + th.clamp(values-data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(data.returns, values_pred)
                cost_loss = F.mse_loss(data.cost_returns, cost_values)
                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())
                value_losses.append(value_loss.item())
                cost_losses.append(cost_loss.item())
                loss = combined_policy_loss + self.ent_coef*entropy_loss + self.vf_coef*value_loss + self.cost_value_coef*cost_loss
                with th.no_grad():
                    log_ratio = log_prob-data.old_log_prob
                    approx_kl.append(th.mean((th.exp(log_ratio)-1)-log_ratio).cpu().numpy())
                if self.target_kl is not None and approx_kl[-1] > 1.5*self.target_kl:
                    continue_training = False
                    break
                self.policy.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            approx_kl_last = approx_kl
            if not continue_training:
                break
        ev = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", float(np.mean(entropy_losses)))
        self.logger.record("train/policy_gradient_loss", float(np.mean(pg_losses)))
        self.logger.record("train/value_loss", float(np.mean(value_losses)))
        self.logger.record("train/cost_value_loss", float(np.mean(cost_losses)))
        self.logger.record("train/cost_policy_surrogate", float(np.mean(cost_surrogates)))
        self.logger.record("train/cost_advantage_mean", float(np.mean(self.rollout_buffer.cost_advantages)))
        self.logger.record("train/cost_advantage_std", float(np.std(self.rollout_buffer.cost_advantages)))
        self.logger.record("train/approx_kl", float(np.mean(approx_kl_last)))
        self.logger.record("train/clip_fraction", float(np.mean(clip_fractions)))
        self.logger.record("train/loss", float(loss.item()))
        self.logger.record("train/explained_variance", float(ev))
        self.logger.record("train/cost_lambda", float(self.cost_lambda))
        self.logger.record("train/l3_cost_window_rate", float(np.mean(self.cost_recent_l3_outcomes)) if self.cost_recent_l3_outcomes else 0.)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", float(clip_range))
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())


def transfer_standard_weights_and_optimizer(source_model: PPO, candidate: LagrangianPPO) -> dict:
    source = source_model.policy.state_dict()
    target = candidate.policy.state_dict()
    copied, skipped = [], []
    for key, value in source.items():
        if key not in target or target[key].shape != value.shape:
            raise RuntimeError(f"Actor/reward-critic parameter mismatch at {key}")
        target[key] = value.detach().clone()
        copied.append(key)
    for key in target:
        if key.startswith("cost_value_net."):
            skipped.append(key)
        elif key not in source:
            raise RuntimeError(f"unexpected new non-cost parameter {key}")
    candidate.policy.load_state_dict(target, strict=True)

    old_opt = source_model.policy.optimizer.state_dict()
    new_opt = candidate.policy.optimizer.state_dict()
    if len(old_opt["param_groups"]) != 1 or len(new_opt["param_groups"]) != 2:
        raise RuntimeError("expected one source Adam group and one new cost-head group")
    if len(old_opt["param_groups"][0]["params"]) != len(new_opt["param_groups"][0]["params"]):
        raise RuntimeError("source and candidate shared optimizer parameters differ")
    new_opt["state"].update(old_opt["state"])
    for key, value in old_opt["param_groups"][0].items():
        if key != "params":
            new_opt["param_groups"][0][key] = value
    candidate.policy.optimizer.load_state_dict(new_opt)
    restored = candidate.policy.optimizer.state_dict()
    if len(restored["param_groups"]) != 2 or len(restored["state"]) != len(old_opt["state"]):
        raise RuntimeError("source Adam moments were not restored into the shared PPO parameters")
    return dict(shared_parameters_copied=copied, new_cost_head_parameters=skipped,
                source_adam_state_entries=len(old_opt["state"]),
                optimizer_groups=[len(g["params"]) for g in restored["param_groups"]],
                actor_reward_critic_adam_restored=True, cost_head_adam_fresh=True)
