"""Training-only asymmetric observation wrapper and SB3 policy.

The deployable actor receives exactly the existing 40-vector.  The critic gets
an additional causal simulator-state vector in a completely separate extractor.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from gymnasium import spaces as gym_spaces


PRIVILEGED_FIELDS = (
    "target_relative_x_body_m", "target_relative_y_body_m",
    "target_relative_vx_body_mps", "target_relative_vy_body_mps",
    "radial_closing_mps", "red_forward_speed_mps", "red_yaw_rate_rps",
    "blue_speed_mps", "capture_hold_s", "nearest_obstacle_clearance_m",
    "wall_clearance_m",
)


class AsymmetricObsEnv(gym.ObservationWrapper):
    """Keep Actor input byte-for-byte 40D and add causal, training-only state."""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Dict({
            "actor": spaces.Box(-np.inf, np.inf, shape=(40,), dtype=np.float32),
            "critic": spaces.Box(-np.inf, np.inf, shape=(len(PRIVILEGED_FIELDS),), dtype=np.float32),
        })

    @property
    def sim(self):
        env = self.env
        while hasattr(env, "env"):
            if hasattr(env, "data") and hasattr(env, "red_body"):
                return env
            env = env.env
        return env

    def privileged(self):
        e = self.sim
        d = e.data
        red = np.asarray(d.xpos[e.red_body, :2], dtype=np.float64)
        blue = np.asarray(d.xpos[e.blue_body, :2], dtype=np.float64)
        rel_world = blue - red
        rot = np.asarray(d.xmat[e.red_body], dtype=np.float64).reshape(3, 3)[:2, :2]
        rel_body = rot.T @ rel_world
        blue_dof = int(e.model.joint("blue_root").dofadr.item())
        red_v = np.asarray(d.qvel[e.red_v:e.red_v+2], dtype=np.float64)
        blue_v = np.asarray(d.qvel[blue_dof:blue_dof+2], dtype=np.float64)
        omega = float(d.qvel[e.red_v+5])
        rel_v_body = rot.T @ (blue_v - red_v) - omega * np.array([-rel_body[1], rel_body[0]])
        distance = float(np.linalg.norm(rel_body))
        radial_closing = (-float(np.dot(rel_body, rel_v_body)) / max(distance, 1e-6))
        forward = float(np.dot(red_v, rot[:, 0]))
        blue_speed = float(np.linalg.norm(blue_v))

        # Geometry-derived current clearance. The box bounds come from MuJoCo's
        # active obstacle geoms; the robot radius is its locked CAD half-diagonal.
        active = int(getattr(e, "lesson", {}).get("obstacles", 0))
        robot_radius = float(np.hypot(0.1996 / 2.0, 0.1530 / 2.0))
        obstacle_clearance = 4.86
        for i in range(active):
            geom_id = int(e.model.geom(f"obstacle{i}").id)
            center = np.asarray(d.geom_xpos[geom_id, :2], dtype=np.float64)
            half = np.asarray(e.model.geom_size[geom_id, :2], dtype=np.float64)
            delta = np.maximum(np.abs(red - center) - half, 0.0)
            gap = float(np.linalg.norm(delta) - robot_radius)
            obstacle_clearance = min(obstacle_clearance, gap)
        arena_half = float(e.cfg.get("arena_half", 2.43))
        wall_clearance = arena_half - float(np.max(np.abs(red))) - robot_radius
        result = np.asarray([rel_body[0], rel_body[1], rel_v_body[0], rel_v_body[1],
            radial_closing, forward, omega, blue_speed, float(e.hold),
            obstacle_clearance, wall_clearance], dtype=np.float32)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("non-finite privileged critic observation")
        return result

    def set_fixed_stage(self, stage):
        return self.sim.set_fixed_stage(stage)

    def rng_snapshot(self):
        return self.sim.rng_snapshot()

    def restore_rng_snapshot(self, packet):
        return self.sim.restore_rng_snapshot(packet)

    def observation(self, observation):
        actor = np.asarray(observation, dtype=np.float32)
        if actor.shape != (40,):
            raise ValueError(f"locked actor observation changed: {actor.shape}")
        return {"actor": actor.copy(), "critic": self.privileged()}


class ActorOnlyFeatures(BaseFeaturesExtractor):
    """Identity feature map for the unchanged 40D deployable Actor input."""
    def __init__(self, observation_space: spaces.Dict):
        super().__init__(observation_space, features_dim=40)

    def forward(self, observations):
        actor = observations["actor"].float()
        if actor.shape[-1] != 40:
            raise ValueError("Actor feature extractor must receive exactly 40 values")
        return actor


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """Original Actor MLP unchanged; training Critic receives a privileged residual."""
    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = ActorOnlyFeatures
        kwargs["features_extractor_kwargs"] = {}
        kwargs["share_features_extractor"] = True
        super().__init__(*args, **kwargs)
        vf_dim = int(self.mlp_extractor.latent_dim_vf)
        self.privileged_value_correction = nn.Sequential(
            nn.Linear(vf_dim + len(PRIVILEGED_FIELDS), 64), nn.Tanh(), nn.Linear(64, 1))
        # The baseline actor/value networks are built by SB3. Add only the new
        # Critic residual parameters to the existing optimizer.
        self.optimizer.add_param_group({"params": list(self.privileged_value_correction.parameters())})

    def _privileged_value(self, latent_vf, observations):
        privileged = observations["critic"].float()
        if privileged.shape[-1] != len(PRIVILEGED_FIELDS):
            raise ValueError("critic-only state vector shape mismatch")
        return self.privileged_value_correction(torch.cat((latent_vf, privileged), dim=-1))

    def forward(self, obs, deterministic=False):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf) + self._privileged_value(latent_vf, obs)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf) + self._privileged_value(latent_vf, obs)
        return values, log_prob, distribution.entropy()

    def predict_values(self, obs):
        features = self.extract_features(obs)
        latent_vf = self.mlp_extractor.forward_critic(features)
        return self.value_net(latent_vf) + self._privileged_value(latent_vf, obs)


def transfer_actor(source_policy, target_policy):
    """Copy source actor exactly, zero-padding the new unused feature columns."""
    with torch.no_grad():
        old = source_policy.mlp_extractor.policy_net
        new = target_policy.mlp_extractor.policy_net
        old_linears = [m for m in old if isinstance(m, nn.Linear)]
        new_linears = [m for m in new if isinstance(m, nn.Linear)]
        if len(old_linears) != len(new_linears):
            raise ValueError("actor MLP depth mismatch")
        for idx, (a, b) in enumerate(zip(old_linears, new_linears)):
            if a.out_features != b.out_features or a.in_features > b.in_features:
                raise ValueError("actor MLP shape mismatch")
            b.weight.zero_()
            b.weight[:, :a.in_features].copy_(a.weight)
            b.bias.copy_(a.bias)
        target_policy.action_net.load_state_dict(source_policy.action_net.state_dict())
        target_policy.log_std.copy_(source_policy.log_std)


def actor_mean(policy, normalized_actor_obs: torch.Tensor):
    """Return pre-squash Gaussian mean using only normalized real observation."""
    latent = policy.mlp_extractor.forward_actor(normalized_actor_obs)
    return policy.action_net(latent)


class AsymmetricReferenceKLPPO(PPO):
    """SB3 PPO objective with the source run's frozen-policy KL term.

    Reference KL sees only the 40D Actor view, preserving the original v2.7
    continuation objective while changing only the value-function information.
    """
    def __init__(self, *args, reference_kl_coef: float = 0.0, **kwargs):
        self.reference_kl_coef = float(reference_kl_coef)
        self._reference_policy = None
        self.reference_kl_checkpoint = None
        super().__init__(*args, **kwargs)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_reference_policy"]

    def train(self) -> None:
        if self.reference_kl_coef > 0 and self._reference_policy is None:
            raise RuntimeError("positive reference KL needs an attached frozen PPO policy")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)
        entropy_losses, pg_losses, value_losses, clip_fractions, ref_kls = [], [], [], [], []
        continue_training = True
        for _epoch in range(self.n_epochs):
            approx_kl_divs = []
            for batch in self.rollout_buffer.get(self.batch_size):
                actions = batch.actions.long().flatten() if isinstance(self.action_space, gym_spaces.Discrete) else batch.actions
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, actions)
                values = values.flatten()
                advantages = batch.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - batch.old_log_prob)
                policy_loss = -torch.min(advantages * ratio,
                    advantages * torch.clamp(ratio, 1-self.clip_range(self._current_progress_remaining),
                                               1+self.clip_range(self._current_progress_remaining))).mean()
                pg_losses.append(float(policy_loss.detach().cpu()))
                clip_fractions.append(float(torch.mean((torch.abs(ratio-1)>clip_range).float()).detach().cpu()))
                values_pred = values if self.clip_range_vf is None else batch.old_values + torch.clamp(
                    values-batch.old_values,-clip_range_vf,clip_range_vf)
                value_loss = torch.nn.functional.mse_loss(batch.returns,values_pred)
                value_losses.append(float(value_loss.detach().cpu()))
                entropy_loss = -torch.mean(-log_prob if entropy is None else entropy)
                entropy_losses.append(float(entropy_loss.detach().cpu()))
                ref_kl = torch.zeros((),device=batch.observations["actor"].device)
                if self.reference_kl_coef > 0:
                    current_dist=self.policy.get_distribution(batch.observations).distribution
                    with torch.no_grad():
                        ref_dist=self._reference_policy.get_distribution(batch.observations["actor"]).distribution
                    if not isinstance(current_dist,torch.distributions.Normal) or not isinstance(ref_dist,torch.distributions.Normal):
                        raise TypeError("reference KL requires diagonal Gaussian policies")
                    ref_kl=torch.distributions.kl_divergence(ref_dist,current_dist).sum(dim=-1).mean()
                    if not torch.isfinite(ref_kl): raise FloatingPointError("nonfinite reference KL")
                    ref_kls.append(float(ref_kl.detach().cpu()))
                loss=policy_loss+self.ent_coef*entropy_loss+self.vf_coef*value_loss+self.reference_kl_coef*ref_kl
                with torch.no_grad():
                    approx_kl_div=torch.mean((torch.exp(log_prob-batch.old_log_prob)-1)
                                             -(log_prob-batch.old_log_prob)).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div>1.5*self.target_kl:
                    continue_training=False
                    break
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates+=1
            if not continue_training: break
        ev=explained_variance(self.rollout_buffer.values.flatten(),self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss",float(np.mean(entropy_losses)))
        self.logger.record("train/policy_gradient_loss",float(np.mean(pg_losses)))
        self.logger.record("train/value_loss",float(np.mean(value_losses)))
        self.logger.record("train/approx_kl",float(np.mean(approx_kl_divs)))
        self.logger.record("train/clip_fraction",float(np.mean(clip_fractions)))
        self.logger.record("train/loss",float(loss.detach().cpu()))
        self.logger.record("train/explained_variance",float(ev))
        if hasattr(self.policy,"log_std"):
            self.logger.record("train/std",float(torch.exp(self.policy.log_std).mean().detach().cpu()))
        self.logger.record("train/reference_kl",float(np.mean(ref_kls)) if ref_kls else 0.)
        self.logger.record("train/reference_kl_coef",self.reference_kl_coef)
        self.logger.record("train/n_updates",self._n_updates,exclude="tensorboard")
        self.logger.record("train/clip_range",clip_range)
