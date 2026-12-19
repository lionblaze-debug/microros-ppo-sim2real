"""Opt-in on-policy PPO rollout/GAE audit; it never changes samples or updates."""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch


class GAECreditAudit:
    def __init__(self, path, *, gamma, gae_lambda, n_envs, episode_cache, episode_ids):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.n_envs = int(n_envs)
        self.episode_cache = episode_cache
        self.episode_ids = episode_ids
        self.rollout_id = 0
        self.current = {}
        self.pending_events = []
        self.buffer = None

    @staticmethod
    def _float(x):
        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu().reshape(-1)[0])
        return float(np.asarray(x).reshape(-1)[0])

    @staticmethod
    def _json_safe(value):
        if isinstance(value, torch.Tensor):
            return GAECreditAudit._json_safe(value.detach().cpu().tolist())
        if isinstance(value, np.ndarray):
            return GAECreditAudit._json_safe(value.tolist())
        if isinstance(value, np.generic):
            return GAECreditAudit._json_safe(value.item())
        if isinstance(value, dict):
            return {str(k): GAECreditAudit._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, deque)):
            return [GAECreditAudit._json_safe(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    def on_step(self, local):
        t = int(local.get("n_steps", len(self.current) // max(1, self.n_envs)))
        actions = np.asarray(local.get("actions"), dtype=float).reshape(self.n_envs, -1)
        executed = np.asarray(local.get("clipped_actions", actions), dtype=float).reshape(self.n_envs, -1)
        values = local.get("values")
        log_probs = local.get("log_probs")
        rewards = np.asarray(local.get("rewards"), dtype=float).reshape(self.n_envs)
        raw_rewards = None
        model = local.get("self")
        env = model.get_env() if model is not None else None
        if env is not None and hasattr(env, "get_original_reward"):
            raw_rewards = np.asarray(env.get_original_reward(), dtype=float).reshape(self.n_envs)
        dones = np.asarray(local.get("dones"), dtype=bool).reshape(self.n_envs)
        infos = local.get("infos", [])
        for i in range(self.n_envs):
            info = infos[i] if i < len(infos) else {}
            terms = {str(k): float(v) for k, v in info.get("reward_terms", {}).items()}
            rec = {
                "rollout_id": self.rollout_id,
                "t": t,
                "worker": i,
                "episode_id": int(self.episode_ids[i]),
                "global_step": int(local.get("self").num_timesteps) if local.get("self") is not None else None,
                "raw_action": actions[i].tolist(),
                "executed_action": executed[i].tolist(),
                "old_log_prob": self._float(log_probs[i]),
                "value": self._float(values[i]),
                "reward_normalized_pre_timeout_bootstrap": float(rewards[i]),
                "reward_raw_pre_timeout_bootstrap": (float(raw_rewards[i]) if raw_rewards is not None else None),
                "reward_terms_raw": terms,
                "reward_terms_sum_raw": float(sum(terms.values())) if terms else None,
                "done": bool(dones[i]),
                "truncated": bool(info.get("TimeLimit.truncated", False)),
                "outcome": str(info.get("outcome", "")) if dones[i] else "",
                "capture_hold_s": info.get("capture_hold_s"),
            }
            self.current[(t, i)] = rec
            self.episode_cache[i].append(rec)
            if dones[i]:
                outcome = rec["outcome"] or "timeout"
                if outcome in ("target_contact", "red_collision", "blue_collision", "capture", "timeout"):
                    tail = list(self.episode_cache[i])[-30:]
                    self.pending_events.append({"outcome": outcome, "worker": i,
                        "episode_id": self.episode_ids[i], "window": tail,
                        "window_complete": len(tail) == 30})
                self.episode_cache[i].clear()
                self.episode_ids[i] += 1

    def on_rollout_end(self, local, rollout_buffer):
        self.buffer = rollout_buffer
        n_steps = int(rollout_buffer.buffer_size)
        values = np.asarray(rollout_buffer.values, dtype=np.float64).reshape(n_steps, self.n_envs)
        rewards = np.asarray(rollout_buffer.rewards, dtype=np.float64).reshape(n_steps, self.n_envs)
        dones = np.zeros((n_steps, self.n_envs), dtype=bool)
        for (t, i), rec in self.current.items():
            dones[t, i] = bool(rec["done"])
            rec["stored_reward_after_timeout_bootstrap"] = float(rewards[t, i])
        advantages = np.asarray(rollout_buffer.advantages, dtype=np.float64).reshape(n_steps, self.n_envs)
        returns = np.asarray(rollout_buffer.returns, dtype=np.float64).reshape(n_steps, self.n_envs)
        # SB3 refreshes callback locals after compute_returns_and_advantage;
        # at on_rollout_end, ``values`` is its exact post-loop bootstrap tensor.
        # Keep an algebraic fallback for alternate callback lifecycles.
        last_values_tensor = local.get("values")
        if isinstance(last_values_tensor, torch.Tensor) and last_values_tensor.numel() == self.n_envs:
            last_values = last_values_tensor.detach().cpu().numpy().reshape(self.n_envs).astype(np.float64)
            self.last_value_source = "sb3_postloop_callback_locals"
        else:
            last_values = np.zeros(self.n_envs, dtype=np.float64)
            self.last_value_source = "gae_identity_fallback"
        if self.last_value_source == "gae_identity_fallback" and n_steps and self.gamma > 0:
            for i in range(self.n_envs):
                if not dones[n_steps - 1, i]:
                    last_values[i] = (advantages[n_steps - 1, i] + values[n_steps - 1, i]
                                      - rewards[n_steps - 1, i]) / self.gamma
        td = np.zeros_like(rewards)
        recomputed = np.zeros_like(rewards)
        for i in range(self.n_envs):
            gae = 0.0
            for t in reversed(range(n_steps)):
                done = dones[t, i]
                next_value = 0.0 if done else (last_values[i] if t == n_steps - 1 else values[t + 1, i])
                delta = rewards[t, i] + self.gamma * next_value - values[t, i]
                td[t, i] = delta
                gae = delta + self.gamma * self.gae_lambda * (0.0 if done else gae)
                recomputed[t, i] = gae
        all_adv = advantages.reshape(-1)
        adv_mean = float(all_adv.mean())
        adv_std = float(all_adv.std())
        for (t, i), rec in self.current.items():
            rec["td_residual"] = float(td[t, i])
            rec["gae_advantage_raw"] = float(advantages[t, i])
            rec["gae_advantage_rollout_standardized"] = float((advantages[t, i] - adv_mean) / (adv_std + 1e-8))
            rec["critic_return_target"] = float(returns[t, i])
        self.current_gae_error = float(np.max(np.abs(recomputed - advantages)))
        self.rollout_values = values
        self.rollout_old_log_probs = np.asarray(rollout_buffer.log_probs, dtype=np.float64).reshape(n_steps, self.n_envs)
        self.rollout_advantages = advantages
        self.rollout_td = td
        self.rollout_rewards = rewards
        self.minibatch_advantage_stats = []

    def record_minibatch_advantage(self, advantages, normalize):
        tensor = advantages.detach().float().reshape(-1)
        before_mean = float(tensor.mean().cpu())
        before_std = float(tensor.std().cpu())
        if normalize and tensor.numel() > 1:
            after = (tensor - tensor.mean()) / (tensor.std() + 1e-8)
        else:
            after = tensor
        self.minibatch_advantage_stats.append({
            "count": int(tensor.numel()), "normalized_by_sb3": bool(normalize),
            "before_mean": before_mean, "before_std_unbiased": before_std,
            "after_mean": float(after.mean().cpu()), "after_std_unbiased": float(after.std().cpu()),
            "after_abs_p95": float(torch.quantile(after.abs(), .95).cpu())})

    def after_update(self, model):
        if self.buffer is None:
            return
        b = self.buffer
        # SB3's RolloutBuffer.get() swaps and flattens these arrays in-place
        # before PPO.train() finishes, so infer sample shapes from the spaces.
        obs_shape = tuple(model.observation_space.shape)
        action_shape = tuple(model.action_space.shape)
        obs = np.asarray(b.observations).reshape((-1, *obs_shape))
        acts = np.asarray(b.actions).reshape((-1, *action_shape))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=model.device)
        act_t = torch.as_tensor(acts, dtype=torch.float32, device=model.device)
        with torch.no_grad():
            _, new_logp, _ = model.policy.evaluate_actions(obs_t, act_t)
        new_logp = new_logp.detach().cpu().numpy().reshape(-1).astype(np.float64)
        # RolloutBuffer.get() flattens in env-major order (swapaxes then
        # reshape); actions/observations are now env-major too. Reorder the
        # pre-update log probabilities to the same layout before comparing.
        old_logp = self.rollout_old_log_probs.swapaxes(0, 1).reshape(-1)
        ratio = np.exp(np.clip(new_logp - old_logp, -30, 30))
        clip_range = float(model.clip_range(model._current_progress_remaining))
        clip = np.abs(ratio - 1.0) > clip_range
        n_steps = int(b.buffer_size)
        for (t, i), rec in self.current.items():
            flat = i * n_steps + t
            rec["new_log_prob_after_update"] = float(new_logp[flat])
            rec["probability_ratio_after_update"] = float(ratio[flat])
            rec["policy_clip_indicator_after_update"] = bool(clip[flat])
        self._write({
            "type": "rollout_summary", "rollout_id": self.rollout_id,
            "transitions": int(n_steps * self.n_envs), "gae_lambda": self.gae_lambda,
            "gamma": self.gamma, "gae_reconstruction_max_abs_error": self.current_gae_error,
            "last_value_source": self.last_value_source,
            "td_residual_mean": float(self.rollout_td.mean()),
            "td_residual_std": float(self.rollout_td.std()),
            "advantage_raw_mean": float(self.rollout_advantages.mean()),
            "advantage_raw_std": float(self.rollout_advantages.std()),
            "advantage_rollout_standardized_mean": 0.0,
            "advantage_rollout_standardized_std": float(self.rollout_advantages.std() / (self.rollout_advantages.std() + 1e-8)),
            "stored_reward_mean_after_timeout_bootstrap": float(self.rollout_rewards.mean()),
            "post_update_probability_ratio_mean": float(ratio.mean()),
            "post_update_probability_ratio_p95_abs_delta": float(np.quantile(np.abs(ratio - 1), .95)),
            "post_update_clip_fraction_whole_rollout": float(clip.mean()),
            "ppo_minibatch_advantage_normalization": self.minibatch_advantage_stats,
            "sb3_train_approx_kl": model.logger.name_to_value.get("train/approx_kl"),
            "sb3_train_clip_fraction": model.logger.name_to_value.get("train/clip_fraction"),
        })
        for event in self.pending_events:
            self._write({"type": "episode_credit_window", "rollout_id": self.rollout_id,
                "outcome": event["outcome"], "worker": event["worker"],
                "episode_id": event["episode_id"], "window_complete": event["window_complete"],
                "window": event["window"]})
        self.pending_events.clear()
        self.current.clear()
        self.buffer = None
        self.minibatch_advantage_stats = []
        self.rollout_id += 1

    def _write(self, row):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self._json_safe(row), ensure_ascii=False, allow_nan=False) + "\n")
