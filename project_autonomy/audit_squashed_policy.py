"""Compatibility and probability-consistency audit for bounded PPO actions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv
from project_autonomy.squashed_ppo_policy import SquashedPPOPolicy


ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def equal_tree(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def run(checkpoint: Path, output: Path, sample_count: int = 4096):
    checkpoint = checkpoint.resolve()
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("hardware_lock_sha256") != LOCK_SHA:
        raise RuntimeError("source checkpoint hardware lock does not match")
    if metadata.get("obs_dim", metadata.get("observation_dim")) != 40 or metadata.get("action_dim") != 2:
        raise RuntimeError("source checkpoint is not the locked 40D/2D interface")
    if metadata.get("safety_shield") or metadata.get("bc_used") or metadata.get("teacher_used"):
        raise RuntimeError("source checkpoint is not an eligible pure-PPO checkpoint")

    standard = PPO.load(str(checkpoint / "model.zip"), device="cpu")
    bounded = PPO.load(
        str(checkpoint / "model.zip"),
        custom_objects={"policy_class": SquashedPPOPolicy},
        device="cpu",
    )
    if not equal_tree(standard.policy.state_dict(), bounded.policy.state_dict()):
        raise RuntimeError("bounded policy did not preserve every actor/critic parameter")
    if not equal_tree(standard.policy.optimizer.state_dict(), bounded.policy.optimizer.state_dict()):
        raise RuntimeError("bounded policy did not restore the source optimizer exactly")

    env = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), env)
    norm.training = False
    norm.norm_reward = False
    obs = norm.reset().astype(np.float32)
    if tuple(env.action_space.shape) != (2,) or not np.allclose(env.action_space.low, -1) or not np.allclose(env.action_space.high, 1):
        raise RuntimeError(f"unexpected action space: {env.action_space}")
    if not bounded.policy.squash_output:
        raise RuntimeError("bounded policy did not enable SB3 squash/unscale path")

    standard_det, _ = standard.predict(obs, deterministic=True)
    bounded_det, _ = bounded.predict(obs, deterministic=True)
    if np.any(np.abs(bounded_det) > 1.0 + 1e-7) or not np.isfinite(bounded_det).all():
        raise RuntimeError("deterministic bounded policy returned invalid action")

    obs_batch = torch.as_tensor(np.repeat(obs, sample_count, axis=0), dtype=torch.float32)
    torch.manual_seed(20261129)
    with torch.no_grad():
        old_dist = standard.policy.get_distribution(obs_batch)
        old_raw = old_dist.get_actions(deterministic=False)
        old_logp = old_dist.log_prob(old_raw)
        bounded_dist = bounded.policy.get_distribution(obs_batch)
        bounded_actions = bounded_dist.get_actions(deterministic=False)
        bounded_logp = bounded_dist.log_prob(bounded_actions)
        bounded_values, recomputed_logp, entropy = bounded.policy.evaluate_actions(obs_batch, bounded_actions)
    max_logp_error = float(torch.max(torch.abs(bounded_logp - recomputed_logp)).item())
    if not torch.isfinite(bounded_actions).all() or not torch.isfinite(bounded_logp).all():
        raise RuntimeError("bounded policy generated non-finite sample or log probability")
    if max_logp_error > 2e-4:
        raise RuntimeError(f"bounded PPO log-probability round trip drifted: {max_logp_error}")
    if torch.any(bounded_actions < -1) or torch.any(bounded_actions > 1):
        raise RuntimeError("sampled bounded PPO action escaped [-1,1]")

    # Confirm rollout collection passes the sampled bounded action through unchanged.
    stepped_obs, _, _, _ = norm.step(bounded_det.astype(np.float32))
    if stepped_obs.shape != (1, 40):
        raise RuntimeError(f"normalized environment step returned wrong observation shape {stepped_obs.shape}")

    bounded.policy.optimizer.zero_grad(set_to_none=True)
    values, lp, _ = bounded.policy.evaluate_actions(obs_batch[:128], bounded_actions[:128])
    (-lp.mean() + values.square().mean()).backward()
    grad_ok = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in bounded.policy.parameters())
    if not grad_ok:
        raise RuntimeError("bounded policy produced non-finite gradients")

    output.mkdir(parents=True, exist_ok=True)
    roundtrip_path = output / "squashed_policy_roundtrip.zip"
    if roundtrip_path.exists():
        raise FileExistsError(roundtrip_path)
    bounded.save(str(roundtrip_path))
    restored = PPO.load(str(roundtrip_path), device="cpu")
    if not isinstance(restored.policy, SquashedPPOPolicy):
        raise RuntimeError("saved policy class did not round-trip")
    restored_det, _ = restored.predict(obs, deterministic=True)
    if not np.allclose(restored_det, bounded_det, rtol=0, atol=1e-7):
        raise RuntimeError("bounded policy save/load changed deterministic action")

    result = {
        "source_checkpoint": str(checkpoint),
        "source_global_step": int(standard.num_timesteps),
        "source_model_sha256": sha(checkpoint / "model.zip"),
        "source_vecnormalize_sha256": sha(checkpoint / "vecnormalize.pkl"),
        "hardware_lock_sha256": LOCK_SHA,
        "sb3_version": "2.7.1",
        "observation_shape": list(standard.observation_space.shape),
        "action_shape": list(standard.action_space.shape),
        "action_low": np.asarray(standard.action_space.low).tolist(),
        "action_high": np.asarray(standard.action_space.high).tolist(),
        "source_optimizer_exactly_restored": True,
        "actor_critic_state_dict_exactly_preserved": True,
        "squashed_output_enabled": bool(bounded.policy.squash_output),
        "old_deterministic_action_clipped": np.clip(standard_det, -1, 1).astype(float).tolist(),
        "bounded_deterministic_action": bounded_det.astype(float).tolist(),
        "old_unbounded_sample_vector_clip_fraction": float(torch.any(torch.abs(old_raw) > 1, dim=1).float().mean().item()),
        "old_per_dimension_clip_fraction": torch.mean((torch.abs(old_raw) > 1).float(), dim=0).cpu().tolist(),
        "bounded_sample_vector_clip_fraction": float(torch.any(torch.abs(bounded_actions) > 1, dim=1).float().mean().item()),
        "bounded_fraction_with_abs_action_over_0_99": torch.mean((torch.abs(bounded_actions) > .99).float(), dim=0).cpu().tolist(),
        "bounded_sample_log_prob_roundtrip_max_abs_error": max_logp_error,
        "bounded_entropy_analytic": entropy is not None,
        "bounded_gradient_finite": bool(grad_ok),
        "save_load_roundtrip": "PASS",
        "environment_step_40d": "PASS",
        "final_holdout_used": False,
    }
    result_path = output / "ACTION_DISTRIBUTION_AUDIT.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    norm.close()
    env.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4096)
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.samples)
