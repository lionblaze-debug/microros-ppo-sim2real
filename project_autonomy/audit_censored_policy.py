"""Audit likelihood consistency and checkpoint compatibility for censored PPO."""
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
from project_autonomy.censored_ppo_policy import CensoredPPOPolicy


LOCK_SHA = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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
        raise RuntimeError("source checkpoint hardware lock mismatch")
    if metadata.get("obs_dim", metadata.get("observation_dim")) != 40 or metadata.get("action_dim") != 2:
        raise RuntimeError("source checkpoint interface is not 40D/2D")

    standard = PPO.load(str(checkpoint / "model.zip"), device="cpu")
    censored = PPO.load(str(checkpoint / "model.zip"),
        custom_objects={"policy_class": CensoredPPOPolicy}, device="cpu")
    if not equal_tree(standard.policy.state_dict(), censored.policy.state_dict()):
        raise RuntimeError("actor/critic parameter mapping changed")
    if not equal_tree(standard.policy.optimizer.state_dict(), censored.policy.optimizer.state_dict()):
        raise RuntimeError("optimizer state mapping changed")

    dummy = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=3)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), dummy)
    norm.training = False
    norm.norm_reward = False
    obs = norm.reset().astype(np.float32)
    if tuple(standard.observation_space.shape) != (40,) or tuple(standard.action_space.shape) != (2,):
        raise RuntimeError("locked policy interface changed")
    if not np.allclose(standard.action_space.low, -1) or not np.allclose(standard.action_space.high, 1):
        raise RuntimeError("action space is not [-1,1]^2")

    old_det, _ = standard.predict(obs, deterministic=True)
    new_det, _ = censored.predict(obs, deterministic=True)
    if not np.allclose(new_det, np.clip(old_det, -1, 1), rtol=0, atol=1e-7):
        raise RuntimeError("censored policy changed deterministic clipped-mean action")

    obs_batch = torch.as_tensor(np.repeat(obs, sample_count, axis=0), dtype=torch.float32)
    torch.manual_seed(20261129)
    with torch.no_grad():
        old_dist = standard.policy.get_distribution(obs_batch)
        old_raw = old_dist.get_actions(deterministic=False)
    torch.manual_seed(20261129)
    with torch.no_grad():
        new_dist = censored.policy.get_distribution(obs_batch)
        new_actions = new_dist.get_actions(deterministic=False)
        raw_actions = new_dist.last_raw_actions
        new_logp = new_dist.log_prob(new_actions)
        values, recomputed_logp, entropy = censored.policy.evaluate_actions(obs_batch, new_actions)
    if not torch.allclose(new_actions, old_raw.clamp(-1, 1), rtol=0, atol=1e-7):
        raise RuntimeError("censored and original execution mappings differ for matched Gaussian samples")
    logp_error = float((new_logp - recomputed_logp).abs().max().item())
    if logp_error > 1e-6 or not torch.isfinite(new_logp).all():
        raise RuntimeError(f"censored action log-probability round-trip invalid: {logp_error}")

    censored.policy.optimizer.zero_grad(set_to_none=True)
    values, lp, _ = censored.policy.evaluate_actions(obs_batch[:128], new_actions[:128])
    (-lp.mean() + values.square().mean()).backward()
    grad_ok = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in censored.policy.parameters())
    if not grad_ok:
        raise RuntimeError("non-finite gradient in censored distribution")
    norm.step(new_det.astype(np.float32))

    output.mkdir(parents=True, exist_ok=True)
    roundtrip = output / "censored_policy_roundtrip.zip"
    if roundtrip.exists():
        raise FileExistsError(roundtrip)
    censored.save(str(roundtrip))
    restored = PPO.load(str(roundtrip), device="cpu")
    if not isinstance(restored.policy, CensoredPPOPolicy):
        raise RuntimeError("censored policy class did not survive model save/load")
    restored_det, _ = restored.predict(obs, deterministic=True)
    if not np.allclose(restored_det, new_det, rtol=0, atol=1e-7):
        raise RuntimeError("round-trip changed deterministic action")

    packet = {
        "experiment": "censored Gaussian PPO action likelihood audit",
        "source_checkpoint": str(checkpoint),
        "source_step": int(standard.num_timesteps),
        "source_model_sha256": sha(checkpoint / "model.zip"),
        "source_vecnormalize_sha256": sha(checkpoint / "vecnormalize.pkl"),
        "hardware_lock_sha256": LOCK_SHA,
        "sb3_version": "2.7.1",
        "action_distribution": "censored_diagonal_gaussian",
        "action_bounds": [[-1.0, -1.0], [1.0, 1.0]],
        "actor_critic_state_exact": True,
        "optimizer_state_exact": True,
        "matched_gaussian_samples_execute_identically_to_standard_clip": True,
        "deterministic_action_matches_standard_clip_mean": True,
        "standard_matched_sample_vector_censored_fraction": float((torch.any(old_raw.abs() > 1, dim=1)).float().mean().item()),
        "censored_boundary_mass_by_dimension": torch.mean((new_actions.abs() == 1.0).float(), dim=0).cpu().tolist(),
        "new_action_output_clip_fraction": float(torch.any(new_actions.abs() > 1, dim=1).float().mean().item()),
        "log_prob_roundtrip_max_abs_error": logp_error,
        "entropy_analytic": entropy is not None,
        "finite_gradients": bool(grad_ok),
        "save_load_roundtrip": "PASS",
        "40d_normalized_environment_step": "PASS",
        "final_holdout_used": False,
    }
    dest = output / "CENSORED_ACTION_AUDIT.json"
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    norm.close()
    dummy.close()
    print(json.dumps(packet, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4096)
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.samples)
