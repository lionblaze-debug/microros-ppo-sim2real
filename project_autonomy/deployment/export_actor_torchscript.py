"""Export a PPO actor with its frozen 40D VecNormalize transform only.

The resulting module has no Stable-Baselines3, environment, Critic, or simulator
dependency at inference time. It returns the existing normalized Box action;
the ROS 2 action mapper remains responsible for the locked physical scaling.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO


class StandaloneActor(torch.nn.Module):
    def __init__(self, policy_net: torch.nn.Module, action_net: torch.nn.Module,
                 mean: np.ndarray, var: np.ndarray, epsilon: float,
                 clip_obs: float, low: np.ndarray, high: np.ndarray):
        super().__init__()
        self.policy_net = copy.deepcopy(policy_net).cpu().eval()
        self.action_net = copy.deepcopy(action_net).cpu().eval()
        self.register_buffer("obs_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_var", torch.as_tensor(var, dtype=torch.float32))
        self.register_buffer("action_low", torch.as_tensor(low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high, dtype=torch.float32))
        self.epsilon = float(epsilon)
        self.clip_obs = float(clip_obs)

    def forward(self, raw_obs: torch.Tensor) -> torch.Tensor:
        normalized = (raw_obs - self.obs_mean) / torch.sqrt(self.obs_var + self.epsilon)
        normalized = torch.clamp(normalized, -self.clip_obs, self.clip_obs)
        latent = self.policy_net(normalized)
        raw_action = self.action_net(latent)
        return torch.maximum(torch.minimum(raw_action, self.action_high), self.action_low)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--episodes", type=int, default=8,
                    help="number of fresh L5 dev rollouts to collect real 40D observations")
    ap.add_argument("--latency-iterations", type=int, default=3000)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    ckpt = args.checkpoint.resolve()
    output = args.output.resolve()
    metadata = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
    expected_lock = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"
    if metadata.get("hardware_lock_sha256") != expected_lock:
        raise RuntimeError("checkpoint hardware lock mismatch")
    if metadata.get("observation_dim", 40) != 40 or metadata.get("action_dim", 2) != 2:
        raise RuntimeError("checkpoint Actor contract is not 40D -> 2D")

    model = PPO.load(str(ckpt / "model.zip"), device="cpu")
    with (ckpt / "vecnormalize.pkl").open("rb") as f:
        norm = pickle.load(f)
    norm.training = False
    norm.norm_reward = False
    if tuple(model.observation_space.shape) != (40,) or tuple(model.action_space.shape) != (2,):
        raise RuntimeError(f"unexpected policy spaces: {model.observation_space}, {model.action_space}")
    if not (np.allclose(model.action_space.low, -1.0) and np.allclose(model.action_space.high, 1.0)):
        raise RuntimeError("action Box changed; refusing to export a changed mapping")

    policy = model.policy.cpu().eval()
    actor = StandaloneActor(policy.mlp_extractor.policy_net, policy.action_net,
                            norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon,
                            norm.clip_obs, model.action_space.low, model.action_space.high).eval()
    output.mkdir(parents=True, exist_ok=True)
    example = torch.zeros((1, 40), dtype=torch.float32)
    scripted = torch.jit.trace(actor, example, check_trace=True).eval()
    actor_path = output / "actor40_torchscript.pt"
    torch.jit.save(scripted, str(actor_path))
    shutil.copy2(ckpt / "vecnormalize.pkl", output / "vecnormalize.pkl")

    spec = json.loads((root / "hardware_v11/configs/action_spec.json").read_text(encoding="utf-8"))
    norm_packet = {
        "observation_dim": 40,
        "field_order": json.loads((root / "hardware_v11/configs/observation_spec.json").read_text(encoding="utf-8")),
        "norm_obs": bool(norm.norm_obs), "clip_obs": float(norm.clip_obs),
        "epsilon": float(norm.epsilon), "mean": np.asarray(norm.obs_rms.mean).tolist(),
        "variance": np.asarray(norm.obs_rms.var).tolist(),
        "paired_checkpoint": str(ckpt), "paired_checkpoint_global_step": metadata.get("global_step"),
    }
    action_packet = {
        "action_dim": 2, "normalized_bounds": [-1.0, 1.0],
        "physical_mapping": spec, "control_hz": 20,
        "note": "TorchScript returns the existing bounded normalized Box action; apply the existing action_spec mapping unchanged.",
    }
    (output / "observation_normalization.json").write_text(json.dumps(norm_packet, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "action_spec.json").write_text(json.dumps(action_packet, indent=2, ensure_ascii=False), encoding="utf-8")

    # Gather actual task observations, not fabricated random vectors, for parity.
    from algorithm_v19.env import ProgressivePPOEnv
    observations: list[np.ndarray] = []
    for i in range(args.episodes):
        env = ProgressivePPOEnv(fixed_stage=5)
        try:
            obs, _ = env.reset(seed=3_990_000_000 + i)
            done = False
            while not done:
                raw = np.asarray(obs, dtype=np.float32)
                observations.append(raw.copy())
                obs, _, terminated, truncated, _ = env.step(model.predict(norm.normalize_obs(raw), deterministic=True)[0])
                done = bool(terminated or truncated)
        finally:
            env.close()
    raw_batch = np.asarray(observations, dtype=np.float32)
    if raw_batch.ndim != 2 or raw_batch.shape[1] != 40 or not np.isfinite(raw_batch).all():
        raise RuntimeError("collected observations violate the deployable 40D contract")

    normalized = norm.normalize_obs(raw_batch).astype(np.float32)
    expected, _ = model.predict(normalized, deterministic=True)
    with torch.inference_mode():
        got = scripted(torch.from_numpy(raw_batch)).cpu().numpy()
    abs_err = np.abs(np.asarray(expected) - got)
    if not np.isfinite(got).all() or float(abs_err.max()) > 2e-6:
        raise RuntimeError(f"TorchScript parity failed, max_abs_error={float(abs_err.max())}")
    np.savez_compressed(output / "parity_vectors.npz", raw_observations=raw_batch,
                        expected_actions=np.asarray(expected, dtype=np.float32))

    # Standalone CPU batch-1 latency. Thread count is fixed to avoid benchmark noise.
    torch.set_num_threads(1)
    sample = torch.from_numpy(raw_batch[:1].copy())
    with torch.inference_mode():
        for _ in range(300):
            scripted(sample)
        times_ms = []
        for _ in range(args.latency_iterations):
            t0 = time.perf_counter_ns()
            scripted(sample)
            times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    latency = np.asarray(times_ms)
    report = {
        "status": "PASS", "artifact_kind": "diagnostic checkpoint export; not final L7 model",
        "checkpoint": str(ckpt), "global_step": metadata.get("global_step"),
        "hardware_lock_sha256": expected_lock, "actor_only": True,
        "critic_exported": False, "simulator_dependency_in_torchscript": False,
        "training_enhancement_dependencies_in_torchscript": False,
        "observation_shape": [40], "action_shape": [2], "control_hz": 20,
        "action_mapping_unchanged": True, "paired_vecnormalize_copied": True,
        "parity_samples": int(len(raw_batch)), "parity_max_abs_error": float(abs_err.max()),
        "parity_mean_abs_error": float(abs_err.mean()), "cpu_threads": 1,
        "cpu_batch1_latency_ms": {"p50": float(np.percentile(latency, 50)),
                                  "p95": float(np.percentile(latency, 95)),
                                  "p99": float(np.percentile(latency, 99)),
                                  "mean": float(latency.mean())},
        "actor_file": str(actor_path), "vecnormalize_file": str(output / "vecnormalize.pkl"),
        "sample_source": "real L5 MuJoCo sensor observations; diagnostic only",
        "final_holdout_used": False,
    }
    (output / "export_validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
