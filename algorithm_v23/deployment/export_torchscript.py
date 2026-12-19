"""Export the deterministic pure-PPO actor with its matched frozen 40D normalizer."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v19.env import ProgressivePPOEnv


ROOT = Path(__file__).resolve().parents[2]


class DeterministicActor40(nn.Module):
    def __init__(self, model, norm):
        super().__init__()
        self.features = model.policy.mlp_extractor.policy_net
        self.head = model.policy.action_net
        self.register_buffer("mean", torch.as_tensor(norm.obs_rms.mean.copy(), dtype=torch.float32))
        self.register_buffer("variance", torch.as_tensor(norm.obs_rms.var.copy(), dtype=torch.float32))
        self.epsilon, self.clip = float(norm.epsilon), float(norm.clip_obs)

    def forward(self, raw_observation):
        normalized = ((raw_observation - self.mean) / torch.sqrt(self.variance + self.epsilon))
        normalized = normalized.clamp(-self.clip, self.clip).float()
        return self.head(self.features(normalized)).clamp(-1.0, 1.0)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export(checkpoint, output):
    checkpoint, output = Path(checkpoint), Path(output)
    meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("hardware_lock_sha256") != "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959":
        raise ValueError("checkpoint hardware lock mismatch")
    if meta.get("obs_dim", meta.get("observation_dim")) != 40 or meta.get("action_dim") != 2:
        raise ValueError("expected locked 40D/2D checkpoint")
    if meta.get("safety_shield", False) or meta.get("bc_used", False) or meta.get("teacher_used", False) or meta.get("actor_privileged_state", False):
        raise ValueError("only a pure non-privileged PPO checkpoint can be deployed")
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=7)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), env)
    norm.training, norm.norm_reward = False, False
    model = PPO.load(str(checkpoint / "model.zip"), env=norm, device="cpu")
    actor = torch.jit.script(DeterministicActor40(model, norm).eval())
    rng = np.random.default_rng(23023)
    raw = rng.uniform(-1, 1, (512, 40)).astype(np.float32)
    raw[:, :24] = rng.uniform(0, 12, (512, 24)).astype(np.float32)
    raw[:, 24:26] = rng.uniform(-12, 12, (512, 2)).astype(np.float32)
    raw[:, 26:28] = rng.uniform(-40, 40, (512, 2)).astype(np.float32)
    raw[:, 28] = rng.integers(0, 2, 512); raw[:, 29] = rng.uniform(0, .55, 512)
    raw[:, 30] = rng.uniform(-.48, .48, 512); raw[:, 31] = rng.uniform(-3, 3, 512)
    raw[:, 36] = rng.integers(0, 2, 512); raw[:, 37] = rng.uniform(0, .22, 512)
    expected, _ = model.predict(norm.normalize_obs(raw), deterministic=True)
    with torch.no_grad(): actual = actor(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=True)
    actor.save(str(output / "ppo_actor40.pt"))
    shutil.copy2(ROOT / "hardware_v11" / "configs" / "observation_spec.json", output / "observation_spec_40d.json")
    shutil.copy2(ROOT / "hardware_v11" / "configs" / "action_spec.json", output / "action_spec_2d.json")
    shutil.copy2(ROOT / "algorithm_v23" / "deployment" / "ros2_sensor_fusion_node.py", output / "ros2_sensor_fusion_node.py")
    shutil.copy2(ROOT / "algorithm_v23" / "deployment" / "ros_observation_pipeline.py", output / "ros_observation_pipeline.py")
    shutil.copy2(ROOT / "algorithm_v23" / "deployment" / "ros_observation_config.json", output / "ros_observation_config.json")
    (output / "vecnormalize.pkl").write_bytes((checkpoint / "vecnormalize.pkl").read_bytes())
    manifest = dict(checkpoint=str(checkpoint), global_step=int(model.num_timesteps), actor_kind="deterministic pure PPO Gaussian mean with clipped Box action",
        observation_dim=40, action_dim=2, action_scale=[.48, 3.0], control_hz=20,
        hardware_lock_sha256=meta["hardware_lock_sha256"], maximum_equivalence_error=float(np.max(np.abs(actual-expected))),
        equivalence_samples=len(raw), real_sensor_pipeline="ROS2 adapter; offline synthetic verification only",
        physical_motion_enabled=False, files={p.name: sha(p) for p in output.iterdir() if p.is_file()})
    (output / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    norm.close()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output), indent=2))

