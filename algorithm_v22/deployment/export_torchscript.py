"""Export a deterministic 40D pure-PPO actor with its frozen VecNormalize statistics."""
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
DEFAULT_OUT = ROOT / "outputs" / "algorithm_v22" / "deployment"


class DeterministicActor40(nn.Module):
    def __init__(self, model, norm):
        super().__init__()
        self.features = model.policy.mlp_extractor.policy_net
        self.head = model.policy.action_net
        self.register_buffer("mean", torch.as_tensor(norm.obs_rms.mean.copy(), dtype=torch.float32))
        self.register_buffer("variance", torch.as_tensor(norm.obs_rms.var.copy(), dtype=torch.float32))
        self.epsilon = float(norm.epsilon)
        self.clip = float(norm.clip_obs)

    def forward(self, raw_observation):
        normalized = (raw_observation - self.mean) / torch.sqrt(self.variance + self.epsilon)
        normalized = normalized.clamp(-self.clip, self.clip).float()
        return self.head(self.features(normalized)).clamp(-1.0, 1.0)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(checkpoint: Path, output: Path):
    checkpoint, output = Path(checkpoint), Path(output)
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("observation_dim", metadata.get("obs_dim")) != 40:
        raise ValueError("Only the locked 40D PPO interface can be exported")
    if metadata.get("action_dim") != 2:
        raise ValueError("Only the locked 2D action interface can be exported")
    if metadata.get("safety_shield", False) or metadata.get("bc_used", False) \
            or metadata.get("teacher_used", False) or metadata.get("actor_privileged_state", False):
        raise ValueError("Deployment export refuses non-pure-PPO or privileged-input checkpoints")
    torch.set_num_threads(1)
    dummy = DummyVecEnv([lambda: ProgressivePPOEnv(fixed_stage=7)])
    norm = VecNormalize.load(str(checkpoint / "vecnormalize.pkl"), dummy)
    norm.training, norm.norm_reward = False, False
    model = PPO.load(str(checkpoint / "model.zip"), env=norm, device="cpu")
    actor = torch.jit.script(DeterministicActor40(model, norm).eval())
    rng = np.random.default_rng(2_220_401)
    raw = rng.uniform(-1.0, 1.0, (512, 40)).astype(np.float32)
    raw[:, :24] = rng.uniform(0.0, 12.0, (512, 24)).astype(np.float32)
    raw[:, 24:26] = rng.uniform(-12.0, 12.0, (512, 2)).astype(np.float32)
    raw[:, 26:28] = rng.uniform(-40.0, 40.0, (512, 2)).astype(np.float32)
    raw[:, 28] = rng.integers(0, 2, 512)
    raw[:, 29] = rng.uniform(0.0, 0.55, 512)
    raw[:, 30] = rng.uniform(-0.48, 0.48, 512)
    raw[:, 31] = rng.uniform(-3.0, 3.0, 512)
    raw[:, 36] = rng.integers(0, 2, 512)
    raw[:, 37] = rng.uniform(0.0, 0.22, 512)
    expected, _ = model.predict(norm.normalize_obs(raw), deterministic=True)
    with torch.no_grad():
        actual = actor(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite deployment artifacts in {output}")
    output.mkdir(parents=True, exist_ok=True)
    actor.save(str(output / "sacurr_ppo_actor40.pt"))
    shutil.copy2(ROOT / "hardware_v11" / "configs" / "observation_spec.json", output / "observation_spec_40d.json")
    shutil.copy2(ROOT / "hardware_v11" / "configs" / "action_spec.json", output / "action_spec_2d.json")
    shutil.copy2(checkpoint / "vecnormalize.pkl", output / "vecnormalize.pkl")
    shutil.copy2(ROOT / "algorithm_v22" / "deployment" / "deployment_defaults.yaml", output / "deployment_defaults.yaml")
    shutil.copy2(ROOT / "algorithm_v22" / "deployment" / "ros2_policy_node.py", output / "ros2_policy_node.py")
    shutil.copy2(ROOT / "algorithm_v22" / "deployment" / "observation_adapter.py", output / "observation_adapter.py")
    (output / "normalization.json").write_text(json.dumps(dict(mean=norm.obs_rms.mean.tolist(),
        variance=norm.obs_rms.var.tolist(), epsilon=norm.epsilon, clip_obs=norm.clip_obs,
        reward_normalization_used_for_inference=False), indent=2), encoding="utf-8")
    manifest = dict(checkpoint=str(checkpoint), global_step=int(model.num_timesteps),
        actor_kind="deterministic PPO Gaussian mean with Box clipping", observation_dim=40,
        action_dim=2, action_axes=["normalized linear.x", "normalized angular.z"],
        action_scales=[0.48, 3.0], action_units=["m/s", "rad/s"],
        control_hz=20, hardware_lock_sha256=metadata.get("hardware_lock_sha256"),
        maximum_action_error=float(np.max(np.abs(actual - expected))),
        equivalence_samples=len(raw), no_vehicle_connection=True,
        artifacts={p.name: file_sha(p) for p in output.iterdir() if p.is_file()})
    (output / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    norm.close()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output), indent=2))
