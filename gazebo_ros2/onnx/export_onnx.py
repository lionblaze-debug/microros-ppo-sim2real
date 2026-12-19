#!/usr/bin/env python3
"""Export the bundled pure-PPO checkpoint (checkpoints/step_000794624) to ONNX.

The exported graph is the deterministic actor only:

    observation (float32, [N, 40], raw hardware_v11 contract)
        -> clip((x - mean) / sqrt(var + epsilon), -clip_obs, clip_obs)   # frozen VecNormalize
        -> Linear(40,128) -> Tanh -> Linear(128,128) -> Tanh -> Linear(128,2)
        -> clamp(action, -1, 1)

It does not depend on Stable-Baselines3, Gymnasium or MuJoCo at inference time.
Only PyTorch (export) + onnx + onnxruntime (verification) are required:

    pip install torch numpy onnx onnxruntime

Usage:
    python export_onnx.py --checkpoint ../../checkpoints/step_000794624 --output .

Note: on Windows the verification step is executed in a child process
(verify_onnx.py) because importing torch and onnx in the same interpreter can
crash on some protobuf builds. On Linux this is harmless as well.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

OBS_DIM = 40
ACT_DIM = 2
EXPECTED_HW_LOCK = "a2f4547d1e30255e45f25d2d1678deba40c6e39a702ba40f5a61f1bef2510959"


# --------------------------------------------------------------------------- #
# 1. Loading the checkpoint without importing Stable-Baselines3
# --------------------------------------------------------------------------- #
def _install_unpickle_stubs() -> None:
    """VecNormalize was pickled with SB3/Gymnasium classes; stub them for unpickling."""

    class RunningMeanStd:  # noqa: D401 - data holder
        pass

    class VecNormalize:
        pass

    class Box:
        pass

    def stub(name: str, **attrs) -> None:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules.setdefault(name, module)

    stub("stable_baselines3")
    stub("stable_baselines3.common")
    stub("stable_baselines3.common.running_mean_std", RunningMeanStd=RunningMeanStd)
    stub("stable_baselines3.common.vec_env")
    stub("stable_baselines3.common.vec_env.vec_normalize", VecNormalize=VecNormalize)
    stub("gymnasium")
    stub("gymnasium.spaces", Box=Box)
    stub("gymnasium.spaces.box", Box=Box)


def load_checkpoint(checkpoint: Path) -> dict:
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    obs_dim = metadata.get("observation_dim", metadata.get("obs_dim"))
    if obs_dim != OBS_DIM or metadata.get("action_dim") != ACT_DIM:
        raise ValueError(f"Only the locked 40D->2D actor can be exported, got {obs_dim}/{metadata.get('action_dim')}")
    lock = metadata.get("hardware_lock_sha256")
    if lock != EXPECTED_HW_LOCK:
        raise ValueError(f"hardware_lock_sha256 mismatch: {lock}")
    for flag in ("safety_shield", "bc_used", "teacher_used", "actor_privileged_state"):
        if metadata.get(flag):
            raise ValueError(f"Refusing non-pure-PPO checkpoint: {flag}={metadata.get(flag)}")

    _install_unpickle_stubs()
    with (checkpoint / "vecnormalize.pkl").open("rb") as stream:
        norm = pickle.load(stream)
    stats = dict(
        mean=np.asarray(norm.obs_rms.mean, dtype=np.float64),
        var=np.asarray(norm.obs_rms.var, dtype=np.float64),
        epsilon=float(norm.epsilon),
        clip_obs=float(norm.clip_obs),
        norm_obs=bool(getattr(norm, "norm_obs", True)),
    )
    if stats["mean"].shape != (OBS_DIM,) or stats["var"].shape != (OBS_DIM,):
        raise ValueError("VecNormalize statistics are not 40-dimensional")
    if not stats["norm_obs"]:
        raise ValueError("Paired VecNormalize has norm_obs=False; cannot embed normalization")

    with zipfile.ZipFile(checkpoint / "model.zip") as archive:
        state = torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
        sb3_version = archive.read("_stable_baselines3_version").decode().strip()
    expected_keys = (
        "mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.0.bias",
        "mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias",
        "action_net.weight", "action_net.bias",
    )
    missing = [key for key in expected_keys if key not in state]
    if missing:
        raise ValueError(f"Unexpected policy state_dict, missing {missing}")
    if tuple(state["mlp_extractor.policy_net.0.weight"].shape) != (128, OBS_DIM):
        raise ValueError("Unexpected actor input layer shape")

    return dict(metadata=metadata, sb3_version=sb3_version, stats=stats, state=state)


# --------------------------------------------------------------------------- #
# 2. Actor graph
# --------------------------------------------------------------------------- #
class Actor40(nn.Module):
    """Deterministic PPO actor with frozen VecNormalize statistics embedded."""

    def __init__(self, stats: dict, state: dict):
        super().__init__()
        self.register_buffer("obs_mean", torch.tensor(stats["mean"], dtype=torch.float32))
        self.register_buffer("obs_var", torch.tensor(stats["var"], dtype=torch.float32))
        self.register_buffer("act_low", torch.full((ACT_DIM,), -1.0))
        self.register_buffer("act_high", torch.full((ACT_DIM,), 1.0))
        self.epsilon = float(stats["epsilon"])
        self.clip_obs = float(stats["clip_obs"])
        self.fc1 = nn.Linear(OBS_DIM, 128)
        self.fc2 = nn.Linear(128, 128)
        self.head = nn.Linear(128, ACT_DIM)
        self.act = nn.Tanh()
        with torch.no_grad():
            self.fc1.weight.copy_(state["mlp_extractor.policy_net.0.weight"])
            self.fc1.bias.copy_(state["mlp_extractor.policy_net.0.bias"])
            self.fc2.weight.copy_(state["mlp_extractor.policy_net.2.weight"])
            self.fc2.bias.copy_(state["mlp_extractor.policy_net.2.bias"])
            self.head.weight.copy_(state["action_net.weight"])
            self.head.bias.copy_(state["action_net.bias"])

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = (observation - self.obs_mean) / torch.sqrt(self.obs_var + self.epsilon)
        normalized = torch.clamp(normalized, -self.clip_obs, self.clip_obs).float()
        hidden = self.act(self.fc1(normalized))
        hidden = self.act(self.fc2(hidden))
        raw_action = self.head(hidden)
        return torch.maximum(torch.minimum(raw_action, self.act_high), self.act_low)


# --------------------------------------------------------------------------- #
# 3. Helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_observations(count: int, seed: int) -> np.ndarray:
    """Random raw 40D vectors inside the contract bounds (same ranges as hardware_v11)."""
    rng = np.random.default_rng(seed)
    x = np.empty((count, OBS_DIM), dtype=np.float32)
    x[:, 0:24] = rng.uniform(0.0, 12.0, (count, 24))           # scan sectors, metres
    x[:, 24:26] = rng.uniform(-3.0, 3.0, (count, 2))           # dx, dy metres
    x[:, 26:28] = rng.uniform(-1.0, 1.0, (count, 2))           # dvx, dvy m/s
    x[:, 28] = rng.integers(0, 2, count)                        # fusion visible bit
    x[:, 29] = rng.uniform(0.0, 0.55, count)                  # fusion age, s
    x[:, 30] = rng.uniform(-0.48, 0.48, count)                 # v m/s
    x[:, 31] = rng.uniform(-3.0, 3.0, count)                   # omega rad/s
    x[:, 32] = rng.uniform(-0.48, 0.48, count)                 # last v cmd
    x[:, 33] = rng.uniform(-3.0, 3.0, count)                   # last omega cmd
    x[:, 34:36] = rng.uniform(-1.0, 1.0, (count, 2))           # sin/cos camera bearing
    x[:, 36] = rng.integers(0, 2, count)                        # camera valid bit
    x[:, 37] = rng.uniform(0.0, 0.22, count)                  # camera age, s
    x[:, 38:40] = rng.uniform(-0.35, 0.35, (count, 2))         # gimbal pan/tilt rad
    return x


# --------------------------------------------------------------------------- #
# 4. Main export
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="checkpoint folder (model.zip, vecnormalize.pkl, metadata.json)")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--latency-iters", type=int, default=2000)
    args = parser.parse_args()

    torch.set_num_threads(1)
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = checkpoint.parents[1]  # repo root: <root>/checkpoints/<step>

    bundle = load_checkpoint(checkpoint)
    stats, state, metadata = bundle["stats"], bundle["state"], bundle["metadata"]
    actor = Actor40(stats, state).eval()

    # ---- export -----------------------------------------------------------
    sample = torch.from_numpy(sample_observations(1, args.seed))
    onnx_path = output / "actor40.onnx"
    torch.onnx.export(
        actor, (sample,), str(onnx_path),
        input_names=["observation"], output_names=["action"],
        opset_version=args.opset, do_constant_folding=True, dynamo=False,
        dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
    )
    print(f"[export] wrote {onnx_path} ({onnx_path.stat().st_size} bytes)")

    # ---- torch reference outputs ------------------------------------------
    raw = sample_observations(args.samples, args.seed)
    with torch.inference_mode():
        expected = actor(torch.from_numpy(raw)).numpy()
    vectors = output / "parity_vectors.npz"
    np.savez_compressed(vectors, raw_observations=raw, expected_actions=expected.astype(np.float32))

    normalization = dict(
        observation_dim=OBS_DIM, norm_obs=True, clip_obs=stats["clip_obs"], epsilon=stats["epsilon"],
        mean=stats["mean"].tolist(), variance=stats["var"].tolist(),
        note="Already embedded inside actor40.onnx. A caller feeding raw 40D values must NOT normalize again.",
    )
    (output / "normalization.json").write_text(json.dumps(normalization, indent=2), encoding="utf-8")

    import shutil
    for source, name in ((root / "hardware_v11/configs/observation_spec.json", "observation_spec_40d.json"),
                         (root / "hardware_v11/configs/action_spec.json", "action_spec_2d.json")):
        if source.is_file():
            shutil.copy2(source, output / name)

    # ---- onnxruntime parity (separate process: avoids torch+onnx clash) ----
    report_path = output / "parity_report.json"
    command = [sys.executable, str(Path(__file__).resolve().with_name("verify_onnx.py")),
               "--model", str(onnx_path), "--vectors", str(vectors),
               "--report", str(report_path), "--seed", str(args.seed),
               "--latency-iters", str(args.latency_iters)]
    subprocess.run(command, check=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(
        checkpoint=str(checkpoint),
        global_step=metadata.get("global_step"),
        stage=metadata.get("stage"),
        algorithm_version=metadata.get("algorithm_version"),
        sb3_version=bundle["sb3_version"],
        hardware_lock_sha256=metadata.get("hardware_lock_sha256"),
        architecture="Linear(40,128)-Tanh-Linear(128,128)-Tanh-Linear(128,2)-clamp(-1,1) + embedded VecNormalize",
        observation="raw 40D hardware_v11 contract, float32 [batch,40]",
        action="bounded normalized [linear.x/0.48, angular.z/3.0], float32 [batch,2]",
        physical_mapping=dict(linear_x_scale=0.48, angular_z_scale=3.0, control_hz=20),
        torch_version=torch.__version__,
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = dict(
        checkpoint=str(checkpoint), global_step=metadata.get("global_step"),
        artifacts={name: sha256_file(output / name) for name in (
            "actor40.onnx", "normalization.json", "observation_spec_40d.json", "action_spec_2d.json",
            "parity_report.json", "parity_vectors.npz") if (output / name).is_file()},
    )
    (output / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[export] done:", json.dumps({"status": report["status"], "parity": report["parity"],
                                        "latency_ms": report["latency_ms"], "actor_sha256": report["actor_sha256"]}))


if __name__ == "__main__":
    main()
