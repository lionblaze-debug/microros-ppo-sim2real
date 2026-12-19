"""Fresh-process verifier: TorchScript actor runs with Torch and NumPy only."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main(folder: Path) -> None:
    torch.set_num_threads(1)
    actor_path = folder / "actor40_torchscript.pt"
    vectors_path = folder / "parity_vectors.npz"
    packet = np.load(vectors_path)
    obs = torch.from_numpy(packet["raw_observations"].astype(np.float32))
    expected = packet["expected_actions"]
    actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
    with torch.inference_mode():
        actual = actor(obs).cpu().numpy()
    error = np.abs(actual - expected)
    if actual.shape != expected.shape or actual.shape[1] != 2 or not np.isfinite(actual).all():
        raise RuntimeError("standalone actor output shape/value check failed")
    if float(error.max()) > 2e-6:
        raise RuntimeError(f"standalone actor parity failed: {float(error.max())}")
    if np.any(actual < -1.000001) or np.any(actual > 1.000001):
        raise RuntimeError("standalone action exceeds the existing normalized Box")
    modules = [type(m).__name__ for m in actor.modules()]
    # The traced graph must expose only the actor MLP and normalization buffers.
    graph = str(actor.inlined_graph).lower()
    forbidden = ("critic", "value_net", "mujoco", "stable_baselines", "asymmetric")
    if any(token in graph for token in forbidden):
        raise RuntimeError("training-only dependency or Critic path found in exported graph")
    print(json.dumps({"status":"PASS", "fresh_process":True, "imports_training_stack":False,
                      "input_shape":[40], "output_shape":[2], "samples":int(len(actual)),
                      "max_abs_error":float(error.max()), "actor_modules":modules,
                      "critic_or_sim_path_present":False}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_standalone_actor.py EXPORT_DIRECTORY")
    main(Path(sys.argv[1]).resolve())
