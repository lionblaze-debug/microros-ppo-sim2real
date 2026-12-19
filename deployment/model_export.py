"""Export a CPU TorchScript MLP that consumes the raw 34-element contract."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from envs.config import ROOT
from scripts.train import load_bundle, sha


class Actor(nn.Module):
    def __init__(self, model, norm):
        super().__init__()
        self.features = model.policy.mlp_extractor.policy_net
        self.head = model.policy.action_net
        self.register_buffer("mean", torch.as_tensor(norm.obs_rms.mean.copy()))
        self.register_buffer("variance", torch.as_tensor(norm.obs_rms.var.copy()))
        self.epsilon = norm.epsilon
        self.clip = norm.clip_obs

    def forward(self, raw_observation):
        normalized = ((raw_observation-self.mean)/torch.sqrt(self.variance+self.epsilon))
        normalized = normalized.clamp(-self.clip, self.clip).float()
        return self.head(self.features(normalized)).clamp(-1., 1.)


def export(checkpoint, output):
    torch.set_num_threads(1)
    model, norm, metadata = load_bundle(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    actor = torch.jit.script(Actor(model, norm).eval())
    rng = np.random.default_rng(8457)
    lo, hi = norm.observation_space.low, norm.observation_space.high
    raw = rng.uniform(lo, hi, (16, 34)).astype(np.float32)
    expected, _ = model.predict(norm.normalize_obs(raw), deterministic=True)
    with torch.no_grad():
        result = actor(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
    actor.save(str(output/"standard_ppo_actor.pt"))
    for source, name in [("model.zip", "standard_ppo_best.zip"),
                         ("vecnormalize.pkl", "standard_ppo_vecnormalize.pkl")]:
        shutil.copy2(checkpoint/source, output/name)
    for name in ("observation_spec.json", "action_spec.json"):
        shutil.copy2(ROOT/"configs"/name, output/name)
    manifest = dict(checkpoint=str(checkpoint), metadata=metadata,
                    maximum_export_error=float(np.abs(result-expected).max()),
                    artifacts={p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "export.json"})
    (output/"export.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    norm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/models")
    args = parser.parse_args()
    export(args.checkpoint, args.output)
