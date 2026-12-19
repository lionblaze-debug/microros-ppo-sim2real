"""Only the locked hardware environment is eligible for this short PPO integration test."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.config import ROOT
from hardware_v11.environment import HardwareEnv
from hardware_v11.model import PACKAGE, TIMING
from hardware_v11.verify import OUT
from scripts.train import save_bundle, sha, source_hashes


def hashes():
    relevant = ("clock.py","control.py","environment.py","fusion.py","model.py","radar.py","vision.py",
                "configs/sensor_timing.yaml","configs/observation_spec.json","configs/action_spec.json")
    result = source_hashes()
    result.update({(PACKAGE/name).relative_to(ROOT).as_posix():sha(PACKAGE/name) for name in relevant})
    return result


def load_policy(path):
    path = Path(path)
    meta = json.loads((path/"metadata.json").read_text())
    if meta.get("hardware_version")!="1.1" or meta.get("observation_shape")!=[40]:
        raise ValueError("This viewer requires the paired 40D hardware v1.1 checkpoint")
    if meta["source_hashes"]!=hashes():
        raise ValueError("Environment or sensor lock differs")
    if any(sha(path/name)!=digest for name,digest in meta["artifacts"].items()):
        raise ValueError("Weights and normalization hash mismatch")
    vector = DummyVecEnv([HardwareEnv])
    norm = VecNormalize.load(path/"vecnormalize.pkl",vector)
    norm.training = norm.norm_reward = False
    model = PPO.load(path/"model.zip",env=norm,device="cpu")
    if model.num_timesteps!=meta["steps"]:
        raise ValueError("Checkpoint timestep mismatch")
    return model,norm


def main(steps,name):
    tests = [OUT/"verification.json",OUT/"specialized.json"]
    a,b = [json.loads(p.read_text()) for p in tests]
    if a.get("gymnasium")!="pass" or not b["tracking"]["fusion_reacquired"]:
        raise ValueError("Complete the full verification and specialized tests first")
    torch.set_num_threads(1)
    lock = dict(hardware_version="1.1", observation_shape=[40], sensor_modes=["rotating","fast","track"],
                source_hashes=hashes(), verification_sha256={p.name:sha(p) for p in tests})
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"hardware_lock.json").write_text(json.dumps(lock,indent=2))
    norm = VecNormalize(DummyVecEnv([HardwareEnv]),norm_reward=True,clip_obs=10.)
    model = PPO("MlpPolicy",norm,n_steps=128,batch_size=64,n_epochs=2,seed=16313,
                device="cpu",policy_kwargs={"net_arch":[64,64]})
    start = perf_counter()
    try:
        before = torch.cat([p.detach().ravel().clone() for p in model.policy.parameters()])
        model.learn(steps)
        elapsed = perf_counter()-start
        after = torch.cat([p.detach().ravel() for p in model.policy.parameters()])
        change = torch.linalg.vector_norm(after-before).item()
        if not torch.isfinite(after).all() or not change>0:
            raise AssertionError("PPO parameter update did not complete normally")
        checkpoint = OUT/"checkpoints"/name
        save_bundle(checkpoint,model,norm,lock)
    finally:
        norm.close()
    policy,norm = load_policy(checkpoint)
    try:
        obs = norm.reset()
        action,_ = policy.predict(obs,deterministic=True)
        assert obs.shape==(1,40) and action.shape==(1,2) and np.isfinite(action).all()
    finally:
        norm.close()
    report = dict(actual_transitions=model.num_timesteps,wall_seconds=elapsed,steps_per_second=model.num_timesteps/elapsed,
                  parameter_change_l2=change,locked_model=str(checkpoint),checkpoint_roundtrip="pass")
    (OUT/"ppo_smoke.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,choices=[128,256,512],default=512)
    parser.add_argument("--name",default="smoke_00512_ros")
    args = parser.parse_args()
    if Path(args.name).name!=args.name or args.name in (".",".."):
        parser.error("Use a checkpoint basename")
    main(args.steps,args.name)
