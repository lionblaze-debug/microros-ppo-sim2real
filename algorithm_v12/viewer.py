"""Load v1.2 PPO bundles through the existing substep MuJoCo viewer."""
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze
from algorithm_v12.train import recurrent_class
from hardware_v11 import smoke, viewer
from hardware_v11.environment import HardwareEnv
from hardware_v11.viewer_playback import DisplayEnv
from scripts.train_hardware_v11 import digest


class PolicySession:
    def __init__(self, model):
        self.model = model
        self.warming_up = True
        self.reset()

    def reset(self):
        self.state = None
        self.episode_start = np.array([True])

    def predict(self, obs, deterministic=True):
        action,state = self.model.predict(obs,state=self.state,episode_start=self.episode_start,
                                          deterministic=deterministic)
        if self.warming_up:
            # The existing viewer performs a prediction before opening the window.
            self.warming_up = False
        else:
            self.state = state
            self.episode_start[:] = False
        return action,state


def load_bundle(path):
    path = Path(path)
    meta = json.loads((path/"metadata.json").read_text(encoding="utf-8"))
    if "recurrent" not in meta:
        return smoke.load_policy(path)
    if meta["hardware_lock_sha256"] != freeze() or meta["observation_shape"]!=[40] or meta["action_shape"]!=[2]:
        raise ValueError("Incompatible frozen environment")
    for name in ("model.zip","vecnormalize.pkl"):
        if digest(path/name)!=meta["artifacts"][name]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    vec = DummyVecEnv([HardwareEnv])
    try:
        norm = VecNormalize.load(path/"vecnormalize.pkl",vec)
        norm.training = norm.norm_reward = False
        cls = recurrent_class() if meta["recurrent"] else PPO
        model = cls.load(path/"model.zip",env=norm,device="cpu")
        if model.num_timesteps != meta["steps"]:
            raise ValueError("Checkpoint timestep mismatch")
        return model,norm
    except BaseException:
        vec.close()
        raise


def main():
    active = None
    original_load = smoke.load_policy
    original_display = viewer.DisplayEnv
    original_overlay = viewer.overlay

    def load_session(path):
        nonlocal active
        header = json.loads((path/"metadata.json").read_text(encoding="utf-8"))
        model,norm = load_bundle(path) if "recurrent" in header else original_load(path)
        active = PolicySession(model)
        return active,norm

    class ResearchDisplay(DisplayEnv):
        last_terminal = ""

        def reset(self, **kwargs):
            if active is not None:
                active.reset()
            self.command = np.zeros(2)
            self.lost_for = 0.
            self.reacquired = 0
            self.ever_fused = False
            return super().reset(**kwargs)

        def step(self, action):
            self.command = np.asarray(action).copy()
            obs,reward,done,truncated,info = super().step(action)
            if obs[28]:
                self.reacquired += int(self.ever_fused and self.lost_for>0.)
                self.ever_fused = True
                self.lost_for = 0.
            else:
                self.lost_for += self.cfg["control_dt"]
            if done or truncated:
                self.last_terminal = info["outcome"]
            return obs,reward,done,truncated,info

    def overlay(sim, laser, fps, details):
        scale,pos,label,_ = original_overlay(sim,laser,fps,False)
        if details:
            label += (f"\nPPO action {np.round(sim.command,2)}  |  camera {sim.detection is not None}  "
                      f"|  fusion {sim.fusion.valid}\nLoss {sim.lost_for:.2f}s  |  recovered {sim.reacquired}"
                      f"  |  last end {sim.last_terminal or '--'}")
        return scale,pos,label,None

    try:
        smoke.load_policy = load_session
        viewer.DisplayEnv = ResearchDisplay
        viewer.overlay = overlay
        viewer.main()
    finally:
        smoke.load_policy = original_load
        viewer.DisplayEnv = original_display
        viewer.overlay = original_overlay


if __name__=="__main__":
    main()
