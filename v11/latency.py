"""Local no-delivery-lag counterfactual on frozen v1.0 policy trajectories."""
import copy
from collections import Counter

from v11.audit import OLD, OUTPUT, execute_episode, write
from v11.environment import ExperimentEnv
from scripts.train import load_bundle


class LatencyProbe(ExperimentEnv):
    def reset(self, **kwargs):
        self.probe = Counter()
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, done, cutoff, info = super().step(action)
        self.probe["control_steps"] += 1
        if not obs[28]:
            self.probe["invalid_steps"] += 1
            # The waiting sensor frames were already acquired in this control step.
            camera_now = self.pending["camera"][-1][1] if self.pending["camera"] else self.detection
            scan_now = self.pending["lidar"][-1][1] if self.pending["lidar"] else self.scan
            if self.detection is None and camera_now is not None:
                self.probe["no_delivered_camera_but_detected_waiting"] += 1
            shadow = copy.copy(self.fusion)
            shadow.associate(camera_now, scan_now)
            immediate = shadow.observation(self.data.time, self.pose, self.measured)
            if immediate[4]:
                self.probe["would_match_with_both_current_packets"] += 1
                self.probe["recoverable_from_"+info["audit"]["reason"]] += 1
        return obs,reward,done,cutoff,info


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    model, norm, meta = load_bundle(OLD/"step_0010240")
    env = LatencyProbe(meta["environment"],audit=True)
    totals, episodes = Counter(), []
    try:
        for seed in range(5201,5213):
            row = execute_episode(env,model,norm,seed)
            totals.update(env.probe)
            episodes.append(dict(seed=seed,outcome=row["outcome"],counts=dict(env.probe)))
    finally:
        env.close()
        norm.close()
    data = dict(scope="same fixed trajectories, alternative association only, no policy rollout changes",
                totals=dict(totals), episodes=episodes)
    write(OUTPUT/"audit/delivery_counterfactual.json", data)
    print(dict(totals))
