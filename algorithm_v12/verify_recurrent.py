"""Check episode masking and real rollout integration for the pinned RecurrentPPO."""
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v12.diagnose import OUT, save
from algorithm_v12.train import ResearchEnv, recurrent_class
from algorithm_v12.viewer import PolicySession


class ShortEpisode(ResearchEnv):
    def __init__(self, duration, terminate=False):
        super().__init__(level=1)
        self.base_config["episode_seconds"] = duration
        self.terminate = terminate

    def step(self, action):
        obs,reward,done,truncated,info = super().step(action)
        if self.terminate and truncated:
            return obs,reward,True,False,info
        return obs,reward,done,truncated,info


def main():
    torch.set_num_threads(1)
    vec = VecNormalize(DummyVecEnv([lambda:ShortEpisode(.10),lambda:ShortEpisode(.15,True)]))
    callback_flags = set()
    try:
        cls = recurrent_class()
        model = cls("MlpLstmPolicy",vec,n_steps=8,batch_size=8,n_epochs=1,seed=18,device="cpu",
                    policy_kwargs=dict(lstm_hidden_size=56,n_lstm_layers=1,net_arch=dict(pi=[32],vf=[32])))
        def callback(local, glob):
            for done, info in zip(local["dones"],local["infos"]):
                if done:
                    callback_flags.add(bool(info["TimeLimit.truncated"]))
            return True
        model.learn(16,callback=callback)
        assert callback_flags=={False,True}
        obs = vec.reset()
        _,state = model.predict(obs,episode_start=np.ones(2,bool),deterministic=True)
        starts = np.array([True,False])
        mixed,new = model.predict(obs,state=state,episode_start=starts,deterministic=True)
        fresh,_ = model.predict(obs,episode_start=np.ones(2,bool),deterministic=True)
        np.testing.assert_allclose(mixed[0],fresh[0],atol=1e-6)
        assert mixed.shape==(2,2) and new[0].shape==(1,2,56)
        assert not np.allclose(mixed[1],fresh[1])
        session=PolicySession(model)
        session.predict(obs[0])
        first,_=session.predict(obs[0])
        session.predict(obs[1])
        session.reset()
        repeated,_=session.predict(obs[0])
        np.testing.assert_allclose(first,repeated,atol=1e-6)
    finally:
        vec.close()
    save(OUT/"recurrent_validation.json",dict(status="PASS",test_only_transitions=16,
        two_environments=True,truncated_and_terminated_rollouts=True,
        per_environment_mask=True,viewer_warmup_and_reset=True,
        hidden_and_cell_shape=[1,2,56]))


if __name__=="__main__":
    main()
