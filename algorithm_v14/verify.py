"""Test raw-action parity, masked gradients, and the real simulation rollout."""
import io

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v12.diagnose import save
from algorithm_v14.env import ExperimentEnv, OUT
from algorithm_v14.ppo import ConsistencyPPO, safety_loss
from algorithm_v14.train import Record, lock


def learn(cls,weight):
    env=VecNormalize(DummyVecEnv([lambda:Monitor(ExperimentEnv(enabled=True,level=4))]))
    try:
        options={"lambda_s":weight} if cls is ConsistencyPPO else {}
        model=cls("MlpPolicy",env,n_steps=128,batch_size=32,n_epochs=2,seed=784999,device="cpu",**options)
        if cls is PPO:
            model.lambda_s=0.
        cb=Record(4,io.StringIO())
        model.learn(128,callback=cb)
        return ([p.detach().cpu().clone() for p in model.policy.parameters()],
                env.obs_rms.mean.copy(),getattr(model,"initial_gradient_probe",None),
                cb.verified_rollouts,cb.intervened)
    finally:
        env.close()


def main():
    torch.set_num_threads(1)
    mean=torch.tensor([[.5,.2],[.3,1.4]],requires_grad=True)
    tutor=torch.zeros_like(mean,requires_grad=True)
    zero=safety_loss(mean,tutor,torch.zeros(2))
    assert zero.item()==0.
    s=safety_loss(mean,tutor,torch.tensor([0.,1.]))
    s.backward()
    assert tutor.grad is None and torch.equal(mean.grad[0],torch.zeros(2))
    assert torch.count_nonzero(mean.grad[1])==2
    baseline=learn(PPO,0.)
    null=learn(ConsistencyPPO,0.)
    assert all(torch.equal(a,b) for a,b in zip(baseline[0],null[0]))
    np.testing.assert_array_equal(baseline[1],null[1])
    nonzero=learn(ConsistencyPPO,.05)
    grad=nonzero[2]
    assert grad and grad["aux_unweighted"]>0 and grad["aux_weighted"]>0
    assert not all(torch.equal(a,b) for a,b in zip(null[0],nonzero[0]))
    save(OUT/"environment_lock.json",lock())
    save(OUT/"gradient_tests.json",dict(status="PASS",base_ppo_exact_at_zero=True,
        stop_gradient=True,masked_zeros_safe=True,nonzero_changes_parameters=True,
        steps_per_smoke=128,total_smoke_steps=384,verified_rollouts=baseline[3]+null[3]+nonzero[3],
        interventions=nonzero[4],observed_gradient=grad,analytic_weighted_scales={
            str(w):w*grad["aux_unweighted"]/grad["ppo"] for w in (.01,.05,.1)}))
    print(grad,flush=True)


if __name__=="__main__":
    main()
