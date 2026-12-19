"""Shield-consistency objective for continuous-action SB3 PPO."""
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.functional import mse_loss
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.utils import explained_variance


class Batch(NamedTuple):
    ppo: object
    safe: torch.Tensor
    mask: torch.Tensor


class SafetyBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.safe = np.zeros_like(self.actions)
        self.mask = np.zeros((self.buffer_size,self.n_envs,1),dtype=np.float32)
        self.distortion = np.zeros_like(self.mask)
        self.reason = np.full(self.mask.shape,"",dtype="<U40")

    def record(self, info, scales):
        for i,entry in enumerate(info):
            d = entry["safety"]
            self.safe[self.pos,i] = np.asarray(d["applied"])/scales
            self.mask[self.pos,i,0] = d["intervened"]
            self.distortion[self.pos,i,0] = d["distortion"]
            self.reason[self.pos,i,0] = d["reason"]

    def _get_samples(self,batch_inds,env=None):
        ppo = super()._get_samples(batch_inds,env)
        # SB3's permutation indexes an env-major flattening. These arrays are not mutated.
        worker,step = np.divmod(batch_inds,self.buffer_size)
        return Batch(ppo,self.to_torch(self.safe[step,worker]),self.to_torch(self.mask[step,worker,0]))


def safety_loss(mean, target, mask):
    # The Gaussian mean is unconstrained, as are the actions used by the PPO ratio.
    # The teacher is the clipped normalised command, before the one-tick motor queue.
    err = (mean-target.detach()).square().mean(dim=-1)
    return (err*mask).sum()/mask.sum().clamp_min(1.)


class ConsistencyPPO(PPO):
    def __init__(self,*args,lambda_s=0.,**kwargs):
        if not np.isfinite(lambda_s) or lambda_s<0:
            raise ValueError("lambda_s must be finite and nonnegative")
        self.lambda_s=float(lambda_s)
        if self.lambda_s:
            kwargs["rollout_buffer_class"]=SafetyBuffer
        super().__init__(*args,**kwargs)

    def train(self):
        if not self.lambda_s:
            return super().train()
        # Continuous Box variant of SB3 v2.7.1 PPO.train (MIT).
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip=self.clip_range(self._current_progress_remaining)
        clip_v=None if self.clip_range_vf is None else self.clip_range_vf(self._current_progress_remaining)
        metrics=defaultdict(list)
        stopped=False
        probed=False
        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                p=batch.ppo
                value,lp,entropy=self.policy.evaluate_actions(p.observations,p.actions)
                value=value.flatten()
                adv=p.advantages
                if self.normalize_advantage and len(adv)>1:
                    adv=(adv-adv.mean())/(adv.std()+1e-8)
                delta=lp-p.old_log_prob
                ratio=delta.exp()
                policy=-torch.minimum(adv*ratio,adv*ratio.clamp(1-clip,1+clip)).mean()
                pred=value if clip_v is None else p.old_values+(value-p.old_values).clamp(-clip_v,clip_v)
                critic=mse_loss(p.returns,pred)
                entropy_loss=-entropy.mean() if entropy is not None else lp.mean()
                primary=policy+self.ent_coef*entropy_loss+self.vf_coef*critic
                mean=self.policy.get_distribution(p.observations).distribution.mean
                aux=safety_loss(mean,batch.safe,batch.mask)
                total=primary+self.lambda_s*aux
                if not probed and batch.mask.any():
                    params=list(self.policy.parameters())
                    def size(loss):
                        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                        return float(torch.stack([g.square().sum() for g in grads if g is not None]).sum().sqrt())
                    probe=dict(ppo=size(primary),aux_unweighted=size(aux),
                        aux_weighted=size(self.lambda_s*aux),ppo_loss=float(primary.detach()),
                        safety_loss=float(aux.detach()))
                    if not hasattr(self,"initial_gradient_probe"):
                        self.initial_gradient_probe=probe
                    for name,value in probe.items():
                        self.logger.record(f"gradient/{name}",value)
                    probed=True
                kl=((ratio-1)-delta).detach().mean().item()
                for name,value in dict(approx_kl=kl,clip_fraction=(abs(ratio-1)>clip).float().mean(),
                    policy_gradient_loss=policy,value_loss=critic,entropy_loss=entropy_loss,
                    ppo_loss=primary,safety_loss=aux,loss=total,intervention_fraction=batch.mask.mean()).items():
                    metrics[name].append(float(value.detach()) if isinstance(value,torch.Tensor) else value)
                if self.target_kl is not None and kl>1.5*self.target_kl:
                    stopped=True
                    break
                self.policy.optimizer.zero_grad()
                total.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm,error_if_nonfinite=True)
                metrics["gradient_norm"].append(float(norm))
                self.policy.optimizer.step()
            self._n_updates+=1
            if stopped:
                break
        for name,values in metrics.items():
            self.logger.record(f"train/{name}",float(np.mean(values)))
        self.logger.record("train/clip_range",clip)
        self.logger.record("train/n_updates",self._n_updates)
        self.logger.record("train/explained_variance",
            explained_variance(self.rollout_buffer.values.flatten(),self.rollout_buffer.returns.flatten()))
