"""Short BC-regularized PPO follow-up, triggered by BC-PPO contact regression."""
import json
from pathlib import Path
import time

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common import policies
from stable_baselines3.common import utils
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from gymnasium import spaces

from algorithm_v12.diagnose import freeze,save
from algorithm_v14.train import ARCH,PARAMS
from algorithm_v18.env import Stage1Env
from algorithm_v18.evaluate import evaluate
from algorithm_v18.experiment import OUT,DEV_SEEDS,locked_manifest
from algorithm_v18.train_ppo import SCREEN_SEEDS,save_checkpoint

SEEDS=(818001,818101)
STEPS=(4096,8192)
BC_LOSS_GRAD_FRACTION=.10


class BCRegularizedPPO(PPO):
    """PPO with a normalized-action mean regression term in every PPO minibatch."""
    def __init__(self,*args,bc_observations=None,bc_actions=None,bc_fraction=BC_LOSS_GRAD_FRACTION,
                 bc_max_beta=1.,**kwargs):
        self.bc_observations=np.asarray([] if bc_observations is None else bc_observations,np.float32)
        self.bc_actions=np.asarray([] if bc_actions is None else bc_actions,np.float32)
        self.bc_fraction=float(bc_fraction)
        self.bc_max_beta=float(bc_max_beta)
        self.bc_beta_last=None
        self.bc_beta_target_last=None
        self.bc_gradient_ratio_last=None
        super().__init__(*args,**kwargs)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+["bc_observations","bc_actions","bc_fraction","bc_max_beta",
            "bc_beta_last","bc_beta_target_last","bc_gradient_ratio_last"]

    def train(self):
        if len(self.bc_observations)==0 or len(self.bc_actions)==0:
            raise RuntimeError("BC regularization data was not attached to the resumed model")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range=self.clip_range(self._current_progress_remaining)
        clip_range_vf=self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf is not None else None
        entropy_losses=[]; pg_losses=[]; value_losses=[]; clip_fractions=[]; bc_losses=[]; betas=[]; kls=[]; beta_targets=[]; grad_ratios=[]
        continue_training=True; beta=None
        actor_params=(list(self.policy.mlp_extractor.policy_net.parameters())
            + list(self.policy.action_net.parameters()) + [self.policy.log_std])
        for epoch in range(self.n_epochs):
            approx_kl_divs=[]
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions=rollout_data.actions
                if isinstance(self.action_space,spaces.Discrete): actions=actions.long().flatten()
                values,log_prob,entropy=self.policy.evaluate_actions(rollout_data.observations,actions)
                values=values.flatten(); advantages=rollout_data.advantages
                if self.normalize_advantage and len(advantages)>1:
                    advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
                ratio=th.exp(log_prob-rollout_data.old_log_prob)
                policy_loss=-th.min(advantages*ratio,advantages*th.clamp(ratio,1-clip_range,1+clip_range)).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(th.mean((th.abs(ratio-1)>clip_range).float()).item())
                values_pred=values if clip_range_vf is None else rollout_data.old_values+th.clamp(
                    values-rollout_data.old_values,-clip_range_vf,clip_range_vf)
                value_loss=F.mse_loss(rollout_data.returns,values_pred); value_losses.append(value_loss.item())
                entropy_loss=-th.mean(-log_prob) if entropy is None else -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())
                bc_idx=th.randint(0,len(self.bc_observations),(len(rollout_data.observations),),device="cpu").numpy()
                raw_bc_obs=self.bc_observations[bc_idx]
                if self._vec_normalize_env is not None:
                    raw_bc_obs=self._vec_normalize_env.normalize_obs(raw_bc_obs)
                bc_obs,_=self.policy.obs_to_tensor(raw_bc_obs)
                bc_action=th.as_tensor(self.bc_actions[bc_idx],device=self.device,dtype=th.float32)
                bc_mean=self.policy.get_distribution(bc_obs).distribution.mean
                bc_loss=F.mse_loss(bc_mean,bc_action); bc_losses.append(bc_loss.item())
                if beta is None:
                    gp=th.autograd.grad(policy_loss,actor_params,retain_graph=True,allow_unused=True)
                    gb=th.autograd.grad(bc_loss,actor_params,retain_graph=True,allow_unused=True)
                    pnorm=th.sqrt(sum((g.detach().pow(2).sum() for g in gp if g is not None),th.zeros((),device=self.device)))
                    bnorm=th.sqrt(sum((g.detach().pow(2).sum() for g in gb if g is not None),th.zeros((),device=self.device)))
                    beta_target=self.bc_fraction*pnorm/(bnorm+1e-12)
                    beta=float(th.clamp(beta_target,.001,self.bc_max_beta).detach().cpu())
                    beta_targets.append(float(beta_target.detach().cpu()))
                    grad_ratios.append(float((beta*bnorm/(pnorm+1e-12)).detach().cpu()))
                    self.bc_beta_last=beta
                    self.bc_beta_target_last=float(beta_target.detach().cpu())
                    self.bc_gradient_ratio_last=grad_ratios[-1]
                with th.no_grad():
                    log_ratio=log_prob-rollout_data.old_log_prob
                    approx_kl_div=th.mean((th.exp(log_ratio)-1)-log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div>1.5*self.target_kl:
                    continue_training=False
                    break
                loss=policy_loss+self.ent_coef*entropy_loss+self.vf_coef*value_loss+beta*bc_loss
                self.policy.optimizer.zero_grad(set_to_none=True); loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step(); betas.append(beta)
            self._n_updates+=1
            if not continue_training: break
        explained=utils.explained_variance(self.rollout_buffer.values.flatten(),self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss",np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss",np.mean(pg_losses))
        self.logger.record("train/value_loss",np.mean(value_losses))
        self.logger.record("train/approx_kl",np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction",np.mean(clip_fractions))
        self.logger.record("train/loss",float(loss.item()))
        self.logger.record("train/explained_variance",explained)
        self.logger.record("train/bc_loss",float(np.mean(bc_losses)))
        self.logger.record("train/bc_beta",float(np.mean(betas)) if betas else float(beta or 0.))
        if hasattr(self.policy,"log_std"): self.logger.record("train/std",th.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates",self._n_updates,exclude="tensorboard")
        self.logger.record("train/clip_range",clip_range)
        if clip_range_vf is not None: self.logger.record("train/clip_range_vf",clip_range_vf)


def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--output-arm",default="bc_reg_ppo")
    parser.add_argument("--max-beta",type=float,default=1.)
    args=parser.parse_args(); th.set_num_threads(1)
    train=np.load(OUT/"demonstrations"/"train.npz",allow_pickle=False)
    episodes=json.loads((OUT/"demonstrations"/"episodes.json").read_text(encoding="utf-8"))["train"]
    good={int(e["seed"]) for e in episodes if e["outcome"]=="capture"}
    mask=np.isin(train["episode_seed"],np.fromiter(good,dtype=np.int64))
    bc_obs=train["observations"][mask].astype(np.float32); bc_actions=train["actions"][mask].astype(np.float32)
    results=[]
    for seed in args.seeds:
        run=OUT/"ppo"/args.output_arm/f"seed_{seed}"
        run.mkdir(parents=True,exist_ok=True)
        env=SubprocVecEnv([lambda:__import__("stable_baselines3.common.monitor",fromlist=["Monitor"]).Monitor(
            Stage1Env()) for _ in range(4)],start_method="spawn")
        env.seed(seed)
        bc_dir=OUT/"bc"/f"seed_{seed}"/"selected"
        resume=run/"step_0004096"
        if resume.exists():
            norm=VecNormalize.load(resume/"vecnormalize.pkl",env)
            norm.training=True; norm.norm_reward=True
            model=BCRegularizedPPO.load(resume/"model.zip",env=norm,device="cpu",
                bc_observations=bc_obs,bc_actions=bc_actions,bc_fraction=BC_LOSS_GRAD_FRACTION,
                bc_max_beta=args.max_beta)
            logger_dir=run/"resume_logs"
            model.set_logger(__import__("stable_baselines3.common.logger",fromlist=["configure"]).configure(str(logger_dir),["csv"]))
            history=json.loads((run/"history.json").read_text()) if (run/"history.json").exists() else []
        else:
            bc_model=PPO.load(bc_dir/"model.zip",device="cpu")
            norm=VecNormalize.load(bc_dir/"vecnormalize.pkl",env)
            norm.training=True; norm.norm_reward=True
            model=BCRegularizedPPO("MlpPolicy",norm,policy_kwargs=ARCH,seed=seed,
                bc_observations=bc_obs,bc_actions=bc_actions,bc_max_beta=args.max_beta,**PARAMS)
            model.policy.mlp_extractor.policy_net.load_state_dict(bc_model.policy.mlp_extractor.policy_net.state_dict())
            model.policy.action_net.load_state_dict(bc_model.policy.action_net.state_dict())
            model.policy.log_std.data.copy_(bc_model.policy.log_std.data)
            del bc_model
            model.set_logger(__import__("stable_baselines3.common.logger",fromlist=["configure"]).configure(str(run),["csv"]))
            norm.reset(); history=[]
        started=time.perf_counter()
        try:
            for target in STEPS:
                if target<=model.num_timesteps:
                    continue
                model.learn(target-model.num_timesteps,reset_num_timesteps=False)
                folder=run/f"step_{target:07d}"
                norm.training=False; norm.norm_reward=False
                save_checkpoint(model,norm,folder,arm=args.output_arm,seed=seed,step=target)
                metadata=json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
                metadata["policy_regularizer"]=dict(kind="teacher_action_mean_mse",gradient_fraction_target=.10,
                    beta=float(model.bc_beta_last),beta_target=float(model.bc_beta_target_last),
                    measured_bc_to_policy_gradient_ratio=float(model.bc_gradient_ratio_last),
                    beta_max=float(args.max_beta),demonstration_source="successful original expert train episodes only")
                save(folder/"metadata.json",metadata)
                seeds=SCREEN_SEEDS if target==4096 else DEV_SEEDS
                result=evaluate(model,norm,seeds,deterministic=True,
                    save_traces_to=folder/f"dev_{len(seeds)}.json")
                row=dict(seed=seed,step=target,dev_seeds=list(seeds),dev_summary=result["summary"],
                    ppo_metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                        if k.startswith("train/") and np.isfinite(v)},bc_beta=model.bc_beta_last,
                    actor_initialized_from_bc=True,fresh_critic=True,fresh_optimizer=True,
                    bc_samples=len(bc_obs),bc_loss_gradient_fraction=.10,bc_max_beta=args.max_beta,
                    bc_beta_target=model.bc_beta_target_last,bc_gradient_ratio=model.bc_gradient_ratio_last,
                    worker_spawn_records=norm.env_method("audited_spawn"),
                    elapsed_s=time.perf_counter()-started,hardware_lock_sha256=freeze())
                history.append(row); save(run/"history.json",history)
                print(f"bc_reg_ppo seed={seed} step={target} dev={result['summary']} beta={model.bc_beta_last}",flush=True)
                norm.training=True; norm.norm_reward=True
        finally: norm.close()
        results.append(dict(seed=seed,steps=8192,checkpoints=[r["dev_summary"] for r in history]))
    save(OUT/"ppo"/f"{args.output_arm}_index.json",dict(seeds=results,
        actual_ppo_interactions=8192*len(results),bc_loss_gradient_fraction=.10,bc_max_beta=args.max_beta,
        optimizer_fresh=True,holdout_used=False))

if __name__=="__main__": main()
