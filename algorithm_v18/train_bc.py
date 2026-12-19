"""Offline behavioral cloning on the 40D student observation, closed-loop selected."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v12.diagnose import freeze, save
from algorithm_v14.train import ARCH, PARAMS
from algorithm_v18.env import Stage1Env
from algorithm_v18.evaluate import evaluate, selection_key
from algorithm_v18.experiment import OUT, DEV_SEEDS
from hardware_v11.smoke import hashes as hardware_hashes
from scripts.train_hardware_v11 import digest

BC_SEEDS=(818001,818101)
SCREEN_SEEDS=tuple(range(812001,812017))
BC_EPOCHS=(10,20,30)
BATCH_SIZE=256
BC_LR=3e-4
LOG_STD_START=.20


def read_npz(name):
    return np.load(OUT/"demonstrations"/f"{name}.npz",allow_pickle=False)


def payload(model,norm,folder,*,kind,seed,trained_steps=0,bc_epochs=0):
    folder.mkdir(parents=True,exist_ok=True)
    model.save(folder/"model.zip")
    norm.save(folder/"vecnormalize.pkl")
    artifacts={name:digest(folder/name) for name in ("model.zip","vecnormalize.pkl")}
    metadata=dict(hardware_version="1.1",algorithm_version="algorithm_v18",kind=kind,seed=int(seed),
        environment=__import__("envs.config",fromlist=["load_config"]).load_config(),level=1,
        shield=False,perception="real",reward="original",initial_visibility="visible",
        observation_shape=[40],action_shape=[2],hardware_lock_sha256=freeze(),
        source_hashes=hardware_hashes(),artifacts=artifacts,steps=int(trained_steps),
        demonstration_bc_epochs=int(bc_epochs),final_holdout_used=False)
    save(folder/"metadata.json",metadata)
    return metadata


def _mean(model,obs):
    tensor,_=model.policy.obs_to_tensor(obs)
    return model.policy.get_distribution(tensor).distribution.mean


def fit(seed,train_x,train_y,val_x,val_y,train_seed_success):
    root=OUT/"bc"/f"seed_{seed}"
    if root.exists() and any(root.iterdir()): raise FileExistsError(root)
    root.mkdir(parents=True,exist_ok=True)
    env=DummyVecEnv([lambda:Stage1Env()])
    norm=VecNormalize(env,norm_obs=True,norm_reward=True,clip_obs=10.)
    # Observation statistics come only from complete training episodes.
    norm.obs_rms.update(train_x.astype(np.float64))
    norm.training=False
    norm.norm_reward=False
    model=PPO("MlpPolicy",norm,policy_kwargs=ARCH,seed=seed,**PARAMS)
    with torch.no_grad(): model.policy.log_std.fill_(float(np.log(LOG_STD_START)))
    norm_train=norm.normalize_obs(train_x).astype(np.float32)
    norm_val=norm.normalize_obs(val_x).astype(np.float32)
    x=torch.as_tensor(norm_train,dtype=torch.float32)
    y=torch.as_tensor(train_y,dtype=torch.float32)
    vx=torch.as_tensor(norm_val,dtype=torch.float32)
    vy=torch.as_tensor(val_y,dtype=torch.float32)
    actor=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
    optimizer=torch.optim.Adam(actor,lr=BC_LR)
    rng=np.random.default_rng(seed)
    dev_results=[]; best_key=None; best_state=None; best_epoch=None; epoch_rows=[]
    started=time.perf_counter(); updates=0
    for epoch in range(1,max(BC_EPOCHS)+1):
        order=rng.permutation(len(x))
        epoch_loss=[]
        for start in range(0,len(order),BATCH_SIZE):
            index=order[start:start+BATCH_SIZE]
            pred=_mean(model,x[index])
            loss=torch.mean((pred-y[index])**2)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(actor,1.0)
            optimizer.step(); epoch_loss.append(float(loss.detach())); updates+=1
        with torch.no_grad():
            val_mse=float(torch.mean((_mean(model,vx)-vy)**2))
            train_mse=float(torch.mean((_mean(model,x)-y)**2))
        epoch_rows.append(dict(epoch=epoch,train_mse=train_mse,validation_mse=val_mse,
                               train_batches=len(epoch_loss),mean_batch_mse=float(np.mean(epoch_loss))))
        if epoch not in BC_EPOCHS: continue
        screen=evaluate(model,norm,SCREEN_SEEDS,deterministic=True)
        row=dict(epoch=epoch,validation_action_mse=val_mse,closed_loop=screen["summary"])
        dev_results.append(row)
        candidate=root/f"checkpoint_epoch_{epoch:03d}"
        norm.training=False
        norm.norm_reward=False
        payload(model,norm,candidate,kind="pure_bc_candidate",seed=seed,bc_epochs=epoch)
        norm.training=False
        key=selection_key(screen["summary"])
        if best_key is None or key>best_key:
            best_key=key; best_epoch=epoch; best_state=copy.deepcopy(model.policy.state_dict())
        save(candidate/"screen.json",dict(episodes=screen["episodes"],summary=screen["summary"]))
        print(f"BC seed={seed} epoch={epoch} mse={val_mse:.5f} screen={screen['summary']}",flush=True)
    if best_state is None: raise RuntimeError("No closed-loop BC checkpoint was evaluated")
    model.policy.load_state_dict(best_state)
    model.num_timesteps=0
    metadata=payload(model,norm,root/"selected",kind="pure_bc",seed=seed,bc_epochs=best_epoch)
    save(root/"training.json",dict(seed=seed,seed_episodes=train_seed_success,
        network_architecture=ARCH,batch_size=BATCH_SIZE,learning_rate=BC_LR,
        loss="mean squared error of normalized 2D Gaussian action mean",
        log_std_initial=float(np.log(LOG_STD_START)),log_std_final=model.policy.log_std.detach().cpu().numpy().tolist(),
        training_samples=len(train_x),validation_samples=len(val_x),updates=updates,
        epochs=epoch_rows,closed_loop_checkpoints=dev_results,selected_epoch=best_epoch,
        selection_rule="capture rate, then fewer collisions, fewer timeouts, less stopped time, then smaller mean minimum distance",
        observation_rms_mean=norm.obs_rms.mean.tolist(),observation_rms_std=np.sqrt(norm.obs_rms.var+norm.epsilon).tolist(),
        normalizer_pair=metadata["artifacts"]["vecnormalize.pkl"],wall_seconds=time.perf_counter()-started))
    norm.close()
    return root/"selected"


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--seeds",nargs="+",type=int,default=list(BC_SEEDS))
    args=parser.parse_args(); torch.set_num_threads(1)
    train=np.load(OUT/"demonstrations"/"train.npz",allow_pickle=False)
    val=np.load(OUT/"demonstrations"/"validation.npz",allow_pickle=False)
    manifest=json.loads((OUT/"demonstrations"/"episodes.json").read_text(encoding="utf-8"))
    good={int(e["seed"]) for e in manifest["train"] if e["outcome"]=="capture"}
    tmask=np.isin(train["episode_seed"],np.fromiter(good,dtype=np.int64))
    train_x=np.asarray(train["observations"][tmask],np.float32)
    train_y=np.asarray(train["actions"][tmask],np.float32)
    dagger_path=OUT/"demonstrations"/"dagger_recovery.npz"
    dagger_count=0
    if dagger_path.is_file():
        dagger=np.load(dagger_path,allow_pickle=False)
        train_x=np.concatenate([train_x,np.asarray(dagger["observations"],np.float32)])
        train_y=np.concatenate([train_y,np.asarray(dagger["actions"],np.float32)])
        dagger_count=len(dagger["observations"])
    val_x=np.asarray(val["observations"],np.float32)
    val_y=np.asarray(val["actions"],np.float32)
    result=[]
    for seed in args.seeds:
        selected=fit(seed,train_x,train_y,val_x,val_y,dict(successful_episodes=len(good),total_episodes=len(manifest["train"])))
        result.append(dict(seed=seed,selected=str(selected.relative_to(OUT))))
    previous=[]
    index_path=OUT/"bc_training_index.json"
    if index_path.is_file(): previous=json.loads(index_path.read_text(encoding="utf-8")).get("seeds",[])
    known={row["seed"] for row in previous}
    combined=previous+[row for row in result if row["seed"] not in known]
    save(index_path,dict(seeds=combined,bc_training_updates_only=True,
        ppo_interaction_steps=0,holdout_used=False,student_observation_shape=[40],teacher_runtime_used=False))
    save(OUT/"bc_latest_run.json",dict(seeds=result,training_samples=int(len(train_x)),
        dagger_recovery_samples=int(dagger_count),successful_original_samples=int(tmask.sum()),
        validation_samples=int(len(val_x)),holdout_used=False))
    print(json.dumps(result),flush=True)


if __name__=="__main__": main()
