"""Nearest-neighbour label-conflict audit on teacher/student 40D observations."""
import json

import numpy as np

from algorithm_v12.diagnose import save
from algorithm_v18.experiment import OUT


def main():
    original=np.load(OUT/"demonstrations"/"train.npz",allow_pickle=False)
    dagger=np.load(OUT/"demonstrations"/"dagger_recovery.npz",allow_pickle=False)
    train_meta=json.loads((OUT/"bc"/"seed_818201"/"training.json").read_text(encoding="utf-8"))
    mean=np.asarray(train_meta["observation_rms_mean"],np.float64)
    std=np.asarray(train_meta["observation_rms_std"],np.float64)
    x=np.concatenate([original["observations"],dagger["observations"]]).astype(np.float64)
    y=np.concatenate([original["actions"],dagger["actions"]]).astype(np.float64)
    episode=np.concatenate([original["episode_seed"],dagger["episode_seed"]])
    # The student data normalizer is fitted on training demonstrations only.
    x=np.clip((x-mean)/np.maximum(std,1e-8),-10,10)
    rng=np.random.default_rng(18408)
    anchors=rng.choice(len(x),size=min(1024,len(x)),replace=False)
    nearest_d=[]; nearest_da=[]; neighbors=[]
    xnorm=np.einsum("ij,ij->i",x,x)
    for start in range(0,len(anchors),64):
        block=anchors[start:start+64]
        d2=xnorm[:,None]+xnorm[block][None,:]-2.*(x@x[block].T)
        d2=np.maximum(d2,0.)
        d2[episode[:,None]==episode[block][None,:]]=np.inf
        idx=np.argmin(d2,axis=0)
        ds=np.sqrt(d2[idx,np.arange(len(block))])
        for i,j,dv in zip(block,idx,ds):
            d=float(dv); ad=float(np.linalg.norm(y[i]-y[j]))
            
            nearest_d.append(d); nearest_da.append(ad)
            neighbors.append(dict(anchor_index=int(i),neighbor_index=int(j),
                anchor_seed=int(episode[i]),neighbor_seed=int(episode[j]),
                normalized_observation_distance=d,teacher_action_l2=ad,
                anchor_action=y[i].tolist(),neighbor_action=y[j].tolist()))
    d=np.asarray(nearest_d); ad=np.asarray(nearest_da)
    bins=[]
    for lo,hi in ((0,.25),(.25,.5),(.5,1.),(1.,2.),(2.,float("inf"))):
        mask=(d>=lo)&(d<hi)
        bins.append(dict(distance_interval=[lo,None if not np.isfinite(hi) else hi],count=int(mask.sum()),
            median_action_l2=float(np.median(ad[mask])) if mask.any() else None,
            p90_action_l2=float(np.quantile(ad[mask],.9)) if mask.any() else None,
            action_l2_gt_0_4_fraction=float(np.mean(ad[mask]>.4)) if mask.any() else None))
    result=dict(anchors_requested=len(anchors),anchors_with_other_episode_neighbor=len(d),
        source_samples=len(x),normalization="DAgger-BC paired VecNormalize RMS; clipped to VecNormalize clip_obs=10",
        within_episode_neighbors_excluded=True,nearest_other_episode_distance=dict(median=float(np.median(d)),
            q10=float(np.quantile(d,.1)),q90=float(np.quantile(d,.9))),bins=bins,
        interpretation="This is a finite demonstration coverage audit. A nearby-observation/high-action-difference pair flags a possible alias or teacher sensitivity; it cannot prove global observability.",
        examples=sorted(neighbors,key=lambda r:r["teacher_action_l2"],reverse=True)[:40],holdout_used=False)
    save(OUT/"state_action_conflict_audit.json",result)
    print(json.dumps({"anchors":len(anchors),"valid":len(d),"bins":bins},ensure_ascii=False))


if __name__=="__main__":main()
