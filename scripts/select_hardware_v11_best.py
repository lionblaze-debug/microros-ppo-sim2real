"""Select the full-scene policy on all development seeds; never reads holdout seeds."""
import json
from pathlib import Path
import shutil

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.config import ROOT
from scripts.train_hardware_v11 import CourseEnv, DEV, evaluate, digest
from hardware_v11.smoke import hashes


def main(run_name="standard_fullaction_100k_restart_20261127"):
    run=ROOT/"outputs"/"hardware_v11"/"training"/run_name
    rows=[]
    for cp in sorted((run/"checkpoints").glob("step_*")):
        meta=json.loads((cp/"metadata.json").read_text(encoding="utf-8"))
        if meta["source_hashes"]!=hashes() or meta["observation_shape"]!=[40] or meta["action_shape"]!=[2]:
            raise ValueError(f"Incompatible checkpoint {cp}")
        if any(digest(cp/name)!=value for name,value in meta["artifacts"].items()):
            raise ValueError(f"Checkpoint hash mismatch {cp}")
        vec=DummyVecEnv([lambda:CourseEnv(level=4)])
        norm=VecNormalize.load(cp/"vecnormalize.pkl",vec)
        norm.training=norm.norm_reward=False
        model=PPO.load(cp/"model.zip",env=norm,device="cpu")
        out=run/"evaluations"/f"dev16_{cp.name}"
        score=evaluate(model,norm,4,DEV,out)
        ranking=(score["capture_rate"],-score["collision_rate"],-score["mean_min_distance_m"])
        rows.append(dict(checkpoint=cp.name,steps=meta["steps"],dev16=score,ranking=ranking))
        print(json.dumps(rows[-1]),flush=True)
        norm.close()
    best=max(rows,key=lambda r:r["ranking"])
    chosen=run/"checkpoints"/best["checkpoint"]
    dest=run/"best_dev16"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(chosen,dest)
    result=dict(selection_split="development_only",development_seeds=DEV,final_holdout_used=False,
                rule="lexicographic capture rate, then lower collision rate, then smaller mean minimum distance",
                selected_checkpoint=best["checkpoint"],selected_steps=best["steps"],selected_dev16=best["dev16"],
                evaluations=rows,selected_bundle=str(dest),model_sha256=digest(dest/"model.zip"),
                vecnormalize_sha256=digest(dest/"vecnormalize.pkl"))
    (run/"dev16_model_selection.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="evaluations"},indent=2))


if __name__=="__main__":
    main()
