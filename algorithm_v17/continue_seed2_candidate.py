"""Complete seed 789101 four-epoch fork to the paired +8192-step budget."""
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from algorithm_v17.stability_train import (_evaluate, _save_bundle, make_env,
    BLOCK, START_STEP)
from algorithm_v17.env import OUT


def main():
    torch.set_num_threads(1)
    run_dir=OUT/"stability_screen"/"epochs4_candidate_789101"
    source=run_dir/"step_0020480"
    folder=run_dir/"step_0024576"
    if folder.exists():
        raise FileExistsError(folder)
    vec=SubprocVecEnv([make_env for _ in range(4)],start_method="spawn")
    normalizer=VecNormalize.load(source/"vecnormalize.pkl",vec)
    normalizer.training=True;normalizer.norm_reward=True
    model=PPO.load(source/"model.zip",env=normalizer,device="cpu")
    if model.n_epochs!=4:
        raise ValueError(f"Expected resumed candidate n_epochs=4, got {model.n_epochs}")
    model.set_logger(configure(str(run_dir/"resume_20480_24576"),["csv"]))
    grad=[];original=torch.nn.utils.clip_grad_norm_
    def capture(parameters,max_norm,*args,**kwargs):
        value=original(parameters,max_norm,*args,**kwargs)
        grad.append(float(value.detach().cpu()))
        return value
    torch.nn.utils.clip_grad_norm_=capture
    try:
        model.learn(BLOCK,reset_num_timesteps=False,progress_bar=False)
        metadata=_save_bundle(folder,model,normalizer,789101,
            "epochs4_candidate",4,grad)
        evaluation=_evaluate(model,normalizer,folder,789101,
            "epochs4_candidate",int(model.num_timesteps))
        metadata["dev_outcomes"]=evaluation["outcomes"]
        from algorithm_v12.diagnose import save
        save(folder/"metadata.json",metadata)
        print("stability-screen-resume",evaluation["outcomes"],
              "grad_norm_p95",metadata["gradient_norm_preclip"]["p95"],flush=True)
    finally:
        torch.nn.utils.clip_grad_norm_=original
        normalizer.close()


if __name__=="__main__":main()
