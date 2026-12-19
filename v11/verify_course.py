from functools import partial

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from scripts.train import vec
from envs.config import load_config
from v11.audit import OUTPUT, write
from v11.train import env_factory


def active_counts(vector):
    return [int(sum(model.geom_contype[index] != 0 for index in indices))
            for model,indices in zip(vector.get_attr("model"),vector.get_attr("obstacles"),strict=True)]


if __name__ == "__main__":
    old = vec(load_config(),1,False)
    old.set_attr("level",4)
    wrapper = old.envs[0].level
    underlying = old.envs[0].unwrapped.level
    assert (wrapper,underlying) == (4,1)
    old.close()
    fixed = DummyVecEnv([partial(env_factory,34,False,False)])
    counts = []
    for stage,expected in [(1,0),(2,2),(3,5),(4,6)]:
        assert fixed.env_method("set_task_stage",stage,False) == [stage]
        fixed.seed(17200)
        fixed.reset()
        one, = active_counts(fixed)
        assert one == expected
        counts.append(one)
    fixed.close()
    gated = DummyVecEnv([partial(env_factory,38,True,False)])
    gated_counts = []
    for stage,expected in [(1,0),(2,0),(3,2),(4,6),(5,6)]:
        assert gated.env_method("set_task_stage",stage,True) == [stage]
        gated.seed(17200)
        gated.reset()
        one, = active_counts(gated)
        assert one == expected
        gated_counts.append(one)
    gated.close()
    remote = SubprocVecEnv([partial(env_factory,34,False,False)],start_method="spawn")
    assert remote.env_method("set_task_stage",4,False) == [4]
    remote.seed(17201)
    remote.reset()
    remote_count, = active_counts(remote)
    assert remote_count == 6
    remote.close()
    result = dict(legacy_wrapper_level=wrapper,legacy_actual_level=underlying,
                  fixed_real_obstacles=counts,gated_real_obstacles=gated_counts,
                  subproc_level4_obstacles=remote_count)
    write(OUTPUT/"curriculum_regression.json",result)
    print(result)
