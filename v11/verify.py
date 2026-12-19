import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.pursuit_env import PursuitEnv
from scripts.verify import place
from v11.audit import OUTPUT, write
from v11.environment import CELLS, ExperimentEnv


def main():
    v10 = PursuitEnv()
    e34 = ExperimentEnv(audit=True)
    e38 = ExperimentEnv(observation_dim=38)
    check_env(e38, skip_render_check=True)
    rng = np.random.default_rng(87234)
    compared = 0
    for seed in (11801,11802,5207):
        left,_ = v10.reset(seed=seed)
        mid,_ = e34.reset(seed=seed)
        right,_ = e38.reset(seed=seed)
        np.testing.assert_array_equal(left,mid)
        np.testing.assert_array_equal(left,right[:34])
        for _ in range(128):
            action = rng.uniform(-1,1,2)
            a,b,c = [env.step(action) for env in (v10,e34,e38)]
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(a[0],c[0][:34])
            assert a[1:4] == b[1:4] == c[1:4]
            compared += 1
            if a[2] or a[3]:
                break
    e38.level = 1
    place(e38,red=(0,0,0),blue=(1.35,0,0))
    e38.lidar.cfg["drop"] = 1.
    e38.camera.cfg["drop"] = 0.
    e38.evader.command = lambda *args: np.zeros(2)
    for _ in range(12):
        obs,*_ = e38.step(np.zeros(2))
    assert obs[28] == 0 and obs[36] == 1 and obs[35]>.95
    assert 0.04 <= obs[37] <= 0.06
    bearing_observation = obs[34:].tolist()
    e38.camera.cfg["drop"] = 1.
    for _ in range(9):
        obs,*_ = e38.step(np.zeros(2))
    assert np.allclose(obs[34:], [0,0,0,.2])
    pairs = []
    for cell in CELLS:
        env = ExperimentEnv(cell=cell,audit=True)
        for seed in range(11401,11440):
            _, info = env.reset(seed=seed)
            if info["admissible"]:
                assert env.initial_geometry == ("detectable" if cell in "AC" else "out_of_fov")
                pairs.append((seed,cell,env.data.qpos[[env.red_q,env.red_q+1,env.blue_q,env.blue_q+1]].copy()))
        env.close()
    for seed in {x[0] for x in pairs}:
        spawns = [x[2] for x in pairs if x[0]==seed]
        assert len(spawns)==4
        for other in spawns[1:]:
            np.testing.assert_array_equal(spawns[0],other)
    for env in (v10,e34,e38):
        env.close()
    report = dict(unchanged_34d_steps=compared, vision_only_38d=bearing_observation,
                  vision_expiry=obs[34:].tolist(), paired_seeds=len(pairs)//4, gymnasium="pass")
    write(OUTPUT/"verification.json",report)
    print(report)


if __name__ == "__main__":
    main()
