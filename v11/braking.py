"""Controlled straight-line simulation checks using the unchanged v1.0 dynamics."""
import numpy as np

from envs.pursuit_env import PursuitEnv
from scripts.verify import place
from v11.audit import OUTPUT, write
from v11.environment import SETTINGS, ExperimentEnv


def speed(env):
    return float(env.data.qvel[env.red_v])


def red_front(env):
    return float(env.data.qpos[env.red_q])


def brake(env, command):
    place(env,red=(-1.4,0,0),blue=(.4,1.4,0))
    env.evader.command = lambda *_: np.array([.20,0.])
    for _ in range(24):
        _,_,done,cutoff,_ = env.step([command/.48,0])
        assert not (done or cutoff)
    initial_x, initial_v = red_front(env),speed(env)
    for index in range(20):
        _,_,done,cutoff,_ = env.step([0,0])
        assert not (done or cutoff)
        if abs(speed(env))<.02:
            break
    config = SETTINGS["risk"]
    return dict(command=command,actual_before=initial_v,stopped_speed=speed(env),
                elapsed_to_under_0p02=(index+1)*.05,
                simulated_distance=red_front(env)-initial_x,
                candidate_envelope=initial_v*config["actuation_delay_s"]
                                   +initial_v**2/(2*config["deceleration"]))


def follow(env, red_command, blue_command):
    place(env,red=(-1.5,0,0),blue=(-.94,0,0))
    env.evader.command = lambda *_: np.array([blue_command,0.])
    for k in range(124):
        _,_,done,cutoff,info = env.step([red_command/.48,0])
        if done or cutoff:
            break
    return dict(red_command=red_command,blue_command=blue_command,outcome=info["outcome"],
                terminal_center_m=info["distance"],capture_hold_s=env.hold,
                elapsed=(k+1)*.05)


def risk_parity():
    baseline = ExperimentEnv(level=1)
    candidate = ExperimentEnv(level=1,risk=True)
    costs = []
    for env in (baseline,candidate):
        place(env, red=(-.40,0,0), blue=(0,0,np.pi))
        env.evader.command = lambda *_: np.array([.22,0.])
    for _ in range(25):
        normal = baseline.step([.70,0])
        changed = candidate.step([.70,0])
        np.testing.assert_array_equal(normal[0],changed[0])
        assert normal[2:4] == changed[2:4]
        cost = changed[4]["reward_terms"]["approach_risk"]
        assert abs((changed[1]-normal[1])-cost)<1e-9
        costs.append(float(cost))
        if normal[2] or normal[3]:
            break
    assert min(costs)<0.
    baseline.close()
    candidate.close()
    return dict(nonzero_steps=sum(x<0 for x in costs), min_step_penalty=min(costs),
                sum_penalty=sum(costs), matched_transitions=len(costs), terminal=normal[4]["outcome"])


if __name__ == "__main__":
    env = PursuitEnv(level=1)
    try:
        result = dict(braking=[brake(env,v) for v in (.12,.25,.40)],
                      controlled_approach=[follow(env,r,b) for r,b in ((.21,.15),(.30,.22))],
                      candidate_reward_isolation=risk_parity())
    finally:
        env.close()
    write(OUTPUT/"audit/controlled_braking.json",result)
    print(result)
