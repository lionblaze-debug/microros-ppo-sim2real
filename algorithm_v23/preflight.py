"""Validate the frozen source, reward-wrapper identity and v2.3 fixed-worker setup."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algorithm_v22.env import SACurrPPOEnv
from algorithm_v23.env import CollisionCostEnv, apply_collision_cost
from algorithm_v23.train_adaptive_collision import (
    EXPECTED_HARDWARE_SHA, HARDWARE_LOCK, SOURCE, same_state, sha)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "algorithm_v23"


def reward_identity_check():
    base = SACurrPPOEnv(worker_id=0, fixed_stage=7, hard_resampling=False)
    wrapped = CollisionCostEnv(worker_id=0, fixed_stage=7, hard_resampling=False, collision_lambda=0.0)
    rng = np.random.default_rng(230231)
    try:
        obs_a, _ = base.reset(seed=230231)
        obs_b, _ = wrapped.reset(seed=230231)
        np.testing.assert_array_equal(obs_a, obs_b)
        rows = []
        for index in range(32):
            action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            obs_a, rew_a, term_a, trunc_a, info_a = base.step(action)
            obs_b, rew_b, term_b, trunc_b, info_b = wrapped.step(action)
            np.testing.assert_array_equal(obs_a, obs_b)
            if float(rew_a) != float(rew_b):
                raise AssertionError(f"lambda=0 reward mismatch at step {index}: {rew_a} vs {rew_b}")
            if term_a != term_b or trunc_a != trunc_b:
                raise AssertionError(f"lambda=0 termination mismatch at step {index}")
            rows.append(float(rew_a))
            if term_a or trunc_a:
                break
        return dict(status="PASS", steps=len(rows), exact_reward_equality=True,
                    exact_observation_equality=True, exact_termination_equality=True,
                    original_reward_sum=float(sum(rows)))
    finally:
        base.close(); wrapped.close()


def terminal_cost_check():
    unchanged, _, _, zero_cost = apply_collision_cost(2.75, {"outcome": "target_contact"}, 0.0)
    assert unchanged == 2.75 and zero_cost == 0.0
    first, _, charged, first_cost = apply_collision_cost(0.0,
        {"outcome": "target_contact", "reward_terms": {"target_contact": -14.0}}, 0.25)
    second, _, charged_again, second_cost = apply_collision_cost(0.0,
        {"outcome": "target_contact", "reward_terms": {"target_contact": -14.0}}, 0.25, charged)
    assert first == -0.25 and charged and first_cost == 0.25
    assert second == 0.0 and charged_again and second_cost == 0.0
    return dict(status="PASS", lambda_zero_original_reward=True, first_terminal_collision_cost=first_cost,
        repeated_collision_cost=second_cost, base_target_contact_penalty=-14.0,
        max_extra_penalty_fraction_of_target_contact=1.5/14.0)


def main():
    if sha(HARDWARE_LOCK) != EXPECTED_HARDWARE_SHA:
        raise RuntimeError("hardware lock hash mismatch")
    expected = dict(model_zip="419d0598e4a27ade4d1e00f503bc749e16c7d144e31bbf56e3ad085fa6163493",
        vecnormalize_pkl="441ba2c6f250f5abf8a3d499c67da46cbc0a4588f454f8fdb8ab4c50adc1130e",
        optimizer_state_pkl="5cb05e883e9022e3bbec9c5439d90742e51c4a0b7ff779b811bc2524b05d9df3")
    actual = {"model_zip": sha(SOURCE/"model.zip"), "vecnormalize_pkl": sha(SOURCE/"vecnormalize.pkl"),
        "optimizer_state_pkl": sha(SOURCE/"optimizer_state.pkl")}
    if actual != expected:
        raise RuntimeError(f"source checkpoint hash mismatch: {actual}")
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: CollisionCostEnv(worker_id=0, fixed_stage=7, hard_resampling=False)])
    norm = VecNormalize.load(str(SOURCE/"vecnormalize.pkl"), env)
    model = PPO.load(str(SOURCE/"model.zip"), env=norm, device="cpu")
    source_run_config = json.loads((ROOT/"outputs"/"algorithm_v22"/"sacurr_main"/"config.json").read_text(encoding="utf-8"))
    ppo = source_run_config["ppo_hyperparameters"]
    observed_ppo = dict(learning_rate=float(model.lr_schedule(1.0)), gamma=float(model.gamma),
        gae_lambda=float(model.gae_lambda), clip_range=float(model.clip_range(1.0)),
        ent_coef=float(model.ent_coef), vf_coef=float(model.vf_coef), n_steps=int(model.n_steps),
        batch_size=int(model.batch_size), n_epochs=int(model.n_epochs),
        max_grad_norm=float(model.max_grad_norm), target_kl=model.target_kl)
    for key, value in observed_ppo.items():
        if ppo.get(key) != value:
            raise RuntimeError(f"PPO hyperparameter changed for {key}: {value} != {ppo.get(key)}")
    with (SOURCE/"optimizer_state.pkl").open("rb") as stream:
        optimizer = pickle.load(stream)
    optimizer_exact = same_state(model.policy.optimizer.state_dict(), optimizer)
    if not optimizer_exact:
        model.policy.optimizer.load_state_dict(optimizer)
        optimizer_exact = same_state(model.policy.optimizer.state_dict(), optimizer)
    result = dict(status="PASS" if optimizer_exact else "FAIL",
        hardware_lock_sha256=sha(HARDWARE_LOCK), source_checkpoint=str(SOURCE), source_hashes=actual,
        global_step=int(model.num_timesteps), observation_shape=list(model.observation_space.shape),
        action_shape=list(model.action_space.shape), optimizer_sidecar_exact=optimizer_exact,
        adam_step_ranges=[float(v["step"].item()) for v in optimizer["state"].values() if "step" in v],
        vecnormalize=dict(norm_obs=bool(norm.norm_obs), norm_reward=bool(norm.norm_reward),
            obs_count=float(norm.obs_rms.count), return_count=float(norm.ret_rms.count)),
        ppo_hyperparameters=observed_ppo,
        architecture=source_run_config["architecture"],
        lambda_zero_identity=reward_identity_check(), terminal_collision_cost=terminal_cost_check(),
        prescribed_worker_roles={"0":"L7_normal","1":"L7_normal","2":"L6_transition_history","3":"L7_hard_case"},
        paired_stages=[7,7,6,7], expected_step_fractions={"L7":0.75,"L6":0.25},
        final_holdout_used=False)
    norm.close()
    if not optimizer_exact:
        raise RuntimeError("optimizer sidecar did not load exactly")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"preflight.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

