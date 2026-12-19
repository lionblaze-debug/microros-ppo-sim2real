"""Verify the visible-start and ideal-observation ablation contracts."""
import numpy as np

from algorithm_v12.diagnose import freeze, save
from algorithm_v16.env import CaptureAwareEnv, OUT


def main():
    lock = freeze()
    seeds = list(range(790001, 790013))
    visible = []
    comparisons = []
    real = CaptureAwareEnv(perception="real", reward_arm="original")
    ideal = CaptureAwareEnv(perception="ideal", reward_arm="original")
    try:
        for seed in seeds:
            real_obs, _ = real.reset(seed=seed)
            ideal_obs, _ = ideal.reset(seed=seed)
            assert real.observation_space.shape == ideal.observation_space.shape == (40,)
            assert real.action_space.shape == ideal.action_space.shape == (2,)
            assert real.spawn_record["count"] == ideal.spawn_record["count"] == 0
            assert real.spawn_record["level"] == ideal.spawn_record["level"] == 1
            assert real.spawn_record["initial_camera_geometry_visible"]
            assert ideal_obs[28] == 1 and ideal_obs[29] == 0
            np.testing.assert_array_equal(real_obs[:24], ideal_obs[:24])
            np.testing.assert_array_equal(real_obs[30:], ideal_obs[30:])
            assert np.isfinite(ideal_obs).all()
            visible.append(dict(seed=seed, initial_camera_valid=bool(real_obs[36]),
                                real_fusion_valid=bool(real_obs[28]),
                                ideal_target_valid=bool(ideal_obs[28]),
                                initial_distance_m=float(real.spawn_record["spawn_distance"]),
                                initial_camera_horizontal_angle_rad=real.spawn_record[
                                    "initial_camera_horizontal_angle_rad"],
                                initial_camera_vertical_angle_rad=real.spawn_record[
                                    "initial_camera_vertical_angle_rad"],
                                warmup_s=float(real.tick * real.dt)))
            comparisons.append(dict(seed=seed,
                untouched_fields_equal=bool(np.array_equal(real_obs[:24], ideal_obs[:24])
                    and np.array_equal(real_obs[30:], ideal_obs[30:])),
                target_fields_changed=not bool(np.array_equal(real_obs[24:30], ideal_obs[24:30]))))
    finally:
        real.close()
        ideal.close()
    assert all(row["initial_camera_valid"] for row in visible)
    save(OUT / "preflight.json", dict(status="PASS", hardware_lock_sha256=lock,
        observation_shape=[40], action_shape=[2], visible_initial_camera=sum(
            row["initial_camera_valid"] for row in visible), visible_trials=len(visible),
        unchanged_fields="0:24 and 30:40", replaced_fields="24:30",
        visible_reset_warmup_s=0.15, ideal_observation_truth_only_diagnostic=True,
        seeds=visible, paired_field_checks=comparisons, final_holdout_used=False))
    print(f"visible camera {sum(row['initial_camera_valid'] for row in visible)}/{len(visible)}",
          flush=True)


if __name__ == "__main__":
    main()
