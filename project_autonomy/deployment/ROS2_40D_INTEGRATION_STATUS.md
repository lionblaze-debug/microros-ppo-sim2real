# ROS 2 40D deployment interface status

## Verified offline

- The selected development actor is the locked pure-PPO checkpoint at global step 262,144, paired with its original VecNormalize statistics. The TorchScript wrapper embeds the observation normalization and emits the deterministic Gaussian mean with the existing Box clipping.
- Export equivalence was checked on 512 raw 40D observations. Maximum action difference from SB3 was `4.18e-7`. The action remains two normalized values mapped to `linear.x = 0.48 * a[0] m/s` and `angular.z = 3.0 * a[1] rad/s` at 20 Hz.
- `project_autonomy/deployment/observation_contract.py` assembles the locked 40D order: 24 scan sectors, six fused-target features, odometry/IMU twist, previous command, independent camera bearing/validity/age, and estimated pan/tilt. It rejects malformed or non-finite input and fills unseen scan sectors with the training contract's 12 m sentinel.
- Offline synthetic input checks passed for feature ordering, units/range handling, separate camera/fusion validity, missing-target handling, and stale-sensor watchdog rejection. The deployment policy node and new contract module compile in the available Python environment.
- The ROS 2 policy node still defaults to zero `cmd_vel`; this session did not connect an Agent, Wi-Fi transport, or robot.

## Remaining interface gap

The current ROS 2 policy node consumes `/micro_ros_ppo/observation40`; it does not itself turn raw camera, LaserScan, IMU, odometry and gimbal messages into the 40D vector. The new assembler is the exact schema boundary for that producer, but a raw-message fusion publisher has not been validated against real sensor calibration. The old top-level `deployment/observation_adapter.py` is a legacy 34D adapter and must not be used with the current 40D Actor.

The checked firmware sample's `LaserScan` uses zero `time_increment` and `scan_time`. That message cannot recover the 4,500 individual beam acquisition times or support faithful per-point motion compensation by itself. The MS200k native packet path, camera acquisition clock/topic, camera intrinsics and dynamic optical TF must be confirmed or supplied before the real sensor front end can be accepted. The known simulated 60 ms camera/scan association window is not asserted as a real-hardware calibration.

## Deployment status

**Offline actor/contract: PASS. Raw ROS 2 sensor fusion: PENDING_REAL_INTERFACE. ROS 2 runtime: NOT VERIFIED in this Windows environment. Physical motion: DISABLED.**

Run the prepared inference node in the ROS 2 environment with motion disabled:

```bash
python -m algorithm_v22.deployment.ros2_policy_node --actor outputs/project_autonomy/deployment/L3_locked_best262144/sacurr_ppo_actor40.pt
```

Do not enable motion from this candidate export. The model is a development artifact, L3 has not passed its stage gate, and camera/laser timing, TF, watchdog and actuator stop response still require validation.
