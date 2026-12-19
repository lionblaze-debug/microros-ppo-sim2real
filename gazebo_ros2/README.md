# MicroROS-PPO L6 (`step_000794624`) → ONNX → Linux ROS 2 Humble + Gazebo Classic 11.10.2 Validation Manual

> **Read next:** [Sim2Real Playbook (GitHub edition)](SIM2REAL_PLAYBOOK.md) — the visual RL training pipeline (camera / gimbal / fusion / curriculum / PPO), the training↔deployment contract table, the five real pitfalls and live screenshots captured inside the VM.

This directory converts the single model in this package, **`checkpoints/step_000794624`**, to ONNX and reproduces the same L6 static-target scene under
**Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic 11.10.2** for closed-loop validation.
All scripts, configs, generated models and validation reports live in this directory and can be copied straight to a Linux machine.

> Version note: `gazebo_classic/` and `ros2_ws/` in this directory are written for **ROS 2 Humble + Gazebo Classic 11**
> (SDF 1.6, `libgazebo_ros_*` classic plugins, `gazebo_ros` launch, `/clock` at 500 Hz, `/reset_world` reset).
> The earlier ROS 2 Jazzy + Gazebo Harmonic (gz-sim 8) version is archived in `gazebo_gz_harmonic_reference/`;
> **do not use it on Humble** (it depends on `ros_gz_bridge`, `gz sim` and gz-sim 8 system plugins, none of which exist in Humble).

```text
gazebo_ros2/
├── README.md                          ← this file (complete walkthrough)
├── onnx/                              ← step 1: ONNX model + verification (generated ✅, simulator-independent)
│   ├── export_onnx.py / verify_onnx.py
│   ├── actor40.onnx                   ← exported and verified (SHA-256 9d9fa4eb…750b)
│   ├── parity_report.json / parity_vectors.npz / normalization.json
│   └── observation_spec_40d.json / action_spec_2d.json / export_manifest.json
├── gazebo_classic/
│   ├── build_gazebo_assets.py         ← generates Gazebo Classic assets from the MJCF (SDF 1.6)
│   └── layout.json                    ← scene layout, ROS topic table, ODE contact parameters (checked against yaml)
├── ros2_ws/src/
│   ├── microros_ppo_gz/               ← Python package (ament_python, includes generated assets)
│   │   ├── microros_ppo_gz/core.py    ← ROS-free core: DriveModel, 24 sectors, tracker, GimbalModel, 40-D, episode monitor
│   │   ├── microros_ppo_gz/policy_node.py ← rclpy node: sensors → 40-D → ONNX → 4 wheel velocities, /reset_world
│   │   ├── launch/pursuit.launch.py   ← one-command gzserver (+gzclient) + policy_node
│   │   ├── config/pursuit.yaml        ← node parameters (scene layout, camera, HSV, topics, gimbal mode)
│   │   ├── config/gazebo_params.yaml  ← gzserver /clock publish rate 500 Hz (important!)
│   │   ├── worlds/pursuit_L6.world    ← 4.86×4.86 m arena, low walls, 3 box pillars, includes red/blue models
│   │   └── models/{microros_red,blue_target}/ ← Classic models (sensors + plugins inside model.sdf)
│   └── microros_ppo_gz_plugins/       ← C++ Gazebo Classic model plugin (ament_cmake)
│       ├── src/joint_velocity_command.cpp ← subscribes /red/ctrl/<joint> Float64 → ODE joint velocity
│       ├── CMakeLists.txt / package.xml
└── tests/
    ├── test_core.py                   ← 69 core-logic unit checks (passing ✅, no ROS/Gazebo needed)
    └── test_classic_assets.py         ← 236 Classic asset consistency checks (passing ✅)
```

**Verified locally (Windows)**: ONNX export + onnxruntime verification (512 random raw observations, max abs error `5.96e-7`,
dynamic batch 1/2/7/64 pass); `tests/test_core.py` 69 checks pass; `tests/test_classic_assets.py` 236 checks pass
(SDF version/links/joints/sensor parameters/plugin topics/remappings and world poses, ODE contact parameters, launch
`GAZEBO_RESOURCE_PATH` / camera gating, yaml/layout all aligned); every Python file passes `py_compile`.

**Verified on the target machine (Ubuntu 22.04 VM, Humble + Gazebo 11.10.2, 2026-12-19)**:
`colcon build` passes; gzserver loads 4 plugins + camera (topics `/red/image` 15.0 Hz, `/red/scan` 10 Hz,
`/red/ground_truth` 40 Hz, `/red/joint_state` 100 Hz, `/clock` 500 Hz); open-loop forward / single-side turn / differential drive all
point the right way (straight with no yaw drift up to 10 rad/s). First closed-loop run exposed and fixed two environment
problems behind "the red car spins in place" (see 0.6); then round 2 identified the missing **2-axis gimbal** (see 0.7);
round 3 deployed the physical gimbal and measured **15 `capture` in 16 consecutive episodes** (see 0.8):

- Round 1: `/red/image` continuously valid (`camera_valid=1`, `fusion_valid=1`), red car closes from 1.44 m to 0.30 m in 3.3 s,
  0.21 m at 4.1 s; `auto_reset` works across consecutive episodes.
- Round 2 root cause: training uses a **2-axis tracking gimbal** (`obs[38:40]` = pan/tilt estimate), while the Gazebo model had a
  fixed camera and `obs[38:40] ≡ 0` (out-of-distribution input → no braking, stops at ~0.17–0.19 m touching the target).
  MuJoCo control at the same pose: `track` 10/10 `capture`, `fixed` 10/10 `target_contact`.
- Round 3: physical gimbal (`pan`/`tilt` revolute joints + `GimbalModel` + `CameraChain`) deployed; two batches of 8 consecutive
  `auto_reset` episodes → **8/8 and 7/8 `capture`** (0.225–0.313 m, 3.75–4.70 s; one episode 14.05 s), 0 collisions,
  0 `target_contact`, 1 `timeout`; `gimbal_mode:=fixed` control → `target_contact @ 0.186 m`.
  Three on-machine fixes (see 0.8): blue marker-only detection (shell visual → neutral grey), gimbal stow + deferred reset +
  `reset_to()` from measured joint angles, idle velocity reference follows the measured joint angle.

---

## 0. Key facts found in the project (read first to avoid traps)

### 0.1 Model and checkpoint

| Item | Value | Source |
|---|---|---|
| Default model | `checkpoints/step_000794624` (`model.zip` + `vecnormalize.pkl` + `metadata.json`) | `DEMO_README.md` |
| Algorithm | pure PPO (SB3 2.7.1, `MlpPolicy`), `algorithm_version=project_autonomy`, stage 6 | `metadata.json` |
| Network | `Linear(40,128)-Tanh-Linear(128,128)-Tanh-Linear(128,2)` → `clamp(-1,1)` | `policy.pth` inside `model.zip` |
| Observation / action | **40-D → 2-D**, control rate **20 Hz** (50 ms) | `metadata.json` (`obs_dim=40, action_dim=2`) |
| Normalization | paired `VecNormalize`: `obs_rms.mean/var` (40), `epsilon=1e-8`, `clip_obs=10`, observations only | `vecnormalize.pkl` |
| Action → motion | `linear.x = 0.48 * a0` (m/s), `angular.z = 3.0 * a1` (rad/s) | `hardware_v11/configs/action_spec.json` |
| Hardware lock | `hardware_lock_sha256 = a2f4547d…0959` | `metadata.json` / `outputs/hardware_v11/final_hardware_lock.json` |

> ⚠️ Two legacy resources are easy to confuse:
> 1. The root `README.md` of the old v1.0 notes and `deployment/observation_adapter.py` describe the **34-D** legacy interface.
>    This package's model is **40-D** (hardware_v11); use `hardware_v11/configs/observation_spec.json` and the 40-D definition in
>    `project_autonomy/deployment/observation_contract.py`. 34-D / 38-D weights and adapters are incompatible.
> 2. `scripts/train.py`'s `load_bundle()` expects fields such as `artifacts/source_hashes/environment` in `metadata.json`;
>    this packaged checkpoint does not contain them. `onnx/export_onnx.py` reads `vecnormalize.pkl` and `model.zip` directly
>    (the same approach as `project_autonomy/deployment/export_actor_torchscript.py`).

### 0.2 The 40-D raw observation (network input, **unnormalized** physical values)

| Index | Meaning | Unit | Range / invalid value |
|---|---|---|---|
| 0–23 | 24 × 15° LiDAR sector minimum distances, starting at −180° (`base_link` x-forward, y-left) | m | 0–12; no return = **12.0** |
| 24, 25 | Fused target `dx, dy` in base frame | m | −12–12 |
| 26, 27 | Fused target `dvx, dvy` (relative velocity in base frame) | m/s | −40–40 |
| 28 | Fusion valid flag `visible` | 0/1 | 0 after 0.55 s without update |
| 29 | Fused target age | s | ≤ 0.55; expired = 0.55 |
| 30, 31 | Measured twist `[v, ω]` (wheel odometry + IMU) | m/s, rad/s | −2–2, −12–12 |
| 32, 33 | Last applied command `[v, ω]` | m/s, rad/s | ±0.48, ±3.0 |
| 34, 35 | Camera target bearing `sin, cos` in base frame (camera optical axis) | 1 | −1–1; invalid = 0 |
| 36 | Camera detection valid flag | 0/1 | 0 |
| 37 | Camera detection age (clipped to 0.22) | s | 0–0.22; invalid = 0.22 |
| 38, 39 | Gimbal estimated angles `[pan, tilt]` | rad | ±π |

**Normalization is embedded inside the ONNX graph** (`actor40.onnx` starts with `(x − mean) / sqrt(var + eps)` → `clip(-10, 10)`).
Feed the ONNX model the **raw 40-D values** from the table above — do not normalize again.

### 0.3 Action → four wheels (`envs/drive.py`, `deployment/action_adapter.py`)

```text
a = clip(action, -1, 1)                       # 2-D; the ONNX output is already clamped to [-1, 1]
v_cmd = 0.48 * a0   [m/s]                     # omega_cmd = 3.0 * a1 [rad/s]
# Joint saturation: d = 0.115 * omega; peak = max(|v - d|, |v + d|)
#   if peak > 0.024*24 = 0.576, scale (v, omega) down proportionally to peak = 0.576
# Drive model (one 2 ms substep, 50 ms control period, commands delayed by 1 control tick):
target_left  = (v - 0.115*omega) / 0.024          # zq, zh  (left; joint axis +y, positive = rolling forward)
target_right = (v + 0.115*omega) / 0.024          # yq, yh  (right; joint axis -y, so forward is negative)
error = target - motor ; limit = accel 65 / brake 95 [rad/s^2]
motor += clip(error * (1 - exp(-dt/0.065)), ±limit*dt)     # first-order lag, tau = 0.065 s
joint_vel = [ +m_left, +m_left, -m_right, -m_right ]      # order: (zq, zh, yq, yh), capped at ±24 rad/s
```

The node reproduces this chain in `core.DriveModel` and publishes four `std_msgs/Float64` messages at 100 Hz to
`/red/ctrl/{zq,zh,yq,yh}`. On the Gazebo Classic side, the bundled model plugin
`libmicroros_ppo_gz_joint_velocity.so` (package `microros_ppo_gz_plugins`) calls `joint->SetParam("vel", 0, cmd)` on every physics
step (`fmax = 0.12 N·m`, matching the MJCF actuator force limit) — equivalent to the gz-sim `JointController` velocity mode in the
Harmonic version.

### 0.4 The L6 scene to reproduce in Gazebo Classic

| Item | Value | Source |
|---|---|---|
| Arena interior | 4.86 × 4.86 m (half width 2.43); walls 0.1 thick, 0.36 high, centred at ±2.48 | `assets/mujoco/scene.xml` |
| Obstacles | **3** box pillars 0.46×0.46×0.44 m, centre z = 0.22, at (−1.18, −1.12), **(−0.49, 0)**, (1.15, −1.08) | L4 placement rule in `envs/pursuit_env.py` |
| Red car | 9 links, inertias from the official URDF (total mass 0.355 kg); wheel radius 0.024, track half-width factor 0.115, track 0.135, wheelbase 0.095; `base_link` height 0.04525 | `assets/mujoco/microros_robot.xml` |
| Blue target (static) | shell 0.174×0.112×0.058 (centre z = 0.059) + marker 0.09×0.10×0.07 (centre z = 0.117) | `assets/mujoco/evader_robot.xml` |
| Initial pose | red: (0.011505, 1.430783, z = 0.04525), yaw = −1.242319 rad; blue: (0.562651, 0.102049); initial distance 1.4385 m | `checkpoints/step_000794624/rollout_audit.json` |
| Physics | ODE, step 2 ms (500 steps/s, real-time factor 1), `quick` solver, 100 iterations | `hardware_v11/configs/sensor_timing.yaml` |
| LiDAR | `<sensor type="ray">` 450 rays/rev, 10 Hz, −180°…+180° (max angle = π − 2π/450), 0.03–12 m, σ = 0.01 m; sensor height 0.1242 m (above the 0.0882 m shell top, so horizontal rays do not see itself) | same + `assets/mujoco` |
| Camera | `<sensor type="camera">` 320×206, 15 Hz, VFOV 55° → HFOV 77.96°, near 0.01 / far 3.5 m, R8G8B8 (ROS `rgb8`), optical point (0.027, 0, 0.006) on `jq2_Link` | same |
| IMU / odometry / joints | IMU 20 Hz; `/red/ground_truth` 40 Hz (p3d ground-truth pose); `/red/joint_state` 100 Hz (position + velocity) | `envs/pursuit_env.py`, `sensor_timing.yaml` |
| Episode rule | max 24 s; **capture**: centre distance 0.20–0.34 m for 0.30 s, closing speed ≤ 0.25 m/s and closing progress > 0.035 m/s; collision (wall / obstacle / blue car), rollover and out-of-bounds take priority over capture | `envs/pursuit_env.py step()` |
| Historical baseline (MuJoCo, L6 static target) | 128 episodes: 100 capture, 14 collisions, 14 timeouts (≈78% / 11% / 11%) | `DEMO_README.md` |

**Gazebo Classic topics (all produced/consumed directly by plugins in `models/microros_red/model.sdf`; no `ros_gz_bridge` needed)**

| ROS topic | Type | Direction | Producer (plugin) | Key SDF |
|---|---|---|---|---|
| `/red/scan` | `sensor_msgs/LaserScan` | published 10 Hz | `libgazebo_ros_ray_sensor.so` | `<ros><namespace>/red</namespace><remapping>~/out:=scan</remapping></ros>`, `output_type=sensor_msgs/LaserScan`, `frame_name=radar_Link` |
| `/red/image` | `sensor_msgs/Image` (rgb8) | published 15 Hz | `libgazebo_ros_camera.so` | plugin name `camera_ros`, `camera_name=optics`, `optics/image_raw:=image`, `frame_name=jq2_Link` |
| `/red/imu` | `sensor_msgs/Imu` | published 20 Hz | `libgazebo_ros_imu_sensor.so` | `~/out:=imu` (currently unused by the node) |
| `/red/ground_truth` | `nav_msgs/Odometry` | published 40 Hz | `libgazebo_ros_p3d.so` | `body_name=base_link`, `frame_name=world`, `odom:=ground_truth` |
| `/red/joint_state` | `sensor_msgs/JointState` | published 100 Hz | `libgazebo_ros_joint_state_publisher.so` | `joint_states:=joint_state`, 6 `joint_name`s (4 wheels + pan/tilt) |
| `/red/ctrl/{zq,zh,yq,yh,pan,tilt}` | `std_msgs/Float64` | subscribed (sent by node) | `libmicroros_ppo_gz_joint_velocity.so` (two instances) | `ros/<namespace>/red`, relative topic `ctrl/<joint>` |
| `/clock`, `/reset_world` | `rosgraph_msgs/Clock`, `std_srvs/Empty` service | published / service | `libgazebo_ros_init.so` (loaded by default by `gazebo_ros`'s `gzserver.launch.py`) | see 0.5 |

> Note: the original project's `scripts/build_gazebo.py` required a `yahboomcar_ws.zip` that is not in the package, and exported
> a gz-sim force-control model (`gz.msgs.Actuators`, which has no ROS 2 bridge type) — unusable under Humble + Classic.
> `gazebo_classic/build_gazebo_assets.py` regenerates SDF 1.6 from the same geometry/inertias/sensor parameters and replaces the
> drive with a Classic `SetParam("vel")` velocity motor exposed as `std_msgs/Float64` by the small custom plugin.

### 0.5 Three Gazebo Classic / Humble pitfalls (already handled — know them anyway)

1. **`/clock` defaults to only 10 Hz**: `libgazebo_ros_init.so` has `publish_rate` 10 Hz by default. Nodes with `use_sim_time:=true`
   follow `/clock`, so a 10 Hz clock slows the 20 Hz control tick and the 100 Hz motor tick down to ~10 Hz.
   Fix: `config/gazebo_params.yaml` sets `gazebo.ros__parameters.publish_rate = 500.0` (one message per physics step), passed via
   `params_file:=` by `pursuit.launch.py` to `gazebo_ros`.
   **When starting Gazebo manually, pass the same params_file** (see section 4).
2. **No `gz sim` world reset service in Classic**: episode reset uses `libgazebo_ros_init.so`'s `/reset_world`
   (`std_srvs/Empty` → `World::ResetEntities(MODEL)`; models and joints return to their initial poses / zero velocity, sim time
   does not rewind). The node calls it **asynchronously** and automatically enters the next episode once it completes; if the
   service is absent it reports an error and stops.
3. **Sensors and plugins live in `model.sdf`**: Classic's `libgazebo_ros_*` plugins attach to `<sensor>` or `<model>`, and topic
   names = node `<namespace>` + plugin-relative topic (mapped with `<remapping>`). The `name` attribute is also the ROS node name,
   so plugin names within one model must be unique (`lidar_ros`, `camera_ros`, `imu_ros`, `wheel_velocity_controller`,
   `gimbal_controller`, `ground_truth_p3d`, `joint_state_publisher`).
### 0.6 Two environment root causes of "the red car spins in place" (found and fixed on-machine)

During the first closed-loop run on the target machine the red car kept spinning in place. Eliminating items one by one showed
**it was not the model / ONNX / plugins / topics** (open-loop wheel velocities had the right signs and tracking, and the closed loop
did see the blue car and closed to 0.17 m). It was two Gazebo Classic environment settings:

1. **`<contact_max_correcting_vel>10.0</contact_max_correcting_vel>` in the world is treated by ODE as a hard rigid-body angular
   velocity cap.** In Gazebo 11.10.2 + ODE 0.16.2 this parameter reaches `dBodySetMaxAngularSpeed` through libgazebo_ode, capping
   every wheel's angular velocity at 10 rad/s. As soon as the policy saturates (e.g. `a=[+1,−1]` → left 20 / right −4 rad/s),
   the excess is clipped and the left/right asymmetry destabilises the car into spinning in place. Measured: straight driving is
   fine at 10.0 rad/s but yaws ~150°/s immediately at 10.5 rad/s; with `CCV=100`, 10.5/11/12/16 rad/s all drive straight,
   `dθ/s` equals the command exactly and `dyaw≈0`.
   **Fix**: both the template in `gazebo_classic/build_gazebo_assets.py` and `worlds/pursuit_L6.world` now use **100.0**
   (asserted as `>= 100` in `gazebo_ros2/tests/test_classic_assets.py`).
2. **Without `GAZEBO_RESOURCE_PATH` the OGRE renderer fails to initialise → the camera sensor is never created.**
   Starting `gzserver` from SSH / a non-login shell (or without `source /usr/share/gazebo-11/setup.bash`) produces
   `[Err] [RTShaderSystem.cc] Unable to find shader lib`, `[Err] [RenderEngine.cc] Failed to initialize scene`,
   `[Err] [CameraSensor.cc] Unable to create CameraSensor.` → no data on `/red/image` or `/red/camera_info`, camera/fusion blocks
   are all invalid (`camera_valid=0, fusion_valid=0, dx=dy=0, camera_age=0.22, fusion_age=0.55`), the policy sees a 40-D
   observation with an all-zero target block and outputs `a≈[+1,−1]`, spinning in place "searching" for a target it cannot see.
   **Fix**:
   - `launch/pursuit.launch.py` runs `_ensure_gazebo_resource_path()` before generating the launch description, injecting
     `/usr/share/gazebo-11` into `GAZEBO_RESOURCE_PATH` (which `gazebo_ros`'s `gzserver.launch.py` forwards to the child process);
     when starting Gazebo manually, `source /usr/share/gazebo-11/setup.bash` or
     `export GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11:$GAZEBO_RESOURCE_PATH` first.
   - `microros_ppo_gz/policy_node.py` adds a `camera_alive()` gate: closed-loop control only starts after a fresh `/red/image`
     (≤ 0.5 s); the motor watchdog also treats a stale camera as a sensor failure; while waiting it sends zero velocity and logs
     `waiting for fresh /red/image (camera pipeline / rendering not ready)` instead of acting blind.
   - Also fixed: rclpy raised `ExternalShutdownException` on Ctrl-C / SIGINT, making the process exit with code 1 (now caught).

After the fix: all plugins loaded, `/red/image` 15.0 Hz, `/red/scan` 10 Hz, `/red/ground_truth` 40 Hz, `/red/joint_state` 100 Hz,
`/clock` 500 Hz; closed loop `camera_valid=1, fusion_valid=1`, `camera_age 0.006–0.09`; the red car closes from 1.44 m to 0.30 m
in 3.3 s and 0.21 m at 4.1 s, then stays next to the blue car; `auto_reset` resets correctly for 2 consecutive episodes.

### 0.7 Root cause of "stops at ~0.19 m touching the blue car, 24 s timeout" (round 2, 2026-12-19)

**Conclusion: the policy was trained with a 2-axis tracking camera gimbal (hardware_v11 `track` mode). This Gazebo model had the
camera rigidly fixed to the body and `obs[38:40]` (gimbal pan/tilt) identically 0 — an out-of-distribution input.** The policy
therefore never brakes, drives straight into the 0.20–0.34 m capture band and touches the blue car instead of stopping at
0.22–0.30 m to collect the hold. It is not ONNX, not dynamics and not an episode-rule bug.

Evidence (reproducible):

1. **Replaying the actual Gazebo actions open-loop in MuJoCo gives almost the same trajectory** (same L6 initial pose, action
   sequence from the `status` log: distance differs by < 1 cm at all times; at 4.10 s MuJoCo distance 0.201 m vs Gazebo 0.192 m)
   and MuJoCo's contact check reports `target_contact @ 4.1 s` → drive/plugin/contact/friction match training; the difference is
   *which actions the policy chooses*.
2. **Reproducing the L6 initial pose in MuJoCo's 40-D training environment** (`algorithm_v19.ProgressivePPOEnv`, hardware_v11
   pipeline; red (0.011505, 1.430783, yaw −1.242319), blue (0.562651, 0.102049), obstacles at the positions above; 10 combinations
   of blue yaw / initial speed / seed):
   - `gimbal="track"` (training config: camera follows the target via the gimbal, `obs[38:40]` = gimbal estimate): **10/10 capture**,
     d ≈ 0.25–0.30 m;
   - `gimbal="manual"` (fixed camera, `obs[38:40]=0`, equivalent to the old Gazebo model): **10/10 target_contact** at
     0.19–0.20 m, 3.8–3.95 s — matching the Gazebo runs (min distance 0.175–0.188 m, contact at ~4.1 s);
   - even after adding all the Gazebo target-observation quirks (ground-truth range, 15 Hz camera age 0.018–0.070, callback-time
     pose reconstruction lag, fusion valid from the first tick) to MuJoCo, `track` still gives **10/10 capture** → those details
     are not the deciding factor.
3. **Secondary cause (wrong episode label)**: `EpisodeMonitor` used to approximate the red car as a circle of radius 0.083 m
   (the real collision box is 0.1651×0.1330, corner radius 0.106). When the red car pushes against the blue car the true centre
   distance is 0.175–0.20 m, so the circle approximation never reported contact and the episode was labelled `timeout` at 24 s.
   Fixed by an **exact OBB-SAT box-box contact test** in `_red_contacts_blue` (red box with yaw and its +0.00195 m offset; blue
   shell + marker boxes); replaying the Gazebo trajectory now yields `target_contact` at t = 4.15 s.
4. Also fixed: `on_camera_frame` used to project the camera measurement into the world frame with the pose **at callback time**
   (frames are captured up to 70 ms earlier, so hard turns shifted the target by ω·age, up to ~10–20°). It now interpolates the
   pose **at capture time** from an odometry history using the image `header.stamp` (matching hardware_v11
   `fusion.camera_geometry`), and the target estimate is re-expressed in the current base frame on every tick.

**Fix — Option A: physical gimbal tracking (implemented in this package and validated on-machine, see 0.8)**

1. **SDF (`gazebo_classic/build_gazebo_assets.py` → `models/microros_red/model.sdf`)**: `jq1_Link_fixed` / `jq2_Link_fixed`
   became revolute joints `pan` (base_link→jq1_Link, axis `0 0 1`, ±90°) and `tilt` (jq1_Link→jq2_Link, axis
   `0.0037845 -0.99999 0`, −60°…+30°, i.e. hardware_v11 `sim_travel_deg`), effort 0.13 N·m, velocity 3 rad/s.
   A second instance of the same `libmicroros_ppo_gz_joint_velocity.so` plugin (`gimbal_controller`) subscribes to `/red/ctrl/pan`
   and `/red/ctrl/tilt`; `/red/joint_state` now also publishes pan/tilt position and velocity. In `gimbal_mode:=fixed` the joints
   stay at 0, reproducing the old baseline.
2. **Core (`core.py`)**: `GimbalModel` is a line-by-line port of hardware_v11 `Gimbal` `track` mode (kp = 45°/normalized px,
   kd = 0.4, delay 0.035 s, deadband 0.6°, backlash 0.8°, τ = 0.090/0.105 s, speed limit 125°/s, limits ±90° / −60°…+30°,
   ±53° / 3 s scan after 0.35 s without detection); `CameraChain` ports the pan/tilt/optics camera geometry;
   `detect_target_deviation` returns the same normalized horizontal/vertical error as hardware_v11
   `vision.ImageDetection` (bbox centre, same focal length `f = H / (2·tan(VFOV/2))`); `ObservationBuilder.set_gimbal_angles()`
   writes `obs[38:40]`. Against the training side: `GimbalModel` max per-tick state difference **0.0** over 20 s of random inputs,
   `CameraChain` position/rotation/bearing difference **0 (≤ 4e-16)**.
3. **Node (`policy_node.py`, parameters `gimbal_mode: track`, `servo_hz: 50`)**: a 50 Hz timer feeds the latest valid detection
   (by image `header.stamp`; older than 0.22 s counts as invalid → scan/hold) into `gimbal.update`; the 20 Hz control tick calls
   `gimbal.step` and writes `estimated` to `obs[38:40]`; the 100 Hz motor tick converts pan/tilt targets into joint velocities
   over a linear ramp within the control tick (125°/s limit). The detected bearing is no longer a raw pixel angle but
   `CameraChain.ray_to_base(gimbal.at(capture_time), h, v)`. Note: when a frame's `header.stamp` is later than the latest 20 Hz
   step, the frame is buffered for one tick first (otherwise `gimbal.at()` has no anchor and the frame is dropped); the training
   pipeline satisfies this naturally through its ~60 ms camera transport delay.
4. **Episode rule and observation semantics** (changed in round 2): OBB-SAT contact in `_red_contacts_blue`; capture-time pose
   interpolation in `on_camera_frame`.

**Post-deployment verification checklist**:

```bash
ros2 launch microros_ppo_gz pursuit.launch.py auto_reset:=true max_episodes:=5
ros2 topic hz /red/ctrl/pan /red/ctrl/tilt /red/image        # 50-ish Hz commands, 15 Hz camera
ros2 topic echo /micro_ros_ppo/status --once                 # obs_diag.gimbal_pan/tilt != 0, camera_valid = 1
ros2 topic echo /red/joint_state --once | grep -A6 pan       # joints are moving
```

Expected: once the target enters the frame the gimbal swings pan toward it (first negative/positive) and tilts slightly down,
`obs[38:40]` becomes non-zero, and the policy slows down inside the 0.20–0.34 m band and holds for 0.30 s → `capture`
(MuJoCo baseline 10/10). If the gimbal jitters in ODE, first reduce `GIMBAL_EFFORT` (or SDF `max_torque`) or `kp` to rule out
mechanical/solver effects. To reproduce the old baseline: `ros2 launch microros_ppo_gz pursuit.launch.py gimbal_mode:=fixed`
(or change `gimbal_mode` in `pursuit.yaml`).

> Backup Option B (software "virtual gimbal" without changing the SDF: `obs[38:40]=estimated` while the camera stays fixed)
> only reached 4–5/10 capture in the MuJoCo prototype (not faithful for vertical error / occlusion bias), so Option A
> (physical gimbal) was chosen.

### 0.8 On-machine validation result: physical gimbal closed loop (2026-12-19 evening)

Deployment: sync `ros2_ws/src/microros_ppo_gz`, `gazebo_classic/` and `tests/` to the target machine and run
`colcon build --symlink-install --packages-select microros_ppo_gz` (~1.5 s; no C++ changes). Run:

```bash
DISPLAY=:0 LIBGL_ALWAYS_SOFTWARE=1 ros2 launch microros_ppo_gz pursuit.launch.py \
    auto_reset:=true max_episodes:=8 headless:=true
```

(no `xvfb-run` on that VM — used the GNOME session's Xwayland `:0`; the launch injects
`GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11` automatically).

Measured topics: `/red/image` 14–15 Hz, `/red/scan` 10 Hz, `/red/ground_truth` 40 Hz, `/red/joint_state` 95 Hz (with pan/tilt),
`/red/ctrl/{pan,tilt}` 95 Hz, `/micro_ros_ppo/status` and `observation40` 16–19 Hz; **0 watchdog messages**.

Results (two batches of 8 consecutive episodes, same build, same initial pose, `auto_reset`):

| Batch | `capture` | `target_contact` | `timeout` | Capture distance (m) | Capture time (s) |
|---|---|---|---|---|---|
| Batch 1 — 8 episodes | **8** | 0 | 0 | 0.235 / 0.260 / 0.283 / 0.297 / 0.300 / 0.305 / 0.308 / 0.313 | 3.75–4.15 (one 14.05) |
| Batch 2 — 8 episodes | **7** | 0 | 1 (hovered at 0.25–0.28 m after min 0.249 m) | 0.225 / 0.266 / 0.287 / 0.296 / 0.296 / 0.304 / 0.307 | 3.75–4.70 |
| `gimbal_mode:=fixed` control, 1 episode | 0 | 1 (0.186 m, 3.45 s) | 0 | — | — |

Gimbal behaviour matches training: `obs[38:40]` follows the physical joints (e.g. pan +0.53 → +0.95 rad, tilt +0.10 → +0.19 rad);
the camera bearing composed through `CameraChain` matches the ground-truth target bearing
(`obs[34:35] ≈ sin/cos(atan2(dy, dx))`); capture distance 0.25–0.30 m and ~3.7–4.0 s time match the MuJoCo `track` baseline.

**Three issues found and fixed during on-machine debugging** (all in this package, covered by tests):

1. **Detection merged the shell and the marker**: in the Gazebo render both `blue_shell` and `blue_marker` were blue, so the
   largest HSV contour became one blob whose centre sat 2.7 cm below the marker → vertical error ≈ 0 and the gimbal tilt never
   followed (measured tilt 0.00 rad vs MuJoCo 0.20). Training's fast vision projects only `blue_marker`, so the **visual** colour
   of `blue_shell` was changed to neutral grey (`build_gazebo_assets.build_blue`; saturation 51 < `hsv_low_s` 75; collision
   geometry unchanged), leaving only `blue_marker` inside the HSV band. With this fix: 4 capture / 4 contact out of 8, then the
   next two fixes brought it to 15/16.
2. **`/reset_world` does not reset hinge joints**: measured (`probe_reset.py`) pan still 0.15 rad and tilt 0.023 rad after reset.
   Across consecutive episodes, the previous episode's pan/tilt (up to ±1.5 rad) became the next episode's initial pose, unlike
   the training spawn pose. Fix: `finish()` first stows pan/tilt to the training spawn pose `GIMBAL_SPAWN_RAD = (−0.0075, −0.0351)`
   at 125°/s over 0.8 s (`_stow_until`), then requests `/reset_world` 0.85 s later (`_reset_pending_at`); `_on_world_reset` calls
   `GimbalModel.reset_to()` with the pan/tilt angles measured from `/red/joint_state` to re-seed `applied/setpoint/estimated/history`.
3. **Idle velocity reference zeroed caused a full-speed kick on the next episode's first tick**: `_publish_gimbal` set `_gimbal_ref`
   to 0 when inactive, while after reset the joints sat at residual angles (e.g. tilt −0.12) → the first tick's `target − ref`
   was large, clipped to −2.18 rad/s, and consecutive episodes drifted worse and worse (episodes 4–8 all timed out). Fix: when
   idle, `_gimbal_ref = _current_gimbal_pos()` (measured joint angle); the stow ramp in `finish()` also starts from the measured
   angle. After this fix: 15/16 capture across both batches.

**Reproduce** (on the target machine):

```bash
# 8-episode batch
ros2 launch microros_ppo_gz pursuit.launch.py auto_reset:=true max_episodes:=8 headless:=true
# old fixed-camera baseline control (expect target_contact / timeout, obs[38:40] = 0)
ros2 launch microros_ppo_gz pursuit.launch.py max_episodes:=1 headless:=true gimbal_mode:=fixed
```

---

## 1. ONNX export (Windows / Linux, artifact already generated)

### 1.1 Use the ready-made artifact

`onnx/actor40.onnx` (89,738 bytes, SHA-256 `9d9fa4ebb34a4a3d5744627d17018aeba2e56107b05f53adbd7ca08d478f750b`)
is already exported and verified (opset 17, IR 8, 12 nodes):

- input `observation`: float32 `[batch, 40]` (dynamic batch); output `action`: float32 `[batch, 2]`;
- 512 random raw observations, onnxruntime vs PyTorch reference: max absolute error **5.96e-7**, mean 5.07e-8;
  dynamic batch 1/2/7/64 pass; single-sample CPU inference p50 ≈ 0.02 ms.

`setup.py` installs `onnx/actor40.onnx` to `share/microros_ppo_gz/onnx/actor40.onnx`, which the launch uses by default.

### 1.2 Regenerate yourself (optional)

```bash
pip install torch numpy onnx onnxruntime          # or reuse the training env and add onnx, onnxruntime
cd gazebo_ros2/onnx
python export_onnx.py --checkpoint ../../checkpoints/step_000794624 --output .
# verification only (no torch needed):
python verify_onnx.py --model actor40.onnx --vectors parity_vectors.npz --report /tmp/parity.json
```

Then re-run `colcon build` so the new `onnx/actor40.onnx` is installed into the package.

### 1.3 Inference interface (as used inside the ROS node)

```python
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("actor40.onnx", providers=["CPUExecutionProvider"])
action = sess.run(["action"], {"observation": np.asarray(obs40, np.float32).reshape(1, 40)})[0][0]
v_cmd, omega_cmd = float(np.clip(action[0], -1, 1) * 0.48), float(np.clip(action[1], -1, 1) * 3.0)
```

---

## 2. Linux environment (Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic 11.10.2)

```bash
# 1) Install ros-humble-desktop (or ros-base) per docs.ros.org, then:
sudo apt update
sudo apt install -y ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros ros-humble-gazebo-plugins \
                    ros-humble-image-transport ros-humble-cv-bridge ros-humble-rqt-image-view \
                    python3-numpy python3-opencv python3-pip python3-colcon-common-extensions
python3 -m pip install --user onnxruntime       # the same /usr/bin/python3 that `ros2 run` uses
source /opt/ros/humble/setup.bash

# 2) Self-check
gzserver --version        # should be 11.10.2
ros2 pkg prefix gazebo_ros gazebo_plugins gazebo_dev   # all three print a path
python3 -c "import onnxruntime, cv2, numpy; print(onnxruntime.__version__, cv2.__version__, numpy.__version__)"
```

Notes:

- **Do not install** `ros-humble-ros-gz*`, and `gz sim` is not needed; `ros-humble-gazebo-ros-pkgs` pulls in `gazebo11`
  (11.10.2 on Jammy).
- **The camera sensor needs rendering**: `libgazebo_ros_camera.so` grabs images with OGRE inside gzserver. A desktop/GPU is
  easiest; on a headless server use `xvfb-run` (see section 4). `LIBGL_ALWAYS_SOFTWARE=1` forces llvmpipe software rendering.
- If `python3` points to conda/venv, make sure `colcon`, `ros2 run` and `pip` use the **same** interpreter; `onnxruntime`
  must be installed into the Python that `ros2 run microros_ppo_gz policy_node` actually uses (default `/usr/bin/python3`).
- `gazebo_ros`'s `gzserver.launch.py` loads `libgazebo_ros_init.so` (`/clock`, `/reset_world`), `libgazebo_ros_factory.so`
  and `libgazebo_ros_force_system.so` by default; no need to declare them in the world.

---

## 3. Deploy and build the ROS 2 workspace (two packages)

Copy the whole `gazebo_ros2/` directory to Linux (any path; `~/microros_ppo_gz` below):

```bash
cp -r gazebo_ros2 ~/microros_ppo_gz
export MICROROS_PPO_ROOT=~/microros_ppo_gz
source /opt/ros/humble/setup.bash
cd $MICROROS_PPO_ROOT/ros2_ws
colcon build --symlink-install
source install/setup.bash

# Self-check (pure Python, no Gazebo needed)
python3 $MICROROS_PPO_ROOT/tests/test_core.py            # 69 core checks, expect ALL 69 CHECKS PASSED
python3 $MICROROS_PPO_ROOT/tests/test_classic_assets.py  # 236 asset/config/plugin checks, expect ALL 236 ... PASSED
```

`colcon build` builds:

- `microros_ppo_gz` (ament_python): node, launch, config, plus `worlds/`, `models/`, `onnx/`;
- `microros_ppo_gz_plugins` (ament_cmake): `install/lib/libmicroros_ppo_gz_joint_velocity.so`.
  It needs `gazebo_dev` and `gazebo_ros` (from `ros-humble-gazebo-ros-pkgs`). The build log should show
  `Starting >>> microros_ppo_gz_plugins` → `Finished <<< microros_ppo_gz_plugins`.

Model path resolution (`model://microros_red`, `model://blue_target`): `microros_ppo_gz/package.xml` exports
`share/microros_ppo_gz/models` as `gazebo_ros`'s `gazebo_model_path`, and `gazebo_ros` appends it to `GAZEBO_MODEL_PATH` when
starting gzserver (same mechanism as `gazebo_plugins` model discovery). The plugin `.so` is exported to `install/lib` through
`microros_ppo_gz_plugins/package.xml`'s `plugin_path` and works the same way.
If startup still reports `model://microros_red` not found, use the manual fallback in the section 7 troubleshooting table.
---

## 4. First verify the Gazebo Classic scene standalone (no policy, ~5 minutes)

```bash
source /opt/ros/humble/setup.bash
source $MICROROS_PPO_ROOT/ros2_ws/install/setup.bash
export MICROROS_PPO_ROOT=~/microros_ppo_gz

# Installed paths of world / params (equivalent; pkg prefix is more robust)
WORLD=$(ros2 pkg prefix microros_ppo_gz)/share/microros_ppo_gz/worlds/pursuit_L6.world
GZ_PARAMS=$(ros2 pkg prefix microros_ppo_gz)/share/microros_ppo_gz/config/gazebo_params.yaml

# With GUI (key: params_file raises /clock to 500 Hz)
ros2 launch gazebo_ros gazebo.launch.py world:=$WORLD params_file:=$GZ_PARAMS verbose:=true

# Headless server: no gzclient; the camera still needs a virtual display + software rendering
# xvfb-run -a -s "-screen 0 1280x1024x24" \
#   env LIBGL_ALWAYS_SOFTWARE=1 ros2 launch gazebo_ros gazebo.launch.py world:=$WORLD params_file:=$GZ_PARAMS gui:=false verbose:=true
```

Expected: a 4.86 m square arena with four 0.36 m low walls and three brown box pillars (back-left (−1.18, −1.12),
centre-left (−0.49, 0), back-right (1.15, −1.08)); the red MicroROS car at (0.0115, 1.4308) facing yaw = −1.242 rad, and the
blue target at (0.5627, 0.1020). gzserver should print:

```text
Wheel velocity controller ready: 4 joints, max torque 0.120 N*m
Wheel joint [zq]: velocity command on [ctrl/zq]   (x4)
```

In another terminal check topics and rates:

```bash
ros2 topic list | grep -E '^/red/|^/clock$'   # /red/scan /red/image /red/imu /red/ground_truth /red/joint_state /clock
ros2 topic hz /clock                          # ≈ 500 Hz (not 10 Hz!)
ros2 topic hz /red/scan /red/image /red/ground_truth /red/joint_state   # ≈ 10 / 15 / 40 / 100 Hz
ros2 service list | grep reset_world          # /reset_world
ros2 topic echo /red/scan --once | head -20   # 450 ranges, angle_min=-3.14159, angle_increment≈0.01396
ros2 topic echo /red/joint_state --once | head -20
```

**Open-loop wheel velocity test** (the plugin keeps holding the last received value, so `--once` is enough):

```bash
# Forward: left zq, zh = +5 rad/s; right yq, yh = -5 rad/s (right joint axis is -y, so forward is negative there)
ros2 topic pub --once /red/ctrl/zq std_msgs/msg/Float64 "{data: 5.0}"
ros2 topic pub --once /red/ctrl/zh std_msgs/msg/Float64 "{data: 5.0}"
ros2 topic pub --once /red/ctrl/yq std_msgs/msg/Float64 "{data: -5.0}"
ros2 topic pub --once /red/ctrl/yh std_msgs/msg/Float64 "{data: -5.0}"
ros2 topic echo /red/joint_state --once | head -12   # velocity should settle around +5, +5, -5, -5
# Stop
for j in zq zh yq yh; do ros2 topic pub --once /red/ctrl/$j std_msgs/msg/Float64 "{data: 0.0}"; done
```

- Forward works: the car drives straight along its nose; if it reverses, the left/right signs are flipped (negate all four and retest).
- Turn in place left (CCW): `zq=zh=-4, yq=yh=-4` (all four joint velocities negative, because the right axis is opposite).
- If the car does not move or shakes: check the gzserver terminal for plugin errors (wrong joint names, `.so` not loaded),
  then check whether the wheels are airborne or held up by the `red_shell` collision box. In the generated model the wheel
  centre world z = 0.04525 − 0.02125 = 0.024 m = wheel radius (exactly on the ground); the `red_shell` bottom is 10.75 mm
  above the ground and never touches it.

**View the camera image**:

```bash
ros2 run rqt_image_view rqt_image_view /red/image
```

The image should show the grey floor plus red/brown blocks, and the bright blue marker when the blue car faces the camera.
The red car's own shell appears at the bottom edge of the frame (Classic cameras have no gz-sim `visibility_mask`, so they render
their own mesh), but it is red/dark grey and never triggers the blue HSV detector.

---

## 5. Closed-loop run (one command)

```bash
source /opt/ros/humble/setup.bash
source $MICROROS_PPO_ROOT/ros2_ws/install/setup.bash
export MICROROS_PPO_ROOT=~/microros_ppo_gz

ros2 launch microros_ppo_gz pursuit.launch.py                 # single episode, zero wheel velocity afterwards
# Multiple consecutive episodes (calls /reset_world after each episode, then starts the next automatically):
ros2 launch microros_ppo_gz pursuit.launch.py auto_reset:=true max_episodes:=10
# Headless (gzserver only; camera rendering still needs a display or Xvfb):
ros2 launch microros_ppo_gz pursuit.launch.py headless:=true
# Other args: verbose:=true (gzserver logs); gimbal_mode:=fixed (disable gimbal tracking, old fixed-camera baseline for A/B)
```

The launch file does two things:

1. `IncludeLaunchDescription(gazebo_ros/gazebo.launch.py)` with `world:=<share>/worlds/pursuit_L6.world`,
   `params_file:=<share>/config/gazebo_params.yaml`, `gui:=false` when `headless:=true`, `verbose`, and `server_required:=true`
   (the whole launch exits if gzserver dies). Inside gzserver `libgazebo_ros_init.so` provides `/clock` (500 Hz) and
   `/reset_world`; the model plugins produce the topics listed in section 0.4 directly.
2. `microros_ppo_gz/policy_node` (loads `config/pursuit.yaml` + `share/.../onnx/actor40.onnx`, `use_sim_time=true`).

Node behaviour (logs and topics):

- On startup it logs `waiting for fresh /red/scan and /red/ground_truth ...`; once sensors are ready it logs
  `sensors fresh -> closed-loop control started` (and it also waits for a fresh `/red/image`, see 0.6);
- Every 50 ms: build 40-D → ONNX inference → saturation → `DriveModel` → a 100 Hz timer publishes the four `Float64` wheel
  velocities to `/red/ctrl/*`;
- Gimbal (`gimbal_mode: track`, default): a 50 Hz timer updates `GimbalModel` from the latest image error; the 20 Hz control tick
  steps it and writes `estimated` into `obs[38:40]`; a 100 Hz timer publishes pan/tilt joint velocities to `/red/ctrl/pan` and
  `/red/ctrl/tilt`; the image bearing is composed into the base frame with `CameraChain` and the gimbal angle at capture time;
- `/micro_ros_ppo/observation40` (`Float32MultiArray`, 20 Hz) and `/micro_ros_ppo/status` (`String` JSON, 20 Hz) can be watched live:

```bash
ros2 topic echo /micro_ros_ppo/status
ros2 topic hz /red/scan /red/image /micro_ros_ppo/observation40 /red/ctrl/zq
```

- At the end of an episode it logs `EPISODE RESULT {"episode":1,"outcome":"capture",...}` and publishes the same JSON on
  `/micro_ros_ppo/outcome`; after a single episode it keeps wheel velocities at 0 until `Ctrl-C`;
- With `auto_reset:=true`: logs `EPISODE RESULT` → stows the gimbal → requests `/reset_world` → on response logs
  `world reset ok -> episode N+1 armed (waiting for fresh sensors)` → waits for a fresh scan / pose and continues.
  If the service does not respond within 8 s it logs `world reset via /reset_world timed out; stopping (auto_reset aborted)`
  and stops;
- Recording a bag (offline analysis / comparison with MuJoCo trajectories):

```bash
ros2 bag record -o run1 /red/scan /red/ground_truth /red/joint_state /micro_ros_ppo/observation40 \
                /micro_ros_ppo/status /micro_ros_ppo/outcome
```

---

## 6. Inside the node: where the 40-D observation comes from in Gazebo Classic

`microros_ppo_gz/core.py` + `policy_node.py` (Stage 1: **ground-truth base pose + camera pixel detection**):

| Obs block | Gazebo Classic / ROS source | Computation |
|---|---|---|
| 0–23 sectors | `/red/scan` (`libgazebo_ros_ray_sensor.so`, `radar_Link`, 360° horizontal, x-forward) | each ray angle → `floor((angle+π)·24/2π)` takes the sector's minimum valid range; invalid/empty sector = 12.0 |
| 24, 25 `dx,dy` | target tracker (world position → current base frame) | on camera detection: `world = red_xy + R(yaw)·range·[cos b, sin b]`, `range` = `/red/ground_truth` distance to the blue car (**privileged**, see below) |
| 26, 27 `dvx,dvy` | static target | `dvx = -v + ω·dy`, `dvy = -ω·dx` (same as `hardware_v11/fusion.py`) |
| 28, 29 `visible, age` | tracker state | latest camera frame detected → `visible=1` and timestamp refreshed; latest frame missed → `visible=0` but keeps the old estimate; `age ≥ 0.55 s` → clear 24–29, age = 0.55 |
| 30, 31 `v, ω` | `/red/joint_state` (`libgazebo_ros_joint_state_publisher.so`, 100 Hz) | `left = ½(q_zq + q_zh)`, `right = −½(q_yq + q_yh)`; `v = 0.024·(left+right)/2`, `ω = 0.024·(right−left)/(2·0.115)` |
| 32, 33 last command | `DriveModel.last` | `(v, ω)` after the 1-tick delay and saturation, same semantics as `red.last` in MuJoCo |
| 34–37 camera | `/red/image` (320×206 `rgb8`; node flips to BGR when `flip_rgb_to_bgr: true`) | only `blue_marker` lies in the blue HSV band (`blue_shell` visual is neutral grey, matching training fast vision which projects only the marker); OpenCV HSV `[90,75,40]~[137,255,255]` largest contour → bbox-centre normalized deviations `h=(W/2−cx)/f`, `v=(H/2−cy)/f` (`f=H/(2tan(VFOV/2))`, identical to `hardware_v11.vision`); base-frame bearing = `atan2(ray_y, ray_x)` with `ray = CameraChain(gimbal.at(capture_time))·[1,h,v]` (`atan(h)` when `gimbal_mode=fixed`); world bearing = capture-time `yaw+bearing`, re-expressed at observation time by subtracting current `yaw` → `sin/cos`; `valid=1` when detection age < 0.22 s, otherwise `[0,0,0,0.22]` |
| 38, 39 gimbal | `GimbalModel.estimated` (line-by-line port of `hardware_v11.control.Gimbal("track")`) | 50 Hz `update` (camera error → request; kp=45°/px, kd=0.4, delay 0.035 s, ±53°/3 s scan after 0.35 s without detection) + 20 Hz `step` (deadband 0.6°, backlash 0.8°, τ=0.090/0.105 s, 125°/s limit, pan ±90°, tilt −60°~+30°); identically 0 in `fixed` mode |

**Known differences between Stage 1 and the training simulator (mention them when reporting results)**

1. `range` uses Gazebo ground truth (`/red/ground_truth`, privileged). In training, `dx,dy` come from fusion of camera bearing
   and LiDAR-cluster depth; the bearing noise is slightly larger than pixel quantization, the camera has 45 ms transport +
   18 ms processing + 3% dropped frames, and the LiDAR has 18 ms delay + per-point motion compensation. The Gazebo target
   features are therefore "more accurate and fresher" than in training, so policy performance may be slightly optimistic compared
   with the real fusion path; the `visible/age` invalidation and extrapolation logic follows `Fusion` semantics.
2. Gimbal tracking is replicated by `GimbalModel` in the node driving the Gazebo pan/tilt revolute joints; its per-tick state
   matches training's `Gimbal` with difference 0, but the Gazebo joints follow `setpoint` with an ODE velocity motor (linear ramp
   inside the control tick), whereas MuJoCo uses a position servo (kp = 1.4, kv = 0.032); camera images are OGRE renders at
   15 Hz, with slightly different rounding/pixel boundaries than MuJoCo rendering.
3. Red/blue car and obstacle geometry, inertias and friction are copied item by item from the MJCF, but Classic uses **ODE**
   (`SetParam("vel")` velocity motors + soft contacts), so wheel contact and slip are not bit-identical to MuJoCo;
   `libgazebo_ros_p3d.so` reports the noiseless world pose of `base_link`, while training odometry integrates noisy wheel and IMU.
4. The episode monitor `core.EpisodeMonitor` is a **geometric approximation** (exact OBB-SAT box contact for red vs blue,
   AABB + inflation for obstacles/walls, rollover by up-down z < 0.55), not Gazebo's real contact state. It is good enough for
   capture/collision/timeout statistics; do not expect one-to-one episode labels with MuJoCo.
5. Classic LiDAR is a CPU ray sensor (`<sensor type="ray">`) without gz-sim's `visibility_mask`: it avoids self-hits by mounting
   height (sensor at base_link + 0.0789 m → world z = 0.1242 m, shell top 0.0882 m, wheel top 0.048 m). The camera does see its own
   mesh (see section 4).

**Stage 2 (optional, remove the privileged range)**: replace `range_m` in `on_image` with a LiDAR-cluster depth — find the closest
contiguous cluster in the scan sectors whose bearing agrees with the camera and whose width is 0.012–0.29 m (the `Fusion.update`
logic of `hardware_v11/fusion.py`; `algorithm_v23/deployment/ros_observation_pipeline.py` already has a ROS version), or use
that pipeline as the 40-D producer and swap inference to ONNX.

---

## 7. Interpreting the results

**First run**: use `auto_reset:=false` for one episode and confirm (a) the node enters closed loop (log
`sensors fresh -> closed-loop control started`), (b) `obs_diag.fusion_valid / camera_valid` in `/micro_ros_ppo/status` behave
sensibly as the target enters/leaves the view, (c) the car moves toward the blue target, closes to ~0.3 m and stays
(capture) rather than colliding or timing out. Then run `auto_reset:=true max_episodes:=16` / `64` and collect the `outcome`
distribution.

**Reference baseline**: MuJoCo historical L6 static target, 128 episodes = 100 capture (78%), 14 collision (11%), 14 timeout (11%).
It is normal for the first Gazebo run not to match this exactly (solver/contact/sensor timing differences); look at the failure mode:

- Many `timeout` with a large `min_distance` → the policy does not move or spins in place: check `/red/joint_state` velocity signs,
  whether `/red/ctrl/*` reaches the plugin, and the `DriveModel` mapping; `ros2 topic echo /micro_ros_ppo/status` to see whether
  `applied_v/applied_omega` are non-zero;
- Many `target_contact` (approaches too close) → closing speed too high: check whether camera/fusion bearing lags a lot
  (`camera_age`, `fusion_age`), or whether the pixel bearing sign is inverted (target on the left gives a negative bearing →
  correction turns the wrong way);
- Many `red_collision` → sectors not entering the network or the wrong coordinate frame: confirm `/red/scan` has
  `frame_id=radar_Link` and angle 0 points along the nose;
- Obstacle and blue-car positions in the episode monitor must match the world (`layout.json` vs `config/pursuit.yaml` are
  cross-checked by `test_classic_assets.py`).

**Common troubleshooting (Gazebo Classic / Humble)**

| Symptom | What to check |
|---|---|
| `Unable to find uri[model://microros_red]` / red car missing from the world | Model path: after `ros2 pkg prefix microros_ppo_gz`, confirm `share/microros_ppo_gz/models/microros_red/model.sdf` exists; confirm `gazebo_model_path` is exported in `package.xml` and you ran `colcon build` + `source install/setup.bash`. Fallback: `export GAZEBO_MODEL_PATH=$(ros2 pkg prefix microros_ppo_gz)/share/microros_ppo_gz/models:$GAZEBO_MODEL_PATH` before starting Gazebo |
| gzserver cannot find `libmicroros_ppo_gz_joint_velocity.so` or `libgazebo_ros_*.so` | `ls $MICROROS_PPO_ROOT/ros2_ws/install/lib/` should list `libmicroros_ppo_gz_joint_velocity.so`; did `colcon build` build `microros_ppo_gz_plugins`; does `echo $GAZEBO_PLUGIN_PATH` include `install/lib`; did you `source install/setup.bash` in this terminal; `gazebo_ros` plugin paths come from each package's `gazebo_ros plugin_path` export in `package.xml` |
| Node stays at `waiting for fresh /red/scan and /red/ground_truth ...` | `ros2 topic hz /red/scan /red/ground_truth /red/joint_state`; `ros2 topic echo /clock --once` has timestamps and ≈ 500 Hz; `ros2 topic info /red/scan -v` shows a subscriber |
| `/clock` only at 10 Hz / node timers 10× slower | gzserver was started without `params_file`: use `pursuit.launch.py` or add `params_file:=$(ros2 pkg prefix microros_ppo_gz)/share/microros_ppo_gz/config/gazebo_params.yaml` manually |
| `/red/image` missing / black / `Unable to start rendering` | `libgazebo_ros_camera.so` needs OGRE rendering: is `$DISPLAY` set? Headless: `xvfb-run -a -s "-screen 0 1280x1024x24"` + `LIBGL_ALWAYS_SOFTWARE=1` (mesa software rendering, lower frame rate but usable); make sure `libgl1-mesa-dri`, `mesa-utils` are installed; run `gzserver --verbose` and look for `[Err]` rendering errors |
| `/red/image` has no data at all; gzserver prints `Unable to find shader lib` / `Failed to initialize scene` / `Unable to create CameraSensor` | Missing rendering resource path (common over SSH / non-login shells): `export GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11:$GAZEBO_RESOURCE_PATH` or `source /usr/share/gazebo-11/setup.bash`. `pursuit.launch.py` injects it automatically (`_ensure_gazebo_resource_path`); a manual `gazebo`/`gzserver` start needs it set by hand. Without it no camera → the node sees an all-zero target block → **spins in place** (see 0.6) |
| Node logs `waiting for fresh /red/image (camera pipeline / rendering not ready)` | Camera has not produced an image yet; check the previous row first; confirm `ros2 topic hz /red/image` ≈ 15 Hz. The node sends zero velocity and waits (protective behaviour, not a hang) |
| `camera_valid` always 0 / red and blue swapped in the image | `ros2 run rqt_image_view rqt_image_view /red/image` to inspect colours: if the blue target appears red, the channel order differs from expected — set `flip_rgb_to_bgr` to `false` in `config/pursuit.yaml` and retest; if the image only shows grey floor, the blue car is outside the field of view (wrong initial pose/orientation) |
| Car does not move / only shakes / spins in place | Use the section 4 open-loop tests to check the plugin alone: does `/red/joint_state` velocity follow the published value; if it does not move check the `Wheel velocity controller ready` log and joint names; if it spins check the right-side axis sign; **if it only spins above 10 rad/s and is fine ≤ 10 rad/s see the `contact_max_correcting_vel` row below**; for shaking/sinking see the row after that |
| Spins in place / unstable at high-speed commands (> 10 rad/s); fine at low speed | The world's `<physics><ode><constraints><contact_max_correcting_vel>` must be **≥ 100** (currently `100.0`). Gazebo 11 treats it as a hard rigid-body angular velocity cap (`dBodySetMaxAngularSpeed`); 10 clips excess wheel speeds asymmetrically and causes spinning (see 0.6). Check around line 17 of `worlds/pursuit_L6.world`; after editing `gazebo_classic/build_gazebo_assets.py`, regenerate or edit the world directly (with `--symlink-install`, editing the source is enough) |
| Wheels sink / bounce / car gets kicked up | ODE soft-contact parameters: `LAYOUT["ode_contact"]` at the top of `gazebo_classic/build_gazebo_assets.py` (currently `kp=1e7, kd=100, max_vel=0.1, min_depth=0.001`); rerun the script and `colcon build` after changes. For strong jitter lower `kp` (e.g. 1e6) or reduce `max_step_size` to 0.001 (also set physics `real_time_update_rate` and `publish_rate` in `gazebo_params.yaml` to ~1000; the node needs no change) |
| `auto_reset` has no effect | `ros2 service list \| grep reset_world`; run `ros2 service call /reset_world std_srvs/srv/Empty "{}"` and check `/red/ground_truth` returns to the initial pose; if the service is missing, gzserver was not started through `gazebo_ros`'s `gzserver.launch.py` (so `libgazebo_ros_init.so` is not loaded) |
| `onnxruntime` not found | `pip` and `ros2 run` use different Pythons: `/usr/bin/python3 -m pip install --user onnxruntime`, or verify `python3 -c "import onnxruntime"` and `ros2 run microros_ppo_gz policy_node --help` use the same interpreter |
| `colcon build` fails in `microros_ppo_gz_plugins` | `sudo apt install ros-humble-gazebo-ros-pkgs` first; `ros2 pkg prefix gazebo_dev` should print a path; `g++ --version` must support C++17 (Ubuntu 22.04 ships g++ 11); keep the full error and compare with `gazebo_plugins`' CMake (`link_directories(${gazebo_dev_LIBRARY_DIRS})` + `ament_target_dependencies`) |
| Launch reports `gazebo.launch.py not found` or a parameter error | Confirm `ros-humble-gazebo-ros` is installed (not `ros_gz`); `ros2 pkg prefix gazebo_ros` should contain `share/gazebo_ros/launch/gazebo.launch.py` |

---

## 8. Appendix: source material index

| Path | Purpose |
|---|---|
| `checkpoints/step_000794624/{model.zip,vecnormalize.pkl,metadata.json,rollout_audit.json}` | the model, normalization statistics, 40-D/2-D contract, L6 initial-pose sample |
| `hardware_v11/configs/observation_spec.json`, `configs/observation_spec.json` | field definitions, ranges and semantics for the 40-D (extended 34–39) and base 34-D observations |
| `hardware_v11/configs/action_spec.json`, `deployment/action_adapter.py`, `envs/drive.py` | full action → Twist → wheel-velocity mapping and motor model |
| `hardware_v11/configs/sensor_timing.yaml`, `docs/{SENSOR_TIMING,LIDAR_MODEL,GIMBAL_MODEL,SENSOR_FUSION,HARDWARE_ALIGNMENT_V1_1}.md` | sensor rates / latencies / noise / mounting positions, 2-axis gimbal and fusion rules |
| `assets/mujoco/{microros_robot.xml,evader_robot.xml,scene.xml,mesh_bounds.json}` | red/blue car geometry, inertias, collision proxies, arena and obstacles |
| `assets/official/yahboomcar_ws/src/yahboomcar_description/{urdf/MicroROS.urdf,meshes/*.STL}` | official CAD/URDF (9 links, inertias and meshes) |
| `envs/pursuit_env.py`, `algorithm_v19/env.py` | placement rules, capture/collision/timeout rules, L6 stage definition |
| `scripts/build_gazebo.py` | original MJCF→gz-sim exporter (needs a vendor zip; `gazebo_classic/build_gazebo_assets.py` is its dependency-free Classic rewrite) |
| `deployment/ROS2_INTERFACE_SPEC.md`, `project_autonomy/deployment/*`, `algorithm_v22/deployment/*`, `algorithm_v23/deployment/*` | 40-D interface contract, TorchScript export reference, ROS 2 fusion node reference |
| `results/{PPO_AB_COMPARISON.md,ROOT_CAUSE_DIAGNOSIS.md}`, `DEMO_README.md` | training / baseline background and L6 performance numbers |

> Tip: the package ships `algorithm_v19/viewer.py` (real-time MuJoCo demo) and `scripts/evaluate.py` (batch evaluation).
> In a Python 3.11 environment with `mujoco==3.3.7 / stable-baselines3==2.7.1` (see `01-install.cmd`, `requirements-demo.txt`) you can
> reproduce the MuJoCo side first and then compare with the Gazebo Classic results.
