<div align="center">

# Sim2Real Playbook: Training a Visual RL Policy and Deploying It in Simulation

**From PPO training with a camera + gimbal + rotating LiDAR in MuJoCo to 15 captures in 16 closed-loop episodes in Gazebo Classic**

[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Classic_11.10.2-F5822A)](https://classic.gazebosim.org/)
[![PPO](https://img.shields.io/badge/PPO-stable--baselines3_2.7.1-2563eb)](https://stable-baselines3.readthedocs.io/)
[![ONNX](https://img.shields.io/badge/Inference-ONNX_1.19-005CED?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Sim2Real](https://img.shields.io/badge/Sim2Real-15%2F16_capture-16a34a)](#34-on-machine-results)
[![Tests](https://img.shields.io/badge/tests-69_%2B_236_passed-brightgreen)](#7-file-index)

</div>

> This document distils the real engineering trail of this project: `checkpoints/step_000794624` (pure PPO, 40-D observation → 2-D action)
> → `actor40.onnx` → closed-loop deployment on Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic 11.10.2. We went from
> "the red car spins in place" to **15 `capture` in 16 consecutive episodes**, and almost none of the problems were in the model
> itself — they were mismatches in the **contract between the training environment and the deployment environment**.

<div align="center">
  <img src="docs/images/overview_sequence.png" width="100%" alt="Gazebo closed-loop pursuit: four key moments"/>
  <sub>Overhead camera rendered by Gazebo Classic 11 inside the VM (1024×1024 @ 15 Hz), captured live together with policy telemetry at four moments of the same episode</sub>
</div>

---

## Table of contents

- [0. TL;DR](#0-tldr)
- [1. System overview](#1-system-overview)
- [2. How the visual RL policy is trained](#2-how-the-visual-rl-policy-is-trained)
  - [2.1 Training stack](#21-training-stack)
  - [2.2 Sensor-level simulation: hardware-in-the-loop MuJoCo](#22-sensor-level-simulation-hardware-in-the-loop-mujoco)
  - [2.3 Vision pipeline: camera → detector → gimbal → fusion](#23-vision-pipeline-camera--detector--gimbal--fusion)
  - [2.4 The 40-D observation and 2-D action](#24-the-40-d-observation-and-2-d-action)
  - [2.5 Reward and curriculum](#25-reward-and-curriculum)
  - [2.6 PPO configuration and training results](#26-ppo-configuration-and-training-results)
  - [2.7 Why visual RL trains stably](#27-why-visual-rl-trains-stably)
- [3. How Sim2Real is done](#3-how-sim2real-is-done)
  - [3.1 Deployment pipeline](#31-deployment-pipeline)
  - [3.2 Training ↔ deployment contract table](#32-training--deployment-contract-table)
  - [3.3 Five real pitfalls and fixes](#33-five-real-pitfalls-and-fixes)
  - [3.4 On-machine results](#34-on-machine-results)
  - [3.5 Reproduce commands](#35-reproduce-commands)
- [4. The 9-stage standard process](#4-the-9-stage-standard-process)
- [5. Notes, troubleshooting table, acceptance checklist](#5-notes-troubleshooting-table-acceptance-checklist)
- [6. Lessons learned](#6-lessons-learned)
- [7. File index](#7-file-index)

---

## 0. TL;DR

- **Training**: the policy is not a CNN looking at raw pixels — it is **40-D physical observations → MLP (40-128-128-2)**. Vision enters
  the network through **6 features**: `sin/cos(target bearing)`, `camera valid`, `camera age`, and the gimbal `pan/tilt` estimate.
  Target position and velocity come from **camera bearing + rotating LiDAR point-cluster fusion**. Training runs in a MuJoCo
  hardware-in-the-loop environment (`hardware_v11`) with realistic sensor latency, noise and dropped frames, using **SB3 PPO +
  4 parallel workers + curriculum learning**, reaching a final checkpoint at **794,624 steps**.
- **Sim2Real**: the policy is exported statelessly to **ONNX (normalization baked in, parity max abs error 5.96e-7)** and the
  deployment stack reproduces the **contract** item by item in Gazebo Classic 11: scene and assets, actuator model, 40-D observation
  pipeline, **2-axis physical gimbal**, sensor timing, episode rule and reset semantics. Result on the VM: **15 `capture` in 16
  consecutive episodes**, 0 collisions, 0 watchdog events; a `gimbal_mode:=fixed` control reproduces the old behaviour
  (`target_contact @ 0.186 m`).
- **The biggest pitfalls were never the model**: `contact_max_correcting_vel=10` is treated by Gazebo 11 / ODE as a rigid-body
  angular velocity cap; a missing `GAZEBO_RESOURCE_PATH` makes the camera sensor fail to create; **training used a 2-axis tracking
  gimbal while the deployment model had a fixed camera**, making the policy drive nose-first into the target; detection merged
  the target shell and marker into one blob; and `/reset_world` does not reset hinge joints. Everything only worked after all of
  them were fixed.

| Metric | Training side (MuJoCo) | Deployment side (Gazebo Classic 11, 16 episodes on VM) |
|---|---|---|
| Task | L6 static target · 3 obstacles · 24 s episodes | same layout reproduced (4.86 m arena + 3 obstacles + static blue car) |
| Result | 128 episodes: 100 capture / 14 collisions / 14 timeouts | **15 capture / 0 collisions / 0 contact / 1 timeout** |
| Capture distance / time | ~0.25–0.30 m / ~3.7–4.0 s (same initial pose, 10/10) | 0.225–0.313 m / 3.75–4.70 s |
| Observation | 40-D (24 sectors + 6 target + 2 twist + 2 last command + 6 camera/gimbal) | same 40-D, locked by 69 unit checks and 236 asset checks |

---

## 1. System overview

```mermaid
flowchart LR
    subgraph TR["Training · MuJoCo + hardware_v11 (20 Hz)"]
        direction LR
        A["HardwareEnv<br/>2 ms physics substeps"] --> B["Sensor emulation<br/>camera 15 Hz · gimbal 50 Hz<br/>rotating LiDAR 10 Hz · IMU/encoders"]
        B --> C["40-D raw observation"]
        C --> D["PPO actor<br/>40 → 128 → 128 → 2"]
        D -->|"action a = [a0, a1]"| E["DriveModel<br/>joint saturation · 1-tick delay · motor lag"]
        E --> A
    end
    subgraph EX["Export (simulator-independent)"]
        F["actor40.onnx<br/>VecNormalize baked into graph"]
    end
    subgraph DEP["Deployment · Gazebo Classic 11 + ROS 2 Humble"]
        direction LR
        G["/red/scan · /red/image<br/>/red/ground_truth · /red/joint_state"] --> H["core.py<br/>sectors · detector · gimbal · fusion · 40-D"]
        H --> I["ONNX Runtime<br/>actor40.onnx"]
        I --> J["DriveModel + gimbal ramp<br/>20 Hz control / 50 Hz servo / 100 Hz motors"]
        J -->|"/red/ctrl/{zq,zh,yq,yh,pan,tilt}"| K["Gazebo physics<br/>4 wheels + pan/tilt gimbal"]
        K --> G
    end
    D -.-> F -.-> I
```

**Key numbers** (aligned item by item on both sides, details in [3.2](#32-training--deployment-contract-table)):

| Module | Training (`hardware_v11` / `algorithm_v19`) | Deployment (`gazebo_ros2`) |
|---|---|---|
| Network | PPO actor, MLP `[128, 128]` Tanh | ONNX `actor40.onnx` (89,738 B, opset 17) |
| Observation / action | 40-D float32 / 2-D continuous | same, normalization inside the graph |
| Control / motors | 20 Hz / 100 Hz (2 ms substeps) | same |
| Camera | 320×206, VFOV 55°, 15 Hz, `fast` or `rendered` mode | same spec, OGRE render + HSV detector |
| Gimbal | 2-axis `track` mode (`Gimbal`), 50 Hz | SDF `pan`/`tilt` revolute joints + `GimbalModel`, 50 Hz |
| LiDAR | rotating 450 rays @ 10 Hz, per-point timestamps | Classic `ray_sensor` 450 rays @ 10 Hz |
| Scene | 4.86 m arena + 0.36 m walls + 3 × 0.46×0.46×0.44 m obstacles | generated SDF 1.6, statically verified (236 checks) |

---

## 2. How the visual RL policy is trained

### 2.1 Training stack

| Component | Version / location | Notes |
|---|---|---|
| Physics | MuJoCo **3.3.7**, `assets/mujoco/` | 2 ms physics step; 20 physics substeps = one 50 ms control step |
| Sensor hardware-in-the-loop env | `hardware_v11/environment.py` (`HardwareEnv`) | camera / gimbal / rotating LiDAR / IMU / encoders / motor model + scheduler and transport latency |
| Algorithm | **stable-baselines3 2.7.1** PPO (PyTorch, CPU training) | 4 `SubprocVecEnv` workers, `VecNormalize(norm_obs, norm_reward, clip_obs=10)` |
| Curriculum | `algorithm_v19/env.py` (`ProgressivePPOEnv`, STAGES 0–7) | stage sampling + historical-stage replay (`current_fraction=0.8`) |
| Entry points | `scripts/train_hardware_v11.py`, `algorithm_v19/train.py` | stage evaluation / promotion; checkpoints hold model / optimizer / VecNormalize / RNG |
| Config lock | `hardware_v11/configs/sensor_timing.yaml`, `configs/environment_config.yaml` | hardware-lock SHA-256 recorded in every checkpoint's metadata |

### 2.2 Sensor-level simulation: hardware-in-the-loop MuJoCo

The policy learns to **make decisions from imperfect sensor data**, not from perfect ground truth. `HardwareEnv` uses an independent
scheduler to emulate sampling, processing, transport, jitter and dropped frames for every device
(`hardware_v11/configs/sensor_timing.yaml`):

| Modality | Rate | Latency (processing + transport + jitter) | Noise / drops | Notes |
|---|---|---|---|---|
| Physics | 500 Hz (2 ms) | — | — | `policy_hz=20` |
| Camera (vision) | 15 Hz | 18 + 45 + 6 ms | `angle_sigma=0.009`, 3% dropped frames | 320×206, VFOV 55°, range 3.5 m |
| Gimbal servo | 50 Hz | 35 ms delay, τ = 0.090/0.105 s | deadband 0.6°, backlash 0.8° | speed limit 125°/s, pan ±90°, tilt −60°~+30° |
| Rotating LiDAR | 10 Hz (4500 pts/s, 450 rays/rev) | 4 + 18 + 3 ms | σ 0.002–0.01 m, 0.4% point dropout | **per-point timestamps**, motion deskew before fusion |
| IMU | ODR 400 Hz, published 20 Hz | 2 + 10 + 1 ms | gyro σ 0.012 rad/s, bias 0.004, 16-bit quantization | used in odometry heading estimation |
| Encoders / motors | 100 Hz | — | 1040 counts/rev, deadband / PWM quantization | wheel speed → measured `v, ω` |
| Odometry | 20 Hz | 3 + 12 + 2 ms | — | encoder + gyro integration only, no ground truth |
| Fusion | 50 Hz | — | camera age ≤ 0.22 s, scan age ≤ 0.27 s, track expiry 0.55 s | sole source of target position / velocity |

> [!IMPORTANT]
> The actor input contains **no** ground-truth distance/position/heading and no raycast object IDs (`metadata.json`:
> `actor_privileged_state=False`). It only sees the 40-D sensor-fusion vector — which is exactly what makes the visual RL policy
> transferable to Gazebo.

### 2.3 Vision pipeline: camera → detector → gimbal → fusion

```mermaid
flowchart LR
    IMG["Camera frame 320×206 @ 15 Hz<br/>(fast projection / rendered + HSV)"] --> DET["Blue marker bbox<br/>h=(W/2−cx)/f, v=(H/2−cy)/f<br/>f = H / (2·tan(VFOV/2))"]
    DET --> GIM["Gimbal 50 Hz<br/>PD + delay + deadband/backlash<br/>+ speed limit + search scan"]
    GIM -->|"setpoint → pan/tilt joints"| CAM["Camera optical axis moves"]
    CAM --> IMG
    DET --> GEO["CameraChain<br/>gimbal.at(t_capture) ⊕ pose interpolation<br/>→ base-frame ray / bearing"]
    GEO --> FUS["Fusion 50 Hz<br/>camera bearing + scale gate<br/>+ deskewed LiDAR cluster"]
    LID["Rotating LiDAR 450 rays @ 10 Hz<br/>per-point timestamps → deskew"] --> FUS
    FUS --> OBS["40-D: obs[24:29] target block<br/>obs[34:39] camera/gimbal block"]
```

**① Detection (`hardware_v11/vision.py`)** only projects/recognises `blue_marker` (the 0.09×0.10×0.07 m marker box on the blue car):

| Mode | Implementation | Use |
|---|---|---|
| `fast` (default) | take 80 surface samples on the marker → project to pixels → `mj_multiRay` occlusion test → visible-point bbox → Gaussian angle noise, 3% dropped frames | main training mode, fast |
| `rendered` | MuJoCo `Renderer` renders the onboard camera → HSV threshold `[90,75,40]–[137,255,255]` → largest contour bbox | same family as the real/deployment detector |

The output is the **normalized image deviation** `horizontal / vertical` and apparent size `width / height` (in normalized pixels,
focal length set by VFOV), not raw pixel values — so Gazebo 320×206 and training 320×206 use the same scale.

**② Gimbal (`Gimbal`, track mode)**: detection deviation → pixel-space PD (kp = 45°/normalized px, kd = 0.4, 35 ms delay) →
deadband 0.6° / backlash 0.8° / first-order lag τ = 0.090, 0.105 s / speed limit 125°/s / limits pan ±90°, tilt −60°~+30°;
**after 0.35 s without detection it performs a ±53° / 3 s search scan**. The estimated gimbal angles are written to `obs[38:40]`.
This makes "search — align — track" a closed loop the policy can perceive: the camera sits on the gimbal, and rotating the gimbal
changes the next frame's field of view.

**③ Camera geometry → bearing (`CameraChain` + `PoseHistory`)**: transform the detection ray from the optical frame to the world
frame using the **capture-time** gimbal angle (`gimbal.at(t)`, with history interpolation) and odometry pose (including 85 ms pose
prediction), then re-express it at observation time with the **current yaw** as `sin/cos(bearing)`. If the camera has had no valid
detection for more than 0.22 s, `obs[36:37]` becomes `[0, 0.22]`.

**④ Fused ranging / velocity (`Fusion.update`, 50 Hz)** — target range comes **neither from the camera alone nor from LiDAR alone**;
the two are complementary:

1. The camera provides bearing and apparent height → depth prior `scale_depth = 0.070 / max(bbox_height, 0.008)`;
2. Each LiDAR point is deskewed by `t − t_capture` (keep only points with `|Δt| ≤ 60 ms`) and split into clusters at gaps > 0.11 m
   (the ring wraps around);
3. Candidate cluster conditions: width 0.012–0.29 m, depth within `0.38×~2×scale_depth`, bearing difference from the camera
   `≤ max(0.050, 0.6·bbox_width)`;
4. Camera bearing compensates the lateral bias of a partially visible radar face: `angle = bearing + 0.25·offset`,
   centre = optical origin + `(depth + 0.06)·[cos, sin]`;
5. Score and select the best cluster (bearing error + log-depth ratio + previous-frame prior); velocity low-pass with `α=0.65/0.35`;
   if no unique candidate, `valid=0`, but the track can still coast for `track_expiry_s=0.55 s`;
6. At observation time output `rel = R(yaw)ᵀ (pos + vel·age − base)`, `dv` (with the ego-motion kinematics term subtracted),
   `visible`, `age` → fill `obs[24:29]`.

> [!NOTE]
> The beauty of this design: **the camera answers "which one is the target" (identity + bearing + scale), and LiDAR answers
> "how far away it is" (cluster depth)**. When the target is occluded, the last position + velocity extrapolate (`age` capped at
> 0.55 s); when the target is lost, the gimbal automatically scans to reacquire it.

### 2.4 The 40-D observation and 2-D action

| Index | Content | Training-side source | Deployment-side equivalent |
|---|---|---|---|
| 0–23 | 24 sector minimum distances (empty = 12) | motion-compensated scan as delivered | `/red/scan` → `core.sectors_from_ranges` |
| 24–25 | Target `dx, dy` (base frame) | `Fusion` position + extrapolation, rotated by current yaw | `Tracker` (camera bearing + range) → same formula |
| 26–27 | Target relative velocity `dvx, dvy` | `Fusion` velocity difference + ego kinematics | `Tracker` difference |
| 28–29 | `visible`, fusion age (≤ 0.55 s) | `Fusion.observation` | `Tracker` |
| 30–31 | Measured `v, ω` | odometry from encoders + IMU | `/red/joint_state` four wheel velocities → twist |
| 32–33 | Last tick's applied command | `DriveModel` delayed command | same `DriveModel` implementation |
| 34–35 | `sin/cos(camera target bearing)` | capture-time gimbal/pose → world bearing → re-expressed with current yaw | `CameraChain` + `gimbal.at(t)` |
| 36–37 | Camera valid flag, camera age (≤ 0.22 s) | time of the latest valid detection | detection timestamp |
| 38–39 | Gimbal `pan, tilt` estimate (rad) | `Gimbal.estimated` | `GimbalModel.estimated` |

**Action**: `a ∈ [-1,1]²` (unbounded diagonal Gaussian + environment clipping) → `v = 0.48·a0`, `ω = 3.0·a1` → joint saturation
(`d = 0.115·ω`, scale down proportionally when `peak = max(|v−d|, |v+d|) > 0.576`) → **1-tick delay** → motor model
(accel 65 / brake 95 rad/s², τ = 0.065 s) → four wheel joint velocities `(zq, zh, yq, yh)` (right side axis −y, so forward is
negative there). Normalization: paired `VecNormalize` (`epsilon=1e-8`, `clip_obs=10`), embedded into the ONNX graph at export.

### 2.5 Reward and curriculum

**Reward** (`envs/pursuit_env.py` + `configs/environment_config.yaml`, per 50 ms control step):

| Term | Value | Trigger / definition |
|---|---|---|
| Distance progress | `+5.0 × Δdistance(m)` | net reduction relative to the previous step |
| Capture success | `+18.0` | distance in 0.20–0.34 m for 0.30 s, closing ≤ 0.25 m/s and closing progress > 0.035 m/s |
| Red car collision | `−12.0` | wall / obstacle hit |
| Target contact | `−14.0` | touching the blue car (the reward also forbids driving into it) |
| Out-of-bounds / invalid | `−12.0` | leaving the arena, rollover, non-finite values |
| Time cost | `−0.012 / step` | encourages finishing quickly |
| Action smoothness | `−0.025 × ‖Δa / [v_max, ω_max]‖` | suppresses jitter |

**Progressive curriculum** (`STAGES` in `algorithm_v19/env.py`: each stage is evaluated on 12 independent gate seeds and must pass
**twice in a row** to be promoted; stage 1 needs capture ≥ 50%, others ≥ 42%, collisions ≤ 3/12):

| Stage | Name | Obstacles | Target speed | Distance range (m) | Initial visibility probability |
|---|---|---|---|---|---|
| 0 | static_near_visible | 0 | static | 0.365–0.62 | 1.0 |
| 1 | static_medium_visible | 0 | static | 0.70–2.15 | 1.0 |
| 2 | static_random_visibility | 0 | static | 0.70–2.60 | 0.5 |
| 3 | dynamic_low_speed | 0 | 0.45× | 0.82–2.80 | 0.5 |
| 4 | dynamic_full_speed_empty | 0 | 1.0× | 0.82–3.20 | 0.5 |
| 5 | dynamic_single_obstacle | 1 | 1.0× | 0.82–3.20 | 0.5 |
| 6 | dynamic_multiple_obstacles | 3 | 1.0× | 0.82–3.40 | 0.5 |
| 7 | dynamic_full_six_obstacles | 6 | 1.0× | 0.82–3.40 | 0.5 |

> [!TIP]
> This checkpoint `step_000794624` is the **L6 static-target** variant: `metadata.json` records `stage=6`,
> `passed_stages=[0,1,2,3,4]`, `worker_stages=[6,6,6,6]` (all 4 parallel workers on L6); with
> `PROJECT_AUTONOMY_TARGET_STATIONARY=1` the L6 target is static, and training continued from `step_000729088` to `794,624`
> (`additional_interactions=532,480`), covering the full "3 obstacles + static target + random occlusion/orientation" task.

### 2.6 PPO configuration and training results

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| Algorithm | PPO (SB3 2.7.1) | `n_steps` / `batch_size` | 512 / 128 |
| Policy network | MLP pi `[128,128]` + vf `[128,128]`, Tanh | `n_epochs` | 8 |
| Learning rate | `3e-4` | `gamma` / `gae_lambda` | 0.99 / 0.95 |
| `clip_range` | 0.2 | `ent_coef` | 0.006 |
| `vf_coef` | 0.5 | `max_grad_norm` | 0.5 |
| Reference KL coefficient | 0.2 (vs. old checkpoint) | Action distribution | unbounded diagonal Gaussian + env clipping |

**Results**:

- Training volume: **794,624** global steps (`n_updates=3104`), 4 parallel environments;
- Offline evaluation (`results/ROOT_CAUSE_DIAGNOSIS.md`, L6 static target, 128 episodes): **100 capture / 14 collisions / 14 timeouts**;
  of the collisions, 13 were obstacles, 1 boundary and 0 target contact — the policy "avoids, pursues, but obstacle detours /
  reacquisition are still weak spots"; it missed the formal L6 gate (≥ 103 capture, ≤ 25 collisions) by 3 episodes;
- MuJoCo control at the same initial pose (`fixed_stage=6` + static target): `track` (training config) **10/10 capture**;
  `fixed` (old fixed camera) **10/10 target_contact**;
- Follow-up A/B tuning (`results/PPO_AB_COMPARISON.md`): two candidates of 32,768 steps each did not improve the paired
  64-episode result, so 794,624 remains the baseline.

<details>
<summary>Training commands and artifacts (click to expand)</summary>

```bash
# hardware_v11 standard PPO (from scratch or from a given stage)
python scripts/train_hardware_v11.py --help
# v19 progressive curriculum training (fixed stage / curriculum promotion)
python -m algorithm_v19.train --help
# single-stage evaluation (fixed L6)
python -m algorithm_v19.evaluate --help
```

- Checkpoint directory: `checkpoints/step_000794624/` (`model.zip`, `vecnormalize.pkl`, `optimizer_state.pkl`, `rng_state.pkl`,
  `metadata.json`, `rollout_audit.json`)
- Experiments and diagnosis: `results/PPO_AB_COMPARISON.md`, `results/ROOT_CAUSE_DIAGNOSIS.md`
- Hardware-in-the-loop timing and parameters: `hardware_v11/configs/sensor_timing.yaml`, `configs/environment_config.yaml`

</details>

### 2.7 Why visual RL trains stably

1. **Vision as features, not pixels**: the detector only finds the blue marker in a rendered frame or projection, outputting
   low-dimensional, stable, interpretable `bearing/scale`; the policy network is never dominated by texture or lighting.
2. **Camera and LiDAR are complementary, not redundant**: vision gives "identity + bearing + apparent scale", LiDAR gives
   "distance + obstacle geometry", and the gimbal gives "where to look actively". Every channel has explicit `valid/age` semantics.
3. **Imperfection is deliberately kept during training**: transport latency, dropped frames, angular noise, per-point LiDAR
   timestamps and gimbal deadband/backlash all enter the simulation — the policy learns to "wait for fresh data" and "extrapolate
   using age" instead of assuming instant perfect observations.
4. **Curriculum + gated promotion**: from "unoccluded, near, static" to occlusion/distance/obstacles; each stage is gated on
   12 independent seeds and two consecutive passes, avoiding wasting budget on infeasible configurations.
---

## 3. How Sim2Real is done

### 3.1 Deployment pipeline

```mermaid
flowchart LR
    subgraph GZ["Gazebo Classic 11.10.2 (gzserver, /clock 500 Hz)"]
        WORLD["pursuit_L6.world<br/>arena + 3 obstacles + red/blue models"] --> SEN["Sensor plugins<br/>ray / camera / p3d / joint_state / imu"]
        CTRL["joint_velocity plugin<br/>libmicroros_ppo_gz_joint_velocity.so"] --> WORLD
    end
    subgraph NODE["microros_ppo_gz/policy_node (ROS 2 Humble, rclpy)"]
        CORE["core.py (ROS-free)<br/>sectors · detector · GimbalModel · Tracker · 40-D · episode rule"] --> ORT["ONNX Runtime<br/>actor40.onnx"]
        ORT --> DRIVE["DriveModel + gimbal ramp"]
        DRIVE --> OUT["/red/ctrl/{zq,zh,yq,yh,pan,tilt}"]
        CAM["/red/image"] --> CORE
        SCAN["/red/scan"] --> CORE
        ODOM["/red/ground_truth"] --> CORE
        JS["/red/joint_state"] --> CORE
    end
    SEN --> CAM
    SEN --> SCAN
    SEN --> ODOM
    SEN --> JS
    OUT --> CTRL
    CORE -->|"status / observation40 / outcome"| MON["Telemetry probe<br/>JSONL logs"]
```

**ROS topics (measured on the VM)**:

| Topic | Type | Rate | Notes |
|---|---|---|---|
| `/red/scan` | `LaserScan` | 10 Hz | Classic ray sensor, 450 rays, σ 0.01 |
| `/red/image` | `Image` (rgb8) | 14–15 Hz | 320×206, 15 Hz; node flips to BGR when `flip_rgb_to_bgr` is true |
| `/red/ground_truth` | `Odometry` | 40 Hz | p3d plugin; Stage-1 also provides the target range (see warning below) |
| `/red/joint_state` | `JointState` | 95–100 Hz | 4 wheel joints + `pan`/`tilt` position and velocity |
| `/red/imu` | `Imu` | 20 Hz | model imu sensor |
| `/red/ctrl/*` | `Float64` ×6 | 95–100 Hz | 4 wheel velocity commands + gimbal `pan`/`tilt` joint velocities |
| `/micro_ros_ppo/status`, `/observation40` | `String` / `Float32MultiArray` | 16–19 Hz | telemetry and per-tick 40-D observation |

<div align="center">
  <img src="docs/images/gimbal_trace.png" width="92%" alt="Closed-loop telemetry: distance, gimbal, policy action"/>
  <sub>Live closed-loop telemetry: distance enters the 0.20–0.34 m band and holds for 0.30 s → <code>capture</code>; gimbal pan/tilt estimates follow the mechanical joints; policy actions saturate</sub>
</div>

> [!WARNING]
> **Stage-1 privileged simplification**: in training the target position comes from `Fusion` (camera gating + LiDAR cluster).
> In the Gazebo deployment, `policy_node.on_image` currently computes `range_m` from the `ground_truth` blue-car position and
> combines it with the camera `bearing` to form the target position (updated only when `camera_valid=1`; all zeros without a
> camera). This is fine for a "static target + known map" validation, but it is not strictly privilege-free deployment. For full
> sim2real, replace `range_m` with LiDAR-cluster depth (same logic as `hardware_v11/fusion.py`) and run another A/B comparison.

### 3.2 Training ↔ deployment contract table

| Contract item | Training side | Deployment side | How verified / result |
|---|---|---|---|
| Policy interface | 40-D → 2-D, MLP 128×2 Tanh | same ONNX, normalization embedded | `onnx/verify_onnx.py`: max abs error **5.96e-7**, dynamic batch 1/2/7/64 |
| Action scale / saturation / delay | `0.48/3.0`, joint saturation 0.576, 1-tick delay | same `core.DriveModel` (2 ms substeps) | `test_core.py` unit checks |
| Wheel axes / direction | right wheel axis −y, forward is negative | same SDF joint axes | open loop `zq=zh=+s, yq=yh=−s`: `dθ/s=±s`, `dyaw≈0` |
| Scene | 4.86 m arena, 0.36 m walls, 3 obstacles, initial pose | `build_gazebo_assets.py` generates SDF 1.6 | `test_classic_assets.py` 236 checks |
| LiDAR 24 sectors | motion-compensated scan → 24 sector minimum distances (empty = 12) | `core.sectors_from_ranges`, same algorithm | static-scene sector comparison |
| Camera geometry | 320×206, VFOV 55°, HFOV 77.96° | same | `layout.json` / yaml checks |
| Image decoding | rendered: MuJoCo RGB→HSV | OGRE rgb8 → flip to BGR → HSV | measured flipped bearing 4.19° vs ground truth 3.70°; unflipped −34.87° |
| Detection target | fast/rendered only sees `blue_marker` | `blue_shell` visual → neutral grey (S=51<75), only marker inside HSV band | captured-frame connected components + gimbal tilt tracking |
| Camera deviation semantics | bbox-centre normalized `h, v` | same (`detect_target_deviation`) | matches the `hardware_v11.vision.ImageDetection` formula |
| Gimbal controller | `Gimbal("track")`: kp/kd/delay/deadband/backlash/τ/limit/scan | line-by-line port `GimbalModel` | 20 s random 15 Hz input, per-tick difference **0.0** |
| Camera chain geometry | `CameraChain` (pan/tilt/optics axes) | `core.CameraChain` | position/rotation/bearing max difference **0 / 4.4e-16** |
| Gimbal observation | `obs[38:40]=gimbal.estimated` | same + physical joints (0.13 N·m, 3 rad/s) | on VM `obs[38:40]` lags `joint_state` by ~0.05–0.1 s |
| Timing | camera 15 Hz, gimbal 50 Hz, control 20 Hz, motors 100 Hz | same (control / servo / motor timers) | `/red/image` 15 Hz, `/red/ctrl/*` 95 Hz |
| `/clock` | MuJoCo 2 ms substeps | `/clock` 500 Hz (`gazebo_params.yaml`) | `ros2 topic hz /clock` |
| Episode rule | distance band, hold, closing, closing progress, contact geometry | `EpisodeMonitor` (OBB-SAT box contact, including `red_yaw`) | replay of the same trajectory compared |
| Reset | `env.reset()` | `/reset_world` + gimbal stow + delay + `reset_to()` | 8 consecutive episodes, no drift |
| Visual resources | MuJoCo renderer | `GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11` (injected by launch) | node gating + warning when camera missing |

### 3.3 Five real pitfalls and fixes

> All of these appeared as "the policy is misbehaving" (spinning, failing to reach, nose-diving into the target, degrading over
> episodes), yet the root cause was always the environment / contract. Use a fixed diagnostic order:
> **first check whether topics exist and at what rate → then open-loop actuators → then compare the 40-D observation dimension
> by dimension → finally run the MuJoCo control experiment.**

| # | Symptom | Root cause | Verification | Fix |
|---|---|---|---|---|
| 1 | **Spins in place** at high speed | `contact_max_correcting_vel=10.0` in `pursuit_L6.world` is treated by Gazebo 11 + ODE as a **hard rigid-body angular velocity cap**; saturated wheel speeds > 10 rad/s get clipped asymmetrically | open-loop sweep `s=10.0/10.5/12/16`: 10.0 fine, 10.5 immediately yaws ~150°/s; at 100.0 all drive straight | generator and world set to `100.0`; static test added |
| 2 | Spins in place "searching"; **target block all zeros** | SSH / unsourced shell lacks `GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11` → OGRE `Failed to initialize scene` → camera sensor is never created → no `/red/image` | `ros2 topic hz /red/image` prints nothing; gzserver `[Err]` logs; `camera_valid=0, fusion_valid=0` | launch injects the resource path; `policy_node.camera_alive()` gating (zero velocity, no inference until fresh images arrive); watchdog includes camera |
| 3 | Stops at **~0.17 m touching the blue car**, 24 s timeout | training used a **2-axis tracking gimbal** (`obs[38:40]` moves); the Gazebo model had a fixed camera with `obs[38:40]≡0` → out-of-distribution input, the policy drives straight in | MuJoCo same initial pose: `track` 10/10 capture vs `fixed` 10/10 target_contact; on VM `obs[38]` stayed 0 while training trajectories reach pan ±1.5 rad | **Option A physical gimbal**: SDF `pan`/`tilt` revolute joints + `gimbal_controller` plugin + `GimbalModel` + `CameraChain` + node 50/100 Hz control |
| 4 | Gimbal **tilt does not follow** (measured 0.00 vs MuJoCo 0.20) | in the render both `blue_shell` and `blue_marker` are blue; the largest HSV contour merged both boxes into one blob 2.7 cm too low → vertical error ≈ 0 | captured-frame connected components / HSV stats; compare `obs[34:35]` with ground-truth bearing | `blue_shell` **visual** colour changed to neutral grey (0.20, 0.21, 0.25; S≈51 < `hsv_low_s`=75; collision unchanged), only the marker stays inside the HSV band |
| 5 | Consecutive episodes **get worse and worse** (later episodes all timeout, min_d 0.32→1.06) | ① `/reset_world` **does not reset hinge joints** (after reset pan still 0.15 rad, tilt 0.023 rad); ② idle gimbal velocity reference zeroed → next episode's first tick has a huge `target−ref`, clipped to −2.18 rad/s kick | `probe_reset.py` measured joint angles after reset; per-tick comparison of `_gimbal_ref` and joint velocities | `finish()` stows the gimbal to the training spawn pose `(−0.0075, −0.0351)` over 0.8 s → delayed `/reset_world` (+0.85 s) → `GimbalModel.reset_to(measured angles, now)` replay; idle reference = measured `joint_state` angle |

<details>
<summary>Implementation details of Option A for pitfall #3 (SDF / node / numerical parity)</summary>

**SDF** (`gazebo_classic/build_gazebo_assets.py` → `models/microros_red/model.sdf`)

- `jq1_Link_fixed` / `jq2_Link_fixed` became revolute joints `pan` (base_link→jq1_Link, axis `0 0 1`, ±90°) and
  `tilt` (jq1_Link→jq2_Link, axis `0.0037845 -0.99999 0`, −60°~+30°), effort `0.13 N·m`, velocity `3 rad/s`;
- a new `gimbal_controller` plugin instance (reusing `libmicroros_ppo_gz_joint_velocity.so`, subscribing to `/red/ctrl/pan`
  and `/red/ctrl/tilt`);
- `/red/joint_state` gains pan/tilt position and velocity; in `gimbal_mode:=fixed` the joints stay at 0 as the old A/B baseline.

**Node** (`policy_node.py`, parameters `gimbal_mode: track`, `servo_hz: 50`)

- 50 Hz: feed the latest valid detection (by image `header.stamp`; older than 0.22 s counts as invalid → scan/hold) to
  `GimbalModel.update`;
- 20 Hz control tick: `GimbalModel.step`, write `estimated` into `obs[38:40]`; compose the camera bearing into the base frame via
  `CameraChain.ray_to_base(gimbal.at(capture_time), h, v)`;
- 100 Hz motor tick: convert pan/tilt targets to joint velocities over a linear ramp within the control tick (125°/s limit);
- when a frame timestamp is later than the latest 20 Hz step, buffer it for one tick before computing (otherwise `gimbal.at()` is
  `None` and the frame is dropped; the training pipeline satisfies this naturally through ~60 ms transport latency).

**Parity**: `core.GimbalModel` vs `hardware_v11.control.Gimbal("track")` on 20 s of random 15 Hz input (including dropped frames,
scanning, limits): max per-tick difference in `request / estimated / setpoint / applied / at()` **0.0**; `core.CameraChain` vs
`hardware_v11.fusion.CameraChain`: position/rotation/bearing max difference **0 / 4.4e-16**.

</details>

### 3.4 On-machine results

**Test environment**: Ubuntu 22.04 VM, ROS 2 Humble, Gazebo Classic 11.10.2; the VM has no `xvfb-run`, so the GNOME session's
Xwayland was used: `DISPLAY=:0 LIBGL_ALWAYS_SOFTWARE=1 ros2 launch microros_ppo_gz pursuit.launch.py auto_reset:=true
max_episodes:=8 headless:=true`. After each episode the gimbal is stowed, then a delayed `/reset_world` runs, then the gimbal
model is replayed from the measured joints.

<div align="center">
  <img src="docs/images/onboard_vision.png" width="100%" alt="Onboard camera detection sequence"/>
  <sub>Onboard camera 320×206 (2× upscaled): HSV detects only the blue marker; stable detection at far/mid/near range; at 0.31 m the target leaves the frame and the camera becomes invalid — fusion and history estimation finish the last 0.30 s hold</sub>
</div>

| Batch | `capture` | `target_contact` | `timeout` | Capture distance (m) | Capture time (s) |
|---|---|---|---|---|---|
| Batch 1 — 8 episodes | **8** | 0 | 0 | 0.235 / 0.260 / 0.283 / 0.297 / 0.300 / 0.305 / 0.308 / 0.313 | 3.75–4.15 (one 14.05) |
| Batch 2 — 8 episodes | **7** | 0 | 1 (hovered at 0.25–0.28 m after min 0.249 m) | 0.225 / 0.266 / 0.287 / 0.296 / 0.296 / 0.304 / 0.307 | 3.75–4.70 |
| `gimbal_mode:=fixed` control, 1 episode | 0 | 1 (0.186 m, 3.45 s) | 0 | — | — |

**Measured topics**: `/red/image` 14–15 Hz, `/red/scan` 10 Hz, `/red/ground_truth` 40 Hz, `/red/joint_state` 95 Hz (with pan/tilt),
`/red/ctrl/{pan,tilt}` 95 Hz, `/clock` 500 Hz, `status`/`observation40` 16–19 Hz; 0 watchdog messages in the log.
`obs[34:35]` ≈ `sin/cos(atan2(dy, dx))`; `obs[38:40]` agrees with the physical joints (lag ~0.05–0.1 s).

<div align="center">
  <img src="docs/images/gazebo_gui.png" width="88%" alt="Gazebo Classic GUI on the VM"/>
  <sub>Gazebo Classic 11 GUI running on the VM desktop (4.86 m arena, three box-pillar obstacles, blue target car)</sub>
</div>

**How to read the boundary case**: the single timeout is a policy hovering inside the 0.25–0.28 m band with closing progress
below 0.035 m/s (so the 0.30 s hold never accumulated); it is edge behaviour of the policy under Gazebo observations. Overall
15/16 is the same order as the MuJoCo `track` baseline.

### 3.5 Reproduce commands

```bash
# On the VM (about one minute for 8 episodes)
source /opt/ros/humble/setup.bash
source ~/gazebo_ros2/ros2_ws/install/setup.bash
ros2 launch microros_ppo_gz pursuit.launch.py auto_reset:=true max_episodes:=8 headless:=true
# Old fixed-camera baseline control (expect target_contact / timeout, obs[38:40]=0)
ros2 launch microros_ppo_gz pursuit.launch.py max_episodes:=1 headless:=true gimbal_mode:=fixed

# Tests / static checks (no ROS / Gazebo needed)
cd ~/gazebo_ros2
python3 tests/test_core.py               # 69 checks: actions/drive/sectors/detector/gimbal/camera chain/monitor
python3 tests/test_classic_assets.py     # 236 checks: SDF/plugins/joints/params/node/launch consistency
python3 onnx/verify_onnx.py --model onnx/actor40.onnx --vectors onnx/parity_vectors.npz --report /tmp/parity.json
```

> [!NOTE]
> If the VM has no `xvfb-run`, use GNOME's Xwayland: `DISPLAY=:0 LIBGL_ALWAYS_SOFTWARE=1`; with a physical monitor simply run the
> GUI (drop `headless:=true`).
---

## 4. The 9-stage standard process

| # | Stage | Input | Output | Gate (pass criterion) |
|---|---|---|---|---|
| 0 | Contract inventory | training code, checkpoint, configs | model card, 40-D/2-D spec, scene parameters | every dimension has a definition, source and no-data default |
| 1 | ONNX export & parity | checkpoint + VecNormalize | `actor40.onnx` + parity report | max abs diff vs SB3 < 1e-5 |
| 2 | Fixed MuJoCo gold standard | fixed initial pose / seed | gold-standard trajectory and outcome | reproduces the successful training behaviour (L6 10/10) |
| 3 | Scene / asset reproduction | MJCF/URDF, layout | SDF world/models, yaml, layout | static checks all pass; ODE parameters right; open-loop motion works |
| 4 | Actuator reproduction | `envs/drive.py` | wheel-velocity plugin + DriveModel | open-loop speed sweep: direction, linearity, straight driving `dyaw≈0` |
| 5 | Sensor / perception reproduction | LiDAR/camera/fusion code | topics + detector + first 34 dims of 40-D | rates, flip, bearing error vs ground truth within thresholds |
| 6 | Policy node / runtime | outputs of stages 1/4/5 | `policy_node.py` | sensor gating, watchdog, clean exit, auto reset |
| 7 | Episode rule / reset alignment | `envs/pursuit_env.py` | `EpisodeMonitor` | same-trajectory replay gives the same labels; consecutive episodes do not drift |
| 8 | Closed-loop validation & statistics | all artifacts | telemetry logs, multi-episode statistics, docs | multi-batch, multi-episode results on par with the MuJoCo baseline |

**Principle**: change one dimension at a time. Understand the policy in MuJoCo first (stage 2), then touch Gazebo; in Gazebo go
open-loop first (stage 4), then sensors (stage 5), and only then close the loop (stage 8).
Whenever "the policy looks stupid", compare the observation dimension by dimension before suspecting the policy.

---

## 5. Notes, troubleshooting table, acceptance checklist

### 5.1 Notes

**Versions & environment**
- Confirm the ROS distribution and Gazebo generation first (Humble / Classic 11 ≠ Jazzy / gz-sim); archive old assets, never mix them;
- `GAZEBO_RESOURCE_PATH` must contain `/usr/share/gazebo-11` (OGRE / camera depend on it); the launch injects it automatically;
- `/clock` publish rate must be several times the control rate (500 Hz in this project);
- With `--symlink-install`, Python package sources are copied to `build/` — rerun `colcon build --packages-select` after edits.

**Physics & actuators**
- In Gazebo 11, `contact_max_correcting_vel` is a hard angular velocity cap: `10` destabilises wheels above 10 rad/s → use at least `100`;
- Right wheel joint axis is −y (forward is negative), `fmax=0.12`, wheel radius 0.024, contact parameters aligned item by item;
  verify with an open-loop speed sweep first;
- `/reset_world` does not reset hinge joints; for consecutive episodes: "stow → delayed reset → rebuild from measured angles";
  the idle reference angle follows the measured angle.

**Sensors & perception**
- Image channel order, HFOV, and the detection target must match training (only `blue_marker` inside the HSV band; shell visual neutral grey);
- Timestamps must take part in pose reconstruction (`gimbal.at(t_capture)` + pose interpolation); `age` gating matches training;
- Never run inference before sensors are ready; the watchdog must cover every sensor.

**Observation & episode rule**
- Build a "source → formula → no-data value" table for each of the 40 dims and check dimension by dimension; the gimbal `obs[38:40]`
  is part of the policy input;
- Align episode-rule geometry (OBB-SAT, sizes, offsets), thresholds and order line by line with training; re-express the world
  bearing with the current yaw on every tick.

**Engineering practice**
- Keep the core logic ROS-free in `core.py` and lock its behaviour with unit tests; the asset generator is the single source of truth;
- Use an external telemetry probe (`status + observation40 + joint_state + ctrl rates + outcome`) instead of guessing from logs;
- Never store plaintext passwords in code/scripts/docs; use LF line endings for remote scripts; keep Chinese docs in UTF-8 (or translate them).

### 5.2 Troubleshooting table

| Symptom | Most likely root cause | Verification | Fix |
|---|---|---|---|
| Spins in place at high speed | `contact_max_correcting_vel=10` | open-loop `s=10.0/10.5/12`, watch `dyaw` | set `100.0` and regenerate the world |
| Spins in place hunting for the target; target block all zeros | no camera rendering (missing `GAZEBO_RESOURCE_PATH`) | `ros2 topic hz /red/image`; gzserver `[Err]` log | launch injects the path + `camera_alive()` gating |
| Stops at ~0.17 m touching the car, timeout | training had a gimbal, deployment gimbal always 0 | MuJoCo `track` vs `fixed` control; inspect `obs[38:40]` | physical gimbal + `GimbalModel` + `CameraChain` |
| Gimbal tilt does not follow | HSV merges shell + marker into one blob | captured-frame components / HSV; compare tilt | shell visual → neutral grey |
| Consecutive episodes get worse and worse | `/reset_world` does not reset joints + idle reference zeroed causes a kick | `probe_reset.py`; inspect first-tick velocity | stow + delayed reset + `reset_to()` + measured-angle reference |
| Camera left/right or up/down inverted | channel flip or camera axis convention | compare bearing with ground truth with/without flip | set `flip_rgb_to_bgr` / chain geometry from measurement |
| Wheels do not turn / jitter / sink | plugin not loaded, fmax=0, wrong joint name, contacts too soft | open-loop `joint_state`; plugin logs | check plugin/namespace/joint names; tune contact parameters |
| Direction / turning inverted | right wheel axis −y sign | publish a positive speed on one side | fix the right-wheel sign |
| `/clock` at 10 Hz, timer jitter | `gazebo_params.yaml` not loaded | `ros2 topic hz /clock` | launch passes `params_file` (500 Hz) |
| Ctrl-C exits with code 1 | rclpy raises `ExternalShutdownException` | read the stack trace | catch the exception |
| Code changes have no effect | sources copied into `build/` | `diff src/... build/...` | rerun `colcon build` |

### 5.3 Pre-launch acceptance checklist

- [ ] **Model**: fixed ONNX SHA; normalization embedded; parity max diff < 1e-5; dynamic batch passes
- [ ] **Environment**: versions confirmed; `contact_max_correcting_vel ≥ 100`; `/clock` 500 Hz; all plugins loaded
- [ ] **Interface**: every one of the 40 dims has a source and default; action chain verified open-loop; gimbal moves and
      `obs[38:40]` agrees with the joints
- [ ] **Perception**: LiDAR 10 Hz, camera 15 Hz, ground truth 40 Hz, joint states 100 Hz, `/red/ctrl/*` 100 Hz; detection channel
      order / bearing error meet thresholds
- [ ] **Runtime**: sensor gating + watchdog; `/reset_world` with gimbal stow → delay → reset → re-seed; clean exit
- [ ] **Episode & statistics**: rule matches training (OBB-SAT); single-factor controls pass; multi-batch, multi-episode results
      on par with the MuJoCo gold standard
- [ ] **Documentation**: real run data, commands, screenshots and failure cases (including the timeout analysis) fully recorded

---

## 6. Lessons learned

1. **"Weird policy behaviour" is nine times out of ten a contract/observation problem, not a broken model.** First falsify with
   the simplest invariants: does the topic exist, is the rate right, does open-loop motion point the right way, are some
   observation dims all zero?
2. **A control experiment beats reading code.** "Same initial pose in MuJoCo: `track` 10/10, `fixed` 10/10 contact" nailed the
   missing gimbal in one shot, far faster than guessing inside Gazebo.
3. **Test the simulator's undocumented behaviour empirically.** `contact_max_correcting_vel` claims to be a contact correction
   speed but acts as an angular velocity cap; `/reset_world` claims to reset the world but ignores hinge joints. Write small
   probes, measure, and document.
4. **Treat auxiliary observations from training as first-class inputs.** Gimbal dims 38/39, camera valid/age and the last applied
   command are all part of the policy input; missing any one puts it out of distribution.
5. **Online diagnostics are worth their weight in gold.** An external probe recording `status + observation40 + joint_state +
   rates + outcome` answers at once: is communication OK, which observation is wrong, is the output taking effect, and why did
   the episode end?
6. **Test in layers.** Pure-Python `core.py` unit checks (seconds), asset static checks (milliseconds), multi-episode on-machine
   runs (minutes); change one layer, run its checks, and run all three at the end.
7. **Document and keep reproduce commands at every step.** Both environment root causes and all on-machine fixes are traceable
   in README sections 0.6–0.8 and the 236 asset checks.

---

## 7. File index

| Path | Content |
|---|---|
| `gazebo_ros2/onnx/` | `actor40.onnx`, `export_onnx.py`, `verify_onnx.py`, `parity_report.json`, `observation_spec_40d.json` |
| `gazebo_ros2/gazebo_classic/build_gazebo_assets.py` | generates the Gazebo Classic SDF 1.6 scene/models from MJCF (ODE parameters + gimbal joints) |
| `gazebo_ros2/ros2_ws/src/microros_ppo_gz/` | `core.py` (ROS-free core), `policy_node.py`, `launch/pursuit.launch.py`, `config/*.yaml`, `models/`, `worlds/` |
| `gazebo_ros2/ros2_ws/src/microros_ppo_gz_plugins/` | C++ joint velocity plugin `libmicroros_ppo_gz_joint_velocity.so` |
| `gazebo_ros2/tests/test_core.py` | 69 core-logic unit checks (actions, drive, sectors, detector, gimbal, camera chain, monitor) |
| `gazebo_ros2/tests/test_classic_assets.py` | 236 static consistency checks on Classic assets/node/config |
| `gazebo_ros2/docs/images/` | live screenshots and telemetry plots (overhead sequence, onboard vision, gimbal telemetry, Gazebo GUI) |
| `gazebo_ros2/docs/tools/` | screenshot capture tools (`run_shot.sh`, `shot_probe.py`, `make_shot_world.py`, `xwd2png.py`) |
| `gazebo_ros2/README.md` | complete deployment manual (0.1–0.8 includes all measured data and on-machine fix records) |
| `hardware_v11/configs/sensor_timing.yaml` | training-side sensor timing / noise / gimbal / fusion parameters |
| `hardware_v11/vision.py`, `fusion.py`, `control.py` | training-side vision detector, camera + LiDAR fusion, gimbal tracking controller |
| `algorithm_v19/env.py` | progressive curriculum STAGES 0–7 and `ProgressivePPOEnv` |
| `checkpoints/step_000794624/` | policy, VecNormalize, metadata, rollout audit |
| `results/ROOT_CAUSE_DIAGNOSIS.md`, `PPO_AB_COMPARISON.md` | L6 baseline 128-episode diagnosis and A/B experiments |

> Image credits: everything was captured live inside an Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic 11.10.2 VM with Xwayland
> software rendering: an overhead camera (a temporarily added `libgazebo_ros_camera` in the world) at 1024×1024 @ 15 Hz, the
> onboard camera `/red/image` at 320×206 @ 15 Hz, and the Gazebo GUI window via `xwd`. The capture script recorded
> `/micro_ros_ppo/status` and `observation40` alongside for annotation. To reproduce the capture, run
> `bash docs/tools/run_shot.sh` inside the VM (scripts in `docs/tools/`).
