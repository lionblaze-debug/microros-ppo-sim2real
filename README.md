<div align="center">

# MicroROS-PPO · Visual Pursuit → ONNX → ROS 2 Humble + Gazebo Classic

**A pure-PPO visual pursuit policy — 40-D camera + 2-axis gimbal + 360° LiDAR fusion — trained in MuJoCo, exported to ONNX, and validated closed-loop in ROS 2 Humble + Gazebo Classic 11.10.2.**

[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Classic_11.10.2-F5822A)](https://classic.gazebosim.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.3.7-ef6c00)](https://mujoco.org/)
[![PPO](https://img.shields.io/badge/PPO-stable--baselines3_2.7.1-2563eb)](https://stable-baselines3.readthedocs.io/)
[![ONNX](https://img.shields.io/badge/Inference-ONNX_1.19-005CED?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Sim2Real](https://img.shields.io/badge/closed--loop-15%2F16_capture-16a34a)](#closed-loop-results)
[![Tests](https://img.shields.io/badge/tests-305_checks_passed-brightgreen)](#tests--reproducibility)
[![CI](https://github.com/lionblaze-debug/microros-ppo-sim2real/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lionblaze-debug/microros-ppo-sim2real/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Project page](https://img.shields.io/badge/project_page-live-34d399)](https://lionblaze-debug.github.io/microros-ppo-sim2real/)
[![GitHub stars](https://img.shields.io/github/stars/lionblaze-debug/microros-ppo-sim2real?style=social)](https://github.com/lionblaze-debug/microros-ppo-sim2real/stargazers)

<img src="gazebo_ros2/docs/images/overview_sequence.png" width="100%" alt="Closed-loop Gazebo pursuit: four moments of one episode"/>

<sub>One real closed-loop episode in Gazebo Classic 11 (overhead camera, 1024×1024 @ 15 Hz, captured live inside an Ubuntu 22.04 VM): 1.44 m → 0.88 m → 0.45 m → 0.31 m. The policy brakes inside the 0.20–0.34 m capture band and holds for 0.30 s → <code>capture</code>.</sub>

</div>

---

## What this is

A red four-wheel skid-steer **MicroROS** robot hunts a blue target car in a **4.86 × 4.86 m** walled arena with **3 square obstacles** (0.46 × 0.46 × 0.44 m). The red car is driven by a **pure PPO policy** (no rules, no teacher, no CNN):

- **Policy**: MLP `40 → 128 → 128 → 2` (Tanh), 20 Hz control, trained with Stable-Baselines3 PPO 2.7.1 + curriculum learning in MuJoCo 3.3.7, checkpoint `checkpoints/step_000794624` (794,624 steps).
- **Eyes**: a 320×206, 15 Hz camera on a **2-axis tracking gimbal** (pan ±90°, tilt −60°…+30°). A fast blue-marker detector feeds a 50 Hz visual-servo gimbal controller, so the camera actively keeps the target centered.
- **Range**: the camera gives target identity, bearing and scale; a **450-ray 360° LiDAR at 10 Hz** contributes deskewed point clusters. Fusion produces the target position/velocity; 24 LiDAR sectors drive obstacle avoidance.
- **Deployment**: the actor is exported to **ONNX with VecNormalize baked into the graph** (89,738 bytes, opset 17). A ROS 2 Humble node rebuilds the 40-D observation from Gazebo Classic topics, runs ONNX Runtime at 20 Hz and commands four wheel joints through a C++ Gazebo joint-velocity plugin — 15/16 episodes end in `capture` with 0 collisions.

> **Scope note**: this is a complete MuJoCo → ROS 2 / Gazebo Classic transfer ("sim-to-sim") with a reusable Sim2Real checklist. The Gazebo Stage-1 deployment still reads the target **range** from ground truth; swapping in LiDAR-cluster range (Stage 2) and running on physical hardware are the remaining steps. See [Limitations & honesty](#limitations--honesty).

---

## Closed-loop results

Two independent batches of 8 consecutive `auto_reset` episodes in Gazebo Classic 11.10.2, same build and initial pose:

| Run | `capture` | `target_contact` | `timeout` | Capture distance (m) | Capture time (s) |
|---|---|---|---|---|---|
| Batch 1 — 8 episodes | **8** | 0 | 0 | 0.235 / 0.260 / 0.283 / 0.297 / 0.300 / 0.305 / 0.308 / 0.313 | 3.75–4.15 (one 14.05) |
| Batch 2 — 8 episodes | **7** | 0 | 1 (hovered at 0.25–0.28 m after min 0.249 m) | 0.225 / 0.266 / 0.287 / 0.296 / 0.296 / 0.304 / 0.307 | 3.75–4.70 |
| A/B control: `gimbal_mode:=fixed` | 0 | 1 (0.186 m, 3.45 s) | 0 | — | — |

Reference baselines:

| Setting | Result |
|---|---|
| MuJoCo training env, L6 static target, 128-episode evaluation | 100 `capture` / 14 collisions / 14 `timeout` |
| MuJoCo, same initial pose as Gazebo, gimbal `track` (training config) | 10/10 `capture`, 0.25–0.30 m, ~3.7–4.0 s |
| Same pose, gimbal `fixed` (old Gazebo baseline) | 10/10 `target_contact` at 0.19–0.20 m |

Measured topic rates on the deployment VM: `/red/image` 14–15 Hz, `/red/scan` 10 Hz, `/red/ground_truth` 40 Hz, `/red/joint_state` 95–100 Hz (wheels + pan/tilt), `/red/ctrl/{pan,tilt}` 95 Hz, `/clock` 500 Hz, node status/observation 16–19 Hz, **0 watchdog events**.

<div align="center">
  <img src="gazebo_ros2/docs/images/onboard_vision.png" width="49%" alt="Onboard camera detection sequence"/>
  <img src="gazebo_ros2/docs/images/gimbal_trace.png" width="49%" alt="Closed-loop telemetry and gimbal tracking"/>
  <br/>
  <sub>Left: onboard 320×206 camera — only the blue marker is detected; at 0.31 m the target leaves the frame and fusion/history finishes the hold.
  Right: telemetry of one real episode — distance enters the capture band, <code>hold</code> reaches 0.30 s, gimbal estimate follows the pan/tilt joints.</sub>
</div>

---

## How the visual reinforcement learning works

```mermaid
flowchart LR
    subgraph TRAIN["Training · MuJoCo 3.3.7 + hardware_v11 (20 Hz)"]
        ENV["HardwareEnv<br/>2 ms physics substeps"] --> SENS["Sensor emulation<br/>camera 15 Hz · gimbal 50 Hz<br/>rotating LiDAR 10 Hz · IMU/encoders"]
        SENS --> OBS["40-D raw observation"]
        OBS --> ACT["PPO actor<br/>40 → 128 → 128 → 2"]
        ACT --> DRV["DriveModel<br/>joint saturation · 1-tick delay · motor lag"]
        DRV --> ENV
    end
    subgraph EXP["Export"]
        ONNX["actor40.onnx<br/>normalization baked in"]
    end
    subgraph DEPLOY["Deployment · ROS 2 Humble + Gazebo Classic 11"]
        TOP["/red/scan · /red/image<br/>/red/ground_truth · /red/joint_state"] --> CORE["core.py<br/>sectors · detector · gimbal · tracker · 40-D"]
        CORE --> ORT["ONNX Runtime"]
        ORT --> CTRL["DriveModel + gimbal ramp<br/>20 Hz control / 50 Hz servo / 100 Hz motors"]
        CTRL -->|"/red/ctrl/{zq,zh,yq,yh,pan,tilt}"| GZ["Gazebo physics<br/>4 wheels + pan/tilt gimbal"]
        GZ --> TOP
    end
    ACT -.-> ONNX -.-> ORT
```

The policy never sees pixels. It learns from a **40-D sensor-fusion vector** built in `hardware_v11` — a sensor-level hardware-in-the-loop environment that emulates latency, jitter, noise, dropped frames, per-point LiDAR timestamps and gimbal dynamics:

| Obs idx | Meaning | Obs idx | Meaning |
|---|---|---|---|
| `0–23` | 24 × 15° LiDAR sector minimum distances (m, empty = 12) | `30, 31` | Measured twist `[v, ω]` (m/s, rad/s) |
| `24, 25` | Fused target `dx, dy` in base frame (m) | `32, 33` | Last applied command `[v, ω]` |
| `26, 27` | Target relative velocity `dvx, dvy` (m/s) | `34, 35` | `sin/cos` camera target bearing (base frame) |
| `28, 29` | Target `visible` flag, fused target `age` (≤ 0.55 s) | `36, 37` | Camera `valid` flag, camera `age` (≤ 0.22 s) |
| | | `38, 39` | Gimbal estimate `[pan, tilt]` (rad) |

**Vision pipeline (training side):**

1. **Detect** — project/render only the blue marker (0.09 × 0.10 × 0.07 m); output normalized bbox-center error `h = (W/2 − cx)/f`, `v = (H/2 − cy)/f`, with `f = H / (2·tan(VFOV/2))`, VFOV = 55° (HFOV = 77.96°).
2. **Gimbal servo (`Gimbal`, 50 Hz)** — PD on pixel error (kp = 45°/px, kd = 0.4, 35 ms delay), deadband 0.6°, backlash 0.8°, first-order lag τ = 0.090/0.105 s, speed limit 125°/s, limits pan ±90°, tilt −60°…+30°, and a ±53° / 3 s search scan after 0.35 s without detection. The estimated angles become `obs[38:40]`.
3. **Camera geometry (`CameraChain` + pose history)** — transform the detection ray with the gimbal angle **at capture time** and interpolated odometry pose, re-express the bearing in the current base frame. Camera stale after 0.22 s clears `obs[36:37]`.
4. **Fusion (`Fusion.update`, 50 Hz)** — depth is **not** taken from the camera alone: the camera contributes bearing and an apparent-size depth prior `scale_depth = 0.070 / bbox_height`; deskewed LiDAR points are clustered (0.012–0.29 m wide, depth within 0.38×–2× the prior, bearing consistent with the camera). The best cluster yields target position and velocity. If nothing matches, the track coasts for up to 0.55 s (`visible = 0`, growing `age`).
5. **Actions** — `a ∈ [−1, 1]²` → `v = 0.48·a0` m/s, `ω = 3.0·a1` rad/s → joint-wise saturation at 0.576 m/s → 1-tick delay → motor model (accel 65 / brake 95 rad/s², τ = 0.065 s) → wheel joint velocities `(zq, zh, yq, yh)`; the right side rotates about −y, so forward motion is negative there.

**Reward and curriculum**: distance progress `+5.0·Δd`, capture `+18`, red collision `−12`, target contact `−14`, out-of-bounds `−12`, time `−0.012/step`, action-rate smoothing `−0.025`. Progressive curriculum `STAGES 0–7` (0 → 6 obstacles, static → moving target, near/visible → far/occluded); each stage is gated by 12 fixed evaluation seeds and two consecutive passes. `step_000794624` is the L6 static-target specialization (`stage = 6`).

**PPO**: `n_steps 512`, `batch_size 128`, `n_epochs 8`, `lr 3e-4`, `γ/λ 0.99/0.95`, `clip_range 0.2`, `ent_coef 0.006`, `vf_coef 0.5`, reference-KL 0.2, 4 parallel `SubprocVecEnv` workers, paired `VecNormalize(norm_obs, norm_reward, clip_obs=10)`.

**Export** (`gazebo_ros2/onnx/`): `Linear(40,128)-Tanh-Linear(128,128)-Tanh-Linear(128,2)` + clipped normalization → `actor40.onnx` (opset 17, IR 8, 12 nodes). Verified against PyTorch on 512 random raw observations: **max abs error 5.96e-7**, mean 5.07e-8; dynamic batches 1/2/7/64 pass; CPU inference ≈ 0.02 ms per sample.

---

## How the Sim2Real deployment works

`gazebo_ros2/` reproduces the L6 scene and the full policy interface in **ROS 2 Humble + Gazebo Classic 11.10.2**. Assets are generated from the MJCF/URDF sources by `gazebo_classic/build_gazebo_assets.py` (SDF 1.6) and locked by 236 static checks. The node splits into a ROS-free `core.py` (69 unit tests) and a thin `policy_node.py`:

| Contract item | Training (`hardware_v11` / `algorithm_v19`) | Deployment (`gazebo_ros2`) |
|---|---|---|
| Policy interface | 40-D → 2-D, MLP 128×2 Tanh | same ONNX, normalization inside graph (**5.96e-7**) |
| Action chain | 0.48 / 3.0 scaling, joint saturation 0.576, 1-tick delay | identical `core.DriveModel` (2 ms substeps) |
| Wheels | right axis −y, forward is negative | same SDF joint axes; open-loop `dθ/s = ±s`, `dyaw ≈ 0` |
| Scene | 4.86 m arena, 0.36 m walls, 3 obstacles, initial pose | script-generated SDF 1.6, **236 asset checks** |
| LiDAR | 450 rays @ 10 Hz, deskew, 24 sectors, empty = 12 | Classic ray sensor → `core.sectors_from_ranges` |
| Camera | 320×206, VFOV 55° (HFOV 77.96°), 15 Hz | OGRE `rgb8` → flipped to BGR → HSV marker detector |
| Gimbal | `Gimbal("track")`: kp/kd/delay/deadband/backlash/lag/scan | line-by-line port `core.GimbalModel` (**max diff 0.0**) |
| Gimbal geometry | `CameraChain` (pan/tilt/optics) | `core.CameraChain` (**max diff 0.0 / 4.4e-16**) |
| Timing | camera 15 Hz, gimbal 50 Hz, control 20 Hz, motors 100 Hz | same timers; `/clock` **500 Hz** via `gazebo_params.yaml` |
| Episode rule | distance band, hold, closing speed, contact geometry | `EpisodeMonitor` with exact OBB-SAT box contact |
| Reset | `env.reset()` | stow gimbal → delayed `/reset_world` → re-seed gimbal from joint states |

**Five real-world pitfalls that looked like "the model is broken" — none of them was the model:**

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | Spins in place at high speed | Gazebo 11 / ODE treats `<contact_max_correcting_vel>10.0</contact_max_correcting_vel>` as a **rigid-body angular velocity cap**; saturated wheel speeds > 10 rad/s get clipped asymmetrically | world + generator set `100.0`; asserted in tests |
| 2 | Spins in place "searching", target block all zeros | missing `GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11` in SSH sessions → OGRE fails → CameraSensor is never created → no `/red/image` | launch injects the path; `camera_alive()` gates inference; camera in watchdog |
| 3 | Stops at ~0.17 m touching the target, 24 s timeout | training used a **2-axis tracking gimbal** (`obs[38:40]` moves); the Gazebo model had a fixed camera with `obs[38:40] ≡ 0` | physical gimbal (SDF `pan`/`tilt` joints + joint-velocity plugin + `GimbalModel` + `CameraChain`) |
| 4 | Gimbal tilt never follows | both `blue_shell` and `blue_marker` were blue in the render, HSV merged them into one low blob (vertical error ≈ 0) | shell **visual** material changed to neutral grey (keeps collision); only the marker falls inside the HSV band |
| 5 | Later episodes get worse and worse | `/reset_world` does not reset hinge joints; idle gimbal velocity reference reset to 0 kicks the first tick at −2.18 rad/s | stow gimbal to training spawn pose, delayed reset, re-seed from measured joint angles, idle reference = measured angle |

The full story — including the MuJoCo A/B experiments that isolated each issue, the implementation details, and the 9-stage standard process — is in **[SIM2REAL_PLAYBOOK.md](gazebo_ros2/SIM2REAL_PLAYBOOK.md)**. The step-by-step deployment manual is **[gazebo_ros2/README.md](gazebo_ros2/README.md)**.

---

## Repository layout

```text
.
├── gazebo_ros2/                    # ROS 2 Humble + Gazebo Classic 11 deployment package
│   ├── README.md                   # full deployment manual (ONNX → environment → run → troubleshooting)
│   ├── SIM2REAL_PLAYBOOK.md        # visual RL training + Sim2Real contract, pitfalls, 9-stage process
│   ├── onnx/                       # actor40.onnx, export/verify scripts, parity vectors, specs
│   ├── gazebo_classic/             # MJCF/URDF → SDF 1.6 generator + layout.json
│   ├── ros2_ws/src/microros_ppo_gz/          # ament_python: core.py, policy_node.py, launch, config, worlds, models
│   ├── ros2_ws/src/microros_ppo_gz_plugins/  # ament_cmake: libmicroros_ppo_gz_joint_velocity.so
│   ├── tests/                      # 69 core unit tests + 236 asset/config checks (no ROS needed)
│   └── docs/                       # screenshots and capture tools
├── checkpoints/step_000794624/     # PPO model, VecNormalize, metadata, rollout audit
├── hardware_v11/                   # sensor-level HIL environment: camera, gimbal, LiDAR, fusion, configs
├── algorithm_v19/                  # progressive curriculum environment + training/eval entry points
├── algorithm_v12 … v23/            # development snapshots kept for provenance
├── envs/, sensors/, deployment/    # base PursuitEnv, sensor models, action/observation adapters
├── assets/                         # MJCF scenes, official MicroROS URDF/meshes
├── results/                        # PPO A/B comparison, root-cause diagnosis
├── scripts/                        # training / evaluation / visualization entry points
├── 01-install.cmd / 02-demo.cmd / 03-camera-demo.cmd   # Windows MuJoCo demo launchers
└── DEMO_README.md                  # how to run the Windows demo package
```

---

## Quick start

### 1. Closed loop in Gazebo Classic (Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic 11.10.2)

```bash
# Dependencies (ROS 2 Humble already installed, see docs.ros.org)
sudo apt install -y ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros ros-humble-gazebo-plugins \
                    ros-humble-image-transport ros-humble-cv-bridge ros-humble-rqt-image-view \
                    python3-numpy python3-opencv python3-pip python3-colcon-common-extensions
python3 -m pip install --user onnxruntime

cp -r gazebo_ros2 ~/microros_ppo_gz
source /opt/ros/humble/setup.bash
cd ~/microros_ppo_gz/ros2_ws
colcon build --symlink-install
source install/setup.bash

# 8 consecutive episodes with automatic reset; gimbal tracking enabled (default)
ros2 launch microros_ppo_gz pursuit.launch.py auto_reset:=true max_episodes:=8

# Headless (no gzclient): camera rendering still needs a display or Xvfb/Xwayland
#   xvfb-run -a -s "-screen 0 1280x1024x24" env LIBGL_ALWAYS_SOFTWARE=1 ros2 launch ... headless:=true
#   or on a GNOME desktop session: DISPLAY=:0 LIBGL_ALWAYS_SOFTWARE=1 ros2 launch ... headless:=true

# A/B control: old fixed-camera baseline (reproduces target_contact)
ros2 launch microros_ppo_gz pursuit.launch.py max_episodes:=1 gimbal_mode:=fixed
```

Expected log line at the end of an episode:

```text
EPISODE RESULT {"episode": 1, "outcome": "capture", "elapsed_s": 3.85, "min_distance_m": 0.283, "hold_s": 0.30, ...}
```

### 2. Tests and ONNX parity (no ROS 2 / Gazebo required)

```bash
pip install numpy pyyaml opencv-python-headless onnx onnxruntime
python3 gazebo_ros2/tests/test_core.py             # 69 checks: actions, drive, sectors, detector, gimbal, camera chain, monitor
python3 gazebo_ros2/tests/test_classic_assets.py   # 236 checks: SDF, joints, plugins, launch, config, node source
python3 gazebo_ros2/onnx/verify_onnx.py --model gazebo_ros2/onnx/actor40.onnx \
        --vectors gazebo_ros2/onnx/parity_vectors.npz --report /tmp/parity.json
```

### 3. Windows MuJoCo demo

Double-click `01-install.cmd`, then `02-demo.cmd` (3-D pursuit) or `03-camera-demo.cmd` (onboard camera window with detection box). Details in [DEMO_README.md](DEMO_README.md).

---

## Limitations & honesty

- **Stage-1 privileged range**: in Gazebo the target **range** used to fuse the camera bearing comes from `/red/ground_truth` (known map + static target). Identity, bearing and visibility come from the real camera pipeline. Replacing `range_m` with a LiDAR point-cluster depth (`hardware_v11/fusion.py` logic, Stage 2) is the next step for a fully non-privileged deployment.
- **Validated in Gazebo Classic, not yet on physical hardware**: sensor latencies, gimbal dynamics and motor lag are modeled from `hardware_v11/configs/sensor_timing.yaml`; the physical robot still needs its own commissioning.
- **1/16 episodes timed out**: the policy hovered inside the band with insufficient closing rate (`> 0.035 m/s` required). This matches the edge-of-distribution behaviour seen in MuJoCo.
- **ODE vs MuJoCo**: contact and drivetrain dynamics are not bit-identical between the two simulators; the episode monitor is a geometric approximation, so do not expect one-to-one episode labels.
- `hardware_v11/vendor/` (a 127 MB Windows OpenCV bundle) is not committed; install `opencv-python` via pip if you run the Rendered Vision mode.

---

## Tests & reproducibility

- `gazebo_ros2/tests/test_core.py` — **69 checks** (ROS-free core: action mapping, `DriveModel`, 24-sector projection, HSV detector, `GimbalModel`, `CameraChain`, `EpisodeMonitor` / OBB-SAT contact, capture pose reconstruction).
- `gazebo_ros2/tests/test_classic_assets.py` — **236 checks** (SDF 1.6 version/links/joints/sensors/plugins/remappings, ODE contact parameters, world pose, launch resource path, `policy_node` gating, YAML vs `layout.json`).
- `gazebo_ros2/onnx/verify_onnx.py` — ONNX Runtime vs PyTorch reference, 512 vectors, tolerance 1e-5.
- Every number quoted above comes from fixed seeds, 12-seed stage gates or full 128-episode evaluations; raw logs and audit files are under `checkpoints/`, `results/` and `gazebo_ros2/docs/`.

---

## Documentation

| Document | What is inside |
|---|---|
| [gazebo_ros2/SIM2REAL_PLAYBOOK.md](gazebo_ros2/SIM2REAL_PLAYBOOK.md) | **Start here.** Visual RL training pipeline, sensor emulation, 40-D contract, five real pitfalls, 9-stage standard process, troubleshooting table, acceptance checklist, lessons learned |
| [gazebo_ros2/README.md](gazebo_ros2/README.md) | Full deployment manual: ONNX export, Linux setup, asset generation, open-loop tests, closed-loop run, 40-D mapping, troubleshooting |
| [gazebo_ros2/onnx/observation_spec_40d.json](gazebo_ros2/onnx/observation_spec_40d.json) | Machine-readable 40-D observation spec + [action spec](gazebo_ros2/onnx/action_spec_2d.json) + [normalization](gazebo_ros2/onnx/normalization.json) |
| [results/ROOT_CAUSE_DIAGNOSIS.md](results/ROOT_CAUSE_DIAGNOSIS.md) · [results/PPO_AB_COMPARISON.md](results/PPO_AB_COMPARISON.md) | L6 128-episode baseline diagnosis and A/B experiments |
| [hardware_v11/configs/sensor_timing.yaml](hardware_v11/configs/sensor_timing.yaml) | Sensor rates, latencies, noise, gimbal and fusion parameters |
| [deployment/ROS2_INTERFACE_SPEC.md](deployment/ROS2_INTERFACE_SPEC.md) | ROS 2 interface specification |
| [DEMO_README.md](DEMO_README.md) | Windows MuJoCo demo package instructions |

---

## License

[MIT](LICENSE) © 2026 lionblaze-debug

<div align="center">

**If this project helps your research or deployment, a ⭐ star and a share are appreciated — it helps more robotics folks find the Sim2Real checklist.**

</div>
