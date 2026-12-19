# MicroROS-PPO Simulation Demo Package

For Windows x64. Requires 64-bit Python 3.11 and a GPU driver with OpenGL support. Internet access is needed for the first installation. The model runs on CPU only — no CUDA and no physical robot required.

1. Extract the whole ZIP into a single folder.
2. Double-click `01-install.cmd` to install the dependencies. If `py` is not found, install the official Python 3.11 with the Python Launcher enabled.
3. Double-click `02-demo.cmd` for the 3-D simulation: the red car uses PPO, the blue car is static, the arena contains three box obstacles, and the window shows the LiDAR and camera fields of view.
4. Double-click `03-camera-demo.cmd` for the 3-D simulation plus a separate onboard camera window. A green box marks the blue target detected by OpenCV; the box may disappear when the target is occluded or leaves the field of view.
5. Close the MuJoCo window to finish. The demo loops with random resets by default. For slow motion, run `02-demo.cmd --speed 0.5` from the command line.

The package contains the MuJoCo scene, robot geometry, camera and LiDAR code, training source code, the full PPO recovery checkpoint, VecNormalize statistics and the hardware configuration lock. Training history archives and the final held-out set are not bundled. The `deployment/` directory is for interface reference only.

The default model is step_000794624. The historical L6 static-target baseline over 128 episodes is 100 captures, 14 collisions and 14 timeouts. The formal L6 threshold requires at least 103 captures and at most 25 collisions. This package is intended for simulation demonstration and research reproduction; physical-robot motion still requires separate validation.

See the `results/` folder for experiment comparisons and diagnostics. Absolute paths in the original research notes are kept only to preserve provenance. The bundled model is located at `checkpoints/step_000794624`.
