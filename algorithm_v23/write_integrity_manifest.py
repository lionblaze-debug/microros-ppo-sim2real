"""Generate a reproducibility and immutable-source hash manifest for v2.3."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import mujoco
import numpy
import stable_baselines3
import torch

from algorithm_v23.train_adaptive_collision import ROOT, OUT, SOURCE, HARDWARE_LOCK, EXPECTED_HARDWARE_SHA


OFFICIAL_ROOT = Path(r"D:\MicroROS Robot")
OFFICIAL_SOURCE = OFFICIAL_ROOT / "18.程序源码汇总" / "microROS_Robot-SRC"
OFFICIAL_ZIP = OFFICIAL_SOURCE / "ROS_Source_Code" / "yahboomcar_ws" / "带有wifi图传模块的功能包" / "yahboomcar_ws.zip"


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_bytes(data): return hashlib.sha256(data).hexdigest()


def main():
    actual_lock = sha_file(HARDWARE_LOCK)
    if actual_lock != EXPECTED_HARDWARE_SHA:
        raise RuntimeError(f"hardware lock changed: {actual_lock}")
    tracked = [
        "algorithm_v22/env.py", "algorithm_v22/train_sacurr.py",
        "algorithm_v22/deployment/observation_adapter.py",
        "algorithm_v21/branch_train.py", "algorithm_v20/env.py", "algorithm_v19/env.py",
        "algorithm_v19/evaluate.py", "envs/pursuit_env.py", "deployment/observation_adapter.py",
        "deployment/action_adapter.py", "sensors/lidar.py", "hardware_v11/model.py",
        "hardware_v11/environment.py", "hardware_v11/fusion.py", "hardware_v11/radar.py",
        "hardware_v11/control.py", "hardware_v11/clock.py", "hardware_v11/vision.py",
        "hardware_v11/configs/sensor_timing.yaml", "hardware_v11/configs/observation_spec.json",
        "configs/environment_config.yaml"]
    dependency_hashes = {name: sha_file(ROOT/name) for name in tracked}
    new_code = {}
    for path in sorted((ROOT/"algorithm_v23").rglob("*.py")):
        if "__pycache__" not in path.parts:
            new_code[path.relative_to(ROOT).as_posix()] = sha_file(path)
    new_configs = {}
    for path in sorted((ROOT/"algorithm_v23").rglob("*.json")):
        if "outputs" not in path.parts and "__pycache__" not in path.parts:
            new_configs[path.relative_to(ROOT).as_posix()] = sha_file(path)
    official = dict(root=str(OFFICIAL_ROOT), downloaded=False, sources={})
    topic = OFFICIAL_SOURCE / "Factory-Firmware" / "ROS节点话题信息.md"
    if topic.exists(): official["sources"][str(topic)] = sha_file(topic)
    official["sources"][str(OFFICIAL_ZIP)] = sha_file(OFFICIAL_ZIP)
    with zipfile.ZipFile(OFFICIAL_ZIP) as archive:
        members = [
            "yahboomcar_ws/src/yahboom_esp32ai_car/yahboom_esp32ai_car/mono_Tracker.py",
            "yahboomcar_ws/src/yahboom_esp32ai_car/yahboom_esp32ai_car/colorHSV.text",
            "yahboomcar_ws/src/yahboom_esp32_camera/yahboom_esp32_camera/sub_img.py",
        ]
        for member in members:
            try: official["sources"][f"{OFFICIAL_ZIP}!/{member}"] = sha_bytes(archive.read(member))
            except KeyError: official["sources"][f"{OFFICIAL_ZIP}!/{member}"] = "not_found_in_local_archive"
    checkpoints = {}
    for variant in ("A_original", "B_adaptive_collision"):
        history = OUT/variant/"seed_2330001"/"training_history.json"
        if not history.is_file(): continue
        rows = json.loads(history.read_text(encoding="utf-8"))
        if not rows: continue
        last_step = max(int(row["global_step"]) for row in rows)
        checkpoint = OUT/variant/"seed_2330001"/"checkpoints"/f"step_{last_step:08d}"
        checkpoints[variant] = dict(path=str(checkpoint), global_step=last_step,
            files={name: sha_file(checkpoint/name) for name in ("model.zip", "vecnormalize.pkl", "optimizer_state.pkl", "rng_state.pkl")
                   if (checkpoint/name).is_file()}, completed_blocks=len(rows))
    packet = dict(version="algorithm_v23", generated_at_local=__import__("datetime").datetime.now().astimezone().isoformat(),
        project_root=str(ROOT), output_root=str(OUT), hardware_lock_path=str(HARDWARE_LOCK),
        hardware_lock_sha256=actual_lock, source_checkpoint=str(SOURCE),
        source_checkpoint_sha256={name: sha_file(SOURCE/name) for name in
            ("model.zip", "vecnormalize.pkl", "optimizer_state.pkl", "rng_state.pkl")},
        runtime_versions=dict(python=__import__("sys").version.split()[0], stable_baselines3=stable_baselines3.__version__,
            torch=torch.__version__, numpy=numpy.__version__, mujoco=mujoco.__version__),
        official_local_sources=official, dependent_code_sha256=dependency_hashes,
        algorithm_v23_code_sha256=new_code, algorithm_v23_config_sha256=new_configs,
        latest_training_checkpoints=checkpoints,
        training_command="E:\\Anaconda\\envs\\rl_gpu\\python.exe -m algorithm_v23.train_adaptive_collision --pair --steps 65536 --seed 2330001",
        final_holdout_used=False, physical_robot_connected=False, motion_published=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"INTEGRITY_MANIFEST.json").write_text(json.dumps(packet, indent=2, ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"hardware_lock_sha256":actual_lock,"new_code_files":len(new_code),
        "dependent_files":len(dependency_hashes),"official_zip_sha256":official["sources"][str(OFFICIAL_ZIP)],
        "checkpoint_records":checkpoints},indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()

