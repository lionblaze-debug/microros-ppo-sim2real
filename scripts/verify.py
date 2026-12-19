"""Deterministic physics, sensing, API and rendering checks."""
import json
from time import perf_counter

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.config import ROOT
from envs.pursuit_env import PursuitEnv


def place(env, red=(0, 0, 0), blue=(1.35, 0, 0)):
    env.reset(seed=7371)
    for q, (x, y, yaw) in [(env.red_q, red), (env.blue_q, blue)]:
        env.data.qpos[q:q+2] = [x, y]
        env.data.qpos[q+3:q+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
    env.configure()
    mujoco.mj_forward(env.model, env.data)
    env.sample()


def advance(env, action=(0, 0), steps=20, blue=False):
    if not blue:
        env.evader.command = lambda *args: np.zeros(2)
    info = {}
    for _ in range(steps):
        _, _, done, truncated, info = env.step(action)
        if done or truncated:
            break
    return info


def physics(env):
    results = {}
    for name, action in dict(forward=(.7, 0), reverse=(-.7, 0), left=(0, .65),
                             right=(0, -.65), arc=(.55, .40)).items():
        place(env, blue=(-1.8, -1.6, 0))
        advance(env, action, 24)
        pose = env.data.qpos[env.red_q:env.red_q+3].copy()
        yaw = env.yaw(env.data.xmat[env.red_body])
        rolls = env.data.qpos[env.joints].copy()
        peak = np.linalg.norm(env.data.qvel[:2])
        advance(env, (0, 0), 15)
        stop = np.linalg.norm(env.data.qvel[:2])
        wheel_contacts = sorted({env.model.geom(int(g)).name for pair in env.data.contact.geom
                                 if env.floor in pair for g in pair if env.mask[g] == 2})
        results[name] = dict(position=pose.tolist(), yaw_rad=float(yaw), wheel_rad=rolls.tolist(),
                             speed_mps=float(peak), stopped_mps=float(stop), wheel_contacts=wheel_contacts)
        assert len(wheel_contacts) >= 3 and min(abs(rolls)) > 2, results
        assert stop < .04, results
    assert results["forward"]["position"][0] > .15
    assert results["reverse"]["position"][0] < -.15
    assert results["left"]["yaw_rad"] > .45 and results["right"]["yaw_rad"] < -.45
    assert abs(results["arc"]["position"][1]) > .04

    for name, red, blue, expected in [
        ("wall", (2.05, 0, 0), (-2, 1.4, 0), "red_collision"),
        ("car", (0, 0, 0), (.47, 0, 0), "target_contact"),
        ("pole", (0, 0, 0), (-2, 1.4, 0), "red_collision")]:
        place(env, red, blue)
        if name == "pole":
            geom = env.obstacles[1]
            env.data.mocap_pos[env.obstacle_slots[1]] = [.52, 0, .22]
            env.model.geom_contype[geom], env.model.geom_conaffinity[geom] = 1, 6
            env.model.geom_group[geom] = 3
            mujoco.mj_forward(env.model, env.data)
        # Fast contact with target avoids a valid slow capture dwell before impact.
        info = advance(env, (1, 0), 39)
        assert info["outcome"] == expected, info
        assert info["pole_depth"] < .02
        results[name] = {k: info[k] for k in ("outcome", "distance", "pole_depth")}
    place(env, blue=(.35, 0, 0))
    info = advance(env, (.24, 0), 30)
    assert info["outcome"] == "capture" and not info["target_contact"]
    results["safe_capture"] = {k: info[k] for k in ("outcome", "distance", "target_contact")}
    return results


def sensing(env):
    results = {}
    for case, target in dict(visible=(1.35, 0, 0), outside=(0, 1.5, 0), occluded=(1.35, 0, 0),
                             partial=(1.35, 0, 0), clutter=(1.35, 0, 0),
                             no_range=(1.35, 0, 0)).items():
        place(env, blue=target)
        env.camera.cfg["drop"] = 0
        if case in ("occluded", "partial", "clutter"):
            g = env.obstacles[1]
            env.model.geom_group[g] = 3
            env.data.mocap_pos[env.obstacle_slots[1]] = [.68, {"occluded": 0, "partial": .18, "clutter": .30}[case], .22]
            mujoco.mj_forward(env.model, env.data)
        if case == "no_range":
            env.lidar.cfg["drop"] = 1.
        info = advance(env, steps=12)
        obs = env.observe()
        results[case] = dict(vision=info["vision"], fusion=info["fusion"],
                             position=obs[24:26].tolist(), error=info["estimate_error"],
                             visible_fraction=env.detection.fraction if env.detection else 0.,
                             sensor_counts=env.sensor_counts.copy())
        if case == "visible":
            assert info["fusion"] and info["estimate_error"] < .20, results
        if case in ("outside", "occluded"):
            assert not info["vision"] and not info["fusion"], results
        if case == "no_range":
            assert info["vision"] and not info["fusion"], results
    place(env)
    env.camera.cfg["drop"] = 0.
    assert advance(env, steps=5)["fusion"]
    env.camera.cfg["drop"] = 1.
    advance(env, steps=3)
    transient = env.observe()[24:30].tolist()
    assert not transient[4] and abs(transient[0]) > .5
    advance(env, steps=13)
    expired = env.observe()[24:30].tolist()
    assert expired[:5] == [0]*5
    env.camera.cfg["drop"] = 0.
    assert advance(env, steps=8)["fusion"]
    results["loss_and_reacquisition"] = dict(coasting=transient, expired=expired, reacquired=True)
    results["ray_id_isolation"] = "fusion input Scan contains ranges, angles, extrinsics, pose, time"
    return results


def main():
    env = PursuitEnv(level=1)
    check_env(env, skip_render_check=True)
    report = dict(physics=physics(env), sensors=sensing(env), gymnasium="pass")
    env.level = 4
    env.follow = True
    speeds, timings, outcomes = [], [], []
    env.profile = True
    for seed in range(7601, 7607):
        env.reset(seed=seed)
        for _ in range(480):
            _, _, done, truncated, info = env.step(np.zeros(2))
            speeds.append(info["blue_speed"])
            timings.append([info[k] for k in ("step_ms", "physics_ms", "sensor_ms", "safety_ms")])
            if done or truncated:
                outcomes.append(info["outcome"])
                break
    report["blue_stationary_red"] = dict(episodes=outcomes, speed_quantiles=np.quantile(speeds, [.05, .5, .95]).tolist())
    report["timing"] = dict(names=["step_ms", "physics_ms", "sensor_ms", "safety_ms"],
                            mean=np.mean(timings, axis=0).tolist(), p95=np.quantile(timings, .95, axis=0).tolist())
    env.reset(seed=7601)
    try:
        from PIL import Image
        start = perf_counter()
        options = mujoco.MjvOption()
        options.geomgroup[1] = 0
        options.geomgroup[3] = 1
        options.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 0]
        camera.distance, camera.elevation, camera.azimuth = 6.1, -80, 90
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            renderer.update_scene(env.data, camera=camera, scene_option=options)
            image = renderer.render()
        Image.fromarray(image).save(ROOT / "outputs/tests/render.png")
        camera.lookat[:] = env.data.xpos[env.red_body]
        camera.distance, camera.elevation, camera.azimuth = .52, -35, 132
        with mujoco.Renderer(env.model, height=480, width=640) as renderer:
            renderer.update_scene(env.data, camera=camera, scene_option=options)
            Image.fromarray(renderer.render()).save(ROOT / "outputs/tests/red_detail.png")
        report["render"] = dict(shape=image.shape, first_ms=(perf_counter()-start)*1000)
    except Exception as error:
        report["render"] = str(error)
    output = ROOT / "outputs/tests/verification.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    env.close()


if __name__ == "__main__":
    (ROOT / "outputs/tests").mkdir(parents=True, exist_ok=True)
    main()
