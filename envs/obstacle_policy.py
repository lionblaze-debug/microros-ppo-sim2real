"""Locked algorithm_v27 square-obstacle policy and runtime geometry checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/obstacle_shape_v27.json"
SCENE_PATH = ROOT / "assets/mujoco/scene.xml"
CONFIG_BYTES = CONFIG_PATH.read_bytes()
CONFIG = json.loads(CONFIG_BYTES)
OBSTACLE_SHAPE_POLICY_SHA256 = hashlib.sha256(CONFIG_BYTES).hexdigest()
SCENE_SHA256 = hashlib.sha256(SCENE_PATH.read_bytes()).hexdigest()
HALF_EXTENTS = np.asarray(CONFIG["mujoco_half_extents_m"], dtype=float)


def validate_obstacle_model(model, obstacle_ids) -> dict:
    ids = list(map(int, obstacle_ids))
    expected_count = 6
    if len(ids) != expected_count:
        raise RuntimeError(f"expected {expected_count} named obstacle geoms, got {len(ids)}")
    for geom in ids:
        if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            raise RuntimeError(f"obstacle geom {geom} is not a square-based box")
        if not np.allclose(model.geom_size[geom], HALF_EXTENTS, rtol=0., atol=1e-9):
            raise RuntimeError(f"obstacle geom {geom} size differs from the locked v2.7 policy")
        if float(model.geom_rgba[geom, 3]) <= 0.0:
            raise RuntimeError(f"obstacle geom {geom} is not visible in the rendered scene")
    return {"shape_policy": CONFIG["policy"],
            "obstacle_shape_policy_sha256": OBSTACLE_SHAPE_POLICY_SHA256,
            "scene_xml_sha256": SCENE_SHA256,
            "all_six_geoms_are_identical_square_prisms": True,
            "base_side_m": float(2 * HALF_EXTENTS[0]),
            "height_m": float(2 * HALF_EXTENTS[2]),
            "visual_collision_same_geom": True}


def validate_active_placements(model, data, obstacle_ids, obstacle_slots) -> dict:
    active = [i for i, geom in enumerate(obstacle_ids) if int(model.geom_contype[int(geom)]) != 0]
    centers = []
    for i in active:
        geom = int(obstacle_ids[i])
        pos = np.asarray(data.mocap_pos[int(obstacle_slots[i])], dtype=float)
        if abs(float(pos[2] - HALF_EXTENTS[2])) > 1e-8:
            raise RuntimeError(f"active obstacle {i} is not seated on the floor")
        centers.append(pos[:2])
    for a in range(len(centers)):
        for b in range(a + 1, len(centers)):
            if np.max(np.abs(centers[a] - centers[b])) < 2 * HALF_EXTENTS[0] - 1e-8:
                raise RuntimeError(f"active square obstacles {a} and {b} overlap")
    return {"active_obstacle_count": len(active),
            "active_obstacles_floor_seated": True,
            "active_obstacles_nonoverlapping": True}
