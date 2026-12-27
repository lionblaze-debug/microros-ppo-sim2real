#!/usr/bin/env python3
"""Compose a Stage-2 closed-loop highlight video from video_probe recordings.

    python compose_video.py --runs diag_img2 [diag_xxx ...] --out stage2_closed_loop.mp4

All overlays are drawn from the recorded telemetry (sim-time keyed); the two camera
views are the real Gazebo sensors (overhead + onboard). Requires opencv + PIL.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, "pylibs")):
    sys.path.insert(0, os.path.join(HERE, "pylibs"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

W, H = 1600, 900
FPS = 30
STATIC = False  # True when composing a static-target run (--target static)

# palette
BG0, BG1 = (9, 17, 30), (15, 28, 48)
PANEL = (16, 29, 48)
PANEL_HI = (22, 38, 62)
BORDER = (38, 58, 88)
TEXT = (231, 238, 247)
MUTED = (143, 163, 191)
CYAN = (56, 189, 248)
TEAL = (45, 212, 191)
LIME = (163, 230, 53)
AMBER = (245, 158, 11)
GREEN = (34, 197, 94)
RED = (239, 68, 68)
PINK = (244, 114, 182)

# overhead camera geometry (make_video_world.py: 640x640, height 6.4 m, hfov 0.95 rad)
OH_PX_PER_M = 320.0 / (6.4 * math.tan(0.95 / 2.0))   # ~97.0 px / m
OH_CX, OH_CY = 320.0, 320.0
OH_PANEL = (44, 132, 640, 640)                       # x, y, w, h

# tactical map zoom: arena (4.86 m) + small margin fills the 640 px panel
TAC_PX_PER_M = 640.0 / (2.0 * (2.43 + 0.27))         # ~118.5 px / m
TAC_CX, TAC_CY = 320.0, 316.0

FONT_DIR = r"C:/Windows/Fonts"


def font(name: str, size: int):
    path = os.path.join(FONT_DIR, name)
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


F_TITLE = font("segoeuib.ttf", 30)
F_SUB = font("segoeui.ttf", 15)
F_H1 = font("segoeuib.ttf", 22)
F_H2 = font("seguisb.ttf", 15)
F_LABEL = font("segoeuib.ttf", 11)
F_VALUE = font("segoeuib.ttf", 26)
F_VALUE_S = font("seguisb.ttf", 17)
F_BODY = font("segoeui.ttf", 14)
F_SMALL = font("segoeui.ttf", 12)
F_TINY = font("seguisb.ttf", 11)
F_MONO = font("consolab.ttf", 14)
F_BIG = font("segoeuib.ttf", 64)


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def rot(yaw: float, x: float, y: float):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def world_to_oh(x: float, y: float, scale: float | None = None, center: float | None = None):
    k = OH_PX_PER_M if scale is None else scale
    c = OH_CX if center is None else center
    return c - k * y, c - k * x


def lerp(a, b, u):
    return a + (b - a) * u


def bg_canvas():
    top = np.array(BG0, dtype=np.float32)
    bot = np.array(BG1, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    arr = (top[None, None, :] * (1 - ramp) + bot[None, None, :] * ramp).astype(np.uint8)
    arr = np.repeat(arr, W, axis=1)
    return Image.fromarray(arr, "RGB")


def rounded(draw, box, radius=14, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(draw, xy, s: str, fnt, fill=TEXT, anchor="la"):
    draw.text(xy, s, font=fnt, fill=fill, anchor=anchor)


# --------------------------------------------------------------------------- data
class Run:
    def __init__(self, directory: str, label: str | None = None):
        self.dir = directory
        self.label = label or os.path.basename(directory.rstrip("/\\"))
        self.rows = []
        self.frames = {"overhead": [], "onboard": []}
        with open(os.path.join(directory, "telemetry.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") is not None:
                    self.rows.append(rec)
        if not self.rows:
            raise RuntimeError(f"no status rows in {directory}")
        frames_path = os.path.join(directory, "frames.jsonl")
        if os.path.isfile(frames_path):
            with open(frames_path, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    self.frames[rec["kind"]].append((float(rec["stamp"]), os.path.join(directory, rec["file"])))
            for kind in self.frames:
                self.frames[kind].sort(key=lambda item: item[0])
        outcome_path = os.path.join(directory, "outcome.json")
        self.outcome = {}
        if os.path.isfile(outcome_path):
            try:
                self.outcome = json.loads(open(outcome_path, encoding="utf-8").read())
            except Exception:
                self.outcome = {}
        self.t0 = float(self.rows[0]["t"])
        self.t_last = float(self.rows[-1]["t"])
        end = self.outcome.get("sim_time")
        self.t_end = float(end) if end is not None and float(end) > self.t0 else self.t_last + 0.4
        self._img_cache = {}

        # series
        self.t = np.array([float(r["t"]) for r in self.rows])
        self.red = np.array([(r.get("red") or [np.nan] * 3) for r in self.rows], dtype=float)
        self.blue = np.array([(r.get("blue") or [np.nan] * 3) for r in self.rows], dtype=float)
        diag = [r["status"].get("obs_diag", {}) for r in self.rows]
        self.dx = np.array([float(d.get("target_dx", 0.0)) for d in diag])
        self.dy = np.array([float(d.get("target_dy", 0.0)) for d in diag])
        self.fvis = np.array([float(d.get("fusion_valid", 0.0)) for d in diag])
        self.fage = np.array([float(d.get("fusion_age", 0.0)) for d in diag])
        self.cvis = np.array([float(d.get("camera_valid", 0.0)) for d in diag])
        self.cage = np.array([float(d.get("camera_age", 0.0)) for d in diag])
        self.pan = np.array([float(d.get("gimbal_pan", 0.0)) for d in diag])
        self.tilt = np.array([float(d.get("gimbal_tilt", 0.0)) for d in diag])
        self.reason = [str(d.get("fusion_reason", "")) for d in diag]
        tv = [d.get("target_velocity") or [0.0, 0.0] for d in diag]
        self.tvx = np.array([float(v[0]) for v in tv])
        self.tvy = np.array([float(v[1]) for v in tv])
        self.hold = np.array([float(r["status"].get("hold_s") or 0.0) for r in self.rows])
        self.v = np.array([float(d.get("measured_v", 0.0)) for d in diag])
        self.omega = np.array([float(d.get("measured_omega", 0.0)) for d in diag])
        self.truth = np.hypot(self.blue[:, 0] - self.red[:, 0], self.blue[:, 1] - self.red[:, 1])
        self.est = np.hypot(self.dx, self.dy)
        self.est_world = np.zeros((len(self.rows), 2))
        for i in range(len(self.rows)):
            if self.red[i, 0] == self.red[i, 0]:
                ox, oy = rot(self.red[i, 2], self.dx[i], self.dy[i])
                self.est_world[i] = (self.red[i, 0] + ox, self.red[i, 1] + oy)
        self.lock_t = next((float(self.t[i]) for i in range(len(self.t)) if self.fvis[i] > 0.5), None)
        self.inband_t = next((float(self.t[i]) for i in range(len(self.t)) if 0.20 <= self.truth[i] <= 0.34), None)
        self.hold_t = next((float(self.t[i]) for i in range(len(self.t)) if self.hold[i] > 0.0), None)
        self.matched_frac = float(np.mean([1.0 if r == "matched" else 0.0 for r in self.reason])) if self.reason else 0.0
        self.matched_arr = np.array([1.0 if r == "matched" else 0.0 for r in self.reason], dtype=float)
        self.stats_window = None  # set by main() to the shown clip window
        valid = self.fvis > 0.5
        self.err = np.abs(self.est - self.truth)
        self.mean_err = float(np.mean(self.err[valid])) if valid.any() else 0.0
        # freeze-frame time for the post-episode tail: if the fusion lost the target and
        # cleared right at the timeout (est -> 0), hold the last clean tracked state instead
        good = [float(self.t[j]) for j in range(len(self.t)) if valid[j] and self.est[j] > 0.05]
        self.last_good_t = good[-1] if good else self.t_end
        if self.est[-1] > 0.02 or (self.t_end - self.last_good_t) > 1.0:
            self.freeze_t = self.t_end
        else:
            # prefer the latest tracked state whose displayed onboard frame still shows the marker
            shown = [tj for tj in good if self.t_end - tj <= 1.2 and self.has_detection(tj, clean=True)]
            self.freeze_t = shown[-1] if shown else self.last_good_t

    def has_detection(self, t: float, clean: bool = False) -> bool:
        fr = self.nearest_frame("onboard", t)
        img = self.load_image(fr[1]) if fr else None
        if img is None:
            return False
        box = detect_box(img)
        if box is None:
            return False
        if not clean:
            return True
        x, y, w, h = [int(v) for v in box]
        ih, iw = img.shape[:2]
        return w >= 24 and x > 4 and y > 4 and x + w < iw - 6 and y + h < ih - 6

    def nearest_index(self, t: float) -> int:
        return int(np.searchsorted(self.t, t).clip(0, len(self.t) - 1)) if False else int(np.argmin(np.abs(self.t - t)))

    def nearest_frame(self, kind: str, t: float):
        frames = self.frames.get(kind) or []
        if not frames:
            return None
        stamps = np.array([f[0] for f in frames])
        idx = int(np.argmin(np.abs(stamps - t)))
        return frames[idx]

    def load_image(self, path: str):
        if path not in self._img_cache:
            img = cv2.imread(path)
            if img is None:
                return None
            self._img_cache[path] = img
            if len(self._img_cache) > 40:
                self._img_cache.pop(next(iter(self._img_cache)))
        return self._img_cache[path]


# --------------------------------------------------------------------------- detection box for overlay
HSV_LO = np.array([90, 75, 40], np.uint8)
HSV_HI = np.array([137, 255, 255], np.uint8)


def detect_box(bgr: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LO, HSV_HI)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 4.0:
        return None
    return cv2.boundingRect(contour)


# --------------------------------------------------------------------------- tactical top-down map (drawn from telemetry)
ARENA_HALF = 2.43
OBSTACLES = [(-1.18, -1.12), (-0.49, 0.0), (1.15, -1.08)]


def robot_polygon(x, y, yaw, half_len, half_wid, scale: float | None = None, center: float | None = None):
    pts = []
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        corner = (sx * half_len, sy * half_wid)
        ox, oy = rot(yaw, corner[0], corner[1])
        pts.append(world_to_oh(x + ox, y + oy, scale, center))
    return pts


def draw_tactical_map(run: Run, i: int, t: float):
    K, C = TAC_PX_PER_M, TAC_CY
    img = Image.new("RGB", (640, 640), (10, 21, 37))
    dr = ImageDraw.Draw(img, "RGBA")
    # arena floor
    x0, y0 = world_to_oh(-ARENA_HALF, -ARENA_HALF, K, C)
    x1, y1 = world_to_oh(ARENA_HALF, ARENA_HALF, K, C)
    floor = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    dr.rectangle(floor, fill=(16, 32, 54, 255))
    for g in range(-2, 3):
        gx, _ = world_to_oh(g, 0, K, C)
        _, gy = world_to_oh(0, g, K, C)
        dr.line([gx, floor[1], gx, floor[3]], fill=(255, 255, 255, 14), width=1)
        dr.line([floor[0], gy, floor[2], gy], fill=(255, 255, 255, 14), width=1)
    # walls
    dr.rectangle(floor, outline=(71, 90, 120, 255), width=6)
    # obstacles
    for ox, oy in OBSTACLES:
        bx, by = world_to_oh(ox, oy, K, C)
        half = 0.23 * K
        dr.rounded_rectangle([bx - half, by - half, bx + half, by + half], radius=5,
                             fill=(124, 86, 58, 255), outline=(190, 140, 95, 255), width=2)
    # trails
    trail_idx = [j for j in range(len(run.t)) if t - 6.0 <= run.t[j] <= t]
    for arr, color in ((run.blue, AMBER), (run.red, CYAN)):
        pts = [world_to_oh(arr[j, 0], arr[j, 1], K, C) for j in trail_idx if arr[j, 0] == arr[j, 0]]
        for k in range(1, len(pts)):
            a = int(40 + 190 * (k / max(1, len(pts) - 1)))
            dr.line([pts[k - 1], pts[k]], fill=color + (a,), width=3)
    # capture band + hold arc
    if run.blue[i, 0] == run.blue[i, 0]:
        bx, by = world_to_oh(run.blue[i, 0], run.blue[i, 1], K, C)
        r_band = 0.34 * K
        dr.ellipse([bx - r_band, by - r_band, bx + r_band, by + r_band], outline=AMBER + (190,), width=2)
        dr.ellipse([bx - 0.20 * K, by - 0.20 * K, bx + 0.20 * K, by + 0.20 * K],
                   outline=AMBER + (70,), width=1)
        hold = float(run.hold[i])
        if hold > 0:
            r_hold = r_band + 10
            dr.arc([bx - r_hold, by - r_hold, bx + r_hold, by + r_hold], -90, -90 + 360 * min(1.0, hold / 0.30),
                   fill=GREEN + (255,), width=6)
    # blue target (rotated box 0.174 x 0.112) + marker (0.09 x 0.10)
    if run.blue[i, 0] == run.blue[i, 0]:
        bx0, by0, byaw = run.blue[i]
        dr.polygon(robot_polygon(bx0, by0, byaw, 0.087, 0.056, K, C), fill=(37, 99, 235, 255), outline=AMBER + (255,))
        dr.polygon(robot_polygon(bx0, by0, byaw, 0.045, 0.050, K, C), fill=(96, 165, 250, 255))
    # red robot (0.165 x 0.133) + heading line
    if run.red[i, 0] == run.red[i, 0]:
        rx0, ry0, ryaw = run.red[i]
        dr.polygon(robot_polygon(rx0, ry0, ryaw, 0.0825, 0.0665, K, C), fill=CYAN + (255,), outline=(240, 250, 255, 255))
        cx, cy = world_to_oh(rx0, ry0, K, C)
        hx, hy = rot(ryaw, 1.0, 0.0)
        ex, ey = world_to_oh(rx0 + 0.19 * hx, ry0 + 0.19 * hy, K, C)
        dr.line([cx, cy, ex, ey], fill=(240, 250, 255, 255), width=3)
    # fused estimate marker
    fvalid = run.fvis[i] > 0.5
    age = float(run.fage[i])
    if run.est_world[i, 0] == run.est_world[i, 0] and (fvalid or age < 0.55):
        ex, ey = world_to_oh(run.est_world[i, 0], run.est_world[i, 1], K, C)
        col = LIME if fvalid else AMBER
        dr.ellipse([ex - 11, ey - 11, ex + 11, ey + 11], outline=col + (240,), width=2)
        dr.line([ex - 17, ey, ex - 5, ey], fill=col + (240,), width=2)
        dr.line([ex + 5, ey, ex + 17, ey], fill=col + (240,), width=2)
        dr.line([ex, ey - 17, ex, ey - 5], fill=col + (240,), width=2)
        dr.line([ex, ey + 5, ex, ey + 17], fill=col + (240,), width=2)
    return img


# --------------------------------------------------------------------------- drawing: episode frame
def draw_episode(run: Run, t: float, clip_no: int, clip_total: int, clip_title: str, win=None, show_outcome: bool = True, tactical: bool = False, banner=None):
    win = win or (run.t0, run.t_end)
    canvas = bg_canvas()
    draw = ImageDraw.Draw(canvas, "RGBA")
    i = run.nearest_index(t)
    st = run.rows[i]["status"]
    diag = st.get("obs_diag", {})
    truth = float(run.truth[i])
    est_r = float(run.est[i])
    fvalid = run.fvis[i] > 0.5
    hold = float(run.hold[i])
    age = float(run.fage[i])

    # ---------------- header
    draw.rectangle([0, 0, W, 84], fill=(10, 20, 35, 255))
    draw.rectangle([0, 84, W, 85], fill=(30, 48, 76, 255))
    draw.rectangle([44, 24, 50, 62], fill=CYAN + (255,))
    text(draw, (64, 18), "Visual PPO Pursuit  ·  Stage-2 Closed Loop in Gazebo Classic 11", F_TITLE, TEXT)
    text(draw, (66, 55), "40-D obs: 2-axis gimbal camera bearing + 360° LiDAR point-cluster range  ·  camera position/bbox from the onboard 320×206 image  ·  no ground-truth target range",
         F_SUB, MUTED)
    # badges right
    bx = W - 44
    badge = f"CLIP {clip_no}/{clip_total}  ·  {clip_title}"
    tw = draw.textlength(badge, font=F_TINY)
    rounded(draw, [bx - tw - 28, 20, bx, 46], 13, fill=(34, 211, 238, 26), outline=CYAN + (160,), width=1)
    text(draw, (bx - 14, 33), badge, F_TINY, CYAN, anchor="rm")
    bx -= tw + 40
    badge2 = f"t = {t:5.2f} s"
    tw2 = draw.textlength(badge2, font=F_MONO)
    rounded(draw, [bx - tw2 - 28, 20, bx, 46], 13, fill=(255, 255, 255, 12), outline=BORDER + (255,), width=1)
    text(draw, (bx - 14, 33), badge2, F_MONO, TEXT, anchor="rm")
    bx -= tw2 + 52
    badge3 = "TARGET: STATIC" if STATIC else "TARGET: MOVING"
    b3col = CYAN if STATIC else AMBER
    tw3 = draw.textlength(badge3, font=F_TINY)
    rounded(draw, [bx - tw3 - 28, 20, bx, 46], 13, fill=b3col + (30,), outline=b3col + (200,), width=1)
    text(draw, (bx - 14, 33), badge3, F_TINY, b3col, anchor="rm")

    # ---------------- overhead panel (real Gazebo camera)
    ox, oy, ow, oh = OH_PANEL
    rounded(draw, [ox - 10, oy - 32, ox + ow + 10, oy + oh + 10], 14, fill=PANEL + (255,), outline=BORDER + (255,), width=1)
    if tactical:
        text(draw, (ox, oy - 12), "TOP-DOWN VIEW · reconstructed at 30 fps from telemetry", F_H2, TEXT, anchor="lm")
        text(draw, (ox + ow, oy - 12), "Gazebo truth poses 40 Hz · obs 20 Hz", F_SMALL, MUTED, anchor="rm")
        canvas.paste(draw_tactical_map(run, i, t), (ox, oy))
        draw = ImageDraw.Draw(canvas, "RGBA")
        ly = oy + oh - 20
        lx = ox + 8
        for label, col in (("red robot + trail", CYAN), ("blue target + trail" if STATIC else "moving blue target + trail", AMBER), ("fused target estimate", LIME), ("capture band", AMBER)):
            draw.ellipse([lx, ly - 5, lx + 10, ly + 5], outline=col + (255,), width=2)
            text(draw, (lx + 15, ly), label, F_SMALL, TEXT, anchor="lm")
            lx += int(draw.textlength(label, font=F_SMALL)) + 26
    else:
        text(draw, (ox, oy - 12), "OVERHEAD CAMERA · live from Gazebo", F_H2, TEXT, anchor="lm")
        text(draw, (ox + ow, oy - 12), "640×640 · 6 Hz", F_SMALL, MUTED, anchor="rm")
        fr = run.nearest_frame("overhead", t)
        oh_img = run.load_image(fr[1]) if fr else None
        layer = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
        ldraw = ImageDraw.Draw(layer, "RGBA")
        trail_idx = [j for j in range(len(run.t)) if t - 5.0 <= run.t[j] <= t]
        for arr, color in ((run.blue, AMBER), (run.red, CYAN)):
            pts = []
            for j in trail_idx:
                if arr[j, 0] == arr[j, 0]:
                    px, py = world_to_oh(arr[j, 0], arr[j, 1])
                    pts.append((px, py))
            if len(pts) >= 2:
                for k in range(1, len(pts)):
                    ldraw.line([pts[k - 1], pts[k]], fill=color + (150,), width=2)
        if run.blue[i, 0] == run.blue[i, 0]:
            bx0, by0 = world_to_oh(run.blue[i, 0], run.blue[i, 1])
            r_band = 0.34 * OH_PX_PER_M
            ldraw.ellipse([bx0 - r_band, by0 - r_band, bx0 + r_band, by0 + r_band], outline=AMBER + (150,), width=2)
            if hold > 0:
                r_hold = r_band + 9
                ldraw.arc([bx0 - r_hold, by0 - r_hold, bx0 + r_hold, by0 + r_hold], -90, -90 + 360 * min(1.0, hold / 0.30),
                          fill=GREEN + (255,), width=5)
        if run.est_world[i, 0] == run.est_world[i, 0] and (fvalid or age < 0.55):
            ex, ey = world_to_oh(run.est_world[i, 0], run.est_world[i, 1])
            col = LIME if fvalid else AMBER
            ldraw.ellipse([ex - 11, ey - 11, ex + 11, ey + 11], outline=col + (235,), width=2)
            ldraw.line([ex - 16, ey, ex - 5, ey], fill=col + (235,), width=2)
            ldraw.line([ex + 5, ey, ex + 16, ey], fill=col + (235,), width=2)
            ldraw.line([ex, ey - 16, ex, ey - 5], fill=col + (235,), width=2)
            ldraw.line([ex, ey + 5, ex, ey + 16], fill=col + (235,), width=2)
        if run.red[i, 0] == run.red[i, 0]:
            rx, ry = world_to_oh(run.red[i, 0], run.red[i, 1])
            hx, hy = math.cos(run.red[i, 2]), math.sin(run.red[i, 2])
            dx_px, dy_px = -hy, -hx
            ldraw.line([rx, ry, rx + dx_px * 26, ry + dy_px * 26], fill=CYAN + (255,), width=3)
            ldraw.ellipse([rx - 4, ry - 4, rx + 4, ry + 4], fill=CYAN + (255,))
        if oh_img is not None:
            canvas.paste(Image.fromarray(cv2.cvtColor(oh_img, cv2.COLOR_BGR2RGB)), (ox, oy))
        canvas.paste(layer, (ox, oy), layer)
        draw = ImageDraw.Draw(canvas, "RGBA")
        ly = oy + oh - 22
        lx = ox + 10
        for label, col in (("red robot + trail", CYAN), ("blue target + trail" if STATIC else "moving blue target + trail", AMBER), ("fused target estimate", LIME), ("capture band 0.20–0.34 m", AMBER)):
            draw.ellipse([lx, ly - 5, lx + 10, ly + 5], outline=col + (255,), width=2)
            text(draw, (lx + 16, ly), label, F_SMALL, TEXT, anchor="lm")
            lx += int(draw.textlength(label, font=F_SMALL)) + 40

    # ---------------- onboard camera panel
    nx, ny, nw, nh = 724, 132, 640, 412
    rounded(draw, [nx - 10, ny - 32, nx + nw + 10, ny + nh + 10], 14, fill=PANEL + (255,), outline=BORDER + (255,), width=1)
    text(draw, (nx, ny - 12), "ONBOARD CAMERA · 320×206 @ 15 Hz · HSV blue-marker detector", F_H2, TEXT, anchor="lm")
    text(draw, (nx + nw, ny - 12), "detection box from live frame", F_SMALL, MUTED, anchor="rm")
    fr_o = run.nearest_frame("onboard", t)
    ob = run.load_image(fr_o[1]) if fr_o else None
    if ob is not None:
        big = cv2.resize(ob, (nw, nh), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)), (nx, ny))
        box = detect_box(ob)
        if box is not None:
            x, y, w, h = [int(v) for v in box]
            sx, sy = nw / ob.shape[1], nh / ob.shape[0]
            x0, y0, x1, y1 = nx + x * sx, ny + y * sy, nx + (x + w) * sx, ny + (y + h) * sy
            pad = 6
            draw.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], outline=GREEN + (255,), width=3)
            draw.line([(x0 + x1) / 2 - 8, (y0 + y1) / 2, (x0 + x1) / 2 + 8, (y0 + y1) / 2], fill=GREEN + (255,), width=2)
            draw.line([(x0 + x1) / 2, (y0 + y1) / 2 - 8, (x0 + x1) / 2, (y0 + y1) / 2 + 8], fill=GREEN + (255,), width=2)
            if fr_o is not None:
                rounded(draw, [nx + 12, ny + 12, nx + 250, ny + 36], 6, fill=(8, 16, 28, 190), outline=GREEN + (180,), width=1)
                text(draw, (nx + 22, ny + 24), f"blue marker  bbox {w}×{h} px", F_TINY, GREEN, anchor="lm")
        else:
            rounded(draw, [nx + 12, ny + 12, nx + 170, ny + 36], 6, fill=(8, 16, 28, 190), outline=MUTED + (160,), width=1)
            text(draw, (nx + 22, ny + 24), "no detection", F_TINY, MUTED, anchor="lm")
        # crosshair
        cx, cy = nx + nw // 2, ny + nh // 2
        draw.line([cx - 18, cy, cx + 18, cy], fill=(255, 255, 255, 80), width=1)
        draw.line([cx, cy - 18, cx, cy + 18], fill=(255, 255, 255, 80), width=1)

    # ---------------- status card (right of onboard)
    sx0, sy0, sw_, sh_ = 1384, 132, 172, 412
    rounded(draw, [sx0, sy0, sx0 + sw_, sy0 + sh_], 14, fill=PANEL + (255,), outline=BORDER + (255,), width=1)
    blocks = [
        ("TRUTH RANGE", f"{truth:4.2f} m", CYAN, "Gazebo ground truth"),
        ("FUSED RANGE", f"{est_r:4.2f} m", LIME if fvalid else AMBER, f"Stage-2 estimate  |err| {abs(est_r - truth):.2f} m"),
        ("TARGET SPEED", f"{math.hypot(run.tvx[i], run.tvy[i]):4.2f} m/s", AMBER, "from cluster track"),
        ("ROBOT SPEED", f"{abs(run.v[i]):4.2f} m/s", TEXT, f"yaw rate {run.omega[i]:+.2f} rad/s"),
    ]
    by = sy0 + 12
    for k, (lab, val, col, sub) in enumerate(blocks):
        rounded(draw, [sx0 + 10, by, sx0 + sw_ - 10, by + 88], 10, fill=PANEL_HI + (255,), outline=BORDER + (120,), width=1)
        text(draw, (sx0 + 22, by + 15), lab, F_LABEL, MUTED, anchor="lm")
        text(draw, (sx0 + 22, by + 44), val, F_VALUE, col, anchor="lm")
        text(draw, (sx0 + 22, by + 70), sub, F_TINY, MUTED, anchor="lm")
        by += 98

    # ---------------- range chart
    cx0, cy0, cw, ch = 724, 566, 462, 240
    rounded(draw, [cx0, cy0, cx0 + cw, cy0 + ch], 14, fill=PANEL + (255,), outline=BORDER + (255,), width=1)
    text(draw, (cx0 + 16, cy0 + 20), "Range to target · truth vs Stage-2 fusion", F_H2, TEXT, anchor="lm")
    gx0, gy0, gx1, gy1 = cx0 + 46, cy0 + 66, cx0 + cw - 16, cy0 + ch - 34
    ymax = max(1.6, float(np.nanmax(run.truth[np.isfinite(run.truth)])) * 1.08)
    t_span = max(1e-6, win[1] - win[0])

    def px(tv):
        return gx0 + (tv - win[0]) / t_span * (gx1 - gx0)

    def py(rv):
        return gy1 - min(1.0, rv / ymax) * (gy1 - gy0)

    # band 0.20-0.34
    draw.rectangle([gx0, py(0.34), gx1, py(0.20)], fill=GREEN + (38,))
    draw.line([gx0, py(0.34), gx1, py(0.34)], fill=GREEN + (120,), width=1)
    text(draw, (gx1 - 4, py(0.34) - 6), "capture band 0.20–0.34 m", F_TINY, GREEN + (220,), anchor="rb")
    # grid
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = gy1 - frac * (gy1 - gy0)
        draw.line([gx0, yy, gx1, yy], fill=(255, 255, 255, 18), width=1)
        text(draw, (gx0 - 6, yy), f"{ymax * frac:.1f}", F_TINY, MUTED, anchor="rm")
    for frac in (0.0, 0.5, 1.0):
        xx = gx0 + frac * (gx1 - gx0)
        draw.line([xx, gy0, xx, gy1], fill=(255, 255, 255, 14), width=1)
        text(draw, (xx, gy1 + 14), f"{win[0] + frac * t_span:.1f}s", F_TINY, MUTED, anchor="mm")
    vis_mask = (run.t <= t) & (run.t >= win[0])
    if vis_mask.sum() >= 2:
        pts_t = [(px(run.t[j]), py(max(0.0, min(ymax, run.truth[j])))) for j in np.flatnonzero(vis_mask) if run.truth[j] == run.truth[j]]
        if len(pts_t) >= 2:
            draw.line(pts_t, fill=CYAN + (255,), width=3)
        pts_e = []
        for j in np.flatnonzero(vis_mask):
            if run.est[j] > 0.01 or run.fage[j] < 0.55:
                pts_e.append((px(run.t[j]), py(max(0.0, min(ymax, run.est[j])))))
        if len(pts_e) >= 2:
            draw.line(pts_e, fill=LIME + (255,), width=3)
    # cursor
    xx = px(min(t, run.t_end))
    draw.line([xx, gy0, xx, gy1], fill=(255, 255, 255, 140), width=1)
    draw.ellipse([xx - 4, py(min(ymax, max(0, truth))) - 4, xx + 4, py(min(ymax, max(0, truth))) + 4], fill=CYAN + (255,))
    if est_r > 0.01 or fvalid:
        draw.ellipse([xx - 4, py(min(ymax, est_r)) - 4, xx + 4, py(min(ymax, est_r)) + 4], fill=LIME + (255,))
    # legend (own row under the title)
    lx = cx0 + 16
    for lab, col in (("target range · truth", CYAN), ("fused estimate (Stage-2)", LIME), ("capture band", GREEN)):
        draw.line([lx, cy0 + 44, lx + 18, cy0 + 44], fill=col + (255,), width=3)
        text(draw, (lx + 24, cy0 + 44), lab, F_TINY, MUTED, anchor="lm")
        lx += 24 + int(draw.textlength(lab, font=F_TINY)) + 18

    # ---------------- perception card
    rx0, ry0, rw, rh = 1200, 566, 356, 240
    rounded(draw, [rx0, ry0, rx0 + rw, ry0 + rh], 14, fill=PANEL + (255,), outline=BORDER + (255,), width=1)
    text(draw, (rx0 + 16, ry0 + 20), "Perception · Stage-2 fusion", F_H2, TEXT, anchor="lm")
    if fvalid:
        pill, pcol = "FUSION MATCHED", GREEN
    elif age < 0.55 and run.est_world[i, 0] == run.est_world[i, 0]:
        pill, pcol = "COASTING", AMBER
    else:
        pill, pcol = "NO TRACK", MUTED
    tw = draw.textlength(pill, font=F_H2)
    rounded(draw, [rx0 + 16, ry0 + 40, rx0 + 16 + tw + 26, ry0 + 68], 14, fill=pcol + (36,), outline=pcol + (200,), width=1)
    text(draw, (rx0 + 29, ry0 + 54), pill, F_H2, pcol, anchor="lm")
    text(draw, (rx0 + rw - 16, ry0 + 54), f"age {age:.2f} s", F_MONO, TEXT, anchor="rm")
    rows = [
        ("FUSION AGE", f"{age:.2f} s / 0.55 s cap"),
        ("CAMERA LINK", f"{'valid' if run.cvis[i] > 0.5 else 'stale'}  ·  age {run.cage[i]:.2f} s / 0.22 s"),
        ("GIMBAL EST.", f"pan {math.degrees(run.pan[i]):+.1f}°  tilt {math.degrees(run.tilt[i]):+.1f}°"),
        ("RANGE SOURCE", "LiDAR cluster × camera bearing"),
        ("ESTIMATE ERR", f"|fused − truth| = {abs(est_r - truth):.3f} m"),
    ]
    yy = ry0 + 88
    for lab, val in rows:
        text(draw, (rx0 + 16, yy), lab, F_LABEL, MUTED, anchor="lm")
        text(draw, (rx0 + 150, yy), val, F_BODY, TEXT, anchor="lm")
        yy += 29
    text(draw, (rx0 + 16, ry0 + rh - 18), "target range is NOT read from /red/ground_truth", F_TINY, CYAN, anchor="lm")

    # ---------------- bottom: timeline + caption
    ty = 842
    draw.line([44, ty, W - 44, ty], fill=(255, 255, 255, 40), width=8)
    prog = min(1.0, max(0.0, (t - win[0]) / t_span))
    draw.line([44, ty, 44 + prog * (W - 88), ty], fill=CYAN + (255,), width=8)
    for et, col, lab in ((run.lock_t, TEAL, "fusion lock"), (run.inband_t, AMBER, "in band"), (run.hold_t, GREEN, "hold"), (run.t_end if show_outcome else None, TEXT, "outcome")):
        if et is None or not (win[0] - 1e-6 <= et <= win[1] + 1e-6):
            continue
        ex = 44 + min(1.0, max(0.0, (et - win[0]) / t_span)) * (W - 88)
        draw.ellipse([ex - 7, ty - 7, ex + 7, ty + 7], fill=col + (255,), outline=(9, 17, 30, 255), width=2)
        text(draw, (ex, ty + 16), lab, F_TINY, col if t >= et else MUTED, anchor="mm")
    text(draw, (44, 888), "Stage-2: fused target position/velocity from camera bearing + bbox size + 360° LiDAR point clusters; "
                          + ("blue target is static at its spawn pose; the obstacle on the direct line is rounded by the learned avoidance. "
                             if STATIC else "blue target is driven kinematically by the waypoint evader ")
                          + "(no ground-truth range in the policy path).", F_SMALL, MUTED, anchor="lm")
    text(draw, (W - 44, 888), "github.com/lionblaze-debug/microros-ppo-sim2real", F_TINY, MUTED, anchor="rm")

    # ---------------- outcome banner (tail of the clip)
    tail = t - (run.t_end - 0.25)
    if show_outcome and (tail >= 0.0 if banner is None else banner):
        outcome = str(run.outcome.get("outcome", "")).upper()
        good = outcome == "CAPTURE"
        col = GREEN if good else (AMBER if outcome == "TIMEOUT" else RED)
        bw, bh = 660, 116
        bx1, by1 = (W - bw) // 2, 280
        rounded(draw, [bx1, by1, bx1 + bw, by1 + bh], 18, fill=(8, 16, 28, 236), outline=col + (255,), width=3)
        text(draw, (bx1 + 28, by1 + 24), "EPISODE OUTCOME", F_LABEL, MUTED, anchor="lm")
        text(draw, (bx1 + 28, by1 + 66), outcome, F_BIG, col, anchor="lm")
        detail = f"{run.outcome.get('final_distance_m', 0.0):.3f} m  ·  {run.outcome.get('elapsed_s', 0.0):.2f} s"
        text(draw, (bx1 + bw - 28, by1 + 42), detail, F_VALUE_S, TEXT, anchor="rm")
        sub = "band hold 0.30 s  ·  closing 0.035–0.25 m/s" if good else (
            "static target  ·  obstacle on the direct line" if STATIC else "target kept moving  ·  L6 actor is a static-target specialist")
        text(draw, (bx1 + bw - 28, by1 + 74), sub, F_SMALL, MUTED, anchor="rm")
    return canvas


# --------------------------------------------------------------------------- title / outro cards
def draw_title(t_local: float, total: float):
    canvas = bg_canvas()
    draw = ImageDraw.Draw(canvas, "RGBA")
    # decorative grid lines
    for x in range(0, W, 80):
        draw.line([x, 0, x, H], fill=(255, 255, 255, 6), width=1)
    for y in range(0, H, 80):
        draw.line([0, y, W, y], fill=(255, 255, 255, 6), width=1)
    draw.rectangle([0, 0, 14, H], fill=CYAN + (255,))
    text(draw, (100, 210), "VISUAL PPO PURSUIT  ·  SIM2SIM DEPLOYMENT", F_H2, CYAN)
    text(draw, (100, 250), "Stage-2 Closed Loop · Static Target" if STATIC else "Stage-2 Closed Loop", F_BIG, TEXT)
    text(draw, (100, 340), "Camera + LiDAR point-cluster fusion on ROS 2 Humble + Gazebo Classic 11.10.2", F_H1, MUTED)
    chips = [
        ("40-D observation", "2-axis gimbal camera bearing · 360° LiDAR sectors · fused target x/y/v · ages & validity flags"),
        ("Stage-2 range", "target depth comes from LiDAR clusters + apparent-size prior — not from /red/ground_truth"),
        ("Static target + obstacle" if STATIC else "Moving target",
         "blue target parked at its spawn; the direct line clips an obstacle corner — LiDAR sectors + learned avoidance steer around it"
         if STATIC else "blue target is driven kinematically by a waypoint evader (20 Hz); capture band 0.20–0.34 m, hold 0.30 s"),
        ("Verified identity", "actor40.onnx (opaque graph incl. VecNormalize): max |err| vs PyTorch 5.96e-7"),
    ]
    y = 430
    for head, body in chips:
        rounded(draw, [100, y, 112, y + 58], 4, fill=CYAN + (255,))
        text(draw, (132, y + 14), head, F_H1, TEXT, anchor="lm")
        text(draw, (132, y + 42), body, F_BODY, MUTED, anchor="lm")
        y += 88
    text(draw, (100, 858), "MuJoCo 3.3.7 → ONNX → ROS 2 Humble / Gazebo Classic 11  ·  live Gazebo sensors, telemetry recorded in sim time", F_SMALL, MUTED, anchor="lm")
    return canvas


def clip_stats(run: Run):
    """Fusion matched fraction + mean |est - truth| inside the shown clip window."""
    win = getattr(run, "stats_window", None)
    if win is None:
        return run.matched_frac, run.mean_err
    mask = (run.t >= win[0] - 1e-6) & (run.t <= win[1] + 1e-6)
    if not mask.any():
        return run.matched_frac, run.mean_err
    matched = float(np.mean(run.matched_arr[mask]))
    valid = mask & (run.fvis > 0.5)
    err = float(np.mean(run.err[valid])) if valid.any() else 0.0
    return matched, err


def draw_outro(t_local: float, runs):
    canvas = bg_canvas()
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([0, 0, 14, H], fill=GREEN + (255,))
    text(draw, (100, 150), "STAGE-2 CLOSED LOOP  ·  RESULTS", F_H2, GREEN)
    text(draw, (100, 186), "Non-privileged fusion, static target" if STATIC else "Non-privileged fusion, moving target", F_BIG, TEXT)
    y = 320
    for run in runs:
        oc = run.outcome.get("outcome", "?")
        good = oc == "capture"
        col = GREEN if good else AMBER
        rounded(draw, [100, y, W - 100, y + 118], 16, fill=PANEL + (255,), outline=BORDER + (255,), width=1)
        rounded(draw, [120, y + 22, 136, y + 96], 5, fill=col + (255,))
        text(draw, (160, y + 34), run.label, F_H1, TEXT, anchor="lm")
        m_frac, m_err = clip_stats(run)
        text(draw, (160, y + 70), f"outcome {oc.upper()}  ·  {run.outcome.get('final_distance_m', 0):.3f} m  ·  {run.outcome.get('elapsed_s', 0):.2f} s  ·  fusion matched {m_frac * 100:.0f}%  ·  mean |est−truth| {m_err:.3f} m (shown clip)",
             F_BODY, MUTED, anchor="lm")
        text(draw, (W - 130, y + 58), oc.upper(), F_TITLE, col, anchor="rm")
        y += 140
    text(draw, (100, 800), "Same actor40.onnx  ·  20 Hz control / 50 Hz gimbal servo / 100 Hz motors / 15 Hz camera / 10 Hz LiDAR  ·  outcomes judged by the referee monitor: capture band 0.20–0.34 m held 0.30 s, or 24 s timeout",
         F_BODY, TEXT, anchor="lm")
    text(draw, (100, 840), "github.com/lionblaze-debug/microros-ppo-sim2real  ·  MIT  ·  SIM2REAL_PLAYBOOK.md", F_SMALL, MUTED, anchor="lm")
    return canvas


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="video_probe run directories")
    parser.add_argument("--labels", nargs="*", default=None, help="optional clip labels")
    parser.add_argument("--out", default="stage2_closed_loop.mp4")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--no-intro", action="store_true")
    parser.add_argument("--tail-s", type=float, default=1.8, help="freeze after the outcome (s)")
    parser.add_argument("--clip-ranges", nargs="*", default=None,
                        help="optional per-clip sim-time windows 'start:end' (or 'full')")
    parser.add_argument("--frames-dir", default=None, help="keep rendered PNG frames here")
    parser.add_argument("--tactical", action="store_true",
                        help="draw the left panel as a 30 fps top-down map from telemetry instead of the 6 Hz overhead render")
    parser.add_argument("--target", choices=("moving", "static"), default="moving",
                        help="target model of the recorded runs (badge + captions)")
    args = parser.parse_args()
    global STATIC
    STATIC = args.target == "static"

    runs = []
    for idx, directory in enumerate(args.runs):
        label = (args.labels[idx] if args.labels and idx < len(args.labels) else os.path.basename(directory.rstrip("/\\")))
        runs.append(Run(directory, label))

    import tempfile
    frames_dir = args.frames_dir or tempfile.mkdtemp(prefix="s2_video_")
    os.makedirs(frames_dir, exist_ok=True)
    for old in os.listdir(frames_dir):
        if old.startswith("f_") and old.endswith(".png"):
            os.remove(os.path.join(frames_dir, old))

    n = 0

    def emit(img: Image.Image):
        nonlocal n
        img.save(os.path.join(frames_dir, f"f_{n:05d}.png"))
        n += 1

    fps = args.fps
    if not args.no_intro:
        for k in range(int(round(3.2 * fps))):
            emit(draw_title(k / fps, 3.2))
    for ridx, run in enumerate(runs):
        spec = (args.clip_ranges[ridx] if args.clip_ranges and ridx < len(args.clip_ranges) else "full")
        if spec and spec != "full" and ":" in spec:
            w0, w1 = (float(part) for part in spec.split(":", 1))
            w0 = max(run.t0, w0)
            w1 = min(run.t_end, w1)
        else:
            w0, w1 = run.t0, run.t_end
        run.stats_window = (w0, w1)
        at_episode_end = w1 >= run.t_end - 0.05
        play_end = w1 + (args.tail_s if at_episode_end else 0.0)
        dur = int(round((play_end - w0) * fps))
        for k in range(dur):
            t_raw = min(w0 + k / fps, play_end)
            if at_episode_end and t_raw > w1:
                # post-episode freeze-frame: hold the last clean tracked state, show the banner
                emit(draw_episode(run, run.freeze_t, ridx + 1, len(runs), run.label, win=(w0, w1),
                                  show_outcome=True, tactical=args.tactical, banner=True))
            else:
                emit(draw_episode(run, t_raw, ridx + 1, len(runs), run.label, win=(w0, w1),
                                  show_outcome=at_episode_end, tactical=args.tactical))
        print(f"rendered clip {ridx + 1}/{len(runs)}: {run.label} window {w0:.1f}-{w1:.1f}s ({dur / fps:.1f} s, outcome {run.outcome.get('outcome')})", flush=True)
    for k in range(int(round(3.4 * fps))):
        emit(draw_outro(k / fps, runs))

    ffmpeg = None
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = None
    out = os.path.abspath(args.out)
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(frames_dir, "f_%05d.png"),
               "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        subprocess.run(cmd, check=True)
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out, fourcc, fps, (W, H))
        for idx in range(n):
            writer.write(cv2.imread(os.path.join(frames_dir, f"f_{idx:05d}.png")))
        writer.release()
    print("wrote", out, "frames", n, "duration %.1f s" % (n / fps))


if __name__ == "__main__":
    main()
