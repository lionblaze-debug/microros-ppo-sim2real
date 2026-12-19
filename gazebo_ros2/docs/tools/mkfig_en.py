#!/usr/bin/env python3
"""Compose GitHub-ready figures from the in-VM screenshots (overhead + onboard camera)."""
import json
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:/AI_Project/MicroROS-PPO-L6-Windows-20261217-174816"
OUT = os.path.join(ROOT, "gazebo_ros2", "docs", "images")
SHOTS = r"C:/Users/18041/AppData/Local/Temp/mr_diag/shots"
os.makedirs(OUT, exist_ok=True)
FONT = r"C:/Windows/Fonts/segoeui.ttf"
FONT_B = r"C:/Windows/Fonts/segoeuib.ttf"

INK = (24, 32, 46)
MUTED = (92, 104, 122)
ACCENT = (11, 92, 173)
CARD = (255, 255, 255)
BG = (246, 248, 251)
LINE = (214, 221, 231)


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def load_meta(tag):
    return json.load(open(os.path.join(SHOTS, tag + ".json"), encoding="utf-8"))


def trim(img, box):
    return img.crop(box)


def fit(img, w, h):
    s = min(w / img.width, h / img.height)
    nw, nh = round(img.width * s), round(img.height * s)
    img2 = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), CARD)
    canvas.paste(img2, ((w - nw) // 2, (h - nh) // 2))
    return canvas


def make_overview():
    tags = ["ep1_01_start", "ep1_02_approach", "ep1_03_near", "ep1_04_capture_pre"]
    titles = ["1. Start: target detected", "2. Approach: around obstacles", "3. Close-in: entering capture band", "4. Pre-capture: holding 0.15 s"]
    col_w, img_h, gap, margin = 500, 500, 16, 28
    head_h, col_title_h, foot_h = 92, 42, 86
    W = margin * 2 + col_w * 4 + gap * 3
    H = head_h + col_title_h + img_h + foot_h + 24
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((margin, 22), "Gazebo Classic 11 closed-loop pursuit: four moments of one episode", font=font(30, True), fill=INK)
    d.text((margin, 62), "Red car = PPO policy (40-D -> ONNX -> 4 wheels + gimbal); blue car = static target; overhead camera 1024x1024 @ 15 Hz "
                        "rendered in-VM, captured in sync with policy telemetry", font=font(16), fill=MUTED)
    for i, (tag, title) in enumerate(zip(tags, titles)):
        m = load_meta(tag)
        x = margin + i * (col_w + gap)
        y = head_h
        d.rounded_rectangle([x, y + 3, x + col_w, y + col_title_h + img_h + 10], radius=12, fill=CARD, outline=LINE)
        d.text((x + 14, y + 9), title, font=font(18, True), fill=ACCENT)
        raw = Image.open(os.path.join(SHOTS, tag + "_overhead.png")).convert("RGB")
        crop = trim(raw, (150, 150, 878, 878))      # arena + wall + margin
        canvas.paste(fit(crop, col_w - 4, img_h), (x + 2, y + col_title_h))
        fy = y + col_title_h + img_h + 14
        d.text((x + 14, fy), f"t = {m['t']:.2f} s   distance d = {m['d']:.2f} m   hold = {m['hold']:.2f} s",
               font=font(15, True), fill=INK)
        d.text((x + 14, fy + 26),
               f"action a = [{m['action'][0]:+.2f}, {m['action'][1]:+.2f}]   v = {m['v']:+.2f} m/s   w = {m['w']:+.2f} rad/s", font=font(13), fill=MUTED)
        d.text((x + 14, fy + 50),
               f"gimbal pan = {m['pan']:+.2f} rad   tilt = {m['tilt']:+.2f} rad   camera_valid = {m['camera_valid']:.0f}",
               font=font(13), fill=MUTED)
    canvas.save(os.path.join(OUT, "overview_sequence.png"), optimize=True)
    print("wrote overview_sequence.png", canvas.size)


def make_onboard():
    tags = ["ep1_01_start", "ep1_02_approach", "ep1_03_near", "ep1_04_capture_pre"]
    titles = ["1. 1.44 m: marker locked (green box)", "2. 0.88 m: gimbal pan/tilt follows",
              "3. 0.45 m: still detected up close", "4. 0.31 m: out of view, fuse + hold"]
    col_w, img_h, gap, margin = 470, 303, 16, 28
    head_h, col_title_h, foot_h = 92, 40, 44
    W = margin * 2 + col_w * 4 + gap * 3
    H = head_h + col_title_h + img_h + foot_h + 20
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((margin, 22), "Onboard camera (320x206 @ 15 Hz, 2x upscaled): HSV blue-marker detection and gimbal visual servo",
           font=font(28, True), fill=INK)
    d.text((margin, 62), "The detector only looks for blue_marker (shell is neutral grey, matching training fast vision); "
                        "green box = largest blue connected component. Normalized bbox error drives the gimbal", font=font(16), fill=MUTED)
    for i, (tag, title) in enumerate(zip(tags, titles)):
        x = margin + i * (col_w + gap)
        y = head_h
        d.rounded_rectangle([x, y + 3, x + col_w, y + col_title_h + img_h + 10], radius=12, fill=CARD, outline=LINE)
        d.text((x + 12, y + 8), title, font=font(16, True), fill=ACCENT)
        raw = Image.open(os.path.join(SHOTS, tag + "_onboard.png")).convert("RGB")
        canvas.paste(fit(raw, col_w - 4, img_h), (x + 2, y + col_title_h))
    d.text((margin, H - 34), "Note: in frame 4 the camera has lost the target (camera_valid=0); dims 24-29 coast on fusion / the last estimate, "
                             "and the policy holds 0.30 s inside 0.20-0.34 m to trigger capture.", font=font(15), fill=MUTED)
    canvas.save(os.path.join(OUT, "onboard_vision.png"), optimize=True)
    print("wrote onboard_vision.png", canvas.size)


def make_gui():
    raw = Image.open(os.path.join(SHOTS, "gui_main_3.png")).convert("RGB")
    crop = raw.crop((258, 0, raw.width, raw.height))
    crop = crop.resize((1600, round(crop.height * 1600 / crop.width)), Image.LANCZOS)
    crop.save(os.path.join(OUT, "gazebo_gui.png"), optimize=True)
    print("wrote gazebo_gui.png", crop.size)


if __name__ == "__main__":
    make_overview()
    make_onboard()
