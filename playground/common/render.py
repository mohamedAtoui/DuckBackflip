"""Offscreen rendering of qpos trajectories to MP4 (headless-safe).

Set ``MUJOCO_GL=egl`` before importing mujoco on a headless Linux box; on macOS the default
backend renders offscreen without a display. :func:`ensure_headless_gl` does this for you if it
is called before ``import mujoco``.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, List, Optional, Sequence

import numpy as np


def ensure_headless_gl() -> None:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")


import mujoco  # noqa: E402  (after the GL selection helper on purpose)


def make_free_camera(azimuth: float = 90.0, elevation: float = -12.0, distance: float = 1.3) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    return cam


def robot_lookat(model: mujoco.MjModel, body: str = "trunk_assembly") -> Callable[[mujoco.MjData], np.ndarray]:
    bid = model.body(body).id

    def fn(data: mujoco.MjData):
        p = data.xpos[bid].copy()
        p[2] = max(p[2], 0.15)
        return p, None  # keep the caller's distance

    return fn


def robot_ball_lookat(
    model: mujoco.MjModel, robot_body: str = "trunk_assembly", ball_body: str = "ball", min_distance: float = 0.85
) -> Callable[[mujoco.MjData], np.ndarray]:
    """Look at the midpoint of robot and ball; back off so both stay in frame."""
    rid, bid = model.body(robot_body).id, model.body(ball_body).id

    def fn(data: mujoco.MjData):
        r, b = data.xpos[rid], data.xpos[bid]
        mid = (r + b) / 2
        mid[2] = max(0.15, min(mid[2], 0.6))
        sep = float(np.linalg.norm(r - b))
        # Frame both the 42 cm robot and the ball without leaving them tiny in the middle.
        return mid, max(min_distance, 1.3 * sep + 0.55)

    return fn


def render_frames(
    model: mujoco.MjModel,
    qpos_seq: np.ndarray,
    camera: str = "side",
    width: int = 1280,
    height: int = 720,
    stride: int = 1,
    lookat_fn: Optional[Callable] = None,
    azimuth: float = 90.0,
    elevation: float = -12.0,
    distance: float = 1.3,
    show_collision: bool = False,
    progress: bool = True,
) -> List[np.ndarray]:
    """Render every ``stride``-th qpos. ``camera`` is a named XML camera or ``"free"``."""
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height, width)
    data = mujoco.MjData(model)
    opt = mujoco.MjvOption()
    if show_collision:
        opt.geomgroup[3] = 1
    free_cam = None
    if camera == "free" or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
        free_cam = make_free_camera(azimuth, elevation, distance)
        if lookat_fn is None:
            lookat_fn = robot_lookat(model)
    frames = []
    idx = range(0, len(qpos_seq), max(1, stride))
    for n, i in enumerate(idx):
        data.qpos[:] = qpos_seq[i]
        mujoco.mj_forward(model, data)
        if free_cam is not None:
            lookat, dist = lookat_fn(data)
            free_cam.lookat[:] = lookat
            if dist is not None:
                free_cam.distance = dist
            renderer.update_scene(data, camera=free_cam, scene_option=opt)
        else:
            renderer.update_scene(data, camera=camera, scene_option=opt)
        frames.append(renderer.render().copy())
        if progress and n % 100 == 0:
            print(f"[render] frame {n}/{len(idx)}", flush=True)
    renderer.close()
    return frames


def label_frames(frames: Sequence[np.ndarray], text: str) -> List[np.ndarray]:
    """Burn a small caption into the top-left corner (needs Pillow, which matplotlib ships)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return list(frames)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    out = []
    for f in frames:
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 30 + 16 * len(text), 52], fill=(0, 0, 0))
        d.text((20, 16), text, fill=(255, 255, 255), font=font)
        out.append(np.asarray(im))
    return out


def write_video(path: str, frames: Sequence[np.ndarray], fps: float) -> str:
    import mediapy

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mediapy.write_video(path, list(frames), fps=fps)
    return path
