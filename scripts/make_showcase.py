"""Build the demo reel: best takes from each trained policy, captioned, in one MP4 (and a GIF).

Rolls out several episodes per policy, keeps the best by that stage's own metric, and stitches them
together with a caption bar so a viewer knows what they are looking at.

    uv run python scripts/make_showcase.py --out videos/showcase.mp4 --gif videos/showcase.gif
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from playground.common.render import ensure_headless_gl  # noqa: E402

ensure_headless_gl()

import numpy as np  # noqa: E402

from playground.common import checkpoint_utils, render, rollout  # noqa: E402
from scripts.render_rollout import build_env  # noqa: E402

# (checkpoint, stage, metric to rank takes by, how many takes to show, caption)
CLIPS = [
    ("checkpoints/fb_kick/ckpt_000060000000", "kick", "ball_touches", 2,
     "Kick  ·  close ball control, 65 touches per episode, upright 83% of the time"),
    ("checkpoints/fb_juggle2/ckpt_000030000000", "juggle", "juggles", 3,
     "Keep-ups  ·  4.87 consecutive on average"),
]
SLOWMO = 0.3  # replay the single best keep-up take at this speed to close the reel


def caption_bar(frames, text, height=52):
    """Draw a caption bar across the bottom of every frame."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return list(frames)
    font = None
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(path):
            font = ImageFont.truetype(path, 22)
            break
    if font is None:
        font = ImageFont.load_default()
    out = []
    for f in frames:
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im, "RGBA")
        w, h = im.size
        d.rectangle([0, h - height, w, h], fill=(15, 34, 51, 225))
        d.text((26, h - height + 15), text, fill=(238, 243, 248), font=font)
        out.append(np.asarray(im))
    return out


def ranked_takes(env, policy, stage, metric, episodes, steps, seed):
    """Roll out several episodes, best first by the stage's own metric."""
    takes = []
    for i in range(episodes):
        traj = rollout.rollout(env, policy, steps, seed=seed + i,
                               stop_on_done=(stage != "kick"), verbose=False)
        score = float(np.max(traj.infos[metric])) if metric in traj.infos else float(traj.rewards.sum())
        takes.append((score, traj))
        print(f"  take {i + 1}: {metric} = {score:.2f}", flush=True)
    takes.sort(key=lambda t: -t[0])
    return takes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="videos/showcase.mp4")
    p.add_argument("--gif", default=None, help="also write a downscaled GIF here")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--episodes", type=int, default=5, help="takes to try per policy")
    p.add_argument("--steps", type=int, default=170)
    p.add_argument("--fps", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    all_frames = []
    for ckpt, stage, metric, n_show, caption in CLIPS:
        if not os.path.isdir(ckpt):
            print(f"[showcase] skipping {stage}: {ckpt} not found")
            continue
        print(f"[showcase] {stage}")
        params, meta = checkpoint_utils.load_checkpoint(ckpt)
        env = build_env("football", stage, {}, meta)
        policy = checkpoint_utils.make_policy(
            checkpoint_utils.ppo_params_from_meta(meta), params, env.observation_size, env.action_size
        )
        takes = ranked_takes(env, policy, stage, metric, args.episodes, args.steps, args.seed)
        model = env.mj_model
        lookat = render.robot_ball_lookat(model)
        stride = max(1, int(round((1.0 / takes[0][1].frame_dt) / args.fps)))

        for score, traj in takes[:n_show]:
            frames = render.render_frames(model, traj.qpos, "free", args.width, args.height,
                                          stride, lookat, progress=False)
            all_frames.extend(caption_bar(frames, caption))

        if stage == "juggle":
            # close on the best keep-up, slowed down, so the foot-ball contact is actually visible
            score, traj = takes[0]
            slow_stride = max(1, int(round(stride * SLOWMO)))
            frames = render.render_frames(model, traj.qpos, "free", args.width, args.height,
                                          slow_stride, lookat, progress=False)
            all_frames.extend(caption_bar(
                frames, f"Same take at {SLOWMO:g}x  ·  {score:.0f} consecutive keep-ups"))

    if not all_frames:
        print("[showcase] nothing to render")
        return
    render.write_video(args.out, all_frames, args.fps)
    print(f"[showcase] wrote {args.out}: {len(all_frames)} frames, {len(all_frames) / args.fps:.1f} s")

    if args.gif:
        # two-pass palette gives a far better GIF than ffmpeg's default quantiser
        pal = args.gif + ".png"
        vf = "fps=12,scale=480:-1:flags=lanczos"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", args.out,
                        "-vf", f"{vf},palettegen=stats_mode=diff", pal], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", args.out, "-i", pal,
                        "-lavfi", f"{vf},paletteuse=dither=bayer:bayer_scale=3", args.gif], check=True)
        os.remove(pal)
        print(f"[showcase] wrote {args.gif}: {os.path.getsize(args.gif) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
