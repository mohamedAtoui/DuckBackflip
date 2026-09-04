"""Watch a trained policy play, in an interactive MuJoCo window.

The policy is rolled out first (MJX, a few seconds per episode on CPU) and then replayed in the
viewer at real speed on a loop, so what you see is exactly the trajectory the policy produced.

    # macOS needs mjpython for the interactive viewer, not python
    uv run mjpython scripts/play_football.py --checkpoint checkpoints/fb_juggle2/ckpt_000030000000 --task juggle

    # Linux / Windows
    uv run python scripts/play_football.py --checkpoint checkpoints/fb_kick/ckpt_000060000000 --task kick

Drag with the mouse to orbit, scroll to zoom, and press Tab for the MuJoCo panels.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer
import numpy as np

from playground.common import checkpoint_utils, rollout
from scripts.render_rollout import build_env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", default=None, help="football stage: touch, kick, juggle, headstall, dribble")
    p.add_argument("--env", default=None, help="football or backflip (read from the checkpoint if omitted)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=1.0, help="playback speed, 0.25 for slow motion")
    args = p.parse_args()

    params, meta = checkpoint_utils.load_checkpoint(args.checkpoint)
    env_name = args.env or meta.get("env", "football")
    task = args.task or meta.get("task", "kick")
    print(f"[play] {env_name} / {task}, checkpoint step {meta.get('step'):,}")

    env = build_env(env_name, task, {}, meta)
    policy = checkpoint_utils.make_policy(
        checkpoint_utils.ppo_params_from_meta(meta), params, env.observation_size, env.action_size
    )

    print(f"[play] rolling out {args.episodes} episode(s), this takes a few seconds each...")
    trajs = [
        rollout.rollout(env, policy, args.steps, seed=args.seed + i, stop_on_done=False, verbose=False)
        for i in range(args.episodes)
    ]
    for i, t in enumerate(trajs):
        summary = {k: float(np.max(v)) for k, v in t.infos.items()
                   if k in ("ball_touches", "juggles", "peak_rot", "flight_time")}
        print(f"[play] episode {i + 1}: return {t.rewards.sum():+.1f}  "
              + "  ".join(f"{k}={v:.2f}" for k, v in summary.items()))

    model = env.mj_model
    data = mujoco.MjData(model)
    frame_dt = trajs[0].frame_dt / max(args.speed, 1e-3)
    print(f"[play] opening viewer. {len(trajs)} episode(s) on a loop; close the window to quit.")

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        while viewer.is_running():
            for i, traj in enumerate(trajs):
                for qpos in traj.qpos:
                    if not viewer.is_running():
                        return
                    start = time.time()
                    data.qpos[:] = qpos
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                    remaining = frame_dt - (time.time() - start)
                    if remaining > 0:
                        time.sleep(remaining)
                time.sleep(0.4)  # brief pause between episodes


if __name__ == "__main__":
    main()
