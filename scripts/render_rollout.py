"""Roll out a trained policy and write an MP4 (side camera, headless-safe, slow-motion option).

Examples::

    # backflip, real time + 4x slow-motion replay of the flip
    uv run python scripts/render_rollout.py --checkpoint checkpoints/backflip_relaxed \\
        --out videos/backflip.mp4 --replay --slowmo 4

    # football stage from its own run dir, camera that keeps robot and ball in frame
    uv run python scripts/render_rollout.py --checkpoint checkpoints/football_juggle --camera auto

    # pipeline check without a policy
    uv run python scripts/render_rollout.py --env backflip --zero_policy --steps 50 --out videos/tmp/zero.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from playground.common.render import ensure_headless_gl  # noqa: E402

ensure_headless_gl()

import numpy as np  # noqa: E402

from playground.common import checkpoint_utils, render, rollout  # noqa: E402


def env_overrides_from_meta(meta: dict) -> dict:
    """Recover the env config a checkpoint was trained with (actuator scales above all).

    Rendering with different actuator scales than training silently shows a policy driving a robot
    it never saw, so the checkpoint's own config wins over defaults and CLI overrides fill in.
    """
    if not meta or "env_config" not in meta:
        return {}

    def flatten(d: dict, prefix: str = "") -> dict:
        out = {}
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                out.update(flatten(v, f"{key}."))
            else:
                out[key] = v
        return out

    return flatten(meta["env_config"])


def build_env(env_name: str, task: str, overrides: dict, meta: dict | None = None):
    from ml_collections import config_dict  # noqa: F401  (used by the level-count logic below)

    from playground.open_duck_mini_v2 import runner as duck_runner

    module, env_cls = duck_runner.AVAILABLE_ENVS[env_name]()
    cfg = module.default_config()
    ov = env_overrides_from_meta(meta or {})
    ov.update(overrides)
    # An explicitly requested stage wins over whatever the checkpoint's config recorded.
    if env_name == "football":
        stages = getattr(module, "STAGES", ())
        if task in stages:
            ov["stage"] = task
        elif (meta or {}).get("task") in stages:
            ov["stage"] = meta["task"]
    if env_name == "backflip":
        cur = config_dict.ConfigDict(ov) if False else cfg.curriculum
        fractions = ov.get("curriculum.rotation_fractions", list(cur.rotation_fractions))
        mode = ov.get("curriculum.mode", cur.mode)
        n = int(ov.get("curriculum.num_levels", cur.num_levels)) if mode == "assist" else len(fractions)
        ov.setdefault("curriculum.start_level", n - 1)
        ov.setdefault("curriculum.adaptive", False)
    if env_name == "football":
        ov.setdefault("curriculum.adaptive", False)
        ov.setdefault("curriculum.start_level", int(cfg.curriculum.num_levels) - 1)
    ov.setdefault("noise_config.level", 0.0)
    return env_cls(task=task, config_overrides=ov, record_substeps=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=str, default=None, help="checkpoint dir or run dir (latest)")
    p.add_argument("--env", type=str, default=None, help="backflip | football (read from checkpoint if omitted)")
    p.add_argument("--task", type=str, default=None)
    p.add_argument("--config_overrides", type=str, default=None, help="JSON env overrides")
    p.add_argument("--zero_policy", action="store_true")
    p.add_argument("--random_policy", action="store_true")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1,
                   help="render this many rollouts (different seeds) back to back")
    p.add_argument("--keep_going", action="store_true", help="do not stop the rollout at termination")
    p.add_argument("--camera", type=str, default="side", help="side | front | iso | free | auto (robot+ball)")
    p.add_argument("--azimuth", type=float, default=90.0)
    p.add_argument("--elevation", type=float, default=-12.0)
    p.add_argument("--distance", type=float, default=1.3)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--slowmo", type=float, default=1.0, help="slow-motion factor (4 = quarter speed)")
    p.add_argument("--replay", action="store_true", help="real-time clip followed by the slow-motion clip")
    p.add_argument("--show_collision", action="store_true")
    p.add_argument("--out", type=str, default="videos/rollout.mp4")
    p.add_argument("--save_trajectory", type=str, default=None, help="also dump qpos/infos to this .npz")
    args = p.parse_args()

    overrides = json.loads(args.config_overrides) if args.config_overrides else {}
    params = meta = None
    if args.checkpoint:
        params, meta = checkpoint_utils.load_checkpoint(args.checkpoint)
        print(f"[render] loaded checkpoint step {meta.get('step')} env={meta.get('env')} task={meta.get('task')}")
    env_name = args.env or (meta or {}).get("env") or "backflip"
    task = args.task or (meta or {}).get("task") or "flat_terrain"
    env = build_env(env_name, task, overrides, meta)
    act = env._config.get("actuator", None)
    if act is not None:
        print(f"[render] actuator scales: kp x{act.kp_scale} force x{act.force_scale} "
              f"damping x{act.damping_scale} armature x{act.armature_scale}")

    if args.zero_policy or params is None and args.random_policy is False and args.checkpoint is None:
        policy = rollout.zero_policy(env.action_size)
    elif args.random_policy:
        policy = rollout.random_policy(env.action_size)
    else:
        ppo_params = checkpoint_utils.ppo_params_from_meta(meta)
        policy = checkpoint_utils.make_policy(ppo_params, params, env.observation_size, env.action_size)

    trajs = [
        rollout.rollout(env, policy, args.steps, seed=args.seed + i, stop_on_done=not args.keep_going)
        for i in range(max(1, args.episodes))
    ]
    traj = trajs[0]
    for k in ("rot", "peak_rot", "flight_time", "level", "success", "juggles", "ball_touches"):
        if k in traj.infos:
            best = max(float(np.max(t.infos[k])) for t in trajs)
            print(f"[render] {k}: best over {len(trajs)} episode(s) {best:.3f}")
    if args.save_trajectory:
        np.savez_compressed(args.save_trajectory, qpos=traj.qpos, rewards=traj.rewards, dones=traj.dones, **traj.infos)

    model = env.mj_model
    lookat_fn = None
    camera = args.camera
    if camera == "auto":
        camera = "free"
        has_ball = model.body("ball").id > 0 if "ball" in [model.body(i).name for i in range(model.nbody)] else False
        lookat_fn = render.robot_ball_lookat(model) if has_ball else render.robot_lookat(model)

    frame_hz = 1.0 / traj.frame_dt
    clips = []
    if args.replay or args.slowmo == 1.0:
        stride = max(1, int(round(frame_hz / args.fps)))
        frames = []
        for i, t in enumerate(trajs):
            f = render.render_frames(model, t.qpos, camera, args.width, args.height, stride, lookat_fn,
                                     args.azimuth, args.elevation, args.distance, args.show_collision)
            if len(trajs) > 1:
                f = render.label_frames(f, f"take {i + 1}")
            frames.extend(f)
        clips.append(render.label_frames(frames, "real time") if (args.replay and len(trajs) == 1) else frames)
        fps_out = frame_hz / stride
    if args.slowmo != 1.0:
        stride = max(1, int(round(frame_hz / (args.fps * args.slowmo))))
        qpos = traj.qpos
        # trim the slow-motion clip to the interesting window when the env exposes it
        if args.replay and "go_step" in traj.infos and "landed" in traj.infos:
            go = int(traj.infos["go_step"][0])
            landed_idx = np.flatnonzero(traj.infos["landed"])
            end_ctrl = (int(landed_idx[0]) + 35) if len(landed_idx) else traj.num_ctrl_steps
            a, b = traj.frame_index(max(go - 10, 0)), traj.frame_index(end_ctrl)
            qpos = traj.qpos[a:b]
        frames = render.render_frames(model, qpos, camera, args.width, args.height, stride, lookat_fn,
                                      args.azimuth, args.elevation, args.distance, args.show_collision)
        clips.append(render.label_frames(frames, f"{args.slowmo:g}x slow motion") if args.replay else frames)
        fps_out = frame_hz / stride / args.slowmo if not args.replay else fps_out
    frames = [f for clip in clips for f in clip]
    if args.replay:
        # both clips are written at the same fps: the slow-motion clip simply has more frames
        fps_out = frame_hz / max(1, int(round(frame_hz / args.fps)))
    render.write_video(args.out, frames, fps_out)
    print(f"[render] wrote {args.out}: {len(frames)} frames @ {fps_out:.1f} fps ({len(frames) / fps_out:.1f} s)")


if __name__ == "__main__":
    main()
