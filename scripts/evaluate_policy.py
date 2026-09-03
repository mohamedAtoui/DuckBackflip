"""Measure what a trained policy actually achieves, over many episodes, at a given actuator config.

Training's own ``eval/episode_trick/success`` is a useful signal but it is measured with observation
noise and domain randomization on. This script runs clean, deterministic, vectorised episodes and
reports success rate with a binomial confidence interval, so a claim like "lands 9 out of 10" has a
number behind it.

    # how good is this policy, on the model it trained on?
    uv run python scripts/evaluate_policy.py --checkpoint checkpoints/bf_ramp --episodes 256

    # the tightening ladder: same policy, progressively more realistic servos
    uv run python scripts/evaluate_policy.py --checkpoint checkpoints/bf_ramp --ladder

Per-episode metrics come from ``state.metrics`` (the env writes an episode summary there on the
terminal step, because ``state.info`` is cleared for the next episode).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jp
import numpy as np

from playground.common import checkpoint_utils

# Tightening ladder: from the relaxed feasibility config toward the identified servos.
# force/kp/damping/armature scales, plus the target rate limit (0 = off, 5.24 = identified).
LADDER: List[Tuple[str, Dict[str, float]]] = [
    ("relaxed (training)", dict(force_scale=8.0, kp_scale=5.0, damping_scale=0.15, armature_scale=0.05, rate=0.0)),
    ("armature x0.1", dict(force_scale=8.0, kp_scale=5.0, damping_scale=0.15, armature_scale=0.10, rate=0.0)),
    ("torque x6, arm x0.1", dict(force_scale=6.0, kp_scale=4.0, damping_scale=0.20, armature_scale=0.10, rate=0.0)),
    ("torque x4, arm x0.2", dict(force_scale=4.0, kp_scale=3.0, damping_scale=0.30, armature_scale=0.20, rate=0.0)),
    ("torque x3, arm x0.3", dict(force_scale=3.0, kp_scale=2.0, damping_scale=0.50, armature_scale=0.30, rate=0.0)),
    ("torque x2, arm x0.5", dict(force_scale=2.0, kp_scale=1.5, damping_scale=0.70, armature_scale=0.50, rate=0.0)),
    ("identified, no rate limit", dict(force_scale=1.0, kp_scale=1.0, damping_scale=1.0, armature_scale=1.0, rate=0.0)),
    ("identified + rate limit", dict(force_scale=1.0, kp_scale=1.0, damping_scale=1.0, armature_scale=1.0, rate=5.24)),
]


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval: sane even at 0 or 100 percent, unlike the normal approximation."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def evaluate(env, policy, episodes: int, seed: int = 0, noise: bool = False) -> Dict[str, float]:
    """Run ``episodes`` episodes in parallel and summarise the env's own episode metrics."""
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    policy_fn = jax.jit(jax.vmap(policy, in_axes=(0, None)))

    rng = jax.random.PRNGKey(seed)
    rng, k_reset = jax.random.split(rng)
    state = reset(jax.random.split(k_reset, episodes))

    n_steps = int(env._config.episode_length)
    keys = ("trick/success", "trick/peak_rot", "trick/flight_time", "trick/max_height", "trick/crash")
    # The env writes an episode summary into metrics on the terminal step and zeroes it otherwise,
    # so a max over the episode picks up that summary for every environment.
    acc = {k: jp.zeros(episodes) for k in keys}
    ever_done = jp.zeros(episodes, dtype=bool)
    returns = jp.zeros(episodes)
    for _ in range(n_steps):
        rng, k_act = jax.random.split(rng)
        action, _ = policy_fn(state.obs, k_act)
        state = step(state, action)
        live = ~ever_done
        returns = returns + state.reward * live
        for k in keys:
            acc[k] = jp.maximum(acc[k], state.metrics[k] * live)
        ever_done = ever_done | (state.done > 0)

    success = np.asarray(acc["trick/success"]) > 0.5
    crash = np.asarray(acc["trick/crash"]) > 0.5
    lo, hi = wilson_interval(int(success.sum()), episodes)
    return {
        "episodes": episodes,
        "success_rate": float(success.mean()),
        "success_lo": lo,
        "success_hi": hi,
        "crash_rate": float(crash.mean()),
        "peak_rot_deg": float(np.degrees(np.asarray(acc["trick/peak_rot"])).mean()),
        "peak_rot_deg_best": float(np.degrees(np.asarray(acc["trick/peak_rot"])).max()),
        "flight_time": float(np.asarray(acc["trick/flight_time"]).mean()),
        "max_height": float(np.asarray(acc["trick/max_height"]).mean()),
        "return": float(np.asarray(returns).mean()),
    }


def build_env(meta: dict, overrides: dict, noise: bool):
    from scripts.render_rollout import build_env as _build

    ov = dict(overrides)
    ov["noise_config.level"] = 1.0 if noise else 0.0
    env = _build(meta.get("env", "backflip"), meta.get("task", "flat_terrain"), ov, meta)
    return env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", action="store_true", help="evaluate with observation noise on")
    p.add_argument("--ladder", action="store_true", help="sweep the actuator tightening ladder")
    p.add_argument("--config_overrides", type=str, default=None)
    p.add_argument("--json_out", type=str, default=None)
    args = p.parse_args()

    params, meta = checkpoint_utils.load_checkpoint(args.checkpoint)
    print(f"[eval] checkpoint step {meta.get('step')}, env {meta.get('env')}")
    base_overrides = json.loads(args.config_overrides) if args.config_overrides else {}

    settings = [("as trained", {})] if not args.ladder else [
        (name, {
            "actuator.force_scale": c["force_scale"],
            "actuator.kp_scale": c["kp_scale"],
            "actuator.damping_scale": c["damping_scale"],
            "actuator.armature_scale": c["armature_scale"],
            "max_motor_velocity": c["rate"],
        })
        for name, c in LADDER
    ]

    results = {}
    print(f"\n{'setting':28s} {'success':>18s} {'crash':>7s} {'peak rot':>10s} {'best':>7s} {'flight':>7s} {'jump':>7s}")
    for name, ov in settings:
        overrides = {**base_overrides, **ov}
        env = build_env(meta, overrides, args.noise)
        ppo_params = checkpoint_utils.ppo_params_from_meta(meta)
        policy = checkpoint_utils.make_policy(ppo_params, params, env.observation_size, env.action_size)
        r = evaluate(env, policy, args.episodes, args.seed, args.noise)
        results[name] = {**r, "overrides": overrides}
        print(f"{name:28s} {r['success_rate']*100:6.1f}% [{r['success_lo']*100:4.1f},{r['success_hi']*100:5.1f}] "
              f"{r['crash_rate']*100:6.1f}% {r['peak_rot_deg']:9.0f}d {r['peak_rot_deg_best']:6.0f}d "
              f"{r['flight_time']:6.2f}s {r['max_height']:6.3f}m", flush=True)

    if args.ladder:
        passing = [n for n, r in results.items() if r["success_rate"] >= 0.5]
        print(f"\nLands at least half the time at: {passing[-1] if passing else 'no setting on the ladder'}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"checkpoint": str(args.checkpoint), "step": meta.get("step"), "results": results}, f, indent=2)
        print(f"[eval] wrote {args.json_out}")


if __name__ == "__main__":
    main()
