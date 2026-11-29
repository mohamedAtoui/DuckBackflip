"""Measure what a trained policy actually achieves, over many episodes, at a given actuator config.

Works for both tasks: it discovers the episode-summary metrics the environment publishes
(``trick/*`` for the backflip, ``ball/*`` and ``robot/*`` for football) rather than assuming them.

Training's own eval metrics are a useful signal but are measured with observation noise and domain
randomization on. This script runs clean, deterministic, vectorised episodes and reports rate-style
metrics with a binomial confidence interval, so a claim like "lands 9 out of 10" has a number
behind it.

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

# Tightening ladder: from the validated relaxed config toward the identified servos.
# Rotor inertia stays at or above 0.2 of identified throughout: below that the torque-to-inertia
# ratio reaches roughly 160x the real servo and MJX diverges rather than jumps (see PLAN.md).
LADDER: List[Tuple[str, Dict[str, float]]] = [
    ("T6  arm0.2 (training)", dict(force_scale=6.0, kp_scale=3.0, damping_scale=0.30, armature_scale=0.20, rate=40.0)),
    ("T5  arm0.25", dict(force_scale=5.0, kp_scale=3.0, damping_scale=0.35, armature_scale=0.25, rate=40.0)),
    ("T4  arm0.3", dict(force_scale=4.0, kp_scale=3.0, damping_scale=0.40, armature_scale=0.30, rate=30.0)),
    ("T3  arm0.4", dict(force_scale=3.0, kp_scale=2.0, damping_scale=0.50, armature_scale=0.40, rate=25.0)),
    ("T2  arm0.6", dict(force_scale=2.0, kp_scale=1.5, damping_scale=0.70, armature_scale=0.60, rate=15.0)),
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


def evaluate(env, policy, episodes: int, seed: int = 0, noise: bool = False,
             success_metric: str | None = None, success_threshold: float = 1.0) -> dict:
    """Run ``episodes`` episodes in parallel and summarise the env's own episode metrics."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    policy_fn = jax.jit(jax.vmap(policy, in_axes=(0, None)))

    rng = jax.random.PRNGKey(seed)
    rng, k_reset = jax.random.split(rng)
    state = reset(jax.random.split(k_reset, episodes))

    n_steps = int(env._config.episode_length)
    # Episode-summary metrics are namespaced by task ("trick/" for the backflip, "ball/" and
    # "robot/" for football), so the set is discovered rather than hard-coded.
    keys = tuple(k for k in state.metrics if k.split("/")[0] in ("trick", "ball", "robot"))
    # The env writes its summary into metrics on the terminal step and zeroes it otherwise, so a
    # max over the episode picks up that summary for every environment.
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

    out: Dict[str, float] = {"episodes": episodes, "return": float(np.asarray(returns).mean())}
    for k in keys:
        v = np.asarray(acc[k])
        out[f"{k}.mean"] = float(v.mean())
        out[f"{k}.max"] = float(v.max())
    # A rate-style metric (success, crash, fell) gets a proper binomial interval.
    for k in keys:
        name = k.split("/")[-1]
        if name in ("success", "crash", "fell"):
            hits = int((np.asarray(acc[k]) > 0.5).sum())
            lo, hi = wilson_interval(hits, episodes)
            out[f"{name}_rate"], out[f"{name}_lo"], out[f"{name}_hi"] = hits / episodes, lo, hi
    if success_metric is not None:
        if success_metric not in acc:
            raise ValueError(f"unknown success metric: {success_metric}")
        successes = np.asarray(acc[success_metric]) >= success_threshold
        if "robot/fell" in acc:
            successes &= np.asarray(acc["robot/fell"]) < 0.5
        hits = int(successes.sum())
        out["task_success_count"] = hits
        out["task_success_rate"] = hits / episodes
        out["task_success_interval"] = wilson_interval(hits, episodes)
        out["task_success_criterion"] = {
            "metric": success_metric, "threshold": success_threshold,
            "requires_no_fall": "robot/fell" in acc,
        }
    out["per_episode"] = [
        {"return": float(np.asarray(returns)[i]),
         **{key: float(np.asarray(values)[i]) for key, values in acc.items()}}
        for i in range(episodes)
    ]
    if "trick/peak_rot.mean" in out:
        out["peak_rot_deg"] = float(np.degrees(np.asarray(acc["trick/peak_rot"])).mean())
        out["peak_rot_deg_best"] = float(np.degrees(np.asarray(acc["trick/peak_rot"])).max())
    return out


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
    for name, ov in settings:
        overrides = {**base_overrides, **ov}
        env = build_env(meta, overrides, args.noise)
        ppo_params = checkpoint_utils.ppo_params_from_meta(meta)
        policy = checkpoint_utils.make_policy(ppo_params, params, env.observation_size, env.action_size)
        r = evaluate(env, policy, args.episodes, args.seed, args.noise)
        results[name] = {**r, "overrides": overrides}
        head = f"{name:28s} return {r['return']:+8.2f}"
        if "success_rate" in r:
            head += (f"  success {r['success_rate']*100:5.1f}% "
                     f"[{r['success_lo']*100:.0f},{r['success_hi']*100:.0f}]")
        if "peak_rot_deg" in r:
            head += f"  rot {r['peak_rot_deg']:4.0f}d (best {r['peak_rot_deg_best']:4.0f}d)"
        print(head, flush=True)
        detail = {k[:-5]: v for k, v in r.items() if k.endswith(".mean") and abs(v) > 1e-9}
        if detail:
            print("      " + "  ".join(f"{k.split('/')[-1]}={v:.3g}" for k, v in sorted(detail.items())), flush=True)

    if args.ladder:
        passing = [n for n, r in results.items() if r.get("success_rate", 0.0) >= 0.5]
        print(f"\nLands at least half the time at: {passing[-1] if passing else 'no setting on the ladder'}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"checkpoint": str(args.checkpoint), "step": meta.get("step"), "results": results}, f, indent=2)
        print(f"[eval] wrote {args.json_out}")


if __name__ == "__main__":
    main()
