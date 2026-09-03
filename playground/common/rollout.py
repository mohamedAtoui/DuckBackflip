"""Roll out a policy in an (unwrapped) MJX environment and keep what a video needs."""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import jax
import jax.numpy as jp
import numpy as np

INFO_KEYS_DEFAULT = ("step", "go_step", "rot", "launched", "landed", "level", "target_rot", "success",
                     "flight_time", "stage", "juggles", "ball_contact", "ball_touches")


@dataclasses.dataclass
class Trajectory:
    qpos: np.ndarray  # [T, nq] at frame rate (sub-step resolution when the env records it)
    frame_dt: float  # seconds between consecutive qpos rows
    ctrl_dt: float
    n_substeps: int
    rewards: np.ndarray  # [N] per control step
    dones: np.ndarray  # [N]
    infos: Dict[str, np.ndarray]  # selected scalar info fields per control step
    metrics: Dict[str, np.ndarray]

    @property
    def num_ctrl_steps(self) -> int:
        return len(self.rewards)

    def frame_index(self, ctrl_step: int) -> int:
        return int(min(ctrl_step * self.n_substeps, len(self.qpos) - 1))


def zero_policy(action_size: int) -> Callable:
    def policy(obs, rng):
        return jp.zeros(action_size), {}

    return policy


def random_policy(action_size: int, scale: float = 0.3) -> Callable:
    def policy(obs, rng):
        return scale * jax.random.normal(rng, (action_size,)), {}

    return policy


def rollout(
    env,
    policy: Callable,
    steps: int,
    seed: int = 0,
    stop_on_done: bool = True,
    steps_after_done: int = 15,
    info_keys: Sequence[str] = INFO_KEYS_DEFAULT,
    verbose: bool = True,
) -> Trajectory:
    """Run ``steps`` control steps; frames are sub-steps if ``env.record_substeps`` is set."""
    reset_fn, step_fn = jax.jit(env.reset), jax.jit(env.step)
    policy_fn = jax.jit(policy)
    rng = jax.random.PRNGKey(seed)
    rng, k_reset = jax.random.split(rng)
    t0 = time.time()
    state = reset_fn(k_reset)
    record = bool(getattr(env, "record_substeps", False))
    keys = [k for k in info_keys if k in state.info]

    frames: List[np.ndarray] = [np.asarray(state.data.qpos)]
    rewards, dones = [], []
    infos: Dict[str, list] = {k: [] for k in keys}
    metrics: Dict[str, list] = {k: [] for k in state.metrics}
    done_countdown: Optional[int] = None
    for i in range(steps):
        rng, k_act = jax.random.split(rng)
        action, _ = policy_fn(state.obs, k_act)
        state = step_fn(state, action)
        if record:
            frames.extend(np.asarray(state.info["substep_qpos"]))
        else:
            frames.append(np.asarray(state.data.qpos))
        rewards.append(float(state.reward))
        dones.append(float(state.done))
        for k in keys:
            infos[k].append(np.asarray(state.info[k]))
        for k in metrics:
            metrics[k].append(float(state.metrics[k]))
        if i == 0 and verbose:
            print(f"[rollout] first step (incl. compile) took {time.time() - t0:.1f}s")
        if float(state.done) > 0 and stop_on_done and done_countdown is None:
            done_countdown = steps_after_done
        if done_countdown is not None:
            done_countdown -= 1
            if done_countdown <= 0:
                break
    if verbose:
        print(f"[rollout] {len(rewards)} control steps, {len(frames)} frames, return {sum(rewards):.2f}, {time.time() - t0:.1f}s")
    n_sub = env.n_substeps if record else 1
    return Trajectory(
        qpos=np.stack(frames),
        frame_dt=env.sim_dt if record else env.dt,
        ctrl_dt=env.dt,
        n_substeps=n_sub,
        rewards=np.asarray(rewards),
        dones=np.asarray(dones),
        infos={k: np.asarray(v) for k, v in infos.items()},
        metrics={k: np.asarray(v) for k, v in metrics.items()},
    )
