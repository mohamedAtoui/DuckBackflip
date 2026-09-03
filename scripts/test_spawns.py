"""Every football stage must spawn the ball in free space.

A ball that starts interpenetrating a robot geom is ejected by the contact solver, which looks like
a spectacular kick (4.7 m in one case) but is a simulation artifact and teaches the policy nothing.
Half the juggle spawns did this before the spawn was moved clear of the trunk and thighs.
"""

from __future__ import annotations

import sys

import jax
import mujoco
import numpy as np

from playground.open_duck_mini_v2 import football


# A ball resting in light contact with a foot is fine; only real interpenetration gets ejected.
TOLERANCE_M = 0.003


def check(stage: str, n: int = 24) -> int:
    env = football.Football(task=stage, config_overrides={"noise_config.level": 0.0})
    model, data = env.mj_model, mujoco.MjData(env.mj_model)
    reset = jax.jit(env.reset)
    ball = model.geom("ball").id
    worst, bad = 0.0, 0
    for i in range(n):
        state = reset(jax.random.PRNGKey(i))
        data.qpos[:] = np.asarray(state.data.qpos)
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        for c in data.contact[: data.ncon]:
            if ball in (c.geom1, c.geom2) and c.dist < -TOLERANCE_M:
                other = model.geom(c.geom2 if c.geom1 == ball else c.geom1).name
                if other != "floor":
                    bad += 1
                    worst = min(worst, float(c.dist))
                    break
    print(f"  {stage:10s} {bad:2d}/{n} spawns interpenetrate a robot geom"
          + (f" (worst {worst * 100:.1f} cm)" if bad else ""))
    return bad


def main() -> int:
    total = sum(check(s) for s in ("touch", "kick", "juggle", "headstall", "dribble"))
    print("spawn check", "PASSED" if total == 0 else "FAILED")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
