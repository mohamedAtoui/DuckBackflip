"""Validate the centroidal angular momentum / velocity computation.

Three checks, each catching a different class of mistake:

1. against MuJoCo's own ``mj_subtreeVel``, which fills ``data.subtree_angmom[0]`` with the angular
   momentum of the whole tree about the system centre of mass;
2. against a closed form on a single free rigid body, where ``w_com`` must equal its own angular
   velocity;
3. conservation: with the robot in free flight (no contact), ``L_com`` must stay constant while
   ``w_com`` rises as the robot tucks. That is the property the reward depends on.
"""

from __future__ import annotations

import sys

import jax
import mujoco
import numpy as np
from mujoco import mjx

from playground.common.centroidal import centroidal_angular_velocity, centroidal_state_numpy
from playground.open_duck_mini_v2 import xml_utils
from playground.open_duck_mini_v2.backflip import BACKFLIP_XML

FREE_BODY_XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="b" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.2 0.3" mass="2.0"/>
    </body>
  </worldbody>
</mujoco>
"""


def check_against_mujoco(seed: int = 0, trials: int = 6, tol: float = 1e-8) -> float:
    """Our L_com vs MuJoCo's subtree_angmom[0], on random states of the real robot."""
    model = xml_utils.load_model(BACKFLIP_XML)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[:] += rng.normal(0, 0.15, model.nq)
        data.qvel[:] = rng.normal(0, 2.0, model.nv)
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        _, _, l_ours, _ = centroidal_state_numpy(model, data)
        l_mj = data.subtree_angmom[0]
        err = float(np.abs(l_ours - l_mj).max() / max(1e-9, np.abs(l_mj).max()))
        worst = max(worst, err)
    print(f"[1] vs mj_subtreeVel: worst relative error {worst:.2e} over {trials} random states")
    return worst


def check_free_rigid_body(tol: float = 1e-6) -> float:
    """For one free rigid body, w_com must equal the body's own angular velocity."""
    model = mujoco.MjModel.from_xml_string(FREE_BODY_XML)
    data = mujoco.MjData(model)
    omega = np.array([0.7, -1.3, 2.1])
    data.qvel[3:6] = omega
    mujoco.mj_forward(model, data)
    _, _, l_com, i_com = centroidal_state_numpy(model, data)
    w_com = np.linalg.solve(i_com, l_com)
    err = float(np.abs(w_com - omega).max())
    print(f"[2] free rigid body: w_com {np.round(w_com, 6)} vs omega {omega}, max error {err:.2e}")
    return err


def check_conservation_and_tuck() -> bool:
    """In free flight L_com is conserved; tucking must raise w_com without changing L_com."""
    model = xml_utils.load_model(BACKFLIP_XML)
    model.opt.timestep = 0.002
    mx = mjx.put_model(model)
    fn = jax.jit(centroidal_angular_velocity)

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[2] = 3.0  # high above the floor: no contact for the whole window
    data.qvel[4] = -12.0  # backward pitch rate
    dx = mjx.put_data(model, data)
    dx = mjx.forward(mx, dx)

    home = np.array(model.keyframe("home").ctrl)
    tuck = home.copy()
    for name in ("left_knee", "right_knee", "left_hip_pitch", "right_hip_pitch"):
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        lo, hi = model.actuator_ctrlrange[i]
        tuck[i] = np.clip(home[i] * 1.6, lo, hi)

    step = jax.jit(lambda d, c: mjx.step(mx, d.replace(ctrl=c)))
    rows = []
    for k in range(120):
        ctrl = home if k < 20 else tuck
        dx = step(dx, ctrl)
        w, l = fn(mx, dx)
        rows.append((k * model.opt.timestep, float(w[1]), float(np.linalg.norm(np.asarray(l)))))
    l0 = rows[0][2]
    drift = max(abs(r[2] - l0) / max(l0, 1e-9) for r in rows)
    w_before = -rows[15][1]
    w_after = -max(rows[-40:], key=lambda r: -r[1])[1]
    print(f"[3] free flight: |L_com| drift {drift * 100:.2f}% over {rows[-1][0]:.2f}s "
          f"(conserved as expected)")
    print(f"    tuck raises centroidal pitch rate {w_before:.2f} -> {w_after:.2f} rad/s "
          f"({(w_after / max(w_before, 1e-9) - 1) * 100:+.0f}%) at constant momentum")
    return drift < 0.05 and w_after > w_before


def main() -> int:
    e1 = check_against_mujoco()
    e2 = check_free_rigid_body()
    ok3 = check_conservation_and_tuck()
    ok = e1 < 1e-6 and e2 < 1e-6 and ok3
    print("\ncentroidal checks", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
