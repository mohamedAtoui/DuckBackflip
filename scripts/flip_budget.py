"""Is a backflip physically possible for this robot, and at what jump height?

Rather than hoping a hand-scripted motion stumbles onto it, this works the angular-momentum budget
from the model's own measured inertia.

A backflip is won or lost at take-off, because angular momentum is conserved in flight. The ground
can supply angular impulse about the centre of mass through two mechanisms:

1. **Foot offset.** Shifting the centre of pressure to the heel gives the vertical impulse a
   horizontal moment arm, at most the foot's half-length.
2. **Backward launch.** Leaving the ground with backward horizontal velocity requires a horizontal
   friction impulse, applied at ground level and therefore acting on the centre of mass with a
   moment arm equal to the centre-of-mass height. This arm is several times the foot's, which is
   why humans and robots leap backwards into a backflip rather than jumping straight up.

Writing the take-off velocity as ``v_z`` up and ``v_x`` backward, the angular impulse is

    L = m * v_z * d_foot  +  m * v_x * h_com          (friction cone requires v_x <= mu * v_z)

In flight the rotation completed is ``theta = (L / I_tuck) * t_flight`` with ``t_flight = 2 v_z / g``.
Setting ``theta = 2*pi`` and solving gives the minimum jump height, which the script reports against
the backward-launch ratio, since that ratio is the robot's main lever.

    uv run python scripts/flip_budget.py
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

from playground.common.centroidal import centroidal_state_numpy
from playground.open_duck_mini_v2 import xml_utils
from playground.open_duck_mini_v2.backflip import BACKFLIP_XML

G = 9.81


def _forward_pose(model, data, leg_scale: float, head_down: bool = False):
    """Set the leg pitch chain to a multiple of the home pose (>1 is more folded)."""
    mujoco.mj_resetDataKeyframe(model, data, 0)
    home = model.keyframe("home").ctrl
    for side in ("left", "right"):
        for joint in (f"{side}_knee", f"{side}_hip_pitch", f"{side}_ankle"):
            jid = model.joint(joint).id
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
            lo, hi = model.jnt_range[jid]
            data.qpos[model.jnt_qposadr[jid]] = np.clip(home[aid] * leg_scale, lo, hi)
    if head_down:
        for joint in ("neck_pitch", "head_pitch"):
            jid = model.joint(joint).id
            lo, hi = model.jnt_range[jid]
            data.qpos[model.jnt_qposadr[jid]] = lo
    mujoco.mj_forward(model, data)


def measure(model, data):
    """Mass, pitch inertia at home and tucked, centre-of-mass height, foot half-length."""
    mass = float(model.body_subtreemass[model.body("base").id])
    _forward_pose(model, data, 1.0)
    com, _, _, i_com = centroidal_state_numpy(model, data)
    i_home, h_com = float(i_com[1, 1]), float(com[2])
    best = (i_home, 1.0)
    for scale in np.linspace(0.2, 2.4, 45):
        for head in (False, True):
            _forward_pose(model, data, float(scale), head_down=head)
            _, _, _, i = centroidal_state_numpy(model, data)
            if float(i[1, 1]) < best[0]:
                best = (float(i[1, 1]), float(scale))
    d_foot = float(model.geom_size[model.geom("left_foot_box").id][0])
    return mass, i_home, best[0], best[1], h_com, d_foot


def required_jump(mass, inertia, d_foot, h_com, ratio):
    """Minimum take-off speed and jump height for a full turn, at a given v_x/v_z ratio."""
    arm = d_foot + ratio * h_com
    v = np.sqrt(np.pi * inertia * G / (mass * arm))
    return v, v * v / (2 * G), 2 * v / G, arm


def main() -> int:
    model = xml_utils.load_model(BACKFLIP_XML)
    data = mujoco.MjData(model)
    mass, i_home, i_tuck, tuck_scale, h_com, d_foot = measure(model, data)
    friction = float(model.geom_friction[model.geom("floor").id][0])

    print(f"mass                        {mass:.3f} kg")
    print(f"pitch inertia, home         {i_home:.5f} kg m^2   (radius of gyration {np.sqrt(i_home/mass)*100:.1f} cm)")
    print(f"pitch inertia, best tuck    {i_tuck:.5f} kg m^2   (radius of gyration {np.sqrt(i_tuck/mass)*100:.1f} cm)"
          f"  at leg scale {tuck_scale:.2f}")
    print(f"tuck reduces inertia by     {(1 - i_tuck/i_home)*100:.0f}%   "
          f"(a human tucking a backflip gets roughly 60-70%)")
    print(f"centre-of-mass height       {h_com*100:.1f} cm")
    print(f"foot half-length            {d_foot*100:.1f} cm")
    print(f"floor friction              {friction:.2f}\n")

    print("Minimum jump for a full turn, against how much backward launch it uses:")
    print(f"{'v_x/v_z':>8s} {'moment arm':>11s} {'v_takeoff':>10s} {'jump height':>12s} {'flight':>7s} {'spin needed':>12s}")
    for ratio in (0.0, 0.1, 0.2, 0.3, 0.4, min(0.6, friction)):
        v, h, t, arm = required_jump(mass, i_tuck, d_foot, h_com, ratio)
        print(f"{ratio:8.2f} {arm*100:10.1f}cm {v:9.2f}m/s {h*100:11.1f}cm {t:6.2f}s {2*np.pi/t:11.1f}rad/s")

    v, h, t, arm = required_jump(mass, i_tuck, d_foot, h_com, 0.3)
    print(f"\nWith a realistic backward launch (v_x/v_z = 0.3) the robot needs a {h*100:.0f} cm jump, "
          f"{h/0.42*100:.0f}% of its 42 cm height,")
    print(f"leaving the ground at {v:.1f} m/s and spinning at {2*np.pi/t:.0f} rad/s for {t:.2f} s.")
    print("\nThe binding constraint is that this robot barely tucks: short legs and a heavy trunk and")
    print("head keep its mass far from the centre, so it cannot trade inertia for spin rate the way")
    print("an animal or a long-limbed humanoid does.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
