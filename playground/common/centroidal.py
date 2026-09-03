"""Centroidal (whole-body) angular momentum and velocity, for rotational-maneuver rewards.

Why this exists
---------------
The obvious way to reward a backflip is to reward the base link's pitch rate, read straight off the
IMU gyro. That reward has a known degenerate solution: the robot flails its limbs against its base
so the base spins while the internal momenta cancel, producing a large *base* angular velocity and
no net whole-body rotation at all. It is reported on a one-leg hopper in "Learning Impact-Rich
Rotational Maneuvers via Centroidal Velocity Rewards" (arXiv:2505.12222), where the base reached
8.7 rad/s without ever taking off. This robot is a good candidate for the same exploit: the head is
0.41 kg of a 2.11 kg machine and can counter-rotate against the trunk.

The fix from that work is to reward the *centroidal angular velocity*

    w_com = I_com^-1 L_com

rather than the base's. Two properties matter:

* ``L_com`` is the angular momentum of the whole system about its own centre of mass, so internal
  flailing cannot inflate it. In flight it is conserved, so it can only be earned at launch.
* dividing by ``I_com`` means the reward *also* rises when the robot tucks and reduces its inertia,
  which is exactly the mid-air behaviour a flip needs. Rewarding momentum alone does not do this
  (the same paper measures 4.8 rad/s with a momentum reward against 10.6 rad/s with this one).

MJX computes subtree angular momentum inside ``mjx.subtree_vel``, but only into a private field, so
the quantities are computed explicitly here. :mod:`scripts.test_centroidal` checks them against
MuJoCo's own ``mj_subtreeVel``.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx


def body_world_velocities(model: mjx.Model, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
    """Per-body angular velocity and inertial-frame linear velocity, both in world coordinates.

    ``data.cvel`` holds each body's 6D velocity as ``[angular, linear]``, world-aligned but
    expressed about the centre of mass of that body's kinematic root, so the linear part has to be
    shifted to the body's own inertial frame origin.
    """
    ang = data.cvel[:, :3]
    lin = data.cvel[:, 3:]
    offset = data.xipos - data.subtree_com[model.body_rootid]
    lin = lin - jp.cross(offset, ang)
    return ang, lin


def body_world_inertias(model: mjx.Model, data: mjx.Data) -> jax.Array:
    """Each body's rotational inertia as a world-frame 3x3 matrix: ``R diag(I) R^T``."""
    r = data.ximat.reshape(-1, 3, 3)
    return jp.einsum("bij,bj,bkj->bik", r, model.body_inertia, r)


def centroidal_state(model: mjx.Model, data: mjx.Data):
    """Whole-body centroidal quantities.

    Returns ``(com, v_com, L_com, I_com)``: centre of mass, its velocity, the angular momentum
    about it, and the composite rigid-body inertia about it. The world body (index 0) is excluded,
    as it is massless and static.
    """
    mass = model.body_mass.at[0].set(0.0)
    total_mass = jp.sum(mass)
    ang, lin = body_world_velocities(model, data)
    inertia_w = body_world_inertias(model, data)

    com = jp.sum(mass[:, None] * data.xipos, axis=0) / total_mass
    v_com = jp.sum(mass[:, None] * lin, axis=0) / total_mass

    d = data.xipos - com
    dv = lin - v_com
    # spin of each body about its own centre, plus the orbital term about the system centre
    spin = jp.einsum("bij,bj->bi", inertia_w, ang)
    orbital = jp.cross(d, mass[:, None] * dv)
    l_com = jp.sum(spin + orbital, axis=0)

    # composite inertia: each body's own inertia plus its parallel-axis (Steiner) term
    eye = jp.eye(3)
    steiner = mass[:, None, None] * (
        jp.einsum("b,ij->bij", jp.sum(d * d, axis=1), eye) - jp.einsum("bi,bj->bij", d, d)
    )
    i_com = jp.sum(inertia_w + steiner, axis=0)
    return com, v_com, l_com, i_com


def centroidal_angular_velocity(model: mjx.Model, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
    """``(w_com, L_com)``: centroidal angular velocity and angular momentum, world frame."""
    _, _, l_com, i_com = centroidal_state(model, data)
    # I_com is symmetric positive definite for any body with mass; a small ridge keeps the solve
    # well conditioned if a degenerate model ever makes it singular.
    w_com = jp.linalg.solve(i_com + 1e-9 * jp.eye(3), l_com)
    return w_com, l_com


# ---------------------------------------------------------------------------- numpy reference
def centroidal_state_numpy(model: mujoco.MjModel, data: mujoco.MjData):
    """Same computation on the C-backed structures, for tests and for scripted probes."""
    mass = model.body_mass.copy()
    mass[0] = 0.0
    total = mass.sum()
    ang = data.cvel[:, :3]
    lin = data.cvel[:, 3:] - np.cross(data.xipos - data.subtree_com[model.body_rootid], ang)
    r = data.ximat.reshape(-1, 3, 3)
    inertia_w = np.einsum("bij,bj,bkj->bik", r, model.body_inertia, r)

    com = (mass[:, None] * data.xipos).sum(0) / total
    v_com = (mass[:, None] * lin).sum(0) / total
    d = data.xipos - com
    l_com = (np.einsum("bij,bj->bi", inertia_w, ang) + np.cross(d, mass[:, None] * (lin - v_com))).sum(0)
    steiner = mass[:, None, None] * (
        np.einsum("b,ij->bij", (d * d).sum(1), np.eye(3)) - np.einsum("bi,bj->bij", d, d)
    )
    i_com = (inertia_w + steiner).sum(0)
    return com, v_com, l_com, i_com
