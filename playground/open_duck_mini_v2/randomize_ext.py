"""Domain randomization that looks geoms and bodies up by name.

The upstream :mod:`playground.common.randomize` hard-codes ``FLOOR_GEOM_ID = 0`` and
``TORSO_BODY_ID = 1``; on this model geom 0 is a trunk visual mesh and body 1 is the massless
``base`` body. This module builds a randomizer closure from the compiled MuJoCo model instead,
and optionally randomizes the football's mass, friction and bounciness.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx


def make_randomizer(
    mj_model: mujoco.MjModel,
    floor_friction=(0.5, 1.0),
    frictionloss_scale=(0.9, 1.1),
    armature_scale=(1.0, 1.05),
    mass_scale=(0.9, 1.1),
    torso_com_jitter=0.02,
    torso_extra_mass=(-0.1, 0.1),
    kp_scale=(0.9, 1.1),
    ball_geom: Optional[str] = None,
    ball_mass=(0.010, 0.040),
    ball_friction=(0.4, 1.0),
    ball_bounce=(0.3, 0.8),
) -> Callable[[mjx.Model, jax.Array], Tuple[mjx.Model, mjx.Model]]:
    """Return ``randomization_fn(model, rng) -> (model, in_axes)`` for Brax/Playground."""
    floor_id = mj_model.geom("floor").id
    torso_id = mj_model.body("trunk_assembly").id
    act_dofs = jp.array([mj_model.jnt_dofadr[mj_model.actuator_trnid[a, 0]] for a in range(mj_model.nu)])
    nu = mj_model.nu
    ball_gid = mj_model.geom(ball_geom).id if ball_geom else None
    ball_bid = int(mj_model.geom_bodyid[ball_gid]) if ball_geom else None

    def randomize(model: mjx.Model, rng: jax.Array):
        @jax.vmap
        def rand(rng):
            rng, k = jax.random.split(rng)
            geom_friction = model.geom_friction.at[floor_id, 0].set(
                jax.random.uniform(k, minval=floor_friction[0], maxval=floor_friction[1])
            )
            rng, k = jax.random.split(rng)
            dof_frictionloss = model.dof_frictionloss.at[act_dofs].set(
                model.dof_frictionloss[act_dofs]
                * jax.random.uniform(k, (nu,), minval=frictionloss_scale[0], maxval=frictionloss_scale[1])
            )
            rng, k = jax.random.split(rng)
            dof_armature = model.dof_armature.at[act_dofs].set(
                model.dof_armature[act_dofs]
                * jax.random.uniform(k, (nu,), minval=armature_scale[0], maxval=armature_scale[1])
            )
            rng, k = jax.random.split(rng)
            body_ipos = model.body_ipos.at[torso_id].set(
                model.body_ipos[torso_id]
                + jax.random.uniform(k, (3,), minval=-torso_com_jitter, maxval=torso_com_jitter)
            )
            rng, k = jax.random.split(rng)
            body_mass = model.body_mass * jax.random.uniform(
                k, (model.nbody,), minval=mass_scale[0], maxval=mass_scale[1]
            )
            rng, k = jax.random.split(rng)
            body_mass = body_mass.at[torso_id].set(
                body_mass[torso_id] + jax.random.uniform(k, minval=torso_extra_mass[0], maxval=torso_extra_mass[1])
            )
            rng, k = jax.random.split(rng)
            factor = jax.random.uniform(k, (nu,), minval=kp_scale[0], maxval=kp_scale[1])
            kp = model.actuator_gainprm[:, 0]
            actuator_gainprm = model.actuator_gainprm.at[:, 0].set(kp * factor)
            actuator_biasprm = model.actuator_biasprm.at[:, 1].set(-kp * factor)

            geom_solref = model.geom_solref
            if ball_gid is not None:
                rng, k1, k2, k3 = jax.random.split(rng, 4)
                body_mass = body_mass.at[ball_bid].set(
                    jax.random.uniform(k1, minval=ball_mass[0], maxval=ball_mass[1])
                )
                geom_friction = geom_friction.at[ball_gid, 0].set(
                    jax.random.uniform(k2, minval=ball_friction[0], maxval=ball_friction[1])
                )
                # solref = (timeconst, dampratio): a damping ratio < 1 makes contacts bouncy.
                geom_solref = geom_solref.at[ball_gid, 1].set(
                    jax.random.uniform(k3, minval=ball_bounce[0], maxval=ball_bounce[1])
                )
            return (
                geom_friction, dof_frictionloss, dof_armature, body_ipos, body_mass,
                actuator_gainprm, actuator_biasprm, geom_solref,
            )

        (
            geom_friction, dof_frictionloss, dof_armature, body_ipos, body_mass,
            actuator_gainprm, actuator_biasprm, geom_solref,
        ) = rand(rng)

        fields = {
            "geom_friction": geom_friction,
            "dof_frictionloss": dof_frictionloss,
            "dof_armature": dof_armature,
            "body_ipos": body_ipos,
            "body_mass": body_mass,
            "actuator_gainprm": actuator_gainprm,
            "actuator_biasprm": actuator_biasprm,
            "geom_solref": geom_solref,
        }
        in_axes = jax.tree_util.tree_map(lambda x: None, model)
        in_axes = in_axes.tree_replace({k: 0 for k in fields})
        model = model.tree_replace(fields)
        return model, in_axes

    return randomize
