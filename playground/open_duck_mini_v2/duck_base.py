"""Shared base for the acrobatic / ball tasks.

Mirrors the bookkeeping of the upstream :class:`OpenDuckMiniV2Env` but:

* loads scenes through :mod:`xml_utils` (patched robot with collision primitives),
* can scale servo strength / joint dynamics for feasibility studies,
* tolerates extra free joints in the scene (the football) when classifying joints,
* can record every physics sub-step of a control step (smooth slow-motion videos),
* exposes ``model_assets`` for rscope.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from etils import epath
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from playground.open_duck_mini_v2 import base as odm_base
from playground.open_duck_mini_v2 import constants, xml_utils

_FREE_JOINT = int(mujoco.mjtJoint.mjJNT_FREE)


def step_recording_substeps(
    model: mjx.Model, data: mjx.Data, ctrl: jax.Array, n_substeps: int
) -> Tuple[mjx.Data, jax.Array]:
    """Like ``mjx_env.step`` but also returns ``qpos`` after every sub-step."""

    def single_step(d, _):
        d = d.replace(ctrl=ctrl)
        d = mjx.step(model, d)
        return d, d.qpos

    return jax.lax.scan(single_step, data, (), n_substeps)


class DuckEnvBase(odm_base.OpenDuckMiniV2Env):
    """Base class used by the backflip and football environments."""

    ROBOT_FREEJOINT = "floating_base"

    def __init__(
        self,
        xml_path: epath.Path,
        config: config_dict.ConfigDict,
        config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
        record_substeps: bool = False,
    ) -> None:
        # Deliberately skip OpenDuckMiniV2Env.__init__: it hard-codes the upstream asset set.
        mjx_env.MjxEnv.__init__(self, config, config_overrides)
        self._record_substeps = record_substeps
        self._xml_path = epath.Path(xml_path).as_posix()
        self._model_assets = xml_utils.get_assets()
        self._mj_model = mujoco.MjModel.from_xml_string(
            epath.Path(xml_path).read_text(), assets=self._model_assets
        )
        self._mj_model.opt.timestep = self.sim_dt
        # The upstream robot XML ships solver iterations=1 / ls_iterations=5, tuned for cheap
        # walking rollouts. Acrobatics generate much larger contact impulses at touchdown, where
        # an under-solved contact can diverge into NaN, so these are configurable per task.
        if "solver_iterations" in self._config:
            self._mj_model.opt.iterations = int(self._config.solver_iterations)
        if "solver_ls_iterations" in self._config:
            self._mj_model.opt.ls_iterations = int(self._config.solver_ls_iterations)
        # Joint damping plus a stiff position servo is exactly the regime where an explicit Euler
        # step goes unstable; implicitfast integrates the velocity-dependent terms implicitly and is
        # MuJoCo's recommendation for damped articulated systems.
        if "integrator" in self._config:
            self._mj_model.opt.integrator = {
                "euler": mujoco.mjtIntegrator.mjINT_EULER,
                "rk4": mujoco.mjtIntegrator.mjINT_RK4,
                "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
                "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            }[str(self._config.integrator).lower()]
        # impratio trades sliding against penetration; landings need friction resolved well.
        if "impratio" in self._config:
            self._mj_model.opt.impratio = float(self._config.impratio)
        if "friction_cone" in self._config:
            self._mj_model.opt.cone = {
                "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
            }[str(self._config.friction_cone).lower()]
        self._mj_model.vis.global_.offwidth = 1920
        self._mj_model.vis.global_.offheight = 1080

        act = self._config.get("actuator", None)
        if act is not None:
            xml_utils.apply_actuator_scales(
                self._mj_model,
                kp_scale=float(act.get("kp_scale", 1.0)),
                force_scale=float(act.get("force_scale", 1.0)),
                damping_scale=float(act.get("damping_scale", 1.0)),
                frictionloss_scale=float(act.get("frictionloss_scale", 1.0)),
                armature_scale=float(act.get("armature_scale", 1.0)),
            )
        self._mjx_model = mjx.put_model(self._mj_model)

        m = self._mj_model
        self.floating_base_name = self.ROBOT_FREEJOINT
        self.free_joint_names = [m.jnt(k).name for k in range(m.njnt) if m.jnt_type[k] == _FREE_JOINT]
        self.actuator_names = [m.actuator(k).name for k in range(m.nu)]
        self.joint_names = [m.jnt(k).name for k in range(m.njnt)]
        self.backlash_joint_names = [
            j for j in self.joint_names
            if j not in self.actuator_names and j not in self.free_joint_names
        ]
        self.all_joint_ids = [self.get_joint_id_from_name(n) for n in self.joint_names]
        self.all_joint_qpos_addr = [self.get_joint_addr_from_name(n) for n in self.joint_names]
        self.actuator_joint_ids = [self.get_joint_id_from_name(n) for n in self.actuator_names]
        self.actuator_joint_qpos_addr = [self.get_joint_addr_from_name(n) for n in self.actuator_names]
        self.backlash_joint_ids = [self.get_joint_id_from_name(n) for n in self.backlash_joint_names]
        self.backlash_joint_qpos_addr = [self.get_joint_addr_from_name(n) for n in self.backlash_joint_names]
        self.all_qvel_addr = jp.array([m.jnt_dofadr[j] for j in self.all_joint_ids])
        self.actuator_qvel_addr = jp.array([m.jnt_dofadr[j] for j in self.actuator_joint_ids])
        self.actuator_joint_dict = {n: self.get_joint_id_from_name(n) for n in self.actuator_names}

        self._floating_base_id = m.joint(self.floating_base_name).id
        self._floating_base_qpos_addr = int(m.jnt_qposadr[self._floating_base_id])
        self._floating_base_qvel_addr = int(m.jnt_dofadr[self._floating_base_id])
        self.all_joint_no_backlash_ids = sorted(self.actuator_joint_ids + [self._floating_base_id])
        self.backlash_idx_to_add = [
            i for i, n in enumerate(self.actuator_names) if n + "_backlash" not in self.backlash_joint_names
        ]

        # Frequently used ids.
        self._base_body_id = m.body("base").id
        self._torso_body_id = m.body(constants.ROOT_BODY).id
        self._imu_site_id = m.site("imu").id
        self._floor_geom_id = m.geom("floor").id
        self._feet_geom_id = np.array([m.geom(n).id for n in constants.FEET_GEOMS])
        self._feet_site_id = np.array([m.site(n).id for n in constants.FEET_SITES])
        self._head_geom_id = m.geom(xml_utils.HEAD_GEOM).id
        self._trunk_geom_id = m.geom(xml_utils.TRUNK_GEOM).id
        self._init_q = jp.array(m.keyframe("home").qpos)
        self._default_actuator = jp.array(m.keyframe("home").ctrl)
        self._home_base_height = float(m.keyframe("home").qpos[self._floating_base_qpos_addr + 2])

        lowers, uppers = m.jnt_range[np.array(self.actuator_joint_ids)].T
        c, r = (lowers + uppers) / 2, uppers - lowers
        f = self._config.soft_joint_pos_limit_factor
        self._soft_lowers = jp.array(c - 0.5 * r * f)
        self._soft_uppers = jp.array(c + 0.5 * r * f)

        # Action -> motor target scaling. The home pose is deeply crouched (knee 1.37 rad), so a
        # single scalar scale cannot reach full leg extension: with action_scale 0.5 the knee target
        # never gets below 0.87 rad and the robot physically cannot launch. With per-joint scaling
        # each joint's action_scale is its own distance to the farther limit, so action 0 is still
        # the home pose but action +-1 reaches that joint's limit.
        home = np.array(m.keyframe("home").ctrl)
        reach = np.maximum(np.abs(uppers - home), np.abs(home - lowers))
        if self._config.get("action_scale_per_joint", False):
            self._action_scale = jp.array(self._config.action_scale * reach)
        else:
            self._action_scale = jp.array(float(self._config.action_scale) * np.ones_like(reach))
        self._joint_reach = jp.array(reach)

        foot_linvel_sensor_adr = []
        for site in constants.FEET_SITES:
            sid = m.sensor(f"{site}_global_linvel").id
            adr, dim = m.sensor_adr[sid], m.sensor_dim[sid]
            foot_linvel_sensor_adr.append(list(range(adr, adr + dim)))
        self._foot_linvel_sensor_adr = jp.array(foot_linvel_sensor_adr)

        qpos_noise_scale = np.zeros(m.nu)
        scales = self._config.noise_config.scales
        for i, n in enumerate(self.actuator_names):
            if "_hip" in n:
                qpos_noise_scale[i] = scales.hip_pos
            elif "_knee" in n:
                qpos_noise_scale[i] = scales.knee_pos
            elif "_ankle" in n:
                qpos_noise_scale[i] = scales.ankle_pos
            else:  # head joints
                qpos_noise_scale[i] = scales.hip_pos
        self._qpos_noise_scale = jp.array(qpos_noise_scale)

    # ------------------------------------------------------------------ accessors
    @property
    def model_assets(self) -> Dict[str, bytes]:
        return self._model_assets

    @property
    def home_base_height(self) -> float:
        return self._home_base_height

    @property
    def record_substeps(self) -> bool:
        return self._record_substeps

    # ------------------------------------------------------------------ helpers
    def physics_step(
        self,
        data: mjx.Data,
        ctrl: jax.Array,
        info: Dict[str, Any],
        probe_fn: Optional[Any] = None,
    ):
        """Advance one control step.

        Records sub-step qpos into ``info`` when enabled. If ``probe_fn`` is given it is evaluated
        at every physics sub-step and the elementwise maximum is returned alongside the new data.

        This matters for contact detection. A control step is ten physics steps, and a fast-moving
        foot can strike the ball and separate again within them, so checking contacts only on the
        final sub-step silently misses most real hits. The same applies to a head or torso grazing
        the floor during a fall.
        """
        n = self.n_substeps
        record = self._record_substeps

        if probe_fn is None and not record:
            return mjx_env.step(self.mjx_model, data, ctrl, n), None

        probe_init = None if probe_fn is None else jp.zeros_like(probe_fn(data), dtype=jp.float32)

        def single_step(carry, _):
            d, acc = carry
            d = d.replace(ctrl=ctrl)
            d = mjx.step(self.mjx_model, d)
            if probe_fn is not None:
                acc = jp.maximum(acc, probe_fn(d).astype(jp.float32))
            return (d, acc), d.qpos

        (data, probe), qpos_hist = jax.lax.scan(single_step, (data, probe_init), (), n)
        if record:
            info["substep_qpos"] = qpos_hist
        return data, probe

    def feet_contact(self, data: mjx.Data) -> jax.Array:
        from mujoco_playground._src.collision import geoms_colliding

        return jp.array([geoms_colliding(data, g, self._floor_geom_id) for g in self._feet_geom_id])

    def body_floor_contact(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        from mujoco_playground._src.collision import geoms_colliding

        head = geoms_colliding(data, self._head_geom_id, self._floor_geom_id)
        trunk = geoms_colliding(data, self._trunk_geom_id, self._floor_geom_id)
        return head, trunk

    def base_height(self, data: mjx.Data) -> jax.Array:
        return data.qpos[self._floating_base_qpos_addr + 2]

    def base_quat(self, data: mjx.Data) -> jax.Array:
        a = self._floating_base_qpos_addr
        return data.qpos[a + 3 : a + 7]

    def body_gravity(self, data: mjx.Data) -> jax.Array:
        """Gravity direction expressed in the IMU frame (the classic 'projected gravity')."""
        return data.site_xmat[self._imu_site_id].T @ jp.array([0.0, 0.0, -1.0])

    def delayed_action(self, info: Dict[str, Any], action: jax.Array, rng: jax.Array) -> jax.Array:
        """Upstream-style random action delay (max delay is exclusive)."""
        nu = self.mjx_model.nu
        history = jp.roll(info["action_history"], nu).at[:nu].set(action)
        info["action_history"] = history
        idx = jax.random.randint(
            rng, (1,),
            minval=self._config.noise_config.action_min_delay,
            maxval=self._config.noise_config.action_max_delay,
        )
        return history.reshape((-1, nu))[idx[0]]

    def motor_targets_from_action(self, info: Dict[str, Any], action: jax.Array) -> jax.Array:
        targets = self._default_actuator + action * self._action_scale
        max_vel = float(self._config.max_motor_velocity)
        if max_vel > 0.0:
            prev = info["motor_targets"]
            targets = jp.clip(targets, prev - max_vel * self.dt, prev + max_vel * self.dt)
        return targets

    def noisy(self, rng: jax.Array, x: jax.Array, scale) -> jax.Array:
        level = self._config.noise_config.level
        return x + (2.0 * jax.random.uniform(rng, shape=x.shape) - 1.0) * level * scale

    def joint_angles_with_backlash(self, data: mjx.Data) -> jax.Array:
        joint_angles = self.get_actuator_joints_qpos(data.qpos)
        backlash = self.get_actuator_backlash_qpos(data.qpos)
        for i in self.backlash_idx_to_add:
            backlash = jp.insert(backlash, i, 0)
        return joint_angles + backlash

    def reward_metrics_init(self) -> Dict[str, jax.Array]:
        metrics = {}
        for k, v in self._config.reward_config.scales.items():
            if v > 0:
                metrics[f"reward/{k}"] = jp.zeros(())
            elif v < 0:
                metrics[f"cost/{k}"] = jp.zeros(())
        return metrics

    def scale_rewards(self, rewards: Dict[str, jax.Array], metrics: Dict[str, jax.Array]) -> jax.Array:
        """Sum scaled reward terms and record them. Every term is NaN-guarded: a single diverging
        environment would otherwise turn the whole batch's mean reward into NaN."""
        scales = self._config.reward_config.scales
        total = jp.zeros(())
        for k, v in rewards.items():
            s = float(scales[k])
            if s == 0.0:
                continue
            v = jp.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            rewards[k] = v
            total = total + s * v
            if s > 0:
                metrics[f"reward/{k}"] = s * v
            else:
                metrics[f"cost/{k}"] = -s * v
        return total
