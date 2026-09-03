"""Backflip task for Open Duck Mini V2.

Episode timeline (control rate 50 Hz, 5 s episodes):

    settle (stand still) -> "go" signal -> crouch + launch -> flight -> touchdown -> hold standing

Rewards are phased on the robot's own state (foot contacts, cumulative rotation), not on a fixed
clock, so the policy decides when to launch.

Rotation is measured on the **whole body**, not the base link: ``rot = -∫ w_com_y dt`` where
``w_com = I_com^-1 L_com`` is the centroidal angular velocity (see
:mod:`playground.common.centroidal`). Rewarding the base gyro instead has a documented degenerate
solution -- the robot flails its limbs against its base, spinning the base while the internal
momenta cancel, so it never actually rotates or takes off (arXiv:2505.12222). With a 0.41 kg head on
a 2.11 kg robot, this one could do exactly that. Dividing momentum by inertia also means the reward
rises when the robot tucks, which is the mid-air behaviour a flip needs.

In flight ``L_com`` is conserved, so rotation reward can only be earned by launching well and
tucking; it cannot be farmed. Once the rotation target is nearly reached the rate reward switches
off and a spin-down penalty on ``||L_com||`` takes over, so the robot arrives at touchdown without
residual spin.

Curriculum (per environment, stored in ``state.info`` so it survives auto-resets):

* ``rotation`` mode ramps the rotation target from 0 (a straight hop) to 2π (full flip).
  Intermediate targets cannot be landed on the feet (angular momentum is conserved in flight),
  so the promotion criterion for those levels is the peak rotation reached; the final level
  requires an upright landing held for ``success.hold_time``.
* ``assist`` mode keeps the 2π target and ramps an external assist wrench on the base
  (lift + backward pitch torque during the launch window) down to zero.

Feasibility knobs: ``actuator.*`` scales and ``max_motor_velocity`` (0 disables the target
rate limit). Identified hardware values: kp 13.37, torque 3.23 N·m, joint damping 0.56,
target rate limit 5.24 rad/s.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from playground.common.centroidal import centroidal_angular_velocity
from playground.common.rewards import cost_action_rate, cost_joint_pos_limits, cost_torques
from playground.open_duck_mini_v2 import constants, duck_base, randomize_ext

BACKFLIP_XML = constants.ROOT_PATH / "xmls" / "scene_backflip.xml"
TWO_PI = 2.0 * np.pi


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=250,
        action_repeat=1,
        action_scale=1.0,
        # Scale each joint's action by its own distance to its limit, so the policy can command a
        # full leg extension from the crouched home pose (a scalar scale cannot: see duck_base).
        action_scale_per_joint=True,
        dof_vel_scale=0.05,
        soft_joint_pos_limit_factor=0.95,
        solver_iterations=4,  # upstream ships 1; landing impulses need a better-solved contact
        solver_ls_iterations=8,
        integrator="implicitfast",  # upstream leaves Euler, which is unstable for stiff servos
        impratio=10.0,  # resolve landing friction rather than letting the feet slide
        friction_cone="pyramidal",
        max_motor_velocity=0.0,  # rad/s target rate limit, 0 = off. Identified servo: 5.24.
        actuator=config_dict.create(
            kp_scale=1.0,
            force_scale=1.0,
            damping_scale=1.0,
            frictionloss_scale=1.0,
            armature_scale=1.0,
        ),
        go_time=[0.4, 0.7],  # s after episode start, uniform
        init_pose_noise=0.05,  # rad, additive on actuated joints
        init_xy_noise=0.02,
        curriculum=config_dict.create(
            mode="rotation",  # "rotation" | "assist"
            num_levels=6,
            start_level=0,
            adaptive=True,
            promote_after=3,  # consecutive successes
            demote_after=6,  # consecutive failures
            assist_force=40.0,  # N, world z, at full assist
            assist_torque=3.0,  # N·m, world -y, at full assist
            assist_duration=0.25,  # s after go
            # Rotation targets as fractions of 2*pi, one per level. Deliberately non-uniform: the
            # last levels sit near a full flip, where an upright landing is geometrically possible,
            # so the policy learns to land before the final level rather than at it.
            rotation_fractions=[0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
            # A level must be landed when its target is this close to a multiple of 2*pi.
            land_required_tol=0.8,  # rad
        ),
        success=config_dict.create(
            rot_tol=0.4,  # rad
            hold_time=0.5,  # s upright after touchdown
            min_upright=0.8,  # z component of the body up-vector
            min_height=0.10,  # m, base height while holding
            min_flight_time=0.08,  # s, hop levels
        ),
        noise_config=config_dict.create(
            level=1.0,
            action_min_delay=0,
            action_max_delay=1,  # exclusive: 1 means no delay
            imu_min_delay=0,
            imu_max_delay=1,
            scales=config_dict.create(
                hip_pos=0.03,
                knee_pos=0.05,
                ankle_pos=0.08,
                joint_vel=2.5,
                gravity=0.05,
                gyro=0.1,
                accelerometer=0.05,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                settle=1.0,
                launch_vel=2.0,
                air_height=6.0,
                rotation_rate=3.0,  # centroidal pitch rate while the target is still ahead
                spin_down=-1.5,  # residual centroidal angular momentum once the target is reached
                touchdown_spin=-2.0,  # one-time penalty for spinning at the moment of touchdown
                land_upright=20.0,
                hold_pose=10.0,
                success=30.0,  # one-time bonus (total, not per step)
                off_axis=-0.2,
                drift=-0.5,
                torques=-2.0e-4,
                action_rate=-0.03,
                joint_limits=-2.0,
                crash=-5.0,  # one-time penalty on head / trunk contact or tipping over
            ),
            hold_pose_sigma=1.0,
            rot_stop_margin=0.9,  # rad before the target at which spin-down takes over from rate
            rate_cap=25.0,  # rad/s; caps the rotation-rate reward so it stays comparable to others
            air_height_scale=0.10,  # m of extra height that gives reward 1
        ),
    )


class Backflip(duck_base.DuckEnvBase):
    """Crouch, launch, rotate 360° backwards, land on both feet and stay standing."""

    def __init__(
        self,
        task: str = "backflip",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
        record_substeps: bool = False,
    ):
        del task  # single scene
        super().__init__(BACKFLIP_XML, config, config_overrides, record_substeps=record_substeps)
        cur = self._config.curriculum
        fractions = list(cur.rotation_fractions)
        self._num_levels = int(cur.num_levels) if cur.mode == "assist" else len(fractions)
        self._rotation_targets = jp.array(fractions) * TWO_PI
        self._hold_steps = int(round(self._config.success.hold_time / self.dt))
        self._assist_steps = int(round(cur.assist_duration / self.dt))
        self.domain_randomizer = randomize_ext.make_randomizer(self.mj_model)

    # ------------------------------------------------------------------ curriculum
    def level_targets(self, level: jax.Array):
        """(target rotation [rad], assist scale [0, 1]) for a curriculum level."""
        level = jp.clip(level, 0, self._num_levels - 1)
        if self._config.curriculum.mode == "assist":
            target = jp.where(level == 0, 0.0, TWO_PI)
            assist = jp.where(
                level == 0, 0.0,
                jp.clip(1.0 - (level - 1) / jp.maximum(self._num_levels - 2, 1), 0.0, 1.0),
            )
        else:
            target = self._rotation_targets[level]
            assist = jp.zeros(())
        return target, assist

    def _requires_landing(self, target: jax.Array) -> jax.Array:
        """True when the target is within tolerance of a whole number of turns (landing feasible)."""
        turns = target / TWO_PI
        dist = jp.abs(turns - jp.round(turns)) * TWO_PI
        return dist < self._config.curriculum.land_required_tol

    # ------------------------------------------------------------------ episodes
    def _sample_episode(self, rng: jax.Array, qpos: jax.Array):
        """Per-episode randomization: initial pose noise and go time."""
        rng, k_pose, k_go, k_xy = jax.random.split(rng, 4)
        noise = jax.random.uniform(
            k_pose, (self.mjx_model.nu,), minval=-self._config.init_pose_noise, maxval=self._config.init_pose_noise
        )
        joints = jp.clip(self.get_actuator_joints_qpos(self._init_q) + noise, self._soft_lowers, self._soft_uppers)
        qpos = self.set_actuator_joints_qpos(joints, qpos)
        a = self._floating_base_qpos_addr
        xy = jax.random.uniform(k_xy, (2,), minval=-self._config.init_xy_noise, maxval=self._config.init_xy_noise)
        qpos = qpos.at[a : a + 2].set(xy)
        go = jax.random.uniform(k_go, minval=self._config.go_time[0], maxval=self._config.go_time[1])
        go_step = jp.round(go / self.dt).astype(jp.int32)
        return rng, qpos, go_step

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, qpos, go_step = self._sample_episode(rng, self._init_q)
        qvel = jp.zeros(self.mjx_model.nv)
        ctrl = self.get_actuator_joints_qpos(qpos)
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=ctrl)

        level = jp.array(int(self._config.curriculum.start_level), dtype=jp.int32)
        target, assist = self.level_targets(level)
        nu = self.mjx_model.nu
        info = {
            "rng": rng,
            "step": jp.array(0, dtype=jp.int32),
            "go_step": go_step,
            "last_act": jp.zeros(nu),
            "last_last_act": jp.zeros(nu),
            "motor_targets": ctrl,
            "action_history": jp.zeros(self._config.noise_config.action_max_delay * nu),
            "imu_history": jp.zeros(self._config.noise_config.imu_max_delay * 3),
            "last_contact": jp.zeros(2, dtype=bool),
            # trick bookkeeping
            "rot": jp.zeros(()),
            "peak_rot": jp.zeros(()),
            "launched": jp.array(False),
            "landed": jp.array(False),
            "air_steps": jp.array(0, dtype=jp.int32),
            "ground_steps": jp.array(0, dtype=jp.int32),
            "flight_time": jp.zeros(()),
            "max_height": jp.zeros(()),
            "upright_steps": jp.array(0, dtype=jp.int32),
            "success": jp.array(False),
            # curriculum (persists across auto-resets)
            "level": level,
            "target_rot": target,
            "assist": assist,
            "successes": jp.array(0, dtype=jp.int32),
            "failures": jp.array(0, dtype=jp.int32),
        }
        if self._record_substeps:
            info["substep_qpos"] = jp.tile(qpos[None], (self.n_substeps, 1))

        metrics = self.reward_metrics_init()
        metrics.update({
            "trick/level": jp.zeros(()),
            "trick/target_rot": jp.zeros(()),
            "trick/peak_rot": jp.zeros(()),
            "trick/flight_time": jp.zeros(()),
            "trick/max_height": jp.zeros(()),
            "trick/success": jp.zeros(()),
            "trick/crash": jp.zeros(()),
        })
        contact = self.feet_contact(data)
        obs = self._get_obs(data, info, contact)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = state.info
        data = state.data
        cfg = self._config

        # --- re-randomize on the first step of an episode (the auto-reset wrapper restores the
        # very first state, so per-episode variety has to be injected here).
        respawn = info["step"] == 0
        info["rng"], qpos_new, go_new = self._sample_episode(info["rng"], self._init_q)
        target, assist = self.level_targets(info["level"])
        qpos = jp.where(respawn, qpos_new, data.qpos)
        qvel = jp.where(respawn, jp.zeros_like(data.qvel), data.qvel)
        data = data.replace(qpos=qpos, qvel=qvel)
        info["go_step"] = jp.where(respawn, go_new, info["go_step"])
        info["target_rot"] = jp.where(respawn, target, info["target_rot"])
        info["assist"] = jp.where(respawn, assist, info["assist"])
        info["motor_targets"] = jp.where(respawn, self.get_actuator_joints_qpos(qpos), info["motor_targets"])

        # --- action pipeline
        info["rng"], k_delay = jax.random.split(info["rng"])
        act_delayed = self.delayed_action(info, action, k_delay)
        motor_targets = self.motor_targets_from_action(info, act_delayed)
        info["motor_targets"] = motor_targets

        # --- assist wrench (curriculum mode "assist")
        step = info["step"]
        after_go = step >= info["go_step"]
        in_assist = after_go & (step < info["go_step"] + self._assist_steps)
        cur = cfg.curriculum
        wrench = jp.array([0.0, 0.0, cur.assist_force, 0.0, -cur.assist_torque, 0.0]) * info["assist"] * in_assist
        xfrc = jp.zeros_like(data.xfrc_applied).at[self._base_body_id].set(wrench)
        data = data.replace(xfrc_applied=xfrc)

        # Probe head/trunk floor contact at every sub-step: a fast crash can begin and end within
        # one control step, and would otherwise go undetected.
        crash_probe = lambda d: jp.stack(self.body_floor_contact(d)).astype(jp.float32)
        data, crash_flags = self.physics_step(data, motor_targets, info, probe_fn=crash_probe)

        # --- phase bookkeeping
        contact = self.feet_contact(data)
        on_ground = contact.any()
        # A diverging environment must not spread NaN into rewards, episode metrics or (worst of all)
        # observations: Brax's running observation statistics would take the NaN permanently and kill
        # the whole run. Physics reads are sanitised once, here; termination still fires on the raw
        # NaN check below.
        nan_guard = lambda x: jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        gyro = nan_guard(self.get_gyro(data))
        w_com_raw, l_com_raw = centroidal_angular_velocity(self.mjx_model, data)
        w_com, l_com = nan_guard(w_com_raw), nan_guard(l_com_raw)
        # backflip = rotation about the body -y axis, so the useful rate is -w_com_y
        pitch_rate = -w_com[1]
        up = nan_guard(self.get_gravity(data))  # world z-axis of the body (upvector sensor)
        height = nan_guard(self.base_height(data))
        t_since_go = jp.clip((step - info["go_step"]).astype(jp.float32) * self.dt, 0.0, 10.0)

        info["air_steps"] = jp.where(on_ground, 0, info["air_steps"] + 1)
        info["ground_steps"] = jp.where(on_ground, info["ground_steps"] + 1, 0)
        launched = info["launched"] | (after_go & (info["air_steps"] >= 2))
        landed = info["landed"] | (info["launched"] & on_ground)  # touchdown after flight
        touchdown = landed & ~info["landed"]  # the single step on which the feet come back down
        in_flight = launched & ~landed
        info["flight_time"] = info["flight_time"] + self.dt * in_flight
        info["max_height"] = jp.maximum(info["max_height"], height * in_flight)
        info["rot"] = info["rot"] + pitch_rate * self.dt * after_go
        info["peak_rot"] = jp.maximum(info["peak_rot"], info["rot"])
        info["launched"], info["landed"] = launched, landed

        abs_err = jp.abs(info["target_rot"] - info["rot"])
        in_tol = abs_err < cfg.success.rot_tol
        # While the target is still ahead, reward rotation rate; once it is nearly reached, switch
        # to shedding angular momentum so the robot is not still spinning when it lands.
        target_ahead = info["rot"] < info["target_rot"] - cfg.reward_config.rot_stop_margin
        upright = jp.clip(up[2], 0.0, 1.0)

        head_hit, trunk_hit = crash_flags[0] > 0.5, crash_flags[1] > 0.5
        tipped = on_ground & (up[2] < 0.2) & (info["ground_steps"] >= 5)
        crash = head_hit | trunk_hit | tipped
        nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        done = crash | nan

        holding = landed & in_tol & (up[2] > cfg.success.min_upright) & (height > cfg.success.min_height)
        info["upright_steps"] = jp.where(holding, info["upright_steps"] + 1, 0)
        needs_landing = self._requires_landing(info["target_rot"]) | (cfg.curriculum.mode == "assist")
        landing_success = (info["upright_steps"] >= self._hold_steps) & (
            info["flight_time"] >= cfg.success.min_flight_time
        )
        peak_success = (
            launched
            & (info["flight_time"] >= cfg.success.min_flight_time)
            & (info["peak_rot"] >= info["target_rot"] - cfg.success.rot_tol)
        )
        success_now = jp.where(needs_landing, landing_success, peak_success | landing_success)
        new_success = success_now & ~info["success"]
        info["success"] = info["success"] | success_now

        obs = self._get_obs(data, info, contact)

        # --- rewards
        joints = nan_guard(self.get_actuator_joints_qpos(data.qpos))
        joint_vel = nan_guard(self.get_actuator_joints_qvel(data.qvel))
        global_linvel = nan_guard(self.get_global_linvel(data))
        pose_err = jp.sum(jp.square(joints - self._default_actuator))
        rewards = {
            "settle": (~after_go) * upright * jp.exp(-pose_err / cfg.reward_config.hold_pose_sigma),
            "launch_vel": (after_go & ~launched & (t_since_go < 0.6)) * jp.clip(global_linvel[2], 0.0, 3.0),
            "air_height": in_flight * jp.clip((height - self._home_base_height) / cfg.reward_config.air_height_scale, 0.0, 3.0),
            # Centroidal pitch rate, rewarded only in flight and only while the target is ahead.
            # Bounded below so a wrong-way spin costs a little without dominating, and capped above
            # so it stays comparable to the other terms.
            "rotation_rate": in_flight * target_ahead * jp.clip(
                pitch_rate, -0.1, cfg.reward_config.rate_cap
            ),
            # Shed angular momentum once the rotation is nearly complete, and specifically at the
            # instant of touchdown, so the robot does not land mid-spin.
            "spin_down": in_flight * (~target_ahead) * jp.linalg.norm(l_com),
            "touchdown_spin": touchdown * jp.linalg.norm(l_com) / self.dt,
            "land_upright": landed * in_tol * upright**2 * jp.clip((height - 0.5 * self._home_base_height) / (0.5 * self._home_base_height), 0.0, 1.0),
            "hold_pose": landed * in_tol * upright * jp.exp(-pose_err / cfg.reward_config.hold_pose_sigma),
            "success": new_success / self.dt,
            # Off-axis spin measured on the whole body too, so it cannot be hidden by limb motion.
            "off_axis": after_go * (jp.square(w_com[0]) + jp.square(w_com[2])),
            "drift": landed * jp.sum(jp.square(global_linvel[:2])),
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "joint_limits": cost_joint_pos_limits(joints, self._soft_lowers, self._soft_uppers),
            "crash": crash / self.dt,
        }
        total = self.scale_rewards(rewards, state.metrics)
        reward = jp.clip(jp.nan_to_num(total * self.dt), -100.0, 100.0)

        # --- episode end + curriculum
        episode_over = done | (step + 1 >= cfg.episode_length)
        succ = info["success"]
        successes = jp.where(episode_over, jp.where(succ, info["successes"] + 1, 0), info["successes"])
        failures = jp.where(episode_over, jp.where(succ, 0, info["failures"] + 1), info["failures"])
        adaptive = bool(cur.adaptive)
        promote = adaptive & episode_over & (successes >= cur.promote_after)
        demote = adaptive & episode_over & (failures >= cur.demote_after)
        info["level"] = jp.clip(info["level"] + promote.astype(jp.int32) - demote.astype(jp.int32), 0, self._num_levels - 1)
        info["successes"] = jp.where(promote, 0, successes)
        info["failures"] = jp.where(demote, 0, failures)

        metrics = state.metrics
        metrics["trick/level"] = jp.where(episode_over, info["level"].astype(jp.float32), 0.0)
        metrics["trick/target_rot"] = jp.where(episode_over, info["target_rot"], 0.0)
        metrics["trick/peak_rot"] = jp.where(episode_over, info["peak_rot"], 0.0)
        metrics["trick/flight_time"] = jp.where(episode_over, info["flight_time"], 0.0)
        metrics["trick/max_height"] = jp.where(episode_over, info["max_height"], 0.0)
        metrics["trick/success"] = jp.where(episode_over, succ.astype(jp.float32), 0.0)
        metrics["trick/crash"] = crash.astype(jp.float32)

        # per-episode fields; ``step`` 0 triggers the respawn on the next call
        info["step"] = jp.where(episode_over, 0, step + 1)
        for k in ("rot", "peak_rot", "flight_time", "max_height"):
            info[k] = jp.where(episode_over, 0.0, info[k])
        for k in ("launched", "landed", "success"):
            info[k] = jp.where(episode_over, False, info[k])
        for k in ("air_steps", "ground_steps", "upright_steps"):
            info[k] = jp.where(episode_over, 0, info[k])
        info["last_last_act"] = jp.where(episode_over, 0.0, info["last_act"])
        info["last_act"] = jp.where(episode_over, 0.0, action)
        info["last_contact"] = contact

        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(jp.float32))

    # ------------------------------------------------------------------ observations
    def _get_obs(self, data: mjx.Data, info: Dict[str, Any], contact: jax.Array) -> mjx_env.Observation:
        cfg = self._config
        scales = cfg.noise_config.scales
        gyro = self.get_gyro(data)
        accel = self.get_accelerometer(data)
        gravity = self.body_gravity(data)

        info["rng"], k1, k2, k3, k4, k5, k6 = jax.random.split(info["rng"], 7)
        noisy_gyro = self.noisy(k1, gyro, scales.gyro)
        noisy_accel = self.noisy(k2, accel, scales.accelerometer)
        noisy_gravity = self.noisy(k3, gravity, scales.gravity)
        imu_history = jp.roll(info["imu_history"], 3).at[:3].set(noisy_gravity)
        info["imu_history"] = imu_history
        imu_idx = jax.random.randint(
            k4, (1,), minval=cfg.noise_config.imu_min_delay, maxval=cfg.noise_config.imu_max_delay
        )
        noisy_gravity = imu_history.reshape((-1, 3))[imu_idx[0]]

        joint_angles = self.joint_angles_with_backlash(data)
        joint_vel = self.get_actuator_joints_qvel(data.qvel)
        noisy_joint_angles = self.noisy(k5, joint_angles, self._qpos_noise_scale)
        noisy_joint_vel = self.noisy(k6, joint_vel, scales.joint_vel)

        step = info["step"]
        after_go = (step >= info["go_step"]).astype(jp.float32)
        t_since_go = jp.clip((step - info["go_step"]).astype(jp.float32) * self.dt, 0.0, 3.0)
        phase = jp.array([
            after_go,
            t_since_go,
            info["rot"] / TWO_PI,
            info["target_rot"] / TWO_PI,
            info["assist"],
            info["launched"].astype(jp.float32),
            info["landed"].astype(jp.float32),
        ])

        state = jp.hstack([
            noisy_gyro,  # 3
            noisy_gravity,  # 3
            noisy_accel,  # 3
            noisy_joint_angles - self._default_actuator,  # 14
            noisy_joint_vel * cfg.dof_vel_scale,  # 14
            info["last_act"],  # 14
            phase,  # 7
            contact.astype(jp.float32),  # 2
        ])

        feet_vel = data.sensordata[self._foot_linvel_sensor_adr].ravel()
        privileged_state = jp.hstack([
            state,
            gyro,
            gravity,
            self.get_local_linvel(data),
            self.get_global_linvel(data),
            self.get_global_angvel(data),
            joint_angles - self._default_actuator,
            joint_vel,
            self.base_height(data),
            data.actuator_force,
            feet_vel,
            info["flight_time"],
            info["level"].astype(jp.float32) / max(self._num_levels - 1, 1),
        ])
        finite = lambda x: jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return {"state": finite(state), "privileged_state": finite(privileged_state)}
