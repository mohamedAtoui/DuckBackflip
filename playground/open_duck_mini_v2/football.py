"""Football freestyle task for Open Duck Mini V2.

Stages, selected with ``--task``:

``touch``      reach out and make contact with the ball using a foot
``kick``       strike the ball so it travels along a commanded heading
``juggle``     keep-ups: repeated foot contacts that keep the ball off the ground
``headstall``  balance the ball on the head
``dribble``    move the ball along a heading while keeping it within reach

All stages share observation and action shapes, so each can warm-start from the previous one's
checkpoint (``--restore_checkpoint_path``).

A scope note that matters for cost. ``touch``, ``kick``, ``juggle`` and ``headstall`` are performed
from a standing base: the ball is spawned within reach and the robot only has to shift weight and
swing a leg or lean. ``dribble`` genuinely requires walking, which upstream trains for 150-300M
steps on its own, so that stage is expected to be warm-started from a locomotion policy rather than
learned from scratch.

Reward design follows the lessons from the backflip task in this repo:

* nothing unbounded, so a runaway state cannot swamp every other term;
* no term that can be farmed by oscillating (rewards are on ball state, which the robot only
  influences through contact, or are one-time events);
* every physics read is NaN-guarded, so one diverging environment cannot poison a batch.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.collision import geoms_colliding

from playground.common.rewards import cost_action_rate, cost_joint_pos_limits, cost_torques
from playground.open_duck_mini_v2 import constants, duck_base, randomize_ext, xml_utils

FOOTBALL_XML = constants.ROOT_PATH / "xmls" / "scene_football.xml"
STAGES = ("touch", "kick", "juggle", "headstall", "dribble")


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=250,
        action_repeat=1,
        action_scale=0.5,
        action_scale_per_joint=True,
        dof_vel_scale=0.05,
        soft_joint_pos_limit_factor=0.95,
        max_motor_velocity=40.0,  # rad/s target slew limit; keeps commands physically reachable
        solver_iterations=4,
        solver_ls_iterations=8,
        integrator="implicitfast",
        impratio=10.0,
        friction_cone="pyramidal",
        actuator=config_dict.create(
            kp_scale=1.0,
            force_scale=1.0,
            damping_scale=1.0,
            frictionloss_scale=1.0,
            armature_scale=1.0,
        ),
        stage="kick",
        init_pose_noise=0.05,
        # Ball spawn, in the robot's yaw frame: forward, lateral, height. Kept inside the foot's
        # actual reach: the foot box front edge only gets to x = 0.125 m at full hip swing while
        # standing, so spawning further out simply makes the ball untouchable.
        ball_spawn_x=[0.05, 0.13],
        ball_spawn_y=[-0.12, 0.12],
        ball_spawn_z=[0.03, 0.03],
        ball_spawn_speed=0.0,  # m/s of random initial ball velocity
        headstall_spawn_z=[0.02, 0.06],  # height above the top of the head to drop the ball from
        juggle_spawn_z=[0.18, 0.26],
        juggle_spawn_forward=0.075,  # m ahead of the foot centre, clear of the trunk and thighs
        reach_radius=0.55,  # ball beyond this for too long ends the episode
        lost_ball_steps=60,
        juggle_min_height=0.08,  # ball must rise above this for a touch to count as a keep-up
        curriculum=config_dict.create(  # kept for interface parity with the runner
            num_levels=1,
            start_level=0,
            adaptive=False,
        ),
        noise_config=config_dict.create(
            level=1.0,
            action_min_delay=0,
            action_max_delay=1,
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
                ball_pos=0.01,
                ball_vel=0.1,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                upright=2.0,
                stay_up=1.0,
                approach=3.0,  # foot closer to the ball
                touch=15.0,  # one-time, each new foot-ball contact
                kick_speed=6.0,  # ball speed along the commanded heading
                ball_height=6.0,  # ball off the ground (juggle)
                juggle=40.0,  # one-time, each successful keep-up
                headstall=8.0,  # ball resting on the head
                dribble=4.0,  # ball progress along the heading, staying in reach
                ball_floor=-15.0,  # one-time; must outweigh what re-kicking off the floor pays
                posture=-0.5,
                torques=-2.0e-4,
                action_rate=-0.03,
                joint_limits=-2.0,
                fall=-25.0,  # must outweigh what a lunge-and-topple can collect on the way down
            ),
            approach_sigma=0.05,
            speed_cap=1.5,  # m/s, caps the kick reward
            height_cap=0.30,  # m, caps the ball-height reward
        ),
    )


class Football(duck_base.DuckEnvBase):
    """Ball skills: touch, kick, keep-ups, head stall, dribble."""

    def __init__(
        self,
        task: str = "kick",
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, float, list[Any]]]] = None,
        record_substeps: bool = False,
    ):
        overrides = dict(config_overrides or {})
        if task in STAGES:
            overrides.setdefault("stage", task)
        super().__init__(FOOTBALL_XML, config, overrides or None, record_substeps=record_substeps)
        self.stage = str(self._config.stage)
        if self.stage not in STAGES:
            raise ValueError(f"unknown football stage {self.stage!r}, choose from {STAGES}")

        m = self._mj_model
        self._ball_body_id = m.body("ball").id
        self._ball_geom_id = m.geom("ball").id
        self._ball_qpos_addr = int(m.jnt_qposadr[m.joint("ball_free").id])
        self._ball_qvel_addr = int(m.jnt_dofadr[m.joint("ball_free").id])
        self._ball_radius = float(m.geom_size[self._ball_geom_id][0])
        self._foot_box_ids = np.array([m.geom(n).id for n in xml_utils.FOOT_GEOMS])
        self._shin_ids = np.array([m.geom(n).id for n in xml_utils.SHIN_GEOMS])
        self._head_geom_id = m.geom(xml_utils.HEAD_GEOM).id
        self._head_site_id = m.site("head").id
        # World position of the head at the home pose. site("head").pos is a body-frame offset, so
        # using it directly drops the ball in front of the head instead of onto it.
        import mujoco as _mj

        _d = _mj.MjData(m)
        _mj.mj_resetDataKeyframe(m, _d, 0)
        _mj.mj_forward(m, _d)
        self._head_home_pos = np.array(_d.site_xpos[self._head_site_id])
        # Top of the head *collision sphere*, plus the ball's radius, so a dropped ball starts
        # resting above the head rather than inside it. The head site sits elsewhere on the head,
        # so deriving this from the site put the ball 1.2 cm inside the sphere.
        head_geom_pos = np.array(_d.geom_xpos[self._head_geom_id])
        self._head_sphere_top = float(head_geom_pos[2] + m.geom_size[self._head_geom_id][0])
        self._head_home_pos = np.array([head_geom_pos[0], head_geom_pos[1], self._head_home_pos[2]])
        # Home world positions of the foot boxes, used to drop the ball onto a foot for keep-ups.
        self._foot_home_pos = np.array([_d.geom_xpos[g] for g in self._foot_box_ids])
        self.domain_randomizer = randomize_ext.make_randomizer(m, ball_geom="ball")

    # ------------------------------------------------------------------ ball helpers
    def ball_pos(self, data: mjx.Data) -> jax.Array:
        return data.qpos[self._ball_qpos_addr : self._ball_qpos_addr + 3]

    def ball_vel(self, data: mjx.Data) -> jax.Array:
        return data.qvel[self._ball_qvel_addr : self._ball_qvel_addr + 3]

    def set_ball(self, qpos: jax.Array, qvel: jax.Array, pos: jax.Array, vel: jax.Array):
        a, v = self._ball_qpos_addr, self._ball_qvel_addr
        qpos = qpos.at[a : a + 3].set(pos).at[a + 3 : a + 7].set(jp.array([1.0, 0.0, 0.0, 0.0]))
        qvel = qvel.at[v : v + 6].set(jp.concatenate([vel, jp.zeros(3)]))
        return qpos, qvel

    def yaw_frame(self, data: mjx.Data):
        """Unit forward and left vectors of the robot's heading, projected onto the ground."""
        quat = self.base_quat(data)
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        fwd = jp.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 0.0])
        fwd = fwd / jp.maximum(jp.linalg.norm(fwd), 1e-6)
        left = jp.array([-fwd[1], fwd[0], 0.0])
        return fwd, left

    def ball_in_robot_frame(self, data: mjx.Data):
        """Ball position and velocity relative to the robot, expressed in its yaw frame."""
        fwd, left = self.yaw_frame(data)
        a = self._floating_base_qpos_addr
        rel = self.ball_pos(data) - data.qpos[a : a + 3]
        vel = self.ball_vel(data) - self.get_global_linvel(data)
        to_local = lambda v: jp.array([jp.dot(v, fwd), jp.dot(v, left), v[2]])
        return to_local(rel), to_local(vel)

    def foot_ball_contact(self, data: mjx.Data) -> jax.Array:
        return jp.array([geoms_colliding(data, g, self._ball_geom_id) for g in self._foot_box_ids])

    def leg_ball_contact(self, data: mjx.Data) -> jax.Array:
        return jp.array([geoms_colliding(data, g, self._ball_geom_id) for g in self._shin_ids])

    def head_ball_contact(self, data: mjx.Data) -> jax.Array:
        return geoms_colliding(data, self._head_geom_id, self._ball_geom_id)

    def ball_floor_contact(self, data: mjx.Data) -> jax.Array:
        return geoms_colliding(data, self._ball_geom_id, self._floor_geom_id)

    def foot_ball_distance(self, data: mjx.Data) -> jax.Array:
        feet = data.site_xpos[self._feet_site_id]
        return jp.min(jp.linalg.norm(feet - self.ball_pos(data)[None], axis=1))

    # ------------------------------------------------------------------ episodes
    def _sample_episode(self, rng: jax.Array, qpos: jax.Array, qvel: jax.Array):
        cfg = self._config
        rng, k_pose, k_x, k_y, k_z, k_v, k_head = jax.random.split(rng, 7)
        noise = jax.random.uniform(
            k_pose, (self.mjx_model.nu,), minval=-cfg.init_pose_noise, maxval=cfg.init_pose_noise
        )
        joints = jp.clip(self.get_actuator_joints_qpos(self._init_q) + noise, self._soft_lowers, self._soft_uppers)
        qpos = self.set_actuator_joints_qpos(joints, qpos)

        bx = jax.random.uniform(k_x, minval=cfg.ball_spawn_x[0], maxval=cfg.ball_spawn_x[1])
        by = jax.random.uniform(k_y, minval=cfg.ball_spawn_y[0], maxval=cfg.ball_spawn_y[1])
        if self.stage == "headstall":
            # Drop it just above the head, with a small offset so the policy has to correct.
            lo = self._head_sphere_top + self._ball_radius + cfg.headstall_spawn_z[0]
            hi = self._head_sphere_top + self._ball_radius + cfg.headstall_spawn_z[1]
            bx = float(self._head_home_pos[0]) + bx * 0.08
            by = float(self._head_home_pos[1]) + by * 0.25
        elif self.stage == "juggle":
            # Drop it onto a foot, not in front of the robot. Spawning it forward (where the kick
            # stage wants it) means it lands before a foot can get under it, so a keep-up is
            # impossible from the very first contact.
            rng, k_foot = jax.random.split(rng)
            foot = jax.random.bernoulli(k_foot).astype(jp.float32)
            fx = self._foot_home_pos[0][0] * (1 - foot) + self._foot_home_pos[1][0] * foot
            fy = self._foot_home_pos[0][1] * (1 - foot) + self._foot_home_pos[1][1] * foot
            # Above the front of the foot, not its centre: the foot centre sits directly under the
            # trunk and thigh capsules, and a ball spawned there starts interpenetrating and is
            # ejected by the solver (it "launched" 4.7 m in testing, with no foot contact at all).
            bx = fx + cfg.juggle_spawn_forward + (bx - 0.09) * 0.3
            by = fy + by * 0.2
            lo, hi = cfg.juggle_spawn_z
        else:
            lo, hi = cfg.ball_spawn_z
        bz = jax.random.uniform(k_z, minval=lo, maxval=hi)
        vel = jax.random.uniform(k_v, (3,), minval=-1.0, maxval=1.0) * cfg.ball_spawn_speed
        vel = vel.at[2].set(0.0)
        qpos, qvel = self.set_ball(qpos, qvel, jp.array([bx, by, bz]), vel)

        rng, k_head_dir = jax.random.split(rng)
        heading = jax.random.uniform(k_head_dir, minval=-0.6, maxval=0.6)  # rad, kick/dribble target
        return rng, qpos, qvel, heading

    def reset(self, rng: jax.Array) -> mjx_env.State:
        qpos, qvel = self._init_q, jp.zeros(self.mjx_model.nv)
        rng, qpos, qvel, heading = self._sample_episode(rng, qpos, qvel)
        ctrl = self.get_actuator_joints_qpos(qpos)
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=ctrl)

        nu = self.mjx_model.nu
        info = {
            "rng": rng,
            "step": jp.array(0, dtype=jp.int32),
            "heading": heading,
            "last_act": jp.zeros(nu),
            "last_last_act": jp.zeros(nu),
            "motor_targets": ctrl,
            "action_history": jp.zeros(self._config.noise_config.action_max_delay * nu),
            "imu_history": jp.zeros(self._config.noise_config.imu_max_delay * 3),
            "prev_foot_contact": jp.zeros(2, dtype=bool),
            "prev_ball_floor": jp.array(False),
            "ball_touches": jp.zeros(()),
            "juggles": jp.zeros(()),
            "best_juggles": jp.zeros(()),
            "airborne": jp.array(False),
            "out_of_reach_steps": jp.array(0, dtype=jp.int32),
            "stall_steps": jp.array(0, dtype=jp.int32),
            "best_ball_height": jp.zeros(()),
            "ball_travel": jp.zeros(()),
            "level": jp.array(0, dtype=jp.int32),
        }
        if self._record_substeps:
            info["substep_qpos"] = jp.tile(qpos[None], (self.n_substeps, 1))

        metrics = self.reward_metrics_init()
        metrics.update({
            "ball/touches": jp.zeros(()),
            "ball/juggles": jp.zeros(()),
            "ball/best_height": jp.zeros(()),
            "ball/travel": jp.zeros(()),
            "ball/stall_steps": jp.zeros(()),
            "robot/fell": jp.zeros(()),
        })
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        cfg = self._config
        info, data = state.info, state.data

        # Re-randomize on the first step: the auto-reset wrapper restores the very first reset
        # state, so per-episode variety (ball spawn, heading) has to be injected here.
        respawn = info["step"] == 0
        info["rng"], qpos_new, qvel_new, heading_new = self._sample_episode(
            info["rng"], self._init_q, jp.zeros(self.mjx_model.nv)
        )
        data = data.replace(
            qpos=jp.where(respawn, qpos_new, data.qpos),
            qvel=jp.where(respawn, qvel_new, data.qvel),
        )
        info["heading"] = jp.where(respawn, heading_new, info["heading"])
        info["motor_targets"] = jp.where(
            respawn, self.get_actuator_joints_qpos(qpos_new), info["motor_targets"]
        )

        info["rng"], k_delay = jax.random.split(info["rng"])
        act_delayed = self.delayed_action(info, action, k_delay)
        motor_targets = self.motor_targets_from_action(info, act_delayed)
        info["motor_targets"] = motor_targets
        # Ball contacts are brief: a foot can strike and separate inside a single control step, so
        # every contact flag is probed at sub-step resolution rather than only at the end.
        def contact_probe(d):
            return jp.concatenate([
                self.foot_ball_contact(d).astype(jp.float32),  # 2
                self.leg_ball_contact(d).astype(jp.float32),  # 4
                jp.array([self.head_ball_contact(d).astype(jp.float32)]),  # 1
                jp.array([self.ball_floor_contact(d).astype(jp.float32)]),  # 1
                jp.stack(self.body_floor_contact(d)).astype(jp.float32),  # 2
            ])

        data, flags = self.physics_step(data, motor_targets, info, probe_fn=contact_probe)
        foot_contact = flags[0:2] > 0.5
        leg_contact = flags[2:6] > 0.5
        head_contact = flags[6] > 0.5
        on_floor = flags[7] > 0.5
        head_hit, trunk_hit = flags[8] > 0.5, flags[9] > 0.5

        nan_guard = lambda x: jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        up = nan_guard(self.get_gravity(data))
        height = nan_guard(self.base_height(data))
        ball_p = nan_guard(self.ball_pos(data))
        ball_v = nan_guard(self.ball_vel(data))
        ball_local, ball_vel_local = jax.tree.map(nan_guard, self.ball_in_robot_frame(data))
        feet_ground = self.feet_contact(data)

        # a "touch" is a rising edge of foot-ball contact, so holding the ball earns nothing
        new_touch = jp.any(foot_contact & ~info["prev_foot_contact"])
        info["prev_foot_contact"] = foot_contact
        info["ball_touches"] = info["ball_touches"] + new_touch

        ball_height = ball_p[2] - self._ball_radius
        airborne = ball_height > cfg.juggle_min_height
        # a keep-up: a fresh foot touch while the ball is up, having not yet landed
        juggle = new_touch & airborne
        # The ball resting on the ground is a persistent contact, so the drop penalty has to fire on
        # the rising edge only. Gating a one-time (divided by dt) term on a persistent state charged
        # it every single step the ball lay still, which swamped everything else.
        ball_landed = on_floor & ~info["prev_ball_floor"]
        info["prev_ball_floor"] = on_floor
        info["juggles"] = jp.where(on_floor, 0.0, info["juggles"] + juggle)
        info["best_juggles"] = jp.maximum(info["best_juggles"], info["juggles"])
        info["best_ball_height"] = jp.maximum(info["best_ball_height"], ball_height)
        info["airborne"] = airborne

        fwd, _ = self.yaw_frame(data)
        target_dir = jp.array([jp.cos(info["heading"]), jp.sin(info["heading"]), 0.0])
        target_dir = target_dir / jp.maximum(jp.linalg.norm(target_dir), 1e-6)
        ball_speed_along = jp.dot(ball_v, target_dir)
        info["ball_travel"] = info["ball_travel"] + jp.clip(ball_speed_along, 0.0, 5.0) * self.dt

        foot_dist = nan_guard(self.foot_ball_distance(data))
        a = self._floating_base_qpos_addr
        robot_ball_dist = jp.linalg.norm(ball_p[:2] - data.qpos[a : a + 2])
        out_of_reach = robot_ball_dist > cfg.reach_radius
        info["out_of_reach_steps"] = jp.where(out_of_reach, info["out_of_reach_steps"] + 1, 0)

        # head stall: ball resting on the head, moving with it rather than bouncing off
        head_top = data.site_xpos[self._head_site_id]
        stall_offset = jp.linalg.norm(ball_p - head_top)
        rel_speed = jp.linalg.norm(ball_v - nan_guard(self.get_global_linvel(data)))
        stalling = head_contact & (rel_speed < 0.35) & (ball_p[2] > head_top[2] - 0.05)
        info["stall_steps"] = jp.where(stalling, info["stall_steps"] + 1, 0)

        fallen = head_hit | trunk_hit | (up[2] < 0.2) | (height < 0.5 * self._home_base_height)
        lost_ball = info["out_of_reach_steps"] >= cfg.lost_ball_steps
        nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        done = fallen | lost_ball | nan

        obs = self._get_obs(data, info)
        rewards = self._rewards(
            data, action, info, up, height, ball_height, foot_dist, new_touch, juggle,
            ball_speed_along, stalling, stall_offset, ball_landed, feet_ground, fallen, airborne,
            leg_contact, head_contact,
        )
        total = self.scale_rewards(rewards, state.metrics)
        reward = jp.clip(jp.nan_to_num(total * self.dt), -50.0, 50.0)

        episode_over = done | (info["step"] + 1 >= cfg.episode_length)
        m = state.metrics
        m["ball/touches"] = jp.where(episode_over, info["ball_touches"], 0.0)
        m["ball/juggles"] = jp.where(episode_over, info["best_juggles"], 0.0)
        m["ball/best_height"] = jp.where(episode_over, info["best_ball_height"], 0.0)
        m["ball/travel"] = jp.where(episode_over, info["ball_travel"], 0.0)
        m["ball/stall_steps"] = jp.where(episode_over, info["stall_steps"].astype(jp.float32), 0.0)
        m["robot/fell"] = fallen.astype(jp.float32)

        info["step"] = jp.where(episode_over, 0, info["step"] + 1)
        for k in ("ball_touches", "juggles", "best_juggles", "best_ball_height", "ball_travel"):
            info[k] = jp.where(episode_over, 0.0, info[k])
        for k in ("out_of_reach_steps", "stall_steps"):
            info[k] = jp.where(episode_over, 0, info[k])
        info["last_last_act"] = jp.where(episode_over, 0.0, info["last_act"])
        info["last_act"] = jp.where(episode_over, 0.0, action)

        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(jp.float32))

    # ------------------------------------------------------------------ rewards
    def _rewards(self, data, action, info, up, height, ball_height, foot_dist, new_touch, juggle,
                 ball_speed_along, stalling, stall_offset, ball_landed, feet_ground, fallen, airborne,
                 leg_contact, head_contact) -> Dict[str, jax.Array]:
        cfg = self._config.reward_config
        stage = self.stage
        joints = self.get_actuator_joints_qpos(data.qpos)
        upright = jp.clip(up[2], 0.0, 1.0)
        standing = jp.clip(height / self._home_base_height, 0.0, 1.0)
        pose_err = jp.sum(jp.square(joints - self._default_actuator))

        # Stage gates: every stage keeps the posture terms, and switches on its own objective.
        # Plain contact is deliberately NOT rewarded during keep-ups. Paying per touch there taught
        # the policy to lunge at the ball and topple: it fell in 98% of episodes and still scored
        # +101, because seven touches at 15 each outweighed the fall penalty. During keep-ups only
        # an airborne touch (a real keep-up) pays.
        want_touch = float(stage in ("touch", "kick", "dribble"))
        want_approach = float(stage in ("touch", "kick", "juggle", "dribble"))
        want_kick = float(stage == "kick")
        want_height = float(stage == "juggle")
        want_juggle = float(stage == "juggle")
        want_stall = float(stage == "headstall")
        want_dribble = float(stage == "dribble")
        # The ball hitting the floor only matters when the point is to keep it up.
        want_floor_penalty = float(stage in ("juggle", "headstall"))

        return {
            "upright": upright * standing,
            "stay_up": (~fallen).astype(jp.float32),
            "approach": want_approach * jp.exp(-jp.square(foot_dist) / cfg.approach_sigma),
            "touch": want_touch * new_touch / self.dt,
            "kick_speed": want_kick * jp.clip(ball_speed_along, 0.0, cfg.speed_cap),
            "ball_height": want_height * jp.clip(ball_height, 0.0, cfg.height_cap) / cfg.height_cap,
            # Only counts while the robot is still standing, so a keep-up cannot be bought with a dive.
            "juggle": want_juggle * juggle * upright / self.dt,
            # reward a ball sitting still on the head, most when it is closest to the head site
            "headstall": want_stall * stalling * jp.exp(-jp.square(stall_offset) / 0.01),
            "dribble": want_dribble * jp.clip(ball_speed_along, 0.0, cfg.speed_cap)
            * jp.exp(-jp.square(foot_dist) / 0.09),
            "ball_floor": want_floor_penalty * ball_landed / self.dt,
            "posture": pose_err,
            "torques": cost_torques(data.actuator_force),
            "action_rate": cost_action_rate(action, info["last_act"]),
            "joint_limits": cost_joint_pos_limits(joints, self._soft_lowers, self._soft_uppers),
            "fall": fallen / self.dt,
        }

    # ------------------------------------------------------------------ observations
    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> mjx_env.Observation:
        cfg = self._config
        scales = cfg.noise_config.scales
        gyro = self.get_gyro(data)
        accel = self.get_accelerometer(data)
        gravity = self.body_gravity(data)
        info["rng"], k1, k2, k3, k4, k5, k6, k7 = jax.random.split(info["rng"], 8)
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

        ball_local, ball_vel_local = self.ball_in_robot_frame(data)
        noisy_ball = self.noisy(k7, ball_local, scales.ball_pos)
        foot_contact = self.foot_ball_contact(data).astype(jp.float32)
        feet_ground = self.feet_contact(data).astype(jp.float32)
        stage_id = jp.array([float(STAGES.index(self.stage)) / len(STAGES)])

        state = jp.hstack([
            noisy_gyro,  # 3
            noisy_gravity,  # 3
            noisy_accel,  # 3
            noisy_joint_angles - self._default_actuator,  # 14
            noisy_joint_vel * cfg.dof_vel_scale,  # 14
            info["last_act"],  # 14
            noisy_ball,  # 3, ball position in the robot's yaw frame
            ball_vel_local * 0.2,  # 3
            jp.array([jp.cos(info["heading"]), jp.sin(info["heading"])]),  # 2
            foot_contact,  # 2
            feet_ground,  # 2
            jp.array([jp.clip(info["juggles"] / 5.0, 0.0, 2.0)]),  # 1
            stage_id,  # 1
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
            self.ball_pos(data),
            self.ball_vel(data),
            jp.array([self.foot_ball_distance(data)]),
            self.leg_ball_contact(data).astype(jp.float32),
            jp.array([self.head_ball_contact(data).astype(jp.float32)]),
            jp.array([self.ball_floor_contact(data).astype(jp.float32)]),
        ])
        finite = lambda x: jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return {"state": finite(state), "privileged_state": finite(privileged_state)}
