"""Open-loop jump probe: how much actuator relaxation does a backflip need?

Plain MuJoCo, no learning. From the home pose the script commands a crouch, an explosive leg
extension with a hip "lean-back" overshoot, a tuck in the air and a landing pose, and measures
jump height, flight time, peak backward pitch rate and the rotation achieved before touchdown.
The motion parameters (extension time, hip overshoot) are swept for every actuator config so
each config is judged by its best scripted jump.

    uv run python scripts/feasibility_jump.py            # default sweep
    uv run python scripts/feasibility_jump.py --quick    # fewer motion variants

The identified servo model (kp 13.37, torque 3.23 N·m, joint damping 0.56) limits joint speed to
roughly torque / damping ≈ 5.8 rad/s, which is why the "identified" row barely leaves the ground.
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from typing import List

import mujoco
import numpy as np

from playground.open_duck_mini_v2 import xml_utils
from playground.open_duck_mini_v2.backflip import BACKFLIP_XML

SIM_DT, CTRL_DT = 0.002, 0.02
TWO_PI = 2 * np.pi

# actuator order: l_hip_yaw l_hip_roll l_hip_pitch l_knee l_ankle | neck_pitch head_pitch head_yaw head_roll | r_...
PITCH_CHAIN = {"left": (2, 3, 4), "right": (11, 12, 13)}
NECK_PITCH, HEAD_PITCH = 5, 6


@dataclass
class ActuatorConfig:
    name: str
    force_scale: float = 1.0
    kp_scale: float = 1.0
    damping_scale: float = 1.0
    max_motor_velocity: float = 0.0  # rad/s target rate limit, 0 = off
    armature_scale: float = 1.0  # reflected rotor inertia (0.027 kg·m² identified, ~30x the link inertia)


CONFIGS = [
    ActuatorConfig("identified (rate limit 5.24)", 1.0, 1.0, 1.0, 5.24, 1.0),
    ActuatorConfig("identified, no rate limit", 1.0, 1.0, 1.0, 0.0, 1.0),
    ActuatorConfig("T x2 kp x1.5 damp x0.5", 2.0, 1.5, 0.5, 0.0, 1.0),
    ActuatorConfig("T x3 kp x2 damp x0.3", 3.0, 2.0, 0.3, 0.0, 1.0),
    ActuatorConfig("T x3 kp x2 damp x0.3 arm x0.3", 3.0, 2.0, 0.3, 0.0, 0.3),
    ActuatorConfig("T x3 kp x2 damp x0.3 arm x0.1", 3.0, 2.0, 0.3, 0.0, 0.1),
    ActuatorConfig("T x4 kp x3 damp x0.25 arm x0.3", 4.0, 3.0, 0.25, 0.0, 0.3),
    ActuatorConfig("T x4 kp x3 damp x0.25 arm x0.1", 4.0, 3.0, 0.25, 0.0, 0.1),
    ActuatorConfig("T x6 kp x4 damp x0.2 arm x0.1", 6.0, 4.0, 0.2, 0.0, 0.1),
    ActuatorConfig("T x8 kp x5 damp x0.15 arm x0.05", 8.0, 5.0, 0.15, 0.0, 0.05),
]


@dataclass
class Result:
    config: str
    t_ext: float
    hip_overshoot: float
    crouch: float
    jump_height: float
    flight_time: float
    peak_rate: float
    rot_at_landing: float
    crashed: bool  # head/trunk hit the floor before the feet did
    head_swing: bool = False

    @property
    def needed_rate(self) -> float:
        return TWO_PI / self.flight_time if self.flight_time > 0 else float("inf")


def build_model(cfg: ActuatorConfig) -> mujoco.MjModel:
    model = xml_utils.load_model(BACKFLIP_XML)
    model.opt.timestep = SIM_DT
    xml_utils.apply_actuator_scales(model, cfg.kp_scale, cfg.force_scale, cfg.damping_scale, armature_scale=cfg.armature_scale)
    return model


def leg_targets(home: np.ndarray, alpha: float, hip_overshoot: float = 0.0) -> np.ndarray:
    """Scale the hip/knee/ankle pitch chain towards straight (alpha -> 0) or crouched (alpha > 1)."""
    ctrl = home.copy()
    for hip, knee, ankle in PITCH_CHAIN.values():
        ctrl[hip] = home[hip] * alpha - np.sign(home[hip]) * hip_overshoot
        ctrl[knee] = home[knee] * alpha
        ctrl[ankle] = home[ankle] * alpha
    return ctrl


def run_trial(model: mujoco.MjModel, cfg: ActuatorConfig, t_ext: float, hip_overshoot: float, crouch: float,
              head_swing: bool = False, t_go: float = 0.3, t_crouch: float = 0.25, sim_time: float = 2.2) -> Result:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    home = np.array(model.keyframe("home").ctrl)
    floor = model.geom("floor").id
    soles = [model.geom(n).id for n in ("left_foot_bottom_tpu", "right_foot_bottom_tpu")]
    crash_geoms = [model.geom(xml_utils.HEAD_GEOM).id, model.geom(xml_utils.TRUNK_GEOM).id]
    gyro_adr = model.sensor_adr[model.sensor("gyro").id]
    home_z = float(data.qpos[2])
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]

    prev_ctrl = home.copy()
    n_sub = int(round(CTRL_DT / SIM_DT))
    n_steps = int(sim_time / CTRL_DT)
    rot, peak_rate, max_z, flight_time = 0.0, 0.0, home_z, 0.0
    airborne_prev, launched, landed, crashed, t_takeoff = False, False, False, False, None
    rot_at_landing = 0.0
    for k in range(n_steps):
        t = k * CTRL_DT - t_go
        if t < 0:
            alpha, over = 1.0, 0.0
        elif t < t_crouch:
            alpha, over = 1.0 + (crouch - 1.0) * (t / t_crouch), 0.0
        elif t < t_crouch + t_ext:
            s = (t - t_crouch) / t_ext
            alpha, over = crouch + (0.05 - crouch) * s, hip_overshoot * s
        elif not launched:
            alpha, over = 0.05, hip_overshoot
        elif not landed and rot < 5.3:
            alpha, over = 1.15, 0.0  # tuck
        else:
            alpha, over = 1.0, 0.0  # landing pose
        ctrl = leg_targets(home, alpha, over)
        if head_swing and 0 <= t < t_crouch:
            ctrl[NECK_PITCH], ctrl[HEAD_PITCH] = hi[NECK_PITCH], hi[HEAD_PITCH]  # bow forward
        elif head_swing and t >= t_crouch or (launched and not landed):
            ctrl[NECK_PITCH], ctrl[HEAD_PITCH] = lo[NECK_PITCH], lo[HEAD_PITCH]  # throw back
        if cfg.max_motor_velocity > 0:
            ctrl = np.clip(ctrl, prev_ctrl - cfg.max_motor_velocity * CTRL_DT, prev_ctrl + cfg.max_motor_velocity * CTRL_DT)
        ctrl = np.clip(ctrl, lo, hi)
        prev_ctrl = ctrl
        data.ctrl[:] = ctrl
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
            if t >= 0:
                gy = data.sensordata[gyro_adr + 1]
                rot += -gy * SIM_DT
                peak_rate = max(peak_rate, -gy)
        pairs = {(c.geom1, c.geom2) for c in data.contact[: data.ncon]}
        touching = lambda g: any((g, floor) in pairs or (floor, g) in pairs for _ in [0])
        on_ground = any(touching(g) for g in soles)
        if not landed:
            crashed = crashed or any(touching(g) for g in crash_geoms)
        if t >= 0:
            if not on_ground:
                if not airborne_prev and not launched:
                    t_takeoff = k * CTRL_DT
                launched = launched or (t_takeoff is not None and k * CTRL_DT - t_takeoff >= 2 * CTRL_DT)
                if launched and not landed:
                    flight_time += CTRL_DT
                max_z = max(max_z, float(data.qpos[2]))
            elif launched and not landed:
                landed, rot_at_landing = True, rot
            airborne_prev = not on_ground
        if crashed or (landed and k * CTRL_DT > t_go + 1.5):
            break
    if not landed:
        rot_at_landing = rot
    return Result(cfg.name, t_ext, hip_overshoot, crouch, max_z - home_z, flight_time, peak_rate, rot_at_landing, crashed, head_swing)


def sweep(cfg: ActuatorConfig, quick: bool) -> List[Result]:
    model = build_model(cfg)
    t_exts = [0.06, 0.1] if quick else [0.04, 0.06, 0.08, 0.10, 0.14]
    overs = [0.0, 0.3] if quick else [0.0, 0.2, 0.4]
    crouches = [1.15] if quick else [1.1, 1.15]
    swings = [False, True]
    return [run_trial(model, cfg, te, ov, cr, sw) for te, ov, cr, sw in itertools.product(t_exts, overs, crouches, swings)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    print(f"{'actuator config (T=torque, arm=armature)':34s} {'jump':>6s} {'flight':>7s} {'need':>7s} {'peak':>7s} {'rot@land':>9s}  best motion")
    print(f"{'':34s} {'[cm]':>6s} {'[s]':>7s} {'[rad/s]':>7s} {'[rad/s]':>7s} {'[deg]':>9s}")
    chosen = None
    for cfg in CONFIGS:
        results = sweep(cfg, args.quick)
        best = max(results, key=lambda r: (r.flight_time, r.rot_at_landing))
        best_rot = max(results, key=lambda r: r.rot_at_landing)
        print(f"{cfg.name:34s} {best.jump_height * 100:6.1f} {best.flight_time:7.2f} {best.needed_rate:7.1f} "
              f"{best.peak_rate:7.1f} {np.degrees(best_rot.rot_at_landing):9.0f}  "
              f"t_ext={best.t_ext:.2f} hip_over={best.hip_overshoot:.1f} crouch={best.crouch:.2f} head_swing={int(best.head_swing)}"
              f"{'  (crashed)' if best.crashed else ''}")
        feasible = best.flight_time >= 0.35 and best_rot.peak_rate >= 0.8 * best.needed_rate
        if chosen is None and feasible:
            chosen = cfg
    print()
    if chosen:
        print(f"Smallest relaxation with >= 0.35 s flight and enough pitch rate: {chosen.name}")
        print(f"  --set actuator.force_scale={chosen.force_scale} --set actuator.kp_scale={chosen.kp_scale} "
              f"--set actuator.damping_scale={chosen.damping_scale} --set actuator.armature_scale={chosen.armature_scale} "
              f"--set max_motor_velocity={chosen.max_motor_velocity}")
    else:
        print("No swept config reached the flight-time / rotation-rate bar; relax further or add assist.")


if __name__ == "__main__":
    main()
