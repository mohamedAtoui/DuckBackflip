# Plan: make the Open Duck Mini v2 backflip feasible (Part A)

Stack: vendored `apirrone/Open_Duck_Playground` (commit `b9be205`) on MuJoCo Playground / MJX / Brax PPO.
The upstream `joystick` and `standing` tasks are untouched. Part B (football) is parked until the flip lands.

## Facts that shape the design (measured on the vendored model)

| Fact | Value | Consequence |
|---|---|---|
| Total mass | 2.11 kg (head 0.41 kg, trunk 0.70 kg) | Heavy head is a usable "tail" for angular momentum |
| Actuators | 14 position servos, kp 13.4, torque 3.23 N·m, joint damping 0.56 | Damping vs torque cap gives ~5.8 rad/s joint speed |
| Leg | thigh + shank 7.9 cm each, knee limit ±1.57 rad | Only ~4.6 cm of leg extension stroke |
| Identified hop | ~1 cm (see `scripts/feasibility_jump.py`) | A flip needs relaxed limits first, then tighten |
| Real limiter | servo armature 0.027 kg·m², ~30x the link inertia | Cutting armature, not raising torque, is what buys jump height |
| Flip requirement | flight T → pitch rate 2π/T; 0.4 s → 15.7 rad/s | Needs ~20 cm of jump height |
| Solver artifact | at iterations=1 a strong config "jumped" 2.77 m | Upstream solver settings hand out free contact impulse; unusable for acrobatics |
| Divergence cause | armature ×0.05 with torque ×8 allows ~19 000 rad/s² joint acceleration, 160× identified | Not an integrator problem: implicitfast still lost 123/128 envs. The config itself was unphysical |
| Stability sweet spot | T4/kp3/damp0.3/**arm0.2**: 0/128 diverged, 11.2 cm jump | Cutting rotor inertia too far is both unstable and, in practice, jumps worse than a moderate cut |
| Rotation measurement | base gyro is exploitable; centroidal ω = I_com⁻¹L_com is not | Rewarding the base link lets the robot flail limbs and spin the base with zero net rotation |
| Tuck ability | best pitch-inertia reduction is **11%** (human: 60-70%) | The real obstacle to a flip: short legs, heavy trunk and head, mass far from the centre |
| Flip requirement | 19 cm jump (45% of body height) leaping backward at v_x/v_z 0.3, 16 rad/s for 0.39 s | `scripts/flip_budget.py`; 40 cm if launching straight up off the foot alone |
| Usable config | **T6 kp3 damp0.3 arm0.2 + 40 rad/s rate limit: 23.8 cm jump, 0/64 diverged** | Clears the bar with headroom; the config to train the flip with |
| Action mapping | home pose is crouched (knee 1.37 rad) | A scalar action_scale cannot reach extension: per-joint scaling required |
| Solver | upstream ships iterations=1, ls_iterations=5 | Landing impulses need 4/8 or contacts diverge to NaN |
| Collision geoms | only the two TPU soles + floor | Head/torso primitives added for terminations |
| Backflip direction | rotation about the body −y axis | Tracked as `rot = −∫ gyro_y dt` |
| Floor geom id | 46 (upstream randomizer hard-codes 0) | New randomizer looks geoms up by name |
| Auto-reset wrapper | restores the first reset state, keeps `info` | Per-episode re-randomization on step 0; curriculum level in `info` |

## Feasibility ladder

0. `scripts/feasibility_jump.py`: open-loop crouch/extend/tuck in plain MuJoCo, sweeping actuator scales.
   Picks the smallest relaxation that gives ≥ 0.35 s of flight and enough pitch rate. A second probe
   drives the same motion through the env's action interface and reached 395° of rotation, which is
   what makes the RL problem worth running: the physics allows a full flip at relaxed limits.
1. CPU pipeline check (`scripts/test_onnx_export.py`, zero-policy render, tiny PPO run, resume, render), then a
   Modal smoke run (2M steps, 1024 envs, T4).
### What "relaxed actuators" actually means

Not arbitrary cheating. The identified servo is a geared hobby servo: modest torque and, decisively,
0.027 kg·m² of reflected rotor inertia. Robots that really do flips (MIT Cheetah, Unitree) use
quasi-direct-drive actuators, a bigger motor through a much smaller gear ratio, which raises torque
and *lowers* reflected inertia, since reflected inertia scales with the square of the gear ratio.
So "more torque, less armature" is a coherent hardware upgrade, and the ladder in
`scripts/evaluate_policy.py` measures how far back toward the real servo a learned flip survives.

Taken too far it stops being physical: torque ×8 with armature ×0.05 permits joint accelerations
about 160× the real servo, which is why the simulation exploded rather than jumped.

2. Relaxed-limit RL run on Modal (~100–200M steps), curriculum from hop to full flip.
3. Tighten actuators toward identified values in stages with warm starts; report the tightest setting that lands.
4. `videos/backflip.mp4`: real time followed by 4x slow motion, side camera.

## Backflip environment (`playground/open_duck_mini_v2/backflip.py`)

- Scene `scene_backflip.xml` with an in-memory patched robot (`xml_utils.py`): head sphere, trunk capsule,
  leg capsules, foot boxes, contact bitmasks; tracking cameras `side`, `front`, `iso`.
- Obs (60): gyro, projected gravity, accelerometer, joint pos/vel, last action, phase features
  (go flag, time since go, rot/2π, target/2π, assist, launched, landed, contacts). Critic gets privileged extras.
- 5 s episodes: settle → go (0.4–0.7 s) → crouch/launch → flight → touchdown → hold. Phases from foot contacts and
  cumulative rotation, not a clock.
- Rewards: settle, launch_vel, air_height, rotation progress (potential on |target − rot|, flight only),
  land_upright + hold_pose (after touchdown, within rotation tolerance), one-time success bonus.
  Costs: torques, action rate, joint limits, off-axis spin, drift, one-time crash.
- Terminations: head/trunk floor contact, tipped over on the ground, NaN. No unconditional alive bonus.
- Curriculum: per-env adaptive level (promote after 3 successes, demote after 6 failures). `rotation` mode ramps
  the target 0 → 2π over 6 levels; intermediate levels promote on peak in-flight rotation, hop and final levels
  need an upright landing held 0.5 s. `assist` mode (decaying external wrench) is the fallback; a synthetic
  reference-motion reward is the fallback after that. Eval env pins the final level.
- Feasibility knobs: `actuator.kp_scale / force_scale / damping_scale`, `max_motor_velocity` (0 = off).

## Shared infrastructure

- Runner with every PPO knob on the CLI, `--config_overrides` / `--set`, checkpoints with `config.json`,
  `--restore_checkpoint_path` resume, TF-free ONNX export, `--rscope_envs` live rollouts.
- `scripts/render_rollout.py`: sub-step frames, headless EGL, mediapy MP4, `--slowmo`, `--replay`.
- `modal/train_modal.py`: T4/A10G training and rendering with a persistent Volume; `colab/` as the free alternative.
