# Duck Backflip

Teaching the [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini) to backflip in simulation
(MuJoCo Playground / MJX / Brax PPO), built on a vendored copy of
[Open_Duck_Playground](https://github.com/apirrone/Open_Duck_Playground) (see `UPSTREAM.md`).
The upstream `joystick` and `standing` tasks are untouched; the new `backflip` task lives next to them.
`PLAN.md` has the design and the feasibility ladder.

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra rscope              # macOS / CPU
uv sync --extra cuda --extra rscope # Linux + NVIDIA GPU
```

Python 3.11/3.12. The lock pins jax 0.4.38, mujoco 3.10, playground 0.0.5, brax 0.12.5 on every platform.

## Physics first

Three things about this robot decide everything else, all measured rather than assumed:

- **It cannot tuck, so a backflip is a very demanding jump.** `scripts/flip_budget.py` works the
  angular-momentum budget from the model's own inertia. The best pitch-inertia reduction its joints
  allow is 11%, against the 60-70% a human gets, because short legs and a heavy trunk and head keep
  the mass far from the centre. A full turn therefore needs a **19 cm jump, 45% of its own height**,
  leaping backward rather than straight up (40 cm if launching straight up off the foot alone).


- **The servo's reflected rotor inertia is the limiter, not its torque.** `armature` is 0.027 kg·m²,
  around thirty times the leg link inertia, so the legs cannot be flicked out fast enough to leave the
  ground: with identified values the duck hops about a centimetre. Cutting armature is what buys height.
- **The upstream solver settings are not safe for acrobatics.** The robot MJCF ships
  `iterations="1" ls_iterations="5"`, a sensible speed trade for walking. At that setting a scripted
  jump with strong servos "reaches" 2.77 m; the same motion reaches 0.31 m at 4/8 iterations.
  Under-solved contacts hand out impulse the robot never earned, so this task overrides the solver.

## Feasibility first

```bash
uv run python scripts/feasibility_jump.py
```

Open-loop crouch/extend/tuck in plain MuJoCo, sweeping servo torque, gain, damping and reflected rotor inertia
(`armature`). With the identified servo model the duck hops about 1 cm: the 0.027 kg·m² armature, not the torque,
is the limiter. The script prints the smallest relaxation that gives at least 0.35 s of flight and the matching
`--set` flags for training.

## Train

```bash
RELAXED="--set actuator.force_scale=8 --set actuator.kp_scale=5 --set actuator.damping_scale=0.15 --set actuator.armature_scale=0.05"
uv run python playground/open_duck_mini_v2/runner.py --env backflip --output_dir checkpoints/backflip_relaxed \
    --num_timesteps 150000000 --num_envs 4096 --num_evals 25 --discounting 0.99 --entropy_cost 0.01 $RELAXED
```

- Every PPO knob is a flag (`--num_envs`, `--batch_size`, `--unroll_length`, `--learning_rate`, ...);
  a free T4 fits 4096 envs.
- Env config overrides: `--set key=value` (repeatable) or `--config_overrides '{"actuator.force_scale": 6}'`.
- Checkpoints (`ckpt_<step>/` with `config.json`) and an ONNX policy are written at every eval;
  resume with `--restore_checkpoint_path checkpoints/backflip_relaxed` (a run dir means its latest checkpoint).
- Tighten toward the identified servos by warm-starting with smaller scales and finally `--set max_motor_velocity=5.24`.
- TensorBoard: `uv run tensorboard --logdir checkpoints`. Watch `eval/episode_trick/success`, `trick/peak_rot`,
  `trick/level`, `trick/flight_time` (sums over the episode; the trick metrics are logged once per episode).
- Live rollouts: add `--rscope_envs 4`, then `uv run mjpython -m rscope` (macOS) or `uv run python -m rscope`.

Curriculum: each environment keeps its own level (0 = straight hop ... 5 = full 2π flip) in `state.info`,
promoted after 3 consecutive successes and demoted after 6 failures. Evaluation always runs at the final level.
`--set curriculum.mode=assist` switches to the external-assist ramp instead of the rotation-target ramp, and
`--set curriculum.rotation_fractions=[1.0]` collapses the ramp to a single full-flip level (worth racing against
the ramp: the ramp's own risk is that levels which cannot be landed teach spinning into a crash).

## GPU on Modal (checkpoints on a persistent volume)

```bash
modal profile activate <your-workspace>
DUCK_GPU=T4 modal run --detach modal/train_modal.py::train --args "--env backflip --output_dir /vol/runs/backflip_relaxed \
    --num_timesteps 100000000 --num_envs 4096 --num_evals 20 --discounting 0.99 $RELAXED --rscope_envs 4 --rscope_dir /vol/rscope"
modal app logs duck-backflip
modal run modal/train_modal.py::render --args "--checkpoint /vol/runs/backflip_relaxed --out /vol/videos/backflip.mp4 --replay --slowmo 4 \
"
modal volume get duck-backflip-checkpoints videos/backflip.mp4 videos/
scripts/rscope_pull.sh   # rscope viewer on the rollouts dumped by a Modal run
```

`colab/train_duck.ipynb` does the same on a free Colab T4 with checkpoints on Google Drive.

## Football freestyle

```bash
uv run python playground/open_duck_mini_v2/runner.py --env football --task kick \
    --output_dir checkpoints/fb_kick --num_timesteps 60000000 --num_envs 4096 --discounting 0.98
```

Stages, chosen with `--task`, all sharing observation and action shapes so each can warm-start from
the previous one with `--restore_checkpoint_path`:

| stage | goal |
|---|---|
| `touch` | reach out and make contact with the ball using a foot |
| `kick` | strike the ball so it travels along a commanded heading |
| `juggle` | keep-ups: repeated foot contacts that keep the ball off the ground |
| `headstall` | balance the ball on the head |
| `dribble` | move the ball along a heading while keeping it in reach |

The ball is a 3 cm, 45 g sphere, a size-5 football scaled to a 42 cm robot, with springy contact and
rolling friction. Contact bitmasks let it strike the foot boxes, shins, head and trunk but never the
sole meshes, so the robot's own ground contacts are untouched by adding it. Ball mass, friction and
bounciness are randomized per environment, as is its spawn position.

Two things are worth knowing before changing this task. Ball contacts last less than one control
step, so they are detected at physics sub-step resolution; checking only at the end of a control
step misses almost every hit. And the ball has to spawn inside the foot's actual reach, which is
12.5 cm forward of the base at full hip swing while standing.

`touch`, `kick`, `juggle` and `headstall` are performed from a standing base. `dribble` genuinely
needs walking, which upstream trains for 150-300M steps on its own, so it expects a locomotion
policy as a warm start rather than learning to walk from scratch.

## Results

**Football.** One T4, 60M steps for the kick stage (about 2 hours), juggling warm-started from it.
Measured over 128 clean deterministic episodes with `scripts/evaluate_policy.py`:

| metric | untrained | kick (60M) | juggling (30M) |
|---|---|---|---|
| return | −2.0 | +1001 | +153 |
| ball touches per episode | 0.19 | 65.1 | 5.04 |
| consecutive keep-ups | 0 | — | 4.87 (best 6) |
| falls | 87.5% | 17.2% | 100% |
| ball travel along commanded heading | — | 0.55 m | — |

The kick policy is more accurately described as close ball control than a single strike: contact is
worth far more than kick speed in the current reward, so it keeps the ball at its feet and taps it
repeatedly. Rebalancing those two terms is the obvious next step for harder, cleaner kicks.

The kick policy is unaffected by sensor noise and domain randomization (+813 with them on against
+801 with them off, and it falls slightly *less*), which is the robustness signal worth having
before trusting a policy outside the simulator. Its exported ONNX matches the JAX policy to 4e-07 on
real observations, so it runs through the same onnxruntime path the robot uses onboard.

Juggling reaches 4.87 consecutive keep-ups per episode, best of 6, and is likewise unaffected by
sensor noise (5.0 keep-ups with it on). It still loses balance at the end of every episode:
flicking one leg up to meet a falling ball while balancing on the other is hard for this robot on
its identified servos, and nothing in the reward asks it to recover gracefully once the ball is
gone.

**Backflip.** Not trained. The physics is settled rather than uncertain: the robot needs a 19 cm
jump (45% of its height) and cannot get there on identified servos, and `T6 kp3 damp0.3 arm0.2` with
a 40 rad/s rate limit reaches 23.8 cm with no numerical divergence. That is the config to train with.

## Measure

```bash
uv run python scripts/evaluate_policy.py --checkpoint checkpoints/bf_ramp --episodes 256
uv run python scripts/evaluate_policy.py --checkpoint checkpoints/bf_ramp --ladder
```

Clean deterministic episodes (training's own eval runs with noise and randomization on), reporting
success rate with a Wilson confidence interval plus crash rate, peak rotation, flight time and jump
height. `--ladder` replays the same policy against progressively more realistic servos, from the
relaxed feasibility config to the identified values with the 5.24 rad/s target rate limit, which is
how the "tightest setting that still lands" claim gets a number behind it.

## Render

```bash
uv run python scripts/render_rollout.py --checkpoint checkpoints/backflip_relaxed --out videos/backflip.mp4 \
    --replay --slowmo 4 --camera side
```

Frames are recorded at every physics sub-step (500 Hz) so slow motion stays smooth; `--replay` writes the
real-time clip followed by the slow-motion clip of the flip window. Headless Linux uses EGL automatically.
The actuator config is read back from the checkpoint, so a policy is never rendered on a robot it did not
train on; `--config_overrides` still wins if you want to see it fail elsewhere. Cameras: `side`, `front`,
`iso`, `free`.

## Checks

```bash
scripts/smoke_test.sh                       # CPU end to end, both tasks
uv run python scripts/test_onnx_export.py   # exporter vs Brax, 1e-5
uv run python scripts/test_centroidal.py    # centroidal momentum vs mj_subtreeVel, conservation
uv run python scripts/test_spawns.py        # no football stage spawns the ball inside the robot
uv run python scripts/flip_budget.py        # what a backflip costs this robot
```

The invariant checks exist because three separate simulation artifacts looked like success during
this project: a solver setting that inflated a jump to 2.77 m, an actuator config that reported a
124 cm jump while every environment was numerically diverged, and a ball spawned inside the robot
that the contact solver ejected 4.7 m. Each was caught by measuring rather than by watching a
reward go up.

## Layout

```
playground/common/       runner.py, checkpoint_utils.py, export_onnx_np.py, rollout.py,
                         render.py, centroidal.py
playground/open_duck_mini_v2/
    backflip.py          the task (rewards, curriculum, terminations)
    duck_base.py         shared env base: patched assets, actuator scaling, sub-step recording
    xml_utils.py         in-memory collision primitives + contact bitmasks
    randomize_ext.py     name-based domain randomization
    football.py          ball skills: touch, kick, keep-ups, head stall, dribble
    xmls/scene_backflip.xml  xmls/scene_football.xml
scripts/                 flip_budget.py feasibility_jump.py evaluate_policy.py
                         render_rollout.py test_centroidal.py test_onnx_export.py
                         smoke_test.sh rscope_pull.sh
modal/train_modal.py     colab/train_duck.ipynb
```
