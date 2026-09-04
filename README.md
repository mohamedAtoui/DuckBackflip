# Duck Backflip

Teaching the [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini) — a 42 cm, 2.1 kg
bipedal robot — to play football and to backflip, in simulation. Built on a vendored copy of
[Open_Duck_Playground](https://github.com/apirrone/Open_Duck_Playground) (MuJoCo Playground / MJX /
Brax PPO). The upstream `joystick` and `standing` tasks are untouched.

![The duck controlling and juggling a ball](videos/showcase.gif)

*[Full reel](videos/showcase.mp4) · [kick only](videos/football_kick.mp4) · [keep-ups only](videos/football_juggle.mp4)*

**The duck learned football.** It keeps a ball under close control while staying on its feet, and
strings together keep-ups. **The backflip it cannot do**, and the reason turned out to be its body
rather than its motors — see [why the duck cannot backflip](#why-the-duck-cannot-backflip).

Everything here is simulation only. No hardware was involved.

## Results

Measured over 128 clean deterministic episodes per policy with `scripts/evaluate_policy.py`, on the
robot's **identified servos** with no actuator relaxation:

| metric | untrained | kick · 60M steps | keep-ups · 30M steps |
|---|---|---|---|
| return | −2.0 | +1001 | +153 |
| ball touches per episode | 0.19 | 65.1 | 5.04 |
| **consecutive keep-ups** | 0 | — | **4.87** (best 7) |
| falls | 87.5% | 17.2% | 100% |
| ball travel along commanded heading | — | 0.55 m | — |

Both policies are **unaffected by sensor noise and domain randomisation** — the kick scores +813
with them on against +801 with them off, and falls slightly *less* — which is the robustness signal
worth having before trusting a policy outside a simulator. The exported ONNX matches the JAX policy
to 4e-07 on real observations, so it runs through the same onnxruntime path the robot uses onboard.

Two honest caveats. The kick policy is better described as *close ball control* than a single
strike: contact is worth far more than ball speed in the current reward, so it keeps the ball at its
feet and taps it repeatedly. And the juggling policy loses balance at the end of every episode —
flicking one leg up to meet a falling ball while balancing on the other is hard for this robot, and
nothing in the reward asks it to recover once the ball is gone.

## Watch it

Training needs a GPU. Watching does not — this runs on a laptop CPU.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

Interactive MuJoCo window (macOS needs `mjpython`, Linux and Windows use `python`):

```bash
uv run mjpython scripts/play_football.py --checkpoint checkpoints/fb_juggle/ckpt_000030000000 --task juggle
```

Or write an MP4 instead:

```bash
uv run python scripts/render_rollout.py --checkpoint checkpoints/fb_kick/ckpt_000060000000 --task kick --episodes 3 --camera auto --out videos/out.mp4
```

Trained checkpoints are not committed, since they are large. Train your own with the commands below,
or point these scripts at any run directory.

## Why the duck cannot backflip

`scripts/flip_budget.py` works the angular-momentum budget from the model's own measured inertia
rather than guessing. A flip is decided at take-off, because angular momentum is conserved in
flight, and the ground can only supply it through the foot's moment arm and — dominantly — through a
backward leap, where friction acts at centre-of-mass height.

| measured on the model | |
|---|---|
| mass | 2.107 kg |
| pitch inertia, standing | 0.0318 kg·m² |
| pitch inertia, best tuck | 0.0282 kg·m² |
| **inertia reduction from tucking** | **11%** |
| radius of gyration | 12.3 cm |
| centre-of-mass height | 19.4 cm |
| foot half-length | 5.2 cm |

**The binding constraint is that this robot cannot tuck.** Its joint limits allow an 11% reduction
in pitch inertia, against the 60–70% a human gymnast gets. Short legs and a heavy trunk and head
keep its mass far from the centre, so it cannot trade inertia for spin rate — the move that makes a
backflip possible for everything else that does one.

That forces **a 19 cm jump, 45% of its own height**, leaving the ground at 1.9 m/s, spinning at
16 rad/s, and leaping backward rather than straight up. Jumping straight up and using only the foot
would need 40 cm.

On its identified hobby servos the duck hops about a centimetre, so a flip needs better actuators.
The upgrade direction is coherent rather than arbitrary: more torque through a smaller gear ratio,
which is what quasi-direct-drive actuators do, and which *lowers* reflected rotor inertia because
that scales with the square of the ratio. `T6 kp3 damp0.3 arm0.2` reaches 23.8 cm with no numerical
divergence and is the configuration to train with. The backflip task is implemented and ready; it
has not been trained.

## Four results that were artifacts

Each of these looked like success. Each was caught by measuring rather than by watching a reward
curve, which is why the invariant checks below exist.

| what was claimed | what it actually was |
|---|---|
| a 2.77 m jump | the robot MJCF ships `iterations="1"`, fine for walking. Under-solved contacts hand out free impulse. The same motion gives 0.31 m at 4/8 iterations |
| a 124 cm jump | all 128 environments were numerically diverged. Cutting rotor inertia 20x while raising torque 8x permits ~19,000 rad/s² joint acceleration, about 160x the real servo |
| a 4.7 m ball strike, with zero foot contacts | half the juggle spawns started inside the trunk and thigh geometry, and the contact solver ejected the ball |
| a juggling policy scoring +101 | it fell over in 98% of episodes. Paying 15 per ball touch made lunging-and-falling optimal, and the reward curve rose the whole time |

A fifth was avoided by reading the literature rather than by testing. Rewarding the base link's
pitch rate has a documented degenerate solution ([arXiv:2505.12222](https://arxiv.org/abs/2505.12222)):
the robot flails its limbs against its base so the base spins while internal momenta cancel,
producing no net rotation and no take-off. With a 0.41 kg head on a 2.11 kg body this duck was a
strong candidate, so rotation is measured on the whole body as centroidal angular velocity
(`I_com^-1 L_com`), which internal motion cannot inflate and which additionally rewards tucking.

## Checks

```bash
scripts/smoke_test.sh                       # CPU end to end, both tasks
uv run python scripts/test_centroidal.py    # centroidal momentum vs MuJoCo's mj_subtreeVel
uv run python scripts/test_spawns.py        # no football stage spawns the ball inside the robot
uv run python scripts/test_onnx_export.py   # exporter vs Brax, to 1e-5
uv run python scripts/flip_budget.py        # what a backflip costs this robot
uv run python scripts/feasibility_jump.py   # actuator sweep: which config can jump at all
```

The centroidal check is the load-bearing one: it verifies the momentum computation against MuJoCo's
own `mj_subtreeVel` to 1e-15, exactly on a free rigid body, and confirms momentum is conserved in
free flight while a tuck raises spin rate.

## Train

```bash
# football, kick stage
uv run python playground/open_duck_mini_v2/runner.py --env football --task kick \
    --output_dir checkpoints/fb_kick --num_timesteps 60000000 --num_envs 4096 --discounting 0.98

# keep-ups, warm-started from the kick policy
uv run python playground/open_duck_mini_v2/runner.py --env football --task juggle \
    --output_dir checkpoints/fb_juggle --restore_checkpoint_path checkpoints/fb_kick \
    --num_timesteps 30000000 --num_envs 4096 --discounting 0.98

# backflip, at the actuator config that can physically clear it
uv run python playground/open_duck_mini_v2/runner.py --env backflip --output_dir checkpoints/bf \
    --num_timesteps 150000000 --num_envs 4096 --discounting 0.99 \
    --set actuator.force_scale=6 --set actuator.kp_scale=3 \
    --set actuator.damping_scale=0.3 --set actuator.armature_scale=0.2 \
    --set max_motor_velocity=40
```

Every PPO knob is a flag (`--num_envs`, `--batch_size`, `--unroll_length`, `--learning_rate`, ...);
a free T4 fits 4096 environments. Environment config overrides use `--set key=value` (repeatable) or
`--config_overrides '{"actuator.force_scale": 6}'`. Checkpoints and an ONNX policy are written at
every eval; resume with `--restore_checkpoint_path <run dir>`. TensorBoard: `uv run tensorboard
--logdir checkpoints`. Live rollouts: `--rscope_envs 4`, then `uv run mjpython -m rscope`.

**On a GPU you don't own.** `modal/train_modal.py` runs training and rendering on a
[Modal](https://modal.com) GPU with checkpoints on a persistent volume; `colab/train_duck.ipynb`
does the same on a free Colab T4 with checkpoints on Google Drive. The whole project cost about
$3.20 of GPU time.

## Football task

Five stages, chosen with `--task`, sharing observation and action shapes so each can warm-start from
the previous one:

| stage | goal |
|---|---|
| `touch` | reach out and make contact with the ball using a foot |
| `kick` | strike the ball so it travels along a commanded heading |
| `juggle` | keep-ups: repeated foot contacts that keep the ball off the ground |
| `headstall` | balance the ball on the head |
| `dribble` | move the ball along a heading while keeping it in reach |

The ball is a 3 cm, 45 g sphere — a size-5 football scaled to a 42 cm robot — with springy contact
and rolling friction. Contact bitmasks let it strike the foot boxes, shins, head and trunk but never
the sole meshes, so the robot's own ground contacts are unchanged by adding it. Ball mass, friction,
bounciness and spawn position are randomised per environment.

Two things to know before changing this task. **Ball contacts last less than one control step**, so
they are detected at physics sub-step resolution; checking only at the end of a step misses almost
every hit. And **the ball has to spawn inside the foot's actual reach**, which is 12.5 cm forward of
the base at full hip swing while standing.

`touch`, `kick`, `juggle` and `headstall` are performed from a standing base. `dribble` genuinely
needs walking, which upstream trains for 150-300M steps on its own, so it expects a locomotion
policy as a warm start rather than learning to walk from scratch.

## A note on how the duck looks

It is the real Open Duck Mini v2 — same kinematics, same link masses and inertias. What is missing
is cosmetic and comes from the upstream model export: meshes are decimated to 5 KB each
(`simplify_stls: true`), and every decorative part is excluded from the MJCF, including the eyes,
lens, speaker, camera and electronics. It is a physics model, not a render model. The mass
distribution is what training depends on; the face was never in the file.

## Layout

```
playground/common/       runner.py, checkpoint_utils.py, export_onnx_np.py, rollout.py,
                         render.py, centroidal.py
playground/open_duck_mini_v2/
    backflip.py          the backflip task (rewards, curriculum, terminations)
    football.py          ball skills: touch, kick, keep-ups, head stall, dribble
    duck_base.py         shared env base: patched assets, actuator scaling, sub-step probing
    xml_utils.py         in-memory collision primitives and contact bitmasks
    randomize_ext.py     name-based domain randomisation
    xmls/                scene_backflip.xml, scene_football.xml
scripts/                 flip_budget.py feasibility_jump.py evaluate_policy.py
                         render_rollout.py play_football.py make_showcase.py
                         test_centroidal.py test_onnx_export.py test_spawns.py
                         smoke_test.sh rscope_pull.sh
modal/train_modal.py     colab/train_duck.ipynb
```

`PLAN.md` has the design and the measured findings in more depth. `UPSTREAM.md` records exactly
what was vendored, what was modified, and why.

## Credits

The robot, the MJCF model and the base RL environments are
[Antoine Pirrone and Steve Nguyen's Open Duck project](https://github.com/apirrone/Open_Duck_Mini),
Apache-2.0. Built on [MuJoCo Playground](https://playground.mujoco.org/) and
[Brax](https://github.com/google/brax) from Google DeepMind.
