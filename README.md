# Duck Backflip

Football skills and backflip feasibility experiments for the Open Duck Mini v2,
using MuJoCo, MJX, and Brax PPO. All results are simulation-only.

![Football rollout](videos/showcase.gif)

## Current result

The kick policy learned close ball control. The juggling policy can make
consecutive keep-ups but falls by the end of every recorded evaluation episode.
No successful backflip policy has been trained. Feasibility conclusions apply to
the tested model, contact solver, actuator settings, and motion probes; they are
not an impossibility proof for the physical robot.

| Recorded evaluation, 128 clean episodes | Kick, 60M steps | Juggle, 30M steps |
|---|---:|---:|
| Mean return | +1001 | +153 |
| Ball touches per episode | 65.1 | 5.04 |
| Consecutive keep-ups | — | 4.87; best 7 |
| Falls | 17.2% | 100% |

These are historical single-training-run results. Evaluation seeds are not
independent training seeds. Reward alone does not establish task completion.
[Research notes](docs/research-notes.md) preserve the actuator probes,
measurement corrections, and training commands.

## Start here

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --locked
uv run python -m scripts.test_centroidal
uv run python -m scripts.test_spawns
uv run python -m scripts.test_onnx_export
```

These checks run on CPU without a checkpoint. CI runs them on Linux. The longer
`scripts/smoke_test.sh` also exercises tiny PPO training, resume, and rendering.

## Reproduce a policy rollout

The [v1 release](https://github.com/mohamedAtoui/DuckBackflip/releases/tag/checkpoints-v1)
contains kick and juggling policies. [The manifest](artifacts/checkpoints-v1.json)
records verified archive and file hashes. The installer checks both before loading.
See [reproduction](docs/reproduction.md) for the protocol.

```bash
curl -fL https://github.com/mohamedAtoui/DuckBackflip/releases/download/checkpoints-v1/duck-football-kick-60m-v1.tar.gz -o duck-football-kick-60m-v1.tar.gz
uv run python -m scripts.checkpoint_release install \
  --archive duck-football-kick-60m-v1.tar.gz --name football-kick-60m
uv run python -m scripts.render_rollout \
  --checkpoint checkpoints/football-kick-60m --seed 0 --steps 250 \
  --camera auto --out videos/tmp/kick-seed0.mp4
```

Rollouts use the environment and actuator configuration saved with the policy.
Videos can vary with renderer versions; task measurements come from telemetry.

## Evaluate

```bash
uv run python -m scripts.evaluate_suite \
  --checkpoints checkpoints/football-kick-60m \
  --seeds 0 1 2 --episodes 32 --json_out results/kick.json
```

Reports retain each evaluation seed, checkpoint hash, fall counts, Wilson
intervals, and explicit success criteria. Use `scripts.train_seeds` to prepare
independent training runs; multi-training-seed robustness remains unmeasured.
See [evaluation protocol](docs/reproduction.md#evaluation).

## Layout

- `playground/open_duck_mini_v2/` — robot tasks, rewards, and MJCF assets.
- `playground/common/` — training, checkpoint, export, rollout, and physics tools.
- `scripts/` — checks, evaluation, release packaging, and video generation.
- `docs/` — reproduction and research notes.
- `modal/`, `colab/` — optional remote training entry points.

## Credits

Robot and base environments: [Open Duck](https://github.com/apirrone/Open_Duck_Mini)
and [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground),
Apache-2.0. [UPSTREAM.md](UPSTREAM.md) identifies vendored files and modifications.
