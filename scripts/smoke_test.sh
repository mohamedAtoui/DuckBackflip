#!/usr/bin/env bash
# End-to-end CPU check (about 10 minutes on a laptop): probe, exporter, tiny PPO, resume, render.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/feasibility_jump.py --quick
uv run python scripts/flip_budget.py
uv run python scripts/test_onnx_export.py
uv run python scripts/test_centroidal.py
uv run python scripts/test_spawns.py
TINY="--num_envs 8 --batch_size 16 --num_minibatches 4 --unroll_length 8 --num_evals 2 --num_eval_envs 4 --episode_length 40 --set episode_length=40 --set actuator.force_scale=3"
uv run python playground/open_duck_mini_v2/runner.py --env backflip --output_dir checkpoints/smoke_cpu --num_timesteps 4096 $TINY
uv run python playground/open_duck_mini_v2/runner.py --env backflip --output_dir checkpoints/smoke_cpu_resume --restore_checkpoint_path checkpoints/smoke_cpu --num_timesteps 2048 $TINY
uv run python scripts/render_rollout.py --checkpoint checkpoints/smoke_cpu --steps 60 --width 640 --height 360 --replay --slowmo 4 --out videos/tmp/smoke_policy.mp4
uv run python playground/open_duck_mini_v2/runner.py --env football --task kick --output_dir checkpoints/smoke_football --num_timesteps 4096 $TINY --no_onnx
echo "smoke test OK"
