#!/usr/bin/env bash
# Pull rscope rollouts from the Modal volume and open the viewer locally.
#   scripts/rscope_pull.sh [volume subdir, default: rscope]
# Training must run with:  --rscope_envs 4 --rscope_dir /vol/rscope
set -euo pipefail
SUBDIR="${1:-rscope}"
mkdir -p /tmp/rscope/active_run
modal volume get duck-backflip-checkpoints "$SUBDIR" /tmp/rscope/active_run/ --force
if [[ "$(uname)" == "Darwin" ]]; then
  uv run mjpython -m rscope
else
  uv run python -m rscope
fi
