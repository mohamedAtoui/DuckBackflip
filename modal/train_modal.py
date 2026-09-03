"""Train and render on Modal GPUs, with checkpoints on a persistent Volume.

    # one-off smoke run (~10 min on a T4)
    modal run modal/train_modal.py::train --args "--env backflip --output_dir /vol/runs/smoke \
        --num_timesteps 2000000 --num_envs 1024 --num_evals 3 --set actuator.force_scale=3"

    # real run, detached so it survives closing the laptop; pick the GPU with DUCK_GPU
    DUCK_GPU=A10G modal run --detach modal/train_modal.py::train --args "--env backflip \
        --output_dir /vol/runs/backflip_relaxed --num_timesteps 100000000 --num_envs 4096 \
        --set actuator.force_scale=3 --set actuator.kp_scale=2 --set actuator.damping_scale=0.3"

    # resume / tighten (warm start from the latest checkpoint of a run dir)
    modal run --detach modal/train_modal.py::train --args "... --restore_checkpoint_path /vol/runs/backflip_relaxed"

    # render on Modal (EGL, falls back to OSMesa), then fetch the file
    modal run modal/train_modal.py::render --args "--checkpoint /vol/runs/backflip_relaxed \
        --out /vol/videos/backflip.mp4 --replay --slowmo 4"
    modal volume get duck-backflip-checkpoints videos/backflip.mp4 videos/

    # follow a detached run / browse files
    modal app logs duck-backflip
    modal volume ls duck-backflip-checkpoints runs/backflip_relaxed

The image installs the locked dependencies once (pyproject + uv.lock); the repo itself is mounted at
call time, so code edits do not rebuild the image. JAX's persistent compile cache lives on the Volume.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
VOLUME_NAME = "duck-backflip-checkpoints"
GPU = os.environ.get("DUCK_GPU", "T4")
PY = "/opt/venv/bin/python"

app = modal.App("duck-backflip")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6", "fonts-dejavu-core")
    .pip_install("uv")
    .env({"UV_PROJECT_ENVIRONMENT": "/opt/venv", "UV_LINK_MODE": "copy"})
    .add_local_file(REPO / "pyproject.toml", "/root/duck/pyproject.toml", copy=True)
    .add_local_file(REPO / "uv.lock", "/root/duck/uv.lock", copy=True)
    .add_local_file(REPO / "README.md", "/root/duck/README.md", copy=True)
    .run_commands(
        "cd /root/duck && uv sync --extra cuda --extra rscope --frozen --no-install-project --no-dev",
        # mujoco_playground clones mujoco_menagerie on first import; bake it in so containers start fast
        "cd /root/duck && /opt/venv/bin/python -c 'import mujoco_playground' || true",
    )
    .env({
        "PYTHONPATH": "/root/duck",
        "MUJOCO_GL": "egl",
        "JAX_COMPILATION_CACHE_DIR": "/vol/jax_cache",
        "XLA_FLAGS": "--xla_gpu_triton_gemm_any=true",
    })
    .add_local_dir(
        REPO, "/root/duck",
        ignore=[".venv", ".git", "checkpoints", "videos", ".tmp", "__pycache__", "*.pyc", "*.onnx", "rscope", ".ipynb_checkpoints"],
    )
)


def _commit_periodically(stop: threading.Event, every_s: float = 300.0) -> None:
    while not stop.wait(every_s):
        try:
            volume.commit()
        except Exception as e:  # pragma: no cover
            print(f"[modal] volume commit failed: {e!r}", flush=True)


def _run(cmd: list[str], env: dict | None = None) -> int:
    print("[modal] $", " ".join(shlex.quote(c) for c in cmd), flush=True)
    stop = threading.Event()
    t = threading.Thread(target=_commit_periodically, args=(stop,), daemon=True)
    t.start()
    try:
        proc = subprocess.run(cmd, cwd="/root/duck", env={**os.environ, **(env or {})})
    finally:
        stop.set()
        volume.commit()
    return proc.returncode


@app.function(image=image, gpu=GPU, timeout=6 * 3600, volumes={"/vol": volume})
def train(args: str) -> int:
    """Run the trainer with a CLI string; write --output_dir under /vol/runs/."""
    _run([PY, "-c", "import jax; print('[modal] jax', jax.__version__, jax.devices())"])
    return _run([PY, "playground/open_duck_mini_v2/runner.py", *shlex.split(args)])


@app.function(image=image, gpu=GPU, timeout=2 * 3600, volumes={"/vol": volume})
def render(args: str) -> int:
    """Render a checkpoint to /vol/videos/... (EGL first, OSMesa fallback)."""
    Path("/vol/videos").mkdir(parents=True, exist_ok=True)
    cmd = [PY, "scripts/render_rollout.py", *shlex.split(args)]
    rc = _run(cmd, env={"MUJOCO_GL": "egl"})
    if rc != 0:
        print("[modal] EGL rendering failed, retrying with OSMesa", flush=True)
        rc = _run(cmd, env={"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"})
    return rc


@app.function(image=image, timeout=600, volumes={"/vol": volume})
def ls(path: str = "runs") -> None:
    """List a directory of the volume (cheap CPU container)."""
    for p in sorted(Path("/vol", path).rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to('/vol')}")


@app.local_entrypoint()
def main(args: str = "", mode: str = "train"):
    if mode == "train":
        train.remote(args)
    elif mode == "render":
        render.remote(args)
    else:
        ls.remote(args or "runs")
