"""
Common training runner (Brax PPO on MuJoCo Playground / MJX environments).

Based on the upstream Open Duck Playground runner, extended with:

* every PPO knob on the command line (``--num_envs``, ``--num_timesteps``, ...) so the same
  script runs on a free Colab / Kaggle T4 or a big GPU,
* environment config overrides (``--config_overrides`` JSON or repeated ``--set key=value``),
* checkpoints with a ``config.json`` next to them, ``--restore_checkpoint_path`` to resume,
* TensorFlow-free ONNX export of every checkpoint,
* optional rscope live rollouts (``--rscope_envs N``, then ``uv run python -m rscope`` locally).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from abc import ABC
from pathlib import Path
from typing import Any, Dict, Optional

import jax
from ml_collections import config_dict
from tensorboardX import SummaryWriter

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper

from playground.common import checkpoint_utils

# Fallback if the playground config registry changes; identical to the Berkeley Humanoid
# joystick config shipped with mujoco_playground 0.0.5.
DEFAULT_PPO_PARAMS = dict(
    num_timesteps=150_000_000,
    num_evals=15,
    reward_scaling=1.0,
    episode_length=1000,
    normalize_observations=True,
    action_repeat=1,
    unroll_length=20,
    num_minibatches=32,
    num_updates_per_batch=4,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=0.005,
    num_envs=8192,
    batch_size=256,
    max_grad_norm=1.0,
    clipping_epsilon=0.2,
    num_resets_per_eval=1,
    network_factory=dict(
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    ),
)

PPO_CLI_KEYS = (
    "num_envs", "batch_size", "num_minibatches", "unroll_length", "num_updates_per_batch",
    "num_evals", "learning_rate", "entropy_cost", "discounting", "episode_length",
    "clipping_epsilon", "reward_scaling", "max_grad_norm", "num_resets_per_eval",
)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output_dir", type=str, default="checkpoints/run", help="Run directory")
    parser.add_argument("--num_timesteps", type=int, default=150_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restore_checkpoint_path", type=str, default=None,
                        help="Checkpoint dir (or run dir: latest checkpoint) to resume from")
    parser.add_argument("--config_overrides", type=str, default=None,
                        help='JSON dict of env config overrides, e.g. \'{"actuator.force_scale": 3.0}\'')
    parser.add_argument("--set", dest="set_overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="Env config override (repeatable), value parsed as JSON")
    parser.add_argument("--eval_config_overrides", type=str, default=None,
                        help="JSON dict of extra overrides for the evaluation env only")
    parser.add_argument("--num_eval_envs", type=int, default=128)
    parser.add_argument("--rscope_envs", type=int, default=0,
                        help="Dump N deterministic rollouts for rscope at every eval (0 = off)")
    parser.add_argument("--rscope_dir", type=str, default=None,
                        help="Copy rscope dumps here after every eval (e.g. a Modal volume path)")
    parser.add_argument("--no_onnx", action="store_true", help="Skip ONNX export of checkpoints")
    parser.add_argument("--no_training_metrics", action="store_true",
                        help="Do not log training-env metrics (the curriculum level lives there; eval is pinned)")
    parser.add_argument("--policy_hidden", type=str, default=None, help="e.g. 512,256,128")
    parser.add_argument("--value_hidden", type=str, default=None, help="e.g. 512,256,128")
    for key in PPO_CLI_KEYS:
        parser.add_argument(f"--{key}", type=float if key in ("learning_rate", "entropy_cost", "discounting", "clipping_epsilon", "reward_scaling", "max_grad_norm") else int, default=None)


def parse_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if args.config_overrides:
        overrides.update(json.loads(args.config_overrides))
    for item in args.set_overrides:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        overrides[key.strip()] = value
    return overrides


def base_ppo_params() -> config_dict.ConfigDict:
    try:
        from mujoco_playground.config import locomotion_params

        return locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain")
    except Exception:  # pragma: no cover - registry changed
        return config_dict.ConfigDict(DEFAULT_PPO_PARAMS)


class BaseRunner(ABC):
    """Robot-specific runners set ``env``, ``eval_env``, ``env_config``, ``randomizer`` ..."""

    env_name: str = "env"
    task: str = "task"

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = Path(args.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.output_dir.as_posix())

        self.env_config: Optional[config_dict.ConfigDict] = None
        self.env = None
        self.eval_env = None
        self.rscope_env = None
        self.randomizer = None
        self.action_size: Optional[int] = None
        self.obs_size: Optional[int] = None
        self.num_timesteps = args.num_timesteps
        self.restore_checkpoint_path = args.restore_checkpoint_path
        self.ppo_params: Optional[config_dict.ConfigDict] = None
        self._rscope = None
        self._t_start = None
        self._last_progress = None

        cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", ".tmp/jax_cache")
        os.makedirs(cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        try:
            jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
        except Exception:  # older / newer jax without this flag
            pass

    # ------------------------------------------------------------------ PPO config
    def build_ppo_params(self) -> config_dict.ConfigDict:
        args = self.args
        params = base_ppo_params()
        params.num_timesteps = int(self.num_timesteps)
        if self.env_config is not None and "episode_length" in self.env_config:
            params.episode_length = int(self.env_config.episode_length)
            params.action_repeat = int(self.env_config.get("action_repeat", 1))
        for key in PPO_CLI_KEYS:
            value = getattr(args, key, None)
            if value is not None:
                params[key] = type(params[key])(value) if key in params else value
        if args.policy_hidden:
            params.network_factory.policy_hidden_layer_sizes = tuple(int(x) for x in args.policy_hidden.split(","))
        if args.value_hidden:
            params.network_factory.value_hidden_layer_sizes = tuple(int(x) for x in args.value_hidden.split(","))
        # Brax re-resets the training envs between epochs when num_resets_per_eval > 0, which
        # would wipe the per-env curriculum state kept in state.info. Default to 0 (CLI can override).
        if args.num_resets_per_eval is None:
            params.num_resets_per_eval = 0
        # Brax requires batch_size * num_minibatches to divide num_envs * unroll_length.
        n = params.num_envs * params.unroll_length
        if n % (params.batch_size * params.num_minibatches) != 0:
            params.num_minibatches = max(1, n // params.batch_size)
            print(f"[runner] adjusted num_minibatches to {params.num_minibatches} for num_envs={params.num_envs}")
        return params

    # ------------------------------------------------------------------ callbacks
    def progress_callback(self, num_steps: int, metrics: Dict[str, Any]) -> None:
        now = time.time()
        for name, value in metrics.items():
            try:
                self.writer.add_scalar(name, float(value), num_steps)
            except Exception:
                pass
        sps = ""
        if self._last_progress is not None:
            last_step, last_time = self._last_progress
            if now > last_time and num_steps > last_step:
                sps = f"  {(num_steps - last_step) / (now - last_time):,.0f} steps/s"
        self._last_progress = (num_steps, now)
        elapsed = (now - self._t_start) / 60 if self._t_start else 0.0
        # Brax calls this for training-metric dumps as well as evaluations; those carry no
        # eval/episode_reward, and printing it as NaN makes a healthy run look broken.
        if "eval/episode_reward" not in metrics:
            losses = {k.split("/")[-1]: float(v) for k, v in metrics.items()
                      if "loss" in k or k.endswith("entropy")}
            if losses:
                print(f"[{elapsed:6.1f} min] step {num_steps:>12,d}  "
                      + "  ".join(f"{k}={v:+.3f}" for k, v in sorted(losses.items())), flush=True)
            return
        reward = float(metrics["eval/episode_reward"])
        std = float(metrics.get("eval/episode_reward_std", float("nan")))
        tricks = {
            ("train_" if k.startswith("training/") else "") + k.split("/")[-1]: float(v)
            for k, v in metrics.items()
            if "trick/" in k and "_std" not in k
        }
        trick_str = "  ".join(f"{k}={v:.2f}" for k, v in sorted(tricks.items()))
        print(f"[{elapsed:6.1f} min] step {num_steps:>12,d}  reward {reward:8.2f} ± {std:6.2f}{sps}\n    {trick_str}", flush=True)

    def policy_params_fn(self, current_step: int, make_policy, params) -> None:
        ckpt_dir = checkpoint_utils.save_checkpoint(
            self.output_dir, current_step, params, self.env_name, self.task, self.env_config,
            self.ppo_params, self.obs_size, self.action_size,
        )
        print(f"[runner] saved checkpoint {ckpt_dir}", flush=True)
        if not self.args.no_onnx:
            onnx_path = self.output_dir / f"policy_{current_step:012d}.onnx"
            try:
                from playground.common.export_onnx_np import export_onnx

                export_onnx(params, self.action_size, self.ppo_params, self.obs_size, output_path=onnx_path.as_posix())
                print(f"[runner] exported {onnx_path}", flush=True)
            except Exception as e:  # never kill a training run over an export
                print(f"[runner] ONNX export skipped: {e!r}", flush=True)
        if self._rscope is not None:
            try:
                self._rscope.set_make_policy(make_policy)
                self._rscope.dump_rollout(params)
                if self.args.rscope_dir:
                    import shutil
                    from rscope import config as rscope_config

                    dst = Path(self.args.rscope_dir)
                    dst.mkdir(parents=True, exist_ok=True)
                    for f in Path(rscope_config.BASE_PATH).iterdir():
                        if f.is_file():
                            shutil.copy2(f, dst / f.name)
            except Exception as e:
                print(f"[runner] rscope dump failed: {e!r}", flush=True)

    # ------------------------------------------------------------------ training
    def _setup_rscope(self) -> None:
        if not self.args.rscope_envs:
            return
        from rscope import brax as rscope_brax

        env = self.rscope_env or self.eval_env
        wrapped = wrapper.wrap_for_brax_training(
            env,
            episode_length=int(self.ppo_params.episode_length),
            action_repeat=int(self.ppo_params.action_repeat),
        )
        self._rscope = rscope_brax.BraxRolloutSaver(
            wrapped, self.ppo_params, False, int(self.args.rscope_envs), True, jax.random.PRNGKey(self.args.seed)
        )
        print(f"[runner] rscope enabled with {self.args.rscope_envs} envs; run `uv run python -m rscope` to watch")

    def train(self) -> None:
        self.ppo_params = self.build_ppo_params()
        training_params = dict(self.ppo_params)
        network_factory = functools.partial(
            ppo_networks.make_ppo_networks, **training_params.pop("network_factory")
        )
        print(f"[runner] env={self.env_name} task={self.task} obs={self.obs_size} act={self.action_size}")
        print(f"[runner] PPO params: {json.dumps(training_params, default=str)}")
        (self.output_dir / "run_config.json").write_text(json.dumps({
            "env": self.env_name, "task": self.task,
            "env_config": json.loads(self.env_config.to_json_best_effort()),
            "ppo_params": json.loads(self.ppo_params.to_json_best_effort()),
            "args": vars(self.args),
        }, indent=2, default=str))

        restore_kwargs: Dict[str, Any] = {}
        if self.restore_checkpoint_path:
            params, meta = checkpoint_utils.load_checkpoint(self.restore_checkpoint_path)
            print(f"[runner] restoring params from {checkpoint_utils.resolve_checkpoint(self.restore_checkpoint_path)} (step {meta.get('step')})")
            restore_kwargs["restore_params"] = params

        self._setup_rscope()
        self._t_start = time.time()
        train_fn = functools.partial(
            ppo.train,
            **training_params,
            network_factory=network_factory,
            randomization_fn=self.randomizer,
            progress_fn=self.progress_callback,
            policy_params_fn=self.policy_params_fn,
            seed=int(self.args.seed),
            num_eval_envs=int(self.args.num_eval_envs),
            deterministic_eval=True,
            log_training_metrics=not self.args.no_training_metrics,
            **restore_kwargs,
        )
        _, params, _ = train_fn(
            environment=self.env,
            eval_env=self.eval_env,
            wrap_env_fn=wrapper.wrap_for_brax_training,
        )
        final = checkpoint_utils.save_checkpoint(
            self.output_dir, int(self.ppo_params.num_timesteps), params, self.env_name, self.task,
            self.env_config, self.ppo_params, self.obs_size, self.action_size, extra={"final": True},
        )
        print(f"[runner] training done in {(time.time() - self._t_start) / 60:.1f} min, final checkpoint {final}")
