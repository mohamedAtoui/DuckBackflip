"""Checkpoint helpers shared by the training runner and the rollout / render scripts.

A checkpoint directory ``<run>/ckpt_<step>`` holds the Orbax pytree of Brax PPO params
``(normalizer, policy, value)`` plus ``config.json`` with everything needed to rebuild the
networks and the environment (env name, env config, PPO params, observation sizes).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import jax
from brax.training import checkpoint as brax_checkpoint
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from flax.training import orbax_utils
from ml_collections import config_dict
from orbax import checkpoint as ocp

CONFIG_FNAME = "config.json"
LATEST_FNAME = "latest_checkpoint.txt"


def save_checkpoint(
    run_dir: Path,
    step: int,
    params: Tuple[Any, ...],
    env_name: str,
    task: str,
    env_config: config_dict.ConfigDict,
    ppo_params: config_dict.ConfigDict,
    obs_size: int,
    act_size: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / f"ckpt_{int(step):012d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_args = orbax_utils.save_args_from_target(params)
    ocp.PyTreeCheckpointer().save(ckpt_dir.resolve().as_posix(), params, force=True, save_args=save_args)
    meta = {
        "env": env_name,
        "task": task,
        "step": int(step),
        "obs_size": int(obs_size),
        "act_size": int(act_size),
        "env_config": json.loads(env_config.to_json_best_effort()),
        "ppo_params": json.loads(ppo_params.to_json_best_effort()),
    }
    if extra:
        meta.update(extra)
    (ckpt_dir / CONFIG_FNAME).write_text(json.dumps(meta, indent=2))
    (run_dir / LATEST_FNAME).write_text(ckpt_dir.resolve().as_posix())
    return ckpt_dir


def resolve_checkpoint(path) -> Path:
    """Accept a checkpoint dir, a run dir (uses the latest checkpoint) or a latest-pointer file."""
    path = Path(path)
    if path.is_file() and path.name == LATEST_FNAME:
        return Path(path.read_text().strip())
    if (path / LATEST_FNAME).exists():
        return Path((path / LATEST_FNAME).read_text().strip())
    if (path / CONFIG_FNAME).exists() or any(path.glob("*.orbax-checkpoint*")) or (path / "_METADATA").exists():
        return path
    ckpts = sorted(path.glob("ckpt_*"))
    if ckpts:
        return ckpts[-1]
    return path


def load_checkpoint(path) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    ckpt_dir = resolve_checkpoint(path)
    params = brax_checkpoint.load(ckpt_dir.resolve().as_posix())
    meta_path = ckpt_dir / CONFIG_FNAME
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return tuple(params), meta


def make_networks(ppo_params: config_dict.ConfigDict, obs_size, act_size: int):
    nf = ppo_params.network_factory
    return ppo_networks.make_ppo_networks(
        observation_size=obs_size,
        action_size=act_size,
        preprocess_observations_fn=running_statistics.normalize
        if ppo_params.get("normalize_observations", True)
        else lambda x, _: x,
        policy_hidden_layer_sizes=tuple(nf.policy_hidden_layer_sizes),
        value_hidden_layer_sizes=tuple(nf.value_hidden_layer_sizes),
        policy_obs_key=nf.get("policy_obs_key", "state"),
        value_obs_key=nf.get("value_obs_key", "state"),
    )


def make_policy(
    ppo_params: config_dict.ConfigDict,
    params: Tuple[Any, ...],
    observation_size,
    act_size: int,
    deterministic: bool = True,
) -> Callable[[Any, jax.Array], Tuple[jax.Array, Dict[str, Any]]]:
    """Deterministic (or sampling) policy ``policy(obs, rng) -> (action, extras)``."""
    networks = make_networks(ppo_params, observation_size, act_size)
    inference_fn = ppo_networks.make_inference_fn(networks)
    return inference_fn((params[0], params[1]), deterministic=deterministic)


def ppo_params_from_meta(meta: Dict[str, Any]) -> config_dict.ConfigDict:
    return config_dict.ConfigDict(meta["ppo_params"])
