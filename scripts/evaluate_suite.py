"""Evaluate saved policies across reset seeds; retain per-episode outcomes."""

import argparse
import json
import importlib.metadata
import platform
import subprocess
from pathlib import Path

from playground.common import checkpoint_utils
from scripts.checkpoint_release import sha256
from scripts.evaluate_policy import build_env, evaluate, wilson_interval

# Operational success criteria for NEW evaluations, not reinterpretations of old tables.
CRITERIA = {
    "touch": ("ball/touches", 1),
    "kick": ("ball/travel", 0.5),
    "juggle": ("ball/juggles", 3),
    "headstall": ("ball/stall_steps", 50),
    "dribble": ("ball/travel", 1.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--json_out", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("episodes must be positive and seeds unique")
    report = {
        "schema_version": 1,
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": platform.python_version(),
        "noise": args.noise,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("jax", "mujoco", "mujoco-mjx", "brax", "onnxruntime")
        },
        "evaluation_seeds": args.seeds,
        "episodes_per_seed": args.episodes,
        "policies": [],
    }
    for checkpoint in args.checkpoints:
        resolved = checkpoint_utils.resolve_checkpoint(checkpoint)
        params, meta = checkpoint_utils.load_checkpoint(resolved)
        env = build_env(meta, {}, args.noise)
        policy = checkpoint_utils.make_policy(
            checkpoint_utils.ppo_params_from_meta(meta),
            params,
            env.observation_size,
            env.action_size,
        )
        criterion = (
            ("trick/success", 1)
            if meta["env"] == "backflip"
            else CRITERIA[meta["task"]]
        )
        runs = [
            {
                "evaluation_seed": seed,
                **evaluate(
                    env,
                    policy,
                    args.episodes,
                    seed,
                    args.noise,
                    success_metric=criterion[0],
                    success_threshold=criterion[1],
                ),
            }
            for seed in args.seeds
        ]
        total = sum(run["episodes"] for run in runs)
        successes = sum(run["task_success_count"] for run in runs)
        falls = sum(
            row.get("robot/fell", row.get("trick/crash", 0)) > 0.5
            for run in runs
            for row in run["per_episode"]
        )
        report["policies"].append(
            {
                "checkpoint": str(resolved),
                "metadata": meta,
                "file_sha256": {
                    str(p.relative_to(resolved)): sha256(p)
                    for p in sorted(resolved.rglob("*"))
                    if p.is_file()
                },
                "runs": runs,
                "episodes": total,
                "task_successes": successes,
                "task_success_rate": successes / total,
                "task_success_interval": wilson_interval(successes, total),
                "falls_or_crashes": falls,
                "fall_or_crash_rate": falls / total,
                "fall_or_crash_interval": wilson_interval(falls, total),
            }
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.json_out)


if __name__ == "__main__":
    main()
