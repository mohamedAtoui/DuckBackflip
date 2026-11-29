"""Prepare independent training runs; --execute explicitly starts local training."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["football", "backflip"], default="football")
    parser.add_argument("--task", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--timesteps", type=int, default=60_000_000)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/multiseed"))
    parser.add_argument("--execute", action="store_true")
    args, extra = parser.parse_known_args()
    if args.timesteps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("timesteps must be positive and seeds unique")
    args.task = args.task or ("kick" if args.env == "football" else "flat_terrain")
    for seed in args.seeds:
        output = args.out / f"{args.env}-{args.task}-seed{seed}"
        command = [
            "uv",
            "run",
            "python",
            "-m",
            "playground.open_duck_mini_v2.runner",
            "--env",
            args.env,
            "--task",
            args.task,
            "--seed",
            str(seed),
            "--num_timesteps",
            str(args.timesteps),
            "--output_dir",
            str(output),
            *extra,
        ]
        print(shlex.join(command))
        if args.execute:
            if output.exists():
                raise FileExistsError(f"refusing to reuse training directory: {output}")
            output.mkdir(parents=True)
            (output / "training-plan.json").write_text(
                json.dumps({"seed": seed, "command": command}, indent=2)
            )
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
