"""Runs training for Open Duck Mini V2 tasks: joystick, standing (upstream), backflip, football."""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable, Dict, Optional

from playground.common import randomize
from playground.common.runner import BaseRunner, add_common_args, parse_overrides
from playground.open_duck_mini_v2 import joystick, standing


def _lazy_backflip():
    from playground.open_duck_mini_v2 import backflip

    return backflip, backflip.Backflip


def _lazy_football():
    from playground.open_duck_mini_v2 import football

    return football, football.Football


AVAILABLE_ENVS: Dict[str, Callable[[], Any]] = {
    "joystick": lambda: (joystick, joystick.Joystick),
    "standing": lambda: (standing, standing.Standing),
    "backflip": _lazy_backflip,
    "football": _lazy_football,
}


def eval_overrides_for(env_name: str, env_config) -> Dict[str, Any]:
    """Evaluation env pins the hardest curriculum level so eval metrics mean 'the real trick'."""
    if env_name == "backflip":
        cur = env_config.curriculum
        # In rotation mode the level count comes from the target list, not num_levels.
        n = int(cur.num_levels) if cur.mode == "assist" else len(list(cur.rotation_fractions))
        return {"curriculum.start_level": n - 1, "curriculum.adaptive": False}
    if env_name == "football":
        return {"curriculum.adaptive": False, "curriculum.start_level": int(env_config.curriculum.num_levels) - 1}
    return {}


class OpenDuckMiniV2Runner(BaseRunner):
    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        if args.env not in AVAILABLE_ENVS:
            raise ValueError(f"Unknown env {args.env}, choose from {sorted(AVAILABLE_ENVS)}")
        module, env_cls = AVAILABLE_ENVS[args.env]()
        self.env_name = args.env
        self.task = args.task

        overrides = parse_overrides(args)
        # Football selects its stage with --task, and the env applies it internally. Record it in
        # the config as well, or the checkpoint says stage="kick" (the default) whatever was
        # trained, and everything that rebuilds the env from that checkpoint -- rendering,
        # evaluation -- silently runs the wrong task.
        if args.env == "football" and args.task in getattr(module, "STAGES", ()):
            overrides.setdefault("stage", args.task)
        self.env_config = module.default_config()
        if overrides:
            self.env_config.update_from_flattened_dict(overrides)
        eval_overrides = dict(overrides)
        eval_overrides.update(eval_overrides_for(args.env, self.env_config))
        if args.eval_config_overrides:
            eval_overrides.update(json.loads(args.eval_config_overrides))
        print(f"[runner] env overrides: {overrides}\n[runner] eval overrides: {eval_overrides}")

        self.env = env_cls(task=args.task, config_overrides=overrides or None)
        self.eval_env = env_cls(task=args.task, config_overrides=eval_overrides or None)
        if args.rscope_envs:
            # rscope needs its own instance: sharing the eval env with Brax's jitted evaluator
            # leaks tracers between the two traces (UnexpectedTracerError on data.xpos).
            self.rscope_env = env_cls(task=args.task, config_overrides=eval_overrides or None)
        # Envs may ship a name-based randomizer; upstream tasks use the original one.
        self.randomizer = getattr(self.env, "domain_randomizer", randomize.domain_randomize)
        if args.no_domain_randomization:
            self.randomizer = None
        self.action_size = self.env.action_size
        self.obs_size = int(self.env.observation_size["state"][0])
        print(f"[runner] observation size: {self.obs_size} (privileged {int(self.env.observation_size['privileged_state'][0])})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Duck Mini v2 trainer")
    parser.add_argument("--env", type=str, default="backflip", choices=sorted(AVAILABLE_ENVS))
    parser.add_argument("--task", type=str, default="flat_terrain",
                        help="Scene for joystick/standing (flat_terrain, flat_terrain_backlash, ...); "
                             "stage name for football (approach, kick, dribble, juggle, headstall); ignored by backflip")
    parser.add_argument("--no_domain_randomization", action="store_true")
    add_common_args(parser)
    args = parser.parse_args()
    OpenDuckMiniV2Runner(args).train()


if __name__ == "__main__":
    main()
