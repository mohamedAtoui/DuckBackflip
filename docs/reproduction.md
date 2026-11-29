# Reproduction

## Checkpoints

The [checkpoints-v1 release](https://github.com/mohamedAtoui/DuckBackflip/releases/tag/checkpoints-v1)
contains two existing Orbax checkpoints: football kick at 60M steps and juggling
at 30M steps. No backflip checkpoint is included.

[The manifest](../artifacts/checkpoints-v1.json) records direct asset URLs,
archive hashes, saved configuration, and every Orbax file hash. Both anonymous
GitHub downloads were hash-verified, installed, restored, and used for finite
CPU policy inference. The release tag points to the verified merged source SHA.

Download the kick archive with the README command, then install it using
`scripts.checkpoint_release install`. For juggling, download
[duck-football-juggle-30m-v1.tar.gz](https://github.com/mohamedAtoui/DuckBackflip/releases/download/checkpoints-v1/duck-football-juggle-30m-v1.tar.gz)
and pass `--name football-juggle-30m`. Installation verifies archive and file
hashes and refuses existing destinations, links, special files, and path
traversal. Load only checkpoints you trust. Repackaging changes archive hashes;
maintainers must publish new manifests for any changed artifact.

The fixed showcase command uses `football-kick-60m`, reset seed 0, 250 control
steps, and the saved environment config. It produces a reproducible policy
rollout; it does not claim byte-identical reproduction of the edited historical
showcase reel. Renderer, MuJoCo, and backend versions can affect the video.

## Evaluation

`scripts.evaluate_suite` preserves per-episode return, task metrics, checkpoint
file hashes, saved training config, source revision, and evaluation seeds.
It uses these predeclared operational criteria for new evaluations:

| Task | Criterion, additionally requiring no fall |
|---|---|
| touch | At least one ball touch |
| kick | At least 0.5 m travel along the commanded heading |
| juggle | At least three consecutive keep-ups |
| headstall | At least 50 stall control steps |
| dribble | At least 1 m travel along the commanded heading |
| backflip | Environment's native `trick/success` |

These criteria are not equivalent to reward maximisation. The dribble criterion
does not on its own establish close control; inspect trajectory metrics too.
The suite reports binomial Wilson intervals for reset-episode rates, not
confidence about the distribution of independently trained policies.

Different `--seeds` change reset/randomisation randomness for the **same policy**.
For training-seed evaluation, provide independently trained checkpoint paths to
`--checkpoints`. Keep their policy results separate rather than pooling policies.
The existing checkpoints do not document a set of independent training seeds;
this remains an empirical gap.

```bash
# Prints three commands; consumes no GPU time.
uv run python -m scripts.train_seeds --env football --task kick --seeds 0 1 2

# --execute starts local training; use only after allocating compute.
# Pass PPO settings after the helper flags; they are forwarded to the runner.
```

The original `scripts.evaluate_policy --ladder` compares actuator settings.
`scripts/smoke_test.sh` is the longer integration check. CPU physics/export CI
requires no pretrained policy, paid services, or model download.

`results/kick-cpu-smoke.json` contains four real CPU episodes (two reset seeds)
from the packaged kick checkpoint. This verifies archive loading and report
generation; its sample is too small for a policy-performance claim.
