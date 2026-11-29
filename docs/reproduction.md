# Reproduction

## Checkpoints

`artifacts/checkpoints-v1.json` indexes two existing Orbax checkpoints: football
kick at 60M steps and juggling at 30M steps. The archives are prepared, **not yet
published**. Do not claim the release is downloadable until its assets are uploaded.
No backflip checkpoint is included.

Release maintainers: upload the manifest's exact archive names to a release named
`checkpoints-v1`. Set `distribution_status` to `published` only after verifying
all downloadable assets against their SHA-256 digests. The config and individual
Orbax files are also hashed. Do not repackage an archive without updating hashes.

Once published, download the archives from this repository's GitHub Releases,
then install with `scripts.checkpoint_release install` as shown in the README.
Installation verifies archive and file hashes and refuses existing destinations,
links, special files, and path traversal. Load only checkpoints you trust.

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
