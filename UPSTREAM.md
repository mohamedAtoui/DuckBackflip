# Upstream provenance

`playground/` is a vendored copy of [apirrone/Open_Duck_Playground](https://github.com/apirrone/Open_Duck_Playground)
at commit `b9be205` ("fix onnx export (by Skelmir)"), Apache-2.0 (see the license headers in the source files;
copyright DeepMind Technologies Limited and Antoine Pirrone / Steve Nguyen). The original README is kept as
`UPSTREAM_README.md`.

Untouched upstream files: `joystick.py`, `standing.py`, `base.py`, `constants.py`, `custom_rewards*.py`,
`mujoco_infer*.py`, `ref_motion_viewer.py`, `common/rewards.py`, `common/randomize.py`, `common/utils.py`,
`common/poly_reference_motion*.py`, `common/export_onnx.py`, `common/onnx_infer.py`, all XML scenes and meshes.

Modified: `playground/common/runner.py` (configurable PPO, checkpoints with config, resume, TF-free ONNX export,
rscope), `playground/open_duck_mini_v2/runner.py` (registers the new tasks).

Added: `xml_utils.py`, `duck_base.py`, `randomize_ext.py`, `backflip.py`, `xmls/scene_backflip.xml`,
`common/checkpoint_utils.py`, `common/export_onnx_np.py`, `common/rollout.py`, `common/render.py`.

Dependency changes: TensorFlow / tf2onnx dropped (no Intel-Mac wheels, 700 MB, only used for ONNX export);
`jax[cuda12]` is an optional `cuda` extra so the lock also installs on macOS for CPU smoke tests.

## Behaviour changes worth knowing about

The upstream robot XML sets `<option iterations="1" ls_iterations="5">`, which is a deliberate
speed/accuracy trade for walking rollouts. It is not safe for acrobatics: at that setting a scripted
jump with strong actuators reported 2.77 m of height, and the same motion reaches 0.31 m once the
solver is allowed 4/8 iterations. The backflip task therefore overrides solver iterations (see
`solver_iterations` in its config) rather than trusting the walking defaults.
