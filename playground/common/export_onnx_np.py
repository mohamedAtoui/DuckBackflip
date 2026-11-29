"""TensorFlow-free ONNX export of a Brax PPO policy.

Reproduces the deterministic Brax policy exactly:

    x = (obs - mean) / std                      # running_statistics.normalize
    h = swish(x W0 + b0); ...; logits = h Wn + bn   # MLP with Dense layers named hidden_i
    action = tanh(logits[:, :act_size])          # NormalTanhDistribution.mode()

Same contract as the upstream ``export_onnx.export_onnx`` (input ``obs``, output
``continuous_actions``) so the exported files stay compatible with the robot runtime.
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
IR_VERSION = 9


def _policy_layers(policy_params: Any) -> Sequence[Tuple[np.ndarray, np.ndarray]]:
    layers = policy_params["params"] if "params" in policy_params else policy_params
    out = []
    for i in range(len(layers)):
        layer = layers[f"hidden_{i}"]
        out.append((np.asarray(layer["kernel"], dtype=np.float32), np.asarray(layer["bias"], dtype=np.float32)))
    return out


def build_model(
    mean: np.ndarray,
    std: np.ndarray,
    layers: Sequence[Tuple[np.ndarray, np.ndarray]],
    act_size: int,
    obs_size: int,
) -> onnx.ModelProto:
    initializers = [
        numpy_helper.from_array(mean.reshape(1, -1).astype(np.float32), "obs_mean"),
        numpy_helper.from_array(std.reshape(1, -1).astype(np.float32), "obs_std"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "slice_start"),
        numpy_helper.from_array(np.array([act_size], dtype=np.int64), "slice_end"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "slice_axis"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["obs_centered"]),
        helper.make_node("Div", ["obs_centered", "obs_std"], ["x_0"]),
    ]
    x = "x_0"
    n = len(layers)
    for i, (kernel, bias) in enumerate(layers):
        initializers.append(numpy_helper.from_array(kernel, f"W_{i}"))
        initializers.append(numpy_helper.from_array(bias, f"b_{i}"))
        nodes.append(helper.make_node("MatMul", [x, f"W_{i}"], [f"mm_{i}"]))
        nodes.append(helper.make_node("Add", [f"mm_{i}", f"b_{i}"], [f"lin_{i}"]))
        x = f"lin_{i}"
        if i < n - 1:  # swish on hidden layers only
            nodes.append(helper.make_node("Sigmoid", [x], [f"sig_{i}"]))
            nodes.append(helper.make_node("Mul", [x, f"sig_{i}"], [f"x_{i + 1}"]))
            x = f"x_{i + 1}"
    nodes.append(helper.make_node("Slice", [x, "slice_start", "slice_end", "slice_axis"], ["loc"]))
    nodes.append(helper.make_node("Tanh", ["loc"], ["continuous_actions"]))

    graph = helper.make_graph(
        nodes,
        "brax_ppo_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", obs_size])],
        [helper.make_tensor_value_info("continuous_actions", TensorProto.FLOAT, ["batch", act_size])],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="duck-backflip", opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    return model


def export_onnx(params, act_size: int, ppo_params, obs_size: int, output_path: str = "ONNX.onnx") -> str:
    """Export ``(normalizer, policy, value)`` Brax params to an ONNX file; returns the path."""
    nf = ppo_params.network_factory
    obs_key = nf.get("policy_obs_key", "state") if hasattr(nf, "get") else "state"
    normalizer = params[0]
    mean_tree, std_tree = normalizer.mean, normalizer.std
    mean = np.asarray(mean_tree[obs_key] if isinstance(mean_tree, dict) else mean_tree, dtype=np.float32).reshape(-1)
    std = np.asarray(std_tree[obs_key] if isinstance(std_tree, dict) else std_tree, dtype=np.float32).reshape(-1)
    if not ppo_params.get("normalize_observations", True):
        mean, std = np.zeros(obs_size, np.float32), np.ones(obs_size, np.float32)
    if mean.shape[0] != obs_size:
        raise ValueError(f"normalizer size {mean.shape[0]} != obs_size {obs_size}")
    layers = _policy_layers(params[1])
    hidden = tuple(int(h) for h in nf.policy_hidden_layer_sizes)
    widths = tuple(k.shape[1] for k, _ in layers)
    if widths != hidden + (2 * act_size,):
        raise ValueError(f"policy layer widths {widths} do not match config {hidden + (2 * act_size,)}")
    model = build_model(mean, std, layers, act_size, obs_size)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    return str(output_path)
