"""Check that the TF-free ONNX exporter matches Brax's deterministic policy bit-for-bit (1e-5)."""

import sys

import jax
import jax.numpy as jp
import numpy as np
import onnxruntime as ort
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from ml_collections import config_dict

from playground.common.export_onnx_np import export_onnx


def main(obs_size: int = 59, act_size: int = 14, out: str = "videos/tmp/test_policy.onnx") -> int:
    key = jax.random.PRNGKey(0)
    obs_sizes = {"state": (obs_size,), "privileged_state": (obs_size + 7,)}
    networks = ppo_networks.make_ppo_networks(
        observation_size=obs_sizes,
        action_size=act_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
    key, k_pol, k_val, k_obs = jax.random.split(key, 4)
    policy_params = networks.policy_network.init(k_pol)
    value_params = networks.value_network.init(k_val)
    normalizer = running_statistics.init_state({k: jp.zeros(v) for k, v in obs_sizes.items()})
    batch = {k: 3.0 * jax.random.normal(k_obs, (256,) + v) + 1.5 for k, v in obs_sizes.items()}
    normalizer = running_statistics.update(normalizer, batch)
    params = (normalizer, policy_params, value_params)

    ppo_params = config_dict.create(
        normalize_observations=True,
        network_factory=config_dict.create(
            policy_hidden_layer_sizes=(512, 256, 128),
            value_hidden_layer_sizes=(512, 256, 128),
            policy_obs_key="state",
            value_obs_key="privileged_state",
        ),
    )
    path = export_onnx(params, act_size, ppo_params, obs_size, output_path=out)

    policy = ppo_networks.make_inference_fn(networks)((normalizer, policy_params), deterministic=True)
    obs = np.asarray(jax.random.normal(jax.random.PRNGKey(1), (200, obs_size)) * 2.0, dtype=np.float32)
    ref = np.stack([np.asarray(policy({"state": o, "privileged_state": np.zeros(obs_size + 7, np.float32)}, key)[0]) for o in obs])

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    batched = sess.run(None, {"obs": obs})[0]
    single = np.concatenate([sess.run(None, {"obs": o[None]})[0] for o in obs])
    err_b, err_s = np.abs(batched - ref).max(), np.abs(single - ref).max()
    print(f"max |onnx - brax|: batched {err_b:.2e}, single {err_s:.2e}, output shape {batched.shape}")
    ok = err_b < 1e-5 and err_s < 1e-5 and batched.shape == (200, act_size)
    print("ONNX export test", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
