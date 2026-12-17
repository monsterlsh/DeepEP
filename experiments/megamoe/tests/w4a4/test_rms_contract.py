import numpy as np
import pytest

from deep_ep_experimental.megamoe import benchmark, golden, reference


@pytest.mark.parametrize("mode", ["deepgemm-a4w4", "deepgemm-a8w4"])
def test_rms_cache_key_and_bf16_order(mode):
    config = dict(numerics=mode, seed=1234,
                  model=dict(hidden=5120, intermediate_hidden=2304, num_shared_experts=1, num_experts=384, num_topk=6))
    spec = golden.contract(config, 8, 32, "fp8", "balanced", 0)
    changed = golden.contract(dict(config, rms_eps=1e-6), 8, 32, "fp8", "balanced", 0)
    assert "rms_eps" not in spec and changed["rms_eps"] == 1e-6
    with pytest.raises(ValueError, match="epsilon"):
        benchmark.numerical_settings(dict(config, rms_eps=0.0))
    rng = np.random.default_rng(1234)
    combined = rng.normal(size=(3, 5120)).astype(np.float32)
    combined[0] = 0
    gamma = reference.rms_weight_data(5120, 1234)
    rounded = reference.bf16(combined)
    expected = reference.bf16(rounded * (1 / np.sqrt((rounded ** 2).mean(1, keepdims=True) + 1e-6)) * gamma)
    np.testing.assert_array_equal(reference.combine_rms_norm(combined, gamma, 1e-6), expected)
