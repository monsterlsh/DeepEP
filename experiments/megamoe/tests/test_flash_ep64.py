"""Host-only checks for the Flash fast path and its fallbacks."""

from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import numpy as np
import pytest

from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe import api, backend as policy


@pytest.mark.parametrize(
    "experts, options, override, resource, udma, expected",
    [
        (384, {}, "", "", True, "urma"),
        (448, {}, "auto", "dedicated", True, "urma"),
        (320, {}, "", "", True, "mte"),
        (384, {"variable_token_counts": True}, "", "", True, "mte"),
        (384, {"activation": "swiglu_soft_clamp"}, "", "", True, "mte"),
        (384, {}, "mte", "", True, "mte"),
        (384, {}, "urma", "", True, "mte"),
        (384, {}, "", "elastic", True, "mte"),
        (384, {}, "", "", False, "mte"),
    ],
)
def test_flash_reserves_peer_queues_without_switching_compute_plan(
    backend, monkeypatch, experts, options, override, resource, udma, expected
):
    class Group64(backend.dist.ProcessGroup):
        def size(self):
            return 64

    def gather(out, value, **kwargs):
        out[:] = [value] * 64

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: udma)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", resource)
    runtime = Mock(wraps=api._MegaRuntime)
    monkeypatch.setattr(api, "_MegaRuntime", runtime)
    buf = api.SymmBuffer(Group64(), experts, 4096, 6, 5120, 2304, num_shared_experts=1, **options)
    try:
        assert runtime.call_args.kwargs.get("backend", "mte") == expected
        for bs in (1, 256, 257, 1024, 1025, 4096):
            assert policy.select_call_backend(buf, bs) == "mte"
    finally:
        buf.destroy()


def test_clamp_encoding_and_validation(backend, monkeypatch):
    plan = backend.ext.Plan
    forward = plan.forward
    launches = []

    def capture(self, *args):
        launches.append(args[-2:])
        return forward(self, *args[:-2])

    monkeypatch.setattr(plan, "optimized_available", True, raising=False)
    monkeypatch.setattr(plan, "forward", capture)
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    w1, w2 = api.transform_weights_for_mega_moe(*raw)
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    buf = backend.buffer
    api.fp8_fp4_mega_moe(y, w1, w2, buf, activation_clamp=10)
    api.fp8_fp4_mega_moe(y, w1, w2, buf, activation="swiglu_soft_clamp", activation_clamp=10)
    for limit in (None, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="activation_clamp"):
            api.fp8_fp4_mega_moe(y, w1, w2, buf, activation="swiglu_soft_clamp", activation_clamp=limit)
    with pytest.raises(ValueError, match="fp8xfp4"):
        monkeypatch.setattr(buf, "mma_type", "fp8xfp8")
        api.fp8_fp4_mega_moe(y, w1, w2, buf, activation="swiglu_soft_clamp", activation_clamp=10)
    assert launches == [(True, 10.0), (True, -10.0)]


def test_flash_resident_ub_budget():
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    source = Path(__file__).with_name("flash_ub_test.cpp")
    subprocess.run([compiler, "-std=c++17", "-fsyntax-only", str(source)], check=True)
