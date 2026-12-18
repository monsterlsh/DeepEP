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
        (384, {}, "", "", True, "hybrid"),
        (448, {}, "auto", "dedicated", True, "hybrid"),
        (384, {"mma_type": "fp4xfp4", "route_weight_before_quant": True}, "", "", True, "hybrid"),
        (448, {"mma_type": "fp4xfp4", "route_weight_before_quant": True, "combine_transport": "hybrid"},
         "auto", "dedicated", True, "hybrid"),
        (384, {"num_shared_experts": 0, "combine_transport": "hybrid"}, "auto", "dedicated", True, "hybrid"),
        (384, {"combine_transport": "mte"}, "", "", True, "mte"),
        (384, {"num_shared_experts": 0}, "", "", True, "mte"),
        (448, {"num_shared_experts": 0}, "auto", "dedicated", True, "mte"),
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
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kw: 160 << 20)
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: udma)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", resource)
    runtime = Mock(wraps=api._MegaRuntime)
    monkeypatch.setattr(api, "_MegaRuntime", runtime)
    capacity = 1024 if options.get("mma_type") == "fp4xfp4" or options.get("combine_transport") == "hybrid" else 4096
    buf = api.SymmBuffer(
        Group64(), experts, capacity, 6, 5120, 2304, ranks_per_node=8, **{"num_shared_experts": 1, **options}
    )
    try:
        assert runtime.call_args.kwargs.get("backend", "mte") == expected
        assert buf.peer_queues_reserved == (expected == "hybrid")
        assert not buf._urma_capable
        for bs in (1, 256, 257, 1024, 1025, 4096):
            if bs <= capacity:
                assert policy.select_call_backend(buf, bs) == "mte"
    finally:
        buf.destroy()


@pytest.mark.parametrize("failure", ["local", "remote"])
def test_failed_combine_bank_init_closes_runtime_on_every_rank(backend, monkeypatch, failure):
    class Group8(backend.dist.ProcessGroup):
        def size(self):
            return 8

    def initialize(*args):
        backend.events.append("banks")
        if failure == "local":
            raise RuntimeError("injected bank failure")

    def gather(out, value, **kwargs):
        out[:] = [value] * 8
        if "banks" in backend.events and failure == "remote":
            out[-1] = ("injected bank failure", None)

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kw: 160 << 20)
    monkeypatch.setattr(backend.ext, "_init_combine_banks", initialize, raising=False)
    with pytest.raises(ValueError, match="injected bank failure"):
        api.SymmBuffer(Group8(), 384, 1, 6, 5120, 2304, route_weight_before_quant=True,
                       combine_transport="mte", early_reduce=True)
    assert backend.events[-2:] == ["banks", "close"]
    assert backend.events.count("close") == 1


@pytest.mark.parametrize("shared", [0, 1], ids=["A8W4-S0", "A8W4-A8W8"])
def test_a8w4_shared_plan_and_forward_arguments(backend, monkeypatch, shared):
    """Check the public API up to the native launch, including plan reuse across BS changes."""
    plan = backend.ext.Plan
    original = plan.forward
    monkeypatch.setattr(plan, "optimized_available", True, raising=False)
    plans = Mock(wraps=plan)
    monkeypatch.setattr(backend.ext, "Plan", plans)
    launches = []

    def capture(self, *args):
        launches.append(args)
        return original(self, *args[:-2])

    monkeypatch.setattr(plan, "forward", capture)
    buf = api.SymmBuffer(
        backend.dist.ProcessGroup(), 4, 1025, 2, 1024, 256, num_shared_experts=shared, route_weight_before_quant=True
    )
    try:
        raw = weights()
        for w, _ in raw:
            w.npu_format = 2
        routed = api.transform_weights_for_mega_moe(*raw, layout="tiled")
        fp8 = [
            (Tensor(np.ones((1, n, k)), "float8_e4m3fn"), Tensor(np.full((1, n, k // 64, 2), 127), "float8_e8m0fnu"))
            for n, k in ((512, 1024), (1024, 256))
        ]
        w1, w2 = api.transform_weights_for_mega_moe(*fp8, shared=True)
        kwargs = dict(shared_l1_weights=w1, shared_l2_weights=w2)
        for bs in (256, 257, 1, 1024, 1025, 256):
            y = Tensor(np.zeros((bs, buf.hidden)), "bfloat16")
            api.fp8_fp4_mega_moe(y, *routed, buf, activation_clamp=10, **(kwargs if shared else {}))
            args = launches[-1]
            assert args[0].shape == (bs, buf.hidden) and args[0].dtype == "float8_e4m3fn"
            assert args[4].dtype == args[5].dtype == "uint8"
            assert args[9:13] == ((w1[0], w2[0], w1[1], w2[1]) if shared else (None,) * 4)
            assert args[13] is y and args[-2:] == (True, 10.0)
        assert len(launches) == 6
        assert plans.call_count == 5
        for call in plans.call_args_list:
            assert call.args[6:8] == (True, shared)  # is_a8w4, shared_experts
            assert call.args[13] is True  # route_weight_before_quant
        with pytest.raises(ValueError, match="Shared expert count"):
            api.fp8_fp4_mega_moe(y, *routed, buf, activation_clamp=10, **({} if shared else kwargs))
        assert len(launches) == 6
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


def test_flash_count_policy_and_window_reuse(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    # Compile the real tiling structs and window constructors without the Ascend SDK.
    tiling = tmp_path / "kernel_tiling/kernel_tiling.h"
    tiling.parent.mkdir()
    tiling.touch()
    math = tmp_path / "op_common/op_host/util/math_util.h"
    math.parent.mkdir(parents=True)
    math.write_text(
        """#pragma once
namespace Ops::Base {
template<class T> constexpr T CeilDiv(T a, T b) { return (a + b - 1) / b; }
template<class T> constexpr T CeilAlign(T a, T b) { return CeilDiv(a, b) * b; }
}
"""
    )
    source = Path(__file__).with_name("flash_count_test.cpp")
    output = tmp_path / "flash_count_test"
    subprocess.run(
        [compiler, "-std=c++17", f"-I{tmp_path}", f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(output)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(output)], check=True, timeout=30)


def test_bf16_shared_fallback_retains_group_routing(backend, monkeypatch):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return 64

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * 64))
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    plans = []

    class Plan(backend.ext.Plan):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)
            plans.append((args[7], kwargs.get("external_shared_experts", 0)))

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    buf = api.SymmBuffer(Group(), 384, 512, 6, 5120, 2304, num_shared_experts=1)
    try:
        buf.prepare(512)
        buf._prepare(512, call_backend="mte", force_s0_mte=True)
        buf.prepare(512)
        assert plans == [(1, 0), (0, 1)]
    finally:
        buf.destroy()
