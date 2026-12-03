# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import sys

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api
from api_test_support import DTYPES, Tensor, quantized_backend as quantized_backend, weights


@pytest.mark.parametrize("bf16", [False, True])
def test_public_workflow_output_stats_timer_and_preparation_reuse(backend, bf16):
    b = backend.buffer
    assert b.x.shape == (17, 1024) and b.x_sf.shape == (17, 32)
    original = b.x
    assert b.allocate_inputs() is b and b.x is original
    x = Tensor(np.ones((17, 1024)), "bfloat16") if bf16 else None
    b.validate_inputs(17, x=x)
    b.prepare(17)
    b.prepare(17)
    y, stats = Tensor(np.zeros((17, 1024)), "bfloat16"), Tensor([7, 11], "int32")
    assert api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=stats, x=x) is None
    np.testing.assert_array_equal(y.data, 3)
    np.testing.assert_array_equal(stats.data, [9, 14])
    timer = b.allocate_timer()
    assert not timer.data.any()
    api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=stats, x=x, timer=timer)
    np.testing.assert_array_equal(stats.data, [11, 17])
    launches = [event[1] for event in backend.events if isinstance(event, tuple) and event[0] == "launch"]
    assert launches[0][8] is None and launches[1][8] is timer
    assert (launches[0][1] is None) == bf16
    assert launches[0][-1] is y and launches[1][-1] is y
    assert (
        sum(event == ("prepare", 17) for event in backend.events if isinstance(event, tuple) and event[0] == "prepare")
        == 1
    )
    assert stats.streams == [b._runtime.stream, b._runtime.stream]
    assert b.workspace_bytes == 4096 and b.symmetric_buffer_bytes == 2 << 20
    b.prepare(1)
    assert b._plan.bs == 1 and b._plan_bs == 1


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_fp4_and_packed_e8m0_are_reinterpreted_without_numeric_cast(backend, dtype):
    raw = np.arange(512 * 64, dtype=np.uint8).reshape(1, 512, 64)
    # Distinct row-dependent bytes expose both weight and scale column mismatches.
    row_ids = np.arange(512, dtype=np.uint16)
    raw[0, :, 0] = row_ids % 256
    raw[0, :, 1] = row_ids // 256
    sf = np.empty((1, 512, 4), dtype=np.uint8)
    sf[0, :, 0] = row_ids % 256
    sf[0, :, 1] = row_ids // 256
    sf[0, :, 2:] = np.array([129, 140], dtype=np.uint8)
    pair = Tensor(raw.view(DTYPES[dtype]), dtype), Tensor(sf.view(np.int32), "int32")
    order = np.array([*range(128), *range(256, 384), *range(128, 256), *range(384, 512)])
    prepared = api.transform_weights_for_mega_moe(pair, pair)
    for idx, (weight, scale) in enumerate(prepared):
        rows = order if idx == 0 else np.arange(512)
        np.testing.assert_array_equal(weight.data, raw[:, rows])
        np.testing.assert_array_equal(scale.data, sf[:, rows].reshape(1, 512, 2, 2))
        assert weight.dtype == "uint8" and scale.dtype == "float8_e8m0fnu"
        assert weight.npu_format == 50
    assert sum(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events) == 3
    planar_weight, planar_scale = prepared[0].select(False)
    np.testing.assert_array_equal(planar_weight.data, raw)
    np.testing.assert_array_equal(planar_scale.data, sf.reshape(1, 512, 2, 2))


def test_shared_fp4_preparation_retains_planar_weights_and_scales(backend):
    raw = np.arange(512 * 64, dtype=np.uint8).reshape(1, 512, 64)
    sf = np.arange(512 * 4, dtype=np.uint8).reshape(1, 512, 2, 2)
    pair = Tensor(raw, "uint8"), Tensor(sf, "float8_e8m0fnu")
    for weight, scale in api.transform_weights_for_mega_moe(pair, pair, shared=True):
        np.testing.assert_array_equal(weight.data, raw)
        np.testing.assert_array_equal(scale.data, sf)


@pytest.mark.parametrize("bf16", [False, True])
def test_routed_layout_switches_with_actual_bs_without_hot_path_cast(backend, bf16):
    b = backend.buffer
    b.num_max_tokens_per_rank = 4096
    b.x = Tensor(np.zeros((4096, 1024)), "float8_e4m3fn")
    b.x_sf = Tensor(np.zeros((4096, 32)), "float8_e8m0fnu")
    b.topk_idx = Tensor(np.tile([0, 1], (4096, 1)), "int32")
    b.topk_weights = Tensor(np.ones((4096, 2)), "float32")
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    raw[0][0].data[:, :, 0] = np.arange(512, dtype=np.uint16) % 251
    w1, w2 = api.transform_weights_for_mega_moe(*raw)
    # Preparing weights must not share writable storage with the caller's raw scales.
    assert w1.select(False)[1].untyped_storage().data_ptr() != raw[0][1].untyped_storage().data_ptr()
    casts = sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)
    for bs in (96, 256, 257, 4096, 96):
        output = Tensor(np.zeros((bs, 1024)), "bfloat16")
        x = Tensor(np.ones((bs, 1024)), "bfloat16") if bf16 else None
        api.fp8_fp4_mega_moe(output, w1, w2, b, x=x)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        selected = w1.select(bs <= 256)
        assert launch[4] is selected[0] and launch[6] is selected[1]
        assert b._plan.bs == bs  # actual BS, not max capacity or per-expert M
    assert sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events) == casts
    with pytest.raises(ValueError, match="keep its returned l1 pair intact"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((257, 1024)), "bfloat16"), tuple(w1), w2, b)


@pytest.mark.parametrize("layout", [True, False])
@pytest.mark.parametrize("index", [0, 1])
def test_prepared_layout_mutation_is_not_silently_cached(backend, layout, index):
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    w1, _ = api.transform_weights_for_mega_moe(*raw)
    tensor = w1.select(layout)[index]
    tensor.add_(Tensor(np.ones(tensor.shape), tensor.dtype))
    # Even requesting the other layout must fail rather than using an out-of-date copy.
    with pytest.raises(ValueError, match="modified in-place"):
        w1.select(not layout)


def test_fp4_transform_rejects_double_preparation(backend):
    pair = Tensor(np.zeros((1, 256, 64)), "uint8"), Tensor(np.ones((1, 256, 2, 2)), "float8_e8m0fnu")
    pair[0].npu_format = 50
    with pytest.raises(ValueError, match="already converted NZ"):
        api.transform_weights_for_mega_moe(pair, pair)


def test_routed_transform_rejects_incomplete_gate_up_pair(backend):
    pair = Tensor(np.zeros((1, 128, 64)), "uint8"), Tensor(np.ones((1, 128, 2, 2)), "float8_e8m0fnu")
    with pytest.raises(ValueError, match="divisible by 128"):
        api.transform_weights_for_mega_moe(pair, pair)


@pytest.mark.parametrize("weight_format", [29, 50])
def test_prepared_fp4_nz_variants_reach_launch(backend, weight_format):
    w1, w2 = weights()
    w1[0].npu_format = w2[0].npu_format = weight_format
    api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), w1, w2, backend.buffer)
    assert any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("name", ["l1_weights", "l2_weights", "shared_l1_weights", "shared_l2_weights"])
@pytest.mark.parametrize("weight_format", [2, 4, 51, 52, 53, 54])
def test_invalid_fp4_layout_rejected_with_tensor_context_before_launch(backend, name, weight_format):
    b = backend.buffer
    b.num_shared_experts = 2
    pairs = dict(zip(("l1_weights", "l2_weights", "shared_l1_weights", "shared_l2_weights"), (*weights(), *weights())))
    pairs[name][0].npu_format = weight_format
    with pytest.raises(ValueError, match=rf"{name}:.*got format={weight_format}, dtype=uint8, shape="):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), sym_buffer=b, **pairs)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_format_cast_returning_nd_fails_at_preparation(backend, monkeypatch):
    monkeypatch.setattr(sys.modules["torch_npu"], "npu_format_cast", lambda t, *a, **k: t)
    pair = (Tensor(np.zeros((1, 256, 64)), "uint8"), Tensor(np.full((1, 256, 2, 2), 127), "float8_e8m0fnu"))
    with pytest.raises(ValueError, match="l1_weights:.*got format=2"):
        api.transform_weights_for_mega_moe(pair, pair)


def _fp4_buffer(backend, max_tokens=17, shared=0, method=None):
    return api.SymmBuffer(
        backend.buffer.group, 4, max_tokens, 2, 1024, 256, num_shared_experts=shared, mma_type="fp4xfp4",
        a4w4_method=method,
    )


def _raw_weights():
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    return raw


@pytest.mark.parametrize("method", [None, "nd"])
@pytest.mark.parametrize("explicit_input", [False, True])
def test_a4w4_buffer_allocates_packed_activations_and_plans(backend, method, explicit_input):
    buf = _fp4_buffer(backend, method=method)
    try:
        assert buf.x.shape == (17, 512) and buf.x.dtype == "uint8"
        assert buf.x_sf.shape == (17, 32) and buf.x_sf.dtype == "float8_e8m0fnu"
        assert buf.timer_enabled
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        buf.topk_idx.data[:] = [0, 1]
        buf.topk_weights.data[:] = [0.4, 0.6]
        # 预量化 A4W4 输入：buffer 中 2 元素/字节打包数据 + E8M0 scale。
        buf.x.data[:] = np.arange(17 * 512, dtype=np.uint8).reshape(17, 512) % 251
        buf.x_sf.data[:] = 127
        buf.validate_inputs(17)
        w1, w2 = api.transform_weights_for_mega_moe(*_raw_weights(), mma_type="fp4xfp4", a4w4_method=method)
        packed = (buf.x, buf.x_sf)
        if explicit_input:
            packed = (Tensor(255 - buf.x.data, "uint8"), Tensor(buf.x_sf.data - 2, "float8_e8m0fnu"))
        api.fp4_fp4_mega_moe(y, w1, w2, buf, x=packed if explicit_input else None)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        assert launch[0].dtype == "uint8" and launch[1].dtype == "float8_e8m0fnu"
        np.testing.assert_array_equal(launch[0].data, packed[0].data)
        np.testing.assert_array_equal(launch[1].data, packed[1].data)
        assert launch[8] is None and launch[-1] is y
        assert buf._plan.args[5] is False and buf._plan.args[6] is True
        assert buf.a4w4_method == "nd"
        assert len(buf._plan.args) == 12 and buf._plan.args[-1] == buf.symmetric_buffer_bytes
        assert launch[4] is w1[0] and launch[5] is w2[0]
    finally:
        buf.destroy()


@pytest.mark.parametrize("bs", [17, 96, 256, 257])
def test_a4w4_keeps_planar_gmm1_layout_for_every_bs(backend, bs):
    buf = _fp4_buffer(backend, max_tokens=max(257, bs))
    try:
        buf.topk_idx.data[:] = [0, 1]
        buf.topk_weights.data[:] = [0.5, 0.5]
        w1, w2 = api.transform_weights_for_mega_moe(*_raw_weights(), mma_type="fp4xfp4")
        x = Tensor(np.ones((bs, 1024)), "bfloat16")
        api.fp4_fp4_mega_moe(Tensor(np.zeros((bs, 1024)), "bfloat16"), w1, w2, buf, x=x)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        assert launch[4] is w1[0]
        assert launch[0] is x and launch[1] is None
        assert buf._plan.bs == bs
    finally:
        buf.destroy()


def test_a4w4_rejects_wrong_buffer_or_unpacked_scales(backend):
    buf = _fp4_buffer(backend)
    try:
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        with pytest.raises(ValueError, match="fp4xfp4"):
            api.fp4_fp4_mega_moe(y, *weights(), backend.buffer)
        with pytest.raises(ValueError, match="E8M0 scales"):
            api.fp4_fp4_mega_moe(y, *weights(), buf, x=(Tensor(np.zeros((17, 512)), "uint8"), None))
        with pytest.raises(ValueError, match="x must be BF16"):
            api.fp4_fp4_mega_moe(y, *weights(), buf, x=Tensor(np.zeros((17, 512)), "bfloat16"))
    finally:
        buf.destroy()


def test_a4w4_timer_and_shared_experts_stay_available(backend):
    buf = _fp4_buffer(backend, shared=2)
    try:
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        timer = buf.allocate_timer()
        assert not timer.data.any()
        options = dict(mma_type="fp4xfp4")
        w1, w2 = api.transform_weights_for_mega_moe(*_raw_weights(), **options)
        sw1, sw2 = api.transform_weights_for_mega_moe(*_raw_weights(), shared=True, **options)
        api.fp4_fp4_mega_moe(y, w1, w2, buf, shared_l1_weights=sw1, shared_l2_weights=sw2, timer=timer)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        assert launch[8] is timer
        assert launch[9] is sw1[0] and launch[11] is sw1[1]
    finally:
        buf.destroy()


def test_a4w4_nd_preserves_packed_rows_and_scales_without_format_casts(backend):
    rng = np.random.default_rng(17)
    raw = _raw_weights()
    for packed, scale in raw:
        packed.data = rng.integers(256, size=(*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)[..., ::2]
        scale.data[:] = rng.integers(116, 136, size=scale.shape, dtype=np.uint8)
    prepared = api.transform_weights_for_mega_moe(*raw, mma_type="fp4xfp4", a4w4_method="nd")
    for (packed, scale), (weight, sf) in zip(raw, prepared):
        assert weight.is_contiguous() and weight.npu_format == 2
        np.testing.assert_array_equal(weight.data, packed.data)
        np.testing.assert_array_equal(sf.data, scale.data)
    assert not any(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)


@pytest.mark.parametrize("slot", range(4))
def test_a4w4_rejects_native_pairs_with_nz_storage(backend, slot):
    buf = _fp4_buffer(backend, shared=2)
    try:
        raw = _raw_weights()
        options = dict(mma_type="fp4xfp4")
        pairs = [
            *api.transform_weights_for_mega_moe(*raw, **options),
            *api.transform_weights_for_mega_moe(*raw, shared=True, **options),
        ]
        # Pre-protocol-9 A4W4 NZ pairs used the same public tuple shape.
        pairs[slot][0].npu_format = 29
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        with pytest.raises(ValueError, match="format="):
            api.fp4_fp4_mega_moe(y, *pairs[:2], buf, *pairs[2:])
        assert not any(isinstance(e, tuple) and e[0] == "launch" for e in backend.events)
    finally:
        buf.destroy()


@pytest.mark.parametrize("nz_slot", [None, 0, 1, 2, 3], ids=("all_nd", "routed_l1", "routed_l2", "shared_l1", "shared_l2"))
def test_a4w4_accepts_plain_nd_pairs_alongside_legacy_nz(backend, nz_slot):
    raw = _raw_weights()
    w1, w2 = api.transform_weights_for_mega_moe(*raw, mma_type="fp4xfp4")
    sw1, sw2 = api.transform_weights_for_mega_moe(*raw, mma_type="fp4xfp4", shared=True)
    pairs = [w1, tuple(w2), tuple(sw1), tuple(sw2)]
    if nz_slot is not None:
        pairs[nz_slot] = api.transform_weights_for_mega_moe(*raw, shared=nz_slot >= 2)[nz_slot % 2]
    buf = _fp4_buffer(backend, shared=2)
    try:
        backend.events.clear()
        api.fp4_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *pairs[:2], buf, *pairs[2:])
        launch = next(e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch")
        casts = [e for e in backend.events if isinstance(e, tuple) and e[0] == "format_cast"]
        if nz_slot is None:
            assert not casts
        else:
            source = pairs[0].select(False)[0] if nz_slot == 0 else pairs[nz_slot][0]
            assert casts == [("format_cast", source, 2)]
        for slot, arg in enumerate((4, 5, 9, 10)):
            assert launch[arg].npu_format == 2 and launch[arg].is_contiguous()
            if nz_slot != slot:
                assert launch[arg] is pairs[slot][0]
    finally:
        buf.destroy()


@pytest.mark.parametrize("mma_type,method", [("fp4xfp4", "nz"), ("fp4xfp4", "foo"), ("fp8xfp4", "nd")])
def test_a4w4_method_must_match_mma_type(backend, mma_type, method):
    with pytest.raises(ValueError, match="a4w4_method"):
        api.SymmBuffer(backend.buffer.group, 4, 17, 2, 1024, 256, mma_type=mma_type, a4w4_method=method)
    with pytest.raises(ValueError, match="a4w4_method"):
        api.transform_weights_for_mega_moe(*_raw_weights(), mma_type=mma_type, a4w4_method=method)


def test_prepare_checks_a4w4_method_across_ranks(backend, monkeypatch):
    buf = _fp4_buffer(backend, method="nd")
    try:
        def mismatched(output, value, **kwargs):
            assert value == (None, (17, "nd"))
            output[:] = [value, (None, (17, "nz"))]

        monkeypatch.setattr(backend.dist, "all_gather_object", mismatched)
        with pytest.raises(ValueError, match="ranks disagree"):
            buf.prepare(17)
        assert buf._plan is None
    finally:
        buf.destroy()


@pytest.mark.parametrize("legacy_format", [None, 50, 29])
def test_a4w4_routed_and_shared_gmms_read_packed_nd(backend, monkeypatch, legacy_format):
    # Each expert, gate/up row, K block, and nibble must survive preparation independently.
    rng = np.random.default_rng(137)
    routed, shared = _raw_weights(), _raw_weights()
    for weight, scale in (*routed, *shared):
        weight.data[:] = rng.integers(256, size=weight.shape, dtype=np.uint8)
        scale.data[:] = rng.integers(117, 135, size=scale.shape, dtype=np.uint8)
    if legacy_format == 29:
        torch_npu = sys.modules["torch_npu"]
        cast = torch_npu.npu_format_cast

        def legacy_cast(tensor, acl_format, **kwargs):
            result = cast(tensor, acl_format, **kwargs)
            if kwargs.get("input_dtype") == torch_npu.float4_e2m1fn_x2:
                result.npu_format = 29  # Some stacks report the parent format for packed FP4.
            return result

        monkeypatch.setattr(torch_npu, "npu_format_cast", legacy_cast)
    options = {"mma_type": "fp4xfp4"} if legacy_format is None else {}
    w1, w2 = api.transform_weights_for_mega_moe(*routed, **options)
    sw1, sw2 = api.transform_weights_for_mega_moe(*shared, shared=True, **options)
    buf = _fp4_buffer(backend, shared=2)
    try:
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        backend.events.clear()
        api.fp4_fp4_mega_moe(y, w1, w2, buf, shared_l1_weights=sw1, shared_l2_weights=sw2)
        launch = next(e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch")
        for (raw, scale), weight_arg, scale_arg in zip((*routed, *shared), (4, 5, 9, 10), (6, 7, 11, 12)):
            assert launch[weight_arg].npu_format == 2 and launch[weight_arg].is_contiguous()
            np.testing.assert_array_equal(launch[weight_arg].data, raw.data)
            np.testing.assert_array_equal(launch[scale_arg].data, scale.data)
        casts = [e[2] for e in backend.events if isinstance(e, tuple) and e[0] == "format_cast"]
        assert casts == ([] if legacy_format is None else [2] * 4)
    finally:
        buf.destroy()


@pytest.mark.parametrize("index", range(4), ids=("routed_l1", "routed_l2", "shared_l1", "shared_l2"))
def test_w4a8_rejects_native_a4w4_weight_pairs(backend, index):
    raw = _raw_weights()
    routed = api.transform_weights_for_mega_moe(*raw)
    shared = api.transform_weights_for_mega_moe(*raw, shared=True)
    native = api.transform_weights_for_mega_moe(*raw, mma_type="fp4xfp4", shared=index >= 2)
    pairs = [*routed, *shared]
    pairs[index] = native[index % 2]
    backend.buffer.num_shared_experts = 2
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    with pytest.raises(ValueError):
        api.fp8_fp4_mega_moe(y, pairs[0], pairs[1], backend.buffer, pairs[2], pairs[3])
    assert not any(isinstance(e, tuple) and e[0] == "launch" for e in backend.events)


def test_a4w4_reuses_legacy_conversions_until_a_weight_changes(backend):
    w1, w2 = api.transform_weights_for_mega_moe(*_raw_weights())
    sw1, sw2 = api.transform_weights_for_mega_moe(*_raw_weights(), shared=True)
    buf = _fp4_buffer(backend, shared=2)
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    try:
        def launch():
            backend.events.clear()
            api.fp4_fp4_mega_moe(y, w1, w2, buf, sw1, sw2)
            casts = [e for e in backend.events if isinstance(e, tuple) and e[0] == "format_cast"]
            call = next(e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch")
            return casts, call[9]

        _, first = launch()
        casts, second = launch()
        assert not casts and second is first
        sw1[0].add_(Tensor(1, "uint8"))
        casts, updated = launch()
        assert [e[2] for e in casts] == [2] and casts[0][1] is sw1[0]
        assert updated is not first
        np.testing.assert_array_equal(updated.data, first.data + 1)

        previous = sw1
        sw1, _ = api.transform_weights_for_mega_moe(*_raw_weights(), shared=True)
        sw1[0].add_(Tensor(3, "uint8"))
        assert previous[0]._version == sw1[0]._version
        casts, replaced = launch()
        assert [e[1] for e in casts] == [sw1[0]]
        np.testing.assert_array_equal(replaced.data, first.data + 3)
        assert len(buf._unpacked_w4a8_weights) == 4

        class InferenceWeight(Tensor):
            @property
            def _version(self):
                raise RuntimeError("Inference tensors do not track version counter")

        sw1[0].__class__ = InferenceWeight
        for _ in range(2):
            casts, decoded = launch()
            assert [e[1] for e in casts] == [sw1[0]]
            np.testing.assert_array_equal(decoded.data, replaced.data)
        assert "shared_l1_weights" not in buf._unpacked_w4a8_weights

        w1, w2 = api.transform_weights_for_mega_moe(*_raw_weights(), mma_type="fp4xfp4")
        sw1, sw2 = api.transform_weights_for_mega_moe(*_raw_weights(), mma_type="fp4xfp4", shared=True)
        casts, native = launch()
        assert not casts and native is sw1[0] and not buf._unpacked_w4a8_weights
    finally:
        buf.destroy()
