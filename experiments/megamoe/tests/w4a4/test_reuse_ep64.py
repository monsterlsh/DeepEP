"""Host checks for the Flash launch sequence, counters and stale-output detection."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from . import reuse_ep64 as reuse


def test_exact_epoch_wrap_and_matrix():
    assert [case.bs for case in reuse.ROUNDS] == [1] + [257] * 63 + [1, 256, 257, 256, 1]
    assert all(a != b for a, b in zip(reuse.ROUNDS, reuse.ROUNDS[1:]))
    assert all(a != b for a, b in zip(reuse.ROUNDS, reuse.ROUNDS[64:]))
    assert reuse.ROUNDS[0].routing != reuse.ROUNDS[64].routing
    assert reuse.DELAYED_ROUNDS == (64, 66)
    assert {e: reuse.late_source(e, 64) for e in reuse.EXPERTS} == {384: 48, 448: 56}
    assert {e: reuse.late_source(e, 8) for e in reuse.EXPERTS} == {384: 7, 448: 7}
    assert {e: reuse.late_source(e, 16) for e in reuse.EXPERTS} == {384: 15, 448: 14}
    assert {e: reuse.late_source(e, 32) for e in reuse.EXPERTS} == {384: 25, 448: 28}
    args = reuse.parse_args(["--matrix"])
    assert set(args.scenarios) == set(product((384, 448), (0, 1), ("a4w4", "a8w4")))
    for experts, shared, mode in args.scenarios:
        config = reuse.configuration(experts, shared, mode)
        assert config["model"]["num_experts"] == experts and config["model"]["num_shared_experts"] == shared
        assert config["numerics"] == f"deepgemm-{mode}"
    with pytest.raises(SystemExit):
        reuse.parse_args(["--matrix", "--shared", "0"])
    single = reuse.parse_args(["--num-experts", "448", "--routed-mode", "a8w4", "--shared", "0"])
    assert single.scenarios == [(448, 0, "a8w4")]


@pytest.mark.parametrize("value", [0, np.nan, np.inf])
def test_missing_or_nonfinite_isolated_row_fails(value):
    output = np.ones((257, 64), np.float32)
    output[254] = value
    counts = np.ones(6)
    with pytest.raises(AssertionError, match="empty output row"):
        reuse.verify_round(0, reuse.PREFILL[0], output, None, counts, counts)


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("world", [8, 16, 32, 64])
def test_receive_counts_include_late_source_and_empty_experts(experts, world):
    local = experts // world
    histograms = np.zeros((world, len(reuse.CASES), experts), dtype=np.int64)
    for src in range(world):
        offset = (src + 1) % world * local
        for i, case in enumerate(reuse.CASES):
            histograms[src, i, offset : offset + 6] = case.bs
    late = reuse.late_source(experts, world)
    target = (late + 1) % world
    actual = reuse.receive_counts(histograms, target, world)
    for case in reuse.CASES:
        np.testing.assert_array_equal(actual[case], [case.bs] * 6 + [0] * (local - 6))
    with pytest.raises(ValueError, match="Incomplete"):
        reuse.receive_counts(histograms[:-1], target, world)
    histograms[late, 0] = 0
    with pytest.raises(ValueError, match="Invalid source"):
        reuse.receive_counts(histograms, target, world)


class Array(np.ndarray):
    def copy_(self, data):
        self[:] = data

    def clone(self):
        return self.copy()

    def npu(self):
        return self

    cpu = float = npu

    def numpy(self):
        return np.asarray(self)


@pytest.mark.parametrize(
    "mode,shared,experts,fault",
    [
        ("a4w4", 1, 384, None),
        ("a4w4", 0, 448, None),
        ("a8w4", 1, 448, None),
        ("a8w4", 0, 384, None),
        ("a4w4", 1, 448, "stale"),
        ("a8w4", 0, 384, "counts"),
    ],
)
@pytest.mark.parametrize("world,transport", [(8, "mte"), (64, "hybrid")])
def test_isolated_then_queued_reuse(monkeypatch, mode, shared, experts, fault, world, transport):
    config = reuse.configuration(experts, shared, mode)
    config["model"].update(hidden=64, intermediate_hidden=64)
    rank = reuse.late_source(experts, world)
    events, windows = [], []
    flags = (7 if shared else 3) if mode == "a4w4" and world == 8 and not fault else 0
    group = SimpleNamespace(
        rank=lambda: rank, size=lambda: world, all_gather=lambda values, stage: [values] * world,
        barrier=lambda stage: events.append(stage),
    )
    torch = SimpleNamespace(
        npu=SimpleNamespace(synchronize=lambda: events.append("sync")),
        int32=np.int32, bfloat16=np.float32, float8_e4m3fn=np.uint8, float8_e8m0fnu=np.uint8,
        full=lambda shape, fill, device, dtype: np.full(shape, fill, dtype=dtype).view(Array),
        from_numpy=lambda x: x.view(Array),
    )

    class Window:
        last_launched_backend = "mte_optimized"
        routed_mode = mode

        def __init__(self, group, **kw):
            assert not windows or windows[-1].closed
            assert kw["mma_type"] == ("fp4xfp4" if mode == "a4w4" else "fp8xfp4")
            assert kw["num_max_tokens_per_rank"] == 257 and kw["route_weight_before_quant"]
            assert kw["a4_mte_schedule"] == (flags if len(windows) == len(reuse.CASES) else 0)
            self.peer_queues_reserved = kw["combine_transport"] == "hybrid"
            self.closed, self.launches = False, []
            self.topk_idx = np.empty((257, 6), np.int32).view(Array)
            self.topk_weights = np.empty((257, 6), np.float32).view(Array)
            if mode == "a4w4":
                self.x_fp4 = np.empty((257, 32), np.uint8).view(Array)
                self.x_fp4_sf = np.empty((257, 2), np.uint8).view(Array)
            if shared or mode == "a8w4":
                self.x = np.empty((257, 64), np.uint8).view(Array)
                self.x_sf = np.empty((257, 2), np.uint8).view(Array)
            windows.append(self)

        def validate_inputs(self, bs):
            assert not self.launches

        prepare = validate_inputs

        def destroy(self):
            self.closed = True

    def forward(out, buffer, *, cumulative_local_expert_recv_stats, activation_clamp):
        assert activation_clamp == 10.0
        bs = len(out)
        ids = buffer.topk_idx[:bs]
        x = buffer.x_fp4 if mode == "a4w4" else buffer.x
        out[:] = (1 + ids.sum(axis=1) + x[:bs].sum(axis=1))[:, None]
        counts = np.bincount(ids.ravel(), minlength=experts).reshape(world, -1)
        cumulative_local_expert_recv_stats += world * counts[rank]
        index = len(buffer.launches)
        if index == 64 and fault == "stale":
            out[:] = buffer.launches[0]
        if index in (64, 65) and fault == "counts":
            # The final total is correct, but round 64 must still fail.
            cumulative_local_expert_recv_stats[0] += 1 if index == 64 else -1
        buffer.launches.append(out.copy())
        events.append(bs)

    monkeypatch.setattr(reuse.api, "SymmBuffer", Window)
    monkeypatch.setattr(reuse.api, "fp4_fp4_mega_moe" if mode == "a4w4" else "fp8_fp4_mega_moe", forward)
    monkeypatch.setattr(reuse, "prepare_weights", lambda *args: ((), {}))
    monkeypatch.setattr(reuse.time, "sleep", lambda delay: events.append(("delay", delay)))
    if fault:
        with pytest.raises(AssertionError, match="round=64"):
            reuse.run_scenario(torch, group, config, transport, 20)
        return
    report = reuse.run_scenario(torch, group, config, transport, 20, a4_mte_schedule=flags)
    assert report["a4_mte_schedule"] == flags
    assert report["passed"] and report["ep_size"] == world
    assert report["peer_queues_reserved"] == (transport == "hybrid")
    assert len(windows) == 1 + len(reuse.CASES) and all(w.closed for w in windows)
    assert all(len(w.launches) == 1 and not w.peer_queues_reserved for w in windows[:-1])
    assert [len(out) for out in windows[-1].launches] == [case.bs for case in reuse.ROUNDS]
    start = max(i for i, event in enumerate(events) if event == "reuse session ready")
    assert events[start + 1 : start + 65] == [1] + [257] * 63
    for index in reuse.DELAYED_ROUNDS:
        before = events.index(f"before late source round={index}")
        assert events[before + 1 : before + 3] == [("delay", 0.02), reuse.ROUNDS[index].bs]
