"""CPU verification of the opt-in EP64 path, before measuring a single launch."""
import json
from unittest.mock import Mock

import pytest

from api_test_support import quantized_backend as backend
from deep_ep_experimental.megamoe import api, backend as policy
from deep_ep_experimental.megamoe.benchmark import check_hybrid_schedule, flash_options, load_config
from deep_ep_experimental.megamoe.hybrid_cases import cases, main
from deep_ep_experimental.megamoe.hybrid_schedule import ALL, Hybrid, effective_schedule


@pytest.mark.parametrize("mode", ["a8w4", "a4w4"])
@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("mask", [0, 1, 2, 3, 256, ALL])
def test_hybrid_banks_and_queue_lifetime(backend, monkeypatch, mode, experts, early, mask):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return 64

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * 64))
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: True)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kw: 160 << 20)
    init = Mock()
    monkeypatch.setattr(backend.ext, "_init_combine_banks", init, raising=False)
    plans = []

    class Plan(backend.ext.Plan):
        def __init__(self, *args, **kw):
            super().__init__(*args)
            plans.append(kw)

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    model = dict(num_experts=experts, num_shared_experts=1, num_topk=6, hidden=5120, intermediate_hidden=2304)
    opts = dict(combine_transport="hybrid", early_reduce=early, hybrid_schedule=mask)
    config = dict(model=model, bs_values=[1024], flash_profiles={f"{mode}/64/{experts}/1/1024": opts})
    assert flash_options(config, 64, mode) == opts
    assert flash_options(config, 32, mode) == {}
    a4 = mode == "a4w4"
    buf = api.SymmBuffer(Group(), num_max_tokens_per_rank=1024, ranks_per_node=8,
                         mma_type="fp4xfp4" if a4 else "fp8xfp4", route_weight_before_quant=True, **model, **opts)
    try:
        assert buf.peer_queues_reserved
        for bs in (512, 1024, 32, 512):
            buf.prepare(bs)
        assert len(plans) == 3
        assert all(p.get("hybrid_schedule", 0) == mask for p in plans)
        assert all(p["peer_put"] and p.get("early_reduce", False) is early for p in plans)
        if early:
            init.assert_called_once_with(4096, 160 << 20, 64, experts // 64, 1024, a4)
        else:
            init.assert_not_called()
    finally:
        buf.destroy()
    # The bank stride follows capacity even for a later call with a smaller BS.
    active = effective_schedule(mask, mode, experts, 512, early)
    schedule = dict(peer_put=1, hybrid_schedule=mask, hybrid_effective=active, hybrid_leading=0,
                    hybrid_progress=int(bool(mask & 2)), routed_bits=4 if a4 else 8,
                    combine_banks=1 + early, combine_bank_bytes=60 << 20)
    res = dict(flash_schedule=schedule, prepared_bs=512, max_tokens=1024, symmetric_buffer_bytes=160 << 20)
    check_hybrid_schedule(opts, res, model, mode, True)
    enabled = effective_schedule(mask, mode, experts, 256, early)
    small = dict(res, prepared_bs=256, flash_schedule=dict(schedule, hybrid_effective=enabled,
                                                          hybrid_leading=enabled & 1, hybrid_progress=0))
    check_hybrid_schedule(opts, small, model, mode, True)
    for k, v in schedule.items():
        with pytest.raises(RuntimeError, match="mismatch"):
            check_hybrid_schedule(opts, dict(res, flash_schedule={**schedule, k: v + 1}), model, mode, True)
    with pytest.raises(RuntimeError, match="mismatch"):
        check_hybrid_schedule(opts, res, model, mode, False)
    with pytest.raises(RuntimeError, match="symmetric"):
        check_hybrid_schedule(opts, dict(res, symmetric_buffer_bytes=(1 + early) * (60 << 20) - 1), model, mode, True)
    check_hybrid_schedule({"combine_transport": "mte"}, {}, model, mode, False)


@pytest.mark.parametrize("world", [8, 16, 32, 64])
def test_no_hybrid_schedule_on_other_paths(backend, monkeypatch, world):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return world

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * world))
    with pytest.raises(ValueError, match="hybrid_schedule"):
        api.SymmBuffer(Group(), 384, 1024, 6, 5120, 2304, ranks_per_node=8, num_shared_experts=1,
                       route_weight_before_quant=True, combine_transport="mte" if world == 64 else "hybrid",
                       hybrid_schedule=1)


def test_performance_profiles(tmp_path):
    out = tmp_path / "matrix"
    main(["--output-dir", str(out)])
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest) == len({row["case"] for row in manifest}) == 72
    assert sum(row["trace"] for row in manifest) == 6
    assert sum(row["same_as"] is not None for row in manifest) == 6
    for row in manifest:
        config = load_config(out / row["config_file"])
        mode = config["numerics"].split("-")[1]
        options = flash_options(config, 64, mode)
        bs, = config["bs_values"]
        trace = mode == "a8w4" and bs == 1024
        assert all((arg in row["args"]) == trace for arg in ("--timer", "--measure-timer", "--timer-ranks", "0-63"))
        assert config["iters"] == (30 if trace else 60)
        assert options["hybrid_schedule"] == {"base": 0, "p20": 3, "full": ALL}[row["profile"]]
        assert options["early_reduce"] == (row["profile"] != "base")
        assert row["hybrid_effective"] == sum(Hybrid[name] for name in row["features"])


def test_single_factor():
    assert ALL == 16383
    for row in cases(Hybrid.LEADING | Hybrid.PREFETCH_G2, early=False):
        if row["profile"] == "full":
            assert not set(row["features"]) & {"LEADING", "INTERLEAVE", "PREFETCH_G2", "WINDOW", "QUIET_OVERLAP"}
    assert effective_schedule(256, "a8w4", 384, 256, False) == 256
    assert effective_schedule(128, "a8w4", 448, 128, False) == 129
    assert effective_schedule(ALL, "a4w4", 448, 32, True) == 2049
    assert effective_schedule(ALL, "a4w4", 384, 512, True) == 12290
    assert effective_schedule(ALL, "a8w4", 448, 512, True) == 9314
    assert effective_schedule(ALL, "a8w4", 384, 1024, True) == 8318
    assert effective_schedule(ALL, "a8w4", 448, 1024, False) == 8826
