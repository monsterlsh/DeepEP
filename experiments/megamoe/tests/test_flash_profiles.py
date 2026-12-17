import pytest

from deep_ep_experimental.megamoe.benchmark import flash_options
from deep_ep_experimental.megamoe import api
from api_test_support import quantized_backend as backend


@pytest.mark.parametrize("routed", ["a8w4", "a4w4"])
@pytest.mark.parametrize("bs", [32, 64, 128, 256, 512, 1024])
def test_exact_profile_selection(routed, bs):
    row = dict(wave_groups=4, dispatch_slots=3, early_reduce=True, combine_transport="mte")
    config = dict(model=dict(num_experts=448, num_shared_experts=1), bs_values=[bs],
                  flash_profiles={f"{routed}/64/448/1/{bs}": row})
    assert flash_options(config, 64, routed) == row
    assert flash_options(config, 32, routed) == {}
    assert flash_options(config, 64, "a8w4" if routed == "a4w4" else "a4w4") == {}
    assert flash_options(dict(config, wave_groups=6), 64, routed)["wave_groups"] == 6
    with pytest.raises(ValueError, match="one launch"):
        flash_options(dict(config, bs_values=[bs, 257]), 64, routed)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize("world", [8, 24, 64, 128])
def test_tuned_plan_and_bank_lifetime(backend, monkeypatch, mma, world):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return world

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * world))
    init = []
    plans = []
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kw: 160 << 20)
    monkeypatch.setattr(backend.ext, "_init_combine_banks", lambda *args: init.append(args), raising=False)

    class Plan(backend.ext.Plan):
        def __init__(self, *args, **kw):
            super().__init__(*args)
            plans.append(kw)

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    options = dict(mma_type=mma, route_weight_before_quant=True, combine_transport="mte",
                   early_reduce=True, wave_groups=4, dispatch_slots=3)
    buf = api.SymmBuffer(Group(), 384, 1024, 6, 5120, 2304, **options)
    try:
        for bs in (32, 1024, 32):
            buf.prepare(bs)
        assert init == [(4096, 160 << 20, world, 384 // world, 1024, mma == "fp4xfp4")]
        assert len(plans) == 2
        for plan in plans:
            assert plan["early_reduce"] and plan["wave_groups"] == 4 and plan["dispatch_slots"] == 3
            assert plan.get("is_a4w4", False) == (mma == "fp4xfp4")
    finally:
        buf.destroy()
    with pytest.raises(ValueError, match="dispatch_slots"):
        api.SymmBuffer(Group(), 384, 1024, 6, 5120, 2304, **dict(options, dispatch_slots=1))
