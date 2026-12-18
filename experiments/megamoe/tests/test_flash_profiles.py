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


def test_batch_node_round_trip_of_flash_config(tmp_path):
    import json
    from pathlib import Path
    from deep_ep_experimental.megamoe.benchmark import load_config

    config = json.loads((Path(__file__).parent / "w4a4/flash_ep64_e384.json").read_text())
    config.update(combine_transport="mte", wave_groups=4, dispatch_slots=3, early_reduce=True,
                  flash_profiles={"a4w4/8/384/1/128": {"wave_groups": 2}}, rms_eps=1e-6)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(config))
    parsed = load_config(path, "128")
    assert parsed["rms_eps"] == 1e-6
    assert flash_options(parsed, 8, "a4w4") == dict(
        wave_groups=4, dispatch_slots=3, early_reduce=True, combine_transport="mte"
    )
    path.write_text(json.dumps(dict(config, invalid=True)))
    with pytest.raises(ValueError, match="schema"):
        load_config(path)


@pytest.mark.parametrize("world", [8, 16, 32])
@pytest.mark.parametrize("shared,schedule", [(0, 3), (1, 7)])
def test_a4_mte_schedule_reaches_workspace_and_plan(backend, monkeypatch, world, shared, schedule):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return world

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * world))
    seen = []

    class Plan(backend.ext.Plan):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)
            seen.append(("plan", kwargs["a4_mte_schedule"]))

    def workspace(*args, **kwargs):
        seen.append(("workspace", kwargs["a4_mte_schedule"]))
        return 4096

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kwargs: 160 << 20)
    monkeypatch.setattr(backend.ext, "max_workspace_bytes", workspace, raising=False)
    kwargs = dict(mma_type="fp4xfp4", route_weight_before_quant=True, num_shared_experts=shared)
    buf = api.SymmBuffer(Group(), 384, 512, 6, 5120, 2304, a4_mte_schedule=schedule, **kwargs)
    try:
        buf.prepare(512)
        assert seen == [("workspace", schedule), ("plan", schedule)]
    finally:
        buf.destroy()

    for invalid in ([4, 8] if not shared else [8]):
        with pytest.raises(ValueError, match="a4_mte_schedule"):
            api.SymmBuffer(Group(), 384, 512, 6, 5120, 2304, a4_mte_schedule=invalid, **kwargs)
