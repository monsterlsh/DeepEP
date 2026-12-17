import importlib.util
from itertools import product
from pathlib import Path

import pytest

from deep_ep_experimental.megamoe import benchmark


def load_runner():
    spec = importlib.util.spec_from_file_location("flash_case", Path(__file__).parents[1] / "scripts/flash_case.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_runner()


def arguments(ep, mode, e, s, phase):
    return [phase, "--ep", str(ep), "--mode", mode, "--experts", str(e), "--shared", str(s)]


@pytest.mark.parametrize("ep", [8, 16, 32, 64])
def test_all_acceptance_plans(ep, tmp_path):
    for mode, experts, shared in product(("a4w4", "a8w4"), (384, 448), (0, 1)):
        for phase in ("golden", "cpu", "perf", "cascade", "before"):
            if phase == "before" and mode == "a4w4":
                continue
            args = runner.parse(arguments(ep, mode, experts, shared, phase) + ["--plan", "--root", str(tmp_path)])
            final_node = ep // 8 - 1
            steps, env, output = runner.commands(args, {"NODE_RANK": str(final_node)})
            assert not output.exists()
            assert env["DEEPEP_MEGAMOE_TEST_EP"] == str(ep) and env["DEEPEP_MEGAMOE_BACKEND"] == "mte"
            for _, cmd in steps:
                if "--config" in cmd:
                    cfg = benchmark.load_config(cmd[cmd.index("--config") + 1], numerics="deepgemm-" + mode)
                    assert (cfg["model"]["num_experts"], cfg["model"]["num_shared_experts"]) == (experts, shared)
                    assert tuple(cfg["bs_values"]) == runner.BS
                if "--ranks" in cmd:
                    assert cmd[cmd.index("--ranks") + 1] == f"{ep-8}-{ep-1}"
                if "--node-rank" in cmd:
                    assert cmd[cmd.index("--node-rank") + 1] == str(final_node)
                    assert cmd[cmd.index("--nnodes") + 1] == str(ep // 8)
            if phase == "perf":
                assert "--measure-timer" in cmd and "--timer" in cmd and f"0-{ep - 1}" in cmd
            if phase == "cascade":
                assert any("benchmark.flash_accuracy" in cmd for _, cmd in steps)


def test_no_fabricated_before_or_hybrid():
    with pytest.raises(SystemExit):
        runner.parse(arguments(8, "a4w4", 384, 0, "before"))
    with pytest.raises(SystemExit):
        runner.parse(arguments(32, "a4w4", 448, 1, "perf") + ["--variant", "hybrid"])
    args = runner.parse(arguments(16, "a4w4", 448, 1, "cpu"))
    with pytest.raises(ValueError, match="NODE_RANK"):
        runner.commands(args, {})


@pytest.mark.parametrize("variant", ["rms", "early", "hybrid", "random", "skewed", "clock"])
def test_optional_profile(tmp_path, variant):
    phase = "perf" if variant in ("clock", "hybrid") else "cpu"
    args = runner.parse(arguments(64, "a8w4", 384, 1, phase) + ["--variant", variant, "--root", str(tmp_path)])
    steps, env, _ = runner.commands(args, {"NODE_RANK": "1", "MASTER_ADDR": "head", "HCCL_IF_IP": "worker"})
    cmd = steps[-1][1]
    cfg = benchmark.load_config(cmd[cmd.index("--config") + 1], numerics="deepgemm-a8w4")
    if variant == "early":
        assert cfg["early_reduce"]
    if variant == "hybrid":
        assert cfg["combine_transport"] == "hybrid" and env["DEEPEP_MEGAMOE_BACKEND"] == "auto"
    if variant == "rms":
        assert cfg["rms_eps"] == 1e-6
    if variant == "clock":
        assert cmd[cmd.index("--clock-align") + 1] == "1"
    if variant in ("random", "skewed"):
        assert cmd[cmd.index("--routing") + 1] == variant


def test_published_case_commands_match_matrix():
    import csv
    import shlex

    docs = runner.ROOT / "docs"

    def read_rows(stem):
        with (docs / f"flash-{stem}.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    main, deferred = read_rows("cases"), read_rows("deferred")
    keys = set()
    for row in main:
        commands = [v for v in row.values() if v.startswith("python ")]
        parsed = [runner.parse(shlex.split(command)[2:]) for command in commands]
        case = parsed[0]
        key = (case.ep, case.experts, case.mode, case.shared, *case.bs)
        assert len(key) == 5 and key not in keys
        keys.add(key)
        assert row["ID"] == f"EP{key[0]}-{key[2].upper()}-E{key[1]}-S{key[3]}-BS{key[4]}"
        phases = ["cpu", "cascade", "perf"] + (["before"] if case.mode == "a8w4" else [])
        assert [a.phase for a in parsed] == phases + ["golden"] + phases
        for i, a in enumerate(parsed):
            assert (a.ep, a.experts, a.mode, a.shared) == key[:4]
            assert a.bs == (case.bs if i < len(phases) else list(runner.BS))
    assert keys == set(product((8, 16, 32, 64), (384, 448), ("a4w4", "a8w4"), (0, 1), runner.BS))
    assert len({r["ID"] for r in deferred}) == len(deferred) == 200
    for row in deferred:
        commands = [v for v in row.values() if v.startswith("python ")]
        assert commands and all(runner.parse(shlex.split(v)[2:]).plan for v in commands)
