import importlib.util
from itertools import product
from pathlib import Path
import subprocess
import sys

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
            options = ["--bundled-cascade"] if phase == "cascade" else []
            args = runner.parse(
                arguments(ep, mode, experts, shared, phase) + ["--plan", "--root", str(tmp_path), *options]
            )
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
                    assert cmd[cmd.index("--ranks") + 1] == f"{ep - 8}-{ep - 1}"
                if "--node-rank" in cmd:
                    assert cmd[cmd.index("--node-rank") + 1] == str(final_node)
                    assert cmd[cmd.index("--nnodes") + 1] == str(ep // 8)
            if phase == "perf":
                assert "--measure-timer" in cmd and "--timer" in cmd and f"0-{ep - 1}" in cmd
            if phase == "cascade":
                assert "flash_cascade.accuracy" in steps[1][1]
                assert len(steps) == (3 if final_node == 0 else 2)


def test_cascade_without_sibling_checkout(tmp_path, monkeypatch):
    # Exercise the actual module entry points in a clean source tree without torchrun or a wheel.
    import shutil

    root = tmp_path / "DeepEP/experiments/megamoe"
    shutil.copytree(runner.ROOT / "flash_cascade", root / "flash_cascade", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(runner, "ROOT", root)
    args = runner.parse(arguments(8, "a4w4", 384, 1, "cascade") + ["--root", str(tmp_path), "--plan"])
    steps, _, output = runner.commands(args, {})
    assert not output.exists()
    assert len(steps) == 3
    (_, golden), (cwd, worker), (report_cwd, report) = steps
    assert "deep_ep_experimental.megamoe.golden" in golden
    assert cwd == report_cwd == root
    assert worker[worker.index("--module") + 1] == "flash_cascade.accuracy"
    assert report[2] == "flash_cascade.report"
    assert str(output) in worker and str(output / "summary.csv") in report
    for module in ("flash_cascade.accuracy", "flash_cascade.report"):
        subprocess.run([sys.executable, "-B", "-m", module, "--help"], cwd=root, check=True, capture_output=True)


def test_cascade_checkout_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "ROOT", tmp_path / "DeepEP/experiments/megamoe")
    sibling = tmp_path / "mega_test"
    custom = tmp_path / "custom"
    for folder in (sibling, custom):
        for name in ("benchmark/flash_accuracy.py", "benchmark/flash_report.py", "backend/flash_cascade.py"):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def selection(*options, env=None):
        args = runner.parse(arguments(8, "a8w4", 448, 0, "cascade") + ["--plan", *options])
        (_, _), (cwd, worker), (report_cwd, report) = runner.commands(args, env or {})[0]
        assert cwd == report_cwd
        return cwd, worker[worker.index("--module") + 1], report[2]

    external = ("benchmark.flash_accuracy", "benchmark.flash_report")
    bundled = (runner.ROOT, "flash_cascade.accuracy", "flash_cascade.report")
    env = {"MEGA_TEST": str(custom)}
    assert selection() == (sibling, *external)
    assert selection(env=env) == (custom, *external)
    assert selection("--mega-test", str(sibling), env=env) == (sibling, *external)
    assert selection("--bundled-cascade", env=env) == bundled
    (custom / "backend/flash_cascade.py").unlink()
    assert selection(env=env) == bundled
    assert "incomplete mega_test" in capsys.readouterr().err
    assert selection("--mega-test", str(tmp_path / "missing")) == bundled
    assert "bundled Flash cascade" in capsys.readouterr().err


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


@pytest.mark.parametrize("phase", ["cpu", "perf"])
def test_a4_schedule_isolated_case(phase, tmp_path):
    args = arguments(32, "a4w4", 384, 1, phase) + ["--root", str(tmp_path), "--bs", "512"]
    env = {"NODE_RANK": "0", "MASTER_ADDR": "head", "HCCL_IF_IP": "head"}
    _, _, original = runner.commands(runner.parse(args), env)
    tuned = runner.parse(args + ["--a4-mte-schedule", "7", "--wave-groups", "4", "--dispatch-slots", "6"])
    steps, _, output = runner.commands(tuned, env)
    assert output != original
    cmd = steps[-1][1]
    cfg = benchmark.load_config(cmd[cmd.index("--config") + 1], "512", numerics="deepgemm-a4w4")
    assert benchmark.flash_options(cfg, 32, "a4w4") == dict(a4_mte_schedule=7, wave_groups=4, dispatch_slots=6)


@pytest.mark.parametrize("ep,mode,s", [(32, "a4w4", 0), (64, "a4w4", 1), (8, "a8w4", 1)])
def test_reject_unsupported_a4_schedule(ep, mode, s):
    with pytest.raises(SystemExit):
        runner.parse(arguments(ep, mode, 384, s, "perf") + ["--a4-mte-schedule", "4"])


def test_a4_reuse_uses_selected_schedule(tmp_path):
    args = runner.parse(arguments(8, "a4w4", 384, 1, "reuse") + ["--a4-mte-schedule", "7", "--root", str(tmp_path)])
    steps, _, _ = runner.commands(args, {})
    command = steps[-1][1]
    assert command[command.index("--a4-mte-schedule") + 1] == "7"
    assert not list(tmp_path.iterdir())
