"""Check Flash batch_launch or torchrun reports. Set DEEPEP_MEGAMOE_TEST_EP for other EP sizes."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from deep_ep_experimental.megamoe.benchmark import load_config, resolve_input
from deep_ep_experimental.megamoe.performance import summarize_timer_pair

from . import BATCHES, EP, EXPERTS, SCENARIOS, config_path

LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "batch_launch.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=EXPERTS, ids=lambda e: f"E{e}")
def experts(request):
    return request.param


def launch_command(experts, routed, shared, mode, hosts):
    command = [
        sys.executable,
        str(LAUNCHER),
        "--hosts-file",
        str(hosts),
        "--ep-size",
        str(EP),
        "--config",
        str(config_path(experts, shared)),
        "--bs-values",
        ",".join(map(str, BATCHES)),
        "--mode",
        mode,
        "--input",
        "fp8",
        "--routing",
        "balanced",
        "--no-timer" if mode == "accuracy" else "--measure-timer",
    ]
    # The JSON defaults to A4W4. Never override it with A8W4 for an A4W4 test.
    if routed == "a8w4":
        command.extend(["--numerics", "deepgemm-a8w4"])
    return command


@pytest.fixture(scope="module", params=SCENARIOS.values(), ids=SCENARIOS.keys())
def scenario(request):
    return request.param


@pytest.mark.parametrize("mode", ["accuracy", "perf"])
@pytest.mark.skipif(EP % 8 != 0, reason="batch_launch uses full eight-rank hosts. Direct torchrun reports are supported.")
def test_flash_launch_plan(tmp_path, scenario, mode):
    """Exercise the real launcher in plan-only mode for both routed precisions."""
    routed, shared = scenario
    hosts = tmp_path / "hosts.json"
    hosts.write_text(json.dumps({"hosts": [f"192.0.2.{i + 1}" for i in range(EP // 8)]}), encoding="utf-8")
    env = dict(
        os.environ,
        CONDA_BASE="/opt/conda",
        CONDA_ENV="test",
        ASCEND_ENV="/opt/cann/set_env.sh",
        SHARED_CODE=str(LAUNCHER.parents[3]),
        SSH_AUTH="key",
        SSH_PORT="22",
        REMOTE_USER="test",
        MASTER_PORT="29654",
        SHMEM_PORT="26733",
    )
    cmd = launch_command(EXPERTS[0], routed, shared, mode, hosts)
    result = subprocess.run([*cmd, "--plan"], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert len(plan["hosts"]) * 8 == EP
    assert plan["config"]["model"]["num_shared_experts"] == shared
    assert plan["config"]["numerics"] == f"deepgemm-{routed}"
    assert tuple(plan["config"]["bs_values"]) == BATCHES
    assert plan["mode"] == mode and plan["measure_timer"] is (mode == "perf")
    assert plan["timer"] is (mode == "perf")


@pytest.fixture(scope="module", params=["accuracy", "perf"])
def archive(request, experts, scenario):
    """Keep the original W4A4 archive names. S0 launches require a separate opt-in."""
    routed, shared = scenario
    mode = request.param
    suite = "W4A8" if routed == "a8w4" else "W4A4"
    if not shared:
        suite += "_S0"
    key = f"DEEPEP_{suite}_E{experts}_{mode.upper()}"
    directory = os.environ.get(key)
    if not directory:
        if os.environ.get(f"DEEPEP_RUN_NPU_{suite}_TEST") != "1":
            pytest.skip(f"No EP{EP} results. Set {key} to a batch_launch or benchmark output directory")
        command = launch_command(experts, routed, shared, mode, os.environ["HOSTS_FILE"])
        result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
        print(result.stdout)
        result.check_returncode()
        outputs = [s.removeprefix("[OUTPUT] ") for s in result.stdout.splitlines() if s.startswith("[OUTPUT] ")]
        assert len(outputs) == 1
        directory = outputs[0]
    return Path(directory), mode


def check_manifest(manifest, config, mode, rank, bs, *, multi_bs=False):
    routed = config["numerics"].removeprefix("deepgemm-")
    shared = config["model"]["num_shared_experts"]
    assert manifest["rank"] == rank and manifest["ep_size"] == EP
    assert manifest["mode"] == mode and manifest["measurement"] == "full_moe"
    assert manifest["input"] == "fp8" and manifest["routing"] == "balanced"
    assert manifest["config"]["model"] == config["model"]
    assert manifest["config"]["seed"] == config["seed"]
    assert manifest["config"]["numerics"] == config["numerics"]
    assert manifest["config"]["shared_weight_bits"] == 8
    assert manifest["config"]["bs_values"] == (list(BATCHES) if multi_bs else [bs])
    assert manifest["numerical_contract"] == f"deepgemm_{routed}_pre_quant_v1"
    assert manifest["api"] == ("fp4_fp4_mega_moe" if routed == "a4w4" else "fp8_fp4_mega_moe")
    assert manifest["routed_mode"] == manifest["routed_gmm1"] == manifest["routed_gmm2"] == routed
    assert manifest["shared_mode"] == ("a8w8" if shared else None)
    assert manifest["route_weight_before_quant"] is True and manifest["activation_clamp"] == 10
    assert manifest["paired_timer"] is (mode == "perf")


def check_accuracy(reports, bs, hidden, routed):
    # Older archives have only rank-level metrics. Never mix the two schemas.
    token_fields = {"max_token_relative_rmse", "token_relative_rmse_limit", "token_rmse_atol", "worst_token_index"}
    has_tokens = any(token_fields.intersection(r) for r in reports)
    assert sorted(r["rank"] for r in reports) == list(range(EP))
    for row in reports:
        assert row["numerical_contract"] == f"deepgemm_{routed}_pre_quant_v1"
        assert row["policy"] == "cpu_mixed_error"
        assert row["checked_token_count"] == row["total_tokens"] == bs
        assert row["elements"] == bs * hidden
        assert (row["diff_thd"], row["pct_thd"], row["max_diff"]) == (0.01, 0.05, 0.1)
        assert row["passed"] is True and row["finite"] is True
        assert 0 <= row["relative_rmse"] <= row["relative_rmse_limit"] == 0.02
        if has_tokens:
            assert token_fields <= row.keys()
            assert 0 <= row["max_token_relative_rmse"] <= row["token_relative_rmse_limit"] == 0.02
            assert row["token_rmse_atol"] == 2.0**-14
            assert type(row["worst_token_index"]) is int and 0 <= row["worst_token_index"] < bs
        assert row["counts_equal"] is True and row["cumulative_counts_equal"] is True
        assert 0 <= row["bad_elements"] <= 0.05 * row["elements"]
        assert 0 <= row["max_mixed_error"] <= 0.1


def check_timers(samples, report):
    assert len(samples) == report["ranks"] == EP
    assert report["samples_per_mode"] == 60
    expected = summarize_timer_pair(samples)
    assert expected["samples_per_mode"] == 60
    for mode in ("timer0", "timer1"):
        assert report[mode] == pytest.approx(expected[mode])
    assert report["overhead_pct"] == pytest.approx(expected["overhead_pct"])


@pytest.mark.parametrize("bs", BATCHES, ids=lambda n: f"BS{n}")
def test_flash_ep64(archive, experts, scenario, bs):
    routed, shared = scenario
    directory, mode = archive
    # batch_launch uses one process group per BS. Direct torchrun can run the
    # original six-BS JSON in one group, preserving the same SymmBuffer.
    multi_bs = (directory / "rank_0" / "manifest.json").is_file()
    root = directory if multi_bs else directory / f"bs_{bs}"
    config = load_config(config_path(experts, shared), numerics=f"deepgemm-{routed}")
    rank_dirs = [root / f"rank_{rank}" for rank in range(EP)]
    for rank, folder in enumerate(rank_dirs):
        check_manifest(read(folder / "manifest.json"), config, mode, rank, bs, multi_bs=multi_bs)
    case = rank_dirs[0] / f"bs_{bs}"
    if mode == "accuracy":
        check_accuracy(read(case / "accuracy.json"), bs, config["model"]["hidden"], routed)
    else:
        samples = [read(folder / f"bs_{bs}" / "timer_samples.json") for folder in rank_dirs]
        check_timers(samples, read(case / "timer_pair.json"))


def test_reject_hybrid_or_mislabelled_runs(scenario):
    routed, shared = scenario
    config = load_config(config_path(448, shared), "32", numerics=f"deepgemm-{routed}")
    manifest = dict(
        rank=0,
        ep_size=EP,
        mode="accuracy",
        measurement="full_moe",
        input="fp8",
        routing="balanced",
        config=config,
        numerical_contract=f"deepgemm_{routed}_pre_quant_v1",
        api="fp4_fp4_mega_moe" if routed == "a4w4" else "fp8_fp4_mega_moe",
        routed_mode=routed,
        routed_gmm1=routed,
        routed_gmm2=routed,
        shared_mode="a8w8" if shared else None,
        route_weight_before_quant=True,
        activation_clamp=10,
        paired_timer=False,
    )
    check_manifest(manifest, config, "accuracy", 0, 32)
    with pytest.raises(AssertionError):
        check_manifest(dict(manifest, ep_size=8 if EP != 8 else 64), config, "accuracy", 0, 32)
    with pytest.raises(AssertionError):
        check_manifest(manifest, config, "accuracy", 0, 32, multi_bs=True)
    other = "a8w4" if routed == "a4w4" else "a4w4"
    other_api = "fp4_fp4_mega_moe" if other == "a4w4" else "fp8_fp4_mega_moe"
    with pytest.raises(AssertionError):
        check_manifest({**manifest, "api": other_api}, config, "accuracy", 0, 32)
    for key in ("routed_mode", "routed_gmm1", "routed_gmm2"):
        with pytest.raises(AssertionError):
            check_manifest({**manifest, key: other}, config, "accuracy", 0, 32)
    for wrong_shared in ("a8w4", None if shared else "a8w8"):
        with pytest.raises(AssertionError):
            check_manifest({**manifest, "shared_mode": wrong_shared}, config, "accuracy", 0, 32)


@pytest.mark.parametrize("shared", [0, 1])
def test_a4w4_requires_prequantized_inputs(shared):
    config = load_config(config_path(384, shared))
    assert resolve_input(config, None) == "fp8"
    with pytest.raises(ValueError, match="requires --input fp8"):
        resolve_input(config, "bf16")


def test_reject_missing_ranks_sampled_tokens_and_incorrect_counts():
    reports = [
        dict(
            rank=rank,
            numerical_contract="deepgemm_a4w4_pre_quant_v1",
            policy="cpu_mixed_error",
            checked_token_count=32,
            total_tokens=32,
            elements=32 * 5120,
            bad_elements=0,
            max_mixed_error=0,
            relative_rmse=0.02,
            relative_rmse_limit=0.02,
            max_token_relative_rmse=0.019,
            token_relative_rmse_limit=0.02,
            token_rmse_atol=2.0**-14,
            worst_token_index=31,
            diff_thd=0.01,
            pct_thd=0.05,
            max_diff=0.1,
            passed=True,
            finite=True,
            counts_equal=True,
            cumulative_counts_equal=True,
        )
        for rank in range(EP)
    ]
    check_accuracy(reports, 32, 5120, "a4w4")
    with pytest.raises(AssertionError):
        check_accuracy(reports[:-1], 32, 5120, "a4w4")
    with pytest.raises(AssertionError):
        check_accuracy(reports, 32, 5120, "a8w4")
    for change in (
        dict(rank=0),
        dict(checked_token_count=2),
        dict(counts_equal=False),
        dict(cumulative_counts_equal=False),
        dict(bad_elements=8193),
        dict(max_mixed_error=0.101),
        dict(relative_rmse=0.021),
        dict(relative_rmse_limit=0.5),
        dict(max_token_relative_rmse=0.3),
        dict(token_relative_rmse_limit=0.3),
        dict(token_rmse_atol=0.01),
        dict(worst_token_index=32),
    ):
        with pytest.raises(AssertionError):
            check_accuracy([*reports[:-1], {**reports[-1], **change}], 32, 5120, "a4w4")


def test_timer_pair_requires_slowest_rank_per_iteration():
    # Shift the straggler each iteration. Neither the fastest rank nor the
    # maximum of per-rank medians can reproduce the reference percentiles.
    samples = [
        [
            dict(timer=timer, duration_us=[(100 if rank == i % EP else 20) + 10 * timer for i in range(30)])
            for timer in (False, True, True, False)
        ]
        for rank in range(EP)
    ]
    report = dict(
        ranks=EP,
        samples_per_mode=60,
        timer0=dict(p50_us=100, p95_us=100, p99_us=100),
        timer1=dict(p50_us=110, p95_us=110, p99_us=110),
        overhead_pct=10,
    )
    check_timers(samples, report)
    with pytest.raises(AssertionError):
        check_timers(samples, dict(report, timer0=dict(report["timer0"], p50_us=20)))
    samples[-1][-1]["duration_us"].pop()
    with pytest.raises(ValueError, match="sample counts"):
        check_timers(samples, report)
