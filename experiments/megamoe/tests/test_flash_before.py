# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("flash_before", TESTS.parent / "scripts/flash_before.py")
before = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(before)


def arguments(config, bs="32,128"):
    return before.parse([
        "--config", str(config), "--bs-values", bs, "--output-dir", "result", "--golden-dir", "golden",
    ])


@pytest.mark.parametrize("ep", (8, 16, 32, 64))
@pytest.mark.parametrize("experts,shared", [(384, 0), (384, 1), (448, 0), (448, 1)])
def test_old_wheel_uses_current_cpu_contract_without_shadowing_runtime(ep, experts, shared):
    config = TESTS / "w4a4" / f"flash_ep64_e{experts}{'_s0' if not shared else ''}.json"
    old_path = sys.path.copy()
    old_api = sys.modules.get("deep_ep_experimental.megamoe.api")
    cfg = before.configuration(arguments(config), ep)
    benchmark, golden, performance, reference = before.helpers()
    assert sys.path == old_path and sys.modules.get("deep_ep_experimental.megamoe.api") is old_api
    assert all(Path(m.__file__).parent == before.HELPERS for m in (benchmark, golden, performance, reference))
    assert cfg["bs_values"] == [32, 128] and cfg["model"]["num_shared_experts"] == shared
    assert cfg["model"]["num_experts"] == experts
    spec = golden.contract(cfg, ep, 32, "fp8", "balanced", 0)
    assert spec["numerical_contract"] == "deepgemm_a8w4_pre_quant_v1"
    assert spec["world"] == ep and spec["route_weight_before_quant"] and spec["activation_clamp"] == 10.0
    assert spec["weight_storage"] == dict(routed="FP4_E2M1", shared="FP8_E4M3")


def test_reject_other_profiles_and_duplicate_batches(tmp_path):
    config = TESTS / "w4a4/flash_ep64_e384.json"
    with pytest.raises(ValueError, match="distinct"):
        before.configuration(arguments(config, "64,64"), 8)
    with pytest.raises(ValueError, match="Expected EP"):
        before.configuration(arguments(config), 4)
    model = json.loads(config.read_text(encoding="utf-8"))
    model["rms_eps"] = 1e-6
    changed = tmp_path / "rms.json"
    changed.write_text(json.dumps(model), encoding="utf-8")
    with pytest.raises(ValueError, match="standard profile"):
        before.configuration(arguments(changed), 8)


def test_wheel_identity_and_timer_required(tmp_path):
    path = tmp_path / "_build_info.json"
    build = dict(source_sha256=before.SOURCE_SHA256, megamoe=dict(timer=True, enabled=True))
    path.write_text(json.dumps(build), encoding="utf-8")
    assert before.check_build(path) == build
    for bad in [dict(build, source_sha256="other"), dict(build, megamoe=dict(timer=False, enabled=True)), {}]:
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(RuntimeError, match="b4adf14e"):
            before.check_build(path)


def test_helper_fingerprint_normalizes_line_endings(tmp_path):
    path = tmp_path / "helpers.py"
    module = SimpleNamespace(__file__=str(path))
    for newline in (b"\n", b"\r\n"):
        path.write_bytes(b"a" + newline + b"b" + newline)
        assert before.source_hash(module) == hashlib.sha256(b"a\nb\n").hexdigest()


def test_golden_reports_old_numerical_drift_and_count_mismatch(tmp_path):
    cfg = before.configuration(arguments(TESTS / "w4a4/flash_ep64_e384.json", "2"), 8)
    benchmark, golden, _, _ = before.helpers()
    spec = golden.contract(cfg, 8, 2, "fp8", "balanced", 0)
    path = golden.cache_path(tmp_path, spec, 0)
    path.parent.mkdir()
    output = np.full((2, 5120), 0.001, np.float32)
    counts = np.zeros(48, np.int64)
    counts[:12] = 1
    selected = np.arange(2, dtype=np.int64)
    meta = dict(contract=spec, rank=0, sha256=golden.digest(output, counts, selected))
    np.savez(path, output=output, counts=counts, selected=selected, metadata=json.dumps(meta))

    def tensor(array):
        value = SimpleNamespace(numpy=lambda: array)
        value.float = value.cpu = lambda: value
        return value

    group = SimpleNamespace(all_gather=lambda report, stage: [report])

    def check(values, stats):
        [report] = benchmark.accuracy(
            cfg, 0, 8, 2, tensor(values), tensor(counts), 0, "balanced", tensor(stats),
            group=group, golden_dir=tmp_path, input_kind="fp8",
        )
        return report

    assert check(output, 7 + 2 * counts)["passed"]
    drift = check(np.zeros_like(output), 7 + 2 * counts)
    assert not drift["passed"] and drift["relative_rmse"] == pytest.approx(1)
    wrong_counts = check(output, 7 + counts)
    assert not wrong_counts["passed"] and not wrong_counts["cumulative_counts_equal"]


def test_rank_max_comparison_and_accuracy_gates(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TESTS.parent / "scripts"))
    import flash_compare as compare

    checks = [dict(rank=rank, checked_token_count=32, total_tokens=32, elements=32 * 5120,
                   passed=True, finite=True, counts_equal=True, cumulative_counts_equal=True,
                   relative_rmse=.001, bad_elements=0, max_mixed_error=.001) for rank in range(8)]
    assert compare.accuracy_ok(checks, 8, 32)
    assert not compare.accuracy_ok(checks, 8, 64)
    with pytest.raises(ValueError, match="ranks"):
        compare.accuracy_ok(checks[:-1], 8, 32)
    checks[0]["cumulative_counts_equal"] = False
    assert not compare.accuracy_ok(checks, 8, 32)

    ranks = []
    for rank in range(8):
        folder = tmp_path / f"rank_{rank}/bs_32"
        folder.mkdir(parents=True)
        blocks = [dict(timer=mode, duration_us=[rank + 1 + mode] * 30) for mode in (False, True, True, False)]
        before.dump(folder / "timer_samples.json", blocks)
        ranks.append(blocks)
    summary = before.helpers()[2].summarize_timer_pair(ranks)
    path = tmp_path / "rank_0/bs_32/timer_pair.json"
    before.dump(path, summary)
    assert compare.verified_pair(tmp_path, 8, 32)["timer0"]["p50_us"] == 8
    summary["timer0"]["p50_us"] = 1
    before.dump(path, summary)
    with pytest.raises(ValueError, match="paired samples"):
        compare.verified_pair(tmp_path, 8, 32)


def test_compare_only_publishes_speedup_after_three_way_accuracy(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TESTS.parent / "scripts"))
    import flash_compare as compare

    directory = tmp_path / "ep8/standard/a8w4_E384_S0/bs_32-64-128-256-512-1024/cascade"
    directory.mkdir(parents=True)
    (directory / "summary.csv").write_text(
        "case,ep,ranks,seed,bs,tokens,status,counts_equal\n" +
        "".join(f"a8w4_E384_S0,8,8,1234,{bs},{8 * bs},{'FAIL' if bs == 32 else 'PASS'},1\n"
                for bs in compare.BS), encoding="utf-8")
    monkeypatch.setattr(compare, "verify_manifests", lambda *args: None)
    monkeypatch.setattr(compare, "read", lambda path: [])
    monkeypatch.setattr(compare, "accuracy_ok", lambda *args: True)

    def pair(folder, ep, bs):
        time = 4 if folder.name == "before" else 2
        return {k: dict(p50_us=time, p95_us=time, p99_us=time) for k in ("timer0", "timer1")}

    monkeypatch.setattr(compare, "verified_pair", pair)
    rows = list(compare.compare(tmp_path, 8, 384, 0))
    assert len(rows) == 6 and rows[0]["accuracy"] == "FAIL"
    assert rows[0]["speedup"] == rows[0]["latency_delta_pct"] == ""
    assert all(r["speedup"] == 2 and r["latency_delta_pct"] == -50 for r in rows[1:])
