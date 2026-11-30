# Copyright (c) 2026, Lu Lu

import json
import os
from pathlib import PurePosixPath
import shutil

import pytest

from experiments.megamoe.scripts import collect_ubx_overlap as collector
from experiments.megamoe.tests.test_compare_ubx_native_overlap import job


def test_rsync_uses_system_ssh_and_preserves_remote_path_as_one_argument(tmp_path, monkeypatch):
    attempts = []
    monkeypatch.setenv("LD_LIBRARY_PATH", "/conda/lib")
    monkeypatch.setenv("LD_PRELOAD", "libexample.so")
    monkeypatch.setattr(collector.subprocess, "run", lambda cmd, **opts: attempts.append((cmd, opts)))
    collector.fetch_peer("user@node188", PurePosixPath("/runs/my case/gelu/perf-w8a8"), tmp_path, 2222)
    (cmd, opts), = attempts
    assert "--protect-args" in cmd and "-p 2222" in cmd[cmd.index("-e") + 1]
    assert cmd[-2] == "user@node188:/runs/my case/gelu/perf-w8a8/"
    assert "--exclude=*" in cmd and "--include=/rank_3[01]/" in cmd
    assert opts["check"] and "LD_LIBRARY_PATH" not in opts["env"] and "LD_PRELOAD" not in opts["env"]


@pytest.fixture
def split_run(tmp_path, monkeypatch):
    node0 = tmp_path / "node0" / "run"
    node1 = tmp_path / "node1" / "run"
    for arm in ("gelu", "swiglu"):
        perf = job(node0, arm, "mte_roce", identity=True, precision="w8a8")
        peer_perf = node1 / arm / perf.name
        peer_perf.mkdir(parents=True)
        for rank in range(16, 32):
            name = f"rank_{rank}"
            (perf / name).rename(peer_perf / name)

    calls = []

    def fetch(peer, peer_dir, destination, port):
        calls.append((peer, peer_dir, port))
        source = node1 / peer_dir.parent.name / peer_dir.name
        for rank_dir in source.glob("rank_*"):
            shutil.copytree(rank_dir, destination / rank_dir.name)

    monkeypatch.setattr(collector, "fetch_peer", fetch)
    if os.name == "nt":
        monkeypatch.setattr(collector, "link_local", shutil.copytree)
    return node0, node1, calls


def test_collects_split_ep32_native_overlap(split_run):
    node0, _, calls = split_run
    remote = PurePosixPath("/peer/results/run")
    assert collector.main([str(node0), "--peer-run-dir", str(remote), "--ssh-port", "2222"]) == 0

    report = json.loads((node0 / "native-overlap.json").read_text(encoding="utf-8"))
    assert report["case"]["precision"] == "w8a8"
    assert report["case"]["timer_ranks"] == [0, 16]
    assert report["physical_mapping"] == "verified"
    assert report["gelu_minus_swiglu_pp"]["Total"] == pytest.approx(100 * 30 / 140)
    for arm in ("gelu", "swiglu"):
        origin = remote / arm / "perf-w8a8"
        assert ("90.90.93.188", origin, 2222) in calls
        result = report["arms"][arm]
        assert result["run_id"] == f"job-{arm}"
        assert result["root"] == str(node0 / arm / "perf-w8a8")
        assert result["peer_root"] == f"90.90.93.188:{origin}"
        assert [row["rank"] for row in result["ranks"]] == [0, 16]
        assert not (node0 / arm / "perf-w8a8" / "rank_16").exists()


@pytest.mark.parametrize("failure", ["wrong_run_id", "missing_peer_rank"])
def test_failed_collection_preserves_previous_report(split_run, capsys, failure):
    node0, node1, _ = split_run
    previous = node0 / "native-overlap.json"
    previous.write_bytes(b'{"previous": true}\n')
    rank = node1 / "swiglu" / "perf-w8a8" / "rank_31"
    manifest = rank / "manifest.json"
    if failure == "wrong_run_id":
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["run_id"] = "a-different-swiglu-job"
        manifest.write_text(json.dumps(data), encoding="utf-8")
    else:
        # A leftover rank on node0 must never stand in for missing evidence from node1.
        rank.rename(node0 / "swiglu" / "perf-w8a8" / rank.name)

    with pytest.raises(SystemExit) as exit_info:
        collector.main([str(node0)])
    assert exit_info.value.code == 1
    reason = capsys.readouterr().err
    assert "31" in reason
    assert ("run_id" if failure == "wrong_run_id" else "missing") in reason
    assert previous.read_bytes() == b'{"previous": true}\n'
