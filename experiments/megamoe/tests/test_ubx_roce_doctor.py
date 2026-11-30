"""Exercise the UBX incident workflow with synthetic logs and simulated workers."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from experiments.megamoe.scripts import ubx_roce_collect as collect
from experiments.megamoe.scripts import ubx_roce_doctor as doctor
from experiments.megamoe.scripts import ubx_roce_init_probe as worker


BDFS = ["0001:05:00.0", "0001:35:00.0"]
INIT_ERROR = "aclshmemx_init_attr failed (status=-4)"


def test_driver_command_failure_uses_pci_functions_and_preserves_channel_context():
    lines = [
        "qp channel=293 qpn=8545 peerRank=16",
        *(f"hisdk5 {bdf} [ROCE, ERR] roce5_send_cmd_modify_qp_extend: failed to send "
          f"Roce_CMD_ENABLE_HYPER_ROCE_QP command, ret(536870913), func_id({func_id})"
          for bdf, func_id in zip(BDFS, (4, 5))),
        "hisdk5 0001:12:00.0 failed to create channel=4 qpn=5",
        "hisdk5 0001:13:00.0 Roce_CMD_ENABLE_HYPER_ROCE_QP command ret(0)",
    ]
    result = collect.evidence(lines, "journalctl")
    assert result["failure_count"] == 2
    assert result["failure_bdfs"] == BDFS
    assert result["unmapped_failures"] == 0
    first = next(event for event in result["events"] if event["kind"] == "enable_failure")
    assert first["bdfs"] == [BDFS[0]]
    assert first["before"] == [lines[0]]


def test_command_failure_without_bdf_does_not_borrow_one_from_another_line():
    result = collect.evidence(
        [f"hisdk5 {BDFS[0]} channel=4",
         "failed to send Roce_CMD_ENABLE_HYPER_ROCE_QP command, ret(536870913), func_id(4)"], "journalctl"
    )
    assert result["failure_count"] == result["unmapped_failures"] == 1
    assert result["failure_bdfs"] == []


@pytest.fixture
def reports():
    return [
        {"host": "node0", "boot_id": "boot0", "journal": {"status": "ok", "failure_bdfs": BDFS.copy(),
         "failure_count": 2, "unmapped_failures": 0, "ambiguous_failures": 0}},
        {"host": "node1", "boot_id": "boot1", "journal": {"status": "ok", "failure_bdfs": [],
         "failure_count": 0, "unmapped_failures": 0}},
    ]


def probe_result(passed=False, rank=0, stage="buffer_init", error=INIT_ERROR):
    failures = [] if passed else [dict(rank=rank, stage=stage, status="failed", error=error)]
    return dict(passed=passed, failures=failures, completed_ranks=list(range(32)) if passed else [], error=None)


def test_gate_permits_only_node0_failure_on_exact_bdfs(reports):
    assert doctor.recovery_gate(BDFS, probe_result(), reports) is None
    assert doctor.recovery_gate(BDFS[:1], probe_result(), reports)
    assert doctor.recovery_gate(BDFS, probe_result(passed=True), reports)


@pytest.mark.parametrize("rank, stage, error", [
    (16, "buffer_init", INIT_ERROR),
    (0, "store_connect", INIT_ERROR),
    (0, "buffer_init", "timeout, status=-4"),
    (0, "buffer_init", "aclshmemx_init_attr failed"),
    (0, "buffer_init", "aclshmemx_init_attr failed, status=-40"),
    (8, "buffer_init", "TCPStore: peer aborted: " + INIT_ERROR),
])
def test_gate_requires_node0_shmem_status_minus_four(reports, rank, stage, error):
    assert doctor.recovery_gate(BDFS, probe_result(rank=rank, stage=stage, error=error), reports)


@pytest.mark.parametrize("node, changes", [
    (0, {"status": "partial"}),
    (0, {"unmapped_failures": 1}),
    (0, {"ambiguous_failures": 1}),
    (1, {"status": "unavailable"}),
    (1, {"failure_count": 1, "failure_bdfs": [BDFS[0]]}),
    (1, {"failure_count": 1, "unmapped_failures": 1}),
])
def test_gate_requires_usable_journals_on_both_hosts(reports, node, changes):
    reports[node]["journal"].update(changes)
    assert doctor.recovery_gate(BDFS, probe_result(), reports)


@pytest.mark.parametrize("peer_boot_id", [None, "boot0"])
def test_gate_requires_two_distinct_hosts(reports, peer_boot_id):
    reports[1]["boot_id"] = peer_boot_id
    assert doctor.recovery_gate(BDFS, probe_result(), reports)


@pytest.mark.parametrize("omitted, failed_stage, passed", [
    (None, None, True), (31, None, False), (None, "set_device", False), (None, "buffer_destroy", False)
])
def test_probe_requires_all_ranks_and_no_failed_stage(monkeypatch, tmp_path, omitted, failed_stage, passed):
    def fake_stage(label, scripts, logs, **kwargs):
        for node, path in logs.items():
            rows = [dict(rank=rank, stage="store_close", status="ok")
                    for rank in range(16 * node, 16 * node + 16) if rank != omitted]
            if node == 0 and omitted is not None:
                rows.append(dict(rank=omitted, stage="store_close", status="ok"))  # wrong host
            if node == 1 and failed_stage:
                rows.append(dict(rank=20, stage=failed_stage, status="failed", error="simulated failure"))
            path.write_text("launcher output\n" + "\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")

    multinode = SimpleNamespace(node_script=Mock(return_value="simulated"), run_stage=fake_stage)
    monkeypatch.setitem(sys.modules, "ubx_multinode", multinode)
    monkeypatch.setattr(doctor, "signal", SimpleNamespace(SIGALRM=14, alarm=Mock(), signal=Mock()))
    monkeypatch.setenv("UBX_CANN_LOADED", "/fixture/cann/set_env.sh")
    monkeypatch.setenv("PYTHON", sys.executable)
    result = doctor.probe(doctor.parse(["verify"]), tmp_path)
    assert result["passed"] is passed
    assert result["completed_ranks"] == [rank for rank in range(32) if rank != omitted]
    assert [row["stage"] for row in result["failures"]] == ([failed_stage] if failed_stage else [])


@pytest.mark.parametrize("action, before_ok, initial_error, hook_code, after_ok, expected, code", [
    ("verify", True, INIT_ERROR, None, None, "init_passed", 0),
    ("verify", False, INIT_ERROR, None, None, "init_failed", 1),
    ("recover", True, INIT_ERROR, None, None, "init_passed", 0),
    ("recover", False, "device busy", None, None, "recovery_skipped", 2),
    ("recover", False, INIT_ERROR, 7, None, "recovery_command_failed", 1),
    ("recover", False, INIT_ERROR, 0, False, "init_still_failing", 1),
    ("recover", False, INIT_ERROR, 0, True, "init_recovered", 0),
])
def test_workflow(monkeypatch, tmp_path, reports, action, before_ok, initial_error,
                  hook_code, after_ok, expected, code):
    out = tmp_path / "report"
    args = [action, "--out", str(out)]
    if action == "recover":
        args.extend(["--maintenance-drained", "--hook", sys.executable])
        for address in BDFS:
            args.extend(["--bdf", address])
    trials = [(probe_result(passed=before_ok, error=initial_error), reports)]
    if after_ok is not None:
        trials.append((probe_result(passed=after_ok), reports))
    trial = Mock(side_effect=trials)
    hook = Mock(return_value=SimpleNamespace(returncode=hook_code))
    monkeypatch.setattr(doctor.socket, "socket", MagicMock())
    monkeypatch.setattr(doctor, "trial", trial)
    monkeypatch.setattr(doctor.subprocess, "run", hook)
    assert doctor.main(args) == code
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == expected
    assert [call.args[1].name for call in trial.call_args_list] == (["before", "after"] if after_ok is not None else ["before"])
    if hook_code is None:
        hook.assert_not_called()
    else:
        hook.assert_called_once()
        assert hook.call_args.args[0] == [str(Path(sys.executable)), *BDFS]


def test_launch_rank_validates_torchrun_topology_and_endpoint(monkeypatch):
    env = dict(WORLD_SIZE="32", LOCAL_WORLD_SIZE="16", RANK="22", LOCAL_RANK="6",
               MASTER_ADDR="192.0.2.1", MASTER_PORT="29500", DEEPEP_SHMEM_ENDPOINT="tcp://192.0.2.1:29180")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert worker.launch_rank() == 6
    monkeypatch.setenv("LOCAL_RANK", "5")
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        worker.launch_rank()
    monkeypatch.setenv("WORLD_SIZE", "16")
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        worker.launch_rank()
    monkeypatch.delenv("DEEPEP_SHMEM_ENDPOINT")
    with pytest.raises(ValueError, match="DEEPEP_SHMEM_ENDPOINT"):
        worker.launch_rank()
