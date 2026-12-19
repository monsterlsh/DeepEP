"""Host checks for A4 Hybrid peer ownership and the output protocol."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("udma", [0, 1])
def test_a4_hybrid_peers(tmp_path, udma):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    source = Path(__file__).with_name("hybrid_a4_test.cpp")
    binary = tmp_path / source.stem
    (tmp_path / "shmem.h").touch()
    subprocess.run(
        [compiler, "-std=c++17", "-O2", f"-DACLSHMEM_UDMA_SUPPORTED={udma}",
         f"-I{tmp_path}", f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True, timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)


def test_deferred_quiet_precedes_output_publication():
    # The EP64 handshake maps 64 physical AIVs differently from the 32 QP
    # owners. Its local barrier must include AIV0 and owners with no posts.
    kernel = Path(__file__).resolve().parents[1] / "csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w8.hpp"
    source = kernel.read_text(encoding="utf-8")
    stages = source.split("::ProcessMoeExpertStages()", 1)[1].split("::ProcessGmmPipeline()", 1)[0]
    pipeline, output = source.split("::ProcessGmmPipeline()", 1)[1].split("::Process()", 1)
    assert "if (!DeferPeerQuiet() && postedPeers_ != 0U)" in stages
    assert pipeline.index("PipeBarrier<PIPE_ALL>();", pipeline.rindex("ProcessMoeExpertStages();")) < pipeline.index(
        "if (!DeferPeerQuiet()) SyncAll<true>();"
    )
    actions = ["ReduceReadyPrefix(", "if (DeferPeerQuiet())", "QuietFlashPeerQueues(",
               "SyncAll<true>();", "CrossRankSyncInWorldSize(", "UnpermuteTokens<", "RecycleCombineRows("]
    tail = output.split("ProcessGmmPipeline();", 1)[1]
    indexes = [tail.index(action) for action in actions]
    assert indexes == sorted(indexes)
