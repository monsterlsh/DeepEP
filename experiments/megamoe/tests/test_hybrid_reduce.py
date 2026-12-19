"""Execute the device reduction loops with recording GM, UB and event operations."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("fused", [True, False])
def test_hybrid_reduce(tmp_path, fused):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    source = Path(__file__).with_name("hybrid_reduce_test.cpp")
    binary = tmp_path / "hybrid_reduce_test"
    flags = ["-DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1"] if fused else []
    subprocess.run(
        [compiler, "-std=c++17", "-O2", *flags, f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
