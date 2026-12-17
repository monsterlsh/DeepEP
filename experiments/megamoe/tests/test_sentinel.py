"""Host simulation of the BF16 sentinel vector functions."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_sentinel_arrival_and_bank_reuse(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    # The C++ driver supplies the SIMD subset and runs the actual device loops.
    stub = tmp_path / "c_api/asc_simd.h"
    stub.parent.mkdir()
    stub.touch()
    source = Path(__file__).with_name("flash_sentinel_test.cpp")
    binary = tmp_path / "flash_sentinel_test"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", f"-I{tmp_path}",
         f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
