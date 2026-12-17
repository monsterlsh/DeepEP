"""CPU regression for the BF16 combine and RMSNorm vector functions."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_routed_and_shared_rms_normalization(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    stub = tmp_path / "c_api/asc_simd.h"
    stub.parent.mkdir()
    stub.touch()
    source = Path(__file__).with_name("flash_rms_test.cpp")
    binary = tmp_path / "flash_rms_test"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", "-ffp-contract=off", f"-I{tmp_path}",
         f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
