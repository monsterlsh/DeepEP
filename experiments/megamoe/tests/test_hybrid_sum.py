"""Run the fused and pre-weighted output loops using host SIMD equivalents."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_hybrid_sum(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    api = tmp_path / "c_api/asc_simd.h"
    api.parent.mkdir()
    api.touch()
    source = Path(__file__).with_name("hybrid_sum_test.cpp")
    binary = tmp_path / source.stem
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", "-ffp-contract=off",
         f"-I{tmp_path}", f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
