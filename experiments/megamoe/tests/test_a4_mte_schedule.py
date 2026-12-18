"""Check native A4 MTE wave geometry and workspace layout without the Ascend SDK."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_a4_mte_schedule(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    tiling = tmp_path / "kernel_tiling/kernel_tiling.h"
    tiling.parent.mkdir()
    tiling.touch()
    math = tmp_path / "op_common/op_host/util/math_util.h"
    math.parent.mkdir(parents=True)
    math.write_text(
        """#pragma once
namespace Ops::Base {
template<class T> constexpr T CeilDiv(T a, T b) { return (a + b - 1) / b; }
template<class T> constexpr T CeilAlign(T a, T b) { return CeilDiv(a, b) * b; }
}
"""
    )
    source = Path(__file__).with_name("a4_mte_schedule_test.cpp")
    binary = tmp_path / source.stem
    subprocess.run(
        [compiler, "-std=c++17", f"-I{tmp_path}", f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
