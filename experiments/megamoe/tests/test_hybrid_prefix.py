"""Exercise EP64 count snapshot retries and ordinary count validation without the Ascend SDK."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_hybrid_prefix(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    source = Path(__file__).with_name("hybrid_prefix_test.cpp")
    binary = tmp_path / source.stem
    (tmp_path / "kernel_operator.h").touch()
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", f"-I{tmp_path}",
         f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
