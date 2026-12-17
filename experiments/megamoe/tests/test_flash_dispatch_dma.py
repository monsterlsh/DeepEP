"""Exercise the actual dispatch ring and DMA descriptors without an Ascend device."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_dispatch_dma_pairs(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    source = Path(__file__).with_name("flash_dispatch_dma_test.cpp")
    binary = tmp_path / "flash_dispatch_dma_test"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", f"-I{source.parents[1] / 'csrc'}",
         str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
