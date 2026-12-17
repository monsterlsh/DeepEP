"""Run the EP64 Combine sender with a CPU model of its two transports."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("udma", [0, 1])
def test_peer_combine(tmp_path, udma):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler is required")
    (tmp_path / "shmem.h").touch()
    source = Path(__file__).with_name("flash_peer_combine_test.cpp")
    binary = tmp_path / "flash_peer_combine_test"
    subprocess.run(
        [compiler, "-std=c++17", f"-DACLSHMEM_UDMA_SUPPORTED={udma}", f"-I{tmp_path}",
         f"-I{source.parents[1] / 'csrc'}", str(source), "-o", str(binary)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
