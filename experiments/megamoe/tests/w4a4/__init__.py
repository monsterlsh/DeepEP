"""Flash EP64 cases with FP4 routed weights and an optional MXFP8 shared expert."""

from pathlib import Path

EP = 64
EXPERTS = (384, 448)
BATCHES = (32, 64, 128, 256, 512, 1024)
SCENARIOS = {
    "A8W4-A8W8": ("a8w4", 1),
    "A4W4-A8W8": ("a4w4", 1),
    "A8W4-S0": ("a8w4", 0),
    "A4W4-S0": ("a4w4", 0),
}


def config_path(experts, shared=1):
    suffix = "" if shared else "_s0"
    return Path(__file__).with_name(f"flash_ep64_e{experts}{suffix}.json")
