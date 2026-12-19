"""Emit EP64 performance cases and benchmark arguments without touching a device."""

import argparse
import json
from pathlib import Path

from .hybrid_schedule import ALL, Hybrid, effective_schedule


def cases(disabled=0, early=True):
    """Compare the same wheel with all tuning off, Part20 only and the candidate."""
    if disabled & Hybrid.LEADING:
        disabled |= Hybrid.INTERLEAVE
    for mode in ("a8w4", "a4w4"):
        for bs in (1024, 512, 256, 128, 64, 32):
            for experts in (384, 448):
                trace = mode == "a8w4" and bs == 1024
                seen = {}
                for name, mask, reduce in (("base", 0, False), ("p20", 3, True), ("full", ALL & ~disabled, early)):
                    requested = int(mask)
                    enabled = effective_schedule(requested, mode, experts, bs, reduce)
                    config = dict(
                        schema_version=1, bs_values=[bs], warmup=10, iters=30 if trace else 60, seed=1234,
                        model=dict(hidden=5120, intermediate_hidden=2304, num_experts=experts, num_topk=6,
                                   num_shared_experts=1),
                        numerics="deepgemm-" + mode, shared_weight_bits=8, combine_transport="hybrid",
                        early_reduce=reduce, hybrid_schedule=requested,
                    )
                    args = ["--mode", "perf", "--input", "fp8", "--routing", "balanced",
                            "--clock-align", "1", "--clock-align-lead-us", "200000"]
                    if trace:
                        args.extend(["--measure-timer", "--timer", "--timer-ranks", "0-63"])
                    key = (enabled, reduce)
                    stem = f"{mode}-e{experts}-bs{bs}-{name}"
                    yield dict(case=stem, profile=name, trace=trace, hybrid_effective=enabled,
                               features=[bit.name for bit in Hybrid if bit & enabled],
                               same_as=seen.get(key), args=args, config=config)
                    seen.setdefault(key, stem)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--disable", action="append", choices=[bit.name for bit in Hybrid], default=[],
                        help="Disable a feature for full only. Repeat to remove more features.")
    parser.add_argument("--no-early", action="store_true", help="Use one bank for full only")
    options = parser.parse_args(argv)
    disabled = 0
    for name in options.disable:
        disabled |= Hybrid[name]
    out = options.output_dir
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in cases(disabled, not options.no_early):
        filename = row["case"] + ".json"
        (out / filename).write_text(json.dumps(row.pop("config"), indent=2) + "\n", encoding="utf-8")
        row["config_file"] = filename
        rows.append(row)
    (out / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
