"""Recompute A8W4 rank-max percentiles from complete flash_case.py runs on the same hosts."""

import argparse
import csv
from itertools import product
import json
import sys
from pathlib import Path

from flash_before import OLD, check_build_info, helpers
from flash_case import BS, ROOT

# Read the host timer decoder from this checkout even without a wheel.
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.parents[1]))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifests(folder, ep, case, config):
    common = dict(ep_size=ep, config=config, routing="balanced", input="fp8",
                  numerical_contract="deepgemm_a8w4_pre_quant_v1", activation_clamp=10.0,
                  route_weight_before_quant=True, routed_mode="a8w4", clock_align=False)
    for rank in range(ep):
        for phase in ("cpu", "perf", "before"):
            path = folder / phase / f"rank_{rank}" / "manifest.json"
            item = read(path)
            expected = dict(common, rank=rank, paired_timer=phase != "cpu")
            if phase == "before":
                expected.update(commit=OLD, case=case)
                check_build_info(item["build"])
            else:
                expected.update(mode="accuracy" if phase == "cpu" else "perf",
                                measurement="full_moe", api="fp8_fp4_mega_moe")
            for key, value in expected.items():
                if item.get(key) != value:
                    raise ValueError(f"{path}: incompatible {key}")


def verified_pair(folder, ep, bs):
    samples = [read(folder / f"rank_{r}/bs_{bs}/timer_samples.json") for r in range(ep)]
    expected = helpers()[2].summarize_timer_pair(samples)
    summary = read(folder / f"rank_0/bs_{bs}/timer_pair.json")
    if (expected["samples_per_mode"] != 60 or expected["clock_align"]
            or any(summary.get(key) != value for key, value in expected.items())):
        raise ValueError(f"{folder}, BS={bs}: invalid paired samples or summary")
    return expected


def accuracy_ok(reports, ep, bs):
    if sorted(r["rank"] for r in reports) != list(range(ep)):
        raise ValueError("Incomplete accuracy ranks")
    return all(r["passed"] and r["finite"] and r["counts_equal"] and r["cumulative_counts_equal"]
               and r["checked_token_count"] == r["total_tokens"] == bs
               and r["elements"] == bs * 5120 and 0 <= r["relative_rmse"] <= .02
               and 0 <= r["bad_elements"] <= .05 * bs * 5120 and 0 <= r["max_mixed_error"] <= .1
               for r in reports)


def compare(root, ep, experts, shared):
    case = f"a8w4_E{experts}_S{shared}"
    folder = root / f"ep{ep}/standard" / case / ("bs_" + "-".join(map(str, BS)))
    model = ROOT / "tests/w4a4" / f"flash_ep64_e{experts}{'_s0' if not shared else ''}.json"
    config = helpers()[0].load_config(str(model), numerics="deepgemm-a8w4")
    verify_manifests(folder, ep, case, config)
    with (folder / "cascade/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(r["bs"]) for r in rows) != list(BS):
        raise ValueError(f"{case}: missing or duplicate cascade results")
    for row in sorted(rows, key=lambda r: int(r["bs"])):
        bs = int(row["bs"])
        if (row["case"] != case or int(row["ep"]) != ep or int(row["ranks"]) != ep
                or int(row["seed"]) != config["seed"] or int(row["tokens"]) != ep * bs):
            raise ValueError(f"{case}, BS={bs}: cascade mismatch")
        valid = row["status"] == "PASS" and row["counts_equal"] == "1"
        for stage in ("cpu", "before"):
            checks = read(folder / stage / f"rank_0/bs_{bs}/accuracy.json")
            valid &= accuracy_ok(checks, ep, bs)
        result = dict(ID=f"EP{ep}-A8W4-E{experts}-S{shared}-BS{bs}", case=case, ep=ep, bs=bs,
                      accuracy="PASS" if valid else "FAIL")
        for label, stage in (("before", "before"), ("after", "perf")):
            pair = verified_pair(folder / stage, ep, bs)
            for timer, key in product(("timer0", "timer1"), ("p50_us", "p95_us", "p99_us")):
                result[f"{label}_{timer}_{key}"] = pair[timer][key]
        old, new = result["before_timer0_p50_us"], result["after_timer0_p50_us"]
        result.update(speedup=old / new if valid else "", latency_delta_pct=100 * (new / old - 1) if valid else "")
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep", type=int, required=True, choices=(8, 16, 32, 64))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for e, s in product((384, 448), (0, 1)) for row in compare(args.root, args.ep, e, s)]
    with args.csv.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(r["accuracy"] == "PASS" for r in rows)
    print(f"EP{args.ep} A8W4 {passed}/{len(rows)} comparable cases in {args.csv}")
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
