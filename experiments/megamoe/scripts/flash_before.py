# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Run the unmodified b4adf14e A8W4 wheel against the current CPU Golden and paired timer protocol."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

HELPERS = Path(__file__).resolve().parents[1] / "python/deep_ep_experimental/megamoe"
OLD = "b4adf14e8e5195a57b354c177830bd8cba8c5174"
# build_support.source_fingerprint() from the unmodified Git archive (normalizes CRLF).
SOURCE_SHA256 = "c50c97c5e0facac66a68977ba971c9ea5d0db50717545cd3f04209ab555fa934"


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bs-values", help="Override the config, e.g. 32,64,128")
    parser.add_argument("--golden-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def helpers():
    # A separate module namespace keeps relative imports in the current CPU
    # benchmark intact without putting this checkout ahead of the installed wheel.
    name = "_flash_before_helpers"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(HELPERS)]
        sys.modules[name] = package
    from _flash_before_helpers import benchmark, golden, performance, reference

    return benchmark, golden, performance, reference


def source_hash(module):
    # Use the same universal newline handling as golden.contract().
    text = Path(module.__file__).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def configuration(args, world):
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    benchmark, _, _, _ = helpers()
    # The shared Flash model JSON defaults to A4W4. Only the A8W4 preset
    # has an equivalent public entry point in the baseline wheel.
    cfg = benchmark.load_config(str(args.config), args.bs_values, numerics="deepgemm-a8w4")
    model = cfg["model"]
    if (world not in (8, 16, 32, 64) or model["num_experts"] not in (384, 448)
            or model["num_shared_experts"] not in (0, 1)
            or (model["hidden"], model["intermediate_hidden"], model["num_topk"]) != (5120, 2304, 6)
            or cfg["shared_weight_bits"] != 8):
        raise ValueError("Expected EP8/16/32/64, E384/448, S0/1, H5120 I2304 K6, A8W8 shared")
    unsupported = {"rms_eps", "wave_groups", "dispatch_slots", "a4_mte_schedule", "combine_transport", "early_reduce", "flash_profiles"}
    if unsupported.intersection(cfg):
        raise ValueError("b4adf14e comparison supports only the standard profile")
    return cfg


def check_build(path):
    return check_build_info(json.loads(Path(path).read_text(encoding="utf-8")))


def check_build_info(build):
    if (build.get("source_sha256") != SOURCE_SHA256
            or not build.get("megamoe", {}).get("enabled") or not build["megamoe"].get("timer")):
        raise RuntimeError("Install the clean b4adf14e wheel with MegaMoE and timer enabled")
    return build


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def execute(args, group, cfg, wheel, build):
    import torch
    from deep_ep_experimental.megamoe import api
    from deep_ep_experimental.megamoe.validation import collective_check

    benchmark, oracle, paired, inputs_cpu = helpers()
    model = cfg["model"]
    world, rank = group.size(), group.rank()
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    if not all(Path(path).resolve().is_relative_to(wheel) for path in (api.__file__, api._extension().__file__)):
        raise RuntimeError("Expected API and native extension from the same b4adf14e wheel")
    specs = [oracle.contract(cfg, world, bs, "fp8", "balanced", 0) for bs in cfg["bs_values"]]
    hashes = {module.__name__.split(".")[-1]: source_hash(module) for module in helpers()}
    collective_check(group, "baseline configuration", None,
                     (cfg, specs, local_world, build["source_sha256"], hashes))
    case = f"a8w4_E{model['num_experts']}_S{model['num_shared_experts']}"
    dest = args.output_dir / f"rank_{rank}"
    dest.mkdir(parents=True, exist_ok=False)
    dump(dest / "manifest.json", dict(
        commit=OLD, rank=rank, ep_size=world, config=cfg, case=case, input="fp8",
        routing="balanced", paired_timer=True, clock_align=False, api=api.__file__,
        extension=api._extension().__file__, build=build, helper_sha256=hashes,
        contracts=specs, **benchmark.numerical_settings(cfg),
    ))
    buffer = api.SymmBuffer(group, num_max_tokens_per_rank=max(cfg["bs_values"]), ranks_per_node=local_world,
                            mma_type="fp8xfp4", route_weight_before_quant=True, **model)
    if not buffer.timer_enabled:
        raise RuntimeError("Paired timer requires DEEPEP_MEGAMOE_TIMER=ON at build time")
    torch.distributed.init_process_group("hccl")

    def make_pair(pair, fp8=False):
        data, scale = pair
        raw = torch.from_numpy(data).npu()
        if fp8:
            raw = raw.view(torch.float8_e4m3fn)
        return raw, torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    raw = inputs_cpu.make_weights(model["num_experts"] // world, 5120, 2304, cfg["seed"] + rank)
    prepared = api.transform_weights_for_mega_moe(*map(make_pair, raw), layout="auto")
    shared_kw = {}
    if model["num_shared_experts"]:
        shared_raw = inputs_cpu.make_weights(1, 5120, 2304, cfg["seed"] + 100000, weight_bits=8)
        shared = api.transform_weights_for_mega_moe(*(make_pair(p, True) for p in shared_raw),
                                                     layout="auto", shared=True)
        shared_kw.update(shared_l1_weights=shared[0], shared_l2_weights=shared[1])
    for bs in cfg["bs_values"]:
        output = dest / f"bs_{bs}"
        output.mkdir()
        x, ids, weights = benchmark.inputs(cfg, rank, bs, "balanced", world=world)
        data, scale = make_pair(inputs_cpu.quantize_deepgemm(x), True)
        buffer.x[:bs].copy_(data)
        buffer.x_sf[:bs].copy_(scale)
        buffer.topk_idx[:bs].copy_(torch.from_numpy(ids))
        buffer.topk_weights[:bs].copy_(torch.from_numpy(weights))
        buffer.validate_inputs(bs)
        buffer.prepare(bs)
        result = torch.empty((bs, 5120), device="npu", dtype=torch.bfloat16)

        def call(timer=None, stats=None):
            api.fp8_fp4_mega_moe(result, *prepared, buffer, cumulative_local_expert_recv_stats=stats,
                               activation_clamp=10.0, timer=timer, **shared_kw)

        for _ in range(cfg["warmup"]):
            call()
        torch.npu.synchronize()
        group.barrier(f"warmup BS={bs}")
        stats = torch.full((model["num_experts"] // world,), 7, dtype=torch.int32, device="npu")
        call(stats=stats)
        counts = stats - 7
        call(stats=stats)
        torch.npu.synchronize()
        checks = benchmark.accuracy(
            cfg, rank, world, bs, result, counts, 0, "balanced", stats, group=group,
            golden_dir=args.golden_dir, input_kind="fp8",
        )
        dump(output / "accuracy.json", checks)
        # Pre-migration arithmetic can differ. Keep paired measurements in
        # that case, but explicitly mark the failure on the same timer report.
        if not all(r["finite"] and r["counts_equal"] and r["cumulative_counts_equal"] for r in checks):
            raise RuntimeError(f"Nonfinite values or incorrect counts at BS={bs}")
        timer = buffer.allocate_timer(bs=bs)
        call()
        baseline = result.clone()
        call(timer)
        err = None
        try:
            torch.testing.assert_close(result, baseline, rtol=0.02, atol=0.01)
            if not torch.isfinite(result).all().item():
                raise ValueError("nonfinite timer output")
        except (ValueError, AssertionError) as e:
            err = str(e) or "nonfinite"
        collective_check(group, f"timer comparison BS={bs}", err)
        blocks = paired.measure_timer_pair(
            call, timer, torch, torch.distributed.group.WORLD, output / "paired-profiler"
        )
        dump(output / "timer_samples.json", blocks)
        ranks = group.all_gather(blocks, f"paired timer samples BS={bs}")
        if rank == 0:
            metrics = paired.summarize_timer_pair(ranks)
            metrics.update(backend=buffer.last_launched_backend, case=case, bs=bs,
                           max_relative_rmse=max(r["relative_rmse"] for r in checks),
                           accuracy=all(r["passed"] for r in checks))
            dump(output / "timer_pair.json", metrics)
            print(json.dumps(metrics), flush=True)
        del baseline, timer
        group.barrier(f"done BS={bs}")
    group.barrier("before SHMEM teardown")
    buffer.destroy()
    torch.distributed.destroy_process_group()
    group.close()


def main():
    args = parse()
    world = int(os.environ["WORLD_SIZE"])
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 8 or int(os.environ.get("DEEPEP_MEGAMOE_TEST_EP", world)) != world:
        raise ValueError("Use eight ranks per node and the configured EP size")
    cfg = configuration(args, world)
    if not os.getenv("DEEPEP_SHMEM_ENDPOINT"):
        raise ValueError("Set DEEPEP_SHMEM_ENDPOINT for all ranks")
    if os.environ.setdefault("DEEPEP_MEGAMOE_BACKEND", "mte") != "mte":
        raise ValueError("This baseline requires the MTE backend")
    spec = importlib.util.find_spec("deep_ep")
    if spec is None or not spec.origin:
        raise RuntimeError("Cannot locate the b4adf14e wheel")
    wheel = Path(spec.origin).resolve().parents[1]
    build = check_build(wheel / "deep_ep/_build_info.json")

    import torch
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe.api import StoreGroup

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        execute(args, group, cfg, wheel, build)
    except BaseException as error:
        group.abort(f"baseline: {type(error).__name__} {error}")
        raise


if __name__ == "__main__":
    main()
