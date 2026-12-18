"""Launch one Flash acceptance case per node. Use --plan to print commands without running them."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BS = (32, 64, 128, 256, 512, 1024)
PHASES = ("golden", "cpu", "cascade", "perf", "before", "reuse")
VARIANTS = ("standard", "random", "skewed", "early", "rms", "hybrid", "clock")


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--ep", type=int, required=True, choices=(8, 16, 32, 64))
    parser.add_argument("--experts", type=int, choices=(384, 448), required=True)
    parser.add_argument("--shared", type=int, choices=(0, 1), required=True)
    parser.add_argument("--mode", choices=("a4w4", "a8w4"), required=True)
    parser.add_argument("--bs", type=int, choices=BS, nargs="+", default=list(BS))
    parser.add_argument("--a4-mte-schedule", type=int, choices=range(8), default=0,
                        help="1 full-row Combine, 2 leading Dispatch, 4 shared overlap. Add to combine.")
    parser.add_argument("--wave-groups", type=int, choices=range(1, 17))
    parser.add_argument("--dispatch-slots", type=int, choices=range(2, 7))
    parser.add_argument("--variant", choices=VARIANTS, default="standard")
    parser.add_argument("--root", type=Path, default=Path(os.getenv("RUN_ROOT", "flash-results")))
    parser.add_argument("--mega-test", type=Path, default=Path(os.getenv("MEGA_TEST", ROOT.parents[2] / "mega_test")))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1 or len(args.bs) != len(set(args.bs)):
        parser.error("Use positive workers and unique BS values")
    if args.a4_mte_schedule and (
        args.ep == 64 or args.mode != "a4w4" or (args.a4_mte_schedule & 4 and not args.shared)
    ):
        parser.error("A4 MTE scheduling requires EP8/16/32 A4W4. Shared overlap requires S1.")
    if args.a4_mte_schedule and args.phase not in ("cpu", "perf", "reuse"):
        parser.error("Use A4 MTE scheduling with cpu, perf or reuse")
    if (args.wave_groups or args.dispatch_slots) and args.phase not in ("cpu", "perf"):
        parser.error("Use tuning options with cpu or perf")
    if args.phase == "before" and args.mode != "a8w4":
        parser.error("The b4adf14e wheel does not have native two-layer A4W4")
    if args.variant == "hybrid" and args.ep != 64:
        parser.error("The dedicated hybrid peer path requires EP64")
    if args.phase in ("before", "cascade", "reuse") and args.variant != "standard":
        parser.error("The before, cascade and reuse comparisons use the standard profile")
    if args.phase == "reuse" and args.bs != list(BS):
        parser.error("The reuse regression has its own fixed 69-call sequence")
    if args.variant == "clock" and args.phase != "perf":
        parser.error("Use clock alignment with perf")
    return args


def commands(args, environ):
    node = int(environ.get("NODE_RANK", "0"))
    nodes = args.ep // 8
    if not 0 <= node < nodes:
        raise ValueError("NODE_RANK outside this EP group")
    master = environ.get("MASTER_ADDR", "127.0.0.1")
    if nodes > 1 and not args.plan and (not {"NODE_RANK", "MASTER_ADDR", "HCCL_IF_IP"} <= environ.keys()
                                        or master in ("127.0.0.1", "localhost")):
        raise ValueError("Set NODE_RANK, MASTER_ADDR and HCCL_IF_IP on every host")
    torchrun = [sys.executable, "-m", "torch.distributed.run", "--nnodes", str(nodes), "--nproc-per-node", "8",
                "--node-rank", str(node), "--master-addr", master,
                "--master-port", environ.get("MASTER_PORT", "29654"), "--max-restarts", "0"]
    suite = ROOT / "tests/w4a4"
    cfg = suite / f"flash_ep64_e{args.experts}{'_s0' if not args.shared else ''}.json"
    mode = args.mode
    bs = ",".join(map(str, args.bs))
    route = args.variant if args.variant in ("random", "skewed") else "balanced"
    name = f"{mode}_E{args.experts}_S{args.shared}"
    base = args.root.resolve() / f"ep{args.ep}"
    tuning = {k: getattr(args, k) for k in ("a4_mte_schedule", "wave_groups", "dispatch_slots") if getattr(args, k)}
    if tuning:
        name += "_" + "_".join(f"{k}-{v}" for k, v in tuning.items())
    output = base / args.variant / name / ("bs_" + bs.replace(",", "-")) / args.phase
    cache = base / "golden"
    env = dict(environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               DEEPEP_MEGAMOE_TEST_EP=str(args.ep), DEEPEP_MEGAMOE_BACKEND="mte")
    env.setdefault("DEEPEP_SHMEM_ENDPOINT", f"tcp://{master}:26733")
    if args.variant == "hybrid":
        env.update(DEEPEP_MEGAMOE_BACKEND="auto", DEEPEP_MEGAMOE_RESOURCE_MODE="dedicated")
    # Persist the exact profile for the benchmark and its CPU oracle.
    profile = {"early": {"early_reduce": True}, "rms": {"rms_eps": 1e-6},
               "hybrid": {"combine_transport": "hybrid"}}.get(args.variant, {})
    profile.update(tuning)
    if profile and args.phase != "reuse":
        model = json.loads(cfg.read_text(encoding="utf-8"))
        cfg = output.parent / f"case.node{node}.json"
        if not args.plan:
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(json.dumps({**model, **profile}, indent=2), encoding="utf-8")
    common = ["--config", str(cfg), "--bs-values", bs, "--numerics", "deepgemm-" + mode,
              "--input", "fp8", "--routing", route, "--check-tokens", "0", "--golden-dir", str(cache)]
    result = []
    if args.phase in ("golden", "cpu", "cascade"):
        result.append((ROOT, [sys.executable, "-m", "deep_ep_experimental.megamoe.golden", *common,
                             "--workers", str(args.workers), "--ep-size", str(args.ep),
                             "--ranks", f"{node * 8}-{node * 8 + 7}"]))
    if args.phase in ("cpu", "perf"):
        bench = torchrun + ["--module", "deep_ep_experimental.megamoe.benchmark", *common,
                            "--output-dir", str(output), "--mode", "accuracy" if args.phase == "cpu" else "perf"]
        if args.phase == "perf":
            bench += ["--measure-timer", "--timer", "--timer-ranks", f"0-{args.ep - 1}",
                      "--clock-align", "1" if args.variant == "clock" else "0"]
        result.append((ROOT, bench))
    elif args.phase == "cascade":
        mt = args.mega_test.resolve()
        selector = ["--mode", mode, "--experts", str(args.experts), "--shared", str(args.shared), "--bs-values", bs]
        result.append((mt, torchrun + ["--module", "benchmark.flash_accuracy", "--suite", str(suite),
                                       "--golden-dir", str(cache), "--output", str(output), *selector]))
        if node == 0:
            result.append((mt, [sys.executable, "-m", "benchmark.flash_report", str(output), "--ep", str(args.ep),
                                "--csv", str(output / "summary.csv"), *selector]))
    elif args.phase == "before":
        result.append((ROOT, torchrun + [str(ROOT / "scripts/flash_before.py"), "--config", str(cfg),
                                         "--golden-dir", str(cache), "--bs-values", bs, "--output-dir", str(output)]))
    elif args.phase == "reuse":
        result.append((ROOT, torchrun + [str(suite / "reuse_ep64.py"), "--num-experts", str(args.experts),
                                        "--shared", str(args.shared), "--routed-mode", mode, "--combine-transport", "mte",
                                        "--a4-mte-schedule", str(args.a4_mte_schedule)]))
    return result, env, output


def main():
    args = parse()
    steps, env, output = commands(args, os.environ)
    print("Output", output, flush=True)
    for cwd, command in steps:
        print(f"(cd {shlex.quote(str(cwd))} && {shlex.join(command)})", flush=True)
        if not args.plan:
            subprocess.run(command, env=env, cwd=cwd, check=True)


if __name__ == "__main__":
    main()
