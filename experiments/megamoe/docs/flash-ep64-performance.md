# Flash MegaMoE EP64 性能测试

**目标**　在相同的 8 台 Ascend 950 服务器、每台 8 张卡上，对比 DeepEP 与 DeepGEMM 的融合 MegaMoE 内核延迟。主指标是关闭 Timer 后，**每轮最慢 rank 的 P50 和 P95**，单位为 μs。P99 和带打点流水用于排查长尾。

首次建议先跑通 **A4W4 / E384 / S1 / BS32**，再扩到六档。只测 DeepEP 时，执行第 1、2、4 节即可。本文给出测试方法和结果核对命令，未填入任何实测值。

| 测试目的 | 入口 | 容量和采样 |
| --- | --- | --- |
| 跨框架同机对照，本文第 2～5 节 | DeepEP `batch_launch.py` 和 DeepGEMM `launch_megamoe_ep64.sh` | DeepEP 按 BS 重启，DeepGEMM 按 BS 重建视图。两边都开时钟校准 |
| 仓内正式验收，本文第 6 节 | DeepEP `flash_case.py` | 每组复用上限 1024 的同一 buffer。标准组使用 MTE，关闭时钟校准 |
| 迁移前后回归 | [旧版 A8W4 对照说明](flash-acceptance.md) | `flash_compare.py` 比较 `b4adf14e` 与当前 DeepEP。旧版原生 A4W4 记为 N/A |

不同入口的容量、通信策略或时钟设置可能不同。请将结果分开归档。

## 1. 固定测试条件

| 项目 | 取值 |
| --- | --- |
| 模型 | H=5120，I=2304，TopK=6，balanced 等长路由，SwiGLU 硬限幅 10，量化前乘一次路由权重，BF16 输出 |
| 路由专家 | E384 或 E448，分别为每卡 6 或 7 个独立专家。每组路由的两层均为 A8W4 或均为原生 A4W4 |
| 共享专家 | S1 为每卡 1 个 A8W8 共享专家，S0 关闭共享专家 |
| 每卡 BS | 32、64、128、256、512、1024。全局输入为 `64 × BS` 个 token，路由选择共 `384 × BS` 条 |
| 测量范围 | 融合内核内的 Dispatch、GMM1、SwiGLU 和量化、GMM2、Combine 及启用的共享计算。输入预量化、权重准备、时钟采样和等待均在计时区间外。关闭额外 RMSNorm 和提前归约 |

共 **8 组配置 × 6 档 BS = 48 个性能点**。单独记录每个 `精度 / E / S / BS`。两个仓库的随机输入、权重、scale 和 TopK 权重生成方式不同，性能对照不能代替逐元素精度对照。

### 机器和版本预检

1. 在获准的测试时段核对每台的 `hostname`、`cat /proc/sys/kernel/random/boot_id`、`npu-smi info`、`lslocks`。确认 8 个不同的系统、64 张健康空闲卡、预约无冲突、跨机通信可达。两套程序按同一主机顺序串行运行。节点 i 对应 rank `8i～8i+7`。
2. 使用 Linux、匹配的驱动、CANN、Torch 和 torch_npu。DeepEP 的 CANN 以 [依赖锁文件](../../../dependencies.lock.json) 为准。检查 HCCL、SHMEM、L2 flush、`torch.npu._sleep` 和 profiler 可用。记录各机版本、wheel SHA-256、通信网卡及拓扑。为 64 卡原始采样和流水留足磁盘空间。
3. DeepEP 批量入口需要所有节点与控制机共享同一绝对路径的 checkout。控制机通过 SSH 登录所有节点，默认使用密钥。主节点构建一次，随后各机在指定 Conda 环境强制重装同一个 wheel。建议使用独立测试环境。预检会拒绝有已跟踪修改的源码或子模块。
4. 在仓库外保存 `hosts.json`。将以下示例 IP 全部替换为分配到的通信 IP。首台同时为 DeepEP 主节点和运行 DeepGEMM 启动器的主节点。各节点使用本机实际网卡，主端口 29654 与 SHMEM 端口 26733 应空闲且互不冲突。

~~~json
{
  "master": "192.0.2.1",
  "hosts": ["192.0.2.1", "192.0.2.2", "192.0.2.3", "192.0.2.4",
            "192.0.2.5", "192.0.2.6", "192.0.2.7", "192.0.2.8"]
}
~~~

## 2. DeepEP 单机控制，八机执行

下面各代码块在同一个 Bash 会话执行。先替换路径和环境名。`--plan` 只检查配置并打印计划，不会 SSH、构建或占卡。

~~~bash
export EP_ROOT=/path/to/DeepEP
export HOSTS_FILE=/path/outside/checkout/hosts.json
export CONDA_BASE=/path/to/conda
export CONDA_ENV=deepep_ep64
export ASCEND_ENV=/path/to/cann/set_env.sh
cd "$EP_ROOT" || exit 1
git rev-parse HEAD
git status --porcelain --untracked-files=no

# 默认先用纯 MTE，优化路径另起一组改为 hybrid
TRANSPORT=mte
BS_LIST=32,64,128,256,512,1024
ep64_deepep() (
  set -eu
  local mode=$1 experts=$2 shared=$3 phase=$4 suffix=""
  shift 4
  if [[ $shared == 0 ]]; then suffix=_s0; fi
  local cfg="experiments/megamoe/tests/w4a4/flash_ep64_e${experts}${suffix}.json"
  local extra=()
  case "$phase" in
    accuracy) extra=(--no-timer) ;;
    perf) extra=(--measure-timer --clock-align 1 --clock-align-lead-us 200000) ;;
    *) echo "phase must be accuracy or perf" >&2; exit 2 ;;
  esac
  python experiments/megamoe/scripts/batch_launch.py \
    --hosts-file "$HOSTS_FILE" --ep-size 64 --shared-code "$EP_ROOT" \
    --config "$cfg" --numerics "deepgemm-$mode" --input fp8 \
    --routing balanced --bs-values "$BS_LIST" --combine-transport "$TRANSPORT" \
    --mode "$phase" "${extra[@]}" "$@"
)
BS_LIST=32 ep64_deepep a4w4 384 1 perf --plan
~~~

确认计划包含 8 台主机、`deepgemm-a4w4`、`measure_timer=true` 和 `clock_align=1`。A4W4 也用 `--input fp8` 选择预量化输入。实际路由输入来自独立的 MXFP4 数据和 scale，S1 另用 MXFP8 共享输入。两层 FP4 有效行宽分别为 2560 和 1152 字节。

**先做单档精度和计时检查。** 第一次让入口编译带 Timer 的 wheel。`--skip-build` 复用主节点已安装且仓内唯一匹配的 wheel，仍会在各节点安装。如果找不到唯一匹配项，可改传 `--wheel /shared/path/to/exact.whl`。

~~~bash
BS_LIST=32 ep64_deepep a4w4 384 1 accuracy &&
BS_LIST=32 ep64_deepep a4w4 384 1 perf --skip-build
~~~

**再执行完整六档。** 每次启动都打印 `[OUTPUT]`，分别保存精度目录和性能目录。以下两条测同一个配置。全矩阵循环与单组命令二选一即可。

~~~bash
ep64_deepep a4w4 384 1 accuracy --skip-build &&
ep64_deepep a4w4 384 1 perf --skip-build
~~~

~~~bash
# 每次只运行一个集群作业，任一阶段失败即停止本轮
(
  set -e
  for mode in a8w4 a4w4; do
    for experts in 384 448; do
      for shared in 0 1; do
        ep64_deepep "$mode" "$experts" "$shared" accuracy --skip-build
        ep64_deepep "$mode" "$experts" "$shared" perf --skip-build
      done
    done
  done
)
~~~

**测跨机 UDMA 优化时**，在支持专用队列的节点上将 `TRANSPORT=hybrid`，用相同形状重跑精度和性能。远端环境的 `DEEPEP_MEGAMOE_BACKEND` 须为空或 `auto`，`DEEPEP_MEGAMOE_RESOURCE_MODE` 为空或 `dedicated`。核对 `manifest.json` 的 `combine_transport`、`peer_queues_reserved` 以及流水中的 peer 发送行数和回退情况。仅看到 `mte_optimized` 或已预留队列，不能确认所有跨机流量都走了 UDMA。与 DeepGEMM LL 对照时标明实际传输方式。

## 3. DeepGEMM 同精度基线

在相同的第一台主机运行，复用相同的 `HOSTS_FILE`。先确保已加载 DeepGEMM 运行环境，所有 worker 都能加载匹配的 CANN、PyTorch、torch_npu 和 msprof。普通 SSH 部署按需补充 `--env-file /absolute/path/to/env.sh`。

**版本检查很重要。** 多机分发使用主节点的 Git HEAD。原始 `2b14c07` 启动器固定 A8W4、E384、S1。扩展矩阵需要选项和 worker 代码都已进入打包提交。下列检查应同时找到启动器与 worker 的新参数。

~~~bash
export DG_ROOT=/path/to/DeepGEMM-Ascend-public
git -C "$DG_ROOT" rev-parse HEAD
git -C "$DG_ROOT" grep -n -e '--routed-mode' HEAD -- scripts/run_megamoe_ep64.py tests/test_mega_moe.py
git -C "$DG_ROOT" grep -n -F -e "add_argument('--num-shared-experts'" -e "add_argument('--num-experts'" HEAD -- scripts/run_megamoe_ep64.py
~~~

当前源码的 `setup.py` 将扩展命名为 `deep_gemm_pod._C`，常规快照脚本 `scripts/package_megamoe_run.sh` 却检查 `deep_gemm/_C*.so`。首次使用新快照时确认构建产物和导入检查一致。如果在 `package.log` 或节点 import 日志中看到路径不匹配，先解决该版本的打包问题，再采集基线。受限 SSH 环境还需要 worker 支持新增参数。不能把源码目录中未提交的选项当作设备已经执行的配置。

~~~bash
# 在主节点设置与第 1 节相同的 HOSTS_FILE
mapfile -t HOSTS < <(python3 - "$HOSTS_FILE" <<'PY'
import ipaddress, json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = json.load(f)
hosts = cfg["hosts"]
if len(hosts) != 8 or len(set(hosts)) != 8 or cfg.get("master", hosts[0]) != hosts[0]:
    raise SystemExit("Check eight distinct hosts and put the master first")
sys.stdout.reconfigure(newline="\n")
print(*(ipaddress.IPv4Address(h) for h in hosts), sep="\n")
PY
)

ep64_deepgemm() (
  set -eu
  [[ ${#HOSTS[@]} == 8 ]] || exit 2
  cd "$DG_ROOT"
  bash scripts/launch_megamoe_ep64.sh --hosts "${HOSTS[@]}" --num-processes 8 \
    --routed-mode "$1" --num-experts "$2" --num-shared-experts "$3" \
    --routing balanced --LL 1 --clock-align 1 --clock-align-lead-us 200000 \
    --bs 32 64 128 256 512 1024 --timer "$4"
)
ep64_deepgemm a4w4 384 1 0 && ep64_deepgemm a4w4 384 1 1
~~~

按第 2 节的八组 `mode / experts / shared` 替换前三个参数。最后一位 `0` 测无打点性能，`1` 取打点流水。仅测性能时可省略第二条。固定版本对照用 `launch_megamoe_ep64.sh`，日常追踪远端才用会先执行 `git pull --ff-only` 的 `pull_and_run_megamoe_ep64.sh`。原版固定组合可省略三个扩展参数。

## 4. 核对精度、计时和归档

只看 DeepEP 时，先打开性能目录的 `summary.txt`。每档一行，读取 `timer0` 的最慢卡 P50。需要 P95、P99 时，直接运行下方命令。路径换成本次性能作业打印的 `[OUTPUT]`。

~~~bash
export EP_PERF=/path/to/DeepEP/benchmark-runs/ep64_perf_run
python3 - "$EP_PERF" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print("BS      P50(us)    P95(us)    P99(us)    Timer开销")
for b in json.loads((root/"case.json").read_text())["bs_values"]:
    row = json.loads((root/f"bs_{b}/rank_0/bs_{b}/timer_pair.json").read_text())
    if row["ranks"] != 64 or row["samples_per_mode"] != 60:
        raise SystemExit(f"样本不完整 BS={b}")
    off = row["timer0"]
    print(f"{b:4d} {off['p50_us']:10.2f} {off['p95_us']:10.2f} {off['p99_us']:10.2f} {row['overhead_pct']:+9.2f}%")
PY
~~~

| 要看什么 | DeepEP 批量入口，以 `[OUTPUT]` 目录为根 | DeepGEMM，以本次 `megamoe_ep64_timer*` 目录为根 |
| --- | --- | --- |
| 版本和配置 | `launch.json`、`case.json`、`artifacts.json`、`node_*_preflight.json` | `config.json`、`code_sync.json`、`package.log` |
| 运行路径 | `bs_B/rank_R/manifest.json`、`bs_B/rank_R/bs_B/resources.json` | `nodeNN/caseNNN_bsB_sharedS/rankRRRR_a4w4.json`，仅 A4W4 |
| 精度 | 精度目录的 `bs_B/rank_0/bs_B/accuracy.json` | A4W4 预检检查有限值、重复输出、专家计数和打包宽度，不替代 CPU Golden |
| 性能 | 性能目录的 `bs_B/rank_0/bs_B/timer_pair.json`。各 rank 同级的 `timer_samples.json` 保存原始轮次 | Timer 0 目录的 `rank_max_percentiles.csv`，以及各 rank 的 `*_msprof.csv` |
| 流水 | `bs_B/bs_B/timer/`，默认导出 rank 0～7，全部 64 个 rank 参与配对计时和校准 | Timer 1 目录的 `timer_summary.json`、各 rank 的 `*_timer.json` 和 `*_timer.csv` |

B 是每卡 BS，R 是全局 rank。例如 BS128 的汇总文件是 `bs_128/rank_0/bs_128/timer_pair.json`。

- **精度**　每个 BS 检查 64 个 rank 的全部 token。输出有限，首次和累计专家计数全部相同。每个 rank 相对 RMSE ≤ 2%，混合误差大于 0.01 的元素占比 ≤ 5%，最大混合误差 ≤ 0.1。正式交付还要核对第 6 节的独立级联结果。
- **路径**　检查 `routed_gmm1` 与 `routed_gmm2` 均等于目标模式，A4W4 的 API 为 `fp4_fp4_mega_moe`。S1 的 `shared_mode` 为 `a8w8`，S0 为 `null`。对照 `resources.json` 的 `prepared_bs` 和 `max_tokens`。训练、预填充大 BS 和附加归一化不能混入本表。
- **统计**　DeepEP 用关、开、开、关四段，每段预热 10 轮、保留 30 轮。逐轮取 64 卡融合内核耗时最大值，按开关状态各汇总 60 个样本。DeepGEMM `--timer 0` 预热 10 轮、采 30 轮，同样先取当轮最大值。两边对最大值序列做线性插值，取 P50、P95、P99。保留 DeepEP 两段关闭区间以排查漂移。
- **流水**　DeepGEMM `--timer 1` 默认在 10 次带打点预热后导出第 11 次流水。DeepEP `--measure-timer` 才提供上表的最慢卡分位数，普通 `perf` 的默认汇总是后半轮次的最快卡均值。不要将单次 trace、普通 `perf` 均值或脚本总墙钟时间填入性能对照表。
- **时钟**　核实 `clock_align`、`reference_cycle`、`offset_cycles` 和 `release_skew_cycles`。同一轮各 rank 的参考时刻必须相同。Ascend 950 的放行极差换算为 μs 时除以 1000。校准失败、错过放行时间、丢 rank 或缺样本的批次先排查，再用新目录重测。

## 5. 输出六档对比表

在能读取两边归档的主机上设置以下三个路径。脚本只读第 2 节的六档批量结果与第 3 节的 Timer 0 结果，核对组别、主机顺序、轮数、时钟开关和精度状态，输出 Markdown 表格。先核对所有作业退出码及各卡原始记录。这里的汇总不能证明两边使用了逐字节相同的输入。

~~~bash
export EP_ACC=/path/to/DeepEP/benchmark-runs/ep64_accuracy_run
export EP_PERF=/path/to/DeepEP/benchmark-runs/ep64_perf_run
export DG_PERF=/path/to/megamoe_ep64_timer0_run
python3 - <<'PY'
import csv, json, math, os
from pathlib import Path

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def check(ok, message):
    if not ok:
        raise SystemExit(message)

acc, perf, dg = [Path(os.environ[k]) for k in ("EP_ACC", "EP_PERF", "DG_PERF")]
a, p, d = load(acc/"launch.json"), load(perf/"launch.json"), load(dg/"config.json")
bs = [32, 64, 128, 256, 512, 1024]
check(a["mode"] == "accuracy" and p["mode"] == "perf" and a["config"] == p["config"], "DeepEP config")
check(len(set(p["hosts"])) == len(p["hosts"]) == 8 and a["hosts"] == p["hosts"] == d["hosts"], "hosts")
check(a["routing"] == p["routing"] == d["routing"] == "balanced" and a["input"] == p["input"] == "fp8", "input")
check(p["clock_align"] == d["clock_align"] == 1 and p["clock_align_lead_us"] == d["clock_align_lead_us"], "clock")
check(p["measure_timer"] and d["timer"] == 0 and d["low_latency"] == 1 and d["num_processes"] == 8, "timer/EP")
cfg, mode = p["config"], d.get("routed_mode", "a8w4")
m = cfg["model"]
e, s = m["num_experts"], m["num_shared_experts"]
check([m["hidden"], m["intermediate_hidden"], m["num_topk"]] == [5120, 2304, 6], "shape")
check(cfg["numerics"] == "deepgemm-" + mode and cfg["bs_values"] == d["num_tokens"] == bs, "mode/BS")
check((e, s) == (d.get("num_experts", 384), d.get("num_shared_experts", 1)), "E/S")
check(load(acc/"artifacts.json")["wheel_sha256"] == load(perf/"artifacts.json")["wheel_sha256"], "wheel")
with (dg/"rank_max_percentiles.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
check([int(r["tokens_per_rank"]) for r in rows] == bs, "DeepGEMM BS")
lines = [f"{mode.upper()} E{e} S{s} / DeepEP {cfg.get('combine_transport', 'auto')} / DeepGEMM LL1", "",
         "| BS | EP P50 | DG P50 | Δ50 | EP P95 | DG P95 | Δ95 | EP P99 | DG P99 |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for b, r in zip(bs, rows):
    sub = Path(f"bs_{b}/rank_0/bs_{b}")
    reports = load(acc/sub/"accuracy.json")
    check(sorted(x["rank"] for x in reports) == list(range(64)) and
          all(x["passed"] and x["finite"] and x["checked_token_count"] == x["total_tokens"] == b
              and x["counts_equal"] and x["cumulative_counts_equal"] for x in reports), f"accuracy BS{b}")
    t = load(perf/sub/"timer_pair.json")
    check(t["ranks"] == int(r["ranks"]) == 64 and t["samples_per_mode"] == 60
          and int(r["iterations"]) == 30 and t["clock_align"], f"samples BS{b}")
    cells = [str(b)]
    for key in ("p50_us", "p95_us", "p99_us"):
        x, y = float(t["timer0"][key]), float(r[key])
        check(all(math.isfinite(v) and v > 0 for v in (x, y)), f"latency BS{b}")
        cells.extend([f"{x:.2f}", f"{y:.2f}"])
        if key != "p99_us":
            cells.append(f"{x/y-1:+.2%}")
    lines.append("| " + " | ".join(cells) + " |")
print("\n".join(lines))
PY
~~~

表中的 EP 为 DeepEP，DG 为 DeepGEMM。`Δ = (DeepEP / DeepGEMM − 1) × 100%`，负值代表 DeepEP 更快。`overhead_pct` 只描述 DeepEP 的打点开销。没有约定持平阈值时，只报告差值和复测波动。差异接近波动范围时，建议同一批机器交换执行顺序复测，保留异常轮次。缺少可比数据标记为待测，不填 0。

## 6. 按仓库规范做六档连续验收

需要交付 [Flash 验收清单](flash-cases.csv) 时，使用 [flash_case.py](../scripts/flash_case.py)。以下命令在**每台机器各执行一次**，使用同一个已安装的 DeepEP wheel，设置各自的 `NODE_RANK` 和 `HCCL_IF_IP`。每台仅启动本机 8 个进程。示例为节点 0，其他节点按顺序改为 1～7。主节点 IP、端口和本次全新的共享输出目录保持一致。

~~~bash
cd "$EP_ROOT" || exit 1
export RUN_ROOT=/shared/results/ep64-run-001
export MEGA_TEST=/path/to/mega_test
export NODE_RANK=0 HCCL_IF_IP=192.0.2.1
export MASTER_ADDR=192.0.2.1 MASTER_PORT=29654
export DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:26733"
case_script=experiments/megamoe/scripts/flash_case.py
shape=(--ep 64 --mode a4w4 --experts 384 --shared 1)
python "$case_script" perf "${shape[@]}" --plan
~~~

各阶段必须由八台机器按相同顺序执行。先确认全部节点完成 Golden，再统一启动后续阶段。`cascade` 需要包含 `benchmark.flash_accuracy` 和 `benchmark.flash_report` 的 mega_test 环境。

~~~bash
python "$case_script" golden "${shape[@]}"
# 八台都完成 golden 后，再执行下面三步
python "$case_script" cpu "${shape[@]}" &&
python "$case_script" cascade "${shape[@]}" &&
python "$case_script" perf "${shape[@]}"
~~~

- 省略 `--bs` 一次跑六档。示例产物在 `$RUN_ROOT/ep64/standard/a4w4_E384_S1/bs_32-64-128-256-512-1024/`。精度看 `cpu/rank_0/bs_B/accuracy.json` 和 `cascade/summary.csv`，性能看 `perf/rank_0/bs_B/timer_pair.json`。
- 每组重复以上流程，形成 48 项精度和 48 项计时。按 [验收手册的归档核对](flash-acceptance.md#4-归档核对) 运行只读校验，要求 96 项全部通过且无跳过，另查 8 份级联汇总共 48 行。完整验收还要确保 DeepEP 对 CPU、级联对 CPU、DeepEP 对级联三组比较全部通过。
- `perf --variant clock` 另存时钟校准结果。`--variant hybrid` 另测混合回传。两个变体互斥。标准组、校准组、Hybrid 组分别统计，不拼接原始轮次。

## 7. 常见异常

| 现象 | 先检查 |
| --- | --- |
| SSH、建链或集合通信超时 | 实际节点数、boot ID、主机顺序、本机网卡、端口和首个失败 rank 的日志。批量任务看 `logs/` |
| A4W4 提示不支持或结果疑似 A8W4 | 版本、实际加载的 wheel、`--input fp8`、`--numerics deepgemm-a4w4`、每层模式和共享配置。DeepGEMM 另查各卡 `*_a4w4.json` |
| 缺少 `timer_pair.json` 或找不到 P95 | DeepEP 使用 `--measure-timer`，DeepGEMM 使用 `--timer 0`。确认当前目录属于正确的作业和入口 |
| 时间线错位或 P95 突增 | 先检查参考时刻、放行极差与慢 rank，再对照 Dispatch、两层 GMM、SwiGLU、Combine 等待。流水有重叠，各阶段时长不能直接相加 |
| 只收齐部分 BS 或 rank | 保留版本、命令、失败日志、原始数据。单档复测另存，未覆盖的点保持待测 |

相关入口见 [DeepEP 批量启动器](../scripts/batch_launch.py)、[计时与分位数实现](../python/deep_ep_experimental/megamoe/performance.py)、[EP64 报告校验](../tests/w4a4/test_ep64.py) 和 [Flash 迁移说明](flash-ep64-migration.md)。
