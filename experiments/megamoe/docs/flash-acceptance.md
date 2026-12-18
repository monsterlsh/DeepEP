# DeepEP Flash 验收手册

本手册区分三项结论。CPU Golden 和 NPU 小算子级联同时通过才说明数值达到验收标准。配对计时通过表示采样有效。能否持平 DeepGEMM 取决于同 EP、同精度、同批量的实测对照。

- 迁移代码见 [分阶段记录](flash-ep64-migration.md)，单机设备证据见 [EP8 记录](flash-ep8-validation.md)。
- 迁移前的 DeepEP 为 lueelu/main 的 `b4adf14e`，修复前的六档实测代码对应 `c166a56e`。`75710981` 额外允许批量启动器回读调优配置。主测默认数值和计时方式未变。采用当前脚本发起可选实验时，使用包含该修复的 wheel。
- 修复前的六档级联使用 mega_test 的 `b3e0bc7`。它执行独立的 HCCL AllToAll、排序、分专家量化和两次矩阵乘、逆排列、回传和归并。只复用统一的测试数据定义。融合算子和级联分别运行，同步完成后才比较。

**验收入口**　[192 组逐档用例及命令](flash-cases.csv) · [EP8 三方精度与计时结果](flash-ep8-results.csv) · [EP16 逐档进度](flash-ep16-results.csv) · [EP32 性能明细](flash-ep32-results.csv) · [泛化用例，暂不执行](flash-deferred.csv)

按 ID 可以将主测清单和结果表关联。清单每行给出单档定位和正式六档两种命令。正式验收同一组的六档复用一个 buffer，统一采用 BS 上限 1024。每组连续六行的“六档”命令只执行一次。相对误差在 CSV 中是小数，耗时单位为 μs。

## 本轮结果（2026-12-18，北京时间）

下表保留修复前的六档结果。新版本使用逐 token 门限，实测范围和数据见[修复后 EP8 抽测](#修复后-ep8-抽测)。

| 规模 | DeepEP 对 CPU | 级联对 CPU 及 DeepEP 对级联 | 当前版配对计时 | 旧版 A8W4 | 尚缺条件 |
| --- | --- | --- | --- | --- | --- |
| EP8 | 48/48 | 48/48 | 48/48 | 0/24 | 旧版已构建并通过 192 个 Golden 文件预检。整机锁超时，未启动旧版设备任务 |
| EP16 | A4W4 24/24，A8W4 未测 | 未运行 | 未运行 | 未运行 | 两台机器已完成 48 组 CPU Golden。开始 A8W4 前有 4 张卡被占用，已停止 |
| EP32 | 未运行 | 未运行 | 48/48 | 未运行 | 本轮只测融合性能，精度和旧版基线待补 |
| EP64 | 未上卡 | 未上卡 | 未上卡 | 未上卡 | 当前范围只有 7 台，每台 8 卡。全部可用时仍缺 1 台 |

**03:00 多机复查**　经 177.31.23.1 核实有 6 台不同主机可达。21 和 25 通过了两轮设备空闲与锁检查，通信网卡双向连通，16 张卡的链路检查通过。22 和 23 有整机锁，24 和 26 有卡忙，27 拒绝 SSH。当时未启动 EP32、EP64 和 EP8 旧版。EP32 后续单独完成了性能测试。

**EP16 实测**　21 负责 rank 0–7，25 负责 8–15。两机共生成或复用 768 份 CPU 参考文件。A4W4 在 E384/448、S0/1、六档 BS 下全部通过，共 129,024 个 token，超限元素为 0，首次和累计计数均一致。最差相对 RMSE 为 **0.059303%**，对应 E384 S1 BS64 的 rank 0。另跑的 BS32 烟测未重复计入。03:32 和 03:35 两次在 A8W4 首组启动前检测到 25 仅空闲 4 张卡，均安全退出，已完成的 A4W4 组没有重跑。结果表中 `NOT_RUN` 表示未执行，空白误差和耗时不能按 0 统计。EP16 的级联和计时仍待补测。

EP8 在 177.31.23.1 的 8 张 Ascend 950DT 上完成，后端为 `mte_optimized`。每种对照均覆盖 129,024 个 token。三组比较的超限元素均为 0，接收计数和两次累计值均正确。DeepEP 对 CPU 和级联对 CPU 的最差相对 RMSE 均为 **0.068028%**，出现在 A4W4 E448 S0 BS512。DeepEP 对级联的最差值为 **0.038584%**，出现在 A8W4 E448 S0 BS128。首次级联烟测暴露了有存储偏移量的切片读错专家的问题。对专家张量使用独立存储后重新执行全部 48 组，结果表仅取完整重测。

EP8 关闭 Timer 后的逐轮最慢卡 P50 如下。列名为每卡 BS，单位为 μs。

| 路由 | E | 共享 | 32 | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A8W4 | 384 | 关 | 373.23 | 381.28 | 391.05 | 440.24 | 592.38 | 804.55 |
| A8W4 | 384 | A8W8 | 389.53 | 401.99 | 422.23 | 494.81 | 651.94 | 859.59 |
| A8W4 | 448 | 关 | 423.46 | 431.51 | 442.81 | 465.40 | 650.23 | 870.69 |
| A8W4 | 448 | A8W8 | 440.71 | 453.00 | 474.81 | 520.34 | 720.17 | 945.56 |
| A4W4 | 384 | 关 | 391.73 | 403.68 | 414.41 | 434.44 | 505.88 | 743.56 |
| A4W4 | 384 | A8W8 | 425.70 | 444.72 | 470.10 | 492.98 | 594.09 | 867.72 |
| A4W4 | 448 | 关 | 445.60 | 458.19 | 471.11 | 493.38 | 551.51 | 772.50 |
| A4W4 | 448 | A8W8 | 479.35 | 498.61 | 526.20 | 550.78 | 641.96 | 910.26 |

本轮 EP8 级联启动时取得了 8 个逐卡锁，连续两次检查卡上没有运行进程。随后在准备旧版性能对照时发现另有持续多日的整机锁。旧版从 00:33:38 等到 01:03:47，以退出码 97 结束，记录到 30 次等待、0 次设备启动。新旧版同机独占条件尚未得到确认。复测时同时核对整机和逐卡锁，若无法确认当前版的独占环境，在同一空闲窗口重测两版。

旧版 A8W4 尚未实测的单元格留空，状态为 `PENDING`。旧版无两层原生 A4W4，状态为 `N/A`。没有同机对照时不计算加速比。尚无完整的 DeepGEMM 同形状实测，不能据此判断性能持平。

本轮当前版和迁移前版 wheel 的 SHA-256 分别为 `81025152eb102bbef3456f9211f06d2e580f721c9c8c5120f8da89c58b007e37` 和 `6c4f506ca135b21f919ac96b65937227321e39f2959f457d1cd62d1adb1b6d64`。复测时记录实际构建摘要。

### EP32 性能实测

本轮仅测当前版 DeepEP 融合算子。2026-12-18 北京时间约 07:34 至 08:49，经 23 协调，21、22、23、25 顺次对应 rank 0–7、8–15、16–23、24–31。四台机器均为 8 × Ascend 950DT，使用与 EP8 相同的 c166a56e 设备构建和 `mte_optimized` 后端。测试后已释放临时锁，原有两台机器的整机锁和队列恢复至测试前状态。

下表为关闭 Timer 时的逐轮最慢卡 P50，单位为 μs，列名为每卡 BS。每组在同一 buffer 中顺序测六档。每个 Timer 状态各有 60 轮有效样本。独立复算了 5,760 轮和 184,320 个逐卡耗时，48 组 P50、P95、P99 与仓内计时汇总一致。CPU Golden、级联和迁移前基线本轮都未运行，不能从这张表推断精度达标或与 DeepGEMM 持平。

| 路由 | E | 共享 | 32 | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A8W4 | 384 | 关 | 162.28 | 191.88 | 236.89 | 334.68 | 619.54 | 1041.56 |
| A8W4 | 384 | A8W8 | 180.91 | 211.37 | 264.62 | 369.74 | 653.45 | 1074.23 |
| A8W4 | 448 | 关 | 175.79 | 196.23 | 251.99 | 355.08 | 605.15 | 1026.23 |
| A8W4 | 448 | A8W8 | 189.65 | 217.08 | 276.74 | 392.22 | 648.28 | 1074.02 |
| A4W4 | 384 | 关 | 161.95 | 181.80 | 220.39 | 344.40 | 720.51 | 1005.21 |
| A4W4 | 384 | A8W8 | 194.59 | 219.82 | 269.98 | 391.00 | 795.95 | 1116.71 |
| A4W4 | 448 | 关 | 169.79 | 186.84 | 221.13 | 342.92 | 611.34 | 1106.79 |
| A4W4 | 448 | A8W8 | 202.11 | 224.50 | 271.13 | 387.88 | 677.83 | 1211.28 |

BS512 的 E384 S1 值得优先分析。A4W4 的 P50 为 795.95 μs，A8W4 为 653.45 μs，前者高 142.50 μs（21.81%）。四台机器分别按每轮本机最慢卡统计，A4W4 的 P50 均在 794.36–795.59 μs。

同档位的单次 Timer 记录中，对 rank 0–7 分别取各阶段的中位数。A4W4 与 A8W4 的首段为 103.82 / 43.08 μs，Dispatch 至首个 GMM 为 56.78 / 28.62 μs，GMM 窗口为 345.71 / 343.30 μs，尾段为 256.77 / 211.50 μs。可先检查首段同步、首波放行和末尾回传。记录点可能表示指令发出，各阶段可含等待。这些数值仅用于定位，不能相加解释全局 P50，不能据此给出因果结论。CSV 中的 `median_trace_*` 列使用这一口径。

### 修复后 EP8 抽测

使用 DeepEP `21d71e6d` 对应的 C++ 和 Python 代码，在 177.31.21.1 的 8 张 Ascend 950 上运行。使用 CANN 9.2.0、Python 3.12 和独立安装的 wheel，SHA-256 为 `7ceab0a7ebdef4167bae46d9d159d36705f2b3b8221c2e6ca0d9ddda2f563bf5`。等长 balanced 路由，每组容量固定为 512，依次运行 BS32、BS512。下面的最大值跨 8 个 rank 统计。开关值见[调度说明](flash-ep64-migration.md#迁移后回归与-a4w4-调优)。

| 模式 | 专家 | 共享专家 | 调度值 | 每卡 BS | 最大整卡相对 RMSE | 最大逐行相对 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4W4 | 384 | 1 | 7 | 32 | 0.01951% | 0.10654% |
| A4W4 | 384 | 1 | 7 | 512 | 0.03943% | 0.54311% |
| A4W4 | 448 | 0 | 3 | 32 | 0 | 0 |
| A4W4 | 448 | 0 | 3 | 512 | 0.06803% | 0.99426% |
| A8W4 | 384 | 0 | 0 | 32 | 0.02481% | 0.09200% |
| A8W4 | 384 | 0 | 0 | 512 | 0.01659% | 0.17583% |

6 组 CPU 对照共 13,056 个 token，混合误差超限元素为 0，首次与累计接收计数均一致。A4W4 E384 S1 开关 7 另完成 69 轮窗口复用，每卡 16,963 个 token，包含延迟 rank 7 及空专家。逐轮对照的是关闭调度优化的新窗口，输出逐元素相同。

C++ 主机回归覆盖两套 MTE 内核，EP16 E448 S0 和 EP32 E384/448 S0 的迟到计数不再被接受。EP64 E384/448 的 BS256、512 混合权重布局不再触发不同通信协议。这些是主机侧测试结果，仍需多机实测。对应的级联工具为 mega_test `6bf1c8b`，旧版逐卡报告会标记为 `LEGACY`，本轮未重跑 NPU 级联。

**A4W4 E384 S1 调度对照**　共享专家为 A8W8。两次运行固定 seed 1234、wave_groups 8、dispatch_slots 6。逐轮取 8 卡最大耗时，再统计关闭 Timer 的 60 轮，单位 μs。已从原始逐卡记录复算全部分位数。变化率按未舍入的 P50 计算。

| 每卡 BS | 默认 0 P50 | 全开 7 P50 | P50 变化 | 默认 0 P95 | 全开 7 P95 | 默认 0 P99 | 全开 7 P99 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 432.15 | 417.62 | −3.36% | 434.98 | 419.95 | 435.45 | 421.44 |
| 512 | 599.77 | 582.92 | −2.81% | 601.42 | 584.56 | 602.60 | 585.71 |

首次性能任务在 HCCL AllReduce 初始化时失败，未计入。再次确认空闲后，默认及全开两组均成功完成。随后 A8W4 E448 S1 的 early 对照在启动前检测到设备占用，未运行。以上是同一修复版内的单次调度对照，不计入此前的六档验收表。默认仍为 0，暂不能推断 EP32 或 EP64 收益，也不能据此判断是否持平 DeepGEMM。

在 DeepEP 根目录按下文[准备环境](#环境分组和运行顺序)后，使用新的 RUN_ROOT 执行以下命令。可先加 `--plan` 检查参数。

```bash
case_script=experiments/megamoe/scripts/flash_case.py
python "$case_script" cpu --ep 8 --mode a4w4 --experts 384 --shared 1 --bs 32 512 --a4-mte-schedule 7
python "$case_script" cpu --ep 8 --mode a4w4 --experts 448 --shared 0 --bs 32 512 --a4-mte-schedule 3
python "$case_script" cpu --ep 8 --mode a8w4 --experts 384 --shared 0 --bs 32 512
python "$case_script" reuse --ep 8 --mode a4w4 --experts 384 --shared 1 --a4-mte-schedule 7
for mask in 0 7; do
  python "$case_script" perf --ep 8 --mode a4w4 --experts 384 --shared 1 --bs 32 512 --a4-mte-schedule "$mask"
done
```

## 1. 可执行用例

固定 H=5120、I=2304、TopK=6、E=384 或 448、S=0 或 1，等长 balanced 路由、seed 1234、SwiGLU 硬限幅 10。路由权重在激活量化前乘且只乘一次，S1 两层共享专家均为 A8W8。BS 为**每卡** token 数，严格采用 DeepGEMM 脚本的 **32、64、128、256、512、1024**。每种 EP 各 48 组形状，四种 EP 共 192 组。所有主测均用全部 token。

| EP | 节点数 × 卡数 | 每 rank 路由专家数 E384 / E448 | 全局 token 数 | 每个 BS 的有效回传行数 | 主测覆盖 |
| --- | --- | --- | --- | --- | --- |
| EP8 | 1 × 8 | 48 / 56 | 8 × BS | 48 × BS | 单机 MTE，四种组合 |
| EP16 | 2 × 8 | 24 / 28 | 16 × BS | 96 × BS | 双机 MTE，四种组合 |
| EP32 | 4 × 8 | 12 / 14 | 32 × BS | 192 × BS | 四机 MTE，四种组合 |
| EP64 | 8 × 8 | 6 / 7 | 64 × BS | 384 × BS | 八机 MTE，另列 Hybrid 对照 |

每种规模均有 E384 与 E448 两种配置。A4W4 的路由 GMM1 和 GMM2 均须执行原生 FP4×FP4。单层升精、仅 CPU 模拟或改用 A8W4 不能计作 A4W4 通过。S0 不传共享权重，S1 加入一个共享专家。

| 参数 | 路由 GMM1 / GMM2 | 共享专家 | 迁移前性能 | 单独执行参数 |
| --- | --- | --- | --- | --- |
| A4-S0 | A4W4 / A4W4 | 无 | N/A | `--mode a4w4 --shared 0` |
| A4-S1 | A4W4 / A4W4 | A8W8 | N/A | `--mode a4w4 --shared 1` |
| A8-S0 | A8W4 / A8W4 | 无 | 支持，待测 | `--mode a8w4 --shared 0` |
| A8-S1 | A8W4 / A8W4 | A8W8 | 支持，待测 | `--mode a8w4 --shared 1` |

### 环境、分组和运行顺序

1. 从 `root@177.31.23.1` 作为跳板访问授权节点。每次先用 `hostname`、`cat /proc/sys/kernel/random/boot_id`、`npu-smi info` 与 `lslocks` 核实不同物理机、卡的健康、占用和整机/逐卡预约。启动前两次检查全部空闲。任一节点忙、锁被占用、SSH 失败、环境缺失或节点不够，该规模记为未运行。不能用同一节点重复凑数。
2. 固定同一套 CANN、驱动、Torch、torch_npu、SHMEM、CATLASS 和八张可见设备。校验每台机器的 wheel SHA-256 和模型 JSON。当前与旧版 wheel 分开安装并记录实际导入路径。用支持 MegaMoE 和 Timer 的构建，保留 `_build_info.json`。实测为 Ascend 950DT、CANN 9.2.0、Torch 2.10.0、torch_npu 2.10.0.post7。配对计时需要 `torch.npu._sleep` 和 L2 flush 可用。
3. 每台机器在 DeepEP 根目录启动相同 case。NODE_RANK 从 0 连续编号，每机 8 个进程。MASTER_ADDR 取实际 rank 0 机器的通信 IP，HCCL_IF_IP 使用本机 IP。MASTER_PORT 和 SHMEM 端口不同且均空闲。多组作业使用不同端口和 RUN_ROOT。若使用本地盘，汇总时按全局 rank 归档各机结果。
4. 先生成或校验 CPU Golden，再做当前版 CPU 对照与级联对照，然后单独运行配对计时。跨机 CPU 生成速度差异较大时，先在所有主机完成 golden 阶段再运行 cpu 和 cascade。Golden 复用须通过版本、形状、输入、路由和内容摘要检查。新旧版性能用同一台机器、同一拓扑和无其他任务干扰的窗口。

`cascade` 随 DeepEP 源码提供[独立小算子实现](../flash_cascade/)。新环境只需准备上面的运行环境和配套的 MegaMoE wheel，无需拉取 `mega_test` 或设置 `MEGA_TEST`。

如需使用外部级联，脚本依次按 `--mega-test`、环境变量 `MEGA_TEST`、与 DeepEP 同级的 `mega_test` 确定目录。所选目录缺少精度入口、专家实现或报告工具时，自动使用内置版本。多机建议在每个节点都加 `--bundled-cascade` 统一使用内置代码。`--plan` 中的 `flash_cascade.accuracy` 和 `flash_cascade.report` 表示内置版本。实际运行中出现的精度或通信错误会直接报错。

~~~bash
# 单机示例。为每次验收选择独立的结果目录。
export RUN_ROOT=/path/to/results/flash-001
export NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29654
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:26733
# EP8 允许自动选本机网卡。如需指定，填本机通信 IP。
unset HCCL_IF_IP
case_script=experiments/megamoe/scripts/flash_case.py
# 多机时每台都要设置 NODE_RANK、本机 HCCL_IF_IP 和相同的 MASTER_ADDR、DEEPEP_SHMEM_ENDPOINT。
# export NODE_RANK=1 HCCL_IF_IP=$WORKER_IP MASTER_ADDR=$HEAD_IP DEEPEP_SHMEM_ENDPOINT=tcp://$HEAD_IP:26733
~~~

[启动脚本](../scripts/flash_case.py) 只启动本机 8 个 worker。加 `--plan` 可预览完整参数，不启动进程。省略 `--bs` 代表一次跑全部六档。单档调试可加 `--bs 32`。单独复测某个 case 要使用新的 RUN_ROOT，保留失败日志。

### 逐 EP 运行

下面每个调用对应一个 EP、一个 E、一种路由精度和一个共享配置的六档 BS。执行前设置同一批次的环境，所有节点按相同顺序调用。单机不需要其他节点。选择一个已确认可用的规模，按表替换 shape 参数即可。

~~~bash
run_shape() {
  local ep=$1 e=$2 mode=$3 s=$4 stage
  for stage in cpu cascade perf; do
    python "$case_script" "$stage" --ep "$ep" --experts "$e" --mode "$mode" --shared "$s" || return 1
  done
}

# 单组示例与下面的全矩阵二选一。选择目标规模的一行，去掉行首注释后执行。
# run_shape 8  384 a4w4 1
# run_shape 16 384 a4w4 1
# run_shape 32 384 a4w4 1
# run_shape 64 384 a4w4 1
~~~

~~~bash
# 全矩阵按 EP 独立运行。EP=8 / 16 / 32 / 64。
EP=8
for e in 384 448; do
  for mode in a4w4 a8w4; do
    for s in 0 1; do
      run_shape "$EP" "$e" "$mode" "$s" || exit 1
    done
  done
done
~~~

### 每个案例的一键参数

以下每行执行 6 档。EP、E、路由精度和共享开关共同确定模型形状，命令继承本节的环境及 run_shape 函数。切换 EP 后，先按实际节点数重设分布式变量。

| EP | E | 每卡专家 | 路由 | 共享 | CPU、级联和性能 | 旧版性能，在旧环境执行 |
| --- | --- | --- | --- | --- | --- | --- |
| EP8 | 384 | 48 | A8W4 | 关闭 | `run_shape 8 384 a8w4 0` | `python "$case_script" before --ep 8 --experts 384 --shared 0 --mode a8w4` |
| EP8 | 384 | 48 | A8W4 | A8W8 | `run_shape 8 384 a8w4 1` | `python "$case_script" before --ep 8 --experts 384 --shared 1 --mode a8w4` |
| EP8 | 384 | 48 | A4W4 | 关闭 | `run_shape 8 384 a4w4 0` | N/A |
| EP8 | 384 | 48 | A4W4 | A8W8 | `run_shape 8 384 a4w4 1` | N/A |
| EP8 | 448 | 56 | A8W4 | 关闭 | `run_shape 8 448 a8w4 0` | `python "$case_script" before --ep 8 --experts 448 --shared 0 --mode a8w4` |
| EP8 | 448 | 56 | A8W4 | A8W8 | `run_shape 8 448 a8w4 1` | `python "$case_script" before --ep 8 --experts 448 --shared 1 --mode a8w4` |
| EP8 | 448 | 56 | A4W4 | 关闭 | `run_shape 8 448 a4w4 0` | N/A |
| EP8 | 448 | 56 | A4W4 | A8W8 | `run_shape 8 448 a4w4 1` | N/A |
| EP16 | 384 | 24 | A8W4 | 关闭 | `run_shape 16 384 a8w4 0` | `python "$case_script" before --ep 16 --experts 384 --shared 0 --mode a8w4` |
| EP16 | 384 | 24 | A8W4 | A8W8 | `run_shape 16 384 a8w4 1` | `python "$case_script" before --ep 16 --experts 384 --shared 1 --mode a8w4` |
| EP16 | 384 | 24 | A4W4 | 关闭 | `run_shape 16 384 a4w4 0` | N/A |
| EP16 | 384 | 24 | A4W4 | A8W8 | `run_shape 16 384 a4w4 1` | N/A |
| EP16 | 448 | 28 | A8W4 | 关闭 | `run_shape 16 448 a8w4 0` | `python "$case_script" before --ep 16 --experts 448 --shared 0 --mode a8w4` |
| EP16 | 448 | 28 | A8W4 | A8W8 | `run_shape 16 448 a8w4 1` | `python "$case_script" before --ep 16 --experts 448 --shared 1 --mode a8w4` |
| EP16 | 448 | 28 | A4W4 | 关闭 | `run_shape 16 448 a4w4 0` | N/A |
| EP16 | 448 | 28 | A4W4 | A8W8 | `run_shape 16 448 a4w4 1` | N/A |
| EP32 | 384 | 12 | A8W4 | 关闭 | `run_shape 32 384 a8w4 0` | `python "$case_script" before --ep 32 --experts 384 --shared 0 --mode a8w4` |
| EP32 | 384 | 12 | A8W4 | A8W8 | `run_shape 32 384 a8w4 1` | `python "$case_script" before --ep 32 --experts 384 --shared 1 --mode a8w4` |
| EP32 | 384 | 12 | A4W4 | 关闭 | `run_shape 32 384 a4w4 0` | N/A |
| EP32 | 384 | 12 | A4W4 | A8W8 | `run_shape 32 384 a4w4 1` | N/A |
| EP32 | 448 | 14 | A8W4 | 关闭 | `run_shape 32 448 a8w4 0` | `python "$case_script" before --ep 32 --experts 448 --shared 0 --mode a8w4` |
| EP32 | 448 | 14 | A8W4 | A8W8 | `run_shape 32 448 a8w4 1` | `python "$case_script" before --ep 32 --experts 448 --shared 1 --mode a8w4` |
| EP32 | 448 | 14 | A4W4 | 关闭 | `run_shape 32 448 a4w4 0` | N/A |
| EP32 | 448 | 14 | A4W4 | A8W8 | `run_shape 32 448 a4w4 1` | N/A |
| EP64 | 384 | 6 | A8W4 | 关闭 | `run_shape 64 384 a8w4 0` | `python "$case_script" before --ep 64 --experts 384 --shared 0 --mode a8w4` |
| EP64 | 384 | 6 | A8W4 | A8W8 | `run_shape 64 384 a8w4 1` | `python "$case_script" before --ep 64 --experts 384 --shared 1 --mode a8w4` |
| EP64 | 384 | 6 | A4W4 | 关闭 | `run_shape 64 384 a4w4 0` | N/A |
| EP64 | 384 | 6 | A4W4 | A8W8 | `run_shape 64 384 a4w4 1` | N/A |
| EP64 | 448 | 7 | A8W4 | 关闭 | `run_shape 64 448 a8w4 0` | `python "$case_script" before --ep 64 --experts 448 --shared 0 --mode a8w4` |
| EP64 | 448 | 7 | A8W4 | A8W8 | `run_shape 64 448 a8w4 1` | `python "$case_script" before --ep 64 --experts 448 --shared 1 --mode a8w4` |
| EP64 | 448 | 7 | A4W4 | 关闭 | `run_shape 64 448 a4w4 0` | N/A |
| EP64 | 448 | 7 | A4W4 | A8W8 | `run_shape 64 448 a4w4 1` | N/A |

## 2. 每项检查与判定

| 阶段 | 操作 | 判定 | 证据文件 |
| --- | --- | --- | --- |
| golden | 同一 BF16 源生成预量化输入、原始权重和 scale，计算全部路由与共享输出 | 每档每个源 rank 都有完整有效缓存，选中 token 为 0 到 BS−1 | 按契约摘要分目录的 rank_*.npz |
| cpu | DeepEP 融合调用两次。计数器初值 7，分别保存一次和累加结果 | 单次计数等于 CPU 直方图，第二次等于 7 加两倍直方图。每个 rank 的所有元素与 CPU 比较 | rank_0/bs_*/accuracy.json、各 rank 的 manifest.json |
| cascade | 用相同 BF16 源、权重和 TopK 显式分发到专家。级联使用独立小算子。回传后按原 token 和 TopK 槽位累加，再加共享输出 | DeepEP 对 CPU、级联对 CPU、DeepEP 对级联三组均通过，且本地专家计数逐项一致。结果缺失按失败处理 | rank 0 写出的 a*w4_E*_S*/bs_*.json 和 summary.csv |
| perf | 调用本仓 benchmark 的 --mode perf --measure-timer --timer，采集独立流水 | 计时开关前后输出有限且通过 assert_close（rtol=0.02，atol=0.01），各 rank 数据完整有效。每个开关各有 60 个逐轮最慢卡样本 | timer_samples.json、timer_pair.json、timer_backend.json、timer/、resources.json |
| before | 使用迁移前 b4adf14e wheel 的原始 A8W4 算子，在同一输入上复用配对采样逻辑 | 对齐预量化数据、权重、加权时机、限幅、计时和 EP。A4W4 没有原生旧基线，必须写 N/A | 旧版本 manifest、精度记录、逐 rank 配对样本和分位数 |

**精度门限**要求所有元素有限。每元素绝对误差小于 0.01 时取绝对值，否则除以两侧绝对值较大值与 2⁻¹⁴/0.01 的最大值加 10⁻⁹。混合误差大于 0.01 的比例不得超过 5%，最大混合误差不超过 0.1。三组比较的逐 rank 相对 RMSE 都不得超过 2%，以捕获全条路由漏算但绝对误差偏小的情况。2% 是当前仓内初始门限，不能据此忽略计数错误。使用不同排序或截断后的 token 采样不算通过。

修复后还要逐 token 检查误差。若该行 RMSE 同时大于参考行 RMS 的 2% 和 2⁻¹⁴，判定失败。报告保留 `worst_token_index`、`max_token_relative_rmse` 及行门限，近零行的分母下限为 2⁻¹⁴ / 0.02。旧报告可用于回查已测指标，缺少逐行字段时不能当作通过新门禁。新版本的[复用回归和 A4W4 调度实验](flash-ep64-migration.md#迁移后回归与-a4w4-调优)单独保留结果。

**性能采样**采用关、开、开、关四段。每段预热 10 次，保留 30 次。先对同一轮所有 rank 的融合内核时间取最大值，再按同一 Timer 状态汇总 60 个样本，统计 P50、P95、P99，单位微秒。主指标使用 Timer 关闭，开启只用于分析开销和流水。不能用默认 perf 的最快 rank 均值替换此值。提速倍数等于迁移前 P50 除以迁移后 P50。延迟变化等于迁移后除以迁移前再减一。负数代表变快。每个 EP、E、S、精度、BS 分开判断。只有同条件的实测才可用于速度结论。

### 迁移前的同口径基线

迁移前 wheel 不含配对计时 CLI。先在当前环境中完成 golden，用同一 RUN_ROOT 在隔离的旧版环境调用 [对照脚本](../scripts/flash_before.py)。不要将当前版 Python 包放在旧版 PYTHONPATH 前面。每个 host 的旧版进程仍从本机相同 rank 开始。脚本和配置来自当前 checkout，融合库来自旧版 wheel。

~~~bash
# 旧版隔离环境已激活，当前工作目录仍为新 checkout 的根目录。
EP=8
for e in 384 448; do
  for s in 0 1; do
    python "$case_script" before --ep "$EP" --experts "$e" --mode a8w4 --shared "$s" || exit 1
  done
done
~~~

完成两版运行后，按全局 rank 将各机的 cpu、perf、before 和主机 0 的 cascade 目录汇齐。核对主机顺序、构建、卡型、软件版本及独占记录后，在当前 checkout 使用 [对比脚本](../scripts/flash_compare.py)。脚本对 24 组 A8W4 复算每轮最慢 rank，核对两版的精度、计数、级联汇总、旧版构建指纹和计时报告。任一精度失败则保留原始时延，留空加速比并以非零状态退出。主机身份需结合原始启动记录核实。

~~~bash
python experiments/megamoe/scripts/flash_compare.py --ep "$EP" --root "$RUN_ROOT" \
  --csv "$RUN_ROOT/ep${EP}-a8w4-before-after.csv"
~~~

### DeepGEMM 同精度目标

在 DeepGEMM checkout 执行。原始入口 `scripts/pull_and_run_megamoe_ep64.sh --timer 1` 会先快进更新。固定版本对照可直接调用下列底层启动器，记录 code_sync.json 中的提交。主机列表必须显式传入，第一台是实际执行的主节点，跨机通过 23 跳板。未配置完整主机列表时不运行。原版 2b14c07 的批量启动器只固定 E384、A8W4、S1。其他组合要求含相应路由、专家数和共享开关的版本，且修改已进入打包用的提交。禁止把未提交的命令行扩展当作已分发的设备版本。

~~~bash
# HOSTS 是 Bash 数组，含 EP/8 台不同主机，已完成空闲与网络检查。
cd "$DEEPGEMM_ROOT"
for timer in 0 1; do
  bash scripts/launch_megamoe_ep64.sh --hosts "${HOSTS[@]}" --num-processes 8 \
    --routing balanced --bs 32 64 128 256 512 1024 --timer "$timer" || exit 1
done
# 带扩展选项的版本再按形状添加 --routed-mode a4w4 --num-experts 448 --num-shared-experts 0
~~~

用关闭 Timer 的 rank_max_percentiles.csv 比较同一档 BS 的分位数，使用开启的时间线定位首波等待、路由投影、回传和归约瓶颈。DeepGEMM 的单次采样通常为 30 轮，DeepEP 另保留两个 30 轮关闭区间，以便逐段比较。两侧的预热、时钟校准、缓存状态、LL 和拓扑都要记录。单机 EP8 的 E384 表示每卡 48 个路由专家，无法替代 EP64 的每卡 6 个路由专家。

## 3. 泛化与诊断清单（暂不执行）

[逐 EP 预览清单](flash-deferred.csv)包含 200 组参数，覆盖 6 个通用专项各 32 组及 EP64 Hybrid 8 组。每组包含所需阶段的完整预览命令和判定项。这些用例留待专项验证，不计入四个 EP 的主测覆盖率。以下命令均为预览，仅在另行启动专项时去掉 --plan。一级变量保持不变，单次只改变表内条件。EP8、16、32、64 分别对应 1、2、4、8 台机器。

| 编号 | 范围 | 参数 | 关注点 |
| --- | --- | --- | --- |
| G01 | 全部 EP | cpu --variant random | 非均匀分布及负路由权重下的单次和累计计数、边界行与 CPU 输出 |
| G02 | 全部 EP | cpu --variant skewed | 空 peer、热点专家、超长专家片段，不能卡死或漏写 |
| G03 | 全部 EP | cpu 和 perf 各用 --variant early | 双缓冲、哨兵判定、共享迟到时回退，比较标准路径误差与 P95 |
| G04 | 全部 EP | cpu --variant rms | 归约后 BF16 舍入，再用 FP32 计算 RMSNorm，epsilon 为 1e-6 |
| G05 | 仅 EP64 | cpu 和 perf 各用 --variant hybrid | 同机 MTE、跨机 UDMA、真实发出行数与队列排空。balanced 每轮共 384×BS 行，同机 48×BS，跨机 336×BS。预留队列不能证明实际传输 |
| G06 | 全部 EP | perf --variant clock | 核对设备采样、放行偏差和流水可合并性，不能与未校准组混报 |
| G07 | 全部 EP | reuse | 69 轮复用及慢 rank，包含 BS1、256、257 的协议边界。独立压力序列不改变主测六档。EP8 已有侧边历史回归，当前不重跑 |

~~~bash
python "$case_script" cpu --ep 16 --experts 448 --shared 1 --mode a4w4 --variant skewed --plan
python "$case_script" perf --ep 64 --experts 384 --shared 1 --mode a8w4 --variant hybrid --plan
python "$case_script" reuse --ep 32 --experts 384 --shared 0 --mode a4w4 --plan
~~~

## 4. 归档核对

目录为 RUN_ROOT/ep规模/变体/模式_E专家数_S共享数/bs_档位/阶段。保存实际命令、版本、wheel 摘要、主机顺序、运行时间、退出码、日志和原始 rank 数据。失败保留首个异常及其 rank，重跑另存。Python 驱动返回成功后仍须核验所有 rank 和 BS 齐全。

~~~bash
# 单个 EP 的 8 组全部归档后，在具备所有 rank 结果的主机执行。
export DEEPEP_MEGAMOE_TEST_EP="$EP"
for e in 384 448; do
  for s in 0 1; do
    for mode in a4w4 a8w4; do
      suite=W4A4
      if [[ $mode == a8w4 ]]; then suite=W4A8; fi
      if [[ $s == 0 ]]; then suite=${suite}_S0; fi
      dir="$RUN_ROOT/ep$EP/standard/${mode}_E${e}_S${s}/bs_32-64-128-256-512-1024"
      export "DEEPEP_${suite}_E${e}_ACCURACY=$dir/cpu"
      export "DEEPEP_${suite}_E${e}_PERF=$dir/perf"
    done
  done
done
python -m pytest -q experiments/megamoe/tests/w4a4/test_ep64.py::test_flash_ep64 -ra
~~~

只有 96 项全部通过且没有跳过，才能判定该 EP 的仓内精度和计时归档完整。级联另检查 8 个 summary.csv 中的 48 项，并保留全量 rank JSON。CPU 与级联未通过、未完成或精度模式不一致的配置不进入性能结论。
