# Flash EP64 迁移说明

基于 DeepEP `main` 的 `b4adf14e`，移入 [Flash 分支的 f27a5cc](https://github.com/baimangmang3/DeepEP/commit/f27a5cc26b6d2822e0c6aae8171ccd901327dbe8)。该提交的父版本为 `03a2a4c`。保留主干的 SHMEM 固定版本、EP4/8/16 后端选择和 CLOS 配置检查。以下按功能对照 [DeepGEMM-Ascend-public 的 2b14c07](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/2b14c074b31b6da808688a21b03128c2db9690c8)，统计包含 DeepEP 原有能力。

## 当前范围

Flash 推理使用 H=5120、I=2304、K=6、E=384 或 448、S=0 或 1。S=1 时两层共享权重和激活均为 FP8。两种路由精度共用 BF16 回传，每行 10240 字节。按主机通过的精度和几何条件选择内核，设备编译、多机数值和性能需要分别记录。本文的“接入”只表示存在对应代码路径。

| 阶段 | 代码入口 | P0 复核与边界 |
| --- | --- | --- |
| part1 | [A8W4 流水](../csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w4.hpp) | Compact route、首批放行、跨 GMM 分核和共享专家重叠。保留原 A8W4 兼容分派 |
| part2 | [时钟](../python/deep_ep_experimental/megamoe/clock_align.py) 和 [Golden](../python/deep_ep_experimental/megamoe/golden.py) | 对齐硬限幅 10、SwiGLU 后量化前加权、设备时钟和专家计数。固定窗口偏移避免切换 BS 时覆盖计数表 |
| part3 | [记录布局](../csrc/kernels/mega_moe/quantized/common/mega_moe_dispatch_record.hpp) 和 [计数](../csrc/kernels/mega_moe/common/mega_moe_count_epoch.hpp) | 每行激活分别为 5120 或 2560 字节。加 160 字节 scale 和 32 字节权重，步长为 5312 或 2752 字节。旧槽失效及等长 Rail 包的完整代数防止第 65 轮误读 |
| part4 | [原生 MX Wave](../csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w8.hpp) 和 [量化](../csrc/kernels/mega_moe/quantized/epilogue/quant/deepinfer_swiglu_quant.hpp) | A4 的两层路由 GMM 使用 FP4×FP4。M128 的 GMM1 配合 M256 的 ready 标记，避免双 BF16 tile 耗尽 UB。单卡投影或 CPU 数值成功仍需验证完整融合通信 |
| part5 | [按 peer 发送](../csrc/kernels/mega_moe/quantized/stage/mega_moe_peer_combine.hpp) | 8 个连续 rank 每机的 EP64 专用队列路径使用同机 MTE、跨机 UDMA，最多 16 行批量提交。每个队列有唯一 AIV1 写者，缺少可用队列的 peer 回落 MTE。A4 整行与分列回传互斥 |
| part6 | [BF16 归约](../csrc/kernels/mega_moe/quantized/stage/mega_moe_unpermute.hpp) | 默认关闭。一个 buffer 初始化两个接收区，每轮交替使用。扫描每个 BF16 lane，在首个缺行或共享专家未就绪的 token 处停止，原输出同步后仅处理剩余行。仍须回收队列和重置哨兵 |
| part7 | [调度配置](../csrc/plan_optimized.cpp) | 根据路由精度、EP、E、S、BS 加载实测配置。限制 Dispatch 槽数在已批准的 UB 预算内。没有实测参数时保留原策略 |
| part8 | [连续复用](../tests/w4a4/reuse_ep64.py) | 69 轮，独立 MTE 输出作对照，交替输入、BS 和延迟 rank，逐轮检查结果及累计计数 |
| part9 | [同源两行搬运](../csrc/kernels/mega_moe/quantized/stage/mega_moe_dispatch_dma.hpp) | 按实际 EP 计算分片，确认同源、同专家、同 M256 且有两个相邻槽才发二维 DMA。分开保存两行路由及权重，不能跨环尾 |
| part10 | [融合 RMSNorm](../csrc/kernels/mega_moe/quantized/stage/mega_moe_combine_rms.hpp) | 可选 BF16 权重。先将归约结果舍入 BF16，再以 FP32 计算平方和。提前完成与同步后完成的输出共用同一实现 |
| part11 | [MegaMHC](../python/deep_ep_experimental/megamoe/mhc.py) | 提供四路 mHC、Sinkhorn、RMSNorm 和双量化 Torch 实现。调用方也可让已有的融合生产者直接写入缓冲区 |
| part12 | [多 EP 适配和 EP8 记录](flash-ep8-validation.md) | 根据实际 EP 分片。E8M0 四维 NCHW 以字节转 ND。双行 DMA 传输改用字节视图，避免毕昇对低精度标量 pad 的限制。64 个对端专用队列仍保留原保护条件 |

## 原生 A4W4 的接口约定

- 使用 `SymmBuffer(..., mma_type="fp4xfp4", route_weight_before_quant=True)`。普通硬限幅 SwiGLU，每卡等长，BS 为 1 至 1024。每个 token 的有效专家索引互不重复。
- 路由输入为 `x_fp4` 的 uint8 [BS,H/2] 和 `x_fp4_sf` 的 E8M0 [BS,H/32]。共享输入为 `x` 的 E4M3 [BS,H] 和 `x_sf` 的独立 E8M0。两者由同一 BF16 源分别量化。FP4 的 scale 是 FP32 峰值乘 1/7.25 后向上取 2 的幂，E2M1 使用就近偶数舍入，偶数列在低半字节。
- 通过 `transform_weights_for_mega_moe(..., layout="a4w4_nd")` 准备两层权重，共享权重再加 `shared=True`。保持 ND gate/up 分平面，路由和共享的 K 方向存储密度不同。调用 `fp4_fp4_mega_moe` 可同时传入 `rms_weight`、`rms_eps`。A8 调用 `fp8_fp4_mega_moe`，使用原有权重布局。
- 直接生产输入可用 `**buffer.mhc_outputs(bs)`，或在已经获得归一化 BF16 激活后调用 `buffer.quantize_mhc_input(y)`。生产者和消费者必须遵守同一流的依赖关系。

## 配置与未闭环项目

`--combine-transport mte` 保留纯 MTE，`hybrid` 请求专用队列，`auto` 依赖平台和形状。预留队列只证明资源选择。核实实际跨机发送还需检查 Timer 的行数、被选中的 peer 和回退状态。`--early-reduce 1` 要求等长且已预加权。`--rms-eps 1e-6` 开启融合 RMSNorm。

`--flash-profiles` 接受 JSON。每个键采用 `路由精度/EP/E/S/BS`，例如 `a4w4/64/448/1/128`。值可包含 `wave_groups`、`dispatch_slots`、`a4_mte_schedule`、`combine_transport` 和 `early_reduce`。显式命令行参数优先。每个 BS 独立启动，`resources.json` 记录实际计划、Dispatch 占用、工作区和对称窗口。调优比较同精度、同路由、同容量的逐轮最慢卡耗时。缺少对照数据时不建议手工覆盖默认值。

原清单共 18 项。当前已有对应功能代码的 16 项包含同源双行搬运、BF16 哨兵、双缓冲、两层 A4W4 及 BF16 RMSNorm。另有两项保留实现差异。

1. 通信使用 DeepEP 的 SHMEM 专用队列、顺序通知和 quiet，未单独引入 DeepGEMM 私有 Jetty 和 CQ 管理栈。复用同一运行时避免重复管理设备通信资源。
2. MegaMHC 已能生成和复用双精度输入。独立的单核融合 MegaMHC 生产者仍可由 DeepGEMM 提供。Torch 组合生产者的耗时应独立统计。

尚需设备证据的项目包括跨节点通信顺序、迟到 rank、同缓冲区复用、设备时钟校准、RMSNorm 与双量化误差、各档最优参数及相对同精度 DeepGEMM 的性能。不同精度和不同共享配置的时间不能混作同一基线。

## 迁移后回归与 A4W4 调优

Python 和原生扩展的 `api_protocol` 已更新到 10。重新构建并使用配套的 wheel。下列命令在 DeepEP 根目录执行。多机时先完成[环境准备](flash-acceptance.md#环境分组和运行顺序)，每个节点使用相同的参数、不同的 NODE_RANK。先用 `--plan` 确认启动参数，空闲后去掉该选项运行。

### 计数复用和协议

- 等长 A8W4 复用同一个窗口。在 EP16 E448 S0、EP32 E384 S0 和 EP32 E448 S0 上分别延迟 rank 14、25 和 28。第 65 轮从 balanced 切换为 skewed，检查 rank 0 的计数和延迟源的输出。69 轮输出须逐轮匹配独立 MTE 窗口，接收计数和累计值须一致。
- EP64 的 Compact Pair 和 Dense Count 要求全组开启量化前加权。关闭时，优化和兼容内核都使用普通 Rail 或直接发送，H5120 的 FP8 记录为 5280 B。验证时固定 MTE、等长、S1 共享 FP8、不设置 clamp，让 rank 0 使用 `layout="legacy", legacy_batch_size=BS`，其他 rank 使用 `layout="auto"`，覆盖 E384/448、BS256/257/512。每组与全组统一布局的输出、计数对照。原生共享计算和在 Torch 中计算 BF16 共享专家的 rank 也须按相同的全组共享专家数选择输入协议。
- EP64 Hybrid 会话要求全组 MTE 可达。缺 UDMA 映射或可用队列的 peer 使用 MTE。纯 URMA 计算仍需要全组 UDMA。分别验证纯 MTE、混合链路、专用队列可用时的计数、输出和实际传输行数。

```bash
case_script=experiments/megamoe/scripts/flash_case.py
python "$case_script" reuse --ep 16 --experts 448 --mode a8w4 --shared 0 --plan
python "$case_script" reuse --ep 32 --experts 384 --mode a8w4 --shared 0 --plan
python "$case_script" reuse --ep 32 --experts 448 --mode a8w4 --shared 0 --plan
```

### A4W4 调度实验

`a4_mte_schedule` 适用于 EP8/16/32 等长 Flash A4W4，默认 0。可通过 SymmBuffer、批量运行的 JSON profile 或 `--a4-mte-schedule` 指定。多个选项取数值之和，S0 最大为 3，S1 最大为 7。EP64 继续使用原有路径。

| 数值 | 调度 | 验证重点 |
| --- | --- | --- |
| 1 | MTE 按完整 BF16 行回传 | 生产核完成 FIX 后每个 slice 发布一次。核对输出、首笔回传和尾段 |
| 2 | 单独派发首个非空 M256 | 参与核共同搬运首组，其余组保持原 wave 边界。对比 Dispatch 至首个 GMM 的时间 |
| 4 | S1 共享 GMM1 与 AIV1 派发重叠 | 共享 GMM2 等待所有 AIV0 完成激活。覆盖无路由、空专家和延迟源 |

第一轮在 EP8 对照默认调度，先跑精度和 69 轮复用。第二轮在 EP32 E384 S1、BS512 固定 `dispatch_slots=6`，分别对照开关 0、1、2、4、7。另固定开关 0，单独改变 `wave_groups` 为 8、4、2。下例展示单档定位，正式六档复测时移除 `--bs 512`，保持相同的 buffer 容量。调优配置使用独立输出路径。

```bash
case_script=experiments/megamoe/scripts/flash_case.py
python "$case_script" cpu --ep 8 --experts 384 --mode a4w4 --shared 1 --a4-mte-schedule 7 --plan
python "$case_script" reuse --ep 8 --experts 384 --mode a4w4 --shared 1 --a4-mte-schedule 7 --plan
for mask in 0 1 2 4 7; do
  for phase in cpu perf; do
    python "$case_script" "$phase" --ep 32 --experts 384 --mode a4w4 --shared 1 --bs 512 \
      --wave-groups 8 --dispatch-slots 6 --a4-mte-schedule "$mask" --plan
  done
done
```

先检查 `resources.json` 的 `flash_schedule`，再比较关闭 Timer 的每轮最慢 rank P50、P95，保留完整分布和同机基线。开启 `--variant early` 时，单独观察 `early_reduced_rows`、`early_reduce_max_us`、`combine_recycle_max_us`。提前完成的行数按 AIV 求和，耗时取最长 AIV 区间。旧归档没有这些统计，不补零。
