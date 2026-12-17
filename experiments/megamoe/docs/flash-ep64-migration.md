# Flash EP64 迁移说明

基于 DeepEP `main` 的 `b4adf14e`，移入 [Flash 分支的 f27a5cc](https://github.com/baimangmang3/DeepEP/commit/f27a5cc26b6d2822e0c6aae8171ccd901327dbe8)。该提交的父版本为 `03a2a4c`。保留主干的 SHMEM 固定版本、EP4/8/16 后端选择和 CLOS 配置检查。以下按功能对照 [DeepGEMM-Ascend-public 的 2b14c07](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/2b14c074b31b6da808688a21b03128c2db9690c8)，统计包含 DeepEP 原有能力。

## 当前 A8W4 运行条件

- 选择 EP64、H=5120、I=2304、Top-6、384 或 448 个路由专家和 1 个共享专家。使用 A8W4 路由、A8W8 共享、普通 SwiGLU 和优化版权重布局。各 rank 等长，关闭变长输入和计算重放。
- 保持 `DEEPEP_MEGAMOE_BACKEND` 未设置或为 `auto`，`DEEPEP_MEGAMOE_RESOURCE_MODE` 未设置或为 `dedicated`。在支持 UDMA 的板卡上，[SymmBuffer](../python/deep_ep_experimental/megamoe/api.py) 按模型形状申请专用队列。运行时要求各 peer 支持 MTE 和 UDMA，建链失败可能在初始化时报错。纯 MTE 对照可在创建 buffer 前设置 `DEEPEP_MEGAMOE_BACKEND=mte`。
- [设备侧判断](../csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w4.hpp)还要求编译启用 UDMA、32 个 AIC、64 个 AIV、有效的拓扑和队列资源，以及每卡实际行数在 1～1024。容量可以更大。`last_launched_backend=mte_optimized` 仅表示计算计划，不能据此判断实际回传方式。

## 18 项能力对照

| 状态 | 项数 | 能力与实现 |
| --- | ---: | --- |
| 已具备 | 3 | Dispatch 流水化、路由元数据压缩、首批数据就绪后提前启动 GMM1。每卡行数 ≤256 时按 Wave 划分短任务，257～1024 时提前放行首个 M 块。 |
| 已具备 | 4 | 路由与共享专家计算重叠、跨 GMM 延续分核位置、共享专家直接复用预量化 FP8 输入、特定布局的共享 FP8 权重由 AIC 直接搬入 L1。 |
| 已具备 | 3 | Combine 按 peer 批量提交、可选量化前路由加权、Timer 开销配对采集。加权选项是原有能力，默认关闭。 |
| 部分覆盖 | 1 | EP64 通过 SHMEM UDMA 回传非自身 peer 的结果。DeepGEMM 低延迟模式使用 Jetty 与显式完成队列轮询，多机时同机 peer 走 MTE。 |
| 部分覆盖 | 1 | 小批量可在计数中内联两个路由索引，激活仍逐行搬运。DeepGEMM 可将同源两行激活与 scale 合并为二维 DMA。 |
| 待迁移 | 2 | BF16 哨兵按 token 归约、跨轮次 Combine 双缓冲。当前内核使用有序 epoch 通知和本卡同步后归并，再回收发送队列。 |
| 待迁移 | 1 | 两层路由 GEMM 的原生 A4W4。已补齐 Dispatch 行宽与 UB 预算的基础测试，端到端实现纳入下方各阶段。 |
| 待迁移 | 2 | MegaMHC 双量化输出、融合 RMSNorm。A4W4 验收可先用预量化输入，独立验证这两项融合能力。 |
| 部分覆盖 | 1 | [跨 rank 设备时钟校准](../python/deep_ep_experimental/megamoe/clock_align.py)已接入 MTE 性能测试、配对计时和独立流水。用 `--clock-align 1` 启用。主机模拟已通过，Ascend 950 编译和跨卡实测待完成。 |

合计已具备 10 项、部分覆盖 3 项、待迁移 5 项。若目标是逐项对齐 DeepGEMM，还需处理 8 项。此处按端到端能力计数，已具备的 10 项仅描述当前 A8W4 路径。

## A8W4 与原生 A4W4 分阶段路线

两种精度从 part1 起共用路由和回传设计。A4W4 的验收要求路由 GMM1、GMM2 都使用原生 FP4 激活和权重。共享专家两层始终使用 A8W8，输出为 BF16。已有的 [混合精度模板](../csrc/kernels/mega_moe/mega_moe_arch35.hpp) 会将 GMM2 输入升到 FP8，不能计入原生 A4W4。

| 阶段 | A8W4 与共用工作 | A4W4 本阶段交付 | 验收条件 |
| --- | --- | --- | --- |
| part1 已迁入的流水 | 保留 compact route、首波放行、Wave 分核和 BF16 回传。按实际激活打包密度核算 Dispatch 记录 | **已补充** FP4 记录布局和 UB 静态测试。尚未开放 A4 运行入口 | 两种记录步长可区分，现有 FP8 布局不变，BF16 回传区完整 |
| part2 接口和基线 | 对齐限幅、量化前加权、时钟、Timer 与 Golden。记录两层 GMM 和共享专家实际使用的精度 | 两边各建 A4 用例。DeepEP 增加显式路由精度，贯通 Python、C++、tiling、权重、缓存和 Timer。准备独立 FP4 与 FP8 输入及各自的 scale | 生成两份 DeepGEMM 基线。DeepEP 未支持的模式明确报错，拒绝跨 rank 混用、错误布局和隐式降级 |
| part3 Dispatch | 保留计数、前缀、TopK 索引、就绪信号。独立调整首波和预取 | 路由激活按 H/2 字节搬运，接通 FP4 打包、对称窗口、UB 与工作区。共享输入独立保留 FP8 | 逐行核对目标专家、顺序、原始字节、scale 和路由权重。覆盖空 peer 及首尾残块 |
| part4 两层 GMM | 保留 A8W4 权重展开和共享 A8W8 流水，分别调分块和调度 | 依次接通原生 FP4 GMM1、SwiGLU 后 MXFP4 量化、原生 FP4 GMM2。先用现有回传跑通融合调用 | 核对两层实际执行类型、中间量化结果、最终 BF16 输出及专家计数。建立 DeepEP 首份完整 A4W4 基线 |
| part5 通信 | 先以纯 MTE 为对照，再试同机 MTE、跨机 UDMA 及批量提交 | 检查 A4 快路径申请专用队列、设备分派与实际回传，独立测提交时机 | 两种精度各自比较 MTE 和 UDMA 的输出、回传行数、等待及最慢 rank 耗时 |
| part6 归约 | 依次引入跨轮双缓冲、BF16 哨兵就绪检查、按 token 提前归约 | 复用 BF16 协议，独立检查 A4 路由和共享结果到达顺序 | 每条有效贡献只累加一次，保留队列回收与跨轮保护。连续变化输入、交替 BS、慢 peer 无旧数据或死锁 |
| part7 分档调优 | 两种精度分别选择 Wave、预取、回传和归约策略 | 用 A4 自身的瓶颈确定阈值，单独记录 A4 的显存和 UB 占用 | 两种路由精度 × 六档 BS 共 12 组独立验收，保留 A8W4 回归和不支持形状的显式处理 |

part2～4 是原生 A4W4 的功能依赖。A8W4 的调优可同步推进。A4W4 跑通后，再按两种精度各自的慢卡流水决定 part5～7 的实验顺序。首次接通只计功能完成，后续性能收益相对同精度的上一版本计算。

### part1 的边界

- [Dispatch 记录](../csrc/kernels/mega_moe/quantized/common/mega_moe_dispatch_record.hpp)和 [UB 布局](../csrc/kernels/mega_moe/quantized/common/mega_moe_aiv1_ub_layout.hpp)统一按每字节 1 或 2 个激活元素计算。H=5120 时，FP8 与 FP4 的激活分别占 5120、2560 字节。两者每行均有 160 字节 E8M0 scale，预留 32 字节路由权重，记录步长分别为 **5312 和 2752 字节**。Combine 每行仍为 **10240 字节**。只缩短路由数据的物理步长，逻辑 H 保持不变。
- [Host 计划](../csrc/plan_optimized.cpp)当前只分派 FP8 激活。后续应将同一精度选择传给 buffer 预算、发射校验和内核模板。现有 `PackFp8LocalTokens` 按 H 字节搬运，不能直接处理 FP4。不能从 W4 权重类型推断激活精度。
- [优化内核](../csrc/kernels/mega_moe/quantized/mega_moe_arch35.hpp)现有的共享输入复用、GMM1/GMM2 与中间量化仍依赖 FP8。新增 A4 专用实例时，保留现有 A8 限制和测试。队列、Wave 和 Timer 的共用条件也要逐项检查。

### A4W4 的数值和性能验收

1. **输入与权重。** 同一份原始输入生成 routed MXFP4 与 shared MXFP8，独立保存 scale。DeepGEMM 的根 buffer 和视图选用 `input_dtype=torch.int8`，另填 `x_A4_sf` 并显式传入 `y_fp4`。两种模式从相同原始 W4 分别转换权重。原生 A4 路径的 NZ 分组和 scale 处理不同，禁止复用 A8W4 展开权重时的指数补偿。
2. **中间结果。** H=5120、I=2304 时两层 routed GMM 输入的 FP4 有效行宽分别为 2560、1152 字节。对齐硬限幅 10 和 SwiGLU 后、量化前乘一次路由权重。按 [DeepGEMM 的 SIMD 实现](https://github.com/baimangmang3/DeepGEMM-Ascend-public/blob/2b14c074b31b6da808688a21b03128c2db9690c8/deep_gemm/include/deep_gemm/simd/mega_moe.hpp)核对每 32 通道的 FP32 峰值乘 `1/7.25` 后向上取 2 的幂、E2M1 舍入与半字节顺序。共享分支独立使用 FP8 且不乘路由权重。单独验证零块、中点、非均匀 scale，双 AIV 模式还要检查后半块为空时的就绪信号。
3. **正确性。** 分别验证路由、共享及相加结果。每种精度有独立的 Golden 和误差标准，报告逐 token 误差、非有限值、专家计数与累计值。覆盖每专家 127/128/129、255/256/257 行，另测每卡 1024/1025 行的路径选择。仅限支持的路径参与性能验收。
4. **性能。** 固定 EP64、H5120/I2304、E384 或 E448、Top-6、共享专家 1、balanced、LL、每卡 BS 32/64/128/256/512/1024。在包含本次改动的 DeepGEMM 版本上运行 `bash scripts/launch_megamoe_ep64.sh --routed-mode a4w4 --num-experts 384 --timer 0`，再用 `--timer 1` 采集流水。原始 `2b14c07` 的启动脚本只覆盖 A8W4。A4W4 需逐卡核对 `rankNNNN_a4w4.json`。关闭打点后预热 10 轮、采样 30 轮，每轮先取 64 个 rank 最大耗时，再算 P50/P95。每档只对照同精度的 DeepGEMM。建议目标为 P50 ≤ 1.03 倍、P95 ≤ 1.05 倍，先用同版本重复测试确认噪声。缺少原生 A4 样本时标记为待测。

## 验证要点

在仓库根目录运行 `python -m pytest experiments/megamoe/tests/test_flash_ep64.py experiments/megamoe/tests/test_performance.py` 可检查主机端的队列选择、软限幅参数、片上内存预算和计时统计。CPU 测试不覆盖设备传输与数值。

实机对照时，两组都固定权重、路由分布、容量、激活限幅及加权顺序。DeepGEMM 在中间量化前乘路由权重，DeepEP 可以在构造 buffer 时指定 `route_weight_before_quant=True` 匹配这一顺序。建议覆盖每卡 256、257、1024、1025 行及部分 peer 无路由的情况，分别比较自动模式和纯 MTE 的输出、收到的专家计数与各轮最慢 rank 耗时。
