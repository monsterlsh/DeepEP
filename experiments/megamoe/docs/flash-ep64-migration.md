# Flash EP64 迁移说明

基于 DeepEP `main` 的 `b4adf14e`，移入 [Flash 分支的 f27a5cc](https://github.com/baimangmang3/DeepEP/commit/f27a5cc26b6d2822e0c6aae8171ccd901327dbe8)。该提交的父版本为 `03a2a4c`。保留主干的 SHMEM 固定版本、EP4/8/16 后端选择和 CLOS 配置检查。以下按功能对照 [DeepGEMM-Ascend-public 的 2b14c07](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/2b14c074b31b6da808688a21b03128c2db9690c8)，统计包含 DeepEP 原有能力。

## 运行条件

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
| 待迁移 | 3 | 两层路由 GEMM 的原生 A4W4、MegaMHC 双量化输出、融合 RMSNorm。 |
| 待迁移 | 1 | 跨 rank 设备时钟偏移校准。配对计时通过集合通信对齐启动，未将设备时间戳映射到统一时钟。 |

合计已具备 10 项、部分覆盖 2 项、待迁移 6 项。若目标是逐项对齐 DeepGEMM，还需处理 8 项。

## 验证要点

在仓库根目录运行 `python -m pytest experiments/megamoe/tests/test_flash_ep64.py experiments/megamoe/tests/test_performance.py` 可检查主机端的队列选择、软限幅参数、片上内存预算和计时统计。CPU 测试不覆盖设备传输与数值。

实机对照时，两组都固定权重、路由分布、容量、激活限幅及加权顺序。DeepGEMM 在中间量化前乘路由权重，DeepEP 可以在构造 buffer 时指定 `route_weight_before_quant=True` 匹配这一顺序。建议覆盖每卡 256、257、1024、1025 行及部分 peer 无路由的情况，分别比较自动模式和纯 MTE 的输出、收到的专家计数与各轮最慢 rank 耗时。
