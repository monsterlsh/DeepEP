# EP64 Hybrid 实验

对照组固定 DeepEP `bbdd8fdd`，DeepGEMM LL `2b14c07` 参照 0006。实验使用 8 机 × 8 卡、H5120、I2304、K6、E384/448、S1，定长 balanced，A8W4 或 A4W4 路由和 A8W8 共享。所有调度实验显式启用，默认路径不变。

## 工作区影响

开发起点处主工作树的 Part16 为未提交的 EP8 A8 HT 候选。独立工作树从同一提交构建，避免混入并行实验。

| 范围 | 检查与处理 |
|---|---|
| 路径选择 | Part16 要求 EP8、每卡 48 个专家、BS1024 和非 Hybrid 的 MTE。EP64 每卡 6 或 7 个专家。保留 A8W4 Wave 和 A4W4 的独立 FP4 路径。 |
| API 和绑定 | Part16 改动 api.py、benchmark.py、bindings.cpp、ht_binding.hpp。合并时需保留 HT 准入与 Hybrid 配置检查，避免覆盖任一路径。 |
| 存储 | Part16 仅给 HT 增加对齐和容量。Hybrid 的对称窗口由原 Flash 布局和可选第二个 BF16 bank 决定，GMM 工作区不与 HT 复用。 |
| 通信 | 保留每机 8 rank 的映射、专用队列、跨机 UDMA 和同机 MTE。队列提交、通知、消费和最终排空保持原顺序。 |
| 权重 | 不引入 HT 权重打包。A4W4 的 FP4 路由输入与共享 FP8 输入分开。 |
| 编译 | Part16 会新增独立的设备编译单元并重链接。两者可逻辑共存，二进制布局和性能需合并后复测。 |
| 其他规模 | 不更改 EP8 HT 及 EP16/32 的默认调度。原工作树和 ep64-work 目录未纳入实验。 |

## A　提前归并

在 benchmark JSON 或 `flash_profiles` 单档条目中设 `combine_transport="hybrid"`，独立切换 `early_reduce`。先比较 BS512、1024。使用原生的已就绪前缀归并及双缓冲，计时前检查实际计划、专用队列、路由位宽、bank 数和跨度。每个 bank 为容量 × 6 × 5120 × 2 字节，容量 1024 时额外占 60 MiB/卡。变 BS 仍使用会话容量寻址。

每个 AIV 在输出握手前仅处理共享结果和全部路由行均就绪的连续前缀。首个未就绪 token 及后缀留到握手后，之后回写哨兵。输入和输出各推进一次 epoch，下一次调用使用另一 bank。不要在 BS 切换时重新初始化，也不要把 UDMA 提交当成完成。

按 rank 记录提前归并行数、归并时间、最终等待、Unpermute 和回收开销。没有提前完成的行时仍记录真实的 0。以关 Timer 的每轮最慢卡 P50/P95 判断收益，不能用软件区间相加推算。

## B　首块派发

`hybrid_schedule` 的位 0 选择 BS ≤ 256 的首个非空 M 分组，最多 256 行。保留 Wave 计算预算、分核和完成计数，先完成该分组的 MTE3 与 ready 发布，再发剩余部分。A8W4 沿用共享 GMM1 与路由的现有分工。A4W4 在输入握手后复用共享 GMM1 并行协议，AIV0 独立发布共享激活完成标志，在共享 GMM2 前逐核确认。容量规划时预留对应的可清零标志。

该选项要求显式 Hybrid、S1、每机 8 卡、固定长度、量化前路由加权。使用 `resources.json` 中的 `hybrid_leading` 核对本次实际 BS 选择。与 `early_reduce` 独立。
