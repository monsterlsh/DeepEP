# MegaMoE 非 EP64 分组与 EP8 验收记录

2026-12-17 至 2026-12-18 · 单机 8 卡 · Flash 路由专家 A8W4 / A4W4，配 A8W8 共享专家或关闭共享专家。

## 撤销的限制

| 位置 | 原有条件 | 修改后 |
| --- | --- | --- |
| `scripts/batch_launch.py` | 启动器只接受 EP32、64、128，A4W4 还要求 EP64 | 支持每台 8 个进程的 1 至 16 台机器，检查全局专家数能否被 EP 整除 |
| `python/deep_ep_experimental/megamoe/backend.py`、`api.py` | A4W4 要求 64 个 rank，调优参数只接受 8、16、32、64 | 按 MTE 通用分组范围与模型规格检查。保留每卡 1 至 128 个路由专家及等长输入等约束 |
| `csrc/plan_quantized.cpp`、`plan_optimized.hpp`、`plan_optimized.cpp` | A4W4 要求每卡 6 或 7 个专家，调优和双缓冲初始化另有 EP 白名单 | 统一调用 `IsFlashExpertPartition`，按实际 EP × 每卡专家数校验 E384 或 E448。EP8 每卡分别为 48 和 56 个 |
| `csrc/kernels/mega_moe/quantized/stage/mega_moe_dispatch_dma.hpp` | 双行 DMA 以 64 作为来源表列数，固定每卡 6 或 7 个专家 | 按全局专家数选择候选路径。用实际 EP 计算来源槽、专家编号和前缀偏移。保留同源、连续目标行、合法跨度和不跨 M-group 等必要条件 |
| `tests/w4a4`、`tests/test_flash_profiles.py` | 固定 8 台主机、64 个 rank、末尾 rank 63、每卡 6 或 7 个计数 | 参数化主机、rank、分片、计数与计时统计。验收检查实际 EP、两层 GEMM 精度、共享模式和完整 BS 列表 |
| `tests/w4a4/reuse_ep64.py` | 固定 64 个进程，延迟 rank 48 或 56 | 根据进程组分配权重、统计接收计数并选择延迟 rank。EP8 延迟 rank 7，EP64 保留 48 或 56 |

实卡还发现，连续的四维 E8M0 scale 上传后可能标为 NCHW。A4W4 在权重准备阶段按原始字节转成 ND，再恢复 E8M0 视图。保留非连续、错误格式和形状不符的拒绝检查。

在 CANN 9.2.0 上，双行读取的 `DataCopyPad` 会实例化编译器不支持的 FP4/FP8 标量填充值。记录包含量化数据、scale 和路由权重，读取时使用 `uint8_t` 字节视图，写回时仍按原布局拆分。`tests/flash_dispatch_dma_test.cpp` 覆盖 EP8、16、32、64 的 1 至 6 个槽位以及单行回退、配对和跨组边界。

## 保留的功能边界

- A4W4 沿用固定 BS 1 至 1024、H5120、I2304、Top-6、E384/448、S0/1 和量化前应用路由权重。每个 rank 的 BS 必须相同。E448 不能等分到 EP128。
- 直接调用和读取 torchrun 报告时，EP 范围沿用 MTE 的 2 至 128，并检查每卡专家数。`batch_launch.py` 的进程分配和主机内 rank 映射按每台 8 卡实现，只有该启动方式要求整机。
- 单机 EP8 使用优化 MTE。显式 `hybrid` 的跨机队列协议使用 32 个发送任务、每任务两个 peer 和 64 列前缀表。直接取消该保护会产生越界访问。Flash 的专用密集计数、成对路由与握手仍由各自的协议条件选择。
- 计数代际每 64 次调用回绕，与 EP 无关。复用回归仍跑 69 轮，包含 BS 1、256 和 257，并在第 64、66 轮按从零开始的序号延迟一个源 rank。

## 交付版本实卡结果

基线为 `e348b165c2117c6f5cad27c7fefd31ed85a3e30e` 加本次代码及测试改动。用新编译的独立 wheel 运行，Python 文件与送编源码一致。

| 路由精度 | 共享专家 | 精度通过 | 各 rank 最大相对 RMSE | 69 轮复用通过 |
| --- | --- | ---: | ---: | ---: |
| A8W4 | A8W8 × 1 | 12/12 | 0.05936% | 2/2 |
| A8W4 | 关闭 | 12/12 | 0.03870% | 2/2 |
| A4W4 | A8W8 × 1 | 12/12 | 0.05930% | 2/2 |
| A4W4 | 关闭 | 12/12 | 0.06803% | 2/2 |

每种组合使用 E384 和 E448 两套仓内 JSON，均运行 BS 32、64、128、256、512、1024。全量检查 129,024 个 token，共 660,602,880 个输出元素。超过混合误差阈值的元素数为 0，384 份 rank 报告的单次与累加专家计数均匹配。每组复用测试在第 64 和 66 轮延迟 rank 7 达 50 ms，8 组共 552 次连续调用逐轮匹配独立运行结果。

两个版本使用 8 张 Ascend 950DT、CANN 9.2.0、PyTorch 2.10.0、torch_npu 2.10.0.post7、优化 MTE、balanced 路由和 seed 1234。每次启动前检查 8 张卡空闲。交付版本的 wheel SHA-256 为 `81025152eb102bbef3456f9211f06d2e580f721c9c8c5120f8da89c58b007e37`。

### 计时结果

仓内 `test_ep64.py::test_flash_ep64` 在 EP8 读取完整归档，精度和计时各通过 48 项，共 96 项，无跳过。下表为 timer 关闭时的 P50，单位为微秒。每档预热 10 轮，在关、开、开、关四个区间分别采 30 轮。两种模式各有 60 个有效样本，逐轮取 8 个 rank 的最大值。

| 路由 | E | 共享 | BS 32 | 64 | 128 | 256 | 512 | 1024 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4W4 | 384 | 关闭 | 391.7 | 403.7 | 414.4 | 434.4 | 505.9 | 743.6 |
| A4W4 | 384 | A8W8 | 425.7 | 444.7 | 470.1 | 493.0 | 594.1 | 867.7 |
| A4W4 | 448 | 关闭 | 445.6 | 458.2 | 471.1 | 493.4 | 551.5 | 772.5 |
| A4W4 | 448 | A8W8 | 479.3 | 498.6 | 526.2 | 550.8 | 642.0 | 910.3 |
| A8W4 | 384 | 关闭 | 373.2 | 381.3 | 391.1 | 440.2 | 592.4 | 804.6 |
| A8W4 | 384 | A8W8 | 389.5 | 402.0 | 422.2 | 494.8 | 651.9 | 859.6 |
| A8W4 | 448 | 关闭 | 423.5 | 431.5 | 442.8 | 465.4 | 650.2 | 870.7 |
| A8W4 | 448 | A8W8 | 440.7 | 453.0 | 474.8 | 520.3 | 720.2 | 945.6 |

计时验收检查样本数量、有效性和多卡分位数计算。此次没有跑 DeepGEMM 对照组，无法据此判断性能是否持平。单机 EP8 也没有覆盖跨机 Hybrid Combine。

主机侧另跑 193 项通过。该阶段跳过了 96 项依赖实卡归档的检查和 1 项独立 MegaMHC 单卡用例。前 96 项已在实卡报告生成后全部执行。C++ 分片条件另通过 29,738 个输入检查。

## 首轮实卡结果

首轮以 `6a9d2127` 加分组修改编译，运行时加载相同的 Python scale 转换修复，连续调用使用 `e79c7216` 的测试加动态 EP 修改。

首轮精度 48/48，计时 48/48，累计检查 129,024 个 token。A4W4 的 GMM1、GMM2 均走 `fp4_fp4_mega_moe`。所有配置的单次和累加接收计数都一致，最大相对 RMSE 为 0.06803%。首次运行 E448、A4W4、S1 时 rank 7 停在设备初始化。该次未产出算子结果，重试通过后才计入。8 组复用回归各 69 轮，全部逐轮匹配独立 MTE 输出及计数。

## 复现

使用启用 `DEEPEP_BUILD_MEGAMOE=ON` 和 `DEEPEP_MEGAMOE_TIMER=ON` 的安装包。以下命令从仓库根目录运行。每次选择独立的空输出目录和未占用的 SHMEM 端口。

```bash
export DEEPEP_MEGAMOE_TEST_EP=8 DEEPEP_MEGAMOE_BACKEND=mte
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:26733
suite=experiments/megamoe/tests/w4a4
cfg=$suite/flash_ep64_e384.json
args=(--config "$cfg" --input fp8 --routing balanced --golden-dir "$PWD/golden" --check-tokens 0)
python -m deep_ep_experimental.megamoe.golden "${args[@]}" --ep-size 8 --ranks 0-7 --workers 16
runner=(torchrun --standalone --nproc-per-node=8 -m deep_ep_experimental.megamoe.benchmark)
"${runner[@]}" "${args[@]}" --mode accuracy --output-dir "$PWD/acc"
"${runner[@]}" "${args[@]}" --mode perf --measure-timer --timer --timer-ranks 0-7 --output-dir "$PWD/perf"
export DEEPEP_W4A4_E384_ACCURACY="$PWD/acc" DEEPEP_W4A4_E384_PERF="$PWD/perf"
python -m pytest -q "$suite/test_ep64.py::test_flash_ep64"
torchrun --standalone --nproc-per-node=8 "$suite/reuse_ep64.py" --matrix --combine-transport mte
```

上例为 E384、A4W4、S1。E448 改用 `e448`，S0 使用 `_s0.json` 后缀。A8W4 在生成参考值和启动 benchmark 时都传入 `--numerics deepgemm-a8w4`。四种归档前缀分别为 `DEEPEP_W4A4`、`DEEPEP_W4A4_S0`、`DEEPEP_W4A8`、`DEEPEP_W4A8_S0`，后接 `_E384` 或 `_E448` 和 `_ACCURACY` 或 `_PERF`。设置全部 16 个目录后，验收应有 96 项且无跳过。单独运行示例只验收对应的 12 项。

每档 BS 在 8 个 rank 检查全部 token、有限值、单次和累加专家计数，以及仓内混合误差和相对 RMSE 门限。计时先取每轮 8 个 rank 的最大耗时，再分别计算 timer 关闭和开启时各 60 个样本的分位数。EP8 结果仅覆盖单机通信。
