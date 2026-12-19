# EP64 Hybrid 第一轮组合实验

基线为 DeepEP `6d17bfe4` 的 [Part20](ep64-hybrid-part20.md)。0006 的 A8W4 E384 数据中，BS256 的首段比 DeepGEMM LL 多约 32.6 μs，BS1024 的计算窗口已经相近，尾段仍多约 26.0 μs。这些差值用于选优化方向。E448 和 A4W4 需要各自实测。

## 同一个 wheel 的三个对照

| 组 | early_reduce | hybrid_schedule | 用途 |
|---|---|---|---|
| base | false | 0 | 保持原默认值 |
| p20 | true | 3 | 仅开启 Part20 |
| full | true | 16383 | 按当前调用的精度、专家数和 BS 选择适用项 |

沿用 EP64、每节点 8 卡、专用 Hybrid 队列、H5120、I2304、TopK6、S1、A8W8 共享、固定长度和均匀路由。单个会话允许切换 BS。原生计划在 `flash_schedule` 中同时记录请求值 `hybrid_schedule` 与按 BS 选择的 `hybrid_effective`。后者只表示已选择策略，无法代替设备端的分支命中次数。例如计数齐全时无需补读，提前归并后剩余不足三行时仍用双槽。

| 位值 | 名称 | 选择范围和行为 |
|---:|---|---|
| 1 | LEADING | Part20B，小 BS 首组发布 |
| 2 | PROGRESS | Part20C，大 BS 独立推进 |
| 4 | WINDOW | Part21A，A8W4 BS1024 双 bank。通过每个 AIV 的完成位图跨过一个空洞，连续两次未命中结束扫描。仅在尚余至多 4 个 token 时补扫一次。RMS 路径保留原实现。 |
| 8 | TRIPLE | Part21A，A8W4 BS1024。S1、单批、同一共享结果分组、剩余至少 3 行，且已有 UB 可容纳 3 × 70 KiB 时，最终归并用三槽预取。 |
| 16 | SPLIT | Part21B，A8W4 BS1024。前 4 或 5 个专家按至多 512 行推进 GMM2，最后两个按至多 256 行推进。计算、FIX 完成与回传共用边界。 |
| 32 / 64 | PREFETCH_G1 / PREFETCH_G2 | Part21C，A8W4 BS > 256。将各自的权重 scale 读取与输入就绪等待重叠，两项可独立关闭。 |
| 128 | INTERLEAVE | Part22A，A8W4 BS ≤ 256。隐含 LEADING，首两组分别发布，随后回到激活和 FIX 调度，余组按波合并。 |
| 256 | PREFIX | Part22B，A8W4 BS ≤ 256。单一来源迟到时下一次仅读取对应的 32 B，多个来源迟到时仍批量读表。保留完整 epoch 校验和全表发布。 |
| 512 | SHARED_SCAN | Part22C，A8W4 E448 BS1024。共享激活就绪检查从已确认位置继续。 |
| 1024 | SEVEN_SPLIT | Part22C，A8W4 E448 BS512。保留反向分核，438 或 439 行按 256 行加尾块回传。 |
| 2048 | SKIP_EMPTY | Part23A，A4W4 BS32。先判断两个对端区间，在首个有行的区间前等就绪。 |
| 4096 | QUIET_OVERLAP | Part23B，A4W4 BS > 256 双 bank。先处理就绪 token，由原队列所有者完成 Quiet，再经过全 AIV 栅栏和跨卡握手。 |
| 8192 | PREWEIGHTED | Part23C，两种精度 BS > 256。路由已在量化前加权，归并跳过全 1 权重的填充、广播和乘法，保留 FP32 顺序累加与最后一次 BF16 舍入。 |

## 统一性能 Review

- 首个 GMM1 仍须等待本地计数表发布。把首次同步派发放到发布之前会阻塞计算核，因此只减少迟到来源的重复读取。单源重试读取量由 2048 B 减到 32 B，向量校验仍覆盖完整快照。
- 每个 M 组对应 18 个 GMM1 N 任务。首两组能覆盖 32 个计算核，后续继续拆小会增加等待、原子发布和 MTE 排空。现有 GMM 波次与 FIX 分核不变。
- 每个 AIV 最多处理 16 个 token。共享行已到、所有路由行未齐时，无界扫描要先读 64 × 16 × 70 KiB。两次连续未命中即停后上界为 8.75 MiB，仍比连续前缀策略多 4.375 MiB。上述是逻辑读取量，缓存命中与实际耗时待测。
- 大 BS 归并复用了通用的全 1 权重计算。启用 PREWEIGHTED 后，每 128 列可以省掉 6 次权重广播、12 次 FP32 乘法和 10 次异或。对照时保持其他开关不变，单独移除该项。

## 统一实验

在安装新 wheel 后运行以下命令生成配置。生成阶段不分配 NPU。第二行演示单独关闭 GMM2 预取，`--disable` 可重复使用，`--no-early` 关闭双 bank 和依赖它的策略。仅 full 组受这些参数影响。关闭 LEADING 时同时关闭依赖它的 INTERLEAVE。

```bash
python -m deep_ep_experimental.megamoe.hybrid_cases --output-dir cases
python -m deep_ep_experimental.megamoe.hybrid_cases --output-dir no-g2 --disable PREFETCH_G2
```

`manifest.json` 按 A8W4 优先、BS 从大到小排列。每种精度 × E384/E448 × BS32/64/128/256/512/1024 × 三组，共 72 份输入。A4W4 BS64、128、256 的 full 与 p20 策略相同，`same_as` 标明这六份噪声对照。已有 0007 的校验绑定旧 wheel，请独立使用本轮配置。

在 8 台主机上为同一个 case 启动以下命令。每台设置独立的 NODE_RANK，范围为 0 到 7，统一 MASTER_ADDR、MASTER_PORT、共享输出目录和 case 名称。所有节点需使用同一份新 wheel，且已按专用队列方式配置环境。每次使用全新的输出目录。

```bash
export DEEPEP_MEGAMOE_BACKEND=auto DEEPEP_MEGAMOE_RESOURCE_MODE=dedicated
CASE=a8w4-e384-bs1024-full
mapfile -t ARGS < <(python -c 'import json,sys
r = next(x for x in json.load(open("cases/manifest.json")) if x["case"] == sys.argv[1])
print(*r["args"], sep="\n")' "$CASE")
python -m torch.distributed.run --nnodes 8 --nproc-per-node 8 --max-restarts 0 \
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  --module deep_ep_experimental.megamoe.benchmark --config "cases/$CASE.json" \
  --output-dir "$RUN_ROOT/$CASE/perf" "${ARGS[@]}"
```

只对 A8W4 BS1024 的两种专家数和三个组采 64 卡流水，预热 10 次，配对测量 Timer 关、开各 60 个样本。其余 66 组只测 Timer 关的 60 个样本。比较时逐次取 64 卡最大内核耗时，再算 P50、P95。流水只用于解释变化。先检查同包 base、p20、full，再比较 0006 同规格 A8W4 E384 的 DeepGEMM LL。保留有效调度、版本、慢卡、轮次和输出路径，未实测前不将候选项设为默认。
