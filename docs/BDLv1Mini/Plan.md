# BDLv1-mini 计划与发射顺序

## 从 ARef 检查到设备程序

BDL 有两种计划格式。v1 在当前输出块写回确认后开始下一块。v2 单独控制块内流水、块间流水和输出遍历顺序。这里的版本只描述 BDL 程序，两条路径都使用 Kernel Contract v1。

| 编译入口 | 计划格式 | 调度来源 |
| --- | --- | --- |
| `--convert-contract-to-aref='pipeline=both order=nm' --bdl-map` | v2 | 从[严格顺序抽象机器](ARefMachine.md)模拟的多流时间线提取发射偏好，再按目标资源分配。推荐用此路径比较四种策略 |
| `--bdl-plan='pipeline=inter order=mn'` | v2 | 手工指定物理策略和遍历顺序，用于单独测试后端 |
| `--bdl-plan`，省略 `pipeline` | v1 | 遵循通道槽深或显式同步选项，保留单块发射顺序和序列化格式 |

参见[跨 Tile 流水](Wavefront.md)中的三块 GEMM + ReLU 示例，可以观察下一块预取、当前块计算、上一块后处理与写回。下面的 v1 命令在仓库根目录运行，输入只有一个输出块，已经按 K 每 256 个元素分块。

```bash
out=build/bdl-plan
mkdir -p "$out"
build/bin/buddy-opt examples/BDLv1Mini/gemm/panels.mlir \
  --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
  --convert-contract-to-aref --aref-verify -o "$out/kernel.aref.mlir"
build/bin/buddy-opt "$out/kernel.aref.mlir" \
  --bdl-plan='mode=double-buffer tile-m=32 tile-n=32 tile-k=256 depth=2 groups=2 banks=split' \
  --bdl-plan-verify --bdl-print-plan -o "$out/kernel.planned.mlir" 2>"$out/plan.json"
build/bin/buddy-opt "$out/kernel.planned.mlir" \
  --bdl-emit --bdl-verify -o "$out/kernel.bdl.mlir"
build/bin/buddy-opt "$out/kernel.bdl.mlir" \
  --bdl-verify --bdl-print-plan -o /dev/null 2>"$out/emitted.json"
diff "$out/plan.json" "$out/emitted.json"
build/bin/buddy-translate "$out/kernel.bdl.mlir" --bdl-to-c -o "$out/kernel.c"
```

两种入口都校验 ARef 多流协议，通过时间无关模拟从 `aref.program` 重建单个 GEMM 的形状、B 布局、初值、原地语义和 ReLU。它们检查完整的任务依赖，若遇到 `#aref.async_op<none>` 立即发布、流内私有暂存区或模板无法保留的非 GEMM 同步通道依赖，就会报告诊断。通用图仍可在 ARef 层验证、仿真和降级。`--bdl-map` 还要求输入带有调度策略元数据的 `aref.program`。

计划以模块属性 `bdl.plan` 保存，保留源函数。v2 另用 `bdl.mapped_from` 记录完整 `aref.program`（含内嵌机器与各流指令）和 `bdl.plan` 的 SHA-256 联合摘要。`--bdl-plan-verify` 和 `--bdl-emit` 都检查指令流，核对源函数的计算语义，并拒绝摘要缺失或不匹配的 v2 计划。修改源程序、机器配置或计划后应重新规划。

`--bdl-emit` 把函数和计划替换为单个 `bdl.program`，移除 `contract.*` 和 `bdl.mapped_from`。循环和 Tile 边界决定各段在哪些坐标执行，其余操作对应设备发射。C 翻译前会再次验证设备程序。最终程序中的地址、寄存器、Event 和循环边界直接决定 HAL 调用。

`--bdl-print-plan` 将 JSON 输出到标准错误流，适用于带计划的 ARef 和发射后的 BDL。命令失败时该流包含 MLIR 诊断。先检查命令返回码再读 JSON。完整的数值验证、离线镜像及运行流程见 [设备说明](Device.md)。

## 输出块、寄存器和地址

v1 按列块 N 外层、行块 M 内层遍历。v2 的四种策略均可选择 `order=nm` 或 `order=mn`，第一个字母代表外层。每个输出块的 K 始终保持递增顺序。目标可将 [ARef 逻辑面板](ARef.md) 重新切分为硬件面板。默认运行时将数据打包、补零并放在互不重叠的对齐缓冲区中，先快照输入，最后解包有效输出。独立单面板排程可选择[行主序 C/D 直传](Device.md)，仍为回退保留工作区。A/B 的 DMA 均读取 K 连续的块。零初值也从打包的全零 C 块读取。M 或 N 为零时不发射设备操作。K 为零时仍执行初始化、可选 ReLU 和写回。

| 规划选项 | 选择规则 |
| --- | --- |
| `tile-m`, `tile-n` | 从 16、32、64 中向下取值，正数请求至少取 16，默认各 32 |
| `tile-k` | 从 32、64、128、256 中向下取值，正数请求至少取 32，默认 256 |
| `groups` | 1 组顺序装入，2 组交替装入下一 K 微步，默认 2 |
| `depth` | 显式请求 1 槽时选择串行，2 槽可双缓冲。串行模式固定 1 槽 |
| `banks` | 默认 `split`，两槽分属 Bank 1 和 2。`compact` 将两槽连续放在 Bank 1。三槽可选 [`colored`](WideGemm.md) 分别轮换 A、B、C |
| `resident` | `nm` 常驻 B，`mn` 常驻 A。显式 `true` 或 `false` 可覆盖自动选择。仅当常驻输入的所有面板能放入输入槽时启用 |

**v1 的默认选择。** 未显式指定 `mode` 和 `depth` 时，若输入通道深度为 1 或 `aref.pipeline = "serial"`，默认选择串行；双槽输入通道默认使用双缓冲。B 常驻由 `aref.reuse` 和实际的 M 块数决定。

**v2 的默认选择。** 使用 `--bdl-map` 时，将 `pipeline` 和 `order` 传给 `--convert-contract-to-aref`。逻辑 `depth > 1` 才允许块内面板预取，`window > 1` 才允许跨块交错。自动常驻要求允许跨块交错且逻辑 `reuse=true`。手工使用 `--bdl-plan` 指定 `pipeline` 时，跨块策略或已有 `aref.reuse = true` 标记会请求常驻。两种入口的自动常驻均要求物理内层循环有多个输出块。物理 `depth=1` 或 `mode=serial` 会强制串行。

微核形状为 16×16×32。设 `r = tm / 16`，`c = tn / 16`，需要 `r * c` 个累加器，每组需要 `r + c` 个 M。M 编号 0 到 7，Acc 编号 8 到 15。候选超出容量时先减少寄存器组数，再缩小 M/N 和 K，最后尝试单槽串行。最终采用的参数写入计划。默认参数每个 K 面板执行 8 个微步，每步占用 4 个 Acc、执行 4 次 MMA。

手册默认 SPM 基址为 `0x00a00000`。参考运行时将引擎访问窗口配为 `0x10000000`。下表列出 v1 或 v2 的 `intra` 在至少两个 K 面板、默认分块和双缓冲时的布局。

| Bank | 引擎地址 | 内容 | 字节 |
| --- | --- | --- | ---: |
| 0 | `0x10000000` | C | 4096 |
| 1 | `0x10010000`、`0x10012000` | A0、B0 | 各 8192 |
| 2 | `0x10020000`、`0x10022000` | A1、B1 | 各 8192 |
| 3 | `0x10030000` | D，可由 RVV 原地更新 | 4096 |

v2 的 `inter` 和 `both` 增加第二个 C 槽和 D 槽，默认地址分别为 `0x10001000`、`0x10031000`。即使只有一个 K 面板，只要 K 非零，跨块计划也为 A/B 各分配两个槽，用于下一块的预取。具体的地址轮换和常驻例外见[槽位、代际和常驻](Wavefront.md#槽位代际和常驻)。

每个 Bank 为 64 KiB。检查器核对缓冲区边界、对齐、重叠和实际寄存器访问地址。每条矩阵访存从基址到末行结束必须位于同一 4 KiB 页，访问长度为 `15 * stride + width` 字节，A/B 的 width 为 32，C/D 的 width 为 64。规划器先用除法检查张量形状，避免超大输入使字节数计算溢出。接着核对 A、B、C、D 四块独立快照的总字节数 `resources.packed_bytes` 必须落在参考运行时的非缓存 DDR 窗口 `[0x80200000, 0x90000000)` 内，容量 `target.workspace_bytes` 为 254 MiB。即使 C 原地更新，设备也从 C 快照读取、向 D 快照写回。自检镜像额外在同一窗口为原始张量、对齐与守卫留出空间，设备构建工具单独检查该限制。

## 时间顺序与完成证明

`bdl.program` 描述在整个输出网格上重复执行的发射序列。设每块有 P 个 K 面板。`repeat.begin` 和 `repeat.end` 之间每轮处理两个面板，循环中 A/B 的 DMA 面板编号为 `2 * iteration + panel`，循环外直接采用 `panel`。

| 物理流水 | 第一次装入 | 两面板稳态循环 | D 写回 |
| --- | --- | --- | --- |
| v1，或 v2 的 `serial`、`intra` | 装入 C 和 Acc，再预取 A/B 首面板 | P ≥ 3 时从面板 0 开始，运行 `(P - 1) // 2` 轮 | 当前块结束时确认 |
| v2 的 `inter`、`both` | 首块在前导提交 C 与 A/B，后续块由前一块预取 | P ≥ 4 时从面板 1 开始，运行 `(P - 2) // 2` 轮 | 穿插在下一块首面板中，末块单独排空写回 |

跨块序列用 `bdl.tile.begin` 和 `bdl.tile.end` 限定前导、后继块预取、前一块写回和末块尾声。验证器独立检查这些边界的槽位交接、Event 和描述符归属。详见[发射流中的边界](Wavefront.md#发射流中的边界)。

| 模式 | 预取与槽位释放 |
| --- | --- |
| `serial` | 计算完当前面板，经显式排空和标量确认后才向同一槽位搬入下一面板 |
| `double-buffer` | 启用块内流水时，先提交下一面板到另一槽，再计算当前面板。`inter` 仅在跨块时提前提交。复写前需要显式排空 |
| `merge-ab-drain` | 显式选择。下一面板的 RVM 等待同时排空前序矩阵读取，标量观察完成后才能复写。末次输出仍需显式排空 |

稳态验证采用归纳法。第一轮建立循环不变式，若有第二轮则验证复用后仍保持该不变式。每轮结束时，下一个面板已提交，所有 M 的消费已结束，各 Acc 恰好完成前面全部面板的 K 步。双槽时，另一槽保留上一面板。只有排空合并模式允许它带着待排空的 RVM 读取进入下一轮。其余各轮的槽位、Event、寄存器分配和操作次序相同，面板编号每次加二。验证器据此推导最后一轮的状态，再独立验证尾声。功能仿真仍逐条执行所有循环。

三种模式都保留 ARef 的最后读取完成约束。检查器逐代记录每个槽的待完成 DMA、已装入的微块以及未排空的矩阵读取。每个 M 寄存器追踪所有待消费的行或列，任何消费者未完成时禁止覆盖。每个 Acc 从其对应的 C 微块开始，逐个检查 MMA 的源角色、目的微块和下一个 K 步，直到所有面板都已累加。RVM 写入 SPM 后必须排空。若有 ReLU，RVV 读取 D 并原地更新，随后执行独立的 `rvv.fence` 才能提交最终 DMA。

计划和发射前都会验证 ARef 各读权限的归还。若一个通道有多个读者，串行和显式双缓冲可在全部归还后复用，排空合并模式会拒绝该输入。低层的 M 寄存器和 SPM 槽位还各自有多个读取者，分别通过 MMA 消费掩码和矩阵加载掩码检查。

| Event | 生产者 | 一次等待需要的到达数 |
| --- | --- | ---: |
| 0 | A、B 的 DMA 描述符 0、1 | 2，复用常驻 A 或 B 时为 1 |
| 1 | C 的 DMA 描述符 2 | 1 |
| 2 | RVM 显式排空 | 1 |
| 3 | D 的 DMA 描述符 3 | 1 |

常驻时，`first = true` 的 DMA 只在目标块的内层序号为零时提交，对应等待在后续块将计数减一。验证器分别检查首块和继承常驻数据的后续块。切换外层坐标时重新装入常驻面板。所有 DMA 只有生产者角色。已发射描述符在标量确认前保持忙碌。

Event 从绑定到释放依次经历生产者提交、`event.wait`、`event.clear`、`event.ack`、`event.unbind`。等待到解绑连续使用同一消费端口。默认使用 RVM0。无 ReLU 的跨块显式双缓冲可以选择 RVV0，仍由 RVM 发出 E2 到达通知。所有生产者必须在唯一的 E6 发射器到达相应等待前提交。该模板没有 DMA 侧等待。假定正容量 FIFO、已接收的独立命令最终执行、引擎按规定处理依赖，队列满时先前命令能够推进并释放空间。检查器拒绝依赖后续提交才能满足的等待，无需猜测 FIFO 深度。最后一次 D 写回的事件必须确认并解绑，返回时全部描述符空闲。

**还需板级验证的假设。** 参考实现把 `m.wfe`、`m.clear`、有序读取 CSR `0x811` 和解绑组合成 E6 可观察的完成点。CSR 的数值本身不能证明 DMA 或矩阵读取完成。`merge-ab-drain` 还要求唯一的 RVM 读者、所有相关读取均在下一次 `m.wfe` 之前、该等待确实排空前序矩阵工作。RVV 使用独立的完成规则。应先验证串行和显式双缓冲，再在板上确认上述条件。

### 跨块 Event 映射选项

`--bdl-map` 和显式指定跨块策略的 `--bdl-plan` 均支持以下物理选项。它们不改变 ARef 任务图。若请求条件与实际分块或同步模式不相容，编译器会报告诊断。

| 选项 | 取值与约束 |
| --- | --- |
| `event-consumer` | 默认 `rvm`。选择 `rvv` 需要跨块 `double-buffer` 且无 ReLU。`v.wfe` 不能替代 `merge-ab-drain` 中的 RVM 排空证明 |
| `wait-placement` | 默认 `original`。跨块且每块恰好一个物理 K 面板时，还可以选 `early-input`、`late-write` 或 `edges`，分别移动 E0、E3 或两者的整组握手 |
| `defer-drain` | 默认 `false`。跨块、单面板、RVV 消费时可选 `true`。E2 仍由矩阵存储之后的 `m.arrive` 产生，允许先发下一块独立的矩阵工作，再确认前一块 E2 |

非默认消费端和延迟确认分别写入 `event_consumer`、`defer_drain`。等待位置直接体现在 `program` 的指令顺序中。使用 `bdl.py` 时，布尔开关写成 `--defer-drain`。具体时序、复现命令和 256³ 的实板结果见[跨块 Event 实验](Wavefront.md#跨块-event-实验)。

## 查看报告和扩展

`plan.json` 的 `target` 给出资源上限，`resources` 列出实际使用的 SPM 块、M/Acc 数量及块数，`program` 保存发射序列。`stats` 是循环展开后的计划计数。DMA 字节包括补零和 C 初值，排除标量打包和解包。`sync` 统计 Event 等待及 RVV fence。`bank_conflict_pairs` 统计紧凑布局下可能同时读写同一 Bank 的相邻面板对。该指标只表示潜在冲突，需在硬件上测量实际等待。

`phases` 给出 K 循环在静态 `program` 数组中的半开区间，编号从零开始。`prologue` 为前导，`steady` 对应稳态区间并包含两条循环标记，`repetitions` 是它的重复次数，`epilogue` 为尾声。没有循环时稳态区间为空，尾声从第一次等待 A/B 开始。K 为零时尾声从存储累加器开始。空输出的三个区间均为空。v2 另有 `pipeline`、`order`、`b_first`、`inputs_first`、`retire_at`，描述最终采用的发射策略。请用 `tile.begin` 的 `delta` 区分当前和相邻输出块的指令。

上面的 32×32×768 示例默认有 96 次 MMA、57,344 字节 DMA、40,960 字节 SPM 和 8 次同步。选择 `merge-ab-drain` 后计划同步数变为 6。两种模式的板上耗时均待测。

添加调度策略时，修改 `midend/lib/Conversion/LowerARefToBDL/BDLPlan.cpp`，用 `midend/lib/Dialect/BDL/BDLVerify.cpp` 的状态机单独检查。新增操作还需同步更新 `BDL.td`、`BDL.cpp` 的字段读写、C 翻译和功能仿真。可运行以下回归。

```bash
llvm/build/bin/llvm-lit -sv build/tests --filter='BDL/(plan|invalid|resident|empty|default-schedule|resources|readers|cross-tile-plan|wave-invalid).mlir'
```
