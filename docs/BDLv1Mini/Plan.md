# BDLv1-mini 计划与发射顺序

## 从 ARef 检查到设备程序

在仓库根目录执行以下命令，可把同一个已验证的 ARef 输入交给不同的调度策略。示例输入已经按 K 每 256 个元素分块。

```bash
out=build/bdl-plan
mkdir -p "$out"
build/bin/buddy-opt examples/BDLv1Mini/gemm/panels.mlir \
  --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
  --convert-contract-to-aref --aref-optimize -o "$out/kernel.optimized.mlir"
build/bin/buddy-opt "$out/kernel.optimized.mlir" \
  --bdl-plan='mode=double-buffer tile-m=32 tile-n=32 tile-k=256 depth=2 groups=2 banks=split' \
  --bdl-plan-verify --bdl-print-plan -o "$out/kernel.planned.mlir" 2>"$out/plan.json"
build/bin/buddy-opt "$out/kernel.planned.mlir" \
  --bdl-emit --bdl-verify -o "$out/kernel.bdl.mlir"
build/bin/buddy-opt "$out/kernel.bdl.mlir" \
  --bdl-verify --bdl-print-plan -o /dev/null 2>"$out/emitted.json"
diff "$out/plan.json" "$out/emitted.json"
build/bin/buddy-translate "$out/kernel.bdl.mlir" --bdl-to-c -o "$out/kernel.c"
```

`--bdl-plan` 校验 ARef 协议，从函数体识别单个 GEMM，重建形状、B 布局、初值、原地语义和 ReLU。计划以模块属性 `bdl.plan` 保存，保留源函数。`--bdl-plan-verify` 和 `--bdl-emit` 都会检查指令流，再将计划与源函数的计算语义核对。后者把函数和计划替换为单个 `bdl.program`，每个操作对应一次逻辑发射。入口参数与内容版本在此消失，因此 `contract.*` 元数据只保留到计划阶段。C 翻译前会重复运行设备程序检查。最终程序中的地址、寄存器、Event 和循环边界直接决定 HAL 调用。

`--bdl-print-plan` 将 JSON 输出到标准错误流，适用于带计划的 ARef 和发射后的 BDL。命令失败时该流包含 MLIR 诊断。先检查命令返回码再读 JSON。完整的数值验证、离线镜像及运行流程见 [设备说明](Device.md)。

## 输出块、寄存器和地址

设备端按列块 N 外层、行块 M 内层遍历。K 保持递增顺序。目标可将 [ARef 逻辑面板](ARef.md) 重新切分为硬件面板。运行时将数据打包、补零并放在互不重叠的对齐缓冲区中，先快照输入，最后解包有效输出。A/B 的 DMA 均读取 K 连续的块。零初值也从打包的全零 C 块读取。M 或 N 为零时不发射设备操作。K 为零时仍执行初始化、可选 ReLU 和写回。

| 规划选项 | 选择规则 |
| --- | --- |
| `tile-m`, `tile-n` | 从 16、32、64 中向下取值，正数请求至少取 16，默认各 32 |
| `tile-k` | 从 32、64、128、256 中向下取值，正数请求至少取 32，默认 256 |
| `groups` | 1 组顺序装入，2 组交替装入下一 K 微步，默认 2 |
| `depth` | 显式请求 1 槽时选择串行，2 槽可双缓冲。串行模式固定 1 槽 |
| `banks` | 默认 `split`，两槽分属 Bank 1 和 2。`compact` 将两槽连续放在 Bank 1 |
| `resident` | 缺省时跟随 `aref.reuse_b` 和实际采用的 M 块数，显式 `true` 或 `false` 可覆盖。仅当所有 B 面板能放入输入槽时启用 |

未显式指定 `mode` 和 `depth` 时，规划器跟随已验证的逻辑流水。若存在结构化 K 循环，函数必须带有 `aref.prefetch = 1` 且每个循环带有 `aref.stages = 2` 才默认使用双缓冲。没有调度或部分循环无法调度时，默认选择串行。直线型面板没有循环回边，沿用目标默认双缓冲。手动指定 `mode` 或 `depth` 可覆盖自动选择，资源与同步检查照常执行。完整的 `--aref-optimize` 包含调度，单独使用 `--aref-schedule` 也可触发双缓冲。若要观察差异，可删去示例中的 `--aref-optimize` 和显式 `mode`、`depth`。

微核形状为 16×16×32。设 `r = tm / 16`，`c = tn / 16`，需要 `r * c` 个累加器，每组需要 `r + c` 个 M。M 编号 0 到 7，Acc 编号 8 到 15。候选超出容量时先减少寄存器组数，再缩小 M/N 和 K，最后尝试单槽串行。最终采用的参数写入计划。默认参数每个 K 面板执行 8 个微步，每步占用 4 个 Acc、执行 4 次 MMA。

手册默认 SPM 基址为 `0x00a00000`。参考运行时将引擎访问窗口配为 `0x10000000`。默认双缓冲下，至少两个 K 面板时的布局如下。

| Bank | 引擎地址 | 内容 | 字节 |
| --- | --- | --- | ---: |
| 0 | `0x10000000` | C | 4096 |
| 1 | `0x10010000`、`0x10012000` | A0、B0 | 各 8192 |
| 2 | `0x10020000`、`0x10022000` | A1、B1 | 各 8192 |
| 3 | `0x10030000` | D，可由 RVV 原地更新 | 4096 |

每个 Bank 为 64 KiB。检查器核对缓冲区边界、对齐、重叠和实际寄存器访问地址。每条矩阵访存从基址到末行结束必须位于同一 4 KiB 页，访问长度为 `15 * stride + width` 字节，A/B 的 width 为 32，C/D 的 width 为 64。规划器先用除法检查张量形状，避免超大输入使字节数计算溢出。接着核对 A、B、C、D 四块独立快照的总字节数 `resources.packed_bytes` 必须落在参考运行时的非缓存 DDR 窗口 `[0x80200000, 0x90000000)` 内，容量 `target.workspace_bytes` 为 254 MiB。即使 C 原地更新，设备也从 C 快照读取、向 D 快照写回。自检镜像额外在同一窗口为原始张量、对齐与守卫留出空间，设备构建工具单独检查该限制。

## 时间顺序与完成证明

`bdl.program` 描述一个输出块。先读取 C，装入 Acc，然后预取首个 A/B 面板。面板数为 P 时，若 P ≥ 3，`repeat.begin` 和 `repeat.end` 之间的两面板稳态循环运行 `(P - 1) // 2` 次。循环中 A/B 的 DMA 面板编号为 `2 * iteration + panel`，循环外直接采用 `panel`。循环结束后处理余下的一或两个面板，最后存储全部 Acc。

| 模式 | 预取与槽位释放 |
| --- | --- |
| `serial` | 计算完当前面板，经显式排空和标量确认后才向同一槽位搬入下一面板 |
| `double-buffer` | 当前面板就绪后，先提交下一面板到另一槽，再计算当前面板。下一次复写前需要显式排空 |
| `merge-ab-drain` | 显式选择。下一面板的 RVM 等待同时排空前序矩阵读取，标量观察完成后才能复写。末次输出仍需显式排空 |

稳态验证采用归纳法。第一轮建立循环不变式，第二轮验证在两个槽位都复用的情况下仍能保持不变式。每轮结束时，下一个偶数面板在槽 0 搬运，所有 M 的消费已结束，各 Acc 恰好完成前面全部面板的 K 步。双槽时，槽 1 保留上一奇数面板。只有排空合并模式允许它带着待排空的 RVM 读取进入下一轮。其余各轮的槽位、Event、寄存器分配和操作次序相同，面板编号每次加二。验证器据此推导最后一轮的状态，再独立验证尾声。功能仿真仍逐条执行所有循环。

三种模式都保留 ARef 的最后读取完成约束。检查器逐代记录每个槽的待完成 DMA、已装入的微块以及未排空的矩阵读取。每个 M 寄存器追踪所有待消费的行或列，任何消费者未完成时禁止覆盖。每个 Acc 从其对应的 C 微块开始，逐个检查 MMA 的源角色、目的微块和下一个 K 步，直到所有面板都已累加。RVM 写入 SPM 后必须排空。若有 ReLU，RVV 读取 D 并原地更新，随后执行独立的 `rvv.fence` 才能提交最终 DMA。

计划和发射前都会验证 ARef 各读权限的归还。若一个通道有多个读者，串行和显式双缓冲可在全部归还后复用，排空合并模式会拒绝该输入。低层的 M 寄存器和 SPM 槽位还各自有多个读取者，分别通过 MMA 消费掩码和矩阵加载掩码检查。

| Event | 生产者 | 一次等待需要的到达数 |
| --- | --- | ---: |
| 0 | A、B 的 DMA 描述符 0、1 | 2，B 常驻时后续 M 块为 1 |
| 1 | C 的 DMA 描述符 2 | 1 |
| 2 | RVM 显式排空 | 1 |
| 3 | D 的 DMA 描述符 3 | 1 |

B 常驻时，`first = true` 的 DMA 只在 M 块序号为零时提交，对应等待在后续 M 块将计数减一。验证器分别检查首个 M 块和继承 B 的后续 M 块。切换 N 块时重新装入 B。所有 DMA 只有生产者角色。已发射描述符在标量确认前保持忙碌。

Event 从绑定到释放依次经历生产者提交、`event.wait`、`event.clear`、`event.ack`、`event.unbind`。等待到解绑共用一个 RVM0 消费端口并保持连续。所有生产者必须在唯一的 E6 发射器到达相应等待前提交。该模板没有 DMA 侧等待。假定正容量 FIFO、已接收的独立命令最终执行、引擎按规定处理依赖，队列满时先前命令能够推进并释放空间。检查器拒绝依赖后续提交才能满足的等待，无需猜测 FIFO 深度。最后一次 D 写回的事件必须确认并解绑，返回时全部描述符空闲。

**还需板级验证的假设。** 参考实现把 `m.wfe`、`m.clear`、有序读取 CSR `0x811` 和解绑组合成 E6 可观察的完成点。CSR 的数值本身不能证明 DMA 或矩阵读取完成。`merge-ab-drain` 还要求唯一的 RVM 读者、所有相关读取均在下一次 `m.wfe` 之前、该等待确实排空前序矩阵工作。RVV 使用独立的完成规则。应先验证串行和显式双缓冲，再在板上确认上述条件。

## 查看报告和扩展

`plan.json` 的 `target` 给出资源上限，`resources` 列出实际使用的 SPM 块、M/Acc 数量及块数，`program` 保存发射序列。`stats` 是循环展开后的计划计数。DMA 字节包括补零和 C 初值，排除标量打包和解包。`sync` 统计 Event 等待及 RVV fence。`bank_conflict_pairs` 统计紧凑布局下可能同时读写同一 Bank 的相邻面板对。该指标只表示潜在冲突，需在硬件上测量实际等待。

`phases` 给出单个输出块在静态 `program` 数组中的半开区间，编号从零开始。`prologue` 为前导，`steady` 对应稳态区间并包含两条循环标记，`repetitions` 是它的重复次数，`epilogue` 为尾声。少于三个面板时没有循环，稳态区间为空，尾声从第一次等待 A/B 开始。K 为零时尾声从存储累加器开始。空输出的三个区间均为空。

上面的 32×32×768 示例默认有 96 次 MMA、57,344 字节 DMA、40,960 字节 SPM 和 8 次同步。选择 `merge-ab-drain` 后计划同步数变为 6。两种模式的板上耗时均待测。

添加调度策略时，修改 `midend/lib/Conversion/LowerARefToBDL/BDLPlan.cpp`，用 `midend/lib/Dialect/BDL/BDLVerify.cpp` 的状态机单独检查。新增操作还需同步更新 `BDL.td`、`BDL.cpp` 的字段读写、C 翻译和功能仿真。可运行以下回归。

```bash
llvm/build/bin/llvm-lit -sv build/tests --filter='BDL/(plan|invalid|resident|empty|default-schedule|resources|readers).mlir'
```
