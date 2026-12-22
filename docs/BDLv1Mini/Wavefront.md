# BDLv1-mini 的 Tile 内和跨 Tile 流水

[ARef 调度器](ARefMachine.md) 处理同一个任务图上的数据依赖、通道代际、读者和抽象执行资源。BDL 将理想排程映射到 E6 的一条发射流。这里使用相邻输出 Tile 的三段工作描述物理实现。ARef 的任务和通道无需区分这三段。

本文使用 [BDL v2 计划](Plan.md)。在仓库根目录编译 [GEMM + ReLU](../../examples/BDLv1Mini/gemm/relu.mlir)，可以比较四种策略。例子的 M、N、K 分别为 65、19、257，默认物理分块产生三个输出 Tile，每块有两个 K 面板。

```bash
out=build/bdl-wave
mkdir -p "$out"
build/bin/buddy-opt examples/BDLv1Mini/gemm/relu.mlir \
  --aref-tile-gemm --kernel-contract-annotate --kernel-contract-verify \
  --convert-contract-to-aref -o "$out/kernel.aref.mlir"
for pipeline in serial intra inter both
do
  build/bin/buddy-opt "$out/kernel.aref.mlir" \
    --aref-schedule="pipeline=$pipeline order=nm" \
    --bdl-map --bdl-plan-verify --bdl-emit --bdl-verify --bdl-print-plan \
    -o "$out/$pipeline.mlir" 2>"$out/$pipeline.json" || exit 1
  build/bin/buddy-translate "$out/$pipeline.mlir" --bdl-to-c \
    -o "$out/$pipeline.c" || exit 1
done
python3 examples/BDLv1Mini/tools/inspect_plan.py "$out/both.json" --m-tile 1
```

| `pipeline` | 当前 Tile 内 | 不同输出 Tile 之间 |
| --- | --- | --- |
| `serial` | 每次排空后才装入下一面板 | 写回确认后开始下一块 |
| `intra` | 计算前预取下一面板 | 写回确认后开始下一块 |
| `inter` | 每次排空后才装入下一面板 | 预取下一块，推迟上一块的后处理与写回 |
| `both` | 计算前预取下一面板 | 预取下一块，推迟上一块的后处理与写回 |

`pipeline` 控制可重叠的任务范围。`mode` 选择物理同步协议。显式双缓冲对每个面板做排空确认，`merge-ab-drain` 仅在允许面板流水且满足[排空和标量观察条件](Plan.md#时间顺序与完成证明)时使用。默认保留显式完成检查。物理发射交错为执行重叠创造机会，队列反压和依赖仍会限制并行度。所有时序、利用率和映射效率均为离线模型估算，板上握手和实际性能仍待测。

## 从理想排程到发射顺序

`order` 按从外到内的循环轴命名。令 `Mt = ceil(M/tm)`、`Nt = ceil(N/tn)`、`P = ceil(K/tk)`，`m` 和 `n` 为从零开始的块编号。固定外层坐标的一行或一列称为一条带。

| 遍历 | 一维输出序号 t | 同一条带内可常驻的输入 |
| --- | --- | --- |
| `nm` | `n * Mt + m` | B 的全部 P 个面板 |
| `mn` | `m * Nt + n` | A 的全部 P 个面板 |

`--bdl-map` 先检查完整的 GEMM 依赖链。ARef 可以表达在面板之间额外插入的 `aref.await`，也能表达 B 搬运必须等 A 搬运完成的约束。这些依赖无法由当前周期模板保留时，映射会报错。若一条读后写依赖只保护复用的私有 A/B 暂存区，BDL 可在重新分配槽位、独立证明读取完成后解除这条存储约束。

验证后，映射器从首个逻辑调度片段提取相对顺序，生成可重复的物理模板。A/B 先后、首面板和 C 的先后采用片段中多数任务的偏好。理想机器可交错多个输出块的 K 累加链。对每对相邻块，找到上一块后处理发射时当前块正在执行的乘加。若此时处于间隙，取紧随其后的乘加起点。若整条累加链已完成，取末次乘加终点。将任务内相对进度的中位数换算为当前块物理首面板的 MMA 序号。因而单个 Tile 的发射顺序可能与理想时间线有差异。检查 JSON 中的以下字段即可定位指令变化。

- `b_first` 置位时，同一次预取先发 B 再发 A。驻留数据的实际搬运会被跳过。
- `inputs_first` 置位时，首块和后继块均先发 A/B 首面板再发 C。两组 DMA 有独立的完成事件，消费次序保持先 C 再 A/B。
- `retire_at` 是在当前首面板发出多少次 MMA 后启动上一块的后处理与写回，从 1 开始。重新分块后最多为 `(tm/16) * (tn/16) * (tk/32)`。上一块的写回确认放在当前首面板的最后一次 MMA 发射之后。

后两项只影响跨 Tile 流水且 K 非零的计划。缺少交错位置样本时使用第 1 次 MMA。物理实现保留一组活跃的输出 Acc，按递增 K 累加。上一块的 Acc 已写入独立 D 槽且确认排空，当前块可以安全复用寄存器文件。INT32 累加回绕和 ReLU 次序保持不变。

## 发射流中的边界

`bdl.program` 的静态程序在输出网格上重复，`bdl.tile.begin` 到 `bdl.tile.end` 之间的指令按下表选择目标。无标记指令作用于当前块 `t`。相邻块可以位于不同条带。DMA 坐标、地址轮换、驻留条件和等待计数都依照**目标块**计算。

| `delta` | 执行条件 | 操作 |
| ---: | --- | --- |
| 0 | `t == 0` | 配置 RVM，提交首块 C 和 A/B 首面板 |
| 1 | `t + 1 < Mt * Nt` | 在当前最后一对 A/B 确认后、最后一个面板计算前，提交下一块 C 和 A/B 首面板 |
| -1 | `t > 0` | 在当前首面板中穿插上一块可选的 RVV ReLU、写回和确认 |
| 2 | `t + 1 == Mt * Nt` | 在最后一块矩阵存储排空后处理其 D 并确认写回 |

文首示例的 `both` 策略处理第二个输出块时，提交顺序可简写如下。图中的等待包含目标规定的确认与解绑。常驻 B 在首块已装入，之后的 AB 预取只提交 A 搬运。该例在默认机器上选择 `retire_at = 32`，即发出首面板全部 32 次 MMA 后才开始上一块的 ReLU。下图的“余下的 MMA”在这个配置下为零。

```text
等待 C(t) → 装入 Acc → 等待 AB(t,0)
预取 AB(t,1)
计算面板 0 到 retire_at
  ReLU(D(t-1)) → RVV 完成 → 提交 DMA 写回 D(t-1)
计算面板 0 余下的 MMA → 等待 D(t-1) → 排空
等待 AB(t,1)
  预取 C(t+1) 与 AB(t+1,0)
计算面板 1 → Acc 存入 D(t) → 排空
```

若 `P == 1`，同一面板同时处理下一块的预取和上一块的写回。若 `P >= 4`，将面板 0 和末面板单独排程，中间从面板 1 开始，每两个面板构成一轮 `repeat.begin`，重复 `(P-2)//2` 轮，奇数时再单独处理倒数第二个面板。重复体中面板下标为 `2 * iteration + panel`。这使长 K 的静态指令数有界。JSON 的 `phases` 标记 K 循环的半开区间，外层边界由 `delta` 表达。

`P == 0` 时只预取下一块 C，装入当前 C 后处理上一块 D，随后存入当前 D 并排空。零 M 或 N 没有设备发射。

## 槽位、代际和常驻

运行时先将输入按物理块独立快照，尾部补零，结果写到独立的 D 快照，最后解包有效区域。即使用户原地更新 C，上一块 D 写回也不能改变后继块的输入。跨 Tile 流水采用以下分配。

- C、D 分别使用 Bank 0 和 Bank 3，每种有两个槽，各槽大小为 `4 * tm * tn` 字节。块 `t` 使用槽 `t % 2`。D(t-1) 仍在后处理时，D(t) 有独立存储。
- K 非零时 A/B 各使用两个槽。普通面板 `k` 使用槽 `(t * P + k) % 2`。即使 P 为奇数，下一块的首面板也与当前末面板分离。默认分配将槽 0 和 1 放在 Bank 1 和 2，紧凑布局则均在 Bank 1。
- 启用 `resident` 时，所有 P 个常驻输入面板都必须放得下。P 为 1 时常驻槽改用外层坐标的奇偶性，使条带切换时新旧数据分离。P 为 2 时槽号始终为面板号。条带内只有第一块搬入常驻数据，后续块共享同一代。切换条带时重新装入。
- 编译器按 `Empty → Producing → Full → Consuming → Empty` 检查逻辑生命周期。DMA 提交只取得写权限，等待确认后才允许矩阵加载。一个槽的所有微块都已读取、相关异步读取已完成且没有剩余读者时才允许覆盖。驻留数据需要保留到最后一位读者归还。K 面板编号和物理槽号分别描述数据与存储位置。

K 非零时，默认 32×32×256 的跨 Tile 流水有四个 4 KiB 的 C/D 槽和四个 8 KiB 的 A/B 槽，共 48 KiB。静态指令地址代表初始槽，C 翻译和功能仿真按目标坐标轮换地址。查看实际发射时请使用展开后的顺序，见[查看器](Inspect.md)。

文首示例中，四种策略均发出 192 次 MMA 和 21 次同步。`serial` 与 `intra` 搬运 122,880 字节。`inter` 与 `both` 在第二、第三块复用 B 的两个面板，搬运 90,112 字节。要单独比较交错顺序的影响，可在四组 `--aref-schedule` 选项中加入 `reuse=false`，同时指定 `--bdl-map='resident=false'`，避免两层常驻策略带来的流量差异。

## Event、描述符与降级

| Event | 角色 | 何时允许重用 |
| --- | --- | --- |
| E0 | 描述符 0、1 提交 A、B，共到达两次，复用时一次 | 当前面板完成握手后，末次握手也释放下一块的预取权限 |
| E1 | 描述符 2 提交 C，到达一次 | 当前 C 完成握手后 |
| E2 | RVM 排空，到达一次 | 前序矩阵访问完成握手后 |
| E3 | 描述符 3 写回 D，到达一次 | 前一块 D 完成握手后，末块返回前也必须确认 |

DMA 只充当事件生产者。每次 `wait → clear → ack → unbind` 连续占用同一消费端口。等待针对已经提交的生产者，避免有限队列中的前向等待环。RVM 等待由执行单元处理，E6 在有序确认时观察完成。RVV ReLU 使用独立的 `rvv.fence` 完成规则。上述约束只属于物理映射层。

规划器在每个候选上重新检查寄存器、地址、槽位和 Event 的生命周期。容量不足时先从两组 M 寄存器降为一组，再缩小 M/N、K 分块。只有一个输出块时，`both` 收缩为 `intra`，`inter` 收缩为 `serial`。若重新分块产生多个输出，则再次尝试原先的跨 Tile 流水。跨块交接无法证明时退回块内或串行，单槽或显式串行直接选择串行。所有候选均失败时报告诊断。应以 JSON 的实际分块、`depth`、`pipeline`、`order` 和 `resident` 为准。

计划验证器独立检查首块、条带内、条带边界和末块的交接。K 循环检查前两轮并对余下轮次使用同一个不变式。功能仿真则执行展开后的每条指令。可以用以下命令查看正例、破坏交接的反例和数值回归。

```bash
llvm/build/bin/llvm-lit -sv build/tests --filter='BDL/(map-strict|cross-tile-plan|wave-invalid|interleave-sim)'
```
