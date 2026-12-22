# 从 Tile IR 到 ARef 异步流水

Kernel Contract v1 描述由同步程序恢复的任务和内容版本。转换后，ARef 用 Put/Get 和完成令牌显式表达每代数据的读写关系。调度器把这些依赖映射到[理想机器](ARefMachine.md)的独立任务流，随后由 [BDL 映射](Wavefront.md)处理共享发射口、物理槽位和具体同步。下文的 v2 指 `aref.schedule` 的版本，Contract 和原有通道语法保持兼容。

## 查看中间表示

在仓库根目录执行以下命令。样例的 K 循环有三次迭代，足以观察双缓冲第一次覆写前后的依赖。

```bash
opt=build/bin/buddy-opt
out=build/aref-panels
mkdir -p "$out"
"$opt" examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm \
  --kernel-contract-annotate --kernel-contract-verify -o "$out/contract.mlir"
"$opt" "$out/contract.mlir" --convert-contract-to-aref --aref-verify \
  -o "$out/aref.mlir"
"$opt" "$out/aref.mlir" --aref-optimize --aref-schedule-verify -o "$out/optimized.mlir"
"$opt" "$out/optimized.mlir" --aref-print-schedule -o /dev/null \
  2>"$out/ideal_schedule.json"
"$opt" "$out/optimized.mlir" --lower-aref-to-sync --kernel-contract-verify \
  -o "$out/sync.mlir"
diff "$out/contract.mlir" "$out/sync.mlir"
```

改用 `gemm.mlir` 可以从普通二维 `linalg.matmul` 开始。用 `relu.mlir` 观察独立 C 和 D、转置 B、K 尾块及有符号 ReLU。用 `zero.mlir` 查看零初始化。统一工具会保留逐阶段 IR 和验证结果。

```bash
python3 examples/BDLv1Mini/tools/bdl.py examples/BDLv1Mini/gemm/relu.mlir \
  --pipeline both --check-passes -o build/aref-relu
```

`--check-passes` 将原始输入、Tile IR、ARef 优化前后及五项独立优化的同步语义分别编译到主机执行，检查结果、输入和守卫区。用 `--passes none`、`--passes combine,schedule` 或默认的 `--passes all` 选择优化组合。指定 `--pipeline both` 时，驱动在这一步之后按请求重新排程，独立重放理想任务图，再验证物理映射与设备程序。

## 转换边界

`--aref-tile-gemm` 接受静态二维 MemRef 的有符号 INT8 GEMM。普通输入先将 C 复制到私有 INT32 累加器，或按原始的零填充语义初始化。A 和 B 分别复制到私有面板，`linalg.matmul` 写入同一累加器。可选的 `arith.maxsi` 与零比较在最后一次累加后执行。最后将结果写回一次。乘加按 K 顺序进行，INT32 加法保留低 32 位。M 或 N 为零时无输出写入，K 为零时保留初始化、可选 ReLU 和写回。

同步入口只切分 K。用 `--aref-tile-gemm=panel-k=128` 调整面板宽度，尾部采用静态大小的独立面板。ARef 调度时按逻辑 M、N 切片细化任务，无需复制整份 MLIR。物理规划器仍可按硬件能力重新分块。已显式切分的输入需要提供私有局部缓冲、连续覆盖 K 的循环或静态切片、输入复制和一次外部结果复制。识别器同时检查矩阵形状、物理步长、符号扩展、累加体和 K 覆盖范围。

`--convert-contract-to-aref` 先运行现有 Contract v1 校验。已分块的输入保留原有任务图和来源信息。直接表示 GEMM 的 Contract 会自动按 K 宽度 256 分块，重建任务图并保留原始 `contract.producer`。要改变宽度，可先执行 `--aref-tile-gemm=panel-k=128`。转换使用 `analyzeGemm` 从 SSA 重建计算。其他算子、未覆盖完整 K 的切片、要求逐步外部写回的 `order = "mnk"` 和有额外写入的程序会得到诊断。同步展开后可再次使用原有 `--kernel-contract-verify`。BOSCAME 仍可直接使用原有 Contract 路径。

普通未分块入口要求输出与 A、B 不重叠。C 原地更新通过三参数 ABI 表达。设备入口先验证缓冲区并打包，再发射 DMA。显式分块输入的局部 A、B 和累加器必须使用独立的底层分配。只有分配在循环内且无需等待前次读取的面板才能进入逻辑预取级。

B 的默认形状为行主序 `[K,N]`。若物理数据存为 `[N,K]`，可以给 `linalg.matmul` 的 B 操作数指定 `(m,n,k) -> (n,k)` 索引映射，也可以提供逻辑 `[K,N]`、步长为 `[1,K]` 的视图。[transpose.mlir](../../examples/BDLv1Mini/gemm/transpose.mlir) 展示如何从行主序 `[N,K]` 参数经 `memref.transpose` 得到这一视图。主机执行时，参数描述符遵循输入 ABI。设备打包按物理次序读取 B。

### 已有程序网格

仓库中两个现有前端样例使用无秩 A、B、C 和程序编号。以下命令直接编译带 M 尾块的 196×768×768 Contract。

```bash
python3 examples/BDLv1Mini/tools/bdl.py tests/KernelContract/Inputs/kernel.contract.mlir \
  --check-passes --check-c -o build/bdl-grid196
```

网格转换限定为 `[M 块数,N 块数,1]`、无内部调用者、入口 ABI 声明 `args_disjoint = true` 的原地累加 GEMM。识别器按 `contract.program` 的角色和维度恢复 PID，验证每个程序的源偏移、物理步长、私有分配、有效切片、填充、K 方向覆盖和输出分区。可选的 `scf.if` 必须恰好选中末尾 M 块，两臂具有相同来源和计算语义。网格入口目前要求完整的 N 和 K 块。普通二维入口允许三个方向均有尾块。

证明成立后，转换保留 `contract.producer`、访问与计算来源，把原网格记为 `aref.source_grid`，重建一个有秩的整矩阵入口和新的 v1 内容版本。旧作用域和版本号不能沿用。为独立验证这一步，`--aref-wrap-grid-host` 生成 `kernel.grid.host.mlir`，外层显式枚举 PID，实际执行原始分支、循环和尾块写回。`validation.json` 中的 `host.input.grid_launch` 记录该检查。重新编译已经恢复为整矩阵的 Contract 时，来源标记不会触发二次网格启动。

## 通道协议

`!aref.ref` 标识逻辑通道，`!aref.lease` 是特定代际的读写权限，`!aref.token` 表示异步任务完成。通道管理一个或多个被写入的 MemRef，具体数据通过原有 MemRef SSA 值传递。下例展示单个通道的一代。可执行的双读者和两代复用样例位于 `tests/ARef/readers.mlir`。

```mlir
func.func @send(%src: memref<8xi8>, %dst: memref<8xi8>) {
  %buf = memref.alloc() : memref<8xi8>
  %g = arith.constant 0 : index
  %ch = aref.create readers 1
  %w = aref.put.enter %ch[%g]
  %write = aref.copy %src to %buf after(%w : !aref.lease) : memref<8xi8> to memref<8xi8>
  %p = aref.put.exit %w after[%write]
  %r = aref.get.enter %ch[%g] after %p
  %read = aref.copy %buf to %dst after(%r : !aref.lease) : memref<8xi8> to memref<8xi8>
  aref.get.exit %r after[%read]
  aref.destroy %ch
  aref.dealloc %buf after[%read] : memref<8xi8>
  aref.await[%read]
  return
}
```

每个逻辑槽经历 `Empty → Producing → Full → Consuming → Empty`。`put.enter` 独占空槽，`put.exit` 登记发布条件，全部生产任务完成后数据才可读。此间可发射独立任务。`get.enter` 取得匹配代际的读权限，`get.exit` 登记该读者的全部完成依赖。下一代写入必须等到声明的 N 个读者都已取得权限、完成读取并归还。即使两名读者之间暂时没有活跃读取，槽仍处于 `Consuming`。

- `aref.destroy` 关闭已登记全部归还的逻辑通道。`aref.dealloc` 为同一作用域的 `memref.alloc` 登记延迟释放，令牌必须覆盖其所有视图的未完成访问。登记后禁止再引用该分配。两者都不会阻塞后续独立任务，也不能替代函数返回前的等待。
- 私有面板的延迟释放允许下一轮提前搬运。显式 `aref.await` 仍约束后续任务，同步 `memref.dealloc` 前必须确认对应访问完成。见 [dealloc.mlir](../../tests/ARef/dealloc.mlir)。
- `aref.execute` 包含一个缓冲化 Linalg 操作，保留其索引映射和标量运算。标量计算体不能隐藏额外的内存副作用，也不能把异步句柄当作普通数据传递。
- `--aref-verify` 按视图的底层分配检查读写冲突，保守处理外部参数间的潜在别名。读者必须使用生产者写入的同一个 SSA 视图。即使两个视图来自同一分配，写入一段切片也没有发布另一段切片。独立构造的等价视图需要先合一。
- 生命周期信息一旦存在，验证器会按块内任务顺序复算首次和末次读取。冲突访问、过期标记、作用域逃逸、缺失的循环回边、过早释放和遗漏的读者都会被拒绝。诊断测试位于 `tests/ARef/invalid.mlir`。

## 逻辑流水与物理排程

每次迭代在循环体内新建 A 和 B 逻辑通道。代际由 `(iv - lb) / step` 计算。K 偏移为 0、256、512 时，对应代际为 0、1、2。累加器沿 `scf.for` 的单个 `!aref.token` 回边传递依赖。私有面板的写入无需等待上一次累加。对于循环外分配的共享缓冲，转换保留写入对回边的依赖，调度器保留该约束，增加逻辑槽数也无法消除这条依赖。

| 优化开关 | 处理方式 |
| --- | --- |
| `--aref-canonicalize` | 删除重复依赖、已由读权限隐含的发布依赖及相邻重复等待 |
| `--aref-combine` | 对同一块内、同一代际且由同一矩阵计算消费的两个独立通道共用写权限、联合发布和归还 |
| `--aref-reuse` | 沿源视图回溯到 B 参数，标记沿 M 维不变的搬运。验证器检查 `aref.invariant_axis`、`aref.reuse_b` 与实际数据流是否一致 |
| `--aref-lifetime` | 按块内从零开始的 copy/execute 序号记录首次、末次读任务。实际归还仍以完成令牌为准 |
| `--aref-schedule` | 实例化任务图，按执行资源、队列、在途上限与发射策略调度，记录可复现的 `aref.schedule` |
| `--aref-optimize` | 组合上述转换，前后均校验协议。已调度程序再次优化时沿用其配置重新计算排程 |

在 `panels.mlir` 中，深度 2 允许第 1 代搬运与第 0 代矩阵任务重叠。第 2 代再次使用第 0 代所在的槽，必须等待该代最后一次归还。每个输出块都沿 K 方向顺序累加，不同输出块可以同时推进。`order=nm` 时同一列块内的多个行块可共享 B，`order=mn` 时同一行块内的多个列块可共享 A。对原本联合发布的 AB，若仅一侧共享，调度图将两侧分开管理，每个乘加仍需同时取得两侧的读权限。详见 [任务图测试](../../tests/ARef/graph.py)。

`--aref-schedule` 也能调度手写的多读者图。超出 GEMM 分块证明范围的通道按原 SSA 关系保留。编译器保留一份结构化循环体，`--lower-aref-to-sync` 还原原始顺序与 `memref.dealloc` 位置。对于循环外共享面板，转换会记录循环中的写入，退出后用覆盖最后读取的令牌登记延迟释放。同步结果验证源计算，按调度顺序重放才能额外检查实际选中的输入切片、读权限和槽位复用。

兼容路径 `--bdl-plan` 仍可读取适用循环上的 `aref.stages = 2` 和 `aref.prefetch = 1`。这两个标记只能表达旧版两级预取。完整的 `--bdl-map` 路径使用已校验的 v2 排程，具体映射见[跨块流水](Wavefront.md)。逻辑上的共享与提前搬运仍须在目标上分别证明存储容量、DMA 完成和所有读取完成。BDL 对整个入口检查依赖。模板无法保留的内部等待和额外完成边会触发诊断，这类图仍可以在 ARef 层分析。

[shared.mlir](../../tests/ARef/shared.mlir) 展示循环外共享分配所需的回边。[unrolled.mlir](../../tests/ARef/unrolled.mlir) 展示两个展开的 K 面板如何交换 A/B 暂存区。跨输出块的复用依据源切片与遍历轴判定。

## Triton 算法复用与新前端接入

参考 Triton 仓库的 `third_party/nvidia/lib/Dialect/NVWS/Transforms/`。历史分支 `aref_auto_ws` 的 `ff67854c6872` 中，`ArefOptimize.cpp` 提供相同消费者下的通道合并思路。主线快照 `20016b874e91` 的 `InsertAref.cpp`、`AssignStagePhase.cpp` 和 `LowerAref.cpp` 分别提供生产者与消费者划分、循环代际分析和向具体同步实现映射的参考。

Buddy 按 MemRef 存储、结构化循环和完成令牌重新实现这些分析。构建无需链接 Triton、NVVM 或 GPU 方言。GPU warp 分区、共享内存布局、屏障与张量内存操作留在原后端。未来 TTIR 前端可先将 dot、load、store 和 mask 还原为有明确布局、边界与生命周期的 Tile IR，经现有 Contract v1 校验后复用这一入口。当前尚无直接解析 TTIR 的功能。

扩展到新算子时，先在 `midend/lib/Analysis/ARefGemm.cpp` 旁添加独立语义识别，再在 `midend/lib/Conversion/ConvertContractToARef/` 中定义生产者、消费者和跨迭代依赖。只有能够证明同步展开等价、最后读取完成和设备资源约束的候选才应进入目标路径。
