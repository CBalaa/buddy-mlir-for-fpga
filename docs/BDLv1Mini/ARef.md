# 从 Tile IR 到 ARef 异步流水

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
"$opt" "$out/aref.mlir" --aref-optimize --aref-verify -o "$out/optimized.mlir"
"$opt" "$out/optimized.mlir" --lower-aref-to-sync --kernel-contract-verify \
  -o "$out/sync.mlir"
diff "$out/contract.mlir" "$out/sync.mlir"
```

改用 `gemm.mlir` 可以从普通二维 `linalg.matmul` 开始。用 `relu.mlir` 观察独立 C 和 D、转置 B、K 尾块及有符号 ReLU。用 `zero.mlir` 查看零初始化。统一工具会保留逐阶段 IR 和验证结果。

```bash
python3 examples/BDLv1Mini/tools/bdl.py examples/BDLv1Mini/gemm/relu.mlir \
  --check-passes -o build/aref-relu
```

`--check-passes` 将原始输入、Tile IR、ARef 优化前后及五项独立优化的同步语义分别编译到主机执行，检查结果、输入和守卫区。用 `--passes none`、`--passes combine,schedule` 或默认的 `--passes all` 选择要提交给设备规划器的版本。

## 转换边界

`--aref-tile-gemm` 接受静态二维 MemRef 的有符号 INT8 GEMM。普通输入先将 C 复制到私有 INT32 累加器，或按原始的零填充语义初始化。A 和 B 分别复制到私有面板，`linalg.matmul` 写入同一累加器。可选的 `arith.maxsi` 与零比较在最后一次累加后执行。最后将结果写回一次。乘加按 K 顺序进行，INT32 加法保留低 32 位。M 或 N 为零时无输出写入，K 为零时保留初始化、可选 ReLU 和写回。

逻辑切分只处理 K。用 `--aref-tile-gemm=panel-k=128` 调整面板宽度，尾部采用静态大小的独立面板。全部 M、N 仍可由规划器按硬件能力重新切分。已显式切分的输入需要提供私有局部缓冲、连续覆盖 K 的循环或静态切片、输入复制和一次外部结果复制。识别器同时检查矩阵形状、物理步长、符号扩展、累加体和 K 覆盖范围。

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
  %buf = memref.alloca() : memref<8xi8>
  %g = arith.constant 0 : index
  %ch = aref.create readers 1
  %w = aref.put.enter %ch[%g]
  %write = aref.copy %src to %buf after(%w : !aref.lease) : memref<8xi8> to memref<8xi8>
  %p = aref.put.exit %w after[%write]
  %r = aref.get.enter %ch[%g] after %p
  %read = aref.copy %buf to %dst after(%r : !aref.lease) : memref<8xi8> to memref<8xi8>
  aref.get.exit %r after[%read]
  aref.destroy %ch
  aref.await[%read]
  return
}
```

- 发布依赖本代写权限下所有生产任务的完成。一个读者可执行多个任务，归还依赖该读者的全部读取完成。
- `aref.create readers N` 要求每代恰好有 N 个读者。读者可按任意顺序归还。下一次 `put.enter` 继承所有归还时的完成依赖，代际必须递增。
- `aref.destroy` 在所有读者已归还后关闭逻辑通道。同步释放内存和函数返回仍需覆盖所有在途任务的 `aref.await`。
- `aref.execute` 包含一个缓冲化 Linalg 操作，保留其索引映射和标量运算。标量计算体不能隐藏额外的内存副作用，也不能把异步句柄当作普通数据传递。
- `--aref-verify` 按视图的底层分配检查读写冲突，保守处理外部参数间的潜在别名。读者必须使用生产者写入的同一个 SSA 视图。即使两个视图来自同一分配，写入一段切片也没有发布另一段切片。独立构造的等价视图需要先合一。
- 生命周期信息一旦存在，验证器会按块内任务顺序复算首次和末次读取。冲突访问、过期标记、作用域逃逸、缺失的循环回边、过早释放和遗漏的读者都会被拒绝。诊断测试位于 `tests/ARef/invalid.mlir`。

## 逻辑流水与物理排程

每次迭代在循环体内新建 A 和 B 逻辑通道。代际由 `(iv - lb) / step` 计算。K 偏移为 0、256、512 时，对应代际为 0、1、2。累加器沿 `scf.for` 的单个 `!aref.token` 回边传递依赖。私有面板的写入无需等待上一次累加。对于循环外分配的共享缓冲，转换保留写入对回边的依赖，调度器跳过无法独立预取的循环。

| 优化开关 | 处理方式 |
| --- | --- |
| `--aref-canonicalize` | 删除重复依赖、已由读权限隐含的发布依赖及相邻重复等待 |
| `--aref-combine` | 对同一块内、同一代际且由同一矩阵计算消费的两个独立通道共用写权限、联合发布和归还 |
| `--aref-reuse` | 沿源视图回溯到 B 参数，标记沿 M 维不变的搬运。验证器检查 `aref.invariant_axis`、`aref.reuse_b` 与实际数据流是否一致 |
| `--aref-lifetime` | 按块内从零开始的 copy/execute 序号记录首次、末次读任务。实际归还仍以完成令牌为准 |
| `--aref-schedule` | 分配逻辑级，标记 `aref.stages = 2` 和 `aref.prefetch = 1`，检查预取不依赖后一级 |
| `--aref-optimize` | 顺序组合以上转换，前后均校验协议 |

三次迭代的理想排程如下。阶段 0 和阶段 1 在同一逻辑时刻可重叠，时间列只描述依赖关系。

| 逻辑时刻 | 阶段 0 | 阶段 1 |
| --- | --- | --- |
| 0 | 预取第 0 代 | — |
| 1 | 预取第 1 代 | 计算第 0 代 |
| 2 | 预取第 2 代 | 计算第 1 代 |
| 3 | — | 计算第 2 代 |

ARef 保留一份结构化循环体和逻辑级属性。同步展开始终按原始迭代顺序执行，展开后的 `memref.dealloc` 保留原位置。设备规划器重建静态 GEMM，选择物理分块、槽位、常驻策略和同步协议，生成前导、稳态与尾声。B 常驻的前提包括设备输入快照及 SPM 容量校验。即使 A/B 共享逻辑发布，物理的 DMA 完成和矩阵读取完成仍需分别证明。实际重叠和速度需要在板上测量。

`tests/ARef/shared.mlir` 展示循环外分配的共享缓冲如何保留回边。`tests/ARef/unrolled.mlir` 展示两个展开的 K 面板如何交换 A/B 暂存区。二者都可直接作为 `bdl.py` 的输入。后一个例子中，相同的物理暂存区在两次乘加时扮演不同角色，只有从 B 参数读取的搬运才可复用。

## Triton 算法复用与新前端接入

参考 Triton 仓库的 `third_party/nvidia/lib/Dialect/NVWS/Transforms/`。历史分支 `aref_auto_ws` 的 `ff67854c6872` 中，`ArefOptimize.cpp` 提供相同消费者下的通道合并思路。主线快照 `20016b874e91` 的 `InsertAref.cpp`、`AssignStagePhase.cpp` 和 `LowerAref.cpp` 分别提供生产者与消费者划分、循环代际分析和向具体同步实现映射的参考。

Buddy 按 MemRef 存储、结构化循环和完成令牌重新实现这些分析。构建无需链接 Triton、NVVM 或 GPU 方言。GPU warp 分区、共享内存布局、屏障与张量内存操作留在原后端。未来 TTIR 前端可先将 dot、load、store 和 mask 还原为有明确布局、边界与生命周期的 Tile IR，经现有 Contract v1 校验后复用这一入口。当前尚无直接解析 TTIR 的功能。

扩展到新算子时，先在 `midend/lib/Analysis/ARefGemm.cpp` 旁添加独立语义识别，再在 `midend/lib/Conversion/ConvertContractToARef/` 中定义生产者、消费者和跨迭代依赖。只有能够证明同步展开等价、最后读取完成和设备资源约束的候选才应进入目标路径。
