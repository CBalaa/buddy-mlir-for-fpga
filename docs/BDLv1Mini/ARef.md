# 从 Tile IR 到 Triton 风格 ARef 多发射口顺序流

Kernel Contract v1 描述由同步程序恢复的任务和内容版本。`--convert-contract-to-aref` 在静态列表调度后，直接输出内嵌[严格顺序抽象机器](ARefMachine.md)的 `aref.program machine(...)`，并按硬件发射口显式分流为 `aref.with @loader`、`aref.with @rvm`、可选的 `aref.with @rvv` 与专用写回流 `aref.with @storer`。跨流同步对标上游 Triton `NVWS`（Blackwell `SM100` `nvws.aref` + `TMEM` 累加器模型），由显式多缓冲存储上的 `aref.create`、`put.enter`/`put.exit`、`get.enter`/`get.exit`、`aref.buffer` 及硬件完成属性 `#aref.async_op<...>` 承载；既可经 `--aref-assign-stage-phase` 与 `--aref-lower` 降级为奇偶相位环形屏障（`!aref.barrier<S>`），也可由 [BDL 映射](Wavefront.md)折叠到共享 E6 发射口、物理槽位和 Event 握手。

可选的通道合并、issuer 分配和循环流水化见 [ARef 优化与验证](ARefOptimizations.md)。

## 查看中间表示

在仓库根目录执行以下命令。样例的 K 循环有三次迭代，足以观察双缓冲第一次覆写前后的跨流依赖、无 `aref.wait` 的原生算子流以及向环形屏障的降级结果。

```bash
opt=build/bin/buddy-opt
out=build/aref-panels
mkdir -p "$out"
"$opt" examples/BDLv1Mini/gemm/panels.mlir --aref-tile-gemm \
  --kernel-contract-annotate --kernel-contract-verify -o "$out/contract.mlir"
"$opt" "$out/contract.mlir" \
  --convert-contract-to-aref="pipeline=both order=nm" --aref-verify \
  -o "$out/aref.mlir"
"$opt" "$out/aref.mlir" --aref-simulate="check-functional=true" \
  --aref-print-schedule -o /dev/null 2>"$out/ideal_schedule.json"
"$opt" "$out/aref.mlir" --aref-assign-stage-phase --aref-verify \
  --aref-lower --aref-verify -o "$out/aref.lowered.mlir"
```

改用 `gemm.mlir` 可以从普通二维 `linalg.matmul` 开始。用 `relu.mlir` 观察 `@loader`、`@rvm`、`@rvv`、`@storer` 四类顺序流之间的 `C → ACC → D → DDR` 跨流通道交接、转置 B、K 尾块及有符号 ReLU。用 `zero.mlir` 查看在 `@rvm` 上通过 `put.enter → linalg.fill → aref.buffer → put.exit` 初始化累加器。统一工具会保留逐阶段 IR 和验证结果。

```bash
python3 examples/BDLv1Mini/tools/bdl.py examples/BDLv1Mini/gemm/relu.mlir \
  --pipeline both --check-c -o build/aref-relu
```

`bdl.py` 将原始输入、Tile IR 与 Contract 分别编译到主机执行，同时通过独立顺序回放器校验 ARef 轨迹，再验证物理映射与设备程序。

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
  --check-c -o build/bdl-grid196
```

网格转换限定为 `[M 块数,N 块数,1]`、无内部调用者、入口 ABI 声明 `args_disjoint = true` 的原地累加 GEMM。识别器按 `contract.program` 的角色和维度恢复 PID，验证每个程序的源偏移、物理步长、私有分配、有效切片、填充、K 方向覆盖和输出分区。可选的 `scf.if` 必须恰好选中末尾 M 块，两臂具有相同来源和计算语义。网格入口目前要求完整的 N 和 K 块。普通二维入口允许三个方向均有尾块。

证明成立后，转换保留 `contract.producer`、访问与计算来源，把原网格记为 `aref.source_grid`，重建一个有秩的整矩阵入口和新的 v1 内容版本。旧作用域和版本号不能沿用。为独立验证这一步，`--aref-wrap-grid-host` 生成 `kernel.grid.host.mlir`，外层显式枚举 PID，实际执行原始分支、循环和尾块写回。`validation.json` 中的 `host.input.grid_launch` 记录该检查。重新编译已经恢复为整矩阵的 Contract 时，来源标记不会触发二次网格启动。

## 分流语法与 Triton 风格环形通道协议

`!aref.ref<memref<S x ...> (, memref<S x ...>)*>` 将一个或多个共享前导级数维度 `S` 的多缓冲 `memref.alloc`/`memref.alloca` 封装为异步环形通道；`!aref.token` 仅作为编译期配对句柄，将同一条流内的 `enter`、`aref.buffer` 与 `exit`（含跨 `scf.for`/`scf.if` 携带的累加器句柄）静态关联，在 `--aref-lower` 后完全消除。生成的 GEMM 中，`@loader` 只把 DDR 输入搬入局部缓冲，`@storer` 只把最终结果搬回 DDR。`@rvm` 可以复制 C 到 ACC 并执行矩阵计算，`@rvv` 执行可选后处理。同一条顺序流不混合 DMA 与 MMA。流内直接书写原生的 `memref.copy`、`linalg.fill`、`linalg.matmul` 与 `linalg.generic`，无需包装算子或显式 `wait`。可执行的双消费者广播、单槽两轮复用及 `AB` 捆绑降级样例位于 `tests/ARef/readers.mlir` 与 `tests/ARef/lower-aref.mlir`。

```mlir
func.func @handoff(%c_in: memref<32x32xi32>, %d_out: memref<32x32xi32>) {
  aref.program machine({
    engines = {loader = "copy", storer = "copy", rvv = "vector"},
    resources = {
      copy = {num_units = 1 : i64, num_issuers = 1 : i64, num_storers = 1 : i64, latency = 4 : i64, rate = 32 : i64},
      vector = {num_units = 1 : i64, num_issuers = 1 : i64, latency = 1 : i64, rate = 8 : i64}
    }
  }) {
    %buf_c = memref.alloc() : memref<1x32x32xi32>
    %buf_d = memref.alloc() : memref<1x32x32xi32>
    %ch_c = aref.create %buf_c {aref.role = "C"} : <memref<1x32x32xi32>>
    %ch_d = aref.create %buf_d {aref.role = "D"} : <memref<1x32x32xi32>>

    aref.with @loader {
      %c_slot, %wtok = aref.put.enter %ch_c : <memref<1x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %c_in, %c_slot : memref<32x32xi32> to memref<32x32xi32>
      aref.put.exit %ch_c, %wtok [#aref.async_op<dma_load>] : <memref<1x32x32xi32>>
    }

    aref.with @storer {
      %d_slot, %rtok = aref.get.enter %ch_d : <memref<1x32x32xi32>> -> memref<32x32xi32>, !aref.token
      memref.copy %d_slot, %d_out : memref<32x32xi32> to memref<32x32xi32>
      aref.get.exit %ch_d, %rtok [#aref.async_op<dma_store>] : <memref<1x32x32xi32>>
    }

    aref.with @rvv {
      %z = arith.constant 0 : i32
      %src, %gtok = aref.get.enter %ch_c : <memref<1x32x32xi32>> -> memref<32x32xi32>, !aref.token
      %dst, %ptok = aref.put.enter %ch_d : <memref<1x32x32xi32>> -> memref<32x32xi32>, !aref.token
      linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                       affine_map<(i, j) -> (i, j)>],
                      iterator_types = ["parallel", "parallel"]}
        ins(%src : memref<32x32xi32>) outs(%dst : memref<32x32xi32>) {
      ^bb0(%x: i32, %out: i32):
        %y = arith.maxsi %x, %z : i32
        linalg.yield %y : i32
      }
      aref.get.exit %ch_c, %gtok [#aref.async_op<rvv>] : <memref<1x32x32xi32>>
      aref.put.exit %ch_d, %ptok [#aref.async_op<rvv>] : <memref<1x32x32xi32>>
    }
  }
  return
}
```

`@loader[i]` 和 `@storer[j]` 各有独立的 PC 与 FIFO，索引分别从零开始。`copy.num_issuers` 配置输入流数量，`copy.num_storers` 配置写回流数量，默认写回流数为 1。两类发射口共享 `copy.num_units` 指定的执行单元，拆流不会增加 DMA 执行带宽。

ARef 若在 `@loader` 或其输入引擎别名中写回 DDR，`--aref-verify` 会拒绝并提示重新生成或拆流。迁移时应把输出通道的 `get.enter`、SPM 到 DDR 的 `memref.copy` 和 `get.exit [dma_store]` 一起移到 `@storer`。旧机器配置省略 `num_storers` 时会自动补为 1。

滚动窗口需要等待较早输出的写回时，生成器在 `@loader` 和 `@rvm` 中插入 `aref.wait_store %out, %generation`。它等待该输出通道零基编号 `generation` 对应的 DMA 写回完成，只阻塞所在发射口，不领取槽位，也不增加消费者。普通槽位复用仍由原有的 `put.enter` / `get.exit` 保障。该操作把独立写回流完成后的窗口约束显式传给其他流。可选的 `window(W)` 记录同一输出通道上的窗口距离，默认值为 1。列表生成路径每条 lane 有自己的输出通道，距离为 1，结构化路径共用输出通道，距离为有效窗口大小。该参数帮助 BDL 验证标准窗口依赖，实际等待对象仍由 `generation` 指定。屏障降级后使用独立的 store-completion 计数，每槽记录已完成的零基代号，初值为 -1。等待条件是完成代号不小于目标代号，避免较晚观察者漏掉一次奇偶相位翻转。原有 Empty / Full 屏障继续使用奇偶相位。

每个 `S` 级环形通道对应一组 `Empty[0..S-1]` 与 `Full[0..S-1]` 奇偶相位屏障（初始相位均为 `1`）：

- `put.enter` 阻塞当前发射口直至当前环形级的 `Empty[stage]` 到达期望奇偶相位，返回降维后的槽位视图与 `!aref.token`；`put.exit [#aref.async_op<...>]` 将 `Full[stage]` 的到达绑定到对应引擎的硬件完成机制（`dma_load`、`rvm_mma` 或 `rvv`）。
- 跨 K 循环或跨输出块复用的驻留槽（如 `@rvm` 独占的 `ACC` 累加器，对标 Blackwell `TMEM`，或同一窗口条带内共享的 `A`/`B` 面板）在首处打开 `put.enter` 或 `get.enter`，在循环体或后续乘加中通过 `aref.buffer %ch, %tok` 重新获取同一活跃级的视图，最后统一执行一次 `put.exit` / `get.exit`。
- `get.enter` 阻塞当前发射口直至 `Full[stage]` 翻转到期望相位；`get.exit [#aref.async_op<...>]` 在对应读取引擎完成后向 `Empty[stage]` 到达。多条消费者流同时订阅同一通道时，`--aref-lower` 自动按消费者流数推导 `Empty` 屏障的 `arrivalCount`，而 `Full` 屏障的 `arrivalCount` 由 `put.exit` 上的 `async_ops` 条目数自动决定。
- `--aref-assign-stage-phase` 按 Triton `AssignStagePhase` 规则为生产者（初值 `stage = S - 1, phase = 0`）与消费者（初值 `stage = S - 1, phase = 1`）自动插入环形步进与跨 `scf.for`/`scf.if` 的 `(stage, phase)` 迭代参数，使第 0 轮 `put.enter` 直接命中初始相位 `1` 而无需预热分支；`--aref-lower` 进一步将通道操作降级为 `aref.init_barrier`、`aref.wait_barrier`、`memref.subview` 与 `aref.arrive_barrier`。
- `--aref-verify` 执行三层校验：（1）机器属性、引擎能力、底层多缓冲唯一归属与单生产者流划分不变式；（2）单流内 `!aref.token` 配对、只读 `get` 与可写 `put` 边界、退出后悬垂访问拒绝及 `#aref.async_op` 引擎兼容性；（3）与机器延迟无关的跨流环形屏障协议、外部别名竞态与死锁检测。诊断测试位于 `tests/ARef/invalid.mlir` 与 `tests/ARef/dealloc.mlir`。

## 静态列表调度与物理映射

`--convert-contract-to-aref` 在一个 Pass 内完成 Contract 验证、分块任务图构建、面向严格顺序发射口的静态列表调度与分流 MLIR 生成：

| 转换选项 | 含义 |
| --- | --- |
| `pipeline=serial\|intra\|inter\|both` | 控制同块 K 面板预取与跨输出块滚动窗口交错（默认 `both`） |
| `order=nm\|mn\|auto` | 输出网格遍历次序，`auto` 自动选择复用输入元素更多的条带 |
| `tile-m`, `tile-n`, `panel-k` | 逻辑输出分块与 K 面板宽度（默认 `32`, `32`, `256`） |
| `depth`, `window` | 每条通道链的输入缓冲槽数（默认 `2`）与并发活跃输出块窗口（默认 `4`） |
| `reuse=true\|false` | 是否在同一条带窗口内用多读者通道共享 B（`nm`）或 A（`mn`） |
| `machine=<path>` | 指定严格顺序抽象机器 JSON，资源拓扑与代价会完整内嵌到 `aref.program` |

在 `panels.mlir` 中，`depth=2` 允许第 1 代搬运在槽 1 上与槽 0 的第 0 代矩阵任务重叠；第 2 代复用槽 0 时自动等待第 0 代的 `get.exit` 完成回调。对于源 Contract 中跨循环迭代复用的外部共享暂存区，转换器会自动将对应通道深度收敛为 `1`，防止提前覆写。超大规模网格或超长 K 归约会自动生成结构化的外层 Tile / 内层 K `scf.for` 循环以保持 IR 紧凑。详见 [任务图测试](../../tests/ARef/graph.py)、[shared.mlir](../../tests/ARef/shared.mlir) 与 [unrolled.mlir](../../tests/ARef/unrolled.mlir)。

`--bdl-map` 直接模拟并投影已排程的 `aref.program`，用 `bdl.mapped_from` 摘要把完整的 `aref.program`（含内嵌机器配置与各流指令序）与 `bdl.plan` 加密绑定。具体映射见[跨块流水](Wavefront.md)。生成器的标准写回窗口等待由 BDL 现有物理槽位与写回排程实现。额外的手写等待只有在能够证明其依赖也被物理模板保留时才允许映射。模板无法保留的 `#aref.async_op<none>` 立即发布、流内私有暂存缓冲或非 GEMM 伪同步通道会触发诊断，这类图仍可在 ARef 层验证与仿真。

## Triton 算法复用与新前端接入

参考 Triton 仓库的 `third_party/nvidia/lib/Dialect/NVWS/`（`NVWSOps.td`、`InsertAref.cpp`、`InsertTmemAref.cpp`、`AssignStagePhase.cpp` 与 `LowerAref.cpp`）。Buddy 直接对齐 `NVWS` 的 `aref.create` / `put.enter` / `put.exit` / `get.enter` / `get.exit` / `aref.buffer` 原语、`#aref.async_op<...>` 完成语义以及奇偶相位环形屏障降级流水线（`--aref-assign-stage-phase` → `--aref-lower`），并以 `aref.with @loader/@rvm/@rvv/@storer` 表达异构按序发射口分流。构建无需链接 Triton、NVVM 或 GPU 方言。未来 TTIR 前端可先将 dot、load、store 和 mask 还原为有明确布局、边界与生命周期的 Tile IR，经现有 Contract v1 校验后复用这一入口。当前尚无直接解析 TTIR 的功能。

扩展到新算子时，先在 `midend/lib/Analysis/ARefGemm.cpp` 旁添加独立语义识别，再在 `midend/lib/Conversion/ConvertContractToARef/` 中定义生产者、消费者和跨迭代依赖。只有能够证明同步展开等价、最后读取完成和设备资源约束的候选才应进入目标路径。
