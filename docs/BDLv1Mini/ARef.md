# 从 Tile IR 到 ARef V3 多发射口顺序流

Kernel Contract v1 描述由同步程序恢复的任务和内容版本。`--convert-contract-to-aref` 在静态列表调度后，直接输出内嵌[严格顺序抽象机器](ARefMachine.md)的 `aref.program machine(...)`，并按硬件发射口显式分流为 `aref.with @dma`、`aref.with @rvm` 和 `aref.with @rvv`。跨流同步完全由带类型的四态逻辑通道（`put.enter`/`put.exit`、`modify.enter`/`modify.exit`、`get.enter`/`get.exit`）承载，随后由 [BDL 映射](Wavefront.md)折叠到共享 E6 发射口、物理槽位和 Event 握手。

## 查看中间表示

在仓库根目录执行以下命令。样例的 K 循环有三次迭代，足以观察双缓冲第一次覆写前后的跨流依赖与原地累加交接。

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
```

改用 `gemm.mlir` 可以从普通二维 `linalg.matmul` 开始。用 `relu.mlir` 观察 `@dma`、`@rvm`、`@rvv` 三条顺序流之间的 `modify.enter` 累加器交接、转置 B、K 尾块及有符号 ReLU。用 `zero.mlir` 查看在 `@rvm` 上原地零填充初值。统一工具会保留逐阶段 IR 和验证结果。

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

## 分流语法与四态通道协议

`!aref.ref<Depth x memref<...>>` 标识固定深度的逻辑通道槽组，`!aref.lease<read|write|modify>` 是特定槽与代际的局部借用权限，`!aref.token` 表示当前发射口流内的异步任务完成。令牌与租约均严格局部于单条 `aref.with` 流，不可跨流引用。可执行的双读者和两代复用样例位于 `tests/ARef/readers.mlir`。

```mlir
func.func @handoff(%c_in: memref<32x32xi32>, %d_out: memref<32x32xi32>) {
  aref.program machine({
    engines = {dma = "copy", rvv = "vector"},
    resources = {
      copy = {num_units = 1 : i64, num_issuers = 1 : i64, latency = 4 : i64, rate = 32 : i64},
      vector = {num_units = 1 : i64, num_issuers = 1 : i64, latency = 1 : i64, rate = 8 : i64}
    }
  }) {
    %acc = aref.create {aref.role = "ACC"} : <1 x memref<32x32xi32>>
    aref.with @dma {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %w, %buf = aref.put.enter %acc[%c0] gen %c0 : <1 x memref<32x32xi32>>
      %ld = aref.copy %c_in to %buf after(%w : !aref.lease<write>) : memref<32x32xi32> to memref<32x32xi32>
      aref.put.exit %w after[%ld]

      %r, %out_buf = aref.get.enter %acc[%c0] gen %c1 : <1 x memref<32x32xi32>>
      %st = aref.copy %out_buf to %d_out after(%r : !aref.lease<read>) : memref<32x32xi32> to memref<32x32xi32>
      aref.get.exit %r after[%st]
      aref.wait[%st]
    }
    aref.with @rvv {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %z = arith.constant 0 : i32
      %m, %vbuf = aref.modify.enter %acc[%c0] gen %c0 -> %c1 : <1 x memref<32x32xi32>>
      %ex = aref.execute after(%m : !aref.lease<modify>) {
        linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>],
                        iterator_types = ["parallel", "parallel"]}
          outs(%vbuf : memref<32x32xi32>) {
        ^bb0(%x: i32):
          %y = arith.maxsi %x, %z : i32
          linalg.yield %y : i32
        }
      }
      aref.modify.exit %m after[%ex]
    }
    aref.destroy %acc : <1 x memref<32x32xi32>>
  }
  return
}
```

每个物理槽经历 `Empty → Producing → Full → Consuming → Empty`，并支持独占 `Full(g)` 槽上的原地代际升级 `Full(g) → Producing(g') → Full(g')`：

- `put.enter` 阻塞当前发射口直至目标槽为 `Empty`，进入 `Producing(g)` 并签发 `!aref.lease<write>`；`put.exit` 登记写完成回调，后台写任务完成后发布为 `Full(g)`。
- `modify.enter` 等待单读者独占槽到达 `Full(g_from)`，原地切入 `Producing(g_to)`（`g_to > g_from`）并签发 `!aref.lease<modify>`；`modify.exit` 在原地累加或 ReLU 完成后发布为 `Full(g_to)`。这使 `@dma → @rvm → @rvv → @dma` 的累加器跨流交接无需无类型信号量。
- `get.enter` 阻塞直至匹配代际达到 `Full`/`Consuming`，签发 `!aref.lease<read>`；`get.exit` 登记该读者的完成回调。下一代 `put.enter` 必须等到声明的全部读者均归还、槽回到 `Empty`。即使两名读者之间暂时没有活跃读取，槽仍保持 `Consuming`。
- `aref.wait` 仅阻塞当前发射口的程序计数器（PC），直到列出的本地 `!aref.token` 完成；其他发射口可独立向前推进。
- `--aref-verify` 执行三层校验：（1）机器属性、引擎能力、通道创建/销毁平衡与单发射口唯一性；（2）单流内租约生命周期、完成令牌回边与退出排空；（3）与机器延迟无关的跨流四态协议、外部别名 happens-before 冲突、未发布切片越界与死锁检测。诊断测试位于 `tests/ARef/invalid.mlir` 与 `tests/ARef/dealloc.mlir`。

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

`--bdl-map` 直接模拟并投影已排程的 `aref.program`，用 `bdl.mapped_from` 摘要把完整的 `aref.program`（含内嵌机器配置与各流指令序）与 `bdl.plan` 加密绑定。具体映射见[跨块流水](Wavefront.md)。模板无法保留的额外内部 `aref.wait` 或跨搬运令牌边会触发诊断，这类图仍可在 ARef 层验证与仿真。

## Triton 算法复用与新前端接入

参考 Triton 仓库的 `third_party/nvidia/lib/Dialect/NVWS/Transforms/`。历史分支 `aref_auto_ws` 的 `ff67854c6872` 中，`ArefOptimize.cpp` 提供相同消费者下的通道合并思路。主线快照 `20016b874e91` 的 `InsertAref.cpp`、`AssignStagePhase.cpp` 和 `LowerAref.cpp` 分别提供生产者与消费者划分、循环代际分析和向具体同步实现映射的参考。

Buddy 按 MemRef 存储、结构化循环和完成令牌重新实现这些分析。构建无需链接 Triton、NVVM 或 GPU 方言。GPU warp 分区、共享内存布局、屏障与张量内存操作留在原后端。未来 TTIR 前端可先将 dot、load、store 和 mask 还原为有明确布局、边界与生命周期的 Tile IR，经现有 Contract v1 校验后复用这一入口。当前尚无直接解析 TTIR 的功能。

扩展到新算子时，先在 `midend/lib/Analysis/ARefGemm.cpp` 旁添加独立语义识别，再在 `midend/lib/Conversion/ConvertContractToARef/` 中定义生产者、消费者和跨迭代依赖。只有能够证明同步展开等价、最后读取完成和设备资源约束的候选才应进入目标路径。
