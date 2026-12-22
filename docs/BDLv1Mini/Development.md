# ARef 与 BDLv1-mini 开发者指南

## 找到应修改的层

从 [完整示例](README.md) 生成一次 `build/bdl-relu`。下面的路径相对仓库根目录。先区分 [ARef 理想机器](ARefMachine.md)的任务依赖与 [BDL 物理流水](Wavefront.md)的指令约束。

| 问题 | 入口 | 建议先看的测试 |
| --- | --- | --- |
| 如何识别静态矩阵、布局和尾块 | `midend/lib/Analysis/ARefGemm.cpp`、`ARefGrid.cpp`、`ARefGridHost.cpp` | `tests/BDL/entry.mlir`、`grid.mlir` |
| 如何描述通道和发放读写权限 | `midend/include/Dialect/ARef/ARef.td`、`midend/lib/Dialect/ARef/ARef.cpp` | `tests/ARef/readers.mlir` |
| 哪些操作成为任务、怎样还原同步代码 | `midend/lib/Conversion/ConvertContractToARef/ConvertContractToARef.cpp` | `tests/ARef/gemm.mlir`、`shared.mlir`、`dealloc.mlir` |
| 如何处理并发和循环依赖 | 同目录的 `ARefVerify.cpp`、`ARefOptimize.cpp` | `tests/ARef/invalid.mlir`、`pipeline.mlir`、`unrolled.mlir` |
| 如何实例化多代、多读者和跨输出块共享 | 同目录的 `ARefGraph.cpp` | `tests/ARef/graph.py`、`tests/BDL/aref-replay.py` |
| 如何修改理想机器、调度和时序报告 | 同目录的 `ARefMachine.cpp`、`ARefSchedule.cpp`、`ARefReport.h` | `tests/ARef/machine.cpp`、`schedule-options.py` |
| 如何映射到目标资源与发射流 | `midend/include/Dialect/BDL/BDL.h`、`BDLPlan.h`、`midend/lib/Conversion/LowerARefToBDL/LowerARefToBDL.cpp` | `tests/BDL/default-schedule.mlir`、`resources.mlir` |
| 如何生成及证明发射顺序 | 同一转换目录的 `BDLPlan.cpp` 和独立的 `midend/lib/Dialect/BDL/BDLVerify.cpp` | `tests/BDL/plan.mlir`、`invalid.mlir`、`resident.mlir`、`readers.mlir` |
| 如何核对两种模型的有效工作量和时序 | `examples/BDLv1Mini/tools/` 下的 `aref_replay.py`、`mapping.py`、`physical_timing.py` | `tests/BDL/physical-timing.py`、`cross-tile-plan.mlir` |
| 如何扩展操作和生成 C | `midend/include/Dialect/BDL/BDL.td`、`midend/lib/Dialect/BDL/BDL.cpp`、`midend/lib/Target/BDL/BDLToC.cpp` | `tests/BDL/plan.mlir`、`empty.mlir` |
| 如何打包、提交、检查写回 | `examples/BDLv1Mini/runtime/{tiles,pack,gemm,bdl,board}.h` 和 `selftest.c` | `tests/BDL/device-{pack,abi,execute}.c` |
| 如何检查异步队列、设备程序与指令 | `examples/BDLv1Mini/tools/` 中的 `simulator.py`、`host_device.c`、`device.py`、`device_trace.py`、`replay.cpp` | `tests/BDL/{queue-sim,device-encoding,device-trace,replay,end-to-end}.py` |

`buddy-opt` 注册两个方言和分析、转换 Pass，`buddy-translate` 注册 `--bdl-to-c`。TableGen 文件在 `midend/include/Dialect/` 下，生成头写入构建树。编辑后只需运行 `ninja -C build buddy-opt buddy-translate`。无需修改 LLVM 的 RISC-V 指令定义或重建 Triton。

## 分阶段定位错误

```bash
ex=examples/BDLv1Mini
out=build/bdl-debug
python3 "$ex/tools/bdl.py" "$ex/gemm/panels.mlir" \
  --pipeline both --check-passes --check-c -o "$out"
diff "$out/kernel.contract.mlir" "$out/kernel.scheduled.sync.mlir"
build/bin/buddy-opt "$out/kernel.scheduled.mlir" --aref-schedule-verify -o /dev/null
build/bin/buddy-opt "$out/kernel.planned.mlir" --bdl-plan-verify -o /dev/null
build/bin/buddy-opt "$out/kernel.bdl.mlir" --bdl-verify --bdl-print-plan \
  -o /dev/null 2>"$out/emitted.json"
build/bin/buddy-translate "$out/kernel.bdl.mlir" --bdl-to-c -o "$out/rebuilt.c"
cmp "$out/kernel.c" "$out/rebuilt.c"
python3 "$ex/tools/inspect_plan.py" "$out/plan.json" --expand --panel 1
```

- [ARef 分步命令](ARef.md) 可定位 Contract、协议或同步展开问题。对 `panels.mlir`，上面的 `diff` 应无差异。其他输入允许有名称或元数据差异，最终以语义和逐位对照为准。
- `task_graph.json` 给出分块后的依赖和状态节点。`ideal_schedule.json` 增加发射流、发射时刻与完成时刻。`validation.json` 中的 `aref_replay` 检查按该顺序执行的数值与生命周期。修改发射策略时要同时检查这份结果和同步展开。
- `mapping.json` 关联逻辑和物理任务。对比 `ideal_timeline.html` 与 `physical_timeline.html` 时先看实际采用的策略。`panels.mlir` 只有一个输出块，物理端可将 `both` 收缩为 `intra`。改用 `relu.mlir` 可观察跨块交错。两份时间线都是离线估算。
- 若源入口不受支持，保留原始同步编译路径。若 ARef 验证成功但没有合法设备计划，用 `--lower-aref-to-sync --kernel-contract-verify` 得到可继续降低的普通 MLIR。验证失败时应先修复相应程序，禁止去掉验证直接发射。
- `--bdl-print-plan` 输出到标准错误。统一驱动在计划和低层程序各打印一次，比较反序列化后的内容。仿真使用第二份报告。若手动修改过 BDL，须重新校验、打印并翻译，旧的 JSON 无法代表新程序。
- `--queue-limits 0 1 2 3 8` 比较不同的 FIFO 退休条件。0 将完成尽量推迟到等待，正数限制在途命令，并在队列满时施加反压。这些值仅用于测试。计划验证器没有假设硬件 FIFO 的精确深度。
- `--no-host` 跳过主机 LLVM 执行，仍验证计划和功能仿真。主机执行失败时可先排查 `libmlir_c_runner_utils`、堆栈限制与局部分配对齐。原生代码在子进程中运行，子进程失败会使整个验证返回非零。只对可信的输入程序使用原生执行。
- `bdl.py` 先在临时目录执行全部选定检查，成功后发布产物和 `validation.json`。构建失败时原目录可能仍是上次成功结果。不要忽略退出码。用 `artifacts` 中的哈希识别本轮产物。
- `validation.json` 的 `options` 记录请求。物理规划选项为 `null` 时沿用编译器的 `BDLTargetInfo` 和 ARef 分析结果。`plan` 记录资源检查后实际使用的参数。

## 比较逻辑和物理调度

先固定普通分块程序，检查每项优化是如何改变任务图的。下面的命令不显式指定设备模式。

```bash
ex=examples/BDLv1Mini
for passes in none canonicalize combine reuse lifetime schedule combine,schedule all; do
  python3 "$ex/tools/bdl.py" "$ex/gemm/panels.mlir" \
    --passes "$passes" --check-c -o "build/bdl-pass-$passes"
done
```

上述命令使用兼容入口 `--bdl-plan`。对这个带 K 循环的示例，省略 `schedule` 的组合保持串行。`schedule` 生成 v2 理想排程，并在可预取的循环上保留 v1 两级提示，供兼容入口选择保守双缓冲。单独的 `reuse` 仍只标记 B 沿 M 不变。

要让物理规划器读取理想发射顺序，请指定 `--pipeline`。驱动先运行选定的优化，再按请求生成 `kernel.scheduled.mlir` 并调用 `--bdl-map`。下例将逻辑深度提高到 3，保留物理双槽，方便查看映射损失。

```bash
python3 examples/BDLv1Mini/tools/bdl.py --shape 65 35 769 --relu \
  --pipeline both --order nm --logical-depth 3 --tile-window 4 \
  --depth 2 --check-c -o build/bdl-mapping
```

`--reuse` / `--no-reuse` 控制理想图的共享。`--resident` / `--no-resident` 请求目标常驻或关闭常驻，实际采用值见 `plan.json` 的 `resident`。两种策略的区别及跨条带条件见[跨块流水](Wavefront.md)。

然后固定逻辑流水，扫描物理方案。下例生成 1,728 组请求并对去重后的每个低层程序做数值仿真。

```bash
python3 examples/BDLv1Mini/tools/sweep.py \
  --shape 65 33 257 --layout nk --initial separate --relu \
  --tile-m 16 32 64 --tile-n 16 32 64 --tile-k 32 64 128 256 \
  --depth 1 2 --groups 1 2 --banks split compact --resident true false \
  --simulate -o build/bdl-sweep
```

`sweep.csv` 和 `sweep.json` 同时记录请求和实际参数。前缀 `request_` 表示请求，`adjusted` 表示规划器改变了至少一个显式选项。检查 `program_sha256` 可识别相同发射程序。省略 `--mode` 时扫描三种模式。可按以下方式选出不同代价的候选，再用 `bdl.py` 复查。

```bash
python3 - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("build/bdl-sweep/sweep.json").read_text())
rows = {row["program_sha256"]: row for row in data["estimates"]}
for metric in ("dma_bytes", "mma", "sync", "spm_bytes"):
    best = min(rows.values(), key=lambda row: (row[metric], row["bank_conflict_pairs"]))
    print(metric, best[metric], {k: best[k] for k in (
        "mode", "tile_m", "tile_n", "tile_k", "depth", "groups", "banks", "resident")})
PY
```

DMA 字节数包含补零，MMA 是每条 16×16×32 指令的执行次数，SPM 是所需缓冲区容量，`sync` 统计 Event 等待和 RVV fence。`bank_conflict_pairs` 统计可能同时访问同一 Bank 的相邻面板对。不同指标的最小值未必属于同一候选。将板上测得的周期、板级配置、镜像哈希和输入单独保存，离线结果中的 `board_measurements` 保持为空。

## 扫描跨块策略

```bash
python3 examples/BDLv1Mini/tools/sweep.py \
  --shape 17 65 257 --relu --pipeline serial intra inter both \
  --order auto --simulate -o build/bdlv2-sweep
```

带 `--pipeline` 的扫描按逻辑策略分别调度并调用 `--bdl-map`。此时省略 `--mode` 让映射器选择同步协议。用 `request_pipeline` 和 `pipeline` 对照请求和结果，`adjustments` 记录调整项。比较 `ideal_cycles`、`physical_cycles` 和各引擎利用率时，请核对 `comparable`、`reason`、实际分块和搬运量。这里的周期和效率均为离线模型估算。需要定位到具体任务时，用相同参数通过 `bdl.py` 重建[交互时间线](Inspect.md)。

## 检查修改后的计划验证器

`stress.py` 从八个实际发射程序生成单条操作移位的变体。它保留初始配置，将 DMA、矩阵、Event、循环边界或向量操作移动到另一位置，再调用 `--bdl-verify --bdl-print-plan`。每个被接受的程序都要在三种 FIFO 限制下与独立的 i64 结果逐位一致。验证器异常退出、超时、仿真错误和数值错误都将中止检查，并把相关 MLIR 保留在输出目录。

```bash
python3 examples/BDLv1Mini/tools/stress.py --limit 1800 -j8 -o build/bdl-stress
```

`--limit` 控制每个程序最多抽取的移位数量，默认种子为 0。用 `--limit 12` 可先做快速回归。结果见 `stress.json`。该方法能发现验证器放行的错误重排，但不能证明所有被拒绝的排程都无法安全执行。当前模板会有意拒绝超出证明范围的排程。

## 增加功能时的验证顺序

1. **新前端或 TTIR**。先将 load、dot、store、mask、PID 和布局映射到有明确来源及内容版本的同步 Tile IR。用现有 Contract v1 验证。输入有额外副作用或不确定别名时，需证明重排合法或继续同步执行。[ARef 文档](ARef.md#triton-算法复用与新前端接入) 列出了参考实现和不依赖 GPU 的算法边界。
2. **新优化**。给转换增加独立 Pass，运行前后都检查所有发布、借用、归还、等待和回边。在 `bdl.py` 的 `OPTIMIZATIONS` 和组合 Pass 中同时注册。若改写已调度的 ARef，调用 `refreshSchedule` 在原配置下重建排程。加入不同搬运顺序、共享面板和多读者用例，比较优化前后的同步执行与实际任务重放。
3. **新算子**。先提供可验证的 Linalg 计算体和独立数值参考。明确每个消费者的完成点、是否允许原地写及中间结果的存放位置。在设备识别器中从实际 SSA 提取语义。当前 ReLU 示例将 D 留在 Bank 3，RVM 存储排空后 RVV 原地读取、写回和执行 fence，再提交一次 DDR 写回。
4. **新计划或指令**。先在 `BDLTargetInfo` 和 `BDLPlan` 定义能力与表示，再修改调度器。验证器必须独立检查新计划能否从前导进入稳态、在复用后保持不变式、完成尾声并安全返回。同步修改方言、C 翻译、HAL、功能仿真和机器码检查。测试应主动篡改一个地址、计数或指令顺序并要求失败。
5. **新芯片配置**。先核对手册版本和参考包，特别是 SPM 地址冻结、DMA 行数和切片、Event 清除握手、矩阵读取排空、向量视图与栅栏。未知参数采用已能证明的保守排程。按 [验收命令](PipelineValidation.md) 先跑离线回归，再按 [设备说明](Device.md) 在板上分别验证串行、双缓冲、融合和排空合并。
