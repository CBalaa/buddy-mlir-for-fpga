# Buddy-MLIR 的 ARef 流水与 BDLv1-mini 后端

本目录介绍如何从静态 INT8 GEMM 生成单核 E6 自检镜像，在主机验证数值和发射顺序，并比较分块、复用与同步方案。先用 [65×19×257 的融合示例](../../examples/BDLv1Mini/gemm/relu.mlir) 跑通路径。它同时触发 M、N、K 尾块、B 常驻、独立 C 和 D、INT32 溢出与 RVV ReLU。

## 先比较四种流水

从仓库根目录运行下列命令，在浏览器中打开 `build/bdl-compare/comparison.html`。每一行都能进入两份离线交互时间线。可以对照同一输入上的理想调度和 E6 发射后各引擎的实际模拟执行区间。本示例关闭两层复用，固定四组的输入流量。详见[四策略验证报告](PipelineValidation.md)。

```bash
ninja -C build buddy-opt buddy-translate
python3 examples/BDLv1Mini/tools/compare.py --shape 64 64 768 --relu \
  --no-reuse --no-resident -o build/bdl-compare
```

| `--pipeline` | 同块下一 K 面板预取 | 跨块预取、后处理及写回交错 |
| --- | --- | --- |
| `serial` | 关 | 关 |
| `intra` | 开 | 关 |
| `inter` | 关 | 开 |
| `both` | 开 | 开 |

`bdl.py` 指定 `--pipeline` 即启用 v2 的调度、映射、数值回放和时序报告。单独指定 `--timing`、逻辑分块、窗口、遍历、共享或机器配置时，默认策略为 `both`。不指定这些选项时保留 v1 的物理规划入口。独立调用 `--aref-schedule` 默认生成 `both`。物理 `--mode` 选择同步协议，显式 `--mode serial` 或 `--depth 1` 会限制并行度。以 `mapping.json` 的 `actual` 为准。

## 运行一次完整编译

在仓库根目录执行。先按 [Buddy 构建说明](../../README.md) 准备好 LLVM、MLIR、Clang 和 Buddy 的 Ninja 构建目录。普通离线验证使用 Buddy 的 Python 3.12 环境、NumPy、主机 C 编译器和 LLVM 构建中的 `mlir-opt`、`mlir-translate`、`clang`、`libmlir_c_runner_utils`。镜像回放另需 C++17 和 [交叉工具链](Device.md)。

```bash
ninja -C build buddy-opt buddy-translate
tools=examples/BDLv1Mini/tools
src=examples/BDLv1Mini/gemm/relu.mlir
out=build/bdl-relu
python3 "$tools/bdl.py" "$src" --pipeline both --check-passes --check-c -o "$out"
python3 "$tools/inspect_plan.py" "$out/plan.json" --html "$out/plan.html"
```

成功时能看到 `matched=1235` 和 `host_checks=10`。打开 `plan.html` 可查看单个输出块的操作顺序。用 `--m-tile 1` 查看第二个 M 块省下的 B 搬运。每次运行使用一个独立的输出目录，便于比较不同选项。非默认构建位置可用 `--build` 和 `--llvm` 指定。

要同时得到 ELF、BIN、反汇编和从启动到串口结果的回放记录，将环境变量 `BDL_OFFLINE` 设为 `BDLv1-mini-离线资料` 的根目录，执行以下命令。

```bash
ref="$BDL_OFFLINE/site/assets/kernels/gemm-int8-acc-int32-512x512x512-m64-three-slot-handoff-source.zip"
python3 examples/BDLv1Mini/tools/bdl.py examples/BDLv1Mini/gemm/relu.mlir \
  --pipeline both --check-passes --check-c --reference "$ref" --check-bin -o build/bdl-relu
```

**Patch15 双核平台**需将上面的 `ref` 换为 `"$BDL_OFFLINE/site/assets/patch15-int16/unified-p15r102.zip"`，请先核对[启动布局](Device.md#选择启动布局)。建议第一次上板只执行一次 MMA。按 [设备启动条件](Device.md#上板条件与同步假设) 检查内存映射和串口。程序会用到裸机物理内存，运行前需确认该区域可由自检程序独占。

```bash
python3 examples/BDLv1Mini/tools/bdl.py --shape 16 16 32 \
  --tile-m 16 --tile-n 16 --tile-k 32 --mode serial \
  --check-passes --check-c --reference "$ref" --check-bin -o build/bdl-first
```

## 编译路径和产物

| 阶段 | 核心工作 | 输出目录内的文件 |
| --- | --- | --- |
| 同步入口 | 读取 MLIR 或构造静态 GEMM。验证已有 Contract，规范化 K 面板和私有缓冲区 | `kernel.input.mlir`、`kernel.tile.mlir` |
| [Kernel Contract v1](../KernelContract.md) | 记录和核对访问、计算、来源及内容版本 | `kernel.contract.mlir` |
| [ARef](ARef.md) | 建立逻辑通道、代际、读写权限和完成依赖，保留结构化循环与 Linalg 计算体 | `kernel.aref.mlir` |
| ARef 优化 | 整理依赖、合并 A/B 通道、分析 B 复用和读者生命周期、标记两级预取 | `kernel.optimized.mlir` |
| [ARef 理想排程](ARefMachine.md)（v2） | 实例化逻辑切片，调度各资源的任务流，按时间线重放代际和数值 | `kernel.scheduled.mlir`、`task_graph.json`、`ideal_schedule.json`、`ideal_metrics.json`、`ideal_timeline.html` |
| 同步展开 | 分别还原优化前后的执行顺序，重新校验 Contract 并在主机运行 | `kernel.aref.sync.mlir`、`kernel.optimized.sync.mlir` |
| [规划与验证](Plan.md) | 选择物理 M/N/K 分块，分配 SPM、寄存器、描述符和 Event，检查单发射顺序和排空 | `kernel.planned.mlir`、`plan.json` |
| 低层 BDL | 将计划实例化为 DMA、Event、RVM 和 RVV 操作，再次验证实际发射序列 | `kernel.bdl.mlir` |
| [物理时序与映射](Wavefront.md)（v2） | 展开发射顺序，模拟独立队列和共享发射口，按有效区域匹配任务 | `physical_schedule.json`、`physical_metrics.json`、`physical_timeline.html`、`mapping.json` |
| [设备翻译](Device.md) | 根据已发射的操作生成 C，调用 HAL 的 Ztt v0.7、DMA、Event 和 RVV 指令 | `kernel.c` |
| 可选设备构建 | 用 `--reference` 复用离线包中的启动、分页、DMA 和 UART，连接自检程序 | `kernel.elf`、`kernel.bin`、`kernel.dump` |
| [离线验收](PipelineValidation.md) | 对照独立 i64 参考、运行队列仿真、按选项检查 C、机器码和 BIN，记录 SHA-256 | `validation.json` |

同步入口用结构化 K 循环和私有累加器表达完整结果。ARef 在证明分块与别名条件后，按 `--logical-tile-m`、`--logical-tile-n` 和 `--panel-k` 把 M、N、K 迭代放到同一张任务图中。依赖约束每个输出元素按 K 递增累加。不同输出块可以同时推进。调度器只处理任务、状态和等待。

BDL 根据 `--tile-m`、`--tile-n`、`--tile-k` 独立选择物理分块。目标在一个时刻只保留一组活跃的输出累加器。跨块计划能在计算当前块时预取下一块的输入，并让上一块的 RVV 和 DMA 在独立 D 槽上完成。指令交错提供并行机会，实际模拟重叠还取决于队列、握手和工作量。

编译器保留 [BOSCAME 和原有 Contract 路径](../KernelContract.md)。新增 Pass 只在显式调用时生效。ARef 的算法借鉴 Triton 历史 ARef 分支和 NVWS，具体实现使用 Buddy 的 MemRef、SCF 和 Linalg，无需链接 Triton 或更改 LLVM 子模块。

## 支持范围

- 每个模块有一个 GEMM 入口。接受二维静态 MemRef、已经显式切分 K 的程序，以及能证明覆盖和别名条件的 [Contract 网格](ARef.md#转换边界)。示例位于 [examples/BDLv1Mini](../../examples/BDLv1Mini/README.md)。
- A 为行主序 `[M,K]`。B 的物理布局允许 `[K,N]` 和 `[N,K]`。C、D 为行主序 `[M,N]`。普通入口要求输出与 A/B 分离，独立输出也须和 C 分离。原地累加使用同一个 C/D 参数。
- 输入按有符号 INT8 扩展，乘积与初值按模 2³² 累加。ReLU 在最后一次累加回绕后按有符号 INT32 比较。零 K 保留初始化、可选 ReLU 与写回。零 M 或 N 没有设备访存。
- 任何静态尺寸均可包含尾块，实际输入必须能用受支持的地址、描述符和内存窗口表示。默认 ABI 打包输入快照，补零后搬运完整设备块，解包时只写有效区域。自检还需要原始张量和守卫区，合计不得超过 254 MiB 非缓存 DDR。
- 默认采用保守双缓冲。v1 中未通过逻辑预取分析的 K 循环默认串行。可显式选择 `serial`、`double-buffer` 和 `merge-ab-drain`。最后一种仅适用于单 RVM 读者，板上还需确认排空与标量握手。
- 当前入口聚焦单个有符号 INT8 GEMM 及末尾 ReLU。动态形状、浮点、Grouped GEMM、FlashAttention 和 TTIR 直接导入尚未实现。无法证明模式安全时会给出诊断。可保留原同步程序或用 `--lower-aref-to-sync` 展开已验证的 ARef。

## 后续工作入口

| 目的 | 文档 |
| --- | --- |
| 查看通道协议、循环版本、Triton 复用边界 | [ARef 与上层转换](ARef.md) |
| 配置独立发射口、乱序窗口和在途上限 | [ARef 理想机器](ARefMachine.md) |
| 追踪相邻块之间的交接和发射顺序 | [跨块映射](Wavefront.md) |
| 对照 256³ GEMM 实测，复现最后读取重载、逐 Acc 交接和行主序直传 | [32×64 的物理排程](WideGemm.md) |
| 检查 Bank 布局、在途命令、循环证明及调度降级 | [BDL 计划](Plan.md) |
| 在终端或离线网页中定位某个 K 面板 | [发射顺序查看器](Inspect.md) |
| 添加算子、优化、指令或批量比较参数 | [开发者指南](Development.md) |
| 使用独立设备 ABI、运行自检、排查 UART 错误 | [设备与 HAL](Device.md) |
| 在主机从裸机入口执行 BIN | [BIN 回放](Replay.md) |
| 查看 Patch15 实测任务、串口判据与计时边界 | [板级自检](Patch15.md) |
| 复现测试结果并区分板级待测项 | [v2 流水验证](PipelineValidation.md)、[v1 基线](Validation.md) |
