# ARef 优化与验证

本轮参照 Triton 的 ARef 通道合并、生产者与消费者分区和软件流水展开机制，在 Buddy 的严格顺序 issuer 与 BDL Event 模型上实现可选优化。关键路径分配、BDL 提交位置和离线候选选择采用本地策略。算术保持有符号 INT8 乘法、原始 K 顺序和 INT32 低 32 位累加，ReLU 仍在完整归约后执行。可选优化开关默认保持 `legacy` 或关闭。专用 `@storer` 写回流是生成器的默认分流方式。

## Triton 设计来源

以下路径相对于 Triton 仓库，核对版本为 `20016b874e911b3ceaae826dc492e24b44f53dd6`。

| 本轮功能 | 上游源码与符号 | 采用与适配 |
| --- | --- | --- |
| A/B 通道合并 | `third_party/nvidia/lib/Dialect/NVWS/Transforms/LowerAref.cpp` 的 `combineArefs`、`createCombinedArefOps` | 采用元组通道合并，限定于私有相邻 A/B，并保留本地完成次数语义 |
| issuer 分配 | `lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionScheduling.cpp` 的 `initialPartitionAssignment`、`mergePartitions` | 借鉴生产者与消费者分区，针对本地 issuer 实现负载分配和候选回放 |
| 结构化软件流水 | `lib/Dialect/TritonGPU/Transforms/Pipeliner/PipelineExpander.cpp` 的 `emitPrologue`、`createKernel`、`emitEpilogue` | 采用预热、稳定循环与收尾结构，只匹配规范静态循环 |
| BDL 提交位置 | `lib/Dialect/TritonGPU/Transforms/Pipeliner/TMAStoresPipeline.cpp` 的 `pipelineTMAStores` 提供异步传输流水设计参照 | 提交位置和候选枚举针对 BDL Event、描述符和 SPM 实现 |

本轮未引入 GPU 的 TMA、TMEM、WGMMA/MMAv5、warp 数与布局分配，也未实现通用 modulo scheduling 或动态循环 predication。现有 stage/phase 环形屏障分配继续复用。

## 独立开关

| 开关 | 作用 | 当前适用范围 |
| --- | --- | --- |
| `--convert-contract-to-aref="partition=auto"` | 根据关键路径与资源负载尝试 issuer 分配，再回放最终顺序流 | 多 issuer 的列表调度，候选严格更快时采用 |
| `--aref-sw-pipeline` | 保留软件流水 pass 调用入口 | 当前生成的 loader/storer 分流程序保持原样 |
| `--aref-combine` | 把符合条件的独立 A、B 通道合并成 AB 元组通道 | 同深度、同生产者、同消费者、对应代相邻、单个 MMA 消费 |
| `--bdl-map="sw-pipeline=early"` | 将重叠传递到 BDL 实际指令序 | 支持 `off`、`early`、`middle`、`late`，`--bdl-plan` 也支持 |

`bdl.py` 提供同名逻辑开关，以及 `--partition legacy|auto` 和 `--sw-pipeline off|early|middle|late|auto`。逻辑流水化和物理流水化可以独立启用。物理 `auto` 对同一份 ARef 枚举四个候选，通过指令级离线模型选择周期最小者，平局优先 `off`。候选与选择保存在 `sw_pipeline_candidates.json`，其中标注 `offline_estimate=true` 和 `board_run=false`。选择不会使用本次 SystemC 或 FPGA 测量反向拟合。

显式的独立传输位置选项已经控制相同的物理位置，因此与非 `off` 的 `--sw-pipeline` 组合会得到诊断。单独使用物理开关保留原来的 `bdl-plan` 或 `bdl-map` 路径。逻辑优化开关会启用调度路径。

单独使用逻辑优化开关时，未指定的逻辑策略采用 `both`，并由 `bdl-map` 投影到物理层。即使某个 pass 保持输入原样，这个路径选择也可能改变相对于未调度 `bdl-plan` 的设备代码。比较某项优化时，应在基线和候选两侧显式指定相同的 `--pipeline`、逻辑块和其他调度参数。本轮设备对比遵循这一约束。

## 各项保证与限制

### 合并 A/B 通道

合并保留两条 DMA 和它们的原有顺序。`put.exit` 带两个 `dma_load` 完成项，因此 Full 屏障计数为 2。单个 MMA 消费这一对输入，`get.exit` 带一个 `rvm_mma`，Empty 屏障计数为 1。验证器检查同一通道同一流各代的完成数一致，并在屏障降级前检查元组 DMA/MMA 的完成数。

广播、多消费者、单边驻留、不同深度、不同完成类型、已经显式分配 stage 的通道保持原样。合并减少控制节点，现有零控制开销模型中的周期可以保持相同。BDL 原本已用 E0 汇合 A/B，因此逻辑合并也可能保持 BIN 完全相同。

### 自动 issuer 分配

列表调度、流构造和通道实例化使用相同的 owner 表。同一 ACC 归约链固定在一个 matrix issuer。共享输入的生产者保持唯一，候选重新构造相关通道。`@loader` 与 `@storer` 各自从本类发射口中选择 owner，共享同一 copy 执行资源。

`auto` 保留 legacy 候选，并对新的完整 IR 进行验证和严格流内顺序回放。只有候选合法且 makespan 严格下降才采用。串行、单 issuer 和超过 2048 个块面板任务的结构化路径保持原分配。抽象机器中的改善需要经过 BDL 映射后重新验证。

### 结构化循环与物理流水化

生成器把输入搬运与输出写回分成 `@loader` 和 `@storer`。各流通过通道的 Empty / Full 生命周期同步，写回完成后由 `@storer` 归还输出槽位。`window` 继续选择列表路径的输出上下文数量和输入共享组大小，不生成额外的写回窗口等待。

`--aref-sw-pipeline` 保留原匹配器和命令行入口，以兼容已有编译脚本。当前匹配器针对同一流内的 load/store 循环，不处理分开的 loader/storer，因此默认拆流程序保持原样。BDL 物理流水选项继续独立生效。

物理层对于块内流水把首面板 DMA 放到 C DMA 之后、等待 C 完成之前。对于跨块流水，`early`、`middle`、`late` 选择在首面板第 1、向上取整的中点、最后一条 MMA 之后提交上一块的 ReLU 与写回。完整 Event 握手、描述符和存储生命周期仍由 BDL 验证器检查。串行、单槽和空 K 保留原序。

## 使用

```bash
python3 examples/BDLv1Mini/tools/bdl.py \
  --shape 16 16 96 --relu \
  --logical-tile-m 16 --logical-tile-n 16 --panel-k 32 \
  --pipeline intra --tile-m 16 --tile-n 16 --tile-k 32 \
  --mode double-buffer --no-reuse \
  --partition auto --aref-sw-pipeline --aref-combine --sw-pipeline auto \
  --check-c --queue-limits 0 1 3 --timing-v2 \
  -o build/aref-optimized
```

直接使用 pass 的推荐顺序如下。

```bash
build/bin/buddy-opt build/aref-panels/contract.mlir \
  --convert-contract-to-aref="pipeline=both partition=auto" \
  --aref-sw-pipeline --aref-combine --aref-verify \
  -o build/aref-panels/optimized.mlir
build/bin/buddy-opt build/aref-panels/optimized.mlir \
  --aref-assign-stage-phase --aref-verify --aref-lower --aref-verify \
  -o build/aref-panels/lowered.mlir
build/bin/buddy-opt build/aref-panels/optimized.mlir \
  --bdl-map="sw-pipeline=early" --bdl-plan-verify --bdl-emit --bdl-verify \
  -o build/aref-panels/optimized.bdl.mlir
```

## 分层验收

主机检查包括原始输入、Tile、Contract、独立 ARef 回放、BDL 队列限制 0/1/3、生成 C 的 HAL 自测和设备 BIN 解释。IR 执行、独立 ARef 回放和 BDL 队列模型采用相同的主机随机数组，逐元素比较整数结果并记录参考输出哈希。HAL 自测和 BIN 解释采用设备自测的固定输入模式，以独立标量参考检查输出和保护区。回归覆盖 KN/NK/strided、三种初始化、ReLU、零维度、尾块、depth/window、多 issuer、共享输入和非法协议。

结构化路径的面板编号也在本轮修复。旧模拟器按缺少输出维度的输入坐标累计面板号，跨输出块时未归零。新逻辑使用程序内逻辑 K 偏移建立编号。生成的 ARef 和算术不变，测试覆盖 2048/2049 边界和长 K。

### 当前 FPGA 流程

2026 年 12 月 28 日起按用户要求使用 FPGA performance 服务。当前目标为 Patch15，硬件提交 `ab6f32dc3c7197d5bdaea222f6b02d3d8a9e7b79`，时钟为 18,432,000 Hz。基线和候选均使用匹配的 Patch15 runtime、UART 时钟和相同交叉编译器重新构建，再检查主机输入配置、主机参考输出哈希及 BIN 身份。

本轮基线和候选的主机验证均使用 `--seed 42`。该 seed 用于主机 `gemm.inputs` 的随机数组生成，不会传入设备 ABI。`device.selftest_config` 传递形状、布局、初始化和 ReLU 等配置，板端 `runtime/selftest.c` 采用相同的固定有符号 A/B 模式，并在启用 C 初始化时覆盖 INT32 两端边界值。板端执行后以独立标量参考逐元素检查低 32 位累加和有符号 ReLU 结果，同时验证保护区。主机参考输出 SHA256 与板端 `matched`、guards 检查分别记录，FPGA 自测输入由设备代码构造。

`aref_fpga_benchmark.py` 对每个用例在同一块兼容板卡上按 A B A B 执行两对样本。默认 UART 采集时间为 60 秒，使用 UART-only UHD，不导出波形。以下命令从环境变量读取服务地址、用户全名拼音和板卡标识，运行前应设置 `FPGA_ENDPOINT`、`FPGA_SUBMITTER` 和 `FPGA_BOARD`。

```bash
python3 examples/BDLv1Mini/tools/aref_fpga_benchmark.py \
  --baseline-root build/aref-port-evidence/fpga/baseline \
  --candidate-root build/aref-port-evidence/fpga/candidate \
  --output build/aref-port-evidence/fpga-new \
  --endpoint "$FPGA_ENDPOINT" --submitter "$FPGA_SUBMITTER" \
  --board "$FPGA_BOARD" --release ra-hl28-patch15 \
  --hardware-commit ab6f32dc3c7197d5bdaea222f6b02d3d8a9e7b79 \
  --clock-hz 18432000
```

每次保留上传参数、任务记录、实际硬件身份、UART 和服务归档的 BIN，并核对归档 BIN 的 SHA256。任务完成状态和程序正确性分别检查。程序必须输出完整 `BDL BOOT` 和唯一的 `BDL PASS`，其中 `matched` 与期望输出数相同、`guards=pass`，并包含有效 `cycles`，同时不得出现 FAIL、TRAP 或不匹配。

UART 归档可能提示终止报告未确认或输出可能不完整。该警告原样保留，并继续单独核查完整 PASS 行，不据任务完成状态声称终止报告已确认。性能值采用 UART 报告的 `mcycle`，排队时间、采集秒数和主机秒数单独记录。

### SystemC 历史入口

本轮早期采用 Patch18、20,275,200 Hz 的 SystemC 测量，已于 2026 年 12 月 28 日按用户要求停止。`examples/BDLv1Mini/tools/aref_port_benchmark.py` 和既有原始数据保留为历史入口，本轮不再执行该流程。已完成及未完成样本见[实验记录](ARefOptimizationResults.md)，其周期与 Patch15 FPGA 分开统计。

原始结果必须保留。中断或失败不能计入成功样本，也不能覆盖。BIN 未改变的用例属于对照。本轮稳定改善的经验判据要求 BIN 改变、候选最慢样本仍快于基线最快样本，且均值差超过最大组内极差。每侧仅两次重复，不能据此证明统计显著性或排除组间漂移，结论限定于已测输入和硬件。最终数据见[本轮实验记录](ARefOptimizationResults.md)。
