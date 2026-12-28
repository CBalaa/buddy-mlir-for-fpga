# ARef 优化实验记录

实验日期为 2026 年 12 月 27 日至 28 日。基线为 Buddy 提交 `47c3e94a8863b73aa948b8263ce83f64dbdc4f2c`，参照 Triton 提交 `20016b874e911b3ceaae826dc492e24b44f53dd6` 的设计。基线工具在改动前重新构建并独立保存。候选来自本轮工作区，所有优化保持可选。

## 结果性质

- 数值检查采用逐位一致标准。乘加与归约顺序保持不变。
- ARef ticks、BDL 指令模型估算、SystemC UART 周期和 FPGA UART 周期分别记录。
- 离线候选文件中的 `board_run=false` 表示候选选择未采用板端测量。板端结果单独归档。
- 2026 年 12 月 28 日按用户要求停止 SystemC，后续设备验证改用 FPGA performance 服务。
- 所有性能结论限定于已测输入与对应硬件，默认选项保持不变。

## 主机与编译器

完整 `ninja -C build check-buddy` 通过。前两次运行均为示例集 245 项通过、2 项不支持，回归集 613 项通过、4 项不支持。加入 FPGA 工具的离线回归后，第三次完整运行得到示例集 245 项通过、2 项不支持，回归集 614 项通过、4 项不支持。

首次完整运行在 `VIRDialect/vector-saxpy-fixed.mlir` 遇到偶发计时文本失败。50 对基线/候选交替复跑中分别出现 8/5 次相同失败，生成 IR 在 100 次运行中完全相同。原因是微秒分辨率计时可能输出 `0`，测试要求带小数点。该记录保留，未修改无关测试。随后完整运行通过。

| 验证项 | 结果 |
| --- | --- |
| issuer 分配的主机扩展集 | 116/116 逐位一致，40 项抽象 makespan 下降，76 项持平，零回退 |
| `legacy` 行为 | 首批 52 项 IR 与冻结基线逐字节相同 |
| 合并机制 | 三面板例的控制节点从 43 降到 31，抽象周期保持 2318 |
| 长循环面板修复 | 四个大用例共 2304/2304 输出一致，8197 条 MMA 回放成功 |
| 端到端长循环组合 | 2×2×1025、NK、原地 C/D、ReLU，2050 条 MMA 和 14380 个任务回放成功 |
| 最终候选与测量镜像 | 四组 BIN 和主机参考输出哈希均相同 |
| 当前驱动重建冻结基线 | 四组 BIN 和主机参考输出哈希均与原基线相同 |

issuer 分配的一个例子为 97×97×65、NK、独立 C、ReLU、`order=mn`、复用开启，copy/matrix 各两个 unit 和 issuer。抽象 makespan 为 2666 → 2412，下降 9.53%。这组数字仅说明多 issuer 模型的调度效果。

长循环组合的理想 makespan 为 16412 → 16408。第二块 C/A0/B0 的 issue 从 8204/8205/8206 提前到 8195/8201/8202，越过第一块 store 的 8203。这个用例物理层因 depth 1 回退为串行，生成 C 与 BDL 估算保持相同。

大规模独立 Python 回放峰值内存约 16.3 GiB，常规 lit 中改用 C++ 功能回放及面板覆盖断言，两个较小共享输入用例仍使用独立 Python 回放。完整大规模回放的原始记录保留。

## 已停止的 SystemC 实验

固定 Patch18 Fast v1.1.0，模型硬件提交 `ccffc6bc657b874e7b87e9eb368d3ad31f19a5ab`，时钟为 20,275,200 Hz。每个模型八条计算线程，不同用例使用独立 CPU 集。基线和候选的主机验证均使用 `--seed 42`，交叉编译器及 `-fno-jump-tables` 包装器保持一致。设备程序由 `runtime/selftest.c` 生成固定输入，未接收主机随机种子。测量范围为设备程序及尾部同步的 UART `mcycle`，启动、自测输入构造和主机秒数不作为加速指标。

候选使用 `--partition auto --aref-combine --sw-pipeline auto`。最终再增加 `--aref-sw-pipeline` 重建四组，BIN 均与被测候选相同。这四个较短输入未触发结构化长 K pass。默认机器为单 issuer，因此本次设备周期变化主要来自物理指令调度。

| 用例 | M×N×K | 物理块 | 逻辑策略 | 复用 |
| --- | --- | --- | --- | --- |
| serial | 16×16×32 | 16×16×32 | serial | 开 |
| relu | 16×16×96 + ReLU | 16×16×32 | intra | 关 |
| multi | 64×64×96 | 32×32×32 | both | 关 |
| reuse | 64×64×128 | 32×32×128 | both | 开 |

原计划每个用例运行 A B A B。2026 年 12 月 28 日 10 时 45 分按用户要求停止监控及续跑，保留以下有效样本。multi 和 reuse 未完成两对测量，不给出稳定性结论。

| 用例 | 基线有效样本 | 候选有效样本 | 观测变化 | 组内极差 A / B | 判定 |
| --- | --- | --- | --- | --- | --- |
| serial | 912、912 | 912、912 | 0% | 0 / 0 | 相同 BIN 对照，持平 |
| relu | 4958、4958 | 4867、4867 | 下降 1.835% | 0 / 0 | 已测输入稳定改善 |
| multi | 5873，仅一次 | 5923，仅一次 | 首对增加 0.851% | 不统计 | 保留回退，重复性未验证 |
| reuse | 5366，仅一次 | 无 | 无法比较 | 不统计 | 未完成 |

multi 的第二次基线和 reuse 的第一次候选在运行中被停止，其余未开始样本未再执行。中断样本均不计入成功样本。更早一批缺失 `result.json` 的四个原始目录已归档，即使 UART 中已有 PASS，也不计入成功样本。

multi 的提前写回使交叉编译后的栈帧从 192 增至 224 字节，既有动态指令轨迹中的栈访存由 77 增至 93 次。离线 plan 和 dump 分别预计节省 3、10 周期，首对 SystemC 实测增加 50 周期。额外标量访存是回退的候选原因，现有日志无法将差值唯一归因于 spill、取指或事件交互。该回退保留，物理 `auto` 继续采用离线估算，默认保持 `off`。

## FPGA 验证

后续设备验证使用用户指定的 performance 服务。服务当前公布的 worker 为 Patch15，硬件提交 `ab6f32dc3c7197d5bdaea222f6b02d3d8a9e7b79`，时钟为 18,432,000 Hz。两侧镜像按相同 Patch15 runtime 和 UART 时钟重新构建，保持相同交叉编译器及各项调度参数。两侧主机验证采用相同 `--seed 42`，设备自测采用相同固定输入模式。上述 Patch18 SystemC 周期仅作为历史记录，不参与 FPGA 的 A/B 统计。

四组用例继续采用上表中的形状与调度参数。每组在同一块兼容板卡上依次执行 A B A B，每侧两次。上传模式采用 UART-only UHD，保留提交元数据、任务状态、实际硬件身份、UART 与服务归档的 BIN。每次均核对上传与归档 BIN 的 SHA256，并要求完整 `BDL BOOT`、唯一的 `BDL PASS matched=… guards=pass cycles=…` 和匹配数量正确。任务状态完成与程序正确性分别验证。

主机与设备使用各自的测试数据。主机 `gemm.inputs` 以 seed 42 生成随机 A/B/C，并注入有符号边界值，文中的输出 SHA256 来自主机参考结果。`device.selftest_config` 只传递形状、布局、初始化和 ReLU 等 ABI 配置，不传递 seed 或主机数组。板端 `runtime/selftest.c` 按下标生成固定有符号 A/B 模式，启用 C 初始化时包含 `INT32_MAX`、`INT32_MIN` 和其他固定值。执行后用独立标量实现逐元素计算参考值，按低 32 位累加语义和可选有符号 ReLU 检查输出，并验证保护区。因此 FPGA 自测覆盖固定输入，主机随机数组的覆盖来自主机验证。

首两次手工上传的原始 `request.json` 描述包含 `seed42`。这些历史描述保持原样，其中的 seed 仅对应主机验证配置，不能据此认定上传的设备程序运行主机随机数组。后续判读以编译产物、设备输入生成代码和本节说明为准。

四组均已完成同板 A B A B，周期汇总如下。变化率按候选均值相对基线均值计算，负值表示周期减少。

| 用例 | 基线两次 | 候选两次 | 均值 A → B | 周期变化 | 组内极差 A / B | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| serial | 1181、1175 | 1177、1173 | 1178 → 1175 | −0.255% | 6 / 4 | 相同 BIN 对照，无编译优化加速结论 |
| relu | 5181、5217 | 4964、4958 | 5199 → 4961 | −4.578% | 36 / 6 | 已测输入稳定改善 |
| multi | 6074、6074 | 6162、6164 | 6074 → 6163 | +1.465% | 0 / 2 | 已测输入稳定回退 |
| reuse | 6166、6187 | 6199、6200 | 6176.5 → 6199.5 | +0.372% | 21 / 1 | 相同 BIN 对照，观测变化不归因于编译优化 |

16 份任务记录、实际硬件、归档 BIN 和 UART 已逐份复核。各样本均通过独立标量逐元素校验和保护区检查，同组使用四个独立任务并按服务序号递增执行。UART 均保留终止报告未确认的归档提示，完整 BOOT/PASS 行已单独检查，未声称该提示已消除。

relu 的均值降低 238 周期，候选最慢样本 4964 快于基线最快样本 5181，差值超过最大组内极差 36，满足本轮稳定改善标准。serial 的 BIN 相同，均值差 3 周期也小于基线极差 6，不作为编译优化收益。reuse 的 BIN 也相同，但两次标为候选的样本均值增加 23 周期，略高于最大组内极差 21。这个对照显示组间漂移可能超过两次重复所见的组内波动，因此不能仅凭组内极差排除环境或运行状态影响。

multi 的候选最小值 6162 高于基线最大值 6074，均值增加 89 周期，超过最大组内极差 2，构成本轮已测输入的稳定回退。离线 `auto` 为该用例选择 `early`，其计划估算节省 3 周期，板端结果未兑现该估算。离线候选选择不能保证板端改善，物理流水化默认继续保持 `off`。前述栈访存增加提供解释线索，当前证据仍不足以唯一归因。

本轮稳定改善的经验判据要求 BIN 改变、候选最慢样本快于基线最快样本，且均值差超过最大组内极差。每侧仅重复两次，这些判据未构成统计显著性检验，也不保证跨输入改善。表中的稳定改善与回退均限定于本轮样本和当前 Patch15 硬件，环境影响尚无法完全排除。完整数据见 `fpga/runs/results.json`。

## 机制证据

| 用例 | V2 dump 估算 A → B | dump 指令数 A → B | BIN 是否改变 |
| --- | --- | --- | --- |
| serial | 270 → 270 | 105 → 105 | 否 |
| relu | 578 → 565 | 431 → 431 | 是 |
| multi | 3105 → 3095 | 888 → 892 | 是 |
| reuse | 3293 → 3293 | 798 → 798 | 否 |

ReLU 用例把第一对输入 DMA 提交移到等待 C 之前。multi 用例把上一块写回位置从首面板第 4 条 MMA 后移到第 1 条后，`retire_at` 为 4 → 1。DMA 字节、MMA 数和同步数在四组 A/B 之间都相同。serial 与 reuse 的 BIN 完全相同，作为回归对照。

物理 `auto` 的选择依据为 plan 模型。四组的 off/early/middle/late 估算分别为 254/254/254/254、553/544/544/544、2964/2961/2961/2964、3144/3144/3144/3144，选择为 off/early/early/off。dump 模型考虑实际 RV64 指令，数值与 plan 模型分开记录。

## 原始证据与复现

原始数据位于忽略目录 `build/aref-port-evidence/`，不会写回外部模拟器或历史资料。

- `baseline/baseline.json` 保存基线提交、完整编译命令、工具哈希和模型身份。
- `baseline/`、`candidate/` 保存各阶段 MLIR、C、ELF、BIN、反汇编、逐位检查与时间线。
- `final-candidate/comparison.json`、`baseline-recheck/comparison.json` 保存镜像一致性复核。
- `partition*.json` 保存多 issuer 扩展集的逐例结果。
- `long-panel-*.log` 保存长循环边界与独立回放。
- `integration-long*` 保存长循环组合检查。
- `systemc/` 保存每次命令、硬件锁、BIN、模型日志、UART 和 `result.json`。
- `systemc/interrupted/` 保留早期中断记录。
- `systemc/stopped-by-user.json`、`systemc/stopped-processes.json` 保存停止原因、已完成样本和被停止进程。
- `multi-regression-analysis.txt` 保存 multi 首对回退与标量访存分析。
- `fpga/build-commands.json`、`fpga/build-*.log` 和 `fpga/{baseline,candidate}/` 保存 Patch15 重建命令、日志与镜像。
- `fpga/runs/inputs.json` 保存板卡、硬件、工作负载及各编译产物身份，`fpga/runs/results.json` 保存完整组的周期汇总。
- `fpga/runs/{case}/{index}-{variant}/` 保存每次上传参数、提交响应、任务记录、状态历史、归档 BIN、UART 与验证摘要。
- `fpga/runner-audit.txt`、`fpga/runner-mock-final.log`、`fpga/runner-lit-final.log` 保存工具独立审查与离线测试。
- `fpga/runner-format.log`、`fpga/all-files-format.log` 保存相关格式检查。
- `fpga/docs-raw-audit-first-three.json` 保存前三组 12 份原始样本的阶段性只读复核，`fpga/final-audit.json` 保存全部 16 份样本的最终离线复核。
- `fpga/final-review.txt` 保存独立的全样本复核，`fpga/final-format.log` 保存收尾格式检查。
- `check-buddy-final.log`、`check-buddy-verified.log`、`check-buddy-fpga.log` 保存三次完整测试通过记录。
- `review-status.txt`、`sw-pipeline-status.txt` 和 `benchmark-audit.txt` 保存独立审查与专项验证结果。

复现入口和验收标准见 [ARef 优化与验证](ARefOptimizations.md)。
