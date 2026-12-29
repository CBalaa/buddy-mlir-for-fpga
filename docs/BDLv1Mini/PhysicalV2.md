# BDL 物理机器模型 V2

V2 用已经验证过的发射顺序估算时间。ARef 仍然只调度任务和通道，不计普通标量指令。BDL 负责选择物理资源、检查依赖和生成设备代码。V2 在这些步骤之后运行，窗口、队列和时延参数不会传回规划器、验证器或功能仿真器。即使某个等待后面的一笔 DMA 在模型中能提前完成，**等待的生产者仍须在等待前提交**。

## 使用

在仓库根目录运行以下命令。第一组沿用原有流水选项，输出理想调度、原物理时序和 V2 指令时序。第二组只观察普通计划，保留原来的 `--bdl-plan` 路径。

```bash
tools=examples/BDLv1Mini/tools
out=build/bdl-timing
python3 "$tools/bdl.py" --shape 256 256 256 --layout nk --initial separate \
  --pipeline both --order nm --mode double-buffer --event-consumer rvv \
  --defer-drain --timing-v2 -o "$out/gemm"
python3 "$tools/bdl.py" --shape 17 19 33 --relu --timing-v2 -o "$out/relu"
python3 "$tools/physical_timeline.py" "$out/gemm/physical_v2.json" \
  -o "$out/gemm/timeline.trace.json.gz"
```

- `--timing` 和 `--physical-machine` 保持原义。`--timing-v2` 单独使用时不启用理想时序对比，因此 `ideal_cycles` 和 `mapping_efficiency` 为空。显式指定 `--pipeline` 或 `--timing` 时，两项分别为 ARef makespan 和它与 V2 周期之比。该比值受两层各自的成本、分块、补齐、数据复用和资源数影响，不是硬件利用率。
- `--physical-machine-v2 FILE` 启用 V2，覆盖[默认值](../../examples/BDLv1Mini/machines/bdl-v2.json)。可只写一个字段，例如 `{"drain_on_arrive":true}`。参数名、类型、容量和回执阶段会被检查。
- 加 `--reference "$REFERENCE" --check-c --check-bin` 可在[离线设备构建](../../examples/BDLv1Mini/tools/device.py)成功后自动使用本次生成的 `kernel.dump` 和实际 SPM 引擎基址。无参考包时不会读取旧反汇编。
- `physical_v2.json` 含配置、动态指令、物理槽的各代生命周期及指标。`physical_v2_metrics.json` 与 `validation.json` 的 `physical_v2` 一致。原 `physical_schedule.json` 与 `mapping.json` 仍由旧模型生成。V2 轨迹大小与实际执行的指令数成正比，生成和读取时需容纳完整轨迹。
- 用 Perfetto 打开压缩的跟踪文件。每个显示微秒代表一个离线估算周期。轨道包含 E6 两个发射位置、在途指令数、发射停顿、执行端口和等待。单击一条 MMA 可看到端口释放 `port_free` 和结果可读 `finish` 两个时间。

也可独立回放一个已经验证的计划。下例基址适用于重配置了引擎窗口的 Patch15 参考包，其他镜像使用其 `validation.json` 中的 `device.spm_base`。

```bash
python3 "$tools/physical_machine.py" "$out/gemm/plan.json" -o "$out/plan.trace.json"
# 仅在已构建设备镜像时运行
python3 "$tools/physical_machine.py" "$out/gemm/plan.json" \
  --dump "$out/gemm/kernel.dump" --spm-base 0xa00000 -o "$out/dump.trace.json"
```

## 时间轴和依赖

[指令展开](../../examples/BDLv1Mini/tools/physical_stream.py)保留动态任务号、物理 Tile 坐标、计划位置和操作数。计划估算包含 HAL 中的矩阵配置、DMA 配置和启动、事件协议、每组最多 8 个 i32 的 RVV ReLU。只有反汇编回放才计入寄存器分配、地址计算、循环分支及标量访存等实际指令。回放先验证完整的 `bdl_program` 与计划一致，再按动态控制流输出 PC、编码和标量操作数。启动、描述符安装和计时外壳不在此函数内。两种路径都核对 MMA 数、DMA 字节数和同步数。

[指令时序](../../examples/BDLv1Mini/tools/physical_machine.py)以 0 为起点，区间左闭右开。每个 `sequence` 对应一条动态指令。

| 字段 | 离线模型中的含义 |
| --- | --- |
| `issue`, `accept` | E6 按程序顺序发射，入口有空位才发射。默认同拍接收 |
| `decode`, `dispatch` | RVV 进入译码结果队列的时点，以及各引擎向后端派发的时点 |
| `start`, `finish` | 取得端口、满足寄存器和 Bank 约束后执行，直至结果或访存完成 |
| `completed`, `retire` | 向 E6 返回指令回执，按顺序释放窗口位置。两者均不能证明异步读写完成 |
| `event_time` | 生产者发布到达的时点，或等待所需的最后一个到达可见的时点。清除、绑定、解绑记本操作生效时间 |
| `covers_through` | Arrive 覆盖的最后一条本引擎数据指令序号。其后发射的工作不延长此事件 |
| `stalls`, `resource_delays` | 前者记录实际推迟 E6 发射的原因，后者记录本条指令在执行单元内部等待的原因 |

**跨面板流水的回执限制**　旧模型不支持 `--panel-pipeline overlap`。V2 在计划和反汇编两种输入下都将本地 `v.load`、`v.store` 的 `completed` 设为 `finish`，没有模拟 CSR `0x804=0` 在二级译码接纳时向 E6 返回回执的行为。因此 V2 无法估算提前回执对后续矩阵发令的影响。当前早回执候选的周期验收以 [FPGA 复测](PanelPipeline.md#fpga-复测)中完整内核调用的 `mcycle` 为准。

例如 `m.wfe E0` 派发后可以先返回回执。等待 E0 时，后面的 `m.load` 可被接收，尚不能派发。此时最老未回执的 Load 占用一个窗口位置，更年轻、已经返回回执的标量指令仍占位置，直至连续前缀可以退休。WFE 解除后才能开始该 Load。相同序号的 `completed` 可以远早于 `finish`。

完整内核检查 64 个 Event ID 的代际、绑定、提交、计数、同端口清除、确认、解绑及重绑顺序。探针可用 `simulate_stream(..., arrivals={0: [2000]})` 描述独立 Host 已安排的外部到达，截取握手的一部分。输入流可以描述不同等待端口和间隔插入的操作。当前[生产计划和验证器](Plan.md)仍使用整份计划统一的消费端和连续握手。DMA 配置与启动仅在回放时拆分，配置不会自动前移。

[Buffer 跟踪](../../examples/BDLv1Mini/tools/physical_buffers.py)按物理槽和代际记录首次生产发射、最后写完成、第一位读者开始、最后读完成，对应 `Producing → Full → Consuming → Empty`。驻留 B 的所有矩阵读者共同占用一代。ReLU 的 D 在原地更新期间保持占用，`intermediate` 另记 RVM 到 RVV 的交接。对照 `ready_event_arrival`、`consumer_observed_ready`、`release_event_arrival` 和 `producer_observed_release` 可区分数据实际完成、事件到达与获得复用证明。栅栏或合并排空没有对应数据的独立到达时间，缺少证明时观察值为空并在 `notes` 解释。所有时间均为估算，安全性依赖 BDL 验证的协议。

## Patch15 的证据和假设

手册依据包括 E6 核配置、Ztt 第 2.8 和 3.8 节、矩阵栅栏语义、矩阵 `AICB_INGRESS_COUNT`、向量 `VIB_STATUS` 和 `DECODER_STATUS`。表中列出未能由手册和实验唯一确定的部分。

| 机制 | 默认处理 | 依据与限制 |
| --- | --- | --- |
| E6 | 顺序双发射，16 条推进窗口 | 双发射为核配置。16 来自等待期间的直线序列，含最老未回执指令，不能据此确定 ROB 深度或分支代价 |
| RVM | 入口 16，读写和 MMA 分端口，跟踪 M 与 Acc 的 RAW、WAR、WAW | 等待后入口实测 16 条 Load。后端访存、计算队列分别取 8、16，均为估计。每个引擎默认每拍派发一条 |
| 回执 | 矩阵数据指令在派发后、DMA 在接收后各加一拍 | 可试 `matrix_completed` 为 `dispatch/start/finish` 和 `dma_completed` 为 `accept/dispatch/start/finish`。选 finish 时直接用完成时点。矩阵 CSR 和向量查询依赖序列按强同步估算 |
| 矩阵加载 | 32 B/拍，读端口释放后的附加时延 `matrix_load_tail` 默认为 0 | [可选 13 拍配置](../../examples/BDLv1Mini/machines/bdl-v2-load13.json)将寄存器就绪和前缀完成推迟 13 拍，保持读端口和 Bank 的占用时长。旧波形支持这一假设，仍需单独标定 |
| 矩阵计算 | 512 MAC/拍，16×16×32 MMA 占端口 16 拍，结果至少 36 拍后可读 | 同一 Acc 的依赖链与四 Acc 轮换实测支持区分延迟与吞吐。寄存器读取占用到 MMA 端口释放为止 |
| 矩阵到达 | 前缀完成才发布，默认允许后续独立操作派发 | 两组等长换序支持此选择。设 `drain_on_arrive` 可测试串行假设。WFE 和向量到达保守阻塞本端后续派发 |
| RVV | 16 项 VIB，4 项译码结果队列，独立 LSU 与 ALU | 实测区分寄存器运算与访存。未回执矩阵指令限制向量访存。向量等待后的连续访存间插入向量 ALU，可限制下一组访存。具体握手位置未知 |
| DMA 与 SPM | 读写方向分开，入口及每方向在途量各取 4，32 B/拍，启动 4 拍 | 同向第二笔请求的接收时间未知。按指令覆盖区间独占一个 64 KiB Bank，包含 DMA 启动，未模拟逐拍仲裁 |
| 其他 | Event 传播 1 拍，标量指令通常 1 拍 | 未标定取指、缓存、分支预测、全部配对规则及各配置寄存器的提交代价 |

给 `bdl.py` 或 `sweep.py` 增加 `--physical-machine-v2 examples/BDLv1Mini/machines/bdl-v2-load13.json` 可复核该假设。加载的 `port_free` 和 `finish` 分离时，Buffer 生命周期保守追踪到 `finish`。模型参数不影响生成的机器码。新一组 256³ 反汇编回放与实板对照见[宽块 GEMM](WideGemm.md)。

`unit_utilization` 用端口占用时间除以总周期，`e6_issue_utilization` 用指令数除以发射宽度与总周期的乘积。`arrive_pending` 表示没有阻止后续派发的前缀等待。`metrics.stalls` 还汇总引擎内延迟。引擎并发时，这些时间有重叠，不能相加得到总耗时，也不能当成可直接节省的周期。

## 离线核验实测归档

常规 lit 使用自带短序列和合成归档。下列命令另外需要本地实验包，读取原始 UART、参数、哈希、BIN 和反汇编，不提交设备任务。输出目录应在输入归档之外。

```bash
tools=examples/BDLv1Mini/tools
out=build/bdl-v2-validation
mkdir -p "$out"
python3 "$tools/patch15_probes.py" build/board-e6-cross-issue \
  --compressed build/board-e6-v2 --vector build/board-e6-v2 \
  --strict -o "$out/regression.json"
python3 "$tools/patch15_arrive.py" build/board-e6-v2 --edge edge5 \
  -o "$out/arrival.json"
python3 "$tools/patch15_compare.py" build/board-1222-map256 \
  --all --traces "$out/traces" -o "$out/compare.json"
```

- [跨引擎回归](../../examples/BDLv1Mini/tools/patch15_probes.py)比较触发前可见的矩阵接收、派发、访存、CPU 回执、队列占用、事件与标记。只在受控区间比较 RVV 译码结果队列。自然 DMA 生产者错过等待窗口的样本单列。未见完成不能证明未发射。禁止用 Host 和 Device 的不同起点相减。
- [Arrive 回放](../../examples/BDLv1Mini/tools/patch15_arrive.py)用各组三次 Device 测量的中位数比较等长换序。估计仅覆盖计时主体，公共标记写的开销没有建模。
- [256³ 对照](../../examples/BDLv1Mini/tools/patch15_compare.py)按两个 mcycle 读数之间的成功路径回放，包含外壳。网站库使用[独立解码器](../../examples/BDLv1Mini/tools/patch15_library.py)，逐条核对归档 BIN。限定于已测的 INT8 库、遍历表和调用约定。与 `bdl.py` 单独计 `bdl_program` 的口径有区别。

### 2026-12-22 的回归基线

跨引擎实验 2,622 次，44 次未取得指定观察窗口，另外 2,578 次的观测字段全部匹配。其中 924 次比较了 RVV 译码队列占用。部分实验用于建立模型，不能作为独立预测精度。另有 189 次 Arrive 定时。移动到达指令的周期差平均绝对误差在 #49955 和 #50010 分别为 0 和 4.33 拍，强制阻塞后续派发时为 202.78 和 51.92 拍。额外插入全栅栏的代价仍明显低估。

| 256³ GEMM | UART 实测周期 | V2 完整调用估算 | 估算误差 | 稳态 Arrive 与对应 Wait 之间的 MMA |
| --- | ---: | ---: | ---: | ---: |
| RVM 原序 | 80,314 | 65,666 | −18.24% | 0 |
| RVV 代理 | 65,625 | 57,477 | −12.42% | 0 |
| RVV 延后 E2 | 59,541 | 53,752 | −9.72% | 1 |
| 网站算子库 | 44,417 | 43,308 | −2.50% | 24 |

这四份是同一硬件版本的既有 GEMM 实测，RVV 指事件消费端，均无 ReLU。每份执行 2,048 条 MMA。口径、预热、其余四份实测及 V1 对照见[跨块流水](Wavefront.md#256³-实板对照)。V2 能区分八份样本的快慢顺序，仍低估每份绝对周期。将窗口增至 32 导致 306 次跨引擎回归失配，但不改变表中四个估算值。推进窗口是重要的发射限制，现有证据不足以将跨块差距归因于窗口大小。

### 跨块调度的预测误差

[单面板 GEMM 的十份新实测](IndependentTransfers.md#256³-实板验证)用于检验上述模型的泛化。默认 V2 对十份完整调用都低估，平均绝对误差 7,313 周期，平均绝对百分比误差 12.16%。模型估算最低的两槽候选 #50474 在实板上比三槽 #50473 多 3,417 周期。V2 适合筛选多个候选，最终排序仍需板测。

- 在三槽双 Acc 交错模板内，E2 间隔由 1 改到 24，V2 估算减少 86 周期，首笔实测减少 8,280 周期。
- 保持间隔 24 并合并输入事件，估算减少 19 周期，首笔实测减少 2,289 周期。
- 将矩阵回执时点从 dispatch 改到 start 并保留 Bank 竞争，平均绝对百分比误差降到 6.23%，仍会把 #50474 排在 #50473 前面。仅凭完整调用的总周期不能定位回执阶段、事件握手开销或队列重叠程度。这里保留原模型和所有完成证明。
