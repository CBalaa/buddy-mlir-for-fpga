# ARef 严格顺序抽象机器与多发射口模拟

ARef 的抽象机器完全采用**严格按序发射（strictly in-order）**模型，取消动态乱序窗口（`out_of_order`、`issue_policy`、`window_size`）。每个发射口对应一条显式指令流（`aref.with @loader`、`aref.with @rvm`、`aref.with @rvv`、`aref.with @storer` 及多端口下的 `@loader[i]` / `@storer[j]`）和一条按序 FIFO。一条流的队首在 `put.enter` / `get.enter` 等待环形屏障相位翻转或等待流内内存冲突消解时，仅阻塞该发射口自身，其他发射口仍可并发推进；而编译期的静态列表调度器负责在生成每条流的指令序时重排无依赖任务，消除不必要的队首阻塞（Head-of-Line Blocking）。本文所有时间和利用率均为**离线模型估算**。

## 比较四种策略

从仓库根目录运行以下命令。示例将 65×19×257 的 GEMM + ReLU 沿 K 切为 128、128、1。调度时分成三个输出块，每个输出块有独立的累加链。

```bash
opt=build/bin/buddy-opt
out=build/aref-machine
machine=examples/BDLv1Mini/machines/ideal.json
mkdir -p "$out"
"$opt" examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm=panel-k=128 \
  --kernel-contract-annotate --kernel-contract-verify -o "$out/contract.mlir"
for pipeline in serial intra inter both; do
  "$opt" "$out/contract.mlir" \
    "--convert-contract-to-aref=panel-k=128 pipeline=$pipeline depth=2 window=4 machine=$machine" \
    --aref-verify -o "$out/$pipeline.mlir"
  "$opt" "$out/$pipeline.mlir" --aref-simulate="check-functional=true" \
    --aref-print-schedule -o /dev/null 2>"$out/$pipeline.json"
done
```

`--aref-print-schedule`（或 `--aref-simulate="print=true"`）使用独立的多发射口顺序解释器逐条执行 `aref.program` 中的指令流，绝不在模拟期重排指令，并把完整 JSON 写到标准错误。附加 `check-functional=true` 时还会实际执行张量载荷并逐元素跟踪在途读写竞态。以下命令能检查状态变化与各策略指标。

```bash
python3 - <<'PY'
import json
from pathlib import Path

for strategy in ("serial", "intra", "inter", "both"):
    trace = json.loads(Path(f"build/aref-machine/{strategy}.json").read_text())
    metrics = trace["metrics"]
    print(strategy, metrics["makespan"], metrics["utilization"])
for event in trace["states"]:
    if event["readers"] > 1 and event["panel"] == 0:
        print(event["time"], event["buffer"], event["state"], event["remaining"])
PY
```

四种策略复用同一调度器。开关在建图时选择输入深度、输出上下文数量及输入共享范围。

| `pipeline` | 每个输出块的输入深度 | 列表输出上下文数量 | 额外约束 |
| --- | --- | --- | --- |
| `serial` | 1 | 1 | 同块不预取下一 K 面板 |
| `intra` | `depth` | 1 | 同一块的不同 K 面板可重叠 |
| `inter` | 1 | `window` | 同一块下一面板等待当前乘加完成，其他块可以推进 |
| `both`（默认） | `depth` | `window` | 两个方向都允许重叠 |

`serial` 与 `intra` 都只使用一组列表输出上下文，但各发射口仍按各自的通道依赖独立推进。独立的 Storer 可以与下一输出块的输入搬运重叠。带 ReLU 时，RVV 读完 ACC 后即可归还 ACC，下一块的矩阵计算还能与前一块 D 通道的 DDR 写回重叠。直接从 ACC 写回时，下一块仍须等 Storer 归还 ACC 才能使用它。是否重叠由实际缓冲生命周期决定。

`tile-m`、`tile-n` 默认均为 32，`depth` 默认为 2，`window` 默认为 4。它们描述逻辑切片、通道深度和列表生成路径的输出上下文及输入共享组大小。`window` 不引入全局写回等待。结构化循环路径使用紧凑的共享通道，推进距离由通道深度与实际生命周期约束。物理分块、SPM 地址、寄存器和 Event 由 [BDL 规划器](Plan.md) 分配。若要单独观察流水效果，可在四组配置中都加 `reuse=false`，排除跨块输入共享带来的搬运量差异。

上述示例保留默认复用策略。下表是拆出专用写回流后、移除专用写回窗口等待之前记录的历史**离线模型估算**，不代表当前排程。后两行同时受益于 B 面板共享。

| 策略 | 模型周期 | 搬运单元忙碌率 | 矩阵单元忙碌率 | 向量单元忙碌率 |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 2130 | 62.9% | 29.7% | 7.4% |
| `intra` | 1790 | 73.7% | 35.3% | 8.8% |
| `inter` | 1555 | 65.2% | 40.3% | 10.0% |
| `both` | 1374 | 72.6% | 45.6% | 11.4% |

## 从 Contract 到分流顺序程序

[转换与列表调度器](../../midend/lib/Conversion/ConvertContractToARef/ConvertContractToARef.cpp) 对已证明可分块的 GEMM 细化有效的 M、N、K 切片，构建任务与环形通道依赖图，并在编译期按各资源的单元可用时刻执行静态列表调度，生成每个 `(engine, issuer)` 的严格顺序指令流。每个乘加都依赖自己的两份输入并在 `@rvm` 独占的 `ACC` 通道上经 `aref.buffer` 跨 K 面板累加，可选 ReLU 与写回通过 `ACC → D → DDR` 的 `put.enter` / `get.enter` 通道链衔接最终结果。共享 scratch 的深度 1 约束仍然保留。

默认 `order=nm` 先固定 N 再沿 M 遍历，`reuse=true` 允许同一窗口组内的输出块共享一份 B 面板。换成 `order=mn` 可沿 N 共享 A。共享组在条带边界结束，其他活跃输出无需统一排空。输出上下文及输入槽位的复用由各通道的 Empty / Full 生命周期约束。输出槽位由 `@storer` 的 `get.enter → memref.copy → get.exit [dma_store]` 归还，加载流无需领取输出通道。配对的 A/B 通道若只有一个分量可共享，建图时拆成私有和共享两部分，读任务同时获得两份权限。非 GEMM 图保留原有任务粒度及依赖。

`order=auto` 比较两种遍历在每条带的窗口内能省去的有效输入元素数。令 `Mt`、`Nt` 为逻辑块数，`W` 为窗口。沿 N 共享 A 可省 `(Nt - ceil(Nt/W)) × M × K`，沿 M 共享 B 可省 `(Mt - ceil(Mt/W)) × N × K`。只比较公共因子 K 以外的部分。相等、无法识别 GEMM、窗口为 1 或禁用跨块共享时选择 `nm`。该选择只依赖逻辑输入。BDL 再判断物理面板能否常驻。

### 环形屏障与生命周期事件

每个 `S` 级通道在模拟器中维护 `Empty[0..S-1]` 与 `Full[0..S-1]` 奇偶相位屏障，并将状态转换导出为结构化轨迹事件供时序分析与数值回放核对。每轮的 `readers` 是需要完成归还的消费者总数，`remaining` 是尚未完成归还的数量。

| ARef 操作 | 轨迹事件 | 条件 | 完成后的状态 |
| --- | --- | --- | --- |
| `put.enter` | `reserve` | 当前环形级 `Empty[stage]` 满足期望相位（上一轮读者全部归还） | Producing |
| `put.exit [#aref.async_op<...>]` | `publish` | 绑定的后台写任务（如 `dma_load`、`rvm_mma`、`rvv`）全部完成 | Full（翻转 `Full[stage]` 相位） |
| `aref.buffer` | — | 持有同一流内尚未 `exit` 的活跃 `!aref.token` | 复用当前已打开的环形级视图 |
| `get.enter` | `acquire` | 当前环形级 `Full[stage]` 满足期望相位 | Consuming |
| `get.exit [#aref.async_op<...>]` | `release` | 绑定的后台读任务全部完成 | 最后一名消费者到达后翻转 `Empty[stage]` 相位，否则仍为 Consuming |

预留与发布之间可以向同流或他流继续派发任务。即使暂时没有活跃读取，只要还有消费者未完成归还，该级就保持 Consuming。上述示例的 `both` 模式下，第一个 B 面板只搬运一次，同一条带窗口内的三个输出块在 `@rvm` 上共享一次 `get.enter` 并通过 `aref.buffer` 依次读取，在窗口组末次乘加后统一触发 `get.exit` 归还该级。状态变化是零耗时的控制节点，可在一次硬件完成通知后连续生效，使用 `sequence` 确定同一时刻的先后关系。

## 机器 JSON 与严格顺序发射模型

[默认配置](../../examples/BDLv1Mini/machines/ideal.json) 的 `engines` 将符号引擎名（`@loader`、`@storer`、`@rvm`、`@rvv`）绑定到 `resources` 中的资源条目。旧版乱序字段 `issue_policy` 与 `window_size` 已彻底移除，传入时会报错拒绝。以下文件把搬运端改为双单元，配置两个输入发射口和一个独立写回发射口。

```json
{
  "engines": {
    "loader": "copy",
    "storer": "copy",
    "rvm": "matrix",
    "rvv": "vector"
  },
  "resources": {
    "copy": {
      "num_units": 2,
      "num_issuers": 2,
      "num_storers": 1
    },
    "matrix": {"num_units": 1, "num_issuers": 1},
    "vector": {"num_units": 1, "num_issuers": 1}
  }
}
```

| 字段 | 调度与模拟含义 |
| --- | --- |
| `num_units` | 该资源的执行单元数量，由该资源所有发射口共享 |
| `num_issuers` | 独立顺序发射口数量，对 `copy` 专指输入发射口数量，每个端口有自己的 PC 和按序 FIFO |
| `num_storers` | 仅 `copy` 可配置的专用写回发射口数量，省略时默认为 1，编号与输入发射口分别从零开始 |
| `issue_width` | 每个端口每个时刻最多可接纳进 FIFO、以及从队首顺序发射的任务数 |
| `queue_depth` | 每个端口尚未发射到执行单元的 FIFO 排队上限 |
| `max_inflight` | 每个端口排队中和执行中的任务总数上限 |
| `latency` | 基础完成延迟 |
| `initiation_interval` | 同一执行单元两次启动的最小间隔 |
| `rate` | 每个单元每个时刻能处理的工作量，0 表示固定延迟和间隔 |

JSON 轨迹的 `issuer` 使用同一资源内的队列编号，写回队列从 `copy.num_issuers` 开始。IR 中的 `@storer[j]` 仍独立从零编号。

输入发射口与写回发射口共享 `copy.num_units` 个执行单元。它们分别排队和等待，执行带宽仍受同一资源限制。增加 `num_storers` 不会增加 `num_units`。

旧 JSON 和内嵌机器属性若省略 `num_storers`，会自动补为 1，并添加 `storer → copy` 绑定。显式设置 `num_storers=0`、在其他资源上设置此字段，或把 `storer` 绑定到其他资源均会报错。输入队列编号由 `num_issuers` 检查，写回队列编号由 `num_storers` 独立检查。`@copy` 等输入引擎别名仍占用对应的输入队列，无法取得写回队列。

GEMM 的 `work` 分别按搬运字节数、整数乘加次数、向量元素数计算，包含初始化和写回的有效区域。令 `d = ceil(work / rate)`，当 `rate=0` 时取 `d=0`。任务执行时长为 `latency + d`，单元再次可启动的间隔为 `max(initiation_interval, d)`。例如固定延迟 8、启动间隔 2 的单元可在 0、2、4、6 启动四个任务，并在 8、10、12、14 完成。

[静态列表调度器](../../midend/lib/Conversion/ConvertContractToARef/ARefMachine.cpp) 与 [独立顺序模拟器](../../midend/lib/Conversion/ConvertContractToARef/ARefSimulator.cpp) 职责严格分离：

1. **编译期静态列表调度（`--convert-contract-to-aref`）**：反向计算关键路径长度；在仿真时钟上仅当目标资源有空闲单元时，从拓扑就绪且通道门控满足的候选中挑选优先级最高的任务，提交到对应 `(engine, issuer)` 流，避免过早把低优先级任务锁入顺序流。
2. **独立多流顺序模拟（`--aref-simulate` / `--aref-print-schedule`）**：每个 `(engine, issuer)` 维护独立 PC、内存冲突记分板与 FIFO。先回收当前时刻完成的任务并触发绑定的 `put.exit`/`get.exit` 环形屏障到达，再按剩余 `queue_depth` 与 `max_inflight` 推进各流 PC。遇到未满足的 `put.enter`/`get.enter` 相位等待时仅阻塞当前流 PC；FIFO 发射严格只看队首（Head-of-Line），绝不跳过未就绪的队首任务。
3. **独立代价覆盖**：机器参数完整内嵌于 `aref.program machine(...)` 属性中，删除外部 JSON 或 Contract 属性后仍可独立重放。也可通过 `--aref-simulate="machine=..."` 或 `--aref-print-schedule="machine=..."` 在兼容流拓扑的前提下覆盖延迟、速率、队列深度或在途上限，直接观察同一份顺序流在不同硬件参数下的反压与阻塞。

## 报告与指标

完整时间线按需由 `--aref-print-schedule` 输出，无需依赖额外的调度回执属性；手动调整 `aref.with` 流内的指令顺序会真实改变模拟器的发射时刻与总周期。

- `tasks` 按全局 `id` 索引，包含状态节点和资源任务。按 `sequence` 排序得到发射顺序。每个 `deps` 条目都指向必须先完成的任务，乘加的 `input_a`、`input_b` 指向真实搬运任务，允许多个乘加指向同一个搬运。缺省引用为 -1。`m`、`n`、`panel` 为块编号，`k` 为元素偏移，`rows`、`cols`、`width` 为有效尺寸。
- `issuer` 为资源内部的 FIFO 编号。输入队列占据 `[0, num_issuers)`，写回队列占据 `[num_issuers, num_issuers + num_storers)`。例如两个输入队列配置下，IR 的 `@storer[0]` 在 JSON 中为 `engine="storer", issuer=2`。HTML 时间线会转换回 IR 的本地编号显示。
- `states` 按发射顺序记录预留、发布、领取和归还后的状态及 `time`，包括原地修改的 `modify_enter`。每个事件的 `id` 可直接索引 `tasks`。资源任务中的 `source` 对应原始任务序号，读权限事件中的 `source` 是配对的读者身份。
- `metrics` 包含 `offline_estimate=true` 和 `board_run=false`。`makespan` 是最后完成时间，`critical_path` 是依赖最长路径，`throughput_bound` 按资源汇总每个任务的不可重叠时间（启动间隔与任务时长的较小值），除以单元数向上取整，再取各资源中的最大值。这两个下界都可能低于实际调度长度。
- `utilization` 先对每个单元的执行时间区间取并集，再把各单元的忙碌时间之和除以 `num_units × makespan`。`throughput_utilization` 按 `总工作量 / (rate × num_units × makespan)` 计算。固定延迟模式用被占用的启动间隔代替工作量与速率之比，截断到本次观测区间。空图的两项利用率均为零。
- `stalls` 记录每轮发射后各端口持续承受的压力，按端口时间累积。`fifo` 和 `inflight` 表示队列或在途额度耗尽，`unit` 表示执行单元不可用，`buffer` 和 `dependency` 表示等候通道或其他依赖。接纳压力可与发射阻塞并存，各项不能直接相加。
- [映射分析](../../examples/BDLv1Mini/tools/mapping.py) 按 M、N、K 区间关联逻辑与物理任务。在有效工作量、单元数、速率、延迟、启动间隔可比且时间均非零时，以理想时间除以物理模型时间得到映射效率。两侧都采用启发式调度，效率可以超过 1。设备性能仍需上板测量。

## 边界与回归

静态列表调度在常规规模下直接展开各发射口指令流；当输出块与 K 面板乘积超过 2,048 时，自动切换为结构化的外层 Tile / 内层 K `scf.for` 顺序循环表示，保持静态 MLIR 体积紧凑，同时支持任意长 K 归约（例如 122,880 个面板）和超大网格的协议校验与 BDL 规划。

[独立机器测试](../../tests/ARef/machine.cpp) 手工核对严格顺序队首阻塞、静态列表重排、多发射口并行、FIFO/在途反压与通道代际流转。[建图测试](../../tests/ARef/graph.py) 与 [屏障降级测试](../../tests/ARef/lower-aref.mlir) 检查跨块输入共享、输出上下文复用、累加依赖及向奇偶相位屏障的降级。[数值回放器](../../examples/BDLv1Mini/tools/aref_replay.py) 按发射序列重放面板搬运、乘加、ReLU 和写回，对照独立参考结果。改变任务交错不会改变同一输出元素的 K 顺序或 INT32 回绕语义。
