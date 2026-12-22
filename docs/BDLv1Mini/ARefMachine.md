# ARef 理想机器与任务调度

ARef 用一个任务图表达迭代内和迭代间的并行。每种资源都有独立的发射口。一个端口等待输入时，其他端口仍可推进。调度单位是 `aref.copy`、`aref.execute` 及其完成依赖、通道状态和显式等待。普通标量指令、地址计算、指令编码、物理队列握手和硬件栅栏都留给下游处理。本文所有时间和利用率均为**离线模型估算**。

## 比较四种策略

从仓库根目录运行以下命令。示例将 65×19×257 的 GEMM + ReLU 沿 K 切为 128、128、1。调度时再分成三个输出块，每个输出块有自己的累加链。

```bash
opt=build/bin/buddy-opt
out=build/aref-machine
machine=examples/BDLv1Mini/machines/ideal.json
mkdir -p "$out"
"$opt" examples/BDLv1Mini/gemm/relu.mlir --aref-tile-gemm=panel-k=128 \
  --kernel-contract-annotate --convert-contract-to-aref --aref-combine \
  --aref-verify -o "$out/input.mlir"
for pipeline in serial intra inter both; do
  "$opt" "$out/input.mlir" \
    "--aref-schedule=pipeline=$pipeline depth=2 window=4 machine=$machine" \
    --aref-schedule-verify -o "$out/$pipeline.mlir"
  "$opt" "$out/$pipeline.mlir" --aref-simulate -o /dev/null \
    2>"$out/$pipeline.json"
done
```

`--aref-print-schedule` 和 `--aref-simulate` 都重建并回放已调度图，把完整 JSON 写到标准错误。单函数模块得到一个对象，多函数模块得到一个数组。以下命令能检查发生在同一个发射时刻的状态变化。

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

四种策略复用同一调度器。开关在建图时限制可同时存活的版本和输出块。

| `pipeline` | 每个输出块的输入深度 | 活跃输出块窗口 | 额外约束 |
| --- | --- | --- | --- |
| `serial` | 1 | 1 | 每个任务等待前一个任务完成 |
| `intra` | `depth` | 1 | 同一块的不同 K 面板可重叠 |
| `inter` | 1 | `window` | 同一块下一面板等待当前乘加完成，其他块可以推进 |
| `both`（默认） | `depth` | `window` | 两个方向都允许重叠 |

`tile-m`、`tile-n` 默认均为 32，`depth` 默认为 2，`window` 默认为 4。它们描述逻辑切片及并发预算。物理分块、SPM 地址、寄存器和 Event 由 [BDL 规划器](Plan.md) 分配。若要单独观察流水效果，可在四组配置中都加 `reuse=false`，排除跨块输入共享带来的搬运量差异。

上述示例保留默认复用策略。理想机器上的一次**离线模型估算**如下。后两行同时受益于 B 面板共享。

| 策略 | 模型周期 | 搬运单元忙碌率 | 矩阵单元忙碌率 | 向量单元忙碌率 |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 2178 | 63.7% | 29.0% | 7.3% |
| `intra` | 1790 | 73.7% | 35.3% | 8.8% |
| `inter` | 1555 | 65.2% | 40.3% | 10.0% |
| `both` | 1374 | 72.6% | 45.6% | 11.4% |

## 从 SSA 到统一任务图

[建图器](../../midend/lib/Conversion/ConvertContractToARef/ARefGraph.cpp) 按 ARef 的 SSA 依赖和静态循环实例化节点。对已证明可分块的 GEMM，把一次逻辑任务细化到有效的 M、N、K 切片。每个乘加都依赖自己的两份输入和同一输出块的上一轮累加，ReLU 和写回依赖最终结果。共享 scratch 的显式循环回边仍然生效。实际并行度可能小于所选深度。

默认 `order=nm` 先固定 N 再沿 M 遍历，`reuse=true` 允许同一窗口组内的输出块共享一份 B 面板。换成 `order=mn` 可沿 N 共享 A。共享组在条带边界结束，其他活跃输出无需统一排空。滚动窗口中第 `i + window` 块等待第 `i` 块的结果写回。配对的 A/B 通道若只有一个分量可共享，建图时拆成私有和共享两部分，读任务同时获得两份权限。非 GEMM 图保留原有任务粒度及依赖。

`order=auto` 比较两种遍历在每条带的窗口内能省去的有效输入元素数。令 `Mt`、`Nt` 为逻辑块数，`W` 为窗口。沿 N 共享 A 可省 `(Nt - ceil(Nt/W)) × M × K`，沿 M 共享 B 可省 `(Mt - ceil(Mt/W)) × N × K`。只比较公共因子 K 以外的部分。相等、无法识别 GEMM、窗口为 1 或禁用跨块共享时选择 `nm`。该选择只依赖逻辑输入。BDL 再判断物理面板能否常驻。

### 四态通道

一个槽由 `(chunk, buffer)` 标识。每次成功预留时 `generation` 必须严格递增。每代的 `readers` 是需要归还的读者总数，`remaining` 是尚未归还的数量，包含尚未取得权限的读者。

| ARef 操作 | 事件 | 条件 | 完成后的状态 |
| --- | --- | --- | --- |
| `put.enter` | `reserve` | 槽为 Empty，上一代全部归还 | Producing |
| `put.exit` | `publish` | 本代写任务全部完成 | Full |
| `get.enter` | `acquire` | Full 或 Consuming，读者身份尚未使用 | Consuming |
| `get.exit` | `release` | 对应读者的读取全部完成 | 最后一名归还后为 Empty，否则仍为 Consuming |

预留与发布之间可以发射独立任务。即使暂时没有活跃读者，只要还有读者未归还，槽就保持 Consuming。上述示例的 `both` 模式下，第一个 B 面板只搬运一次。三个输出块分别归还，观察到的 `remaining` 依次为 2、1、0。最后一次归还后才能复用该槽。状态变化和 `await` 是零耗时的图节点。它们可在一次完成通知后连续生效，使用 `sequence` 确定同一时刻的先后关系。

## 机器 JSON 与发射算法

[默认配置](../../examples/BDLv1Mini/machines/ideal.json) 的 `resources` 是按资源名索引的对象。可以只覆盖一部分字段。例如用以下文件把搬运端改为双单元、两个独立发射口，每个发射口顺序执行。对比乱序策略时改变 `issue_policy` 和 `window_size` 即可。

```json
{
  "resources": {
    "copy": {
      "num_units": 2,
      "num_issuers": 2,
      "issue_policy": "in_order",
      "window_size": 1
    }
  }
}
```

| 字段 | 调度含义 |
| --- | --- |
| `num_units` | 该资源的执行单元数量，由该资源所有发射口共享 |
| `num_issuers` | 独立发射口数量，每个端口有自己的队列 |
| `issue_width` | 每个端口每个时刻分别可接纳、发射的任务数上限 |
| `queue_depth` | 每个端口尚未发射的排队任务上限 |
| `max_inflight` | 每个端口排队和执行中的任务总数上限 |
| `issue_policy` | `in_order` 只检查队首，`out_of_order` 在窗口内选择最早就绪的任务 |
| `window_size` | 每次选择时最多检查的队首任务数，独立于输出块 `window` |
| `latency` | 基础完成延迟 |
| `initiation_interval` | 同一执行单元两次启动的最小间隔 |
| `rate` | 每个单元每个时刻能处理的工作量，0 表示固定延迟和间隔 |

GEMM 的 `work` 分别按搬运字节数、整数乘加次数、向量元素数计算，包含初始化和写回的有效区域。令 `d = ceil(work / rate)`，当 `rate=0` 时取 `d=0`。任务执行时长为 `latency + d`，单元再次可启动的间隔为 `max(initiation_interval, d)`。例如固定延迟 8、启动间隔 2 的单元可在 0、2、4、6 启动四个任务，并在 8、10、12、14 完成。

[调度器](../../midend/lib/Conversion/ConvertContractToARef/ARefMachine.cpp) 只读取任务图和资源参数。

1. 用拓扑排序检测依赖环，反向计算每个节点到出口的最长延迟。每次从所有拓扑就绪节点中选择剩余路径最长者，同分时按节点编号升序。将得到的顺序投影到每种资源的独立任务流。
2. 先处理当前时刻的所有完成通知，回收在途额度，执行就绪的状态回调。然后按各端口的剩余容量接纳任务。接纳时间 `dispatch` 可早于输入就绪。
3. 每个端口按顺序或乱序规则选择依赖已完成的任务。发射时选取最早空闲的单元，`issue = start`，在 `end` 产生完成通知。若任务被阻塞，时间推进到下一次可接纳、发射或完成的时刻。
4. 独立回放检查依赖、发射顺序、队列、窗口、启动间隔、代际、归还和退出状态。调度器采用确定性启发式策略，无法保证全局最短时间。

## 报告与指标

`aref.schedule` 属性保存版本、资源配置快照、选项、各资源发射序列前缀和全图摘要。修改源图或调度属性后，`--aref-schedule-verify` 重新计算并检查一致性。完整时间线按需输出，修改原始 JSON 文件不会改变已经序列化的排程。

- `tasks` 按全局 `id` 索引，包含状态节点和等待。按 `sequence` 排序得到发射顺序。每个 `deps` 条目都指向必须先完成的任务，乘加的 `input_a`、`input_b` 指向真实搬运任务，允许多个乘加指向同一个搬运。缺省引用为 -1。`m`、`n`、`panel` 为块编号，`k` 为元素偏移，`rows`、`cols`、`width` 为有效尺寸。
- `states` 按发射顺序记录每次状态转换后的值及 `time`。每个事件的 `id` 可直接索引 `tasks`。资源任务中的 `source` 对应原始任务序号，读权限事件中的 `source` 是配对的读者身份。
- `metrics` 包含 `offline_estimate=true` 和 `board_run=false`。`makespan` 是最后完成时间，`critical_path` 是依赖最长路径，`throughput_bound` 按资源汇总每个任务的不可重叠时间（启动间隔与任务时长的较小值），除以单元数向上取整，再取各资源中的最大值。这两个下界都可能低于实际调度长度。
- `utilization` 先对每个单元的执行时间区间取并集，再把各单元的忙碌时间之和除以 `num_units × makespan`。`throughput_utilization` 按 `总工作量 / (rate × num_units × makespan)` 计算。固定延迟模式用被占用的启动间隔代替工作量与速率之比，截断到本次观测区间。空图的两项利用率均为零。
- `stalls` 记录每轮发射后各端口持续承受的压力，按端口时间累积。`fifo` 和 `inflight` 表示队列或在途额度耗尽，`unit` 表示执行单元不可用，`buffer` 和 `dependency` 表示等候通道或其他依赖。接纳压力可与发射阻塞并存，各项不能直接相加。
- [映射分析](../../examples/BDLv1Mini/tools/mapping.py) 按 M、N、K 区间关联逻辑与物理任务。在有效工作量、单元数、速率、延迟、启动间隔可比且时间均非零时，以理想时间除以物理模型时间得到映射效率。两侧都采用启发式调度，效率可以超过 1。设备性能仍需上板测量。

## 边界与回归

静态 GEMM 按有限范围建图。每批的输出块数乘以 K 面板数最多为 16,384。超长 K 也可分批，每批末尾等待全部任务完成。跨批次只传递已完成的逻辑结果，不重叠执行，不共享在途槽。报告为每批标注 `chunk`，把编号和时间平移到全局范围，利用率按批次时长加权。批次内建图有节点数和静态循环展开上限。完整 JSON 的空间与任务量成正比，批量编译时可只运行校验。

[独立机器测试](../../tests/ARef/machine.cpp) 手工核对顺序及乱序发射、资源冲突、反压和多读者代际。[建图测试](../../tests/ARef/graph.py) 检查跨块复用、累加依赖和滚动窗口。[数值回放器](../../examples/BDLv1Mini/tools/aref_replay.py) 按发射序列重放面板搬运、乘加、ReLU 和写回，对照独立参考结果。改变任务交错不会改变同一输出元素的 K 顺序或 INT32 回绕语义。
