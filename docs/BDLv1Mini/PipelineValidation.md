# ARef 与 BDLv1-mini 四种流水的离线验证

2026-12-21 在 `bdlv1-mini-aref` 上验证。**以下周期、利用率和映射效率均为离线模型估算，未上板测量。** 输出一致性、执行区间重叠和机器码回放分别检查。原有三种物理同步模式的历史记录见 [v1 报告](Validation.md)。

## 固定工作量比较流水

选择 64×64×768 的 INT8 GEMM + ReLU，每个 32×32 输出块有三个 K 面板。固定默认种子 42，关闭逻辑共享和物理常驻以排除搬运量变化。工具会核对四份源程序、输入参数、逐元素结果与哈希。仅需主机回放时，去掉 `--reference "$ref" --check-bin`。交叉工具链与启动包选择见[设备说明](Device.md)。

```bash
ninja -C build buddy-opt buddy-translate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tools=examples/BDLv1Mini/tools
ref="$BDL_OFFLINE/site/assets/patch15-int16/unified-p15r102.zip"
python3 "$tools/compare.py" --shape 64 64 768 --relu \
  --no-reuse --no-resident --queue-limits 0 1 3 --check-c --check-passes \
  --reference "$ref" --check-bin -o build/bdlv2-compare
```

打开 `build/bdlv2-compare/comparison.html`，从每行进入两份独立时间线。原始结果保存在 `comparison.json` 和每个策略子目录下的 `validation.json`、`mapping.json`。查看操作和定位方法见[发射顺序与时间线](Inspect.md)。

四组结果的 4,096 个元素均与独立 i64 累加、截取低 32 位、按有符号数执行 ReLU 的参考实现逐位一致。结果 SHA-256 为 `4c6fa7e381b9b4435575dc66efdd43232303bb72b41374c7cc5c23cbfa829e90`。每组设备程序执行 384 次 MMA，搬运 229,376 字节，包含 36 次同步。

两列忙碌率的顺序均为 **搬运 / 矩阵 / 向量**。同一单元的重叠时间只计一次，三个资源可以并行，百分比无需相加。物理矩阵忙碌率只计 MMA 的执行区间。

| 请求及实际策略 | 理想周期 | 物理周期 | 理想忙碌率 | 物理忙碌率 | 映射效率 | SPM |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| `serial` | 13,968 | 19,144 | 52.2% / 44.1% / 3.7% | 37.9% / 32.5% / 10.7% | 72.96% | 24 KiB |
| `intra` | 9,788 | 15,072 | 73.7% / 62.9% / 5.3% | 48.1% / 41.3% / 13.6% | 64.94% | 40 KiB |
| `inter` | 8,586 | 16,795 | 83.8% / 71.6% / 6.0% | 43.1% / 37.1% / 12.2% | 51.12% | 48 KiB |
| `both` | 8,586 | 12,723 | 83.7% / 71.6% / 6.0% | 56.8% / 49.0% / 16.1% | 67.48% | 48 KiB |

这个案例中，理想机器只开跨块流水就能交错四条累加链，继续增加块内预取并未缩短总时间。BDL 的一组活跃 Acc 限制了累加链交错，块内预取仍然有收益。`both` 对应的物理模型周期比串行少 33.5%。映射效率衡量同一策略相对理想排程的时间保留程度，选最快方案时应比较物理周期。

### 重叠发生在哪里

以下摘自 `both/physical_schedule.json`。坐标是从零开始的 (M,N) 块号，K 表示面板号。表中比较真实模拟执行区间 `[start,end)`，单纯提前提交到队列不会通过检查。

| 操作 | 执行区间 | 同时执行的 MMA | 执行区间 |
| --- | --- | --- | --- |
| (0,0) K1 输入预取 | [749,1009) | (0,0) K0 | [820,837) |
| (1,0) K0 输入预取 | [2331,2591) | (0,0) K2 | [2409,2426) |
| (0,0) RVV ReLU | [3278,3791) | (1,0) K0 | [3333,3350) |
| (0,0) DMA 写回 | [3798,3930) | (1,0) K0 | [3799,3816) |

[端到端测试](../../tests/BDL/compare-pipelines.py) 在理想和物理时间线上分别检查这四类重叠。串行不出现这些重叠，`intra` 只出现第一类，`inter` 出现后三类，`both` 全部出现。这个结论限于所选形状与模型，其他输入是否出现重叠取决于工作量、队列及实际分块。

## 功能、编译与镜像验收

```bash
python3 "$tools/acceptance.py" --pipelines --full --check-c --check-passes \
  --check-bin --reference "$ref" --jobs 24 -o build/bdlv2-full
llvm/build/bin/llvm-lit -sv -j12 build/tests/ARef build/tests/BDL \
  build/tests/KernelContract build/examples/BDLv1Mini
llvm/build/bin/llvm-lit -sv -j8 build/tests build/examples --filter='BOSCAME|KernelContract'
LIT_OPTS=-j8 ninja -C build -j16 check-buddy
```

`acceptance.py` 按策略生成独立的程序，汇总在 `build/bdlv2-full/summary.json`，单例报告保留产物哈希。需要保留某个镜像时用 `bdl.py --pipeline both` 或 `compare.py` 单独生成。批量验收覆盖两种 B 布局、三种初始化与原地选择、带及不带 ReLU、非整除尾块、零维、长 K 溢出、五组随机尺寸、显式分块、转置视图和两个现有 Contract 网格。具体矩阵见[验收脚本](../../examples/BDLv1Mini/tools/acceptance.py)。

| 检查 | 结果 |
| --- | --- |
| 输入与策略 | 248 个输入 × 4 个策略，共 992 份程序，每个策略比对 6,992,535 个输出 |
| 同步基准 | 2,480 次主机执行。同一输入共享同步检查，每个输入检查 10 条路径 |
| ARef | 992 次数值及通道回放，合计 728,080 个逻辑节点 |
| BDL | 1,984 次功能仿真。每份程序分别尽量推迟到等待才退休，以及限制在途数为 1 |
| C 和 RV64 | 992 次生成 C 的主机 HAL 检查，992 份 ELF/BIN 构建、静态检查，核对 15,697,420 条动态发射，992 次从启动到 UART 自检的 BIN 回放 |
| 调度降级 | 98 个多输出块输入保留 `inter` 和 `both`。另 150 个输入至多一个物理输出块，`inter` 收缩为 `serial`，`both` 收缩为 `intra` |
| 独立回归 | ARef、BDL、Contract 和示例共 56 项通过。按 BOSCAME 或 KernelContract 筛选的 54 项通过。两组有交集 |
| 完整 check-buddy | 示例 245 项通过、2 项不支持。回归 591 项通过、4 项不支持。合计 836 项通过，没有失败 |

工具链包括 Python 3.12、NumPy 2.5.4、RISC-V GCC 13.3 和 GNU Binutils 2.42。Patch15 参考包 SHA-256 为 `fe269b884bc44e3b79d1e6ab8755c389ff541daee0a0a9bb6b6bd21282e19225`。裸机链接时 GNU ld 报告一个同时具有读、写、执行权限的 LOAD 段。保留参考镜像的链接布局。上板前还须核对启动地址、内存保护、页表与串口时钟。

额外验证两组独立配置，均运行 0、1、3 三种功能队列限制、主机 C 和 BIN 自检。第一组使用 19×24×96 的逻辑切片和 32×32×256 的物理分块，自动选择 `mn` 及 A 常驻，1,843 个输出一致。第二组使用紧凑 Bank 和合并排空，4,355 个输出一致，K 面板数超过驻留容量，实际关闭常驻。

```bash
python3 "$tools/bdl.py" --shape 19 97 257 --relu --layout nk --initial separate \
  --pipeline both --order auto --logical-tile-m 19 --logical-tile-n 24 \
  --panel-k 96 --logical-depth 3 --tile-window 3 --check-c --check-passes \
  --queue-limits 0 1 3 --reference "$ref" --check-bin -o build/bdlv2-retile
python3 "$tools/bdl.py" --shape 65 67 769 --relu --layout nk --initial separate \
  --pipeline both --order mn --mode merge-ab-drain --banks compact \
  --check-c --queue-limits 0 1 3 --reference "$ref" --check-bin -o build/bdlv2-merge
```

## 如何解释离线模型

- [理想机器](ARefMachine.md) 的发射口只处理任务、依赖、状态和等待。每个资源有独立队列。执行单元数、在途上限、顺序或乱序窗口均可配置。每批最多 16,384 个输出块与面板的组合，批次之间排空。调度采用关键路径启发式，无法保证全局最优。
- [物理映射](Wavefront.md) 用首个调度片段的相对发射偏好构造可重复模板，检查依赖时覆盖整个源函数。物理层只有一个发射器。RVM 的 Event 等待在本地阻塞，标量确认、RVV 栅栏和 FIFO 反压可能阻塞后续发射。模型对发射、引擎服务、SPM 访问、Event 和 RVV 指令组计费，未逐条模拟标量地址计算、启动、打包或自检耗时。
- [理想配置](../../examples/BDLv1Mini/machines/ideal.json) 和 [物理配置](../../examples/BDLv1Mini/machines/bdl.json) 的队列深度、延迟和吞吐参数均为估计值。可用 `--ideal-machine` 和 `--physical-machine` 分别替换。功能测试的 `--queue-limits` 与时序模型独立。物理记录默认最多展示 200,000 个任务及 200,000 条状态记录，计数器覆盖完整程序。
- `efficiency = 理想周期 / 物理周期`。单元数、速率、延迟、启动间隔不可比或时间为零时该项为 `null`。有效计算或输出工作量不符时，映射分析也会标明不可比，统一驱动将其视为验证失败。重分块或更广的常驻共享可能使效率超过 1。检查 `mapping.json` 的 `losses` 可分开看填充、重复搬运和调度变化。各类阻塞可能同时发生，不能直接求和。
- 设备回放能确认实际编码、操作数、指令顺序、逐项比对及守卫区结果。标量能观察到事件清除、`merge-ab-drain` 的完整排空和 RVV 访存排序等假设仍需[板级确认](Device.md#上板条件与同步假设)。所有新报告保留 `board_run=false`，调参工具的板测记录为空。
