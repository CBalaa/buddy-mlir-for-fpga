# K512 与 K1024 GEMM 的跨面板流水

`--panel-pipeline=overlap` 在低半 K 的矩阵计算仍在执行时，借用 RVV 等待高半 K 的 DMA。高半输入到齐后，E6 就能提交高半的矩阵加载和计算。直到需要覆盖低半缓冲区，E6 才确认上一批读者已经用完它。

当前 `gemm-schedule=auto` 在形状、资源和依赖验证通过时自动选择此排程。它适用于有符号 INT8 的 `D = C + A × Bᵀ`，B 的布局为 `[N,K]`，C 和 D 是独立的 INT32 矩阵，无 ReLU。K 支持 512 和 1024，M 和 N 分别是 32 和 64 的正整数倍，至少有两个输出块。物理排程要求 `pipeline=both`、`order=nm`、B 驻留、双缓冲、深度 2、`groups=1`、`banks=split` 和 RVV 等待，且没有冲突的独立调度覆盖。显式选择不兼容的形状或调度会得到诊断。

512³ 当前默认路径在 Patch15 的最新两轮平均为官方的 1.046251×，达到 1.05× 验收线，余量约 1,007 拍。两轮均跨板，限制与完整记录见[FPGA 实测](GemmFPGABenchmarks.md)。256³ 的单面板 `vector-c` 候选实测为官方的 1.565290×，未设为默认。

256³ 另测保留 K 正序与 DMA、仅改变矩阵 Store 列序的候选，ABAB 均值为 45,209 拍，官方为 40,082.5 拍，周期比 1.127899×，仍未达标。相对此前默认均值少用 6.93% 周期，该收益比较跨测量组。单次 profile #84063 的 45,327 拍仅用于诊断。

完整列交接候选的 ABAB 均值为 53,055 拍，官方为 40,087 拍，周期比 1.323496×，已拒绝采用。第一轮同板、第二轮跨板。单次 profile #84237 在 fpga7 用时 53,059 拍，仅作为诊断。

256³ 的当前自动策略在完整单面板 Handoff 通过资源、生命周期和整数 K 重排证明后，选择交替 K 方向、B 继承及 `suffix-row` 排程，并采用就地 K 地址宏减少标量活跃值与栈访问。条件来自 K 覆盖、行列块数与物理资源，没有按总尺寸写专用判断，验证失败时保留已证明的正序计划。最新四次 Buddy 完整调用为 41,487、41,485、41,484、41,488 拍，均低于配对官方的 1.05 倍。官方均值 40,084.75 拍，Buddy 均值 41,486 拍，周期比 1.034957×，极差分别为 10、4 拍。八次输出均逐位匹配 65,536 项及护栏，全部为 Patch15 自动调度，未指定板卡，三对跨板。UART 与波形告警保留，任务号和计时边界见[FPGA 实测](GemmFPGABenchmarks.md)。64³ 和 128³ 暂停优化。

生产自动选择从正序 `forward.mlir` 生成的低层 IR、C 与实板打包版本逐字节一致，13 项相关 lit、原始输入与 Tile、Contract 三阶段各 65,536 项主机逐位及护栏检查通过。此前 helper 的 105 项低层检查包含 64 项 B 继承地址和依赖证明。高层完整入口尚未执行，也未运行完整 `check-buddy`，未使用模拟器。K512 与 K1024 的跨面板选择及受验 C 保持。相对历史 `suffix-row` 确认组，均值少 256.5 拍，剩余相对官方差距约 84.6% 位于交接窗口，不将静态指令数下降直接换算为周期。历史 `suffix-row` 四对平均 41,841 拍、1.043885×，其中一次 1.051120× 超线的记录保留。

`two-step` 首轮 #85050 正确性失败，周期不计验收。地址修复后的 #85351、#85362、#85373、#85379 均全量逐位和护栏通过，但候选平均 51,554 拍，官方平均 40,086.5 拍，周期比 1.286069×，未设为默认。第一轮同板，第二轮跨板。

后续 `oldB` 与 `prestore` 也完成 ABAB 实板测试，均逐位和护栏通过，完整波形经独立校验。`oldB` 平均 47,633 拍，官方 40,083.5 拍，周期比 1.188344×，仅第二轮同板。`prestore` 平均 45,746 拍，官方 40,082 拍，周期比 1.141310×，两轮均跨板。两者均慢于 `seed-lead`，未采用为默认，详细任务与告警见[FPGA 实测](GemmFPGABenchmarks.md)。这些历史候选均未达到 1.05×，当前 256³ 的就地地址版四次均达标，历史 `suffix-row` 一次超线记录与 512³ 达标记录保持。

## 四面板交接（可选）

五个选项默认关闭。完整组合要求有符号 INT8、NK 布局、独立 C/D、无 ReLU，且输出由至少两个完整的 32×64 块组成。选择 `--panel-pipeline overlap`，将 `--panel-k` 与 `--tile-k` 同设为 K/4（64、128 或 256）。不同排程的 DMA 和栈访问开销不同，因此保留原有自动选择。

| 选项 | 对物理排程的影响 |
| --- | --- |
| `--column-tail` | 按 16 个输出列分组。末两轮 K32 交错发射当前组的计算、下一组的加载和已完成组的存储，提前释放旧 Acc。 |
| `--reuse-b-registers` | 同一列带的相邻行块反向遍历 K，继承末片 B 的四个寄存器。换列带时重新加载 B。 |
| `--early-event-arrive` | E4 紧跟最后一次低半区加载，E3 紧跟最后一次乘积存储。保留原等待点。 |
| `--join-c-product` | C 的 DMA 和乘积存储各向 E3 通知一次，替代独立的 E5。 |
| `--hoist-zero-slice` | 全部描述符使用二维坐标时，每次调用仅在入口写一次零切片。任一描述符需要第三维时保留逐笔写入。 |

两面板可提前通知并外提零切片。列交接、B 继承和 E3 汇合要求四面板。单独外提零切片也适用于带尾块的普通排程。显式指定不支持的组合会报错。

B 复用只重排完整的整数归约，INT32 按模 2³² 累加。两个行块的边界对应同一片 B，两个旧读者和两个新读者都完成发令后才能覆盖寄存器。联合使用前两项时，先成对处理前两个列组的首乘，再按行处理剩下两组。将末轮第一组 B 的加载排在倒数第二轮最后一组 B 之前，优先满足最早的使用者。

在这条路径上，行基址对齐到 TK，方向掩码和面板内偏移均小于 TK。发令前可先将方向掩码与行基址异或，加载处只保留一条 `xori`。反汇编检查核对它和加载的寄存器依赖，动态回放另行核对全部有效地址。

下面的两列带用例覆盖同带继承和换带重载。1024³ 的板测记录见 [FPGA 实测](GemmFPGABenchmarks.md)。

```bash
python3 examples/BDLv1Mini/tools/bdl.py --shape 64 128 1024 --layout nk \
  --initial separate --pipeline both --order nm --panel-pipeline overlap \
  --panel-k 256 --tile-k 256 --column-tail --reuse-b-registers \
  --early-event-arrive --join-c-product --hoist-zero-slice \
  --queue-limits 0 1 3 --check-c -o build/bdl-panel-handoff
```

## 先检查两个列带

从仓库根目录运行，先按[构建说明](README.md)准备 Buddy、LLVM 和 NumPy。下面的输入有两个 M 块和两个 N 列带，可以同时观察同带复用和跨带换入。

```bash
ninja -C build buddy-opt buddy-translate
tools=examples/BDLv1Mini/tools
out=build/bdl-panel-small
python3 "$tools/bdl.py" --shape 64 128 1024 --layout nk --initial separate \
  --panel-pipeline overlap --queue-limits 0 1 3 --check-c --timing-v2 -o "$out"
python3 "$tools/inspect_plan.py" "$out/plan.json" --m-tile 1 --n-tile 0 \
  --panel 0 --count 4 --expand --html "$out/plan.html"
```

`validation.json` 给出 ARef 回放、三个队列深度、主机 HAL 和原始输入程序的检查结果。测试输入包含触发 INT32 正溢出和负溢出的初值。`plan.html` 展示发射顺序，`physical_v2_metrics.json` 中的周期来自[离线时序估算](PhysicalV2.md)。若已准备[交叉工具链和 Patch15 双核启动包](Device.md)，给 `bdl.py` 加上 `--reference "$BDL_REFERENCE" --check-bin`，还能核对 RV64 动态指令并从启动入口回放 BIN。

## 从逻辑依赖到硬件事件

`--bdl-map=panel-pipeline=overlap` 从验证过的 `aref.program` 读取逻辑依赖。物理计划按 N 外层、M 内层遍历，每个输出块为 32×64。ARef 保留原有发射口，BDL 负责选择等待端口、分配寄存器和安排各次确认。`bdl.py` 自动选择 `pipeline=both`、`order=nm`、深度 2、B 驻留和 RVV 等待。

K 方向分成两个等长同步组。K=1024 时每组含两片 K256，K=512 时每组含一片 K256。每片 A 为 32×256，每片 B 为 64×256。单条矩阵加载读取 16 行，每行 32 字节，行距 256 字节，访问落在同一 4 KiB 页内。低半输入放在 Bank 1，高半输入放在 Bank 0。Bank 2 分开放乘积 P 和初值 C，Bank 3 放最终 D。K=1024 共占用 120 KiB，K=512 共占用 72 KiB。

| 事件 | 谁报告完成 | E6 确认后可以做什么 |
| --- | --- | --- |
| E0、E1 | DMA 分别搬完低半、高半输入 | 加载对应半区的矩阵操作数。K=1024 列带首块各等 4 笔，后续块复用 B，各等 2 笔 A。K=512 分别为 2 笔和 1 笔 |
| E4 | RVM 完成低半读取和此前计算 | 向低半缓冲区搬入下一块输入 |
| E3 | RVM 完成高半读取、乘积存储和到达指令之前的工作 | 覆盖高半输入，开始读取上一块 P |
| E5 | DMA 搬完当前 C | 确认当前 C 可供向量加法读取 |
| E7 | RVV 将 P + C 写入 D | 提交 D 的 DMA 写回 |
| E2 | DMA 完成 D 写回 | 再次使用 D 缓冲区 |

四面板启用 `--join-c-product` 后，搬入 C 前绑定 E3，DMA 搬完 C 和 RVM 存完 P 各向同一轮 E3 报到一次。RVV 在原 E3 等待点使用 `v.wfe(E3, 2)`，确认两者就绪后再读取 C 与 P。每块省去一次 E5 绑定和等待确认，E4、E7 和 E2 的保护范围不变。若 C 迟到，覆盖高半输入也会等到 C 就绪。此选项不改变 ARef 任务或矩阵计算次序。

E6 按顺序发令。`m.arrive` 只覆盖发射在它之前的矩阵任务，后续新读取仍然需要保护。RVV 通过 `v.wfe → v.clear → v.inquire → srli 5 → unbind` 确认事件，解绑使用查询结果形成标量依赖。报告 E7 之前还会专门查询 E7，保证 `v.arrive` 使用正确的 masterId。

1. **启动**先搬入低半 A/B，确认 E0 后用第一组 K32 的 `rvm.mul` 初始化八个 Acc。后续各组按 K 递增执行 `rvm.mma`。
2. **稳态**在低半计算期间预取高半，同时让 RVV 分八次处理上一块的 P + C。低半末尾提交 `m.arrive(E4)`，确认 E1 后先发高半的两组 K32，再确认 E4 并预取下一块低半。旧 Acc 逐个存入 P，空出的 Acc 立即用于下一块首组乘法。
3. **收尾**末块停止预取，确认 E3 后完成最后的向量加法。等 E7 再发 D，等 E2 后执行栅栏和状态检查。

K=512 时，旧 D 写回与当前 C 输入的确认延后到乘积存储和下一块首组乘法发令之后，让这些矩阵任务先进入后端。RVV 读取 P、C 以及 D 槽复用仍保留对应完成确认。K=1024 保留原有确认位置。

把 C 留到末尾相加保持逐位结果。整数乘积和 C 均按模 2³² 加法合并，矩阵累加关闭饱和，RVV 使用普通 32 位加法。每个 Acc 在 K=512 时覆盖 16 个 K32 步，K=1024 时覆盖 32 个，各一次。

## 复现 1024³ 的 SystemC 对照

32×64 分块共生成 512 个输出块。按计划计算，A、B、C、D 的 DMA 流量分别为 16、1、4、4 MiB，共 3,136 笔。首乘和累加合计 131,072 条矩阵乘法指令。

准备 Patch18 SystemC Fast v1.1.0、配套交叉工具链、Patch15 双核启动包，以及官方 #49333 的输入源码包和原始 BIN。将 `SIM_ROOT` 设为含 `patch18-fast` 与 `toolchain` 的模拟器目录，`BDL_REFERENCE` 设为 `unified-p15r102.zip`，`GEMM_FIXTURE` 和 `GEMM_ORIGINAL` 分别指向 #49333 的 `source.zip` 和 `original.bin`。

将 `BDL_BASELINE` 指向 `e4fe24cb` 的冻结基线目录，目录中应有同一编译产生的 `kernel.c` 和 `plan.json`。基线使用 `both` 流水、`nm` 遍历、32×32×256 物理分块和双缓冲。如果没有保存基线，可在已构建该版本的工作区从仓库根目录重新生成，接着把 `BDL_BASELINE` 设为结果目录的绝对路径。

```bash
python3 examples/BDLv1Mini/tools/bdl.py --shape 1024 1024 1024 \
  --layout nk --initial separate --pipeline both --order nm \
  --mode double-buffer --tile-m 32 --tile-n 32 --tile-k 256 \
  --no-host --queue-limits 0 -o build/bdl-frozen-1024
BDL_BASELINE="$PWD/build/bdl-frozen-1024"
```

回到当前工作区根目录，在 Bash 中执行以下命令。每次复测请使用新的输出目录。第一个 `--build-only` 调用会提前检查冻结基线摘要、启动布局和交叉工具链。

```bash
(
set -eu
tools=examples/BDLv1Mini/tools
out=build/bdl-panel-1024
common=(--sim "$SIM_ROOT" --reference "$BDL_REFERENCE" --fixture "$GEMM_FIXTURE")
python3 "$tools/gemm1024.py" "${common[@]}" --variant baseline \
  --generated "$BDL_BASELINE" --out "$out/check-baseline" --build-only
python3 "$tools/bdl.py" --shape 1024 1024 1024 --layout nk --initial separate \
  --pipeline both --order nm --panel-pipeline overlap \
  --no-host --queue-limits 0 --check-c -o "$out/overlap"
for round in 1 2
do
  python3 "$tools/gemm1024.py" "${common[@]}" --variant official \
    --original "$GEMM_ORIGINAL" --out "$out/$round-official"
  python3 "$tools/gemm1024.py" "${common[@]}" --variant baseline \
    --generated "$BDL_BASELINE" --out "$out/$round-baseline"
  python3 "$tools/gemm1024.py" "${common[@]}" --variant candidate \
    --generated "$out/overlap" --out "$out/$round-candidate"
done
python3 "$tools/gemm1024_report.py" --fixture "$GEMM_FIXTURE" \
  "$out"/{1,2}-{official,baseline,candidate}
)
```

测试工具核对官方调用区间机码和 `e4fe24cb` 基线生成的 C 文件摘要。官方使用行主序 DDR，Buddy 预先打包相同的逻辑输入。每次启动独立模拟器，预热一次，再用设备 `mcycle` 计一次完整调用。计时包括内核配置、DMA、矩阵计算、向量后处理、最终写回、栅栏和状态读取。主机打包、描述符安装和结果校验在计时区间之外。

预热和正式调用分别写入两个带护栏的输出区。主机从 DDR 读回每次调用的 1,048,576 个结果，逐位比较独立 INT64 参考的低 32 位，并检查两端护栏。六次均通过后，报告核对同一模型和各版本镜像，列出单次周期、平均值和极差。性能验收要求候选平均周期不超过官方的 **1.05 倍**。

## 实测结果与剩余差距

2026 年 12 月 29 日，Patch18 SystemC Fast v1.1.0 上的两轮完整调用得到以下结果。每个版本的两轮镜像逐字节一致，使用相同的逻辑输入和模型。

| 版本 | 第一次 cycles | 第二次 cycles | 平均 cycles | 相对官方 |
| --- | ---: | ---: | ---: | ---: |
| 官方 #49333 | 2,910,775 | 2,910,775 | 2,910,775 | 1.0000× |
| Buddy 原基线 `e4fe24cb` | 4,782,929 | 4,782,929 | 4,782,929 | 1.6432× |
| Buddy 跨面板流水 | 3,014,974 | 3,014,974 | 3,014,974 | 1.0358× |

候选比官方多 104,199 cycles，距离 1.05× 上限还剩 41,339.75 cycles，达到性能目标。相对原基线，周期减少 36.96%，加速 1.5864×。各版本两轮间的周期极差均为零。六次测试的预热与正式调用共 12 份输出，每份均逐位匹配 1,048,576 项，护栏完整，输入包含 37 项 INT32 回绕。

完整原始证据保存在仓库的 `build/aref-panel-pipeline-evidence/` 下。`01-official` 至 `06-candidate` 按启动顺序包含镜像、反汇编、计时日志和输出读回。`systemc-summary.json` 可用上述报告工具重新计算，`gemm1024_report.json` 另附预热采样摘要。首轮官方监控程序中断后，从仍在运行的原模拟进程完成读回，未重启内核。其计时、两份输出和 UART 均与第二轮逐字节一致，恢复方式记录在报告中。

另对同一镜像的预热前 65,536 cycles 采样。在观察到的 K512 和输出块边界，候选相邻 MMA 的启动间隔均为 16 cycles，和该模型的连续 MMA 间隔一致。旧基线的三个 K256 面板边界约为 612、610、643 cycles，输出块边界约为 856 cycles。候选将 B 保留在同一 N 列带的各个 M 块之间，静态 DMA 从旧基线的 72 MiB 降到 25 MiB。

剩余差距集中在低半 K 与上一块 RVV 加法交错的区间，以及 Acc 存储和下一块首乘交接的少量发令间隙。该段采样中，每个稳定的 32×64 输出块，官方用 5,617 cycles，候选用 5,819 cycles。这些局部数据用于定位瓶颈，性能验收使用上表的完整调用。

这轮测试保持所有 K32 步的原始顺序，没有采用跨块末组 B 的 K 重排，测试当时开关默认关闭。当前默认与支持范围见本页开头。上述结果来自 SystemC，FPGA 的独立复测见下一节。官方使用行主序 DDR，Buddy 使用预打包 DDR，主机布局转换的耗时未包含在上述内核周期中。

正确性还覆盖 8 种合法形状、6 组随机或极值输入和 3 种队列深度，共 144 次主机回放。完整 1024³ 的自检 BIN 从启动入口执行到结束，341,908 次设备发令与计划一致，输出和护栏通过。最终 `ninja -C build check-buddy` 有 865 项通过、6 项不适用，没有失败。

## FPGA 复测

2026 年 12 月 29 日通过 performance 网页服务，在同一块 Patch15 FPGA 上按官方、候选、官方、候选顺序执行。硬件提交为 `ab6f32dc3c7197d5bdaea222f6b02d3d8a9e7b79`，时钟为 18,432,000 Hz。每次独立启动，先预热一次，再测一次完整内核调用。

| 版本 | 第一次 cycles | 第二次 cycles | 平均 cycles | 相对官方 |
| --- | ---: | ---: | ---: | ---: |
| 官方 #49333 原始 BIN | 2,116,927 | 2,117,091 | 2,117,009 | 1.0000× |
| Buddy 跨面板流水 | 2,986,753 | 2,986,634 | 2,986,693.5 | 1.4108× |

本轮候选比官方多 869,684.5 cycles，周期高 41.08%，**未达到 1.05× 验收线**。官方两次极差为 164 cycles，候选为 119 cycles。此前 SystemC 的 1.0358× 结论仅适用于该模型，不能用来判断 FPGA 已经达标。FPGA 使用 Patch15，SystemC 使用 Patch18，两组结果分别统计，硬件差异和模型时序的具体影响仍需进一步定位。

四次正式输出各 1,048,576 项逐位通过，护栏全部完整。双方使用同一份官方输入，包含 37 项 INT32 回绕。官方按行主序存储 DDR，候选按 32×256 的 A、64×256 的 B 和 32×64 的 C/D 预打包。输入生成、打包、描述符安装、预热、清理、结果校验和串口输出均在计时外。预热只检查执行状态，没有另做全量输出比较。

计时均包含各自完整内核的 DMA 控制设置、矩阵与向量执行、结果写回、最终栅栏和状态读取。双方原生初始化与状态检查内容有少量差异。候选生成的 `bdl_program` 与 SystemC 已验证版本的 6,948 字节机器码完全相同，SHA256 为 `9ee2fb77fc85e250a32ac2f4eb1b70b0d937fece602f9693ecea339fcfb72c2d`。本轮只重建了适配 FPGA 的启动与自校验外壳，没有改变调度。

原始证据位于 `build/aref-panel-pipeline-evidence/fpga/`。四个任务编号依次为 78936、78949、78953、78955，每个任务目录保存上传请求、服务状态、归档 BIN 和 UART。两次候选 UART 均含完整的 `BDL PASS matched=1048576 guards=pass`，同时服务附加了 `terminal report not confirmed; output may be incomplete` 警告。该警告保留在汇总中。两份归档候选 BIN 均与上传文件逐字节相同，SHA256 为 `01bb9d4d808a44561abd48d353f6d907f9d489f8c4480bb46aa0fae13288d42e`。

独立机码审查已排除将预热、打包、校验或串口输出误计入的情况。另发现官方原始 FPGA 外壳未显式写 RVV CSR `0x804`，本项目当时使用的官方模拟外壳和候选外壳均将其设为 1。首轮未做同板单变量实验或运行时 CSR 读回，仅凭这组结果无法确定该配置的影响。详细审查保存在证据目录的 `discrepancy-review.txt`。

可用以下命令从归档记录重新核对并汇总本轮结果。

```bash
python3 build/aref-panel-pipeline-evidence/fpga/summarize.py
```

### RVV 访存回执的单变量实验

同日在同一块 Patch15 FPGA 上交替测试两轮。Buddy 两份 BIN 仅在文件偏移 `0x21ed` 相差一位，将 `0x804` 从 1 改为 0。矩阵发令顺序、DMA、事件和计时范围均保持不变。下表以首轮官方原始 BIN 的均值 2,117,009 cycles 为参照。

| Buddy 回执时机 | 第一次 cycles | 第二次 cycles | 平均 cycles | 相对官方原版 |
| --- | ---: | ---: | ---: | ---: |
| LSU 退休时（1） | 2,987,086 | 2,986,795 | 2,986,940.5 | 1.410925× |
| 二级译码接纳时（0） | 2,146,698 | 2,146,826 | 2,146,762 | **1.014054×** |

仅提前回执，完整调用平均减少 **840,178.5 cycles（28.13%）**，消除了本轮原模式与首轮官方均值差距的 96.58%。早回执仍比官方多 29,753 cycles，诊断镜像达到 1.05× 验收线。四次任务依次为 #79122、#79124、#79162、#79164，正式输出各 1,048,576 项逐位匹配，护栏完整。四份 UART 均有完整 PASS 行，也保留了服务未确认终止报告的警告。

官方代码的反向对照也显示相同趋势。两份诊断镜像分别显式写入 0 和 1，各运行一次，#79168 用时 2,117,269 cycles，#79169 用时 2,890,676 cycles。推迟回执增加 773,407 cycles。两次均通过逐位和护栏检查，单独统计，不计入官方原版均值。

稳态中，标量核 E6 交替提交当前块的矩阵指令和上一块的向量加法。提前回执允许 E6 更早继续发令，DMA 仍须等 E7 确认 RVV 写完 D 才能取数。本轮 UHD 采集未能进入待触发状态，计时采用关闭波形导出的完整调用。实验确认了回执模式对总周期的影响，尚无新波形可将节省的周期逐拍分配到各处停顿。

修复已落到设备配置层。`runtime/board.h` 仅在 `BDL_PANEL_PIPELINE` 下显式设置 `0x804=0`，普通 RVV 等待和 ReLU 路径仍设置为 1。ARef 依赖、矩阵调度和事件完成链均保持不变。构建器核对生成宏、计划、回执模式及初始化顺序，拒绝漏写和后续覆盖。BIN 回放器要求早回执路径保留 E7 完成确认，之后才允许 DMA 写回，末端栅栏不能替代这项确认。

从当前 MLIR 工具重新生成的 ARef、BDL、C 和计划与诊断版本逐字节一致。源码重建的完整 BIN 与两次早回执诊断任务的归档也逐字节一致，SHA256 为 `a50738fca3c29fb71e5c789ecea5d62fe3eecd1d3d06bf9e098e3870692956a6`。此外，64×128×1024 的源码生成设备程序通过 8,192 项逐位比较、护栏检查和三种队列深度检查。更新后的 BDL 回归测试 53 项全部通过。

离线 V2 时序模型尚未覆盖提前回执的行为，具体限制见 [V2 说明](PhysicalV2.md)。当前候选的性能验收使用 FPGA 完整调用的 `mcycle`。原始诊断记录与汇总见 `build/aref-panel-pipeline-evidence/fpga/investigation/` 下的 `runs/` 和 `investigation-summary.md`，源码版独立板测记录见同目录的 `source-acceptance.md`。

### 源码修复后的 FPGA 验收

2026 年 12 月 29 日，按指定板卡改投 FPGA0，实际硬件为 Patch19.1，提交 `d6901579de42c8f77b7ab188c229b99e242012dc`，时钟为 18.432 MHz。按候选、官方、候选、官方顺序独立启动，均先预热一次，再计一次完整内核调用。

| 版本 | 第一次任务 | 第一次 cycles | 第二次任务 | 第二次 cycles | 平均 cycles |
| --- | --- | ---: | --- | ---: | ---: |
| 官方原始 BIN | #79292 | 3,212,489 | #79340 | 3,212,685 | 3,212,587 |
| Buddy 源码修复版 | #79288 | 3,189,718 | #79300 | 3,189,013 | 3,189,365.5 |

候选平均周期为官方的 **0.992772 倍**，加速比为 **1.007281×**，达到 1.05× 验收线。两轮官方极差为 196 cycles，候选为 705 cycles。四次输出各 1,048,576 项逐位通过，护栏完整，两处计时字段一致。两份候选 UART 均有完整 PASS，同时保留服务的终止报告未确认警告。

本轮继续使用相同逻辑输入，官方为行主序 DDR，Buddy 为预打包 DDR，输入布局转换与校验均在计时外。双方计时包含各自内核设置、DMA、矩阵和向量执行、结果写回、最终栅栏与状态检查。未采集新波形。Patch19.1 的绝对周期与 Patch15 差异较大，当前资料不足以将差异归因到某项硬件变更，两版成绩分别统计。

改投前在 Patch15 的 FPGA5 上还得到官方 #79263 为 2,117,317 cycles、源码候选 #79267 为 2,147,159 cycles，双方均逐位和护栏通过。这一对仅作补充，不计入 FPGA0 的两轮均值。FPGA7 的 #79212 和 FPGA5 的 #79278 原排队任务已排除，其取消接口要求管理员权限，未确认取消，后续自动提交已停止。

独立复核与原始归档位于 `build/aref-panel-pipeline-evidence/fpga/investigation/`。`source-acceptance.md` 和 `.json` 记录两轮验收，`fpga0-final/runs/` 保存请求、任务状态、归档 BIN 与 UART。`summarize_investigation.py` 可从原始归档重新计算结果。
