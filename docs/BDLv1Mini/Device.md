# BDLv1-mini GEMM 自检镜像

## 选择启动布局

单核参考包和 Patch15 双核平台使用不同的复位入口。两种镜像都由一个 E6 执行 GEMM。Patch15 的 Host 负责设置 Device 入口、释放 Device 并停驻。向 Patch15 平台提交时使用完整双核 BIN。

在仓库根目录运行以下命令，先验证一次 MMA。

```bash
ref="$BDL_OFFLINE/site/assets/patch15-int16/unified-p15r102.zip"
python3 examples/BDLv1Mini/tools/bdl.py --shape 16 16 32 \
  --tile-m 16 --tile-n 16 --tile-k 32 --mode serial \
  --check-c --reference "$ref" --check-bin -o build/bdl-p15-first
sha256sum build/bdl-p15-first/kernel.bin
```

工具识别参考包中 `layouts/256/` 的 Host 页与启动源码，使用包内的链接布局和平台驱动。包名中的 INT16 仅描述参考算子，实际执行的是 Buddy 生成的 INT8 GEMM。构建时核对已知 Host 页的 SHA-256，将它作为 ELF 的 `.host` 段链接，并核对 BIN 中的对应字节。Patch15 保留参考包的 `BANK0` 和页表布局。HAL 将计划中的 `0x10000000 + offset` 统一映射到 `0x00a00000 + offset`，覆盖矩阵、DMA 和 RVV 操作。机器码检查按实际平台核对地址。原包与解压目录保持原样。

| 构建输入 | BIN 大小 | Host 引导页偏移 | Sv39 根页表偏移 | UART 输入时钟 |
| --- | --- | --- | --- | --- |
| 单核 INT8 参考包 | `0x22400` | 无 | `0x20000` | 20.2752 MHz |
| Patch15 `unified-p15r102.zip` | `0x32400` | `0x20000` | `0x30000` | 18.432 MHz |

两者的偏移都从 `0x80000000` 开始计算。单核镜像的页表在 Patch15 上占用了 Host 的复位位置，调整时钟或补零都无法将它转换为双核镜像。平台若支持纯串口采集，可先关闭波形导出，确认收到 `BDL BOOT` 和 `BDL PASS matched=256 guards=pass`。平台任务完成且无串口数据时，算子结果仍未知。

## 构建和检查

从 Buddy 根目录运行。需要已编译的 `buddy-opt`、`buddy-translate`、主机 LLVM 工具、Python 和 NumPy。交叉工具链需要 GCC 和 GNU binutils，支持 RV64、`lp64d`、`zve32x`、`zvl256b` 及 `.insn`。离线验证使用 GCC 13。用 `BDL_CROSS_COMPILE` 指定工具前缀，默认为 `riscv64-linux-gnu-`。

将 `BDL_OFFLINE` 设为 `BDLv1-mini-离线资料` 的根目录。以下命令会编译 65×19×257、B 为 [N,K]、独立 C 和 D 的 GEMM + ReLU。它还会执行主机数值对照、各项独立优化回归和设备指令仿真。

```bash
ref="$BDL_OFFLINE/site/assets/kernels/gemm-int8-acc-int32-512x512x512-m64-three-slot-handoff-source.zip"
out=build/bdl-relu
python3 examples/BDLv1Mini/tools/bdl.py examples/BDLv1Mini/gemm/relu.mlir \
  --mode double-buffer --check-c --reference "$ref" --check-bin -o "$out"
```

`--reference` 也接受解压后含 `source/` 和 `vendor/` 的目录。只对可信源码包运行编译。工具复用包中的 `start.S`、`paging.S`、`layout.h`、`link.ld`、平台异常处理、UART、内存和 DMA 库。矩阵代码和调度来自 `kernel.bdl.mlir`。包中的矩阵内核和 Makefile 不参与构建。`SCALE_N=512` 供原包的地址布局头文件预处理使用，实际尺寸由生成的 `kernel.c` 决定。

`--check-c` 用主机 C 编译器执行生成的循环、打包、解包和自检程序，只替换板级 HAL 原语。`--check-bin` 在 ELF 和机器码检查完成后，从镜像入口解释实际 RV64 指令、页表、DMA 描述符、矩阵运算和 UART 输出。后者需要 `--reference` 和主机 C++17 编译器，详见 [BIN 回放](Replay.md)。工具将构建中间文件放入独立临时目录，用固定对象名避免 ELF 符号表包含随机临时文件名。

若已有 `kernel.c`，可单独重建设备产物。独立命令把检查结果输出为 JSON，已有 `validation.json` 仅由完整流水线更新。

```bash
python3 examples/BDLv1Mini/tools/device.py --out "$out" --source "$ref"
```

产物为 `kernel.elf`、`kernel.bin` 和 `kernel.dump`。原包链接脚本把裸机代码和数据放在同一个可读、可写和可执行的加载段，GNU ld 可能报告 RWX 警告。镜像供独占该地址空间的单核裸机使用。

检查器核对 ELF64 小端 RISC-V 入口及 `bdl_program` 中实际发射点。Ztt v0.7 使用操作码 `0x2b`，M 编号 0–7，Acc 编号 8–15。B 加载在目标字段设置角色位，编码为 16 加 M 编号。举例来说，`Acc0 += M0 × M4` 对应 `0x9440042b`。检查器将矩阵寄存器组合和 Event 编号与生成的 HAL 调用集合比较，还检查 DMA 到达与提交相邻、同步指令、RVV 的 e32/m1 序列及额外的向量溢出访存。编译器可合并或复制循环出口，`device.static_instructions` 统计静态指令位置。`plan.json` 的 `stats` 统计循环执行时的计划工作量。

当输出目录有 `plan.json` 时，构建工具还会运行 `device_trace.py`。它从 GNU objdump 输出读取 `bdl_program`，沿实际控制流解释 RV64 整数运算、栈、条件分支和循环，并按 256 位 VLEN 处理 `vsetvli`。对每条发射指令，将机器字的固定字段和实际标量操作数与展开的计划逐项比较，覆盖下列信息。

- Ztt 形状、数据类型、SPM 地址、字节步长和 MMA 寄存器三元组。
- DMA 描述符、方向、生产者角色、块尺寸、二维和三维坐标。
- Event 绑定掩码、期望计数、到达、清除、CSR 读取和解绑顺序。
- RVV 的有效向量长度、读写地址、带符号最大值和最终栅栏。

`device.dynamic_issues_checked` 记录核对的动态指令数，包含 DMA 参数写入、所有矩阵配置和每次 RVV 循环中的指令。空输出为零。如果采用了尚不支持的标量指令，检查会失败。仅在单独调用 `device.py` 时可加 `--static-only` 跳过控制流检查。跳过时或缺少 `plan.json` 时该字段为 `null`。反汇编检查只覆盖 `bdl_program` 内的控制流和发射操作。可选 BIN 回放进一步覆盖设备初始化和自检数值，仍需在板上确认实际握手和时序，`board_run` 保持为 `false`。

## 设备 ABI 和数据布局

| 区域 | 用途 |
| --- | --- |
| `0x80000000` | 镜像和 `_start` 入口，前 1 MiB 用于可缓存的引导、页表和栈 |
| `0x80020000` | 单核版页表或 Patch15 Host 引导页 |
| `0x80030000` | Patch15 页表，含 2 MiB 的引擎 SPM 映射 |
| `[0x80200000, 0x90000000)` | 254 MiB 非缓存 DDR，容纳原始矩阵、填充快照和守卫区 |
| `0x00a00000` | 手册默认 SPM 地址，Patch15 的 CPU 与引擎共用此窗口 |
| `0x10000000` | 单核参考包重配的引擎 SPM 窗口，实际可用 4 × 64 KiB |
| `0x00050000` | 16550 UART，按 32 位对齐访问 |

`runtime/selftest.c` 在启动后生成有符号输入和 C 的边界值。默认测试中 A/B 原始地址故意偏移 1 字节，C/D 偏移 4 字节，保留元素对齐。默认路径通过 `runtime/pack.h` 先为所有输入生成快照，再允许设备写入。自检为 A、B、C、D 分配互不重叠的 128 字节对齐打包区，满足 patch6 的 32 字节最低对齐要求。独立快照允许预取和跨块共享。v2 在 `nm` 遍历中可常驻 B，在 `mn` 遍历中可常驻 A。实际地址、DMA 坐标和完成事件按[目标输出块](Wavefront.md)计算。原地更新只在解包时覆盖外部 C。所有区前后各有 64 字节守卫。

在同一裸机程序中复用内核时，按 `runtime/selftest.c` 的包含顺序引入生成的 `kernel.c` 和 `runtime/gemm.h`，先调用一次 `setup_board()`。调用者为原始矩阵和下表四个打包区预留 DDR，随后调用 `bdl_gemm(staging, a, b, c, d)`。返回的 `struct bdl_result` 含 `ok` 和 `cycles`。入口检查地址范围、元素对齐、打包区 32 字节对齐和所有可写区的重叠。原地版本要求 C、D 指针相同。独立输出版本禁止 D 与任一输入重叠。参数无效时返回 `ok=false`，保留输出及工作区原值。M 或 N 为零时执行空程序并返回零周期。

设 `mt`、`nt`、`p` 分别是 M、N、K 方向向上取整的块数，`TM`、`TN`、`TK` 是硬件分块。手册第 7.5 节规定 mini 的描述符 RAM 有 64 个槽位，APB 访问限定在 `0x00c50000..0x00c50fff`。DMA 描述符 0–3 在执行前一次安装并读回核对，执行中保持只读。空区省略描述符。

| 描述符 | 打包区形状 | 元素 |
| --- | --- | --- |
| 0，A | `[mt,p,TM,TK]` | INT8 |
| 1，B | `[nt,p,TN,TK]` | INT8 |
| 2，C | `[mt,nt,TM,TN]` | INT32 |
| 3，D | `[mt,nt,TM,TN]` | INT32 |

原始 B 为 [K,N] 时打包过程完成转置。[N,K] 输入直接按 K 连续方向打包。尾块缺失区域及无 C 时的输入累加区均填零。D 解包只复制有效区域。若二维 DMA 行数超过 65536，描述符增加第三维，每片 4096 行，单块不会跨片。这条路径已通过长 K 交叉编译，三维坐标寻址仍需板测。

打包额外需要 `(mt*TM + nt*TN)*p*TK + 8*mt*TM*nt*TN` 字节 DDR。构建工具和设备端都会检查总空间。若超出当前镜像预算，需要调整内存布局或采用分批打包。设备计时不包括打包和解包成本。

[单面板 GEMM](WideGemm.md) 可选 `--direct-cd`。描述符 2、3 此时表示完整的行主序 `[M,N]`，行跨度为 `4*N` 字节。DMA 坐标按元素写入 `(m*TM, n*TN)`，SPM 内仍为紧密排列的 `[TM,TN]`。运行时先验证地址、工作区和别名，再分别判断 C 和 D。原始地址为 128 字节对齐时直接使用外部矩阵，未对齐时独立回退到行主序暂存区。调用者仍须预留两块暂存区。A/B 保持打包路径。直传自检默认对齐 C/D，主机回归另用 4 字节偏移覆盖回退。

## 上板条件与同步假设

1. 确认目标为对应参考包的 E6 集成，DDR、PMP/PMA、SPM 引擎映射和 UART 与上表一致。启动程序会修改 PMP、分页和 SPM 配置，并占用上表所列内存。
2. 配置串口为 115200、8N1。默认分频值在单核版为 11，在 Patch15 为 10。若 UART 输入时钟不同，可通过 `--uart-clock-hz` 指定频率，必须能整除 1,843,200 且分频值在 1 至 65,535 之间。
3. 用板级加载工具将 BIN 装到 DDR `0x80000000`，或按 ELF 加载段装入。单核版以 M 模式从该入口启动一个 hart。Patch15 使用平台提供的双核启动方式，由 Host 引导页释放 Device。参考启动代码关闭中断并检查 E6 指令预取配置。实际板级烧录工具和复位操作由目标环境决定。
4. 建议先运行 `--mode serial` 的 16×16×32，再运行双缓冲和融合。比较三种调度时保持相同的输入、分块和编译选项，分别记录镜像哈希、板级配置及 UART 结果。

按硬件与编程手册第 7.1 节，首次 SPM 访问会冻结地址窗口。启动程序在窗口未冻结时配置 Local，在已冻结时检查已有映射，并读回基址、末地址及错误状态。建议从完整复位后启动。若冻结的窗口与镜像不匹配，应先按手册执行排空和恢复，或在板级重新复位。设备错误后先检查相关状态寄存器，避免在事务仍在途时重用内存或 Event。

非空程序发射前会清零 `DMA_BYPASS_CFG`。融合或使用 RVV 事件的入口另启用 `mstatus.VS`，将 CSR `0x802`、`0x803` 设为零以使用线性视图。通常将 `0x804` 设为 1，向量访存等 LSU 退休才返回回执。仅[跨面板流水](PanelPipeline.md)将其设为 0，在二级译码接纳时返回回执，仍须等 E7 确认向量存储完成才能提交 DMA 写回。构建工具核对相应机器字。空输出不依赖任何引擎，编译器可以移除未使用的配置。

使用 RVM 等待端的路径采用参考包的 RVM0 事件目标和 `m.wfe → m.clear → csrr x0,0x811 → 解绑` 序列。解绑时使用 `li rd, 0` 将零写入普通寄存器，再将该寄存器编码为 Event 控制指令的 `rs1`。Patch15 板测中，直接使用 `x0` 的 Event 1 解绑指令 `0x0100100b` 触发了非法指令异常（`mcause=2`）。此约束对应参考包 64 版的 `ZERO_GPR`，不适用于要求 `rs1=x0` 的 `m.clear`。CSR 访问承担排序作用，CSR 数值没有作为完成标志。板上需确认标量在清除握手前无法越过该序列重新绑定事件或读取结果。采用 RVV 等待端的路径使用 `v.wfe → v.clear → v.inquire` 和依赖解绑，具体完成条件见[跨面板流水](PanelPipeline.md)。DMA 成功到达代表对应传输完成，返回前必须消费最终写回事件。普通 `fence` 不能代替 DMA 完成等待。

`merge-ab-drain` 另外要求 A/B 只有同一个 RVM 读者，`m.wfe` 排空全部先前矩阵读取，且下一次覆写前标量可观察到排空完成。它只消除可证明被后续等待覆盖的同步。先用至少三个 K 面板测试首次槽位覆写。融合路径在 RVM 存储完成后才发射 RVV，`vle32.v → vmax.vx → vse32.v` 使用单个 v8 组，随后 `fence iorw, iorw` 排序 RVV 写入与 DMA 提交。需要确认目标配置允许 RVV 访问同一引擎窗口并满足该栅栏语义。

## 串口结果

启动会打印 `BDL BOOT`。Patch15 自检在计时结束后依次输出 `guard 0` 至 `guard 7`，每行附有缓冲区起始地址和字节数（十六进制）。每次打印后排空串口，再检查该区两端的守卫。全部通过后打印 `verify` 并对照标量结果。日志中断时可据此定位最后进入的检查。仅出现进度行或平台显示 completed 都无法确认结果。成功行形如 `BDL PASS matched=1235 guards=pass cycles=0x...`。设备按原始矩阵独立做标量 i64 累加，截取低 32 位后进行可选的有符号 ReLU，逐元素比对。计时从调用 `bdl_program` 前到最终栅栏后，包含流水线执行及等待，排除初始化、描述符安装、打包、解包、UART 和标量验证。仅在成功行中报告。板端测试模式使用固定输入，与主机随机种子相互独立。

| `BDL FAIL reason` | 含义 |
| --- | --- |
| `0x01` | 意外 PPMU 中断 |
| `0x02`、`0x03` | 页表或 TLB 启动失败、DMA 端口绑定失败 |
| `0x04` | SPM 窗口读回不匹配，或启动时 SPM 存在残留错误 |
| `0x10..0x13` | 对应编号的 DMA 描述符打包、安装或读回核对失败 |
| `0x20`、`0x21` | 矩阵状态异常、DMA 错误或事件超时 |
| `0x22` | SPM 配置、不可纠正 ECC 或协议错误，检查 `0x00c10000[3:1]` |
| `0x23` | RVV 访存异常，检查 `0x00c4029c[3:0]` 和 `0x00c402a8..0x00c402b0` |
| `0x30` | DDR 空间不足 |
| `0x31` | GEMM 入口发现无效地址、对齐或别名 |
| `0x40..0x47` | 原始 A/B/C/D 或打包 A/B/C/D 守卫损坏 |
| `0x50` | 数值不同，前一行给出首个错误的下标及期望值、实际值 |

异常会打印 `BDL TRAP` 和 `mcause`、`mepc`、`mtval`，可用 `kernel.dump` 定位。程序打印结果后刷新串口并进入 `wfi` 循环。硬件等待没有软件超时，若仅有启动行，需结合板上跟踪检查 Event 握手、DMA 和 TLB。
