# 从自检 BIN 回放到 UART

`--check-bin` 在交叉编译完成后，用主机上的 C++17 解释器执行 `kernel.bin`。它从 `_start` 取指，运行设备自己的输入初始化、打包、计算、解包、标量参考和守卫检查，直到 UART 输出成功并执行 `wfi`。解释器仅读取镜像。外层 Python 工具负责将结果和执行计数与 `plan.json` 对照。

## 一次编译和回放

按 [设备说明](Device.md) 准备工具链和可信的离线参考源码包，并设置 `BDL_OFFLINE`。在仓库根目录运行以下命令。

```bash
ref="$BDL_OFFLINE/site/assets/kernels/gemm-int8-acc-int32-512x512x512-m64-three-slot-handoff-source.zip"
out=build/bdl-relu
python3 examples/BDLv1Mini/tools/bdl.py examples/BDLv1Mini/gemm/relu.mlir \
  --mode double-buffer --reference "$ref" --check-bin -o "$out"
```

结果位于 `validation.json` 的 `device.bin_replay` 字段。省略 `--check-bin` 时该字段为 `null`。下方是 65×19×257 融合示例的一次回放结果。

```json
{"matched":1235,"guards":true,"mma":192,"dma":14,"rvv":384,"steps":3102027,"uart_divisor":11}
```

| 字段 | 含义 |
| --- | --- |
| `matched` | 设备自检通过 UART 报出的逐位一致元素数，应为 M × N |
| `guards` | 设备自检报告所有守卫区通过 |
| `mma` | 实际执行的 16×16×32 有符号乘加指令数 |
| `dma` | 实际启动的读写传输总次数，包含 C 输入及 D 写回 |
| `rvv` | 实际执行的 `vmax.vx` 次数，每次处理 8 个 INT32，含填充 |
| `uart_divisor` | 从 UART 的 DLL、DLM 寄存器写入重建的分频值，外层工具对照所选时钟检查 |
| `steps` | 从入口到首条 `wfi` 的取指次数，含标量参考计算 |

该示例使用三个输出块，每块有两个 K 面板。B 常驻使三个输出块共享两次 B 搬入，加上六次 A 搬入以及各三次的 C 搬入和 D 写回，共 14 次。工具链、构建参数或运行时代码变化都可能影响 `steps`。

## 单独复查已有镜像

小端主机只需支持 C++17 的编译器。以下命令无需离线源码包或交叉工具链。

```bash
c++ -std=c++17 -O3 examples/BDLv1Mini/tools/replay.cpp -o build/bdl-replay
build/bdl-replay build/bdl-relu/kernel.bin
```

成功时标准输出仅有一行 JSON。失败时返回非零状态，标准错误提供步数、PC、指令字和已捕获的 UART 文本，可对照 `kernel.dump` 定位。默认最多执行 2³² 步，大型算子的设备标量参考可能超过此限制。独立命令的第二个参数可指定十进制步数上限，例为 `build/bdl-replay build/bdl-relu/kernel.bin 8589934592`。

## 覆盖范围

- 支持单核版 `0x22400` 字节和 Patch15 双核版 `0x32400` 字节 BIN。DDR 从 `0x80000000` 开始，有 256 MiB。单核版页表位于 `0x80020000`。Patch15 将页表移至 `0x80030000`，回放先从 `0x80020000` 执行 Host 引导至停驻，检查设备释放寄存器与入口，再切换到空白的 Device 整数寄存器和 CSR 状态。模型不模拟两核并行和复位时序。按设备写入的 `satp` 和 Sv39 页表检查引擎的恒等映射及访存权限。模型检查引擎 SPM 窗口（单核版 `0x10000000`、Patch15 版 `0x00a00000`）和首次访问后的冻结状态。
- 解释该构建用到的 RV64 整数、乘除、压缩指令及 CSR 操作。按 APB 中真实的 512 位描述符处理二维和三维 DMA，检查自检打包区的 128 字节对齐、方向、坐标、步长、范围和生产者角色。检查 Event 的绑定、到达、等待计数、清除、确认及解绑。
- 逐条执行 Ztt v0.7 的矩阵配置、行加载、MMA 和写回。根据 B 角色位选择操作数，INT32 累加按低 32 位回绕。融合路径检查 `mstatus.VS`、`0x802..0x804`、e32/m1 向量读写、带符号 ReLU 和写回前的栅栏。为检测漏初始化，模型将 RVV 视图和 DMA bypass 的初值设为非零。
- 只覆盖本自检镜像用到的指令和寄存器语义。模型让引擎同步完成，异步队列与反压检查由 BDL 计划验证器和功能仿真器负责。未建模完整特权架构、PMP、异常中断、缓存、总线时序及实际握手。UART 中的周期字段来自模拟步数，结果 JSON 会丢弃该值。性能和异步正确性仍需按 [上板条件](Device.md#上板条件与同步假设) 在硬件确认。

`tests/BDL/replay.py` 能在没有参考源码包和交叉编译器时构造一个 16×16×32 的回放用例。它设置页表和 DMA 描述符、执行一次 MMA 和 32 次向量最大值、逐项检查回写结果，并检验缺失的乘加、错误 Event、缺失同步、越界和异常控制流等反例。
