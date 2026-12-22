# BDLv1-mini v1 离线验证报告

Tile 内与 Tile 间四种策略的验收、时序估算和重现命令见 [v2 流水验证报告](PipelineValidation.md)。

后续 Patch15 板测见[板级自检](Patch15.md)。

本报告记录 2026-12-18 的单核 INT8 GEMM 与 GEMM + ReLU 验收。三种调度均通过逐位对照。没有连接板卡，`board_run` 为 `false`。下文的搬运量、同步和发射次数来自计划、仿真和反汇编检查。没有测量板上时间、流水重叠或性能增益。

## 环境

| 项目 | 验证配置 |
| --- | --- |
| Buddy 基线 | `origin/main` 的 `bdce02a27af8`，开发分支 `bdlv1-mini-aref` |
| LLVM 子模块 | `163d6a753b58`，LLVM、MLIR 和 Clang 24.0.0git，保持原 gitlink |
| 主机构建 | Linux x86-64，Clang 19、Ninja、Release、LLVM 断言开启，另以全新目录构建两个工具并运行融合样例 |
| 数值工具 | Python 3.12.16、NumPy 2.4.6、主机 GCC 和 G++ 14.3.0 |
| 设备工具 | RISC-V GCC 13.3.0、GNU binutils 2.42，`rv64imafdc_zicsr_zifencei_zve32x_zvl256b`、`lp64d` |
| 参考包 | `gemm-int8-acc-int32-512x512x512-m64-three-slot-handoff-source.zip` |
| 参考包 SHA-256 | `8bf73a22ab1ccff4e73aaa50c619dc0ccf7b07a12e870cbac9a4cad53bd9ef31` |

离线输入为仓库的 MLIR、按种子生成的测试向量和用户提供的离线参考包。交叉编译复用包中的平台支持，矩阵和向量计算来自 Buddy 生成的 BDL。参考包和生成的镜像均不随源码提交。

## 复现

先按 [构建说明](README.md) 准备主机工具。设置 `BDL_OFFLINE` 指向离线资料根目录。以下命令从仓库根目录运行，`-j` 可按可用内存和 CPU 数量调整。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tools=examples/BDLv1Mini/tools
ref="$BDL_OFFLINE/site/assets/kernels/gemm-int8-acc-int32-512x512x512-m64-three-slot-handoff-source.zip"
ninja -C build buddy-opt buddy-translate
llvm/build/bin/llvm-lit -sv -j8 build/tests/ARef build/tests/BDL \
  build/tests/KernelContract build/examples/BDLv1Mini
llvm/build/bin/llvm-lit -sv -j8 build/tests build/examples --filter='BOSCAME|KernelContract'
LIT_OPTS=-j8 ninja -C build check-buddy
python3 "$tools/acceptance.py" --full --seed 42 --check-passes --check-c \
  --reference "$ref" --check-bin -j20 -o build/bdl-acceptance
```

`acceptance.py` 省略 `--full` 时只跑 7 个输入。没有参考包时可省略 `--reference` 和 `--check-bin`。验收程序输出 `summary.json` 和每个输入的报告，报告按模式保存计划统计、校验记录及产物哈希。按 `summary.json` 的 `reports` 数组读取本轮结果。需要保留单个 ELF 和 BIN 时，使用 [统一驱动](README.md#运行一次完整编译)。

## 结果

| 检查 | 本轮通过情况 |
| --- | ---: |
| ARef、BDL、Kernel Contract 和新示例定向 lit | 42 / 42 |
| BOSCAME 和 Kernel Contract 过滤回归 | 54 / 54 |
| `check-buddy` 示例 | 245 通过，2 不支持 |
| `check-buddy` 测试 | 577 通过，4 不支持 |
| `check-buddy` 合计 | 822 通过，6 不支持，0 失败 |
| 独立输入及每种调度的有效输出元素 | 248 个输入，每种调度 6,992,535 个元素 |
| 主机 LLVM 数值与守卫检查 | 2,232 / 2,232 |
| 已发射程序及两种 FIFO 条件下的仿真 | 744 个程序，1,488 / 1,488 次仿真 |
| 生成 C 与模拟 HAL 的自检 | 744 / 744 |
| RV64 交叉编译与静态、动态机器码核对 | 744 / 744，核对 11,870,205 条动态发射 |
| 从裸机 BIN 启动并执行到 UART 成功和 WFI | 744 / 744 |

两项定向 lit 与全仓测试有重叠。主机执行的是每个输入共享的原始程序、Tile IR、ARef 优化前后和五项独立优化的同步展开，合计每个输入 9 次。网格样例实际执行原始 PID 循环和尾块分支。每个输入分别生成串行、显式双缓冲和排空合并三种程序。仿真以队列限制 0、1 分别执行，0 将命令尽量推迟到等待处退休，1 强制单项队列反压。

另一次将两个套件合并用 12 个 worker 运行 lit 时，已有示例 `VIRDialect/vector-saxpy-fixed.mlir` 的计时检查偶发失败。它要求输出带小数点，实际可能打印 `0`。用 LLVM 原生 `mlir-opt` 降低得到与 Buddy 逐字节相同的 IR，独立执行 64 次有 10 次输出 `0`。该示例复跑通过，未改动原有测试。六项不支持的测试均在本次新增目录之外。

### 数值矩阵

- 固定的 M×N×K 包含 1×1×1、16×16×32、17×19×33、32×32×256、32×32×512、32×32×768、64×64×1024、128×1024×128、196×768×768、512×512×512。
- 边界输入包含 0×19×33、17×0×33、17×19×0、0×0×0 和 1×2×131073。最后一例在零初值下仅累加 `(-128) × (-128)` 即可越过 INT32 正边界。
- 种子 42 的五个随机形状为 82×15×52、95×36×502、29×18×1509、14×87×1517、70×12×1210。
- 以上 20 个形状逐一交叉两种 B 物理布局、三种初值和输出关系、是否融合 ReLU，共 240 个输入。另有 B 步长视图、显式转置、两个原始 Contract 网格、三个巨大零输出和一个显式 K 循环，共 248 个。
- 主机用独立 i64 全矩阵参考，累加后截取低 32 位，再按有符号值执行可选 ReLU。测试向量包括 INT8 两端值、正负随机数和 INT32 溢出边界。设备自检使用独立的固定输入及标量 i64 参考。两处均逐元素比较，容差为零。
- BDL 仿真从已发射程序的 JSON 执行 DMA、寄存器加载、单条 16×16×32 MMA、存储和向量操作。反例测试修改一个合法的 MMA 源寄存器，输出随之改变，确保仿真确实使用发射的操作数。

### 代表性计划

下表均为整次内核的计数。除第一行显式指定 16×16×32 外，其余用 32×32×256 设备分块。同步列计入 Event 等待和 RVV fence。SPM 列为分配的缓冲区字节总和。动态发射包括配置、握手、DMA 参数写入及 RVV 循环中的发射。

| M×N×K 和模式 | DMA 字节 | MMA | 同步 | SPM 字节 | 动态发射 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16×16×32 串行 | 3,072 | 1 | 4 | 3,072 | 70 |
| 32×32×768 串行 | 57,344 | 96 | 8 | 24,576 | 311 |
| 32×32×768 双缓冲 | 57,344 | 96 | 8 | 40,960 | 311 |
| 32×32×768 合并排空 | 57,344 | 96 | 6 | 40,960 | 299 |
| 65×19×257 双缓冲 + ReLU，关闭 B 常驻 | 122,880 | 192 | 21 | 40,960 | 2,211 |
| 65×19×257 双缓冲 + ReLU，开启 B 常驻 | 90,112 | 192 | 21 | 40,960 | 2,187 |
| 128×1024×128 原始网格，双缓冲 | 2,359,296 | 4,096 | 512 | 24,576 | 16,960 |
| 196×768×768 原始网格，双缓冲 | 9,633,792 | 16,128 | 1,344 | 40,960 | 52,248 |
| 512×512×512 双缓冲，原地 C | 6,553,600 | 16,384 | 1,536 | 40,960 | 54,464 |
| 512×512×512 双缓冲 + ReLU，独立 D | 6,553,600 | 16,384 | 1,792 | 40,960 | 185,792 |

65×19×257 的 B 常驻使 DMA 提交次数由 18 次降到 14 次，少读四个 8,192 字节面板。融合程序在 SPM 内执行 384 次 `vmax.vx`，同时保留 1,235 个有效元素。用两个独立输出目录重复构建该样例，`kernel.elf`、`kernel.bin`、`kernel.dump`、`kernel.c`、`plan.json` 和 `validation.json` 逐字节相同。工具链或参考源码变更后需要重新验证。

### 调参和边界

按 [参数扫描命令](Development.md#比较逻辑和物理调度) 为 65×33×257 的独立输出、B 为 [N,K] 的融合算子提交了 1,728 个请求。1,392 个请求发生了参数调整。实际得到的 336 个不同低层程序全部通过数值仿真。

| 离线指标 | 最小值 | 最大值 |
| --- | ---: | ---: |
| DMA 字节 | 114,688 | 294,912 |
| MMA | 135 | 512 |
| 同步次数 | 18 | 315 |
| SPM 字节 | 3,072 | 65,536 |
| 潜在 Bank 冲突对 | 0 | 120 |

另用以下两个相邻的 K 长度跨过二维 DMA 行坐标的上限。两者各自通过主机数值、仿真、生成 C、交叉编译、动态机器码和 BIN 回放。前者每个输入有 65,536 个打包行，后者有 65,568 行并使用三维描述符。

```bash
for k in 524288 524289; do
  python3 "$tools/bdl.py" --shape 1 2 "$k" --layout nk --initial separate --relu \
    --mode double-buffer --check-passes --check-c --reference "$ref" --check-bin \
    -o "build/bdl-limit-$k"
done
```

## 反例与验证边界

- [发射顺序压力测试](Development.md#检查修改后的计划验证器) 在 8 个基础程序上检查了 12,083 次移位。验证器拒绝 11,672 次，其余 411 次在队列限制 0、1、3 下共完成 1,233 次数值仿真，全部逐位一致。这些检查独立于上表的验收矩阵。
- `tests/ARef/invalid.mlir` 覆盖跨代借用、缺失完成依赖、提前释放、遗漏读者、循环回边与作用域。优化回归也包括 B 先于 A 搬运、共享缓冲和展开的 K 面板。
- `tests/BDL/invalid.mlir`、`resources.mlir` 和 `queue-sim.py` 覆盖寄存器提前覆写、SPM 页边界、Event 计数和重绑、描述符在途复用、等待环、未排空的矩阵读取、缺失 RVV 栅栏和最终写回。
- `tests/BDL/device-encoding.py`、`device-trace.py` 和 `replay.py` 检查错误机器字、寄存器角色、错误标量地址、缺失同步与错误执行路径。融合入口使用 e32/m1，检查器要求每次循环只有规定的向量指令，出现额外向量溢出访存会失败。
- 独立 [BIN 回放](Replay.md) 假定引擎同步完成。异步模型的反压和完成顺序由计划验证器和队列仿真另行检查。GNU ld 在每次设备链接时均报告原包裸机链接脚本的 RWX 加载段警告。
- 上板仍要确认参考包的 SPM 映射与冻结、三维 DMA 地址、RVM0 的清除与标量可见握手、`merge-ab-drain` 的前序读取排空、RVV 访存与 DMA 栅栏。使用 [设备步骤](Device.md#上板条件与同步假设) 逐一验证，离线计数不能换算成实测吞吐率。
