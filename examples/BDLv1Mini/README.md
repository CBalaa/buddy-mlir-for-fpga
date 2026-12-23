# BDLv1-mini INT8 GEMM 示例

从仓库根目录运行。构建依赖、镜像选项和完整产物清单见 [后端说明](../../docs/BDLv1Mini/README.md)。

```bash
ninja -C build buddy-opt buddy-translate
ex=examples/BDLv1Mini
python3 "$ex/tools/bdl.py" "$ex/gemm/relu.mlir" --pipeline both --check-passes --check-c -o build/bdl-relu
python3 "$ex/tools/inspect_plan.py" build/bdl-relu/plan.json --html build/bdl-relu/plan.html
```

单面板 GEMM 的 32×64 排程、256³ 板测数据和参数扫描见[寄存器复用与跨块交接](../../docs/BDLv1Mini/WideGemm.md)。

通过 `--pipeline serial`、`intra`、`inter`、`both` 选择串行、仅块内、仅块间或两者同时启用。下例固定搬运量，一次编译四份程序，并在 `build/bdl-compare/comparison.html` 生成可离线查看的对比及时间线。使用 `--order auto` 并去掉两个 `--no-*` 参数可让调度器根据共享机会选择遍历方向。运行结果的含义见[流水验证](../../docs/BDLv1Mini/PipelineValidation.md)。

```bash
python3 "$ex/tools/compare.py" --shape 64 64 768 --relu \
  --no-reuse --no-resident -o build/bdl-compare
```

| 输入 | M × N × K | 观察点 |
| --- | --- | --- |
| [gemm.mlir](gemm/gemm.mlir) | 32 × 32 × 512 | 普通 `linalg.matmul`，B 为 [K,N]，原地累加 C |
| [panels.mlir](gemm/panels.mlir) | 32 × 32 × 768 | 已分块 K 循环，B 为 K 连续视图，第三个面板复写槽 0 |
| [zero.mlir](gemm/zero.mlir) | 17 × 19 × 33 | 零初值和三维尾块 |
| [transpose.mlir](gemm/transpose.mlir) | 17 × 19 × 33 | `memref.transpose` 视图，输入存为 [N,K] |
| [relu.mlir](gemm/relu.mlir) | 65 × 19 × 257 | 独立 C 和 D、B 常驻、INT32 回绕后执行 RVV ReLU |
| [matmul128.contract.mlir](../../tests/KernelContract/Inputs/matmul128.contract.mlir) | 128 × 1024 × 128 | 从现有 Contract 网格恢复 GEMM |
| [kernel.contract.mlir](../../tests/KernelContract/Inputs/kernel.contract.mlir) | 196 × 768 × 768 | 运行原始 PID 分支，验证 M 尾块和重建结果 |

也可从尺寸生成普通 MLIR。尺寸顺序固定为 M、N、K，`--layout` 可取 `kn`、`nk`、`strided`，`--initial` 可取 `zero`、`inplace`、`separate`。当指定文件时，这些语义从文件读取。

```bash
python3 "$ex/tools/bdl.py" --shape 512 512 512 --layout nk --initial separate \
  --relu --check-c -o build/bdl-512
for mode in serial double-buffer merge-ab-drain; do
  python3 "$ex/tools/bdl.py" "$ex/gemm/panels.mlir" --mode "$mode" -o "build/bdl-$mode"
done
```

在 [开发者指南](../../docs/BDLv1Mini/Development.md) 中查看如何调参和执行回归。需要 ELF 和 BIN 时，按 [设备说明](../../docs/BDLv1Mini/Device.md) 增加 `--reference`，加 `--check-bin` 可在主机回放到 UART 自检完成。
