# 检查 E6 发射顺序

`inspect_plan.py` 读取经过校验的 `plan.json`，按一个输出块显示 DMA、Event、RVM 和 RVV。终端默认折叠连续矩阵操作与 Event 握手。加上 `--html` 可保存独立网页，离线打开后能筛选引擎、展开操作组，查看寄存器、SPM 地址、步长和等待计数。查看器只依赖 Python 标准库。

## 观察双缓冲与排空

从仓库根目录运行以下命令。也可直接查看 [手工生成的计划](Plan.md)。

```bash
tools=examples/BDLv1Mini/tools
for mode in serial double-buffer merge-ab-drain; do
  out="build/bdl-$mode"
  python3 "$tools/bdl.py" examples/BDLv1Mini/gemm/panels.mlir \
    --mode "$mode" -o "$out"
  python3 "$tools/inspect_plan.py" "$out/plan.json" --html "$out/plan.html"
done
```

上方统计覆盖整个内核。下方是选定输出块的逻辑发射顺序。每个 BDL 操作在 HAL 中可产生多条机器指令，表中没有周期、完成时刻或实测重叠比例。

| 列 | 读法 |
| --- | --- |
| Issue | 单个输出块内从零开始的动态发射序号，省略循环标记和未执行的条件搬运 |
| PC | `plan.json` 的 `program` 数组下标，稳态循环中可重复出现 |
| Phase | 前导 `prologue`、稳态第 i 对 `steady[i]`、尾声 `epilogue` |
| Step | 初始化与首轮预取 `seed`、从第 i 个输入等待开始的 `Ki`、从存储累加器开始的 `out` |
| BDL operation | DMA 的打包块坐标 A[m,k]、B[n,k]、C[m,n]、D[m,n]，以及槽位、寄存器或 Event 操作数 |

示例有三个 K 面板。双缓冲的 K0 先将面板 1 预取到 A1/B1，再从 A0/B0 计算面板 0。K1 可观察到 A0/B0 的第一次覆写。串行模式把下一次 DMA 放在排空之后。`merge-ab-drain` 将中间的排空并入下一次输入等待，标记为 `merged drain`，仍需在板上验证该握手假设。末尾的 E3 等待覆盖 D 写回。

## 检查 B 常驻和融合

```bash
out=build/bdl-relu
python3 "$tools/bdl.py" examples/BDLv1Mini/gemm/relu.mlir -o "$out"
python3 "$tools/inspect_plan.py" "$out/plan.json" --m-tile 0 --html "$out/first.html"
python3 "$tools/inspect_plan.py" "$out/plan.json" --m-tile 1 --html "$out/reuse.html"
```

同一 N 块中，M 块 0 首次搬入 B，M 块 1 复用此前驻留的 B。后一页的 E0 等待计数降为 1。RVM 仍从 B 槽位取数。两页均应在 `rvm.store` 和 E2 确认后看到 `rvv.relu`、`rvv.fence` 和 `dma.store`。

## 定位长 K 循环

```bash
out=build/bdl-long
python3 "$tools/bdl.py" --shape 32 32 2305 -o "$out"
python3 "$tools/inspect_plan.py" "$out/plan.json" --panel 7 --count 3 --expand
```

`--m-tile`、`--n-tile`、`--panel` 都从零开始，默认为 0。`--count` 默认 4，范围 1 到 32。查看器用循环体长度直接跳到目标面板，保留前导和最终写回，并注明跳过的发射条数。`--expand` 在终端逐条打印，网页默认展开所有组。窗口按等待所在的步骤划分，窗口内某次 DMA 可以搬运窗口外的下一面板。
