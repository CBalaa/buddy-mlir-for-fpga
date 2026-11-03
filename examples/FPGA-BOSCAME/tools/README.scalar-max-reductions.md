# FPGA FP32 max 规约的临时标量绕过

FPGA 构建默认向 `lower-bosc-ame` 传入
`scalar-f32-max-reductions=true`。实现位于 C++ lowering pass，使用有界的
函数入口 scratch、volatile 向量快照、逐 lane volatile 标量加载和标量 SSA
accumulator；保留其余向量运算。汇编工具只拒绝残留指令，不实现 max 替换。
这是软件绕过，不代表已经确定硬件根因；原始失败镜像和
`reference/rvv_max_reduction_probe` 证据保持独立。

支持固定一维 FP32 `vector.reduction` 的 `maxnumf`、`maximumf` 和
`maximumnumf`，有无显式 seed 均可。没有 seed 时从首 lane 初始化，避免使用
额外的非 NaN identity 改变全 NaN 输入的结果。各形式分别使用对应标量运算，
不将 propagating maximum 偷换成 maxnum；保留 fastmath 属性及原算子契约。
`maxnumf` 对混合有符号零允许任一符号；`maximumf` / `maximumnumf` 保留
正零优先的语义。该绕过沿用 MLIR/LLVM 的非 strict 浮点契约，不增加对动态
浮点环境或 NaN payload 的额外承诺。

masked、scalable、零维和并发/未知 region 中的 FP32 max 会在转换前明确
报错。padding 或 tail 已由上游 materialize 成输入向量 lane 时仍逐 lane
参与，不跳过零。函数入口 scratch 大小取同一函数所需最大 lane 数，不在
循环内累计分配；实际四个文本模型均为 `vector<16xf32>`、64 bytes。

GTE、XLNet、ELECTRA 和 E5 已保存的实际 IR 都是显式标量 accumulator 的
`maxnumf vector<16xf32>`。量化先取 abs，逻辑初始化为负无穷；循环累计和
padding 分支保留。具体数值与硬件验证记录位于各模型独立输出目录。

正常 FPGA `make` 同时启用 ordered add 和 max 的 C++ 标量化，无需 clean。
只有硬件诊断需要恢复原指令：

```bash
make ALLOW_VECTOR_MAX_REDUCTIONS=1
make ALLOW_VECTOR_MAX_REDUCTIONS=0
```

该开关与 `ALLOW_VECTOR_ORDERED_REDUCTIONS` 独立。共享
`ordered_reduction_policy.mk` 的 stamp 记录两个值，LLVM lowering、汇编过滤、
ELF 审计使用同一策略；切换 `0 → 1 → 0` 会重新生成 LLVM 及后续产物。
模型 `common.mk` 还把组合选项写入 `.compiler-inputs.json`。
使用新的 `KERNELS=/absolute/new/output/kernels` 和模型 builder 的 `--output`
可保留历史失败构建。

编译器两个入口的默认值都是 false，非 FPGA 调用不改变。直接使用：

```bash
buddy-opt kernel.boscame.mlir \
  --lower-bosc-ame="scalar-f32-ordered-reductions=true scalar-f32-max-reductions=true" \
  -o kernel.llvm.mlir
```

`lower-bosc-ame-tile` 接受相同 max 选项。FPGA 汇编过滤默认策略传入
`--reject-vector-max-reductions`；最终 `check_nr_elf.py` 默认按原始机器码
拒绝 `vfredmax.vs`，包括未解码或伪装成 `.word` 的编码。诊断必须显式传入
`--allow-vector-max-reductions` 才能放行；该开关不放行 ordered add。
仍需检查受影响函数实际包含标量加载/比较；没有 `vfredmax` 本身不等于数值
通过，也不能替代 scheduler 回传数据后的本地按位验证。

集成回归 `tests/Conversion/LowerLinalgToBOSCAME/fpga-max-reduction-policy.py`
验证独立开关、无 clean 增量重编译、过滤器拒绝与机器码审计；编译器语义回归
与真实失败输入、边界和整模型板测分别验证数值。
