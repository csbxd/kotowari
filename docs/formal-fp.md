# 文本主干的 BF16 舍入与规约

[验证入口](../formal/fp/verify.py)检查 **固定算子语义下，两个源码计算图是否只在已声明的浮点规约树内允许重排**。参考是 [Transformers 5.19.0 的 Muse Glimmer](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) 原生 BF16、eager attention、推理模式。SP 是 kotowari 在该图上的扩展。

这是有前提的源码级结论。它不能单独证明实机最终 logits 的全部偏差都来自规约顺序。要得到该结论，还须满足下文的后端与数据对应条件。程序不加载模型权重，不比较 token 或相似度。

## 复现

在仓库根目录使用 Python 3.10 以上版本和支持 C++17 的主机编译器。以下命令使用独立环境，无需 GPU、CUDA 或 PyTorch。

```bash
uv run --no-project formal/fp/verify.py --mutations
```

如需仅安装求解器和上游源文件所在的 wheel，可改用下列命令。

```bash
python3 -m venv build/fp-venv
build/fp-venv/bin/python -m pip install --no-deps z3-solver==4.15.4.0 transformers==5.19.0
build/fp-venv/bin/python formal/fp/verify.py --mutations
```

也可只安装 Z3，传入 `--upstream /path/to/modeling_muse_glimmer.py`。两种方式都要求文件的 SHA-256 为 `2dd688c837bb0ec1f2dd968edaf440953d15b3121e58b1b097c6d78bbdc65399`。脚本校验后才执行选中的 AST。升级上游时需要重新核对代码切片与算子解释。

`MATCH` 统计符号项、带重数的规约输入和有序调用事件。`UNSAT` 表示 Z3 证明该行命题的否定不可满足。有条件的命题会先检查前提可满足。定值反例的命题是两种公式在给定输入上产生不同 BF16 位型。源码不匹配、编译失败、反例失效、前提为空、反例查询返回 `sat` 或 `unknown` 都会使程序非零退出。

## 怎样比较不同的规约树

令 `b(x)` 表示 FP32 按最近偶数舍入为 BF16 后精确扩回 FP32。检查器为每个具有独立语义的入口赋予不同符号。例如，同一行的 6656 个残差分量、增益、分片结果和 SP 方向分量各有各的名字。

1. 对单个算子，逐元素比较具有顺序与括号的表达式。常数按 FP32 位型比较。一个 `b` 不能跨越乘法、加法、激活、归一化或点积边界。已舍入值的再次舍入由 Z3 证明可消去。
2. 在指定的求和、最大值和点积入口，核对原语、精度及所有输入的多重集。求和许可初始化的正零，最大值许可负无穷。表达式内部的加法仍保留原先的结合顺序。SP 点积保留 FMA 操作数对，和逐项先乘后加是不同约定。
3. 为每次规约结果引入独立符号，并检查它在后续表达式中的使用位置。第二次 RMS 的平方和必须依赖第一次 RMS 后的 BF16 值。分条 softmax 要先合并整行最大值，再合并整行指数和，最后再除并舍入。前一次规约的改变可以传到后续所有计算。
4. 若给已对齐的规约指定同一棵合法树，则输入相同的逐元素表达式产生相同输出。可沿数据依赖依次替换规约树，得到另一条路径。这个条件论证允许对应的中间数值乃至最终输出不同。它没有使用浮点加法结合律，也没有假设存在统一误差阈值。

[上游解释器](../formal/fp/oracle.py)在符号张量上执行原文件的函数及语句段。对照侧用 [主机解释器](../formal/fp/trace.cpp)编译真实 [ops.cuh](../cuda/ops.cuh) 和 [native_attention.cuh](../cuda/native_attention.cuh) 的算术。用符号替代 `float`、BF16 和当前位置，用逐项复制替代打包访存，另行解释跨线程规约。它保留源码中的循环、算子、数值常量和转换位置。

| 检查位置 | 核对内容 |
|---|---|
| 入口与出口 | 原始 embedding 的无增益 RMS，BF16 边界，独立的首层 centered RMS，最终不加 1 的带权 RMS。视觉只检查注入文本主干后的边界。 |
| 注意力与 FFN 残差 | 两个 FP32 局部点积先相加，完整线性层输出转 BF16。post-norm 用 `1e-8`，BF16 残差加法后才用 `1e-5` 做下一次 pre-norm。目标模型的残差缓冲区直接存 BF16。另查草稿模型的独立 FP32 暂存值在其归一化之前不被舍入。 |
| SP | 执行经摘要核对的 [参考投影函数](../checks/native_text.py)。第 1 到 51 层 FFN 残差之后，用已恢复 BF16 的 `x` 作 FP32 投影。输出为 `b(x - ((dot(x,v) * scale) * v))`。末次乘法与减法分别舍入。第 0 层和强度为零的路径跳过投影。 |
| Q/K/V | 每卡 16 个 Q 头、一个 K/V 头，每头 128 维，投影和 Q/K norm 后均舍入，Q 再乘 3.87 并舍入。分别检查 NoPE 与 RoPE，后者对正弦、余弦、两项乘积和相加结果分别舍入。 |
| 注意力 | QK 完成后舍入，缩放后再舍入，FP32 softmax 归一化后转 BF16，再进入 PV。符号执行单条 4096、双条 8192、左右边界均不对齐的滑窗行及 69632 键的长行。 |
| 激活与 logits | 分别舍入 gate 的 sigmoid、MLP 的 SiLU 和后续乘积。检查 LM head 后的缩放、除数倒数乘法、tanh 及最终乘法。 |
| 调用顺序 | [调度解释器](../formal/fp/schedule.hpp)提取 [engine.cu](../cuda/engine.cu) 中的五个 Rank 方法，与上游文本模型和解码层 forward 的 52 层事件比较，覆盖 SP 开关和 1 行、17 行两组分支。 |

[IEEE 与整数证明](../formal/fp/ieee.py)使用 SMT 的 `FloatingPoint(8,8)` 和 `FloatingPoint(8,24)`。对非 NaN 位型证明扩展及舍入算法，包含次正规数和中点。对 BF16 加法证明 FP32 运算再舍入与直接 BF16 加法相同。使用 SMT 项相等区分正负零，不比较 NaN payload。

真实的 `warpsum`、`bsum` 和 `block_reduce` 以不相交的线程编号集合执行。每个 shuffle 阶段消费上一轮各线程的值，直至广播完成，重复或缺失线程都会失败。另有 Z3 整数证明，给出三种窄矩阵列宽、softmax 条带和四种 PV 分段宽度的逆索引，验证每个合法位置都有其对应的规约项。源码顺序检查覆盖这些公式和启动参数的部分绑定，未解析完整的 CUDA 控制流。

[窄矩阵检查](../formal/fp/mv.hpp)直接编译 [mv 的模板体](../cuda/codec.cuh)，用符号词地址记录进入 FMA 的两个操作数。对 6656、2048、9984 三种列宽，分别运行 1 至 16 个 token 的压缩与原生分支。检查一条非首行的全部列是否各使用一次，输入是否来自同一 token，写回步幅是否正确。任意行的地址关系由上述整数证明覆盖。解码后的 BF16 数据依赖[权重证明](formal-codec.md)。

对[长上下文全局注意力](../cuda/native_long.cuh)，主机执行抽出的分数缩放、BF16 存储和概率语句，以及整段 `merge_dot_peaks` 与 `sum_logits`。69632 键对应 1088 个局部最大值与 17 个指数和。各个概率必须引用同一整行的两个统计量。Z3 检查四种 tile 的线程束可见性决定及最大值分配。

滑窗的宽批次单条带路径使用 `softmax<All, true>`。若一个 8 元素包和可见区间没有交集，就跳过最大值和指数和的更新，但仍向 PV 的稠密操作数写入 8 个 BF16 正零。Z3 检查跳过条件恰好对应 8 个位置均不可见。假定整行峰值有限、指数和为正、`exp(-∞) = +0`，再证明屏蔽项不会改变正零初始化的非负和，且除法与 BF16 转换后为正零。主机符号执行包含左右边界都在包内的 `[19, 2067)` 区间，也覆盖两端完全空的包。这里不假定滑窗首键经过对齐。

**滑窗 GEMM 补列。** 仅在宽批次滑窗预填充、本组有 2047 个历史键与 256 个查询、且下一行真实 KV 已在当前块内时，QK 和 PV 的 GEMM 才从 2303 列扩到 2304 列。计算 softmax 使用补列前的 `Batch`。编号 `j` 的查询仍只看 `[j, j + 2048)`，编号 2303 的新增列对全部 256 行均不可见。主机运行首行与末行，分别覆盖最后一包完全跳过和只装入前七项。Z3 对每一行证明新增列不被读入 softmax，写给 PV 的概率为正零。真实 KV 行的存在条件由[缓存与掩码证明](formal-cache.md)检查。

新增列对应稠密参考里已有的遮蔽项。对有限的 BF16 值 `v` 和有限 FP32 累加器 `a`，按最近偶数舍入的 `fma(+0, v, a)` 与 `a` 数值相等。Z3 还检查了位型例外。若 `a` 为 `−0` 且 `v` 的符号位为零，结果是 `+0`。因此，单凭零概率不能断言补列前后逐位恒等，实际 GEMM 的规约次序与原语仍须核对。

[矩阵片段检查](../formal/fp/fused.py)以 [NVIDIA PTX ISA 的 MMA 寄存器布局](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float)和 [ldmatrix](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-load-instruction-ldmatrix) 为前提。它遍历全部 32 个线程的寄存器、BF16 半字和两次 MMA 的输出，检查 K 转置的象限置换、V 的转置载入及 8 种输出 tile 覆盖。内联 PTX 与地址表达式的翻译经过人工核对，源码摘要用于检测漂移。没有在主机仿真 Tensor Core 的内部浮点运算。

## 不保存分数矩阵的长预填充

仅对全局层，[调度器](../cuda/native_attention.cuh)在以下任一条件成立时启用[预填充内核](../cuda/native_prefill.cuh)。

- 当前块至少 256 个 token，且已有前缀至少 8192 个位置。
- 当前块至少 64 个 token，且已有前缀至少 65536 个位置。

设当前块长度为 `t`，前缀长度为 `past`。当 `past + t ≤ 262144` 时，每组最多 512 个查询，否则每组最多 128 个。整个块共用这一分组上限。组尾可能未填满。每个查询对应 16 个头，统计量和 PV 内核每个线程块分别处理 128 和 64 个头。Z3 检查组内查询数从 1 到 512 的全部取值，验证每个有效头的统计量索引，并确认最后一个线程块中额外的线程束不会读取统计量或写回结果。

内核分三遍计算 QK，依次得到整行最大值、指数和、归一化概率与 PV 结果。第一遍先取一条带内的 BF16 最大值，再做缩放。令 `S(a) = b(FP32(a × FP32(1/√128)))`，其中 `a` 是已舍入的 BF16 点积。[Z3 证明](../formal/fp/prefill.py)对任意非 NaN 的有序 BF16 对均有 `x ≤ y ⇒ S(x) ≤ S(y)`，因此在任意非空规约树上 `S(max a) = max S(a)`。这里采用 `−0 < +0` 的零值次序，负无穷掩码在缩放后保持负无穷。

[主机解释器](../formal/fp/prefill.hpp)从真实内核抽取掩码、统计量、成对累加、缩放和概率打包语句。对 16 个查询头，遍历 64 个键内从 0 到 64 的所有可见前缀，比较三遍产生的最大值输入、指数和输入与送入 PV 的 BF16 概率。Z3 另外检查两种步长下的线程、寄存器、掩码和 16 位打包。对 4096 键条带检查每个键对应的 8 次 QK MMA 的次序，并逐项验证四线程 XOR 规约恰好覆盖同一头。

**完整历史条带。** 令 `p = batch.past` 为本组之前的历史长度。只有编号 `s < floor(p / 4096)` 的条带使用 `Full=true`。其中任意键都严格小于 `p`，所以对本组每个查询均可见。主机另行执行完整条带分支，Z3 验证 64 键与 32 键两种步长下跳过 K/V 边界判断和因果掩码、无条件执行 PV 小块的逻辑与逐项判定一致。历史尾部未填满的条带以及本组新增的键仍走带掩码的路径。两条路径的 Q 装载都保留查询行数判断。

**共享内存重排。** 统计阶段的行距为 136 个 BF16 字，输出阶段的 Q、K、V 使用 `Packed`，行距为 128 个 BF16 字。写入第 `r` 行、第 `c` 列开始的 8 字向量时，物理列为 `c XOR ((r & 7) × 8)`。读取时对字节地址执行 `XOR ((lane & 7) × 16)`。面板基址按 128 字节对齐，矩阵片段从 16 行的整数倍开始，因此两次置换在同一半行内相互抵消。

[面板检查](../formal/fp/panel.hpp)直接编译 `panel` 和 `load16` 的地址语句，以互异的 16 位词标记源坐标，在一个非零对齐基址上检查普通和重排布局。覆盖 Q、K、V，两个缓冲槽、所有尾部有效行数、补零，以及每个 16×16 片段的 32 个地址。错位、重复写入、重复读取、缺失元素都会失败。任意合法对齐基址下的位向量关系及两个分片启动的覆盖见[缓存与掩码证明](formal-cache.md)。

三次重算必须使用未改变的 Q 和 K、相同的 MMA 输入顺序及确定的后端行为。这个条件保证三遍共同使用一个分数矩阵的语义。若三遍各自得到不同的分数，就不能用同一棵参考 QK 规约树解释。证明仍假设异步装载与屏障正确、全行统计量对应同一行、屏蔽项贡献零，且后端最大值采用上述零值约定。

## 回归反例

以下是 [Z3 定值见证](../formal/fp/ieee.py) 中的几项。位型均为最终比较位置的 BF16。它们证明相应变换不能作为通用恒等式使用，未声称固定检查点一定能产生这些输入。

| 输入与变换 | 参考 | 改动后 |
|---|---|---|
| 6656 项均为 `1/1024`，centered 权重为 0，省略第二次 RMS | `3f80` | `3e97` |
| 从 1 连加两次 `1/256`，改用 FP32 残差 | `3f80` | `3f81` |
| 三个相等的 logits，V 为 `(1, 1/256, 0)`，改在 PV 后归一化 | `3eac` | `3eab` |
| SP 投影先吃未舍入的残差 | `0000` | `3b40` |

第三例中三个指数都精确为 1，分母和两条路径各自的点积在任意规约顺序下都精确。第一例只为构造见证，以 FP32 平方根再取倒数实例化共同的 rsqrt 原语。另有正向控制，`(2²⁴ + 1) + (-2²⁴)` 和 `(2²⁴ - 2²⁴) + 1` 在 FP32 下可分别为 0 与 1。

`--mutations` 额外编译临时源码，先验证反向遍历行内平方和仍通过，再改动入口、残差、SP、RoPE、激活、logits、softmax 及层选择，逐一检查受影响的边界确实出现差异。原生产文件保持不变。

## 后端与数据对应条件

- 上游用 PyTorch 2.16.0 CUDA eager 的算子解释。依据包括 [pow 与 rsqrt 分派](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/PowKernel.cu#L135-L169)、[mean 系数](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/ReduceMomentKernel.cu#L35-L45)、[CUDA 标量乘法](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/BinaryMulKernel.cu#L34-L40)、[标量除法](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu#L32-L49)、[SiLU](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/ActivationSiluKernel.cu#L20-L31)、[sigmoid](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/UnarySpecialOpsKernel.cu#L147-L154) 和 [softmax](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/SoftMax.cu#L60-L71)。解释器没有编译 ATen。
- 相同参数上的 `exp`、`rsqrt`、`sin`、`cos` 和 `tanh` 作为共同原语。需要另证它们在目标编译选项和设备上实际相同。要求 FP32 舍入和 BF16 转换符合约定，没有额外融合、降精度或次正规数冲零。成功有限路径之外的异常行为未覆盖。
- 线性层、QK、PV 与 SP 点积要求两边逐项操作数、FMA 或乘加语义与精度相同，只可重新组织规约。cuBLAS、WMMA、Tensor Core 和编译后二进制不在此证明中。不同点积原语的差异不能自动归为顺序误差。
- 要求相同配置、原始权重、RoPE 频率、SP 向量、输入、可见键集合和 KV 对应。另见[权重证明](formal-codec.md)、[缓存与掩码证明](formal-cache.md)和[原生 BF16 回放](native_text.md)。注意力的活动键在移除无效位置的语义下比较。分片装载、内存别名、并发、同步与实际批次布局仍需独立核对。
- 没有证明视觉塔、草稿模型、采样器或整个部署环境。实机出现偏差时应在同一语义入口复现操作数，核实具体规约树及后续舍入，再做归因。
