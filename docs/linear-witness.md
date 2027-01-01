# 线性投影的逐位规约验证

[reduce_linear.py](../checks/reduce_linear.py) 在同一组 BF16 操作数上验证 52 层各 8 个投影和语言头，共 417 项。它从原始 safetensors 读取权重，从两卡轨迹读取实际输入，独立重算每卡的 FP32 累加器。验证用的 [CUDA 文件](../checks/check_linear.cu) 只依赖 CUDA 与 cuBLAS，不包含引擎头文件，不读取压缩权重或引擎的索引。

## 运行

先按[双卡采集说明](traces.md)生成同一请求的原始 CUDA 目录、合并目录和[逐观测点原生回放](native_text.md)报告。这里的 `isolated.json` 来自 `checks.native_replay`。端到端对照或仅固定各层输入的回放没有为每个投影固定全部操作数。

在仓库根目录使用原生参考环境，设置与采集相同的 `KOTOWARI_MODEL_DIR`。示例使用默认通信分块 1024。若采集时通过 `TUNE` 等改过，需传实际的 `--tile` 值。原始格式 1 清单没有记录这个参数。

```bash
mkdir -p build
CUDA_VISIBLE_DEVICES='' python -m checks.reduce_linear --compile-only build/check_linear.so
python -m checks.reduce_linear --library build/check_linear.so --self-test
python -m checks.reduce_linear --library build/check_linear.so --device cuda:0 --tile 1024 \
    validation/cuda/0 validation/merged/code validation/isolated.json > validation/linear.json
```

不传 `--library` 时会临时编译。新增 BF16 输出接口后，旧版只支持 FP32 输出的验证库需要重新编译。上面的默认命令需要含 cuBLAS、cuBLASLt 静态库的 CUDA Toolkit，静态链接并隐藏这些符号，适合核对采用系统工具包版本的首轮采集。脚本在一张指定 GPU 上依次重算两卡结果，与原始 `rank0/` 和 `rank1/` 的文件分别比对。全程保留 FP32 规约，关闭 PyTorch BF16 低精度规约，设置 cuBLAS 的 `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`。

### 与使用原生参考环境动态库的引擎配对

当采集程序和工作进程使用 NVIDIA 的 `nvidia-cublas==13.4.3.11` 时，编译、运行验证器都加 `--dynamic`。先在原生参考环境中准备只含两个动态库链接的独立目录，在**启动采集进程之前**导出同一个 `LD_LIBRARY_PATH`，整个对照过程在同一 shell 下完成。下面的 `python` 是该环境的 Python。

```bash
mkdir -p build validation
blas=$(python -c 'from importlib.metadata import distribution
d = distribution("nvidia-cublas")
assert d.version == "13.4.3.11"
print(d.locate_file("nvidia/cu13/lib"))')
libs=$(mktemp -d "$PWD/build/blas.XXXXXXXX")
ln -s "$blas/libcublas.so.13" "$blas/libcublasLt.so.13" "$libs/"
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES='' python -m checks.reduce_linear --dynamic --compile-only build/check_linear_control.so
ldd build/kotowari-trace build/check_linear_control.so | grep cublas
sha256sum "$libs"/libcublas*.so.13

root=$(mktemp -d validation/linear.XXXXXXXX)
printf 'tests/code.bin 0 0 0 -\n' | KOTOWARI_TRACE_DIR="$root/cuda" ./build/kotowari-trace 4096 4096 0 1 0
python -m checks.compare_traces merge "$root/cuda/0" "$root/merged/code"
python -m checks.native_replay --device cuda:0 "$root/merged/code" > "$root/isolated.json" || test "$?" = 1
python -m checks.reduce_linear --dynamic --library build/check_linear_control.so \
    --device cuda:0 --tile 1024 --up-rows 0 \
    "$root/cuda/0" "$root/merged/code" "$root/isolated.json" > "$root/linear.json"
```

`dynamic_libraries` 记录验证进程中 `cublasGemmEx` 与 `cublasLtCreate` 实际解析到的文件路径和 SHA-256。若它们与 `LD_LIBRARY_PATH` 中优先匹配的文件不同，检查失败。采集端的文件摘要应单独保留并对照。不能靠换用动态库来重新标记已有的静态版本报告。

`--up-rows` 默认 0，适用于整块执行 MLP 的采集。只有引擎确实对 MLP 分块并按块追加记录时才传相应块高，例如 `--up-rows 2048`。只有行数**大于**该参数时，验证器才把 `mlp_pre` 对应的 gate 和 up 融合矩阵按行拆开。此时末尾即使只有 1 至 16 行，仍走稠密 GEMM。其他投影不受此参数影响。可用 2049 行提示和 `KOTOWARI_TRACE_TAIL=1` 检查该边界，见[长提示采集说明](traces.md)。

## 验证步骤

1. 核对提示、SP、视觉输入、清单、模型配置、分片索引和原生回放元数据。直接读入各卡的 BF16 输入，验证副本相同或按通道拼接后与合并目录逐位相同。校验张量形状、字节数、有限性及已有的 SHA-256。
2. 从完整权重构造物理布局，反向拆开融合矩阵，再按逻辑轴拼接两卡权重，要求与 checkpoint 逐位一致。以下形状是单次计算的 `[输出通道数, 规约宽度]`。

| 输入 | 原生输出 | 每卡权重布局 |
|---|---|---|
| `pre` | `q_raw, k_raw, v_raw, gate_raw` | 各取一半输出行，按 2048、128、128、2048 行纵向拼为 `[4352, 6656]` |
| `gated` | `o_raw` | 输入和权重沿规约维度各取一半，权重 `[6656, 2048]` |
| `mlp_pre` | `gate, up` | 各取一半输出行，纵向拼为 `[19968, 6656]` |
| `down_in` | `down_raw` | 输入和权重沿规约维度各取一半，权重 `[6656, 9984]` |
| `final` | `raw_logits` | 每卡 101024 个词项，拆成四个 `[25256, 6656]`，写回同一行的不同区间 |

3. 用完整输入和单个完整权重执行原生 `torch.nn.functional.linear`。独立重算两条路径，均要求所有位置与原生输出逐位一致。一条用 `cublasGemmEx` 直接写 BF16，另一条用同一接口写 FP32 后按最近偶数舍入到 BF16。两条路径均使用 BF16 因子、FP32 累加。原生回放的输出摘要、差异计数、首处坐标与位型、最大绝对差也须吻合。
4. 按表中布局重算每卡的真实矩阵形状、输出行距和通信分块。每个 FP32 结果必须与对应 `acc_*.f32` 的全部 32 位一致。仅 `o_raw`、`down_raw` 需要先将两卡结果以 FP32 相加，其他投影按通道拼接。最后按最近偶数舍入到 BF16，并逐位核对合并文件。
5. 对每个有差异的输出元素，按 token、输出通道和完整规约坐标重新取出两种布局的因子，显式相乘，逐位核对全部 FP32 乘积。另用 FP64 验证两个 BF16 因子的精确乘积可由 FP32 无损表示。这个检查不参与模型累加或输出。每个差异元素必须完整覆盖 K 个乘积。

当本次投影的总行数为 1 至 16 时，分片侧显式重算窄矩阵规约。每个点积由 32 条线程处理。线程 L 依序读取位置 `256z + 8L + j`，其中 `j=0…7`。偶数和奇数位置分别用 FP32 FMA 累加，先合并这两路，再按 16、8、4、2、1 的距离依次合并。语言头按实际保留的末尾行数选择算法。`--self-test` 用独立 CPU 数组运算核对全部 16 种行数及 2048、6656、9984 三种宽度，另用整数可精确表示的点积核对分块、末尾短块和带行距的写入。

## 输出类型、分块与规约顺序

cuBLAS 在选择算法时会考虑输出类型、矩阵尺寸和可用工作区。直接输出 BF16 的对照使用独立句柄，按 `torch.backends.cuda.cublas_workspace_size()` 分配工作区。实测为 8,519,680 字节。重算引擎实际 FP32 累加器的句柄仍使用引擎默认工作区。两者都设置 `CUBLAS_COMPUTE_32F` 和禁止低精度规约的标志。

- **完整投影**。在完整形状上直接写 BF16，必须匹配原生实现。完整形状写 FP32 再转 BF16 的结果也单独保留。两者不一致时，不能把后者当作原生 BF16 输出。
- **每卡投影**。两张卡各自的物理布局也独立执行直接写 BF16 的 GEMM，与相同分块的原生 `linear` 逐位比较。此组 BF16 结果只用于对照，不能送入并行求和。实际合并仍只允许使用逐位匹配的 FP32 部分和。
- **固定输出分块**。额外用只输出 FP32 的 GEMM 复现原生 BF16 路径。先在视觉提示第 0 层的完整输入和权重上试验分块，再固定下表的方案核对全部 52 层。表中形状是 `[行数, 输出通道, K]`。按输入行和权重行分块，只在这两条独立输出轴的末尾补零并丢弃额外结果，K 轴完全不变。验证器逐位核对补齐前后的有效输入及权重。未列出的尺寸直接使用完整形状。每个张量只有一个固定方案，不根据输出差值逐项挑选。任何一位无法复现都保留失败状态。

| 完整形状 | FP32 输出分块 | 对应投影 |
|---|---|---|
| `[275,4096,6656]` | 64 行 × 4096 通道 | Q 与注意力门控 |
| `[275,6656,19968]` | 128 行 × 5120 通道 | MLP 下投影 |

通过对照，可以只用输出 FP32 的 GEMM 或显式窄矩阵规约，分别复现两组 BF16 输出。引擎侧逐位匹配两卡原始部分和及合并结果，原生侧用上述固定输出分块后仅舍入一次。验证器还会核对只在完整形状的 FP32 对照中出现位差的位置所涉及的乘积。这些检查说明相同因子和相同舍入边界下改变规约安排足以复现差异，不推断 cuBLAS 私有实现内部的具体加法树。

## 怎样读结果

- 退出码 0 且 `status=witnessed` 表示上述检查全部通过。原生与引擎的 BF16 差异数仍保留在 `different` 中。退出码 1 表示无法逐位复现，2 表示输入或运行环境有误。没有误差阈值。
- `fp32_rank_files` 和 `fp32_rank_elements` 统计两卡 FP32 校验量。`checked_products` 是实际引擎与原生差异位置核对的乘积数量。`extra_control_products` 是仅在额外对照中出现位差的位置所核对的乘积数量。
- `full_gemm_native_different` 取原生输出与直接 BF16 路径、固定分块后 FP32 路径两组差异位置的并集，必须为 0。这两组的独立统计为 `full_bf16_native_different` 和 `control_fp32_native_different`。每卡 BF16 与对应原生分块的差异 `rank_bf16_native_different` 也必须为 0。
- `full_fp32_native_different` 保留原始完整形状写 FP32 再舍入与原生输出的位差数。`rank_bf16_vs_rounded_accumulator` 记录每卡诊断性 BF16 结果与实际部分和单独舍入后的位差数。各投影还记录原生和合并输出摘要、每卡原始文件摘要及首个差异位置的位型。
- `native_hashes` 表示原生回放中可逐字节核对的原生输出摘要数。新版回放应为 417。若使用缺少这些摘要的早期回放，只能核对其既有统计和首处差异。验证器仍会重新执行原生线性层，并用直接 BF16 及固定分块的 FP32 两条路径核对重算的全部 BF16 输出。

## 视觉提示的对照实例

在 275 行视觉提示上，完整矩阵直接写 FP32 再舍入，有 834,459 个 BF16 元素与原生不同。Q、注意力门控、MLP 下投影分别占 186,524、89,798、558,137 个。保留这些差异后，上述固定分块在对应的 156 个投影中全部复现原生结果。另外 261 个投影直接使用原形状。两种形状各另用三个随机种子 42、393、9527 生成独立 BF16 输入和权重，合计 8,870,400 个输出。原形状写 FP32 的位差数为 46,825，直接 BF16 与固定分块 FP32 的位差数均为 0。

以第 0 层 Q 的 `[0,6,66]` 为例，同一组 6656 个乘积给出下表的结果。浮点位型以十六进制表示。原生直接写 BF16 的路径不暴露 FP32 累加值。

| 计算方式 | 舍入前 FP32 | 最终 BF16 |
|---|---|---|
| 原生 `linear` 与独立 BF16 输出 GEMM | 未观测 | `3a7c` |
| 完整形状写 FP32 | `3a7cd400` | `3a7d` |
| 固定输出分块写 FP32 | `3a7c0238` | `3a7c` |
| 引擎融合分片与独立重算 | `3a7cb500` | `3a7d` |

相邻 BF16 值的中点为 `3a7c8000`。改变输出分块使 FP32 累加结果跨过该中点，足以解释最后一位差异。按整数尾数和二次幂精确求和，该点积为 `132594421 / 137438953472`。这个精确值仅用于说明，不能替换原生 BF16 参考输出。

## 七组真实轨迹的结果

在 PyTorch 2.16.0+cu132 和 NVIDIA cuBLAS 13.4.3.11 上，七份逐观测点原生回放均含全部 417 个线性层输出摘要。原始采集使用通信块高 1024，MLP 不分块。每组均验证直接 BF16、固定分块 FP32 和两卡各自的 BF16 对照，三项未复现元素数均为 0。表中 BF16 位差按引擎与原生在相同输入上的结果计数，保留已经复现的差异。

| 样本 | 输入行 / 词表行 | BF16 输出元素 | BF16 位差 | 两卡 FP32 核对元素 | 位差位置核对的乘积 |
|---|---:|---:|---:|---:|---:|
| code | 51 / 51 | 174,601,152 | 111,894 | 209,904,576 | 1,556,443,136 |
| zh | 37 / 37 | 126,671,424 | 80,454 | 152,283,712 | 1,126,974,464 |
| reason | 46 / 46 | 157,483,392 | 99,973 | 189,325,696 | 1,395,194,368 |
| code 开启 SP | 51 / 51 | 174,601,152 | 111,255 | 209,904,576 | 1,542,014,976 |
| narrow | 8 / 8 | 27,388,416 | 118,739 | 32,926,208 | 1,240,856,064 |
| visual | 275 / 4 | 886,721,792 | 1,076,480 | 1,077,083,392 | 14,522,217,472 |
| boundary | 2049 / 4 | 6,601,669,888 | 8,806,975 | 8,020,036,864 | 147,722,404,864 |
| 合计 | | 8,149,137,216 | 10,405,770 | 9,891,465,024 | 169,106,105,344 |

合计核对 2919 个投影和 5838 份每卡 FP32 文件。视觉提示还额外检查了 3,096,936,960 个乘积，覆盖只在未分块 FP32 对照中出现位差的位置。8 行样本覆盖 52 层和语言头的实际窄矩阵路径，275 和 2049 行样本均按最后 4 行计算语言头。另有合成数据的 CPU 树自检覆盖 4896 个 FP32 结果，分块写入自检覆盖 4736 个。

验证范围限于这些轨迹上已固定输入的线性投影。两卡 FP32 文件可以核实规约结果，合并目录中的 BF16 投影由这些文件推导得到。要确认下游融合内核确实在声明的边界执行转换，需要核对它的直接输出。注意力、归一化、激活、SP 投影、视觉塔及端到端行为仍须独立检查。
