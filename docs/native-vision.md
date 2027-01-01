# 原生 BF16 图像对照

[检查程序](../checks/native_vision.py)调用 Transformers 5.19.0 的 `MuseGlimmerImageProcessor` 和 `MuseGlimmerModel.get_image_features`。从原始 BF16 safetensors 按模型索引加载视觉塔、适配器和投影的 809 个参数，合计 3,843,691,520 字节。文本权重留在 meta 设备。参考使用 eager 注意力，禁用 TF32 和 BF16 低精度规约。轴向 RoPE 的非持久频率缓冲区用原生构造器在 CPU 上生成，保持 FP32 移到计算设备。处理器和模型源文件的 SHA-256、依赖版本、配置摘要、输入图片摘要、网格、token 数和张量形状写入 `manifest.json`。

检查对象是单张静态图片的完整视觉路径。对同一图片，首次原生执行不替换任何张量。单独的重放用于分析差异。只用合成样本，轨迹含图像数据及中间特征。每次采集使用新目录。以 `code.png` 为例，一份轨迹约 890 MiB，原生、工作进程、重放三份约 2.61 GiB。`max.png` 的单份轨迹约 33 GiB，原生 eager 全注意力还需额外显存。

## CPU 预处理

在仓库根目录使用独立的 [原生参考环境](../checks/requirements-native.txt)，配置好 `KOTOWARI_MODEL_DIR` 或沿用默认位置。以下示例假设已有 [合成样本](../checks/fixtures.py) 和编译好的 Rust CLI。单元测试还会构造一个极小的真实 HF 模型，验证窗口和全局层、跟踪钩子、操作数重放及残差别名。

```bash
export HF_HUB_OFFLINE=1
mkdir -p validation
root=$(mktemp -d validation/vision.XXXXXXXX)
ref=refenv/bin/python
cli=target/release/kotowari
CUDA_VISIBLE_DEVICES='' "$ref" -m unittest checks.native_vision_test -v
CUDA_VISIBLE_DEVICES='' "$ref" -m checks.media_parity --binary "$cli" \
    --model "${KOTOWARI_MODEL_DIR:-$HOME/models/coder393/BF16}"
CUDA_VISIBLE_DEVICES='' "$ref" -m checks.native_vision --out "$root/pre" \
    --preprocess-only tests/code.png tests/circle.jpg tests/label.webp tests/max.png
"$ref" -m checks.native_vision --reference "$root/pre/code" \
    --actual "$root/rust/code" --preprocessor "$cli" tests/code.png
```

预处理在 CPU 上执行，使用官方图片加载器处理 EXIF 和 RGB，torchvision 执行 Lanczos 缩放。输入是 FP32，进入 patch 线性层时按原模型转换为 BF16。直接比较真实 Rust 入口输出的网格和全部 patch 位型。[预处理专项检查](../checks/media_parity.py)另含原图边长不能被 28 整除的缩放样本，已对齐的图片不会触发插值。

省略 `--preprocessor` 时默认调用 `target/release/kotowari`。也可将图片路径和 `--preprocessor` 一同替换为 `--patches FILE --grid 12 36`，用现有 BF16 数据检查后续路径。外部 patch 文件不能证明上游解码正确。

## 完整视觉塔和文本入口

按 [构建说明](../README.md) 准备权重、索引和编译依赖。原生执行、双卡工作进程和后续重放依次单独运行。工作进程使用诊断构建、独立 stdin/stdout 和一次 `vision`、`features` RPC，不连接在线服务。只有诊断构建下显式设置 `KOTOWARI_VISION_TRACE` 才会记录第一张图片。

```bash
blas=$("$ref" -c 'from importlib.metadata import distribution; print(distribution("nvidia-cublas").locate_file("nvidia/cu13/lib"))')
KOTOWARI_CUBLAS_DIR="$blas" ./scripts/prepare_blas.sh
make build/kotowari-trace
ldd build/kotowari-trace | grep libcublas
"$ref" -m checks.native_vision --device cuda:0 --out "$root/hf" tests/code.png
"$ref" -m checks.native_vision --reference "$root/hf/code" --actual "$root/worker/code" \
    --preprocessor "$cli" --worker build/kotowari-trace --report "$root/end-to-end.json" tests/code.png
```

完整检查共 463 个张量文件。全部使用小端连续排列。设 `N=H×W`，`C=N/4`。样本 `code.png` 的 `image_grid_thw` 为 `[[1,12,36]]`，有 108 个图片 token。

| 记录点 | 内容和顺序 |
|---|---|
| `patches.bf16` | 光栅顺序 `[N,1176]`，每行按时间、通道、像素行和列排列 |
| `order.i32`、`windows.i32` | 官方窗口置换与包含首尾的累计长度 |
| `patch_embedding`、`embeddings`、`ln_pre` | 线性投影、加位置嵌入后、进入第一层前，光栅顺序 |
| `layer.0` 至 `layer.49` | 每层按窗口顺序记录 `norm1`、旋转后的 `q/k`、`v`、输出投影前的 `attention`、`attn_residual`、`norm2`、`gelu`、`output`。除 GELU 宽度 8960 外均为 1536 |
| `ln_post`、`shuffle` | 恢复光栅顺序后的归一化、每 2×2 补丁合并为 `[C,6144]` |
| `adapter.0`、`adapter.1`、`projection`、`normalized` | 两次 GELU 后的 `[C,4096]`，投影及感知 RMSNorm 后各为 `[C,6656]` |
| `features.f32` | 诊断 RPC 将实存的 BF16 逐行精确展开到 FP32，对照原生特征的所有位，保留低 16 位检查 |

除显式标出其他后缀的文件，均为 `.bf16`。可将**首次原生执行**的 `normalized.bf16` 用在 [文本入口检查](traces.md)，按占位符顺序，每个图片 token 对应一行。两侧使用相同特征即可单独检查文本分支。若要考察视觉偏差对文本的影响，另行保留工作进程的结果。

```bash
"$ref" -m checks.native_text --device cuda:0 --out "$root/text" --tail 1 \
    --image "$root/hf/code/normalized.bf16" tests/visual.bin
```

## 固定 cuBLAS 和偏置舍入

Linux x86-64 上的 PyTorch 2.16.0+cu132 明确依赖 `nvidia-cublas==13.4.3.11`。CUDA 参考执行通过 `dladdr` 获取两个实际载入库的路径，核对 NVIDIA wheel 的 `RECORD` 长度和 SHA-256，结果另存为 `blas.json`。[准备脚本](../scripts/prepare_blas.sh)从同一个目录复制并校验工作进程所用的库。检查 `ldd` 输出中两个库均解析至 `build/blas`，避免环境中的同名动态库覆盖构建选择。

| 实载库 | SHA-256 |
|---|---|
| `libcublas.so.13` | `c8d378bf44c738938dc8a6878f3eb382fbe14f1c0d9e7ed91049b29ccd93f9ce` |
| `libcublasLt.so.13` | `feefd59a62efab458bc2217900bd946b3e369f41c82494590f041ad689b22581` |

在目标 RTX 4080 SUPER 上，[偏置探针](../checks/native_vision_blas.py)读取 `code.png` 原生轨迹中每层 GELU 的前 N 行。它比较 `F.linear(x,w,b)` 与 `F.linear(x,w,zeros_like(b)) + b` 的 BF16 位型。两个调用都保留偏置参数，避免切换到无偏置的矩阵乘分支。

```bash
"$ref" -m checks.native_vision_blas --device cuda:0 "$root/hf/code" > "$root/bias.json"
```

实测 N 从 4 到 72，每次增加 4。FC2 在 N 为 12 至 64 时，全部 50 层都与先舍入到 BF16 再加偏置的结果逐位相同。N 为 4、8、68、72 时没有一层满足该等式。系统 cuBLAS 13.8.0.4 在相同短行数下产生不同的带偏置结果，即使零偏置的输出仍完全相同。这些差异不能用浮点规约顺序解释。视觉塔使用原生库的 `EPILOGUE_BIAS`、1 MiB 工作区和仅允许 FP32 部分和的 `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE`。不根据上述样本硬编码舍入条件。

使用相同版本的库，独立运行 [CUDA 视觉塔](../cuda/vision.cuh) 对照 `code.png`、`circle.jpg`、`label.webp` 和将 `code.png` 缩放到 112×84 像素的 48 补丁样本。四张图片各 463 个张量均逐位一致。该结论仅覆盖这四张图片的视觉路径。最大网格另行使用完整 16 头的原生参考。

## 视觉注意力的分块

窗口和较小的全局层在键数不超过 3,072 时直接使用原厂矩阵形状。16 个头的 BF16 分数最多占 288 MiB，复用文本投影已分配的工作区。更长的序列每批 256 个查询，总能看到全部键。最后一批从结尾向前取满 256 行，在同一流内覆盖可能重复计算的查询。大图的最大分数缓冲为 128 MiB。两条路径都不新增设备分配。

softmax 使用 FP32 计算。超过寄存器路径容量时，按固定版本 ATen 的向量化方式将连续四项交给同一线程。使用全局存储的长行只对完整的 4,096 键分组采用该方式，剩余键按标量分配。归一化后才窄化为 BF16。

长行计算 PV 时，先用原厂完整矩阵的描述符让 cuBLASLt 返回算法对象，再用实际 256 行查询布局校验该对象。保留原始的 16 个头、完整键数和 BF16 输入输出。点积用 FP32 累加，禁止将 K 拆分做并行归约。只有形状描述采用整张矩阵的规模，不分配整张分数。Lt 工作区上限为 1 MiB，位于两个权重缓冲区之后。各长度在固定的两张目标显卡及指定 cuBLASLt 版本下使用，分派和空间上限见[视觉证明](formal-vision.md)。

已有未分头的原厂轨迹时，可单独验证所有 13 个全局层。下面的命令还会检查 3,328 种长矩阵布局是否都能用原厂形状选出的算法，并检查临时区两侧的边界和权重区没有被覆盖。

```bash
CUDA_VISIBLE_DEVICES=1 refenv/bin/python -m checks.vision_attention \
    validation/max-hf/max --anchors checks/vision_attention_anchors.json \
    > validation/attention-max.json
```

额外的 126 组前缀需要与所记录的最大网格图片一致。对其他图片的直接采集目录，省略 `--anchors`。适配器编译真实 `vision::attend`，不加载文本模型。该项要求所有直接位型相同。缺层、非有限值和原厂来源不符会导致失败。

## 首个分歧和重放

如果首次比较返回 1，先查 `first_divergence`。网格或窗口不符时应先核对预处理和排列。若网格与窗口相同且两套完整轨迹齐全，则可对每个边界用相同操作数重算。

```bash
"$ref" -m checks.native_vision --device cuda:0 --out "$root/local" \
    --replay "$root/worker/code" tests/code.png
"$ref" -m checks.native_vision --reference "$root/hf/code" --actual "$root/worker/code" \
    --replay "$root/local/code" --report "$root/paired.json"
```

第二次 HF 执行先保留各阶段的原生输出，再将 CUDA 的对应值作为下一阶段的输入。替换第二次层归一化的输入时，同时更新 MLP 之后使用的残差。两次 HF 运行的输入、模型、版本和设备须相同。比较器还会核对所有重放操作数的 SHA-256，防止误用其他运行的结果。

- `strict_bit_exact` 仅表示首次逐位比较。每个字段报告不同元素个数、首个坐标与原始位型、非有限值和最大有限绝对差。正负零也按位区分。形状、字节数、非有限值和缺失项都会阻止通过。
- `same_operands` 对应相同输入上的重算。`inherited_count` 是固定输入后差异消失的张量数。`local_divergences` 列出固定输入后仍有差异的边界。
- [规约诊断](../checks/native_vision_reduction.py) 在相同操作数上检查四项位置插值求和、注意力的查询分块、感知 RMS 的四路累加和规约树。注意力对照直接调用原生 FP32 softmax，按真实写入顺序覆盖尾部。分块 Lt 的独立控制使用整张原生 PV，在最大网格上最多另需 8 GiB 的离线概率缓冲。仅在**整个输出张量**逐位相同时记录 `reduction_checks.*.exact=true`。无对应诊断或仍有差异的边界保留在 `unexplained_local`。偏置转型、线性投影和 LayerNorm 的差异均不自动归因于规约。
- `status=bit_exact` 表示逐位相同。`reproduced_by_reduction` 表示本样本的局部差异都能以这些规约方式复现，具体实现和其他样本仍需核查。`unresolved` 表示存在待解释差异。退出码 0 要求首次比较及所选重放均逐位相同。有差异时仍返回 1。数值大小、余弦相似度和回答内容均不作为通过条件。

## 最大网格与显存

128 × 128 补丁产生 4,096 个视觉位置。在原生 eager 全局注意力中，16 个头的 BF16 分数需要 8 GiB，两个 FP32 临时缓冲合计需要 32 GiB。离线对照采用 [PyTorch 的自定义 CUDA 内存池](https://docs.pytorch.org/docs/2.16/notes/cuda.html#using-custom-memory-allocators-for-cuda)，只对超大的分配使用 [CUDA 统一内存](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html)。模型、头数、算子形状、数据类型和调用顺序不变。

[分配器](../checks/vision_memory.cu)仅供离线参考加载。它不参与服务构建。该检查用 64 GB 主存的测试机，不能在限制为 32 GiB 的推理服务组内运行。每份完整轨迹约 33 GiB，采集、工作进程和重放合计需要约 100 GiB 磁盘空间。

```bash
set -eu
make build/vision_memory.so build/kotowari-trace
refenv/bin/python -m checks.native_vision --device cuda:0 --managed \
    --out validation/max-hf tests/max.png
refenv/bin/python -m checks.native_vision --reference validation/max-hf/max \
    --actual validation/max-worker --worker build/kotowari-trace \
    --preprocessor target/release/kotowari --report validation/max-direct.json tests/max.png
refenv/bin/python -m checks.native_vision --device cuda:0 --managed \
    --out validation/max-replay --replay validation/max-worker tests/max.png
refenv/bin/python -m checks.native_vision --reference validation/max-hf/max \
    --actual validation/max-worker --replay validation/max-replay/max \
    --report validation/max-paired.json
refenv/bin/python -m checks.audit --vision-native16 validation/max-paired.json \
    validation/max-hf/max/manifest.json validation/max-replay/max/manifest.json
```

此固定样本已实现 463 个观测点的直接逐位复现。上面的两个比较均要求退出码为零。若以后出现差异，按前面的首个分歧流程单独调查。最后一步要求 463 个记录点完整、结果有限、重放对照与声明一致、每个局部差异都有相同输入上的逐位重现。缺失记录、错误的方法标签和未解释差异都会令检查失败。归因成立也不会把首次比较改成逐位相同。

另可传 `--head-batch 4` 替换 `--managed` 进行独立诊断。该选项只对全局层分头，窗口层保持 16 头。每头仍保留全部可见键。最大网格的两种参考运行中，463 份文件全部摘要相同。早期试验若连窗口层也分组，第零层就会出现 8,095 项差异。对同一组 Q、K、V 检查得出，原始 16 头结果与工作进程完全一致，分成 4 头只影响 PV，QK 和概率位型均未变化。批次数改变时仍须核查规约树。
