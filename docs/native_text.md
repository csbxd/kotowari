# 原生 BF16 文本前向与回放

[native_text.py](../checks/native_text.py) 使用 Transformers 5.19.0 的
`MuseGlimmerForConditionalGeneration`，校验 `modeling_muse_glimmer.py` 的 SHA-256。
模型先建在 meta 设备上，每次只把当前模块的 BF16 权重从原始 safetensors 分片装入。
嵌入、占位符替换、滑窗与全局掩码、52 个解码层、最终归一化、语言头和
softcap 都执行官方前向。观测钩子读取中间值。普通版不改写模型输出。

## 运行

在仓库根目录使用[独立参考环境](../checks/requirements-native.txt)。权重目录沿用
`KOTOWARI_MODEL_DIR`。示例假定已准备好
`tests/code.bin` 等小端 int32 token 文件，并已释放所选 GPU。省略 `--device` 使用 CPU。
每次运行需要新的样本输出目录，防止旧张量混入。

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest checks.native_text_test checks.test_compare_traces -v
python -m checks.native_text --device cuda:0 --out validation/hf tests/code.bin
python -m checks.native_text --device cuda:0 --out validation/hf-sp --sp --strength 1 tests/code.bin
python -m checks.native_text --device cuda:0 --out validation/hf --tail 1 tests/long.bin
python -m checks.native_text --device cuda:0 --out validation/hf --tail 1 \
    --image validation/vision/normalized.bf16 tests/visual.bin
python -m checks.native_text --device cuda:0 --out validation/hf-video \
    --video validation/video/bias72/normalized.bf16 validation/video/bias72/prompt.bin
python -m checks.native_text --device cuda:0 --out validation/hf-mixed \
    --image tests/image.bf16 --video tests/video.bf16 tests/mixed.bin
```

- 多个输入文件按顺序拼接并分别重置位置，使用官方 packed attention 掩码隔离。
  对比单次 CUDA 请求时，建议每条提示独立运行，以免矩阵形状改变规约顺序。
- `--image` 和 `--video` 可同时使用。传入[图片](native-vision.md)和[视频](../checks/native_video.py)
  投影归一化后的 BF16 特征。一个 200092 对应一行图片特征，一个 200091 对应一行视频
  特征，每行 6656 个元素。两类特征分别按占位符出现顺序串联，时间戳和分隔符不消耗
  特征行。多个提示一起运行时也按命令行顺序串联，在各提示的清单中分别记录摘要。
- SP 在编号 1 至 51 的层输出上额外做方向投影。原始层输出先保存为 BF16，
  用 FP32 计算点积、乘强度、乘方向和减法，随即恢复为 BF16。默认方向为
  `direction.bin` 中的 51 行 FP32 单位向量。编号 0 和强度 0 跳过投影。
  [方向验证](../checks/directions.py)从[配置的 GGUF](service.md#配置-sp-方向) 按名称和偏移读出
  `direction.1` 到 `direction.51`，以 `math.fsum` 独立计算平方和及 FP64 范数。
  验证器逐位核对准备的 339,456 个 FP32 分量，并将摘要绑定到双卡轨迹与原生前向。
- 默认保存所有位置、全部 202048 个词项的 logits。`--tail N` 只保留每条提示最后
  N 行的 `final`、`raw_logits` 和 `logits`，逐层观测仍覆盖整个提示。
  2049 个位置的全部逐层文件约占 25.4 GiB，另计 logits。稠密 eager 注意力的临时
  空间随长度平方增长，适合短样本和滑窗边界检查。

## 张量约定

每个样本输出到 `--out` 下以文件主名命名的子目录。`manifest.json` 记录输入 ID、
提示摘要、SP 强度、实际输出行数、张量形状与摘要、实现版本、配置与分片索引摘要。
分片索引摘要只标识索引文件。各张量为无头、小端、按 token 排列的连续
`.bf16` 文件，省略批大小为 1 的维度。普通完整前向和逐层回放各有 992 个张量。

| 文件主名 | 观测位置 |
|---|---|
| `embed` | 词嵌入第一次 RMSNorm 和媒体特征替换之后 |
| `layer.00.pre` | 当前层输入经过带增益的独立 RMSNorm 之后 |
| `q_raw`、`k_raw`、`v_raw`、`gate_raw` | 注意力的四个原始线性投影，按头展开 |
| `q`、`k`、`v` | 进入 eager 注意力的操作数，已完成适用的 Q/K 归一化、缩放和 RoPE，尚未复制 KV 头 |
| `context`、`gated`、`o_raw` | 注意力输出、门控后送入输出投影的值、输出投影结果 |
| `attn`、`mlp_pre` | 注意力后归一化并加残差的结果、送入 MLP 的归一化结果 |
| `gate`、`up`、`down_in`、`down_raw` | MLP 两个线性投影、SiLU 门控乘积、下投影 |
| `ffn`、`out` | MLP 后归一化并加残差的结果、可选 SP 后的层输出 |
| `final`、`raw_logits`、`logits` | 最终 RMSNorm、语言头输出、缩放及 softcap 后的输出 |

表中各层内文件都带 `layer.NN.` 前缀，层号为 00 至 51。Q 有 32 个头，K、V 各有
2 个头，头宽 128。`context` 形状为 `[T,32,128]`，`gated` 为 `[T,4096]`。

官方前向通过 `mm_encoder_outputs` 接收图片和视频特征，按配置中的两种 token ID
完成替换。使用视觉采集目录的 `normalized.bf16` 时，还会核对同目录视觉清单中的
模态、形状和已有张量摘要，视频清单必须含该文件摘要。输入原始拼接文件时，清单的
`sha256_image`、`sha256_video` 分别绑定实际读取的字节。比较器还从 `embed`
抽取对应位置核对摘要，发现缺行、多行、特征错序或跨模态替换即拒绝。汇总报告中的
`media` 记录各类行数和摘要。多媒体源文件不增加 992 个文本观测点的数量。

文本检查从归一化特征进入语言模型处开始。时间戳生成、采样和特征提取需单独核对。
完整命令见[双卡视频与混合输入](traces.md)。

## 三种对照的解释

假定 `validation/cuda/0` 为同一条 code 提示的[双卡输出](traces.md)。先合并两卡记录，
再使用相同的模型变体、方向、图片及视频特征和 logits 行数执行相应检查。

```bash
python -m checks.compare_traces merge validation/cuda/0 validation/merged/code
python -m checks.native_text --device cuda:0 --out validation/local \
    --replay validation/merged tests/code.bin
python -m checks.compare_traces compare validation/hf/code validation/cuda/0 \
    --replay validation/local/code > validation/compare.json
python -m checks.native_replay --device cuda:0 validation/merged/code > validation/isolated.json
```

1. **完整前向**沿用每个实现自己的全部上游结果。按位差异会沿网络传播，
   先找第一处分歧。最终 token 排名相同仍可能存在数值错误。
2. **逐层回放**用 CUDA 的 `embed` 为第 0 层提供输入，以 CUDA 的上一层 `out`
   为其余解码层提供输入。最终归一化另从 CUDA 的末层 `out` 开始，语言头继续使用
   这次算出的归一化结果。每层的 `pre` 由相同输入得到，但层内计算保持连贯。
   例如 Q 投影一旦不同，`attn` 和 `mlp_pre` 的输入可能随之改变，这些下游差异
   无法单独证明对应算子有错。可加 `--layer 3` 只检查一个解码层并省去语言头。
3. **逐观测点回放**用 [native_replay.py](../checks/native_replay.py) 在每个观测点
   先核对官方计算结果，再把记录值送给后续计算。包括同时替换 MLP 归一化和
   跳连使用的 `attn`，以及把记录的 `raw_logits` 送入官方 softcap。
   报告的 `observations` 包含各组操作数、按位差异元素数、首个差异坐标和位型。
   `groups` 按算子汇总。`pointwise_mismatches` 列出没有规约的分组中的差异。
   合并目录会自动读取 `image.bf16` 和 `video.bf16`。用普通原生前向的单样本目录
   做自检时，按需另传原始 `--image` 和 `--video`。

CUDA 合并文件中标记为 `derived` 的投影值按内核声明的舍入点从 FP32 累加器重建。
输出投影和下投影先按 FP32 相加两卡部分和，再转 BF16。这些值能用于隔离后续
计算，不能独立证明 CUDA 内部实际采用了相同的转换顺序。

只要出现按位差异，逐观测点检查就返回 1。参数或输入文件不匹配时返回 2。
含规约的分组仍包含逐元素步骤，例如 Q 的归一化、缩放与旋转，或投影后
归一化与残差加法。仅凭 `includes_reduction` 为真无法把差异归因于规约顺序。
还需固定操作数，分别核查掩码、位置、增益、舍入边界和规约实现。

## 在相同设备上核对规约顺序

[native_text_tree.py](../checks/native_text_tree.py) 对合并文件中的同一组操作数执行两次计算。
它校验输入文件摘要，并可用 `--replay` 核对上一步生成的逐观测点报告。两个脚本应使用
同一台机器、同一设备及相同版本的依赖。CPU 的倒数平方根和三角函数可能与 GPU 不同。

```bash
python -m checks.native_text_tree --device cuda:0 --replay validation/isolated.json \
    validation/merged/code > validation/rms-tree.json
```

- 对文本嵌入、各层归一化、残差和 Q/K，只替换官方 RMSNorm 内的 FP32 均值计算。
  隐藏维度 6656 按 512 个线程各累加 13 项，头宽 128 按 64 个线程各累加两项。
  每个 warp 内按 XOR 距离 16、8、4、2、1 归约，随后按同样顺序合并各 warp 的部分和。
  乘 FP32 倒数后返回官方代码，继续执行 epsilon 加法、倒数平方根、增益和类型转换。
- SP 只替换 FP32 点积。先用能区分融合与非融合乘加的输入检查 `torch.addcmul`，
  再按 512 个线程、每线程 13 次融合乘加和相同的 warp 规约顺序计算。
- `different` 为默认前向与 CUDA 记录的差异元素数，`unexplained` 为改变规约顺序后
  与 CUDA 记录的差异元素数。仅当后者为零，才说明这个样本在该组的全部观测值
  都能由指定的规约顺序复现。`newly_different` 另列改变规约顺序后新增的差异。
  这里的结论只覆盖相应样本中的归一化、Q/K 与 SP，不覆盖矩阵乘法或注意力上下文。

## 汇总全部 992 个观测点

继续用同一份合并文件和逐观测点报告检查[注意力](../checks/reduce_attention.py)
与[线性层](../checks/reduce_linear.py)。以下命令适用于前述 code 短提示。线性层检查
还需原始双卡文件和构建 CUDA 辅助库的工具链。采集程序、原生参考及线性层复查
使用同一套动态库。完整流程见 [verify_native.sh](../scripts/verify_native.sh)。

```bash
blas=$(python -c 'from importlib.metadata import distribution
print(distribution("nvidia-cublas").locate_file("nvidia/cu13/lib"))')
export LD_LIBRARY_PATH="$blas${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m checks.reduce_attention validation/merged/code --device cuda:0 \
    --replay validation/isolated.json > validation/attention.json
python -m checks.reduce_linear validation/cuda/0 validation/merged/code validation/isolated.json \
    --device cuda:0 --dynamic > validation/linear.json
python -m checks.native_text_coverage validation/hf/code validation/merged/code \
    --replay validation/isolated.json --tree validation/rms-tree.json \
    --attention validation/attention.json --linear validation/linear.json \
    --require-paired --cuda validation/cuda/0 --blas-dir "$blas" > validation/coverage.json
```

[汇总程序](../checks/native_text_coverage.py) 在 CPU 上重新读取两套 BF16 文件并逐位比较。
它按模型结构独立列出各层输入依赖，核对提示、配置、原生实现、设备、各文件摘要、
同输入原生输出摘要及各项规约复现报告。输入未发生变化的边界，还须满足同输入重算与
完整原生前向给出相同的输出摘要。每个观测点都必须恰好落入以下一组。

| 分组 | 普通版张量数 | SP 张量数 |
|---|---:|---:|
| 线性层 | 417 | 417 |
| 注意力上下文 | 52 | 52 |
| 归一化、Q/K 与 SP | 314 | 365 |
| 逐元素和直接传递 | 209 | 158 |

退出码 0 表示在本次采集的输入上，每个观测点都能逐位复现。退出码 1 表示仍有
未解释差异，2 表示证据不完整或互相矛盾。`end_to_end.bit_exact` 单独报告完整
原生前向和引擎输出是否逐位相同。`same_inputs` 保留固定操作数上的原始差异及仍未
复现的数量。一个观测点内部仍可能包含多个步骤。覆盖这些观测点不代表证明所有
输入、其他设备、未经覆盖的解码与缓存路径或每个内核内部指令的等价性。

### 线性层对照的范围

- `--require-paired` 要求 417 个线性输出全部提供两项独立对照。一项由 cuBLAS
  直接写 BF16，另一项先写 FP32 再按最近偶数舍入到 BF16。两项都需与同输入的
  PyTorch 原生结果逐位相同，任何一项不符都计入 `full_gemm_native_different`。
  每卡单独写 BF16 的诊断结果也必须与对应形状的原生线性层一致。实际张量并行
  规约始终使用原始 FP32 部分和。
- `--cuda` 指向已有的双卡采集目录。汇总程序仍只使用 CPU，重新读取 209 组逻辑
  输入及 834 份 FP32 累加器，核对两卡操作数、摘要、合并顺序和 BF16 舍入。
  `--blas-dir` 用于重新计算实际 cuBLAS 与 cuBLASLt 库文件的摘要。
  `linear_evidence` 单列是否重读过这两类文件。
- 汇总程序按输入长度、输出通道和权重布局验证窄矩阵分支、分块和词表分片。
  对每个变化的输出核对 `checked_products` 等于差异数乘以点积宽度，
  再核对所有层的合计。额外的 `extra_control_products` 覆盖原始 FP32 对照与
  原生输出不同、但引擎与原生输出相同的位置。逐项乘积检查由线性层复查程序执行。
  CPU 汇总核对其数量、可行范围及汇总值。
- 旧报告的 `linear_evidence.controls=fp32_only` 表示只记录了直接写 FP32 后
  转 BF16 的未分片对照。读取这些历史报告时省去 `--require-paired`。新版
  `paired_bf16_fp32` 的任一对照字段缺失都会被拒绝。此项与原生摘要是否完整
  分开判断。

275 个位置的图文样本中，未分块、直接写 FP32 后转 BF16 有 **834,459** 个值
与原生输出不同。旧版报告仍为 `unresolved`。新版保留
`full_fp32_native_different=834459`，另验证按输出行和通道分块的 FP32 对照。
分块在首个视觉提示的第 0 层确定，未改动点积宽度，也未按元素选择最接近的结果。

| 线性输出 | 形状 `[T,N,K]` | 固定输出分块 `[行,通道]` |
|---|---|---|
| Q、注意力门控 | `[275,4096,6656]` | `[64,4096]` |
| MLP 下投影 | `[275,6656,19968]` | `[128,5120]` |

其他形状沿用原始未分块的 FP32 对照。上述图文样本的直接 BF16 和固定分块 FP32
对照均逐位复现原生输出。逐卡诊断 BF16 与对应 FP32 累加器舍入后的值仍有
1,441,586 处不同，单列在 `rank_bf16_vs_rounded_accumulator` 中。结果只表明
完整输出能由这些分块方式复现，不代表所有 GEMM 调度得到相同位型。

### 首批短样本

在双 RTX 4080 SUPER、PyTorch 2.16.0+cu132、Transformers 5.19.0 上，按每次一条提示
运行。每条记录覆盖全部位置的完整词表。表中前四个差异列使用相同操作数，
最后一列来自两次独立的完整前向。

| 样本 | token 数 | 线性层差异 | 注意力差异 | 归一化、Q/K、SP 差异 | 未复现差异 | 完整前向 logits 差异 / 总数 |
|---|---:|---:|---:|---:|---:|---:|
| code | 51 | 111,894 | 186 | 272 | 0 | 5,624,090 / 10,304,448 |
| code，SP 强度 1 | 51 | 111,255 | 184 | 441 | 0 | 6,197,698 / 10,304,448 |
| zh | 37 | 80,454 | 118 | 213 | 0 | 3,842,126 / 7,475,776 |
| reason | 46 | 99,973 | 103 | 251 | 0 | 5,235,664 / 9,294,208 |

跨样本直接累加每个观测点的元素数，每个元素计一次。共 3,968 个张量、1,308,580,480
个元素，固定操作数后有 405,344 个元素不同。逐元素与直接传递组的 318,055,744 个
元素全部相同。其余三组按相应规约顺序重算后均逐位复现 CUDA 记录。

首批报告早于完整原生输出摘要的加入，复查时显式使用 `--legacy-summary`。
旧报告可核对输入摘要、差异个数、首个错误坐标及位型和规约复现张量的完整摘要，
缺少逐观测点原生输出摘要的交叉核验。新运行默认要求完整摘要，报告标记为
`binding=native_digest`。

随后使用完整原生摘要、动态库文件和双卡原始记录复查上述四个样本，完整前向与
同输入差异数均和表中一致。该轮四份线性报告使用 `fp32_only`，同时复查的 8 token
窄矩阵报告也属于这一版。窄矩阵的 118,797 个同输入差异均可复现，独立前向仍有
1,043,885 / 1,616,384 个 logits 位型不同。275 token 图文报告使用
`paired_bf16_fp32`，覆盖所有位置的层内观测与最后 4 个位置的完整词表。
同输入的 1,080,380 个差异均可复现，独立前向仍有 545,122 / 808,192 个 logits
位型不同。

[最新双卡验收](measurements.md)重新检查以上样本和首次越过滑窗的 2,049 位置输入。七例全部使用 `binding=native_digest` 和 `paired_bf16_fp32`，保留原生 BF16 结果与独立的 FP32 控制。
