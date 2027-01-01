# 双卡预填充与原生 BF16 逐层对照

[采集器](../cuda/trace.cuh)只在 `make build/kotowari-trace` 编译的诊断程序中启用。普通 `build/kotowari` 会在预处理时去掉采集调用。只有离线 `job` 设置了 `KOTOWARI_TRACE_DIR` 才会启动这套文本采集。它同步计算流并写出大量原始数据，耗时不适合作为性能数据。

## 一次可复现的短样本对照

从仓库根目录运行。先按照 [README](../README.md) 准备 BF16 权重、索引、方向文件和 CUDA 构建依赖。原生参考使用独立 Python 环境安装 [checks/requirements-native.txt](../checks/requirements-native.txt)。避免与服务或其他占用双卡的任务同时运行。只使用公开样本，文件包含 token、隐藏状态和完整 logits。

```bash
make build/kotowari-trace
target/release/kotowari verify
target/release/kotowari prepare
mkdir -p tests validation
py=refenv/bin/python
"$py" -m checks.prompts
unset KOTOWARI_TRACE_IMAGE KOTOWARI_TRACE_VIDEO KOTOWARI_TRACE_TAIL
root=$(mktemp -d validation/trace.XXXXXXXX)
printf 'tests/code.bin 0 0 0 -\n' | KOTOWARI_TRACE_DIR="$root/cuda" ./build/kotowari-trace 128 128 0 1 0
"$py" -m checks.native_text --device cuda:0 --out "$root/hf" tests/code.bin
"$py" -m checks.compare_traces compare "$root/hf/code" "$root/cuda/0" > "$root/report.json"
```

输入为小端 int32 token 文件。每条离线指令的生成数、推测解码开关均为 0，最后一个程序参数 0 关闭 DFlash。文件路径不能含空白。长度 1 至 128 的样本一次完整预填充，保留**所有位置和全部 202,048 个词表项**。为匹配同一 GEMM 形状，推荐每次原生调用只传一个提示。

输出根目录必须尚不存在，权限为 `0700`。一个进程可连续提交多条指令，按任务顺序写到 `0/`、`1/` 等子目录。每个子目录独立保存 `rank0/`、`rank1/`，所有数据成功写出后才发布 `manifest.json`。重复路径会报错。不要混用不同运行的文件。

要单独检验采集是否影响结果，可让普通程序和诊断程序都写出同一短样本的逐位置 FP32 logits，再逐字节比较。两次都指定输出文件，保证词表投影使用相同的行数。

```bash
make build/kotowari
printf 'tests/code.bin 0 0 0 %s/plain.bin\n' "$root" | ./build/kotowari 128 128 0 1 0
printf 'tests/code.bin 0 0 0 %s/traced.bin\n' "$root" | \
    KOTOWARI_TRACE_DIR="$root/repeat" ./build/kotowari-trace 128 128 0 1 0
cmp "$root/plain.bin" "$root/traced.bin"
```

## 怎样读结果

[比较器](../checks/compare_traces.py)输出 JSON。退出码 0 表示所选范围内逐位相同，1 表示有差异，2 表示输入、维度、文件完整性、有限性或重放来源等条件不满足。数值统计只供定位。没有容差、余弦相似度或首选 token 通过条件。

- `native.first_divergence` 给出按前向顺序第一个有差异的张量，以及按行排列的第一个不同元素。索引从 0 开始，`position` 是全提示中的位置。位型统一显示成精确展开的 FP32，可区分正零与负零。
- `native.first_observed_divergence` 仅看直接采集值。`native.tensors.logits` 覆盖所有已采集的词表行。各层如 `native.tensors["layer.03.context"]` 记录元素数、位差数量、最大绝对误差和均方根误差。
- `replica_mismatches` 单列两卡副本的位差。副本有差异时，主表仍给出 rank 0 与原生参考的对照，并记录 rank 0 与 rank 1 首个差异，整体失败。
- `first_pointwise_divergence` 和 `pointwise_mismatches` 只统计直接操作数逐元素相同的位置，覆盖 V 传递、注意力门控、FFN 激活乘积、未投影的恒等输出和 logits 软截断。某处输入已不同，不妨碍检查其他输入相同的位置。

即使相同操作数上的逐元素检查均通过，剩余差异仍需逐项核对实际规约顺序、掩码、归一化和舍入。任何差异都保留失败状态。一次短样本相同也无法证明其他输入、解码、视觉塔或满窗行为。

## 张量位置和精度

双卡文件均按 token 优先、小端连续排列。比较器核对提示内容及其 SHA-256、SP 强度、形状、字节数和张量集合。注意力头、MLP 通道及词表分片按 rank 0、1 拼接，张量并行的输出投影保留两卡各自的 FP32 部分和。

| 位置 | 核对内容 |
|---|---|
| `embed` 和每层 `pre` | 入口归一化及图片、视频替换后的残差、该层注意力输入归一化 |
| `q/k/v`、`context`、`gated` | 进入注意力的实际 Q/K/V、门控前的注意力结果、输出投影的输入 |
| `attn`、`mlp_pre`、`down_in` | 注意力残差、前馈归一化、下投影输入 |
| `ffn`、`out` | SP 前后的残差，SP 关闭时也各采一次 |
| `final`、`logits` | 最终归一化和软截断后的实际词表结果 |

这些直接观测值按实际缓冲区类型写为 `.bf16` 或 `.f32`。当前格式 2 的
`embed`、`attn`、`ffn`、`out` 均为物理 BF16。读取历史格式 1 时，仍按原始 FP32
缓冲区逐位核对这些残差。两种格式的 logits 和 GEMM 累加器都保存为 FP32，低 16 位
完整参与检查。比较时将 BF16 补零精确展开。所有层合计有 575 个直接观测张量。

另有 417 个 `derived=true` 的诊断值。引擎融合了线性层后的 BF16 转换，采集器保留转换前的 `acc_*.f32`。比较器只在 [ops.cuh](../cuda/ops.cuh) 声明的转换点按最近偶数舍入，得到 `q_raw/k_raw/v_raw/gate_raw`、`gate/up`、`raw_logits`。对 `o_raw/down_raw` 先用 FP32 相加两卡部分和，再做同一转换。`nonzero_low16` 记录转换前的非零低位元素数。推导值用于核对操作数，不能单独证明融合内核执行了该转换。

## 固定每层输入后重放

```bash
"$py" -m checks.compare_traces merge "$root/cuda/0" "$root/merged/code"
"$py" -m checks.native_text --device cuda:0 --replay "$root/merged" --out "$root/local" tests/code.bin
"$py" -m checks.compare_traces compare "$root/hf/code" "$root/cuda/0" \
    --replay "$root/local/code" > "$root/paired.json"
```

合并目录以提示文件名去掉扩展名命名。发现副本不同或直接观测值不能无损存成 BF16 时，`merge` 拒绝发布清单。清单记录各文件 SHA-256 和推导值来源。原生重放从合并结果读取每层的实际输入以及最终归一化的输入，独立执行各层。也可传 `--layer 3` 只重放第 3 层。比较器核对实际读入的每份数据摘要及原生模型元数据，分别报告 `native` 和 `replay`。重放不会覆盖端到端结果。

进一步定位时，用 [native_replay](../checks/native_replay.py) 在每个对齐的张量边界检查原生输出，再注入记录值，限制上游误差在同一层中传播。`pointwise_mismatches` 列出相同操作数下有差异的逐元素计算组。包含规约的计算组也可能含非规约运算，需继续拆分才可归因。

```bash
"$py" -m checks.native_replay --device cuda:0 "$root/merged/code" > "$root/isolated.json"
```

## SP、较长提示和多媒体

- 普通版和 SP 版可在同一进程分别写入两个任务。将 `SP 1 0 0 -` 插在第二条提示指令之前，关闭时用 `SP 0 0 0 -`。原生调用加 `--sp`，需要时显式指定 `--direction direction.bin`。比较器核对两卡实际使用的方向数据和原生文件摘要。
- 长度大于 128 时，提示必须完整放进一个 chunk。把程序的前两个参数设为足够大的容量和 chunk，如 `1024 1024`，显式设 `KOTOWARI_TRACE_TAIL=1`，原生参考和完整重放均传 `--tail 1`。尾行数可取 1 至 128。此时仅 `final`、`raw_logits`、`logits` 取末尾指定行，所有层仍覆盖完整提示。报告的 `first_logit_position` 和 `logits_rows` 标明范围。
- 图片和视频可单独或交错出现。两侧使用相同的归一化特征，分别由[原生图片采集](../checks/native_vision.py)和[原生视频采集](../checks/native_video.py)生成。每个占位符对应 6,656 个小端 BF16 元素。文件只包含特征行，时间戳和分隔符仍由原始 token 表示。

| 输入 | 占位符 ID | 离线诊断程序 | 原生参考与完整重放 | 采集和合并文件 |
|---|---:|---|---|---|
| 图片 | 200092 | `KOTOWARI_TRACE_IMAGE` | `--image` | `image.bf16` |
| 视频 | 200091 | `KOTOWARI_TRACE_VIDEO` | `--video` | `video.bf16` |

同类特征按提示中出现的先后顺序拼接。采集器按完整提示的顺序替换每个连续片段，
图片和视频分别推进各自的读取位置。时间戳不会重置视频偏移量。比较器核对文件大小、
有限性、SHA-256，并从两卡及原生 `embed` 中按各自占位符再次抽取特征行，逐位验证
实际插入的顺序。没有相应占位符时不要设置该输入，切换特征文件时重新启动离线进程。

以下 Bash 示例从实际 Coder393 权重运行官方 Transformers 视频前向，并对照文本入口。
图文视频混合样本沿用同一流程。把 `ids` 换成混合提示的完整 token 文件，
`video` 和 `image` 分别指向该提示的归一化视频和图片特征。

```bash
py=refenv/bin/python
mkdir -p validation
root=$(mktemp -d validation/video.XXXXXXXX)
"$py" -m checks.native_video --device cuda:0 --case bias72 --out "$root/video"
ids="$root/video/bias72/prompt.bin"
video="$root/video/bias72/normalized.bf16"
image=
unset KOTOWARI_TRACE_IMAGE KOTOWARI_TRACE_VIDEO KOTOWARI_TRACE_TAIL
args=(--video "$video")
export KOTOWARI_TRACE_VIDEO="$video"
if [[ -n "$image" ]]; then
    export KOTOWARI_TRACE_IMAGE="$image"
    args+=(--image "$image")
fi
if (( $(stat -c %s "$ids") > 128 * 4 )); then
    export KOTOWARI_TRACE_TAIL=4
    args+=(--tail 4)
fi
stem=$(basename "$ids" .bin)
"$py" -m checks.native_text --device cuda:0 --out "$root/hf" "${args[@]}" "$ids"
printf '%s 0 0 0 -\n' "$ids" | KOTOWARI_TRACE_DIR="$root/cuda" \
    LINK_TILE=1024 ./build/kotowari-trace 4096 4096 0 1 0
"$py" -m checks.compare_traces merge "$root/cuda/0" "$root/merged/$stem"
"$py" -m checks.compare_traces compare "$root/hf/$stem" "$root/cuda/0" > "$root/direct.json" || test "$?" = 1
"$py" -m checks.native_replay --device cuda:0 "$root/merged/$stem" > "$root/replay.json" || test "$?" = 1
unset KOTOWARI_TRACE_IMAGE KOTOWARI_TRACE_VIDEO KOTOWARI_TRACE_TAIL
```

继续按[规约和覆盖检查](native_text.md)核对差异。文本对照从特征插入处开始，
视觉塔、视频采样、空间缩放和时间戳另行验证。

按格式 2 的实际张量尺寸估算，64 个位置全量记录约占 1.65 GiB 的双卡采集空间，
另加一套原生结果约 0.84 GiB。512 个位置保留最后一行时，双卡采集约 12.40 GiB，
原生结果约 6.36 GiB。合并和完整重放各需约一套原生结果的额外空间。多媒体还需
另计特征文件。可用 `refenv/bin/python -m unittest checks.test_compare_traces -v`
在 CPU 上检查比较器和采集器的主机端媒体注入。
