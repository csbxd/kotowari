# 如何验证 Coder393 的数值与能力

验收分成四个独立问题。权重能否逐位还原，算子差异能否归因于规约顺序或同标称精度下的原生指令内部舍入，跨请求缓存和投机验证是否改变相同计算历史的结果，以及客户端传入的信息是否正确进入模型。任何一项都不能代替其他项。

实测数据、差异数量与样本边界见[双卡验证记录](measurements.md)。

## 参考与判定

基准为[发布者的 Coder393 BF16](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16)及该目录的配置、分词器、模板、图像和视频处理器。使用官方 Transformers 5.19.0 的 `MuseGlimmerForConditionalGeneration`，以原生 BF16 权重运行 eager 前向。参考进程按层装载原始张量以限制显存。详细版本与差异见[参考来源](native-provenance.md)。

- **先保留端到端差异。** 两边独立计算，直接比较所有采集位置的位型，报告首处分歧、差异数量和词表覆盖。最终 logits 可以有位差，接近的余弦、NLL 和少量相同 token 均不能解释原因。
- **只在可对齐的地方要求相同。** 逐观测点固定上游操作数，再执行官方算子。逐元素运算、掩码、位置、精度转换都必须一致。含规约的步骤，需保留原始 BF16 输入及乘积集合，明确重放分片、加和及舍入。归因于硬件原生算术时，须固定操作数并提供可复现的指令或内核对照。仅凭标称精度相同无法完成归因。实现见[归一化与 SP](native_text.md)、[注意力](attention-witness.md)和[线性层](linear-witness.md)。
- **防止共有错误。** [张量采集](traces.md)区分直接观测和从累加器推导的值。后者需结合源码、独立控制计算和反例测试。参考与被测方使用同一组算子输入，不会把两边各自传播的差异当成下一步的新错误。
- **失败即保留。** 直接比较器和逐点重放的退出码 1 表示确实观察到了差异。完整验证脚本只在这两个诊断步骤接受该返回值。后续必须把全部差异归入有证据的计算，缺失张量、非有限数、来源错配和未解释差异都会使验收失败。
- **结论有限定范围。** 通过表示这些输入下的差异可逐项复现。它不能证明所有输入、驱动、编译器和第三方库实现都满足同一性质。改变 CUDA 版本、驱动、转换点、分块或库版本时必须重跑受影响的检查。

## Rust 主机自检

从仓库根目录运行 `cargo test --locked`，只需 [Rust 主机依赖](../README.md#准备与构建)。这组测试使用 CPU 上的模拟工作进程，不需要权重、CUDA 或 Python。

若已有 Coder393 BF16 目录中的 `tokenizer.json` 和 `chat_template.jinja`，还可验证真实模板与词表。下面的 `render` 读取一行 JSON，输出提示的 token ID，不执行模型前向。

```bash
export KOTOWARI_MODEL_DIR="${KOTOWARI_MODEL_DIR:-$HOME/models/coder393/BF16}"
cargo test --locked --lib -- --include-ignored \
  --skip slot::gpu:: --skip slot::step_scores::committed
echo '{"model":"muse-glimmer-1.5-coder393","messages":[{"role":"user","content":"你好"}],"reasoning_effort":"low"}' |
  cargo run --locked -- render --date 2026-01-01
```

若已安装 rustfmt 和 Clippy，可运行 `cargo fmt --all -- --check` 与 `cargo clippy --locked --all-targets -- -D warnings`。

## 准备参考环境

完整核验需要将 `KOTOWARI_MODEL_DIR` 指向含全部分片的 BF16 发布目录，按 [README](../README.md) 构建。以下 Python 环境用于独立验证。使用 Linux x86-64 和支持当前 CUDA 工具链的 PyTorch wheel。示例中的测试目录须未被其他进程占用。

```bash
python3 -m venv refenv
refenv/bin/python -m pip install -r checks/requirements-native.txt
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export KOTOWARI_MODEL_DIR="${KOTOWARI_MODEL_DIR:-$HOME/models/coder393/BF16}"
mkdir -p tests validation
./target/release/kotowari verify > validation/checkpoint.json
refenv/bin/python -m checks.prompts
refenv/bin/python -m checks.needles
refenv/bin/python -m checks.fixtures
```

最后一步使用 DejaVu Sans Mono Bold 字体生成合成图片。日期敏感的样本固定了模板日期。在线请求仍使用实际日期。采集包含原文、完整内部张量和分数，请只使用公开或自造数据，在私有目录保存原始证据。

## CPU 参考对照

```bash
CUDA_VISIBLE_DEVICES='' refenv/bin/python -m unittest \
  checks.native_text_test checks.native_vision_test checks.test_compare_traces \
  checks.test_reduce_attention checks.test_long_attention checks.harness_test \
  checks.test_directions checks.test_delta_result checks.test_checkpoint_pair \
  checks.test_score_audit checks.test_linear_controls checks.test_linear_schedule \
  checks.test_dense_head checks.test_vision_attention
refenv/bin/python -m checks.compare_render --extended --model "$KOTOWARI_MODEL_DIR" --binary target/release/kotowari
refenv/bin/python -m checks.media_parity --extended --model "$KOTOWARI_MODEL_DIR" --binary target/release/kotowari
refenv/bin/python -m checks.native_video --preprocess-only --binary target/release/kotowari --out validation/video-pre
```

没有 CUDA 时，独立注意力的一项设备对照会明确跳过。

## 形式化验证

```bash
python3 -m venv target/formal-venv
target/formal-venv/bin/python -m pip install --no-deps -r formal/requirements.txt
PYTHON=target/formal-venv/bin/python ./scripts/prove.sh
```

验证器结合源码检查、符号执行、有限域穷举、Z3 和故意修改后的反例。需要 Rust 2024 与 C++17 编译器。请先装好固定的 FlashAttention 头文件，以便同时校验实际依赖。

| 范围 | 核查内容 |
|---|---|
| [可逆存储](formal-codec.md) | BF16 位型、例外编码、布局与还原 |
| [浮点计算图](formal-fp.md) | 相同规约接口下的逐元素计算、舍入、SP 开关及线程映射 |
| [KV 与缓存](formal-cache.md) | 滑窗归纳、投机回退、已提交解码末尾、缓存身份、工作区容量和位置边界 |
| [采样](formal-sampling.md) | 在目标分数相同的前提下，随机字、惩罚计数和提交序列一致 |
| [视觉](formal-vision.md) | 静态图与视频组的索引、时间配对、插值、窗口、投影和文本写入 |

## 双版本权重验证

[差分验证流程](weight-delta.md)分别从发布文件、CPU 解码、双卡读回和推理路径核对两版。双版服务运行 HTTP 验收时设置 `KOTOWARI_TEST_DUAL=1`，使模型列表检查要求四个别名。

## 独占双卡验证

先关闭占用双卡的服务，确认无其他计算任务。以下命令分别运行。最大图片的独立 16 头参考需要额外的主存临时区，详见[完整网格的检查方法](native-vision.md#最大网格与显存)。完整原生轨迹需要大量磁盘空间，2,049 个位置仅双卡、参考、合并三套原始值就超过 100 GiB。

```bash
refenv/bin/python -m checks.native_ops --full-rope
KOTOWARI_ATTENTION_GPU_TEST=1 refenv/bin/python -m unittest checks.test_reduce_attention checks.test_long_attention
./scripts/verify.sh
./scripts/verify_native.sh tests/code.bin validation/code
./scripts/verify_native.sh tests/zh.bin validation/zh
./scripts/verify_native.sh tests/reason.bin validation/reason
./scripts/verify_native.sh tests/narrow.bin validation/narrow
# 自定义路径时，请将 KOTOWARI_DIRECTION_FILE 导出给准备、采集和复核命令。
SP=1 ./scripts/verify_native.sh tests/code.bin validation/sp
./scripts/verify_native.sh tests/visual.bin validation/visual tests/code.png
./scripts/verify_native.sh tests/boundary.bin validation/boundary
./scripts/verify_native.sh tests/aligned.bin validation/aligned
refenv/bin/python -m checks.audit --native validation/code --native validation/sp
refenv/bin/python -m checks.dense_head validation/aligned > validation/aligned-head.json
```

`verify.sh` 比较同一执行器使用原始和可逆存储时的逐字节结果。每次 `verify_native.sh` 另行读取发布清单，验证实际文件、双卡累加器和两套 cuBLAS 控制结果。短提示保留每个位置的 202,048 个词表分数。超过 128 个位置时仍保留全部逐层值，默认只保留最后四行最终归一化和词表结果。可在启动前用 `TAIL` 设置 1 至 128。每轮都应使用新的输出目录。

验收 129 至 4,096 个位置的提示时，继续运行[全位置词表检查](dense-head.md)。该程序先复查已有主干证据，再从两侧各自留存的第 51 层输出起，逐行重放最终归一化、完整词表投影和软截断。所有已保留尾行都须与首次采集一致。整段原厂输出、按双卡分块的原厂输出、双卡结果和固定操作数后的局部差异分别报告。

[图像验证](native-vision.md)另含 463 个视觉记录点和偏置舍入探针。视频参考使用一次完整的原生 `get_video_features()`，逐组核对 Rust 的帧、时间戳、网格、占位符、BF16 补丁与工作进程的归一化特征。

```bash
refenv/bin/python -m checks.native_video --device cuda:0 --binary target/release/kotowari \
  --worker build/kotowari --out validation/clips
VIDEO_DIR=validation/clips/bias72 ./scripts/verify_native.sh \
  validation/clips/bias72/prompt.bin validation/video
```

## 缓存、投机解码与满窗

在已完成 `./build.sh` 的目录中独占双卡运行。主机和 CUDA 工作进程需使用同一版本，才能识别 `resume` 命令。

```bash
KOTOWARI_CHUNK=4096 KOTOWARI_FULL_SCORES=1 ./scripts/validate_gpu.sh
refenv/bin/python -m checks.audit --slot validation/slot.json \
  --require-full-scores --step-scores validation/step_scores.json
CHUNK=8192 DRAFT_WIDTH=8 LINK_TILE=1024 ./scripts/bench.sh validation/bench
```

- [解码续算](../src/slot/gpu.rs)测试 `slot::gpu::decode_reuse` 用逐词和 DFlash-2 两条路径跨过草稿与目标环的回绕点，再分别完全命中已提交末尾和追加后缀。对照组禁用缓存，按实际提交宽度重放已接受的输入，再运行相同后缀。逐位核对末行 logits 和每步的全词表分数，同时核对生成 ID 和验证块长度。完整冷算可能使用另一种分块，需要单独做算子归因。
- [真实插槽](../src/slot/gpu.rs)比较冷启动与检查点复用时的全词表、生成 ID、图像和视频替换、取消恢复及别名切换。检查 SP 回到普通版以及 SP 强度为零时，普通版的完整分数保持不变。
- [逐步对照](../src/slot/step_scores.rs)另启工作进程，读取每次真正提交给采样器的所有目标行，逐字节比较逐词和 DFlash-2，覆盖滑窗、4,096、8,192、65,536 分界以及发生拒绝的正温度请求。上述命令还要求使用 1,048,536 个输入位置做检索及 40 步续写，详细过程见[长提示对照](long-attention.md)。仅做短测时同时省略 `KOTOWARI_FULL_SCORES=1` 和 `--require-full-scores`。采集需传输大量分数，不能用来计时。
- [性能基准](../scripts/bench.sh)需要 `nvidia-smi` 和读取内核事件的权限。先完整填入 1,048,576 个真实位置，再恢复最后一块之前的状态，重算末块前缀，独立测 1,048,448 输入加 128 输出。不得将这两段拼接成超过上下文上限的一次请求。比较 100K、1M 检索结果和多种投机宽度，核对权重校验、非有限数、GPU Xid 和内存事件。计时口径见[评估脚本](../checks/assess.py)。脚本默认要求独占，按两秒间隔检查其他 GPU 计算进程。专门测共享负载时可传 `KOTOWARI_BENCH_EXCLUSIVE=0`。

## HTTP 与客户端

使用隔离的本机测试服务和一次性凭据，确保没有其他客户端。探针会替换插槽内的前缀，发送中断请求并触发排队上限。请勿与上面的独占测试同时运行。

```bash
export KOTOWARI_TEST_URL=http://127.0.0.1:18081
export KOTOWARI_CLIENT_KEY_FILE="$HOME/.config/kotowari/test.key"
refenv/bin/python -m checks.harness --url "$KOTOWARI_TEST_URL" \
  --key-file "$KOTOWARI_CLIENT_KEY_FILE" --out validation/http.json
refenv/bin/python -m checks.audit --api validation/http.json
refenv/bin/python -m checks.validate_api > validation/aliases.jsonl
refenv/bin/python -m checks.validate_live --full > validation/live.jsonl
```

[协议用例](../checks/harness.py)检查流式与非流式结果、工具调用、图像和视频、显式错误、客户取消、队列、缓存用量及 OpenCode 与 Codex 的请求形状。客户端探针与算子重放是两套独立的验收。

要通过 OpenCode 实测，先按[服务指南](service.md#选择主权重)配置模型，再用 `KOTOWARI_PROVIDER` 指定已有的提供商 ID。以下命令对两个版本分别运行普通模型的文本测试和 SP 变体的截图测试。只提供 Coder393 时，省略 `KOTOWARI_TEST_DUAL=1`。

```bash
KOTOWARI_PROVIDER=kotowari KOTOWARI_TEST_DUAL=1 refenv/bin/python -m checks.validate_opencode
```

旧客户选择 `n_probs` 时返回逐 token 的 `content` 对象。原生文本续写的 `logprobs` 则使用并列数组。别名测试比较全可见样本的两种分数，另测同时到来的两种模型请求、流式工具回放和客户端中断。完整服务测试开启 `--full` 后会发起长图文请求和 1,048,536 个提示位置的冷、热检索。客户端首字时间从开始发送请求算到第一段非空文本，不把保活注释或空帧算作生成。显存采样在独立的视觉阶段进行。
