# 长上下文全局注意力的同操作数检查

[检查程序](../checks/long_attention.py)对照 [生产 CUDA 入口](../cuda/native_attention.cuh) 与 Transformers 5.19.0 的 `eager_attention_forward`。范围从 Q、K 的归一化及可选旋转结束后开始，到输出门控前为止。每个选定查询都比较两个 rank 的全部 32 个头，每头 128 维，计算包含所有可见键。检查保留原生 BF16 位差，逐步替换规约次序后要求每一位都能复现。

## 操作数和边界

[采集代码](../cuda/trace.cuh) 的 `long_context` 在 `KOTOWARI_FULL_SCORES=1` 的满窗测试中记录第 3 层。检索提示由测试程序构造，Q、K、V 和 context 取自双卡前向。`KOTOWARI_TRACE_ATTN` 指向全新的输出目录。每个 `n` 子目录里的 `prompt.bin` 是全部 n 个小端 int32。每个 `rank0`、`rank1` 子目录中有 `shapes.json` 和 `layer.03.{q,k,v,context}.bf16`。文件是小端 BF16，Q 和 context 的形状为 `[t,16,128]`，K、V 为 `[n,1,128]`。

| 总键数 n | 本批 t | 已有键数 | 目的 |
| ---: | ---: | ---: | --- |
| 12,288 | 4,096 | 8,192 | 预填充调度下界和跨带合并 |
| 69,632 | 4,096 | 65,536 | 预填充及 512 行分批 |
| 1,044,480 | 4,096 | 1,040,384 | 接近满窗的 128 行分批 |
| 1,048,536 | 88 | 1,048,448 | 预填充尾块 |
| 1,048,537 | 1 | 1,048,536 | 单步解码，非对齐的 FP32 softmax 行首和尾部 |
| 1,048,536 | 8 | 1,048,528 | 取原 88 行的末 8 行，重分批验证 |
| 1,048,576 | 1、8、17、128 | n−t | 循环拼接短提示的 Q、K、V，分别走窄、宽及预填充路径 |

原批次先对全部 `t × 32 × 128` 个输出逐位比较独立 CUDA 调用和双卡采集，再挑选 query 与官方 eager 对照。`--t 8` 改变批宽时，`inventory.regrouped` 为真，跳过原 context 比较。`--repeat-to` 仅接受 [合并短轨迹](traces.md)，沿 token 维按 `i % 原长度` 取 K、V，Q 对应最后 t 行的同一映射。`inventory.synthetic` 表示操作数经过这种人工扩展，`prompt_source` 另记样本类型。循环扩充没有重算位置编码或模型隐状态。

**结论只适用于所列操作数和选中的行。** 每次官方 eager 调用只有一行查询。改变查询数可能改变 GEMM 的规约树，因此整层全行 eager、整模型满窗输出、KV 缓存生成和模型能力都需要另行验证。

## 复查

在仓库根目录，用[已校验发布文件](native-provenance.md)和[原生 Python 环境](native_text.md)运行。`cap` 指向上述采集目录，`merged` 指向已有的短提示合并目录。此处只需一张空闲卡，两个 rank 的 CUDA 输入按顺序处理。

```bash
set -eu
cap=validation/long-capture
merged=validation/code/merged
out=validation/long-attention
mkdir -p "$out"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -m unittest checks.test_long_attention -v
python -m checks.long_attention --compile-only build/check_long_attention.so
for n in 12288 69632 1044480 1048536 1048537
do
    python -m checks.long_attention "$cap/$n" --inventory > "$out/$n.inputs.json"
    rows=()
    case "$n" in
        1048536) for ((i=0; i<88; i++)); do rows+=(--row "$i"); done ;;
        1048537) rows=(--row 0) ;;
        *)
            step=512
            if [[ $n == 1044480 ]]; then step=128; fi
            for ((i=0; i<4096; i+=step)); do
                for j in 0 1 $((step/2)) $((step-1)); do rows+=(--row "$((i+j))"); done
            done ;;
    esac
    python -m checks.long_attention "$cap/$n" "${rows[@]}" \
        --expect "$out/$n.inputs.json" > "$out/$n.json"
done
python -m checks.long_attention "$cap/1048536" --t 8 > "$out/1048536-regroup8.json"
for t in 1 8 17 128
do
    python -m checks.long_attention "$merged" --repeat-to 1048576 --t "$t" > "$out/1048576-cyclic-$t.json"
done
```

`--inventory` 只做 CPU 输入检查，核对形状、字节数、有限性和短轨迹清单，输出文件及实际输入的 SHA-256。`--expect` 绑定事先保存的清单。原始长采集的 `shapes.json` 只包含形状，需要保留采集记录和来源。检查器固定了 Coder393 配置及权重索引摘要、建模和掩码源码摘要。注意力子函数自身无权重，程序不会重读所有分片，也无法单凭这些摘要证明 QKV 来源。

默认选首尾、首块交界两侧、中点两侧、末块交界两侧，t 不超过 8 时选全部行。`--row 0 --row 4095` 可显式指定零基批内行。默认官方调用同时计算 32 头，满窗时 `repeat_kv` 展开的 K 和 V 合计 16 GiB。`--rankwise` 按 16 头分别调用，同样覆盖两个 rank，改变的矩阵形状会写入报告。`peak_allocated_bytes` 和 `peak_reserved_bytes` 是 PyTorch 分配器统计。生产工作区为 320 MiB，额外只保存所选行的工作区切片。

## 逐位判定

1. [桥接代码](../checks/check_long_attention.cu) 直接编译实际内核，绑定三个头文件和桥接源码的摘要。完整调用后，为读取已被后续块覆盖的工作区，重放选中行所在的生产分块。该块全部输出必须与完整调用逐位一致。再核对设备 Q、K、V 与输入摘要。
2. 官方 `eager_mask` 按查询的绝对位置生成 `[1,1,1,n]` 的 BF16 掩码，独立检查每个键的位型。先复现官方原始 QK、缩放、指数分子、FP32 概率、BF16 权重和 PV。用最小有限值加掩码与负无穷屏蔽所得指数分子也须逐位一致。
3. 独立 WMMA 按连续 16 项的顺序重放 QK。每个 BF16 点积再以 FP32 缩放，转回 BF16。有变化时，按同样的原生顺序重算并核对 FP32 softmax。CUDA PyTorch 2.16.0 的 [SoftMax.cu](https://github.com/pytorch/pytorch/blob/3136e671b6655d0fc6b0ac390914ce030fdb473c/aten/src/ATen/native/cuda/SoftMax.cu) 根据长度、行首对齐和共享内存选择寄存器、共享内存或全局路径。全局路径每行单独处理开头的对齐元素和不足 4,096 项的尾部。任何 FP32 概率与 ATen 不同均拒绝归因。
4. 固定指数分子和 FP32 除法，只改变正数加法顺序。[长预填充](../cuda/native_prefill.cuh) 每 4,096 键由四个逻辑线程先加相邻两项，再各自跨 8 项累加。[保留分数的长路径](../cuda/native_long.cuh) 每轮 256 个线程各连加 8 项。各带合并后才能除以全局分母，随后转回 BF16。此阶段仍用官方形状做 PV。
5. 最后独立 WMMA 对 BF16 概率和 V 做 PV，每片有 2,048 或 4,096 个键，最后一组补零。每片 FP32 结果按片序从正零开始相加，最后转 BF16。逐项核对工作区的 FP32 峰值、分母和所有 PV 部分和。保留分数的路径还核对缩放、屏蔽后的 BF16 分数。预填充路径未存储中间分数，无法直接检查寄存器中的每个值。

`different` 和 `attributed` 沿用[短提示归因口径](attention-witness.md)。`unexplained` 统计最终路径对所有选中输出的残差，区分正负零。退出 0 要求所有中间等式成立且残差为零，退出 1 仍有残差，退出 2 代表输入、版本或中间等式检查失败。单行下的 `first_index` 按 `[0, 组内头, 维]` 记录，结合 `position` 和 `first_head` 可还原全局坐标。`sha256_native_bytes` 为官方 eager，`sha256_tree_bytes` 为替换规约后的重放，`sha256_production_bytes` 为生产 CUDA。规约归因依赖 [硬件和浮点原语前提](formal-fp.md)，CPU 定向用例仅验证检查程序。

## 采集实际长请求

以下是离线专用诊断。准备发布文件和测试输入，确认双卡空闲。诊断目录必须事先不存在。长注意力和缓存状态使用各自的显式采集开关，可以独立启用。只有采集构建会读取这些开关。长注意力轨迹包含实际提示及内部张量，请只用人工构造的输入。

```bash
mkdir -p tests validation
refenv/bin/python -m checks.needles
make build/kotowari-trace
KOTOWARI_RUN_GPU_TESTS=1 KOTOWARI_CHUNK=4096 \
KOTOWARI_FULL_SCORES=1 KOTOWARI_TRACE_ATTN="$PWD/validation/long-capture" \
KOTOWARI_TRACE_STATE="$PWD/validation/long-state" \
KOTOWARI_WORKER=build/kotowari-trace \
cargo test --release --locked --lib -- --ignored --exact slot::step_scores::committed \
    --nocapture --test-threads=1 > validation/long-scores.log 2>&1
grep '^{"test":"step_scores"' validation/long-scores.log > validation/long-scores.json
refenv/bin/python -m checks.audit --step-scores validation/long-scores.json \
    --require-full-scores --state validation/long-state/state.json
```

本测试使用 1,048,536 个真实提示位置。先从冷缓存检索三个标记，逐步检查至自然 EOS 或 40 个 token 的预算。再换掉末 4,096 个输入位置，要求复用超过一百万个位置，完成 40 步代码续写并在第 16 步后仍有多行提交。两次均先逐词生成，再命中全部提示位置，以 DFlash 验证每步的全部 202,048 个词表项。最后对改尾提示禁用缓存，从第零个位置重新计算，和复用分支直接比较 40 个输出 ID 及每一行完整的目标分数。第一个 token 由最后一个提示位置的 logits 产生。长注意力采集来自第一条冷请求。请用[无采集构建](../scripts/bench.sh)测吞吐。

### 复核实际缓存状态

可选的 [状态检查器](../cuda/state_trace.cuh) 在上面五次预填充结束后、首次采样前读取两卡的持久化状态。它覆盖全部 13 个全局层的有效前缀、39 个滑窗层的整个 2,064 行环、5 个草稿层的整个 2,048 行环，分别检查 K 与 V，并核对主机端的完整首行 logits。不含未使用的全局 KV 尾部或已经消费的临时草稿特征缓冲。

原始提示检查冷算与全命中，改尾提示检查部分命中与全命中、部分命中与冷算。改尾时，实际恢复点之前的全局 KV 必须保持逐字节相同，整段全局 KV 和 logits 则各自至少有一个字节改变。后两项检查用于排除误用同一提示的情况。

只有显式设置 `KOTOWARI_TRACE_STATE`、两项测试开关且使用采集构建时才启用。使用本地磁盘目录，单份状态数据约 13.1 GiB，写时复制文件系统建议额外预留 28 GiB 空间。检查器在写数据前就移除临时文件的目录项，按 4 MiB 分段核对。最后只输出字节数、命中位置和比较关系。审核须同时提交 Rust 完整分数报告，单独的状态记录不足以说明生成已通过。
