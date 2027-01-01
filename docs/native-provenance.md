# Coder393 的原生 BF16 参考从哪里来

本项目的基准是 **Transformers 5.19.0 的 `MuseGlimmerForConditionalGeneration` 加载 nerkyor 发布的 Coder393 BF16 权重**。采集普通版参考轨迹时使用 eager 注意力，关闭 SP、回放和 KV 缓存。具体执行见[文本前向](native_text.md)和[静态图前向](native-vision.md)。这个基准可用于逐算子核对，无法单独证明复现了发布者的评测环境。

## 确认实际运行的模型

固定 [Coder393 的 BF16 目录](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16)。[发布配置](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16/config.json)指定上述模型类和 BF16。它与 [Meta 1.5 的配置](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json)仅相差末尾换行。配置、架构名或分片索引都不足以区分两套权重。

在执行参考前向的同一个 `KOTOWARI_MODEL_DIR` 下按[发布者清单](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16/SHA256SUMS)核对 23 个文件，包括 12 个主模型分片。先校验清单本身，再逐文件校验。下面的检查只读本地文件。

```bash
(
  set -eu
  cd "${KOTOWARI_MODEL_DIR:-$HOME/models/coder393/BF16}"
  printf '%s  SHA256SUMS\n' e78663de494014c0e985e81746fa8dbb6fe43227af3e3a91bda5abd53d1372dd | sha256sum --check --strict -
  sha256sum --check --strict SHA256SUMS
)
```

[文本加载器](../checks/native_text.py)按索引读取这些分片，逐模块检查 BF16 并装入原生层。[视觉加载器](../checks/native_vision.py)读同一目录的视觉塔及投影权重。复查时将文本轨迹 `manifest.json` 的 `sha256_config` 和 `sha256_index` 分别与清单中的 `config.json` 和 `model.safetensors.index.json` 对照，并保留上述分片校验结果。使用代用权重的单测只能验证检查程序。

## 发布者的评测与版本信息

- [发布者的 BF16 评测表](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/README.md#L456-L464)将 731/798 记在 SGLang 加 DFlash-2 下。[训练说明](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/README.md#L638-L651)另列 PyTorch DDP、FP32 LoRA 主参数和 FP32 softcap 交叉熵。训练损失的精度不能直接套用到推理 logits。
- `transformers_version=5.15.0.dev0` 是[配置序列化写入的版本](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/configuration_utils.py#L1130)。[最初合入 MuseGlimmer 的提交](https://github.com/huggingface/transformers/commit/fe95f5423d65951cf63055d519dd7fa5ae12eb8d)也标为此开发版本，其模型源码与 [5.15.0 正式版](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py)逐字节相同。开发版本号不能唯一确定提交，也没有指定推理后端。项目另行固定了 [5.19.0 的 wheel 和源码摘要](../checks/requirements-native.txt)。

## 从 5.15.0 到 5.19.0 的数值边界

| 路径 | 对照结果 |
| --- | --- |
| 文本 | 两版的嵌入归一化、两种 RMSNorm、[Q/K 归一化、门控、eager 注意力和残差](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L250-L406)、MLP 函数体一致。softmax 用 FP32，概率转回 BF16 后与 V 相乘。[语言头之后](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L1171-L1181)都依次乘 `output_multiplier`、除 20、取 tanh、乘 20，保留各步的 BF16 舍入。 |
| RoPE | [文本相位计算](https://github.com/huggingface/transformers/commit/c633787a7acb9bd11e57cd8d599be2b767bbdbaa)从内维为 1 的 FP32 矩阵乘法改成 FP32 广播乘法。视觉改用轴向 RoPE，[旧配置中的 default 会转换为 axial](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/modeling_rope_utils.py#L808-L810)。公式一致仍需核对实际设备的频率、正余弦和舍入。 |
| 图像 | 图片处理器源码逐字节相同。视觉位置插值由[模型内的四点计算](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L674-L748)改用[公共函数](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/vision_utils.py#L191-L298)。坐标从 `(i+0.5)*(32/size)-0.5` 变为 `(i+0.5)*32/size-0.5`，FP32 权重在求和前就可能不同。 |

可复查的合成反例取 `grid_thw=[[1,12,36]]`、零填充、`align_corners=False`、`spatial_merge_size=1`。在 CPU PyTorch 2.15.0 上分别执行两版插值函数，第 8 号补丁（从 0 编号）的四个索引均为 `[7,8,39,40]`。若该通道四个 BF16 表值为 `[0.42578125,1.0859375,0.87109375,-0.484375]`，采用相同的 FP32 加权求和后转回 BF16，旧版为 `0x3f3d`，新版为 `0x3f3e`。此例只证明两种算法可以产生不同结果。

## 升级时单独核对 1.5 视觉

[Meta 1.5 说明](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md#L85-L89)及[对应实现](https://github.com/vllm-project/vllm/blob/db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9/vllm/model_executor/models/muse_glimmer.py#L1036-L1042)区分 1.0 的 xy 和 1.5 的 ij。Coder393 配置为 `use_ij_pos_encoding=true`。[5.19.0](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L695-L707)直接传入高、宽，符合 1.5 的顺序。后续 [#50847](https://github.com/huggingface/transformers/pull/50847) 引入高宽互换，[5.27.1](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L682-L696)仍无条件互换。升级时用横图和竖图检查索引与权重，方图无法暴露这一差别。

另外，[5.19.0 的视频入口](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L934-L944)直接复用图像路径，未实现 1.5 的 [`video_compression_ratio=4` 空间池化](https://github.com/vllm-project/vllm/blob/db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9/tests/models/multimodal/generation/test_muse_vision_encoders.py#L235-L250)。静态图通过不能验收视频。随附的 [DFlash-2](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16/DFlash-2/config.json) 也是独立草稿模型，需另验投机接受、拒绝与缓存回退。

## 分词器的一致性

参考环境使用 [tokenizers 的 Python 0.23.3 绑定](https://github.com/huggingface/tokenizers/blob/v0.23.3/bindings/python/Cargo.toml)。该标签使用[工作区里的 Rust 核心](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/Cargo.toml)，版本标记为 0.23.2。服务锁定 crates.io 的 0.23.2 和 Oniguruma 后端。上游 Python 标签与这个 Rust 发布包[仍有源码差别](https://github.com/huggingface/tokenizers/compare/88a4498ad4ea1a9487b0a9b0ff881383fd5a06a3...v0.23.3)，涉及截断时的提前终止。加载发布词表时，服务检查没有自动截断和填充。`parity-aware-bpe` [只额外提供训练器](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/models/bpe/mod.rs)，推理不训练词表。

[模板对照](../checks/compare_render.py)用原厂 AutoProcessor 生成 token ID，和 Rust 主机逐一比较。加 `--extended` 时加入词表保留标记、极端重复串、组合字符、控制字符、跨语言混排和接近 1M 的输入。日期固定，图像占位符和工具角色完整展开。两个 Rust 版本 0.22.2 与 0.23.2 均在 60 个样本、1,316,557 个 token 上与参考完全一致。选择相同版本系列便于后续复查。此结果只覆盖这些输入。
