# 长提示的全位置词表对照

[完整前向采集](native_text.md)在长输入上保留每个位置的层内结果，默认只把末四行送到输出头。靠这几行无法判断其他位置是否也有位差，特别是最高分并列或排名发生变化时。[全位置检查](../checks/dense_head.py)复用已采集的第 51 层输出，对每一行的全部 202,048 个词表项做补充验证。

## 运行

先按[验证指南](validation.md)准备参考环境和模型，使用 `scripts/verify_native.sh` 生成单个案例目录。保留原始文件，包括 `native/<样本名>/`、`merged/`、`ranks/0/`、`model.json`、`coverage.json` 和同输入重放报告。请在仓库根目录、两张卡空闲且 `KOTOWARI_MODEL_DIR` 指向同一份 Coder393 BF16 发布目录时运行。

```bash
refenv/bin/python -m checks.dense_head validation/aligned > validation/aligned-head.json
```

接受 129 至 4,096 个输入位置，原采集的词表尾部长度可以为 1 至 128。案例可以包含 SP、图片或视频。脚本先运行[原生审核](../checks/audit.py)，因此会重新读取完整原生和合并张量、两卡线性层输入与 FP32 累加器。磁盘读取量可能明显超过实际参与输出头计算的数据量。原审核失败、清单不符或目录不完整都会中止。

检查使用已固定的 Transformers、PyTorch 和 cuBLAS 版本。运行器核对 `build/blas/` 与 `nvidia-cublas` wheel 中的两个共享库文件，必要时以该 wheel 的目录优先重新启动本次 Python 进程。它只在 `build/` 下的私有临时目录内编译[双卡适配器](../checks/dense_head.cu)和[独立线性控制](../checks/check_linear.cu)。这些库只供离线验证使用。

## 验证边界

1. 绑定发布清单、配置、模型索引、实际使用的两个参数所在分片，以及 `model.idx` 对应的张量名、字节范围和形状。复核两个 rank 最后一层输出、副本一致性和合并结果。SP 干预、视觉输入和此前 52 层由原采集与审核覆盖。
2. 将原生最后一层的输出送入官方最终 RMSNorm，随后在原模型边界接入归一化结果，执行原生条件生成前向中的词表投影和 softcap。整段运行一次，再按双卡使用的分块单独运行。分块选择保留原采集尾部的精确行数，前部每批不超过 128 行。
3. 将两卡最后一层的实际输出送入生产 `Rank::last`。每卡从原始 BF16 权重加载四段输出矩阵。每批比较最终归一化、两卡累加器和 softcap。尾部还必须逐位复现原始记录里的两侧归一化、投影和最终分数，包括原始 FP32 累加器。
4. 固定引擎操作数，用[相同的规约树](../checks/native_text_tree.py)重算最终 RMSNorm。词表头按[线性层验证规则](linear-witness.md)执行整矩阵 BF16 和独立 FP32 控制，再按真实矩阵分片核对全部 FP32 累加器。每个存在位差的投影分量都核对其全部乘积。将投影的 BF16 结果送入原生 softcap 后必须逐位复现最终分数。核验包含正负零。

## 阅读结果

退出码 0 和 `passed=true` 表示审核、原采集尾部复现和同操作数对照全部完成，未解释项为零。实际独立前向可能仍有大量位差。出现异常时不得把残缺的输出当成通过证据。

| 字段 | 含义 |
|---|---|
| `positions`、`logits` | 输入行数和对应的全部词表项数 |
| `anchor_rows`、`additional_positions` | 原有尾行数与本次新增的行数，两者之和为输入长度 |
| `counts.logit_bits` | 整段原生输出与双卡分块输出中位型不同的元素数 |
| `counts.regrouping_alone` | 同一份原生归一化结果只改投影分块时，原生两次输出中位型不同的元素数 |
| `counts.same_operand_head_bits` | 固定引擎归一化结果，原生整矩阵和双卡投影中位型不同的分量数 |
| `equal_operand_replay` | 同输入重放检查的元素数、乘积数及未解释项 |
| `rows` | 按零基位置逐行记录位差、最大绝对差、首选是否改变和两端最高分并列数 |
| `hashes` | 全部行按逻辑顺序拼接后的摘要 |

诊断 NLL 以输入中的下一 token 为标签，包含媒体占位符和控制符，末行没有标签。它不代表模型能力评分。首选变化和 NLL 都不充当通过阈值。这里重放的是已采集状态之后的计算，未重新生成或自由续写整段文字。

无需权重和 GPU 的 CPU 自检可单独运行。

```bash
CUDA_VISIBLE_DEVICES='' refenv/bin/python -m unittest checks.test_dense_head -v
```
