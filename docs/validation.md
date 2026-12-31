# 精度与验证

## 当前结论

目标是复现官方 BF16 计算图，只允许浮点规约顺序导致的差异。当前版本仍有已知偏差。以下三种检查的结论需要分开使用。

| 检查 | 能说明什么 | 不能据此断言什么 |
|---|---|---|
| [权重往返](../cuda/codec.cuh) | 加载时解码得到的 BF16 位型与原始分片是否相同 | 每个前向算子都实现正确 |
| [同一执行器的对照](../scripts/verify.sh) | 开关权重打包能否在固定输入下逐位复现 logits | 两个路径共有的错误不存在 |
| [独立稠密前向](../checks/reference.py) | 未分片实现与双卡执行器在固定输入上的偏差 | 所有差异都由浮点规约引起 |

### 待对齐的计算

1. **入口归一化。** [Muse 参考实现](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) 先对 embedding 做无增益 RMSNorm，第 0 层再做一次带增益 RMSNorm。当前 [norm 内核](../cuda/ops.cuh) 直接使用首次归一化的结果乘增益。由于 epsilon 非零，第二次归一化可能改变结果。视觉特征进入文本主干处也需逐项核对。
2. **残差精度。** 原生 BF16 路径在层间保留 BF16。当前普通版和 SP 版都保留 FP32 残差。关闭 SP 会跳过方向投影，但不会切换残差精度。稠密参考也沿用了 FP32 残差，必须另做原生路径对照。
3. **注意力舍入。** [固定版本的 FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/csrc/flash_attn/src/flash_fwd_kernel.h#L352-L445) 在最终归一化前转换权重。稠密参考将已归一化的概率转换成 BF16，转换时点需要单独验证。
4. **能力覆盖。** 当前服务只接收静态图片。原生视频输入和 32 GiB 主存限制下的满窗运行尚未验收。

对每个差异，应固定输入并定位第一个分歧张量，核查掩码、位置、增益、数据类型和舍入位置。只有在相同操作数上能由改变规约顺序解释的差异，才符合 [AGENTS.md](../AGENTS.md) 的数值要求。余弦相似度、NLL 和首选 token 命中率用于定位回归。

## 在无 GPU 环境检查接口

以下命令只需要服务端 Python 依赖，不需要模型文件。测试使用临时凭据和模拟的工作进程。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest checks.test_slot checks.test_service -v
```

完整协议测试还需要模型目录下的分词器、Jinja 模板和系统字体 DejaVu Sans Mono Bold。先生成合成图片，再从仓库根目录运行测试。

```bash
.venv/bin/python -m checks.fixtures
.venv/bin/python -m unittest discover -s checks -t . -v
```

## 独占双卡的离线验证

先停止常驻服务。以下脚本会使用两张 GPU，重写本机 `tests/`、`validation/` 下的测试文件。只在需要重跑时执行。完整基准需要 `nvidia-smi` 和读取本机内核事件的权限，输出目录必须尚不存在。

```bash
./scripts/reproduce.sh validation/full
```

脚本创建独立的 `refenv`，依次检查分组注意力、权重打包和稠密参考，再执行 100K 及 1M 预填充、检索和推理对照。满窗分支先填满 1,048,576 个位置，再恢复末块前的状态，重算末块前缀，为 128 个生成位置留出空间。

在上述步骤完成后，可继续检查 SP、多轮复用、固定随机流采样与视觉塔。

```bash
.venv/bin/python -m checks.fixtures
SP=1 refenv/bin/python -m checks.reference
refenv/bin/python -m checks.vision_reference cuda:0
IMAGE=1 refenv/bin/python -m checks.reference
./scripts/validate_gpu.sh
IMAGE=1 TEACHER=1 refenv/bin/python -m checks.reference cpu
.venv/bin/python -m checks.check_answer > validation/answer.json
.venv/bin/python -m checks.archived_sp > validation/sp_changes.json
```

[独立 CPU 对照](../checks/probe.py)读取已生成的短样本和实际权重，隔离入口归一化、softmax 舍入以及 SP 投影前转换的影响。可用 `refenv/bin/python -m checks.probe` 运行。[残差对照脚本](../checks/residual_ab.py)需要另行准备含 Transformers 5.19.0、PyTorch、NumPy 和 safetensors 的环境。它逐层读取文本权重，比较开启或关闭 SP 时的两种残差存储精度，尚未完成全量验收。

## 在线验证

离线进程结束后再启动服务。以下测试在同一台 GPU 主机上运行，使用前面生成的图片和 100K 提示。执行期间请避免其他请求干扰前缀和显存断言。

```bash
mkdir -p validation
.venv/bin/python -m checks.validate_api > validation/api.jsonl
.venv/bin/python -m checks.validate_live > validation/live.jsonl
```

默认地址为 `http://127.0.0.1:8081`，可用 `KOTOWARI_TEST_URL` 指向可信服务根地址。默认客户端凭据文件为 `~/.config/kotowari/client.key`，可通过 `KOTOWARI_CLIENT_KEY_FILE` 指定其他文件。

如果使用 OpenCode，可设置 `KOTOWARI_PROVIDER` 为已配置的提供商名称，再执行 `.venv/bin/python -m checks.validate_opencode > validation/opencode.jsonl`。完成离线和在线验证后，运行 `.venv/bin/python -m checks.audit` 核查本机记录。脚本中的数值容差只用于回归检查。
