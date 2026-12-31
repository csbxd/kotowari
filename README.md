# kotowari

双卡 CUDA 推理引擎，专用于 [Muse-Glimmer-1.5-30B-Coder393-EfficientThink](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink)。目标机器为两张各 32 GB 的 RTX 4080 SUPER，使用单进程张量并行和单槽请求队列。

- `coder393` 和 `coder393-sp` 共用一套 BF16 权重与 KV 存储，按变体和投影强度隔离前缀。
- 总上下文上限为 **1,048,576 tokens**，包含图片、提示词和生成预算。39 层滑窗注意力保留 2,048 个位置，13 层全局注意力覆盖完整上下文。
- 50 层视觉塔从锁页主存逐层换入，复用已有工作区。接口接受内联 PNG、JPEG 和 WebP 静态图。
- 通过 OpenAI 兼容接口提供流式输出、思考内容、工具调用、DFlash-2 和多轮前缀复用。

> **精度状态**　权重压缩按位可逆。当前实现还没有通过原生 BF16 数值等价验收。两种变体都使用 FP32 残差，入口归一化和注意力舍入位置也有待对齐。完整视觉能力与 32 GiB 系统内存目标仍需验收。详见[精度与验证](docs/validation.md)。

## 构建

使用 Linux x86-64、支持双向 CUDA peer access 的两张 GPU、CUDA Toolkit、兼容的 C++17 编译器、Git、GNU Make 和 Python。已核对的构建环境为 CUDA 13.4、GCC 16 和 Python 3.14。

准备原始 BF16 权重、匹配的 DFlash-2 草稿模型和[独立方向向量](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction)。当前加载器在启动时准备两个别名，因此普通版也需要方向文件。仓库只包含代码，不包含权重。

```text
~/models/coder393/
├── BF16/
│   ├── config.json
│   ├── processor_config.json
│   ├── tokenizer.json
│   ├── chat_template.jinja
│   ├── model.safetensors.index.json
│   ├── model-*.safetensors
│   └── DFlash-2/
│       ├── config.json
│       └── model.safetensors
└── Muse-Glimmer-1.5-30B-refusal-direction.gguf
```

```bash
git clone https://github.com/csbxd/kotowari.git
cd kotowari
./build.sh
```

使用其他目录时，构建和运行都要设置 `KOTOWARI_MODEL_DIR` 与 `KOTOWARI_DIRECTION_FILE`。前者指向含 `config.json` 的 BF16 目录，路径不能包含空白字符。更换文件位置后重新运行 `./scripts/prepare_model.sh`。

构建脚本创建 Python 虚拟环境、校验模型索引并编译 `build/kotowari`。FlashAttention 与 CUTLASS 的提交固定在 [prepare_cuda.sh](scripts/prepare_cuda.sh)。修改后的注意力头文件只写入本机的 `build/` 目录。

## 运行

离线 CLI 和服务各占用一整套双卡资源，同一时间只启动一种。

### 离线文本

```bash
./run.sh --effort low --max-new 256 '用一句话解释二分查找。'
./run.sh --raw --spec off --max-new 128 'def binary_search(arr, target):'
./run.sh --interactive
```

交互模式常驻权重，每行独立推理。多轮对话请通过 HTTP 传入完整消息历史。

### OpenAI 兼容服务

首次启动时在配置目录创建本机凭据。下面的命令不会打印密钥或覆盖已有文件。

```bash
mkdir -p "$HOME/.config/kotowari"
(umask 077; python3 - <<'PY'
from pathlib import Path
import secrets

path = Path.home() / ".config/kotowari/api.key"
with path.open("x") as f:
    f.write(secrets.token_hex(32) + "\n")
PY
)
.venv/bin/python -m kotowari.server
```

默认监听 `127.0.0.1:8081`。加载和启动自检完成后，在另一个终端检查服务。

```bash
curl -fsS http://127.0.0.1:8081/health
```

将客户端的 Base URL 设置为 `http://127.0.0.1:8081/v1`，选择 `coder393` 或 `coder393-sp` 并配置对应的 Bearer 凭据。请求示例和常驻运行方法见[服务指南](docs/service.md)。

## 阅读源码

| 路径 | 主要内容 |
|---|---|
| [cuda/](cuda/) | BF16 编解码、双卡执行、注意力、草稿验证、视觉塔与工作进程 |
| [kotowari/](kotowari/) | CLI、图像预处理、聊天模板、缓存计划与 HTTP 服务 |
| [tools/](tools/) | 原始张量、偏移量、视觉配置与方向文件校验 |
| [checks/](checks/) | CPU 单元测试、参考前向和服务集成检查 |
| [scripts/](scripts/) | 构建、离线验证与长上下文基准 |
| [deploy/](deploy/) | systemd 用户服务和配置示例 |

[AGENTS.md](AGENTS.md) 记录项目目标和优先级。首批提交按当前实现的依赖关系重建，供逐步审阅。
