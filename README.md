# kotowari

双 RTX 4080 SUPER（每卡 32 GB）的 [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) 与 [Coder393-EfficientThink](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) 推理引擎。**Rust 主机 + CUDA 工作进程**。模型准备、图像预处理、对话模板、采样和 HTTP 服务均可在没有 Python 的机器上运行。

- 默认提供 `muse-glimmer-1.5-coder393` 和 `muse-glimmer-1.5-coder393-sp`。启用[主存差分](docs/weight-delta.md)后增加 `muse-glimmer-1.5` 和 `muse-glimmer-1.5-sp`。四个别名共用一套 GPU 权重空间、视觉塔、DFlash-2 和 KV 池。切换权重时清空不兼容的前缀。
- 总预算 **1,048,576 tokens**，含图像、提示和生成。39 层使用 2,048 滑窗，13 层全局注意力覆盖整个提示。
- 50 层 BF16 视觉塔按层从锁页主存传入已有工作区。支持 PNG、JPEG、WebP 内联截图、多图消息和按帧输入的视频。
- 兼容 OpenAI Chat Completions、Completions 和无状态 Responses 的常用请求。支持工具调用、流式输出、推理通道和 DFlash-2。HTTP 服务默认[复用多轮前缀](docs/service.md#客户端兼容与缓存)，连续追加时可直接沿用上一轮解码已提交的 KV。

**数值约束优先。** 主干保持原生 BF16 残差和舍入边界，SP 只在投影内部使用 FP32。两版转换必须逐 bit 还原目标发布版的完整 BF16 权重。推理验收以各自发布的 BF16 权重运行 Transformers 5.19.0 为参考。浮点规约顺序和硬件原生算术指令的内部舍入仍可能改变 logits 和生成结果。已有验证不构成对任意输入及 GPU 指令的逐位等价保证。见[验证方法与边界](docs/validation.md)。

## 准备与构建

Rust 主机需要 Rust 1.89 或更新版本（2024 版次）、C 编译器、pkg-config 和 libturbojpeg 3 开发包。克隆后可先用 `cargo test --locked` 在 CPU 上自检，无需权重、CUDA 或 Python。只下载词表和模板也能[核对分词和消息渲染](docs/validation.md#rust-主机自检)。

完整构建使用 Linux x86-64、两张支持双向 CUDA peer access 的 32 GB 卡、CUDA Toolkit 13.4、C++17 编译器、OpenSSL 开发库、GNU Make、Bash 和 Git。首次构建需要访问 Cargo 注册表和上游依赖。

将 [Coder393 BF16 发布目录](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16) 和自行选择的 [SP 方向文件](docs/service.md#配置-sp-方向) 放在本机。默认构建准备两个 Coder393 别名。带 `-sp` 后缀的别名使用这份方向。

```text
~/models/coder393/
├── BF16/
│   ├── SHA256SUMS
│   ├── config.json、configuration.json、processor_config.json、generation_config.json
│   ├── tokenizer.json、tokenizer_config.json、chat_template.jinja
│   ├── model.safetensors.index.json
│   ├── model-*.safetensors
│   └── DFlash-2/
│       ├── config.json
│       ├── LICENSE
│       └── model.safetensors
└── Muse-Glimmer-1.5-30B-refusal-direction.gguf
```

上面是默认路径。使用其他路径时，构建前将 `KOTOWARI_MODEL_DIR` 指向含 `config.json` 的 BF16 目录，将 `KOTOWARI_DIRECTION_FILE` 指向方向 GGUF。模型目录路径不能包含空白字符。可选的 `KOTOWARI_DIRECTION_SHA256` 用于核对方向文件的 SHA-256。

```bash
git clone https://github.com/csbxd/kotowari.git
cd kotowari
./build.sh
./target/release/kotowari verify
ldd build/kotowari | grep libcublas
```

检查两份 cuBLAS 库都来自 `build/blas/`。若显示其他位置，检查 `LD_LIBRARY_PATH` 中是否有优先加载的同名库，见[视觉验证](docs/native-vision.md)。

更换模型目录或方向文件后，更新环境变量并运行 `./scripts/prepare_model.sh`，再重新启动 CLI 或前台服务。使用 systemd 时，修改 `~/.config/kotowari/server.env` 后重启用户服务即可。每次启动前，systemd 都会先调用 `verify`，按发布者清单核验 23 个模型文件，再运行 `prepare` 生成索引和方向文件。

[CUDA 依赖](scripts/prepare_cuda.sh)固定 FlashAttention 与 CUTLASS 的版本。目标模型使用原生精度边界的注意力内核，草稿模型使用 FlashAttention。[数值库准备脚本](scripts/prepare_blas.sh)按摘要固定与参考环境一致的 NVIDIA cuBLAS 和 cuBLASLt 13.4.3.11。可设置 `KOTOWARI_CUBLAS_DIR` 指向已有的两份共享库，或让脚本用 curl 和 unzip 提取官方安装包。仓库不分发权重和第三方库文件。

## 可选的双权重切换

在 Coder393 基础上，按[离线生成与双向验证](docs/weight-delta.md)准备差分文件。配置 `KOTOWARI_DELTA_FILE` 和 `KOTOWARI_DELTA_SHA256` 后重启即可通过请求中的 `model` 选择官方版。主存常驻一份差分，切换按请求串行执行。默认模型仍为 `muse-glimmer-1.5-coder393`。官方系列默认 `top_k=64`，Coder393 系列保持 `top_k=20`。仓库不发布差分文件。

## 运行

从项目根目录启动。CLI 与服务各自占用一套双卡资源，同一时间只运行一种。

```bash
./run.sh --effort low --max-new 256 '用一句话解释二分查找。'
./run.sh --raw --spec off --max-new 128 'def binary_search(arr, target):'
./run.sh --alias muse-glimmer-1.5-coder393-sp --interactive
```

如需 HTTP 服务，先将凭据放到 `~/.config/kotowari/api.key`。可以使用下列命令新建一个未使用过的密钥文件，已有文件不会被覆盖。

```bash
mkdir -p "$HOME/.config/kotowari"
(umask 077; set -C; openssl rand -hex 32 > "$HOME/.config/kotowari/api.key")
./target/release/kotowari serve
```

服务在权重和视觉自检完成后监听 `127.0.0.1:8081`。另开终端运行 `curl -fsS http://127.0.0.1:8081/health`。客户端 Base URL 为 `http://127.0.0.1:8081/v1`。参数、工具回放与 systemd 用户服务见[服务指南](docs/service.md)。

## 开发与审阅

| 入口 | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | 硬件限制、正确性和优化优先级 |
| [src/](src/) | Rust 模型索引、图像、请求规范化、模板、缓存、HTTP 及命令行 |
| [cuda/](cuda/) | 可逆权重存储、双卡计算、投机验证、视觉塔和工作进程 |
| [formal/](formal/) | 源码级算术、位型、缓存可见性、采样与视觉排列证明 |
| [checks/](checks/) | 真实 Coder393 参考、原始轨迹、规约归因与客户端回归 |
| [协议研究](docs/protocol-research.md) · [缓存策略](docs/cache-research.md) | OpenCode、Codex 请求和上游推理框架的差异 |
| [验证指南](docs/validation.md) · [双卡结果](docs/measurements.md) · [参考来源](docs/native-provenance.md) | 如何复现测试、辨别差异和判断证据范围 |
