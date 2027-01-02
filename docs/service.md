# 服务指南

从仓库根目录运行 `./target/release/kotowari serve`。程序在两张卡上加载一份模型，完成工作进程自检后才开始监听。单槽按请求排队，客户端断开时，当前已提交的计算块会先结束。

## API

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 无鉴权的就绪检查 |
| GET | `/v1/models` · `/v1/models/{id}` | 列出别名或查询一个模型 |
| POST | `/v1/responses` | 全量历史重放、函数调用、内联图片和语义 SSE 事件 |
| POST | `/v1/chat/completions` | 消息历史、图片、工具和流式回复 |
| POST | `/v1/completions` | 纯文本或 token ID 续写 |
| GET | `/slots` · `/props` | 本服务的排队状态和上下文配置 |

除探活外，请求均需 `Authorization: Bearer <token>`。密钥文件只保存凭据本身。服务默认绑定本机回环地址，HTTP 不提供传输加密。

### 最小请求

下面的示例只使用 Python 标准库。将客户端凭据另存到本机配置目录下的 `client.key`，内容与服务端凭据一致。不要把凭据提交到 Git。

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

key = (Path.home() / ".config/kotowari/client.key").read_text().strip()
body = {
    "model": "muse-glimmer-1.5-coder393",
    "messages": [{"role": "user", "content": "用一句话解释二分查找。"}],
    "reasoning_effort": "low",
    "temperature": 0,
    "max_completion_tokens": 256,
}
req = Request(
    "http://127.0.0.1:8081/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
)
with urlopen(req, timeout=180) as response:
    reply = json.load(response)
print(reply["choices"][0]["message"]["content"])
```

### 请求与输出

- 聊天默认使用 `xhigh`，支持 `low`、`medium`、`high`、`xhigh`。生成预算包含思考和最终回答，`max_completion_tokens` 优先于 `max_tokens`。
- 将 `stream` 设为 `true` 可接收 SSE。Chat 从 `choices[].delta` 分别拼接 `reasoning_content`、`content` 和 `tool_calls`。Completions 从 `choices[].text` 续写。两个端点均可传入 `"stream_options": {"include_usage": true}`，在结束前的用量帧中读取 `usage.prompt_tokens_details.cached_tokens`。
- Responses 使用具名事件。直接从 `response.completed` 或 `response.incomplete` 事件的 `response.usage.input_tokens_details.cached_tokens` 读取命中量。此端点不接受 `stream_options.include_usage`。
- 图片解码在完整预填充前可能失败。含图或视频的流式请求会给快速错误留出 5 秒，可及时检测的无效图片会得到 HTTP 400。若预填充仍在进行，先建立 SSE 连接并保持心跳。发送响应头后发生的错误通过事件流返回，客户端应检查终止事件。
- Chat 支持函数工具、`tool_choice` 和工具结果回传。等到 `finish_reason` 为 `tool_calls`，按索引拼接完整参数并校验后，再由客户端执行工具。将助手返回的 `tool_calls` 和相应的 `role: "tool"` 消息一起放入下一轮历史。`length` 可能伴有截断的参数，切勿把这些片段当作完整调用执行或回放。
- 图片使用 `image_url` 内联数据，例如 `data:image/png;base64,...`。支持 PNG、JPEG、WebP 静态图。图片与视频合计最多 16 项，每张原图不超过 4,000 万像素，合并后每张最多 4,096 个图像 token。请求体上限 64 MiB。服务不下载外部 URL。
- 支持 `temperature`、`top_p`、`top_k`、`min_p`、`seed`、`presence_penalty`、`frequency_penalty` 和 `stop`。每个请求返回一个候选，`n` 只能为 1。
- `spec` 可选 `dflash` 或 `off`。草稿只提供候选，目标分布负责采样。HTTP 默认启用前缀缓存。设置 `cache_prompt: false` 会在开始预填充时废弃上一轮的活跃前缀和检查点，本次也不读写跨请求缓存。

## 客户端兼容与缓存

- Chat 的 `messages` 和 Responses 的 `input` 经过同一套校验、模板和分词。Responses 使用 `store: false` 并重放完整历史。可回传 `function_call` 与 `function_call_output`，通过 `call_id` 关联。流式调用请等到完整的 `response.output_item.done`，检查项目的完成状态，再决定是否执行工具。生成预算可能恰好耗尽在两个调用之间。此时顶层响应仍为 `incomplete`，已经结束的调用保留 `completed` 和完整参数，后续未结束的调用不可回放。
- 支持本地模型生成的推理文本，不解密其他提供商的历史。加密推理选择器返回空值。托管工具、服务器保存状态、`previous_response_id`、严格 JSON Schema 解码等未实现能力会返回明确错误。普通 JSON 格式指引会进入模板，客户端仍需验证模型输出。
- 函数参数按 JSON 保留类型和顺序。不要在两轮之间无故调整工具定义顺序，或给固定系统指令插入时间戳。服务不会通过重新排序提示来换取命中率。
- 连续追加时请完整回传上一轮助手消息，包括已有的 `reasoning_content`。当重新渲染的输入从头匹配到上轮解码已提交的末尾，服务直接沿用 GPU 上的目标和草稿 KV，只预填剩余部分。最后一个尚未前向的采样 token 和被拒绝的候选不计入命中。上一轮若有 1,000 个输入和 100 个正常采样的输出，下一轮完整匹配时可命中 1,099 个位置。
- 历史被缩短、重排或重新分词后，若未匹配到活跃末尾，服务回退到分块相容的检查点。找不到时从头预填。解码续算与把整段历史重新预填的计算分块可能不同，logits 和生成文本也可能不同。
- 可用 `prompt_cache_key` 和 `cache_salt` 隔离会话。复用要求命名空间、模型变体和 SP 强度一致，仍会比较 token、媒体内容和布局。每次请求独立初始化采样器。静态图重新编码后，若有效检查点覆盖整张图，服务还会按送入视觉塔的完整 BF16 补丁摘要核对。只要图像布局或实际补丁变化，就不能跨过变化位置恢复。
- 单个插槽按序工作，最多接纳八个在途请求。超出上限返回 429 与重试提示。取消只会在安全的工作进程通信边界生效。工作进程退出时将丢弃整槽缓存后重新加载。
- 原厂模板使用工具名称，调用 ID 用于关联返回结果。其他角色的可选 `name` 不会成为提示文本。同一批并行调用中，同名函数的完整结果若按完成顺序返回，会按调用 ID 恢复同名结果之间的顺序。不同名称的位置不变。不明确的同名结果会被拒绝。Responses 还会拒绝回放明确标为未完成的函数调用或工具输出。没有提供当前工具时，历史中的工具不能授权新调用。
- Responses 的 `prompt_cache_options.mode` 可设为 `implicit`。这启用本地自动缓存，不承诺保留时长，不能同时设置 `cache_prompt: false`。图像上下文压缩可传 `auto` 或 `disabled`，实际保持不压缩。低分辨率图片模式、外部 URL 和不支持的输入类型会收到明确错误。

## 视频帧

这是 Chat 消息内容中的本地扩展。每段视频传入 1 到 600 张等尺寸的内联图片，按原始播放顺序排列。用 `fps` 指明源帧率。省略时原生处理器按 24 fps 解释。以下结构中的省略号须替换为完整 Base64 数据。

```json
{
  "role": "user",
  "content": [
    {"type": "video", "video": ["data:image/png;base64,...", "data:image/png;base64,..."], "fps": 2},
    {"type": "text", "text": "两帧之间发生了什么变化？"}
  ]
}
```

按发布版处理器的 2 fps 目标采样，每两个选中帧合成一组。每组最多 256 个视觉位置，还会使用时间戳和分隔符。单段采样后总像素不超过 1,244,160,000。服务按组解码，使用与静态图相同的视觉塔，批内矩阵形状分别计算。视频容器、音频和远程下载未接入。这里采用 [Transformers 5.19.0 的视频前向](native-provenance.md)，没有另加其他引擎的空间池化。

## 运行参数

| 参数 | 环境变量 | 默认值 |
|---|---|---|
| `--model` | `KOTOWARI_MODEL_DIR` | `~/models/coder393/BF16` |
| `--binary` | `KOTOWARI_WORKER` | `build/kotowari` |
| `--host` | `KOTOWARI_HOST` | `127.0.0.1` |
| `--port` | `KOTOWARI_PORT` | `8081` |
| `--api-key-file` | `KOTOWARI_API_KEY_FILE` | `~/.config/kotowari/api.key` |
| `--chunk` | `KOTOWARI_CHUNK` | `8192`，也可用 `4096` 或 `6144` |
| `--scale` | `KOTOWARI_SP_SCALE` | `1.0`，取值范围 0 到 2 |
| `--spec` | 无 | `dflash` |
| `--width` | 无 | `8`，取值范围 2 到 16 |

## 选择主权重

`KOTOWARI_MODEL_DIR` 始终指向已核验的 Coder393 BF16 目录。在启动前配置差分文件的绝对路径 `KOTOWARI_DELTA_FILE` 和对应的 64 位十六进制摘要 `KOTOWARI_DELTA_SHA256`。两项均省略时只提供两个 Coder393 别名。只提供一项、摘要不匹配或工作进程不支持差分时启动失败。见[双版本准备与验证](weight-delta.md)。

请求的 `model` 字段和 CLI 的 `--alias` 都使用下表中的完整名称。服务不再接受旧短名。

| API 或 CLI 别名 | 权重 | SP |
|---|---|---|
| `muse-glimmer-1.5-coder393`（默认） | Coder393 | 关闭 |
| `muse-glimmer-1.5-coder393-sp` | Coder393 | 开启 |
| `muse-glimmer-1.5` | 官方 | 关闭 |
| `muse-glimmer-1.5-sp` | 官方 | 开启 |

升级时同步更新客户端的模型 ID 和默认模型。例如，若 OpenCode 的提供商 ID 为 `kotowari`，则将模型配置的键和 `modelID` 都设为表中的对应名称，默认模型写作 `kotowari/muse-glimmer-1.5-coder393`。

省略 `top_k` 时，官方版及其 SP 变体使用 64，Coder393 及其 SP 变体使用 20。显式提供的值优先，0 表示不按候选数量截断。温度为 0 时采用贪心解码。

四个别名按单槽顺序执行。同一权重下开关 SP 不转换权重。不同主权重间的切换先等待已提交的工作结束，再原地转换两个分片。切换后旧前缀失效，长对话需要重新预填充。可以按主权重集中处理同类请求以减少切换。

## 配置 SP 方向

普通别名跳过投影。两个 SP 别名使用同一套方向，在第 1 至 51 层的 FFN 残差相加后、草稿特征取样前执行投影，最后一层在最终归一化前投影。第 0 层跳过投影。投影在 FP32 中计算，结果写回 BF16。

`prepare` 每次读取一个方向文件，逐行归一化后写入 `direction.bin`。CUDA 工作进程只在启动时加载该文件。更换方向无需重新编译。

| `prepare` 参数 | 环境变量 | 默认行为 |
|---|---|---|
| `--direction` | `KOTOWARI_DIRECTION_FILE` | 读取 BF16 目录上一级的 `Muse-Glimmer-1.5-30B-refusal-direction.gguf` |
| `--direction-sha256` | `KOTOWARI_DIRECTION_SHA256` | 校验文件结构和向量并记录实际摘要。指定摘要后还要求来源文件与之匹配 |

输入须为小端 GGUF v3 控制向量文件。整模和 LoRA 不能直接使用。元数据支持标量和字符串，不支持数组。必需字段为 `general.architecture=controlvector`、`controlvector.model_hint=muse-glimmer` 和 `controlvector.layer_count=51`。张量名为 `direction.1` 到 `direction.51`，每个张量为一维 F32 向量，含 6656 个有限值，范数须大于零。

直接使用 CLI 或前台服务时，先运行 `./target/release/kotowari prepare --direction /path/to/direction.gguf`，再启动 `run` 或 `serve`。使用 systemd 时，在 `~/.config/kotowari/server.env` 中设置方向文件的绝对路径，然后运行 `systemctl --user restart kotowari.service` 自动重新准备。若设置过预期摘要，换文件时一并更新。

## systemd 用户服务

只检查单元文件时，运行 `systemd-analyze --user --generators=no --man=no verify ./deploy/kotowari.service`。此命令不安装或启动服务，也不检查权重或双卡可用性。

先完成[构建和凭据配置](../README.md)，退出占用两张 GPU 的离线进程或前台服务。若使用自定义路径，参照 [server.env.example](../deploy/server.env.example) 创建 `~/.config/kotowari/server.env`。服务进程不会自动继承当前终端导出的路径。

```bash
./deploy/install.sh
systemctl --user status kotowari.service
journalctl --user -u kotowari.service -f
```

安装程序将当前仓库绝对路径写入用户单元，启用并重启服务。移动仓库后需要重新安装。每次启动先读取并验证 23 个 Coder393 发布文件，防止名称和结构相同的其他权重被误用。服务进程组限制为 32 GiB，禁用交换空间。单元使用 `Type=exec`，状态变为 `active` 时模型可能仍在加载。就绪以 `/health` 返回 HTTP 200 为准。修改配置后使用 `systemctl --user restart kotowari.service`，停止服务使用 `systemctl --user stop kotowari.service`。
