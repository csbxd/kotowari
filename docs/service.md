# 服务指南

从仓库根目录运行 `.venv/bin/python -m kotowari.server`。程序在两张卡上加载一份模型，完成工作进程自检后才开始监听。单槽按请求排队，客户端断开时，当前已提交的计算块会先结束。

## API

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 无鉴权的就绪检查 |
| GET | `/v1/models` | 列出普通版与 SP 版 |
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
    "model": "coder393",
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
- 将 `stream` 设为 `true` 可接收 SSE。按 `delta.reasoning_content`、`delta.content` 和 `delta.tool_calls` 分别拼接。传入 `"stream_options": {"include_usage": true}` 可在结束前获取用量。
- 支持函数工具、`tool_choice` 和工具结果回传。由客户端执行工具，将助手返回的 `tool_calls` 和相应的 `role: "tool"` 消息一起放入下一轮历史。
- 图片使用 `image_url` 内联数据，例如 `data:image/png;base64,...`。支持 PNG、JPEG、WebP 静态图。最多 16 张，每张原图不超过 4,000 万像素，合并后每张最多 4,096 个图像 token。请求体上限 64 MiB。服务不下载外部 URL。
- 支持 `temperature`、`top_p`、`top_k`、`min_p`、`seed`、`presence_penalty`、`frequency_penalty` 和 `stop`。每个请求返回一个候选，`n` 只能为 1。
- `spec` 可选 `dflash` 或 `off`。草稿只提供候选，目标分布负责采样。`cache_prompt: false` 禁用该次前缀复用。命中量见 `usage.prompt_tokens_details.cached_tokens`。兼容边界由变体、投影强度、图像、token 序列和预填充分块共同决定。

## 运行参数

| 参数 | 环境变量 | 默认值 |
|---|---|---|
| `--host` | `KOTOWARI_HOST` | `127.0.0.1` |
| `--port` | `KOTOWARI_PORT` | `8081` |
| `--api-key-file` | `KOTOWARI_API_KEY_FILE` | `~/.config/kotowari/api.key` |
| `--chunk` | `KOTOWARI_CHUNK` | `8192`，也可用 `4096` 或 `6144` |
| `--scale` | `KOTOWARI_SP_SCALE` | `1.0`，取值范围 0 到 2 |
| `--spec` | 无 | `dflash` |
| `--width` | 无 | `8`，取值范围 2 到 16 |

两种别名共用一份主模型。SP 的 51 条方向从第 1 层起应用，在 FFN 残差相加后、草稿特征取样前投影，最后一层在最终归一化前投影。第 0 层和普通版跳过投影。开启 SP 会有意改变普通版的输出分布。

## systemd 用户服务

先完成[构建和凭据配置](../README.md)，退出占用两张 GPU 的离线进程或前台服务。若使用自定义路径，参照 [server.env.example](../deploy/server.env.example) 创建 `~/.config/kotowari/server.env`。服务进程不会自动继承当前终端导出的路径。

```bash
./deploy/install.sh
systemctl --user status kotowari.service
journalctl --user -u kotowari.service -f
```

安装程序将当前仓库绝对路径写入用户单元，启用并重启服务。移动仓库后需要重新安装。启动要等模型加载完毕，以 `/health` 返回 HTTP 200 为准。修改配置后使用 `systemctl --user restart kotowari.service`，停止服务使用 `systemctl --user stop kotowari.service`。
