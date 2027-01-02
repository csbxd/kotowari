# OpenAI 协议与编程客户端互操作

编码代理最容易在第二轮暴露兼容问题。首轮能生成函数名，下一轮还必须把工具结果、图片和推理历史按原顺序交还模型。验收时应同时核对客户端收到的事件、模板分词结果和实际复用的 KV 长度。

本文以 `1eab32d` 的 Python 服务为对照，记录 2026-12-31 查阅的上游源码和建议验收条件。GitHub 源码链接固定到所读提交。设备实测结果另行记录。对外可用范围以[服务指南](service.md)为准，数值基准见[验证说明](validation.md)。

基线已有 Chat 与 Completions 的用量尾帧。需要优先核对的差异集中在三处。`kotowari/server.py:298` 没有 Responses 路由，`server.py:68–103` 两种端点共用同一种概率结构，`kotowari/protocol.py:306–350` 在工具头出现时就创建调用，截断时可能把未完成的参数补成空对象。可以用 `git show 1eab32d:kotowari/protocol.py` 回看原实现。

## 三个端点怎样共用一条推理路径

| 端点 | 输入与预算 | 输出与客户端依赖 |
|---|---|---|
| [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) | `messages` 保留 system、developer、user、assistant、tool 的顺序。`max_completion_tokens` 覆盖可见回复与推理。旧客户端会发 `max_tokens`。 | JSON 读 `choices[i].message`，流读 `choices[i].delta`。工具调用允许 `content:null`。`reasoning_content` 是开源兼容扩展。 |
| [Completions](https://developers.openai.com/api/reference/resources/completions/methods/create/) | `prompt` 可为字符串、整数 ID 序列或它们各自的批次。用 `max_tokens`。本地单候选路径需区分单条 ID 序列与多条请求。 | `object` 为 `text_completion`，增量也从 `choices[i].text` 取。直接续写，无聊天模板，无收件人解析。 |
| [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create.md) | `input` 为字符串或有序项目数组，另有 `instructions`、`reasoning.effort`、`text.format`、`max_output_tokens`。 | `output` 可依次包含推理、进度消息、一个或多个工具调用及最终消息。按类型读取，不能假定首项就是答案。 |

**无状态回放。** 本地按 `store:false` 处理，下一次发送先前输入、按序完成的输出项目和新工具结果。应再次提供本轮需要的指令和工具定义。服务器未保存可寻址的响应时，拒绝 `previous_response_id`、`conversation` 和 `store:true`。KV 命中不会补齐客户端省略的历史。[官方迁移指南](https://developers.openai.com/api/docs/guides/migrate-to-responses)区分了消息、项目和服务端会话。

**工具形状。** Chat 将名称、参数表和 `strict` 放在 `tools[].function` 中，指定工具用 `tool_choice.function.name`。Responses 将这些字段放在工具对象本身，指定工具用 `tool_choice.name`。两者的 `arguments` 都是序列化的 JSON 字符串。解析后交给模型模板，回包时只序列化一次。Chat 的 `tool_call_id` 对应 `tool_calls[].id`。Responses 的 `function_call_output.call_id` 对应 `function_call.call_id`，另一个 `id` 只标识输出项目。[函数调用规范](https://developers.openai.com/api/docs/guides/function-calling/)与[工具输出类型](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/src/openai/types/responses/response_input_item_param.py#L186-L218)给出了回放结构。

**约束能力。** `auto` 允许直接回答，`none` 禁用本轮调用，`required` 要求至少一次，指定名称只能调用该工具。`parallel_tool_calls:false` 将调用次数限制为零或一。`strict:true` 要求按模式约束输出。仅把模式交给模板或固定收件人都无法保证参数符合模式。无约束解码时应拒绝严格模式，并说明非严格模式依赖模型遵从提示。[官方默认值](https://developers.openai.com/api/docs/guides/function-calling/#strict-mode)也有差异。Chat 默认非严格，Responses 在未指定时会尝试将模式规范化为严格模式，无法兼容时回退。跨端点测试应显式设置 `strict:false`。

## 真实客户端会发什么

| 来源 | 可复核的行为 | 对本地适配的要求 |
|---|---|---|
| [OpenCode 的 Chat 请求](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/protocols/openai-chat.ts#L970-L1016)与[历史转换](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/protocols/openai-chat.ts#L603-L661) | 有历史调用而本轮无可用工具时会发 `tools:[]`。只调用工具时，助手正文可能是 `null` 或空串。工具结果的附件可上移到[后续用户消息](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/protocols/openai-chat.ts#L735-L751)。 | 历史调用按历史 ID 绑定。本轮的工具白名单只控制新生成。保留附件位置，避免把工具回复和图片拼成一个字符串。 |
| [OpenCode 的 Chat 增量与计数](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/protocols/openai-chat.ts#L1070-L1135) | 默认依次寻找 `reasoning_content`、`reasoning`、`reasoning_text`，并从明细中提取已缓存输入和推理输出。 | 接收别名，发出一个约定字段，避免重复显示。工具参数按稳定的调用索引拼接。 |
| [OpenCode 的无状态选项](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/providers/open-responses-options.ts#L7-L10)与[推理回放](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/protocols/open-responses.ts#L543-L557) | 默认请求 `reasoning.encrypted_content`，保存的推理文字可能只在 `summary[].text` 中回放。 | 本地无加密状态时不构造假密文。若回放同时带原文和摘要，按明确优先级取一次。只有密文且无法解释时返回错误。 |
| [Codex 构建请求](https://github.com/openai/codex/blob/cfbdbdcc4a6308425c91e70d30fca332f1bdd530/codex-rs/core/src/client.rs#L1448-L1573)与[工具声明](https://github.com/openai/codex/blob/cfbdbdcc4a6308425c91e70d30fca332f1bdd530/codex-rs/tools/src/responses_api.rs#L16-L81) | 常规 HTTP 使用 `stream:true`、`store:false`、`tool_choice:"auto"`、`parallel_tool_calls` 和 `include:["reasoning.encrypted_content"]`。声明可含命名空间、函数和自定义工具。Lite 还会把工具放入输入项目。 | 兼容常规函数调用时保留命名空间映射。对自由文本工具、托管工具、Lite 或其他未实现语义明确报错，不能据常规请求成功宣称完整 Codex 兼容。 |

[Codex 的流解析器](https://github.com/openai/codex/blob/cfbdbdcc4a6308425c91e70d30fca332f1bdd530/codex-rs/codex-api/src/sse/responses.rs#L454-L669)跳过 `response.function_call_arguments.delta` 和 `.done`，从 `response.output_item.done.item` 恢复完整函数调用。[OpenCode](https://github.com/anomalyco/opencode/blob/c1a65afcf8b230b8013fe7dc45f2bc211830d8de/packages/ai/src/protocols/open-responses.ts#L1328-L1357)还会使用参数完成事件的 `arguments`。两处都要有完整、相同的字符串。只在最终 `response.output` 放调用会导致部分客户端永远不执行工具。

## 从模板到视觉、工具与 KV

1. **先锁定原生输入。** 用同一份 BF16 检查点附带的模板、分词器和处理器比较归一化结果。固定模板时间后，对照消息顺序、特殊 token、转义、参数顺序和分词 ID。`reasoning_effort` 的 `low / medium / high / xhigh` 分别应渲染为强度 `8 / 32 / 256 / 512`。不能为提高命中率重排工具、删掉历史或缩短推理。
2. **在原位置展开图片。** Chat 用 `image_url:{url,detail}`，Responses 用 `type:"input_image"` 配合同级的 `image_url` 字符串和 `detail`。官方接受 `auto / low / high / original`，实际分辨率取决于模型。[图片指南](https://developers.openai.com/api/docs/guides/images-vision/)描述了 OpenAI 的策略。[SGLang 的转换](https://github.com/sgl-project/sglang/blob/186f509a4b3765d8b5bf25ccabbd7da8c9ca5862/python/sglang/srt/entrypoints/openai/serving_responses.py#L2387-L2473)与[llama.cpp 的工具回放](https://github.com/ggml-org/llama.cpp/blob/e805ea6e42950253a1e01e3eb66f7fb147d5648b/tools/server/server-chat.cpp#L219-L259)都处理工具结果内的图片。不能仅提取文本，也不能把整张图的 Base64 送入分词器。
3. **按 Muse 网格计数与定位。** [Transformers 5.19.0 的图像处理器](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/image_processing_muse_glimmer.py#L55-L107)默认按 14 像素切块、2×2 合并，静态图片在[时间维重复](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/image_processing_muse_glimmer.py#L140-L165)。[占位展开](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/muse_glimmer/processing_muse_glimmer.py#L53-L100)按 `T × H × W / 4` 个图像 token 加首尾标记，`H,W` 为合并前网格。504×168 像素代码截图得到 `[1,12,36]`，共 108 个图像位置，加标记占 110 个序列位置。原生自适应网格并无等价的 OpenAI `low` 模式。静态图通过也无法证明带时间戳和分组分隔符的视频路径正确。
4. **检查完整执行前缀。** [vLLM](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/v1/core/kv_cache_utils.py#L603-L619)把媒体身份和相对位置纳入块身份，并加入[适配器、盐与前驱信息](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/v1/core/kv_cache_utils.py#L801-L875)。[SGLang](https://github.com/sgl-project/sglang/blob/186f509a4b3765d8b5bf25ccabbd7da8c9ca5862/python/sglang/srt/mem_cache/radix_cache.py#L235-L326)按命名空间和盐分支，并把可复用长度对齐到页。kotowari 还要检查变体、实际 SP 强度、预填充分块、有效窗口和草稿状态。先展开媒体，再检查 `输入长度 + 生成预算 ≤ 1,048,576`。同样的 `prompt_cache_key` 无法证明输入相同。[缓存设计](cache-research.md)说明了何处可以恢复。
5. **先处理收件人，再解释 ATEM。** [Glimmer 专用设置](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/tool_parsers/muse_glimmer_tool_parser.py#L9-L13)把 `self` 分到推理，`user`、`commentary` 和无收件人正文交给可见内容。仅在工具频道识别工具。Chat 可见内容按顺序合并，Responses 用 `phase` 保留进度和最终答复的区别。不同 Muse 模型的默认路由有差异，不能直接套用 Spark。
6. **流与非流共用解析状态。** [vLLM 的边界处理](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/reasoning/muse_reasoning_parser.py#L51-L84)记录了模型未发 `<|eom|>` 就切入下个 `to=…<|message|>` 的情况。可参考[其状态机](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/parser/muse.py#L166-L215)暂存有可能成为新头的最短必要尾串。确认失败就原样输出，避免一边向客户端发送文字一边回撤。只解析当前生成段，不能把模板内的工具样例重新执行。

**三种工具解析行为值得分别验证。**

- [SGLang 的 Glimmer 检测器](https://github.com/sgl-project/sglang/blob/186f509a4b3765d8b5bf25ccabbd7da8c9ca5862/python/sglang/srt/function_call/muse_glimmer_detector.py#L213-L257)按闭合的 `atem:invoke` 提取调用，一个工具频道可包含多次调用。无参数的完整调用可以返回 `"{}"`，输出预算耗尽时未闭合的调用不能自动补成空对象。其 [Chat 收尾逻辑](https://github.com/sgl-project/sglang/blob/186f509a4b3765d8b5bf25ccabbd7da8c9ca5862/python/sglang/srt/entrypoints/openai/serving_chat.py#L4262-L4276)仅在正常停止且调用完整时切换到 `tool_calls`。
- [vLLM 的名称解析](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/tool_parsers/muse_tool_parser.py#L331-L398)优先保留精确注册名。模板可能把裸名 `f` 扩成 `f.f`。只有映射明确时才能还原。把 `weather.get` 按末段误配给 `calendar.get` 会执行错误工具。独立注册的 `a.b` 和命名空间 `a` 下的 `b` 在扁平化后相撞时应拒绝。
- [llama.cpp 的 Muse 语法](https://github.com/ggml-org/llama.cpp/blob/e805ea6e42950253a1e01e3eb66f7fb147d5648b/common/parsers/muse.cpp#L122-L191)用参数类型决定字符串与 JSON 的解析，按是否允许并行决定能否再次调用。Glimmer 兼容解析器之间对类型转换仍有差异。至少要验证 `"true"` 与 `true`、`"007"` 与数字、空字符串与空对象、前后空白和嵌套列表。

## 事件、用量与故障

### Chat 与 Completions

[Chat 流选项](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/#stream_options)与 [llama.cpp 实现](https://github.com/ggml-org/llama.cpp/blob/e805ea6e42950253a1e01e3eb66f7fb147d5648b/tools/server/server-task.cpp#L603-L655)给出以下正常收尾顺序。每条 SSE 消息以空行结束，不能把 TCP 分片当事件。

1. 同一请求保持 `id`、`model` 和各候选的 `index` 一致。Chat 首块给助手角色，后续按内容或工具增量发送。工具首块含 `index`、`id`、`type`、函数名，后续同一索引的 `arguments` 逐段拼接。
2. 普通增量 `finish_reason:null`，结尾单独发 `stop`、`length` 或 `tool_calls`。命中停止串时从可见文本中去除整个停止串，包括跨 token 的匹配。思考、工具参数和正文分别处理。
3. 若 `stream_options.include_usage:true`，此前各块均为 `usage:null`，收尾后额外发一块 `choices:[]` 和完整 `usage`，最后发 `data: [DONE]`。中途断开时不能依赖用量块一定抵达。

### Responses

[官方事件定义](https://developers.openai.com/api/reference/resources/responses/streaming-events/)及 [Python SDK 校验逻辑](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/src/openai/lib/streaming/responses/_responses.py#L432-L526)要求事件间的响应与输出身份保持一致。SSE 的 `event` 和 JSON 的 `type` 使用同一个完整事件名，`sequence_number` 在整条流递增。下表省略共同的 `response.` 前缀。

| 生命周期 | 事件顺序与不变量 |
|---|---|
| 创建 | `created → in_progress`。同一 `response.id`，初始 `output:[]`。 |
| 正文 | `output_item.added → content_part.added → output_text.delta* → output_text.done → content_part.done → output_item.done`。按 `output_index`、`item_id` 和 `content_index` 合并，正文项是 `role:"assistant"` 的消息。 |
| 推理 | [推理项](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/src/openai/types/responses/response_reasoning_item.py#L31-L61)包含 `summary` 数组。原生推理走 `reasoning_text.delta/done` 和 `content_index`。摘要走 `reasoning_summary_text.delta/done` 和 `summary_index`，不将原文重复当摘要发送。 |
| 工具 | `output_item.added → function_call_arguments.delta* → function_call_arguments.done → output_item.done`。调用结果回传使用 `call_id`，事件关联使用 `item_id`。 |
| 终态 | 成功发 `completed`，带完整 `output` 与用量。到达生成上限发 `incomplete`，`incomplete_details.reason` 为 `max_output_tokens`，未完成项的 `status` 为 `incomplete`。[Codex](https://github.com/openai/codex/blob/cfbdbdcc4a6308425c91e70d30fca332f1bdd530/codex-rs/codex-api/src/sse/responses.rs#L562-L601)据此恢复部分结果。生成故障发 `failed`，附 `response.error`。流结束符不能代替终态。 |

**计数。** Chat 与 Completions 用 `prompt_tokens`、`completion_tokens`，Responses 用 `input_tokens`、`output_tokens`。`total_tokens` 是两项之和。已复用输入属于输入总数，推理属于生成总数。明细分别位于对应的 `*_tokens_details.cached_tokens` 和 `*_tokens_details.reasoning_tokens`。只报告实际恢复的长度，拒绝的草稿候选不计为输出。[OpenAI 缓存指南](https://developers.openai.com/api/docs/guides/prompt-caching/)与[Codex 计数解析](https://github.com/openai/codex/blob/cfbdbdcc4a6308425c91e70d30fca332f1bdd530/codex-rs/codex-api/src/sse/responses.rs#L120-L168)均区分总量和明细。

**错误。** 发送响应头之前，按[错误类型](https://developers.openai.com/api/docs/guides/error-codes/)区分非法参数 400、鉴权失败 401、未知模型 404、队列满 429、工作进程不可用 503，返回 `error.{message,type,param,code}`。发出 SSE 后无法再更改 HTTP 状态。Chat 或 Completions 用[客户端可识别的错误对象](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/src/openai/_streaming.py#L95-L137)，Responses 区分 `response.failed` 与独立的 `error` 事件。出错后不能追加成功终态，断开后也不能把旧请求的残余结果交给下一位客户端。

### 概率的两套格式

- Chat 请求用布尔 `logprobs` 和 `top_logprobs`，后者取 0 到 20。`choices[i].logprobs.content` 是逐 token 对象，含 `token`、`bytes`、`logprob` 与候选列表。跨 token 字符应按原始字节重组。只有工具调用时可以没有正文概率，[官方 SDK 样例](https://github.com/openai/openai-python/blob/3b72e6a13e23e746405fd3fe0b30746cda2c5532/tests/lib/chat/test_completions.py#L503-L506)返回 `null`。停止串截断一个 token 时，不能给剩下的半个 token 编造概率。
- Completions 请求用整数 `logprobs`。官方文档给出的上限为 5。响应包含等长的 `tokens`、`token_logprobs`、`top_logprobs`、`text_offset` 数组。与 Chat 的 `content` 数组分开验证。
- **偏移原点存在实现差异。** [OpenAI 历史样例](https://github.com/openai/openai-cookbook/blob/ec414ee67b8b011f842c4305e1ef555e7fd98ab9/examples/Search_reranking_with_cross-encoders.ipynb#L273-L315)未开启 `echo` 时只生成一个 token，首个偏移为 5764。[vLLM](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/entrypoints/openai/completion/serving.py#L1208-L1232)在未回显时使用[默认零偏移](https://github.com/vllm-project/vllm/blob/471a75da991d85a0beef836836b3bd62e3cb162c/vllm/entrypoints/openai/completion/serving.py#L1325-L1335)。当前 API 文档没有明确规定原点和 Unicode 单位。这里选用包含提示词的 Unicode 码点偏移，单独测试，避免客户端换引擎后误用字节数。

## 可复现的验收向量

先用固定 token 或事件序列验证解析，再用同一条合成历史走 HTTP 和设备。每种成功请求用 JSON 和 SSE 各跑一次。比较语义时略过时间戳和随机生成的 ID，同时检查同一条流内部 ID 关联。固定 `temperature:0`、`seed:393` 和离线模板时间，先禁用草稿和缓存，再分别打开，使用相同请求的冷启动结果作对照。

### 工具与图片的两轮请求

第一轮向 `POST /v1/responses` 发送下列请求。`seed`、`spec` 和 `cache_prompt` 是本地 Responses 测试选项。客户端以合成截图作为工具结果，无需调用实际截屏程序。

```json
{
  "model": "muse-glimmer-1.5-coder393",
  "store": false,
  "stream": true,
  "temperature": 0,
  "seed": 393,
  "spec": "off",
  "cache_prompt": false,
  "max_output_tokens": 256,
  "reasoning": {"effort": "low"},
  "include": ["reasoning.encrypted_content"],
  "input": [{"role": "user", "content": "调用 screenshot 读取编号 007。拿到截图后只回答函数返回的整数。"}],
  "tools": [{
    "type": "function",
    "name": "screenshot",
    "description": "取指定编号的截图",
    "strict": false,
    "parameters": {
      "type": "object",
      "properties": {"code": {"type": "string"}},
      "required": ["code"]
    }
  }],
  "tool_choice": {"type": "function", "name": "screenshot"},
  "parallel_tool_calls": false
}
```

1. 恰有一项完成的 `function_call`。按 `output_index` 拼接的参数必须与两个完成事件相符，解析结果为 `{"code":"007"}`。保留其 `call_id`。
2. 复制首轮请求，把终态的整个 `output` 顺序追加到原 `input`，再加下列项目。将 `CALL_ID` 替换为上一步的 `call_id`，`PNG_BASE64` 替换为 `tests/code.png` 文件的标准 Base64。将 `tool_choice` 改为 `"none"`。
3. 期望正文仅含 `7429`，无第二次工具调用。再以 Chat 重放，保留 `assistant.tool_calls`，用 `role:"tool"` 和 `tool_call_id` 传文字，把图放到随后的 user 消息。本轮设 `tools:[]`。两种请求都须看到截图。由于角色位置不同，分别对照各自的模板结果。

```json
{
  "type": "function_call_output",
  "call_id": "CALL_ID",
  "output": [
    {"type": "input_text", "text": "编号 007"},
    {"type": "input_image", "image_url": "data:image/png;base64,PNG_BASE64", "detail": "high"}
  ]
}
```

### 边界与负例

| 输入或操作 | 必须核对的结果 |
|---|---|
| 将同一个闭合的 ATEM 示例分别放在 `self`、`commentary`、`user` 和真实工具频道。逐字节切分 UTF-8 和标记，再整段重放。 | 只有工具频道产生调用。正文和推理各自重组无丢字、重复或额外控制标记。去掉思考末尾的消息结束标记后再切换到工具，调用仍应可见。 |
| 连续两个同名调用分别给 `call_a`、`call_b`，按反序回传结果。再试重复未决 ID、未知 ID 且无工具名、同名末段的不同命名空间。 | 以 ID 关联，不以数组顺序猜测。歧义或未知目标不能被分配给另一次调用。 |
| 令正文为 `甲🌍END乙`，停止串为 `🌍END`。另开两次请求，仅在推理或工具参数中放入该串。 | 第一轮可见正文为 `甲`，结束原因为 `stop`。其余两轮不应提前停止。流式拼接与整段解析一致。 |
| Completions 发送 `{"prompt":"A中🌍","max_tokens":2,"logprobs":1}`，再以同一分词结果的 ID 列表请求。 | 首个可见输出 token 偏移为 3，流式分片不重置。相同 ID 下比对 token、所选概率和候选列表。用 `echo:true,max_tokens:0` 另测回显能力，未实现时返回明确错误，不能悄悄生成新内容。 |
| 把 Responses 的 `max_output_tokens` 或 Chat 的 `max_completion_tokens` 降到 1。另在未闭合的工具参数标签处截断固定序列。 | 用尽预算时 Chat 为 `length`，Responses 为 `incomplete`。不发可执行的完整工具项。对已完成的早期项目保留原状态。 |
| 两张同尺寸截图分别显示 7429 与 1234。按 A、A、B、A 与 AB、BA 发送。另换 `muse-glimmer-1.5-coder393-sp` 和缓存命名空间。 | 同图可命中。内容或顺序改变时命中长度不得越过首个不同的视觉位置。隔离域的首次请求命中为零。各自与冷跑比较视觉输入、最后一行 logits 和答案。 |
| 实际分词后含图输入占 1,048,575 个位置，申请 1 或 2 个输出。另试损坏的 Base64、远程 URL、`detail:"low"` 和越界 token ID。 | 前者可进入计算，超出一位和无效输入均应在生成前拒绝。本地静态图只测内联 PNG、JPEG、WebP，`auto / high / original` 使用同一原生网格。检查无静默截断、无外部下载，且失败未污染已有缓存。 |
| 在排队、预填充和流式输出三个时点断开，再发普通版和 SP 版短请求。 | 新请求使用独立响应 ID，生成 token 和总用量与各自冷启动一致。队列和工作进程可继续服务。未确认提交的状态不可发布为缓存。 |

判定时分开记录请求是否被正确接受、客户端能否重建事件、模板与像素输入是否一致、设备计算是否符合原生 BF16 基准。OCR 答对、接口返回 200、输出文本相同或缓存命中率高，单独一项都不足以通过全部验收。
