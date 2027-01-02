//! Stateless Responses translation. All prompt rendering (including images, tool
//! argument parsing, validation and cache identity) goes through the Chat path.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

fn fields(value: &Value, allowed: &[&str]) -> bool {
    value.as_object().is_some_and(|obj| {
        obj.iter()
            .all(|(k, v)| v.is_null() || allowed.contains(&k.as_str()))
    })
}

fn required(value: &Value) -> Result<&str> {
    value
        .as_str()
        .filter(|s| !s.is_empty())
        .context("expected a nonempty string")
}

fn qualified(item: &Value) -> Result<String> {
    let name = required(&item["name"])?;
    if item["namespace"].is_null() {
        Ok(name.into())
    } else {
        Ok(format!("{}.{name}", required(&item["namespace"])?))
    }
}

fn history(mut item: Value) -> Result<Value> {
    ensure!(
        item["encrypted_content"].is_null(),
        "encrypted history is unsupported"
    );
    let kind = match item.get("type") {
        None => "message",
        Some(v) => v.as_str().context("invalid Responses input type")?,
    };
    if matches!(kind, "function_call" | "function_call_output") {
        // In particular a truncated call can carry an empty argument prefix.
        // Do not pass it to Chat, where legacy empty arguments mean {}.
        ensure!(
            item["status"].is_null() || item["status"] == "completed",
            "cannot replay an unfinished function call or result"
        );
    }
    match kind {
        "message" => {
            ensure!(
                fields(&item, &["type", "role", "content", "phase", "id", "status"])
                    && matches!(
                        item["role"].as_str(),
                        Some("system" | "developer" | "user" | "assistant")
                    )
                    && !item["content"].is_null(),
                "invalid input message"
            );
            let mut msg = json!({"role": item["role"]});
            if !item["phase"].is_null() {
                ensure!(
                    item["role"] == "assistant"
                        && matches!(item["phase"].as_str(), Some("commentary" | "final_answer")),
                    "invalid message phase"
                );
                if item["phase"] == "commentary" {
                    msg["recipient"] = "commentary".into();
                }
            }
            msg["content"] = item["content"].take();
            Ok(msg)
        }
        "function_call" => {
            ensure!(
                fields(
                    &item,
                    &[
                        "type",
                        "name",
                        "namespace",
                        "call_id",
                        "arguments",
                        "id",
                        "status"
                    ]
                ) && item["arguments"].is_string(),
                "invalid function call"
            );
            let mut msg = json!({"role":"assistant","content":null,"tool_calls":[{
                "id":required(&item["call_id"])?,"type":"function",
                "function":{"name":qualified(&item)?}
            }]});
            msg["tool_calls"][0]["function"]["arguments"] = item["arguments"].take();
            Ok(msg)
        }
        "function_call_output" => {
            ensure!(
                fields(
                    &item,
                    &[
                        "type",
                        "name",
                        "namespace",
                        "call_id",
                        "output",
                        "id",
                        "status"
                    ]
                ) && !item["output"].is_null(),
                "invalid function output"
            );
            let mut msg = json!({"role":"tool","tool_call_id":required(&item["call_id"])?});
            if !item["name"].is_null() || !item["namespace"].is_null() {
                msg["name"] = qualified(&item)?.into();
            }
            msg["content"] = item["output"].take();
            Ok(msg)
        }
        "reasoning" => {
            ensure!(
                fields(&item, &["type", "content", "summary", "id", "status"]),
                "invalid reasoning item"
            );
            // OpenCode serializes saved reasoning as summary_text. Prefer native
            // content when a client supplies both representations.
            let mut text = String::new();
            for (field, kind) in [("content", "reasoning_text"), ("summary", "summary_text")] {
                if item[field].is_null() {
                    continue;
                }
                let replay = text.is_empty();
                for part in item[field]
                    .as_array()
                    .context("invalid reasoning content")?
                {
                    ensure!(part["type"] == kind, "invalid reasoning part");
                    let s = part["text"].as_str().context("invalid reasoning text")?;
                    if replay {
                        text.push_str(s);
                    }
                }
            }
            ensure!(!text.is_empty(), "empty reasoning content");
            Ok(json!({"role":"assistant","content":null,"reasoning_content":text}))
        }
        _ => bail!("unsupported Responses input item"),
    }
}

fn named_choice(v: &mut Value) -> Result<()> {
    ensure!(
        fields(v, &["type", "name", "namespace"]) && v["type"] == "function",
        "unsupported tool_choice"
    );
    *v = json!({"type":"function","name":qualified(v)?});
    Ok(())
}

// Only split qualified names for declared namespace members. A standalone
// function can itself have a dot in its name.
type Namespaces = HashMap<String, (String, String)>;

fn tools(list: &Value) -> Result<Namespaces> {
    let mut names = Namespaces::new();
    for tool in list.as_array().context("expected a list of tools")? {
        match tool["type"].as_str() {
            Some("function") => {
                required(&tool["name"])?;
            }
            Some("namespace") => {
                let ns = required(&tool["name"])?;
                ensure!(ns.len() <= 128, "invalid namespace name");
                for member in tool["tools"]
                    .as_array()
                    .context("missing namespace tools")?
                {
                    ensure!(
                        member["type"] == "function",
                        "only function tools are supported"
                    );
                    let name = required(&member["name"])?;
                    names.insert(format!("{ns}.{name}"), (ns.into(), name.into()));
                }
            }
            _ => bail!("only function tools are supported"),
        }
    }
    Ok(names)
}

/// Returns the request for Renderer::prepare and the per-request output state.
pub fn prepare(body: Value) -> Result<(Value, Responses)> {
    let Value::Object(mut body) = body else {
        bail!("expected a JSON object")
    };
    ensure!(
        !body.get("model").is_some_and(Value::is_null),
        "invalid model"
    );
    body.retain(|_, v| !v.is_null());
    ensure!(
        !(body.get("cache_prompt").is_some_and(|v| v == false)
            && body
                .get("prompt_cache_options")
                .is_some_and(|v| v["mode"] == "implicit")),
        "conflicting cache options"
    );
    let instructions = body.remove("instructions").unwrap_or_default();
    let mut messages = Vec::new();
    if !instructions.is_null() {
        ensure!(instructions.is_string(), "expected instructions string");
        messages.push(json!({"role":"system","content":instructions}));
    }
    match body.remove("input") {
        Some(Value::String(text)) => messages.push(json!({"role":"user","content":text})),
        Some(Value::Array(items)) if !items.is_empty() => {
            for item in items {
                messages.push(history(item)?);
            }
        }
        _ => bail!("expected input string or nonempty list"),
    }
    let mut chat = json!({});
    chat["messages"] = Value::Array(messages);
    let mut base = json!({
        "id": id("resp"), "object":"response", "status":"in_progress", "output":[],
        "error":null, "incomplete_details":null, "usage":null, "completed_at":null,
        "previous_response_id":null, "store":false, "background":false, "truncation":"disabled",
        "parallel_tool_calls":true, "tools":[], "tool_choice":"auto", "metadata":{},
        "max_output_tokens":null, "reasoning":{"effort":"xhigh","summary":null},
        "text":{"format":{"type":"text"}}
    });
    base["instructions"] = instructions;
    let mut namespaces = Namespaces::new();
    for (k, mut v) in body {
        match k.as_str() {
            "model" | "stream" | "seed" | "top_k" | "min_p" | "stop" | "spec" | "cache_prompt"
            | "cache_salt" | "frequency_penalty" | "presence_penalty" => chat[&k] = v,
            "temperature" | "top_p" | "prompt_cache_key" | "metadata" | "parallel_tool_calls" => {
                base[&k] = v.clone();
                chat[&k] = v;
            }
            "max_output_tokens" => {
                base[&k] = v.clone();
                chat["max_tokens"] = v;
            }
            // max_tool_calls bounds hosted tools only. This service accepts
            // client-executed functions, which remain independently parallel.
            "max_tool_calls" if v.as_u64().is_some_and(|n| n > 0) => base[&k] = v,
            "image" => {
                ensure!(
                    fields(&v, &["context_compression"])
                        && (v["context_compression"].is_null()
                            || matches!(
                                v["context_compression"].as_str(),
                                Some("auto" | "disabled")
                            )),
                    "image context compression is unsupported"
                );
                base[&k] = json!({"context_compression":"disabled"});
            }
            "context_management" if v.as_array().is_some_and(Vec::is_empty) => {}
            "prompt_cache_options" => {
                // Local caching is automatic and best-effort. Do not promise
                // a TTL, explicit breakpoints, or stored-response diagnostics.
                ensure!(
                    fields(&v, &["mode"]) && (v["mode"].is_null() || v["mode"] == "implicit"),
                    "only implicit local caching without a TTL is supported"
                );
            }
            "tools" => {
                namespaces = tools(&v)?;
                base[&k] = v.clone();
                chat[&k] = v;
            }
            "tool_choice" => {
                base[&k] = v.clone();
                if v["type"] == "allowed_tools" {
                    for choice in v["tools"].as_array_mut().context("invalid allowed_tools")? {
                        named_choice(choice)?;
                    }
                } else if v.is_object() {
                    named_choice(&mut v)?;
                }
                chat[&k] = v;
            }
            "reasoning" => {
                ensure!(
                    fields(&v, &["effort", "summary"])
                        && (v["summary"].is_null()
                            || matches!(v["summary"].as_str(), Some("auto" | "none"))),
                    "only native reasoning is supported"
                );
                if !v["effort"].is_null() {
                    base["reasoning"]["effort"] = v["effort"].clone();
                    chat["reasoning_effort"] = v["effort"].take();
                }
            }
            "text" => {
                ensure!(fields(&v, &["format"]), "unsupported text option");
                if !v["format"].is_null() {
                    let mut format = v["format"].take();
                    base["text"]["format"] = format.clone();
                    if format["type"] == "json_schema" {
                        format.as_object_mut().unwrap().remove("type");
                        format = json!({"type":"json_schema","json_schema":format});
                    }
                    chat["response_format"] = format;
                }
            }
            "background" | "store" if v == false => {}
            "previous_response_id" | "conversation" | "store" | "background" => {
                bail!("stateless service requires full input history and store=false")
            }
            "truncation" if v == "disabled" => {}
            "service_tier" if v == "auto" || v == "default" => base[&k] = "default".into(),
            "prompt_cache_retention" if v == "in_memory" => base[&k] = v,
            // Codex always requests this optional field. Native reasoning
            // items carry plaintext content and encrypted_content: null.
            "include"
                if v.as_array()
                    .is_some_and(|a| a.iter().all(|x| x == "reasoning.encrypted_content")) => {}
            "stream_options"
                if fields(&v, &["include_obfuscation"])
                    && (v["include_obfuscation"].is_null()
                        || v["include_obfuscation"] == false) => {}
            "client_metadata"
                if v.as_object()
                    .is_some_and(|m| m.values().all(Value::is_string)) => {}
            "user" | "safety_identifier" if v.is_string() => base[&k] = v,
            _ => bail!("unsupported Responses request option"),
        }
    }
    let stream = chat["stream"] == true;
    Ok((
        chat,
        Responses {
            base,
            namespaces,
            stream,
            sequence: 0,
            output: vec![],
            active: None,
        },
    ))
}

fn id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

// Channels decodes the model's recipients in wire order. Parallel calls are
// consecutive messages, so only the last output item is ever open for appends.
#[derive(Clone, Copy, PartialEq)]
enum Channel {
    Reasoning,
    Message(&'static str),
    Function(u64),
}

pub struct Responses {
    base: Value,
    namespaces: Namespaces,
    stream: bool,
    sequence: u64,
    output: Vec<Value>,
    active: Option<Channel>,
}

impl Responses {
    fn numbered(&mut self, mut events: Vec<Value>) -> Vec<Value> {
        for event in &mut events {
            event["sequence_number"] = self.sequence.into();
            self.sequence += 1;
        }
        events
    }

    pub fn start(&mut self, model: &str, created: u64) -> Vec<Value> {
        self.base["model"] = model.into();
        self.base["created_at"] = created.into();
        if !self.stream {
            return vec![];
        }
        self.numbered(vec![
            json!({"type":"response.created","response":self.base}),
            json!({"type":"response.in_progress","response":self.base}),
        ])
    }

    fn begin(&mut self, kind: Channel, call: &Value, events: &mut Vec<Value>) {
        if self.active == Some(kind) {
            return;
        }
        self.close("completed", events);
        self.active = Some(kind);
        let mut item = match kind {
            Channel::Reasoning => json!({
                "id":id("rs"),"type":"reasoning","content":[],"summary":[],"encrypted_content":null
            }),
            Channel::Message(phase) => json!({
                "id":id("msg"),"type":"message","role":"assistant","phase":phase,"content":[]
            }),
            Channel::Function(_) => {
                let name = &call["function"]["name"];
                let mut item = json!({
                    "id":id("fc"),"type":"function_call","name":name,"call_id":call["id"],"arguments":""
                });
                if let Some((ns, local)) = name.as_str().and_then(|s| self.namespaces.get(s)) {
                    item["namespace"] = ns.as_str().into();
                    item["name"] = local.as_str().into();
                }
                item
            }
        };
        item["status"] = "in_progress".into();
        let index = self.output.len();
        if self.stream {
            events.push(
                json!({"type":"response.output_item.added","output_index":index,"item":item}),
            );
        }
        if !matches!(kind, Channel::Function(_)) {
            let part = if kind == Channel::Reasoning {
                json!({"type":"reasoning_text","text":""})
            } else {
                json!({"type":"output_text","text":"","annotations":[],"logprobs":[]})
            };
            if self.stream {
                events.push(
                    json!({"type":"response.content_part.added","item_id":item["id"],
                    "output_index":index,"content_index":0,"part":part}),
                );
            }
            item["content"] = Value::Array(vec![part]);
        }
        self.output.push(item);
    }

    fn append(&mut self, kind: Channel, text: &str, call: &Value, events: &mut Vec<Value>) {
        self.begin(kind, call, events);
        if text.is_empty() {
            return;
        }
        let index = self.output.len() - 1;
        let item = &mut self.output[index];
        let dst = if matches!(kind, Channel::Function(_)) {
            &mut item["arguments"]
        } else {
            &mut item["content"][0]["text"]
        };
        if let Value::String(dst) = dst {
            dst.push_str(text);
        }
        if self.stream {
            let mut event = json!({"item_id":item["id"],"output_index":index,"delta":text});
            match kind {
                Channel::Function(_) => {
                    event["type"] = "response.function_call_arguments.delta".into()
                }
                Channel::Reasoning => {
                    event["type"] = "response.reasoning_text.delta".into();
                    event["content_index"] = 0.into();
                }
                Channel::Message(_) => {
                    event["type"] = "response.output_text.delta".into();
                    event["content_index"] = 0.into();
                    event["logprobs"] = json!([]);
                }
            }
            events.push(event);
        }
    }

    /// Called with the same ordered Chat deltas in streaming and JSON modes.
    pub fn delta(&mut self, delta: &Value) -> Vec<Value> {
        let mut events = Vec::new();
        if let Some(text) = delta["reasoning_content"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            self.append(Channel::Reasoning, text, &Value::Null, &mut events);
        }
        if let Some(text) = delta["content"].as_str().filter(|s| !s.is_empty()) {
            let phase = if delta["phase"] == "commentary" {
                "commentary"
            } else {
                "final_answer"
            };
            self.append(Channel::Message(phase), text, &Value::Null, &mut events);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            for call in calls {
                let index = call["index"].as_u64().unwrap_or_default();
                let args = call["function"]["arguments"].as_str().unwrap_or_default();
                self.append(Channel::Function(index), args, call, &mut events);
            }
        }
        self.numbered(events)
    }

    /// A Muse message can end before the next item produces any delta.
    /// Finalize it now so a later length cutoff affects only the open item.
    pub(crate) fn boundary(&mut self) -> Vec<Value> {
        let mut events = Vec::new();
        self.close("completed", &mut events);
        self.numbered(events)
    }

    fn close(&mut self, status: &str, events: &mut Vec<Value>) {
        let Some(kind) = self.active.take() else {
            return;
        };
        let index = self.output.len() - 1;
        let item = &mut self.output[index];
        item["status"] = status.into();
        if !self.stream {
            return;
        }
        if matches!(kind, Channel::Function(_)) {
            // Clients execute a call upon receiving its done event. Keep a
            // truncated call only in the incomplete response for recovery.
            if status != "completed" {
                return;
            }
            events.push(
                json!({"type":"response.function_call_arguments.done","item_id":item["id"],
                "output_index":index,"arguments":item["arguments"],"name":item["name"]}),
            );
        } else {
            let part = &item["content"][0];
            let mut done = json!({"item_id":item["id"],"output_index":index,
                "content_index":0,"text":part["text"]});
            if kind == Channel::Reasoning {
                done["type"] = "response.reasoning_text.done".into();
            } else {
                done["type"] = "response.output_text.done".into();
                done["logprobs"] = json!([]);
            }
            events.push(done);
            events.push(
                json!({"type":"response.content_part.done","item_id":item["id"],
                "output_index":index,"content_index":0,"part":part}),
            );
        }
        events.push(json!({"type":"response.output_item.done","output_index":index,"item":item}));
    }

    /// Returns JSON for non-streaming requests or SSE events for streams.
    pub fn finish(&mut self, reason: &str, usage: &Value) -> (Value, Vec<Value>) {
        let mut events = Vec::new();
        let mut response = self.base.take();
        let status = if reason == "length" {
            response["incomplete_details"] = json!({"reason":"max_output_tokens"});
            "incomplete"
        } else {
            response["completed_at"] = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
                .into();
            "completed"
        };
        self.close(status, &mut events);
        response["status"] = status.into();
        response["output"] = Value::Array(std::mem::take(&mut self.output));
        response["usage"] = json!({
            "input_tokens":usage["prompt_tokens"],
            "input_tokens_details":usage["prompt_tokens_details"],
            "output_tokens":usage["completion_tokens"],
            "output_tokens_details":usage["completion_tokens_details"],
            "total_tokens":usage["total_tokens"]
        });
        if self.stream {
            let mut terminal = json!({"type":format!("response.{status}")});
            terminal["response"] = response.take();
            events.push(terminal);
        }
        (response, self.numbered(events))
    }

    pub fn error(&mut self, message: &str) -> Value {
        let mut response = self.base.take();
        if self.active.take().is_some() {
            self.output.last_mut().unwrap()["status"] = "incomplete".into();
        }
        response["status"] = "failed".into();
        response["output"] = Value::Array(std::mem::take(&mut self.output));
        response["error"] = json!({"code":"server_error","message":message});
        let mut event = json!({"type":"response.failed","sequence_number":self.sequence});
        event["response"] = response;
        event
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MODELS;

    fn usage() -> Value {
        json!({"prompt_tokens":37,"prompt_tokens_details":{"cached_tokens":9,"cache_write_tokens":28},
           "completion_tokens":14,"completion_tokens_details":{"reasoning_tokens":3},"total_tokens":51})
    }

    fn request(stream: bool) -> Value {
        json!({
            "model":MODELS[1],"input":"inspect","instructions":"be concise","store":false,
            "reasoning":{"effort":"low","summary":"auto"},"include":["reasoning.encrypted_content"],
            "client_metadata":{"client":"codex"},"stream":stream,"max_output_tokens":128,
            "parallel_tool_calls":true,"prompt_cache_key":"thread",
            "tools":[{"type":"namespace","name":"fs","description":"files","tools":[
                {"type":"function","name":"read","strict":false,"parameters":{"type":"object"}}
            ]},{"type":"function","name":"other.name","strict":false,"parameters":{"type":"object"}}],
            "tool_choice":"auto"
        })
    }

    fn call() -> Value {
        json!({"tool_calls":[{"index":0,"id":"call_a","type":"function",
            "function":{"name":"fs.read","arguments":""}}]})
    }

    #[test]
    fn codex_stream_and_full_replay() {
        let (chat, mut r) = prepare(request(true)).unwrap();
        assert_eq!(
            chat["messages"],
            json!([
                {"role":"system","content":"be concise"},{"role":"user","content":"inspect"}
            ])
        );
        assert_eq!(chat["reasoning_effort"], "low");
        assert_eq!(chat["max_tokens"], 128);
        assert_eq!(chat["prompt_cache_key"], "thread");
        let mut events = r.start(MODELS[1], 123);
        for d in [
            json!({"reasoning_content":"plan"}),
            json!({"content":"checking","phase":"commentary"}),
            call(),
            json!({"tool_calls":[{"index":0,"function":{"arguments":"{"}}]}),
            json!({"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}),
            json!({"tool_calls":[{"index":1,"id":"call_b","function":{"name":"other.name","arguments":"{}"}}]}),
        ] {
            events.extend(r.delta(&d));
        }
        let (body, end) = r.finish("tool_calls", &usage());
        events.extend(end);
        assert!(body.is_null());
        assert_eq!(events[0]["type"], "response.created");
        assert_eq!(events[1]["type"], "response.in_progress");
        assert_eq!(events.last().unwrap()["type"], "response.completed");
        let response = &events.last().unwrap()["response"];
        assert_eq!(response["id"], events[0]["response"]["id"]);
        assert_eq!(
            response["usage"],
            json!({
                "input_tokens":37,"input_tokens_details":{"cached_tokens":9,"cache_write_tokens":28},
                "output_tokens":14,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":51
            })
        );
        let mut done = Vec::new();
        for (seq, e) in events.iter().enumerate() {
            assert_eq!(e["sequence_number"], seq);
            if e["type"] == "response.output_item.done" {
                assert_eq!(e["output_index"], done.len());
                assert_eq!(e["item"]["status"], "completed");
                done.push(e["item"].clone());
            }
        }
        assert_eq!(done.len(), 4);
        assert_eq!(response["output"].as_array().unwrap(), &done);
        assert_eq!(done[0]["summary"], json!([]));
        assert_eq!(done[1]["phase"], "commentary");
        assert_eq!(done[2]["namespace"], "fs");
        assert_eq!(done[2]["name"], "read");
        assert_eq!(done[2]["arguments"], "{}");
        assert_eq!(done[2]["call_id"], "call_a");
        assert_eq!(done[3]["name"], "other.name");
        assert!(done[3]["namespace"].is_null());
        done.push(
            json!({"type":"function_call_output","call_id":"call_a","output":[
            {"type":"input_text","text":"screen"},
            {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"original"}]}),
        );
        done.push(json!({"type":"function_call_output","call_id":"call_b","output":"ok"}));
        let (chat, _) = prepare(json!({"input":done})).unwrap();
        let m = &chat["messages"];
        assert_eq!(m[0]["reasoning_content"], "plan");
        assert_eq!(m[1]["recipient"], "commentary");
        assert_eq!(m[2]["tool_calls"][0]["function"]["name"], "fs.read");
        assert_eq!(m[4]["tool_call_id"], "call_a");
        assert_eq!(m[4]["content"][1]["detail"], "original");
        assert_eq!(m[5]["content"], "ok");
    }

    #[test]
    fn json_and_named_tool_choice() {
        let mut body = request(false);
        body["input"] = json!([{"role":"developer","content":"instructions"},
            {"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}]);
        body["tool_choice"] = json!({"type":"function","namespace":"fs","name":"read"});
        let (chat, mut r) = prepare(body).unwrap();
        assert_eq!(chat["tool_choice"]["name"], "fs.read");
        assert_eq!(chat["messages"][1]["role"], "developer");
        assert!(r.start(MODELS[1], 123).is_empty());
        for text in ["你", "好"] {
            assert!(r.delta(&json!({"content":text})).is_empty());
        }
        let (result, events) = r.finish("stop", &usage());
        assert!(events.is_empty());
        assert_eq!(result["status"], "completed");
        assert_eq!(result["output"][0]["content"][0]["text"], "你好");
        assert_eq!(result["output"][0]["phase"], "final_answer");
        assert_eq!(result["tool_choice"]["name"], "read");
    }

    #[test]
    fn opencode_replay_and_allowed_tools() {
        let mut body = request(false);
        body["input"] = json!([
            {"type":"reasoning","summary":[{"type":"summary_text","text":"saved"}],"encrypted_content":null},
            {"type":"reasoning","content":[{"type":"reasoning_text","text":"native"}],
                "summary":[{"type":"summary_text","text":"duplicate"}]},
            {"role":"user","content":"continue"}
        ]);
        body["tool_choice"] = json!({"type":"allowed_tools","mode":"required",
            "tools":[{"type":"function","namespace":"fs","name":"read"}]});
        let (chat, _) = prepare(body).unwrap();
        let normalized = crate::request::normalize(chat, true, "off").unwrap();
        assert_eq!(normalized.body["messages"][1]["reasoning_content"], "saved");
        assert_eq!(
            normalized.body["messages"][2]["reasoning_content"],
            "native"
        );
        assert_eq!(normalized.forced, ["fs.read"]);
    }

    #[test]
    #[ignore = "requires the release tokenizer and chat template in KOTOWARI_MODEL_DIR"]
    fn tool_image_replay_matches_chat() -> Result<()> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let r = crate::render::Renderer::new(std::path::Path::new(&std::env::var(
            "KOTOWARI_MODEL_DIR",
        )?))?;
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(84, 56).write_to(&mut png, image::ImageFormat::Png)?;
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        );
        let mut body = request(false);
        let (mut chat, _) = prepare(body.clone())?;
        body["input"] = json!([
            {"role":"user","content":"inspect"},
            {"type":"reasoning","content":[{"type":"reasoning_text","text":"plan"}]},
            {"role":"assistant","phase":"commentary","content":"checking"},
            {"type":"function_call","call_id":"a","namespace":"fs","name":"read","arguments":"{}"},
            {"type":"function_call_output","call_id":"a","output":[{"type":"input_image","image_url":url}]}
        ]);
        let messages = chat["messages"].as_array_mut().unwrap();
        messages.push(json!({"role":"assistant","content":"checking","reasoning_content":"plan",
            "tool_calls":[{"type":"function","id":"a","function":{"name":"fs.read","arguments":"{}"}}]}));
        messages.push(json!({"role":"tool","tool_call_id":"a","content":[
            {"type":"image_url","image_url":{"url":url}}]}));
        let actual = r.prepare(prepare(body)?.0, true, 1.5, "off")?.prompt;
        let expected = r.prepare(chat, true, 1.5, "off")?.prompt;
        assert_eq!(actual.ids, expected.ids);
        assert_eq!(actual.variant, (1, 1.5));
        assert_eq!(actual.cache_key, expected.cache_key);
        assert_eq!(actual.images[0].digest, expected.images[0].digest);
        assert_eq!(actual.images[0].start, expected.images[0].start);
        Ok(())
    }

    #[test]
    fn incomplete_and_failed_calls_do_not_signal_execution() {
        for failed in [true, false] {
            let (_, mut r) = prepare(request(true)).unwrap();
            let mut events = r.start(MODELS[0], 1);
            events.extend(r.delta(&call()));
            let end = if failed {
                r.error("generation failed")
            } else {
                let (_, mut end) = r.finish("length", &usage());
                assert_eq!(end.len(), 1);
                end.pop().unwrap()
            };
            assert_eq!(end["sequence_number"], events.len());
            assert_eq!(end["response"]["output"][0]["status"], "incomplete");
            if failed {
                assert_eq!(end["type"], "response.failed");
                assert_eq!(end["response"]["error"]["code"], "server_error");
            } else {
                assert_eq!(end["type"], "response.incomplete");
                assert_eq!(
                    end["response"]["incomplete_details"]["reason"],
                    "max_output_tokens"
                );
            }
        }
    }

    #[test]
    fn sdk_native_image_and_implicit_cache_options_keep_input_identity() {
        let expected =
            crate::request::normalize(prepare(request(false)).unwrap().0, true, "off").unwrap();
        for mode in ["auto", "disabled"] {
            let mut body = request(false);
            body["image"] = json!({"context_compression":mode});
            body["prompt_cache_options"] = json!({"mode":"implicit"});
            body["context_management"] = json!([]);
            body["max_tool_calls"] = 1.into();
            let (chat, mut r) = prepare(body).unwrap();
            let n = crate::request::normalize(chat, true, "off").unwrap();
            assert_eq!(n.body, expected.body);
            assert_eq!(n.cache_key, expected.cache_key);
            assert_eq!(n.body["parallel_tool_calls"], true);
            r.start(MODELS[1], 123);
            let (result, _) = r.finish("stop", &usage());
            assert_eq!(result["image"]["context_compression"], "disabled");
            assert_eq!(result["max_tool_calls"], 1);
        }
        for options in [
            json!({"image":{"context_compression":"enabled"}}),
            json!({"image":{"compression":"auto"}}),
            json!({"prompt_cache_options":{"ttl":"30m"}}),
            json!({"prompt_cache_options":{"mode":"implicit"},"cache_prompt":false}),
            json!({"prompt_cache_options":{"mode":"explicit"}}),
            json!({"context_management":[{"type":"compaction"}]}),
            json!({"max_tool_calls":0}),
            json!({"max_tool_calls":false}),
        ] {
            let mut body = request(false);
            body.as_object_mut()
                .unwrap()
                .extend(options.as_object().unwrap().clone());
            assert!(prepare(body).is_err());
        }
    }

    #[test]
    fn rejects_unrepresentable_requests_with_static_errors() {
        for mut body in [
            json!({"store":true}),
            json!({"previous_response_id":"unavailable"}),
            json!({"conversation":"unavailable"}),
            json!({"background":true}),
            json!({"tools":[{"type":"web_search"}]}),
            json!({"text":{"verbosity":"high"}}),
            json!({"reasoning":{"summary":"detailed"}}),
            json!({"include":["message.output_text.logprobs"]}),
            json!({"input":[{"type":"reasoning","encrypted_content":"unavailable"}]}),
            json!({"input":[{"type":"item_reference","id":"unavailable"}]}),
            json!({"input":[{"type":"function_call","arguments":"{}","name":"f"}]}),
        ] {
            if body["input"].is_null() {
                body["input"] = "hello".into();
            }
            let err = prepare(body).err().expect("must reject");
            assert!(err.downcast_ref::<&'static str>().is_some());
        }
    }

    #[test]
    fn incomplete_invocations_and_results_cannot_be_replayed_as_complete() {
        let (_, mut r) = prepare(request(false)).unwrap();
        r.start(MODELS[0], 123);
        r.delta(&call());
        let (partial, _) = r.finish("length", &usage());
        assert_eq!(partial["output"][0]["arguments"], "");
        assert!(prepare(json!({"input":partial["output"]})).is_err());
        for status in ["in_progress", "incomplete", "failed"] {
            for item in [
                json!({"type":"function_call","status":status,"name":"read","call_id":"a","arguments":"{}"}),
                json!({"type":"function_call_output","status":status,"name":"read","call_id":"a","output":"partial"}),
            ] {
                assert!(prepare(json!({"input":[item]})).is_err());
            }
        }
    }
}
