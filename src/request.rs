//! Validate client input before tokenization. Keep the order of messages, tools,
//! parameters and arguments, all of which affect the release chat template.
use crate::{CAP, MODELS, ModelIds, Normalized, VOCAB};
use serde::{
    Deserialize, Deserializer,
    de::{self, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map, Value, json};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
};

type Object = Map<String, Value>;
type Result<T> = std::result::Result<T, Invalid>;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct Invalid(&'static str);

/// Only these static messages are safe to send back to clients. In particular,
/// never include a serde error from parsing client-provided function arguments.
pub fn public_error(error: &anyhow::Error) -> Option<&'static str> {
    error.downcast_ref::<Invalid>().map(|e| e.0)
}

// serde_json::Value normally takes the last value for duplicate keys. That can
// silently change a file edit, tool choice or schema. Apply the same check to
// JSON encoded inside an assistant's function.arguments string as to the body.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Json;
        impl<'de> Visitor<'de> for Json {
            type Value = Unique;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON value")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut input: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut out = Map::new();
                while let Some(key) = input.next_key::<String>()? {
                    if out.contains_key(&key) {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                    out.insert(key, input.next_value::<Unique>()?.0);
                }
                Ok(Unique(Value::Object(out)))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut input: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut out = Vec::new();
                while let Some(value) = input.next_element::<Unique>()? {
                    out.push(value.0);
                }
                Ok(Unique(Value::Array(out)))
            }
            fn visit_str<E>(self, s: &str) -> std::result::Result<Unique, E> {
                Ok(Unique(s.into()))
            }
            fn visit_unit<E>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> std::result::Result<Unique, E> {
                Ok(Unique(v.into()))
            }
        }
        d.deserialize_any(Json)
    }
}

// serde_json otherwise promotes overflowing integers to lossy f64. Check only
// integer literals and leave decimal/exponent syntax to its round-trip parser.
// JSON -0 is the integer 0 in the reference, distinct from the float -0.0.
fn checked_numbers(bytes: &[u8]) -> Result<Cow<'_, [u8]>> {
    let mut input = Cow::Borrowed(bytes);
    let mut pos = 0;
    while let Some(&b) = bytes.get(pos) {
        let start = pos;
        pos += 1;
        match b {
            b'"' => {
                while let Some(&c) = bytes.get(pos) {
                    pos += 1;
                    match c {
                        b'"' => break,
                        b'\\' => pos += 1,
                        _ => {}
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                while matches!(
                    bytes.get(pos),
                    Some(b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                ) {
                    pos += 1;
                }
                let num = &bytes[start..pos];
                if num == b"-0" {
                    input.to_mut()[start] = b' ';
                } else if num.len() >= 20 && !num.iter().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                    let text = str::from_utf8(num).map_err(|_| Invalid("invalid number"))?;
                    check(
                        text.parse::<u64>().is_ok() || text.parse::<i64>().is_ok(),
                        "integer outside the supported 64-bit range",
                    )?;
                }
            }
            _ => {}
        }
    }
    Ok(input)
}

pub fn parse_json(bytes: &[u8]) -> anyhow::Result<Value> {
    match serde_json::from_slice::<Unique>(&checked_numbers(bytes)?) {
        Ok(Unique(value)) => Ok(value),
        Err(e) if e.is_data() => Err(Invalid("invalid JSON value or duplicate object key").into()),
        Err(e) => Err(e.into()),
    }
}

/// Validate generated argument syntax and unique keys without converting any
/// numbers for replay. The decoder forwards the original, unrounded bytes.
pub(crate) fn validate_generated_json(bytes: &[u8]) -> serde_json::Result<()> {
    serde_json::from_slice::<Unique>(bytes).map(|_| ())
}

fn check(valid: bool, message: &'static str) -> Result<()> {
    valid.then_some(()).ok_or(Invalid(message))
}

fn only(value: &Value, keys: &[&str], error: &'static str) -> Result<()> {
    let obj = value.as_object().ok_or(Invalid(error))?;
    check(
        obj.iter()
            .all(|(key, val)| val.is_null() || keys.contains(&key.as_str())),
        error,
    )
}

fn take(value: &mut Value, key: &str) -> Option<Value> {
    value
        .as_object_mut()?
        .shift_remove(key)
        .filter(|v| !v.is_null())
}

fn fields(body: &mut Value, chat: bool) -> Result<()> {
    let obj = body
        .as_object_mut()
        .ok_or(Invalid("expected a JSON object"))?;
    check(
        !obj.get("model").is_some_and(Value::is_null),
        "invalid model",
    )?;
    // SDKs commonly send null for unset optional parameters.
    obj.retain(|_, v| !v.is_null());
    for key in obj.keys() {
        match key.as_str() {
            "model"
            | "max_tokens"
            | "max_completion_tokens"
            | "n"
            | "seed"
            | "spec"
            | "temperature"
            | "top_p"
            | "top_k"
            | "min_p"
            | "presence_penalty"
            | "frequency_penalty"
            | "logprobs"
            | "n_probs"
            | "logit_bias"
            | "stop"
            | "stream"
            | "stream_options"
            | "user"
            | "metadata"
            | "safety_identifier"
            | "store"
            | "service_tier"
            | "cache_prompt"
            | "cache_salt"
            | "prompt_cache_key"
            | "prompt_cache_retention" => {}
            "messages"
            | "tools"
            | "tool_choice"
            | "functions"
            | "function_call"
            | "parallel_tool_calls"
            | "response_format"
            | "reasoning_effort"
            | "reasoning"
            | "chat_template_kwargs"
            | "deferred_render_mode"
            | "modalities"
            | "top_logprobs"
                if chat => {}
            "prompt" | "echo" | "suffix" | "best_of" if !chat => {}
            _ => return Err(Invalid("unsupported request parameter for this endpoint")),
        }
    }
    Ok(())
}

fn sampling(body: &mut Value, chat: bool, default_spec: &str) -> Result<()> {
    if body["spec"].is_null() {
        body["spec"] = default_spec.into();
    }
    check(
        matches!(body["spec"].as_str(), Some("off" | "dflash")),
        "invalid spec",
    )?;
    // Preserve the documented precedence over the deprecated max_tokens.
    if let Some(limit) = take(body, "max_completion_tokens") {
        body["max_tokens"] = limit;
    }
    for (key, lo, hi, msg) in [
        ("temperature", 0., 2., "invalid temperature"),
        ("top_p", 0., 1., "invalid top_p"),
        ("min_p", 0., 1., "invalid min_p"),
        ("presence_penalty", -2., 2., "invalid presence_penalty"),
        ("frequency_penalty", -2., 2., "invalid frequency_penalty"),
    ] {
        if let Some(v) = body.get(key) {
            check(v.as_f64().is_some_and(|n| (lo..=hi).contains(&n)), msg)?;
        }
    }
    for (key, lo, hi, msg) in [
        ("top_k", 0, VOCAB, "invalid top_k"),
        ("max_tokens", 1, CAP, "invalid max_tokens"),
        ("n", 1, 1, "only n=1 is supported"),
        ("best_of", 1, 1, "only best_of=1 is supported"),
        ("n_probs", 0, 20, "invalid n_probs"),
        ("top_logprobs", 0, 20, "invalid top_logprobs"),
    ] {
        if let Some(v) = body.get(key) {
            check(
                v.as_u64()
                    .is_some_and(|n| (lo as u64..=hi as u64).contains(&n)),
                msg,
            )?;
        }
    }
    if let Some(seed) = body.get("seed") {
        check(seed.is_i64() || seed.is_u64(), "invalid seed")?;
    }
    if let Some(bias) = body.get("logit_bias") {
        check(
            bias.as_object().is_some_and(Map::is_empty),
            "logit_bias is unsupported",
        )?;
    }
    for key in ["stream", "cache_prompt", "parallel_tool_calls"] {
        check(
            body.get(key).is_none_or(Value::is_boolean),
            "expected boolean option",
        )?;
    }
    if let Some(options) = body.get("stream_options") {
        only(
            options,
            &["include_usage", "include_obfuscation"],
            "invalid stream_options",
        )?;
        check(
            options["include_usage"].is_null() || options["include_usage"].is_boolean(),
            "invalid include_usage",
        )?;
        check(
            options["include_obfuscation"].is_null() || options["include_obfuscation"] == false,
            "stream obfuscation is unsupported",
        )?;
    }
    let stop = match body["stop"].take() {
        Value::Null => vec![],
        s @ Value::String(_) => vec![s],
        Value::Array(a) => a,
        _ => return Err(Invalid("invalid stop")),
    };
    check(
        stop.len() <= 32
            && stop.iter().all(|s| {
                s.as_str()
                    .is_some_and(|s| !s.is_empty() && s.chars().count() <= 1024)
            }),
        "invalid stop",
    )?;
    body["stop"] = Value::Array(stop);
    logprobs(body, chat)
}

fn logprobs(body: &mut Value, chat: bool) -> Result<()> {
    // The worker uses zero to disable logprobs. Request one alternative even
    // when the client asks for just the sampled token. HTTP trims it back.
    let legacy = body["n_probs"].as_u64();
    let requested = if chat {
        let top = body["top_logprobs"].as_u64();
        match body.get("logprobs") {
            Some(Value::Bool(true)) => Some(top.or(legacy).unwrap_or(0)),
            None | Some(Value::Bool(false)) => {
                check(top.is_none(), "top_logprobs requires logprobs=true")?;
                check(
                    body.get("logprobs").is_none() || legacy.unwrap_or(0) == 0,
                    "conflicting logprobs options",
                )?;
                None
            }
            _ => return Err(Invalid("chat logprobs must be boolean")),
        }
    } else {
        body.get("logprobs")
            .map(|v| {
                v.as_u64().filter(|n| *n <= 20).ok_or(Invalid(
                    "completion logprobs must be an integer from 0 to 20",
                ))
            })
            .transpose()?
    };
    if let Some(k) = requested {
        check(
            legacy.is_none_or(|n| n == k),
            "conflicting logprobs options",
        )?;
        if chat {
            body["top_logprobs"] = k.into();
        }
        body["n_probs"] = k.max(1).into();
    }
    Ok(())
}

fn metadata(body: &Value) -> Result<String> {
    if let Some(metadata) = body.get("metadata") {
        let map = metadata.as_object().ok_or(Invalid("invalid metadata"))?;
        check(
            map.len() <= 16
                && map.iter().all(|(k, v)| {
                    k.chars().count() <= 64 && v.as_str().is_some_and(|s| s.chars().count() <= 512)
                }),
            "invalid metadata",
        )?;
    }
    for key in ["user", "safety_identifier"] {
        check(
            body.get(key).is_none_or(Value::is_string),
            "invalid client identifier",
        )?;
    }
    check(
        body.get("store").is_none_or(|v| v == false),
        "storing responses is unsupported",
    )?;
    check(
        body.get("service_tier")
            .is_none_or(|v| matches!(v.as_str(), Some("auto" | "default"))),
        "unsupported service_tier",
    )?;
    check(
        body.get("prompt_cache_retention")
            .is_none_or(|v| v == "in_memory"),
        "only in-memory prompt caching is supported",
    )?;
    for key in ["cache_salt", "prompt_cache_key"] {
        if let Some(v) = body.get(key) {
            check(
                v.as_str().is_some_and(|s| !s.is_empty() && s.len() <= 1024),
                "invalid cache namespace",
            )?;
        }
    }
    // Tuple encoding is injective even when either component contains escapes
    // or delimiters. Neither key replaces variant, image and token comparisons.
    let salt = body["cache_salt"].as_str();
    let key = body["prompt_cache_key"].as_str();
    if salt.is_none() && key.is_none() {
        return Ok(String::new());
    }
    serde_json::to_string(&(salt, key)).map_err(|_| Invalid("invalid cache namespace"))
}

fn raw_prompt(body: &mut Value) -> Result<()> {
    check(
        body.get("echo").is_none_or(|v| v == false),
        "echo is unsupported",
    )?;
    check(
        body.get("suffix").is_none_or(|v| v == ""),
        "suffix is unsupported",
    )?;
    let prompt = &mut body["prompt"];
    // A singleton batch has the same single result and index as an unbatched prompt.
    if let Value::Array(batch) = prompt
        && batch.len() == 1
        && (batch[0].is_string() || batch[0].is_array())
    {
        *prompt = batch[0].take();
    }
    check(
        prompt.as_array().is_none_or(|ids| ids.len() < CAP),
        "prompt plus output exceeds 1048576 tokens",
    )?;
    check(
        prompt.is_string()
            || prompt.as_array().is_some_and(|a| {
                !a.is_empty()
                    && a.iter()
                        .all(|v| v.as_u64().is_some_and(|id| id < VOCAB as u64))
            }),
        "prompt must be a string or a non-empty token array",
    )
}

fn prompt_options(body: &mut Value) -> Result<()> {
    if let Some(modalities) = body.get("modalities") {
        check(
            modalities == &json!(["text"]),
            "only text output is supported",
        )?;
    }
    for (key, fields) in [
        ("reasoning", &["effort"][..]),
        (
            "chat_template_kwargs",
            &["reasoning_effort", "deferred_render_mode"][..],
        ),
    ] {
        if let Some(mut extra) = take(body, key) {
            only(&extra, fields, "unsupported chat template option")?;
            for &src in fields {
                if let Some(value) = take(&mut extra, src) {
                    let dest = if src == "effort" {
                        "reasoning_effort"
                    } else {
                        src
                    };
                    check(
                        body[dest].is_null() || body[dest] == value,
                        "conflicting chat template options",
                    )?;
                    body[dest] = value;
                }
            }
        }
    }
    if body["reasoning_effort"].is_null() {
        body["reasoning_effort"] = "xhigh".into();
    }
    check(
        matches!(
            body["reasoning_effort"].as_str(),
            Some("low" | "medium" | "high" | "xhigh")
        ),
        "reasoning_effort must be low, medium, high or xhigh",
    )?;
    check(
        body.get("deferred_render_mode").is_none_or(|v| {
            matches!(
                v.as_str(),
                Some("tool_name_only" | "tool_name_and_description")
            )
        }),
        "invalid deferred_render_mode",
    )?;

    let Some(format) = body.get_mut("response_format") else {
        return Ok(());
    };
    match format["type"].as_str() {
        Some("text") => only(format, &["type"], "invalid text response_format")?,
        Some("json_object") => {
            only(format, &["type"], "invalid json_object response_format")?;
            // The native template can convey a schema, but cannot force decoding.
            *format = json!({"type":"json_schema","json_schema":{"name":"object","schema":{"type":"object"}}});
        }
        Some("json_schema") => {
            only(format, &["type", "json_schema"], "invalid response_format")?;
            let spec = &format["json_schema"];
            only(
                spec,
                &["name", "description", "schema", "strict"],
                "invalid json_schema",
            )?;
            non_strict(spec)?;
            check(
                spec["schema"].is_object()
                    && (spec["name"].is_null() || spec["name"].is_string())
                    && (spec["description"].is_null() || spec["description"].is_string()),
                "invalid json_schema",
            )?;
        }
        _ => return Err(Invalid("unsupported response_format")),
    }
    Ok(())
}

fn non_strict(spec: &Value) -> Result<()> {
    check(
        spec["strict"].is_null() || spec["strict"] == false,
        "strict schema enforcement is unsupported",
    )
}

fn image(part: &mut Value) -> Result<()> {
    only(
        part,
        &[
            "type",
            "image_url",
            "url",
            "image",
            "detail",
            "source",
            "data",
            "mimeType",
        ],
        "invalid image part",
    )?;
    let mut detail = take(part, "detail");
    let mut source = None;
    for key in ["image_url", "url", "image", "source", "data"] {
        if let Some(v) = take(part, key) {
            check(source.is_none(), "ambiguous image source")?;
            source = Some((key, v));
        }
    }
    let (key, mut v) = source.ok_or(Invalid("missing image data"))?;
    check(
        key == "data" || part["mimeType"].is_null(),
        "invalid image MIME type",
    )?;
    let url = match key {
        // MCP image result and base64 source blocks from compatible clients.
        "data" => inline_image(&part["mimeType"], &v)?,
        "source" => {
            only(&v, &["type", "media_type", "data"], "invalid image source")?;
            check(v["type"] == "base64", "invalid image source")?;
            inline_image(&v["media_type"], &v["data"])?
        }
        _ if v.is_object() => {
            only(&v, &["url", "detail"], "invalid image_url")?;
            if let Some(d) = take(&mut v, "detail") {
                check(
                    detail.is_none() || detail.as_ref() == Some(&d),
                    "conflicting image detail",
                )?;
                detail = Some(d);
            }
            v["url"].take()
        }
        _ => v,
    };
    // Muse has one native adaptive grid. It has no low-resolution mode.
    if let Some(d) = &detail {
        check(
            matches!(d.as_str(), Some("auto" | "high" | "original")),
            "unsupported image detail",
        )?;
    }
    check(
        url.as_str().is_some_and(|s| s.starts_with("data:image/")),
        "expected an inline image URL",
    )?;
    *part = json!({"type":"image_url"});
    part["image_url"] = url;
    if let Some(d) = detail {
        part["detail"] = d;
    }
    Ok(())
}

fn inline_image(mime: &Value, data: &Value) -> Result<Value> {
    let mime = mime.as_str().ok_or(Invalid("missing image MIME type"))?;
    let data = data.as_str().ok_or(Invalid("invalid image data"))?;
    check(
        matches!(mime, "image/png" | "image/jpeg" | "image/webp"),
        "unsupported image MIME type",
    )?;
    Ok(format!("data:{mime};base64,{data}").into())
}

fn content(message: &mut Value, images: &mut usize) -> Result<()> {
    let assistant = message["role"] == "assistant";
    if let Some(refusal) = take(message, "refusal") {
        check(
            assistant
                && refusal.is_string()
                && (message["content"].is_null()
                    || message["content"] == ""
                    || message["content"] == refusal),
            "invalid or conflicting refusal",
        )?;
        message["content"] = refusal;
    }
    check(
        message.get("content").is_some()
            || (assistant
                && (!message["reasoning_content"].is_null()
                    || message["tool_calls"]
                        .as_array()
                        .is_some_and(|a| !a.is_empty()))),
        "missing message content",
    )?;
    let nullable = assistant || message["role"] == "tool";
    match &mut message["content"] {
        Value::String(_) => {}
        Value::Null if nullable => {}
        Value::Array(parts) => {
            for part in parts {
                match part["type"].as_str() {
                    Some("input_text" | "text" | "output_text") => {
                        only(
                            part,
                            &["type", "text", "annotations", "logprobs"],
                            "unsupported text part option",
                        )?;
                        check(part["text"].is_string(), "invalid text part")?;
                    }
                    Some("refusal") if assistant => {
                        only(part, &["type", "refusal"], "invalid refusal")?;
                        let refusal = take(part, "refusal")
                            .filter(Value::is_string)
                            .ok_or(Invalid("invalid refusal"))?;
                        part["type"] = "text".into();
                        part["text"] = refusal;
                    }
                    Some("image_url" | "input_image" | "image") => {
                        *images += 1;
                        check(*images <= 16, "at most 16 media items")?;
                        image(part)?;
                    }
                    Some("video" | "input_video") => {
                        *images += 1;
                        check(*images <= 16, "at most 16 media items")?;
                        only(part, &["type", "video", "fps"], "unsupported video option")?;
                        check(
                            part["video"].as_array().is_some_and(|frames| {
                                (1..=600).contains(&frames.len())
                                    && frames.iter().all(|v| {
                                        v.as_str().is_some_and(|url| url.starts_with("data:image/"))
                                    })
                            }),
                            "expected 1 to 600 inline video frames",
                        )?;
                        if let Some(fps) = part.get("fps") {
                            check(
                                fps.as_f64().is_some_and(|n| n.is_finite() && n > 0.0),
                                "invalid source frame rate",
                            )?;
                        }
                        part["type"] = "video".into();
                    }
                    _ => return Err(Invalid("unsupported content part")),
                }
            }
        }
        _ => return Err(Invalid("invalid or missing message content")),
    }
    Ok(())
}

// Permit MCP punctuation and qualified namespace names but never a template
// recipient, a whitespace separator, markup, or a control token.
fn valid_component(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
}

pub(crate) fn valid_function_name(name: &str) -> bool {
    if matches!(name, "self" | "user" | "commentary") {
        return false;
    }
    valid_component(name)
        || (name.len() <= 257
            && name.match_indices('.').any(|(split, _)| {
                valid_component(&name[..split]) && valid_component(&name[split + 1..])
            }))
}

fn component(value: &Value) -> Result<&str> {
    value
        .as_str()
        .filter(|s| valid_component(s))
        .ok_or(Invalid("invalid namespace or member name"))
}

fn name(value: &Value) -> Result<&str> {
    value
        .as_str()
        .filter(|s| valid_function_name(s))
        .ok_or(Invalid("invalid function name"))
}

fn call_id(value: &Value) -> Result<Option<&str>> {
    if value.is_null() {
        return Ok(None);
    }
    value
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(Some)
        .ok_or(Invalid("invalid tool call id"))
}

// The release template renders only the function name on a result. Two
// concurrent calls to the same function can only be replayed in call order.
// Track that order separately for each name so unrelated results may interleave.
#[derive(Default)]
struct PendingCalls {
    names: HashMap<String, String>,
    order: HashMap<String, VecDeque<Option<String>>>,
}

impl PendingCalls {
    fn record(&mut self, name: &str, id: Option<&str>) -> Result<()> {
        if let Some(id) = id {
            check(
                self.names.insert(id.to_owned(), name.to_owned()).is_none(),
                "duplicate pending call id",
            )?;
        }
        self.order
            .entry(name.to_owned())
            .or_default()
            .push_back(id.map(str::to_owned));
        Ok(())
    }

    fn bind(&mut self, message: &mut Value) -> Result<()> {
        let id = call_id(&message["tool_call_id"])?;
        let key = if let Some(matched) = id.and_then(|id| self.names.get(id)) {
            check(
                message["name"].is_null() || message["name"] == "" || message["name"] == *matched,
                "tool result name mismatch",
            )?;
            matched.clone()
        } else {
            // Named results can outlive their original calls after compaction.
            name(&message["name"])?.to_owned()
        };
        if let Some(queue) = self.order.get_mut(&key) {
            check(
                match id {
                    Some(id) => queue.front().and_then(Option::as_deref) == Some(id),
                    None => queue.len() == 1,
                },
                "results for the same function must follow call order and identify each call",
            )?;
            if let Some(Some(used)) = queue.pop_front() {
                self.names.remove(&used);
            }
            if queue.is_empty() {
                self.order.remove(&key);
            }
        }
        message["name"] = key.into();
        Ok(())
    }
}

fn assistant_calls(message: &mut Value, pending: &mut PendingCalls) -> Result<()> {
    if let Some(function) = take(message, "function_call") {
        check(
            message["tool_calls"].is_null()
                || message["tool_calls"].as_array().is_some_and(Vec::is_empty),
            "conflicting tool_calls and function_call",
        )?;
        message["tool_calls"] = Value::Array(vec![function_tool(function)]);
    }
    if message["tool_calls"].is_null() {
        return Ok(());
    }
    let calls = message["tool_calls"]
        .as_array_mut()
        .ok_or(Invalid("invalid tool_calls"))?;
    for call in calls {
        only(
            call,
            &["type", "id", "function", "index"],
            "invalid tool call",
        )?;
        check(
            call["type"].is_null() || call["type"] == "function",
            "expected a function call",
        )?;
        check(
            call["index"].is_null() || call["index"].is_u64(),
            "invalid tool call index",
        )?;
        let function = &mut call["function"];
        only(
            function,
            &["name", "arguments"],
            "invalid tool call function",
        )?;
        let args = match function["arguments"].take() {
            Value::Null => json!({}),
            Value::String(s) if s.trim().is_empty() => json!({}),
            Value::String(s) => {
                parse_json(s.as_bytes()).map_err(|_| Invalid("invalid function arguments JSON"))?
            }
            v => v,
        };
        check(args.is_object(), "function arguments must be a JSON object")?;
        function["arguments"] = args;
        let key = name(&call["function"]["name"])?;
        pending.record(key, call_id(&call["id"])?)?;
    }
    Ok(())
}

// The release template drops call IDs. For a complete parallel batch, put
// same-name results into call order, preserving all other positions. Move
// whole messages, including media, and never cross another role boundary.
fn align_parallel_results(messages: &mut [Value]) -> Result<()> {
    let mut previous: &[Value] = &[];
    for group in messages.chunk_by_mut(|a, b| a["role"] == b["role"]) {
        if group.len() > 1
            && group[0]["role"] == "tool"
            && previous.first().is_some_and(|m| m["role"] == "assistant")
        {
            let mut positions = HashMap::new();
            for (i, result) in group.iter().enumerate() {
                if let Some(id) = call_id(&result["tool_call_id"])? {
                    check(
                        positions.insert(id, i).is_none(),
                        "duplicate tool result id",
                    )?;
                }
            }
            let mut names = HashMap::<&str, Vec<Option<usize>>>::new();
            for call in previous
                .iter()
                .filter_map(|m| m["tool_calls"].as_array())
                .flatten()
            {
                if let Some(name) = call["function"]["name"].as_str() {
                    names.entry(name).or_default().push(
                        call["id"]
                            .as_str()
                            .and_then(|id| positions.get(id).copied()),
                    );
                }
            }
            for order in names.into_values() {
                // Leave incomplete and ambiguous associations to PendingCalls.
                let Some(mut slots) = order.into_iter().collect::<Option<Vec<_>>>() else {
                    continue;
                };
                if slots.is_sorted() {
                    continue;
                }
                let results: Vec<_> = slots.iter().map(|&i| group[i].take()).collect();
                slots.sort_unstable();
                for (dest, result) in slots.into_iter().zip(results) {
                    group[dest] = result;
                }
            }
        }
        previous = group;
    }
    Ok(())
}

fn messages(body: &mut Value) -> Result<()> {
    let messages = body["messages"]
        .as_array_mut()
        .filter(|v| !v.is_empty())
        .ok_or(Invalid("messages required"))?;
    align_parallel_results(messages)?;
    let mut pending = PendingCalls::default();
    let mut images = 0;
    for message in messages {
        let role = message["role"].as_str().ok_or(Invalid("invalid role"))?;
        match role {
            "system" | "developer" => {
                only(
                    message,
                    &["role", "name", "content"],
                    "unsupported instruction field",
                )?;
            }
            "user" => {
                only(
                    message,
                    &["role", "name", "content", "timestamp", "render_timestamp"],
                    "unsupported user field",
                )?;
                check(
                    (message["timestamp"].is_null() || message["timestamp"].is_string())
                        && (message["render_timestamp"].is_null()
                            || message["render_timestamp"].is_boolean()),
                    "invalid timestamp",
                )?;
            }
            "assistant" => {
                only(
                    message,
                    &[
                        "role",
                        "name",
                        "content",
                        "reasoning_content",
                        "reasoning",
                        "reasoning_text",
                        "recipient",
                        "end_turn",
                        "tool_calls",
                        "function_call",
                        "refusal",
                        "annotations",
                    ],
                    "unsupported assistant field",
                )?;
                for alias in ["reasoning", "reasoning_text"] {
                    if let Some(reasoning) = take(message, alias) {
                        let prev = &message["reasoning_content"];
                        check(
                            reasoning.is_string()
                                && (prev.is_null()
                                    || prev == ""
                                    || prev == &reasoning
                                    || reasoning == ""),
                            "invalid or conflicting assistant reasoning",
                        )?;
                        if prev.is_null() || prev == "" {
                            message["reasoning_content"] = reasoning;
                        }
                    }
                }
                check(
                    message["reasoning_content"].is_null()
                        || message["reasoning_content"].is_string(),
                    "invalid reasoning_content",
                )?;
                check(
                    message["end_turn"].is_null() || message["end_turn"].is_boolean(),
                    "invalid end_turn",
                )?;
                if !message["recipient"].is_null() {
                    check(
                        message["recipient"].as_str().is_some_and(|s| {
                            matches!(s, "self" | "commentary" | "user") || valid_function_name(s)
                        }),
                        "invalid recipient",
                    )?;
                }
                assistant_calls(message, &mut pending)?;
            }
            "tool" | "function" => {
                only(
                    message,
                    &["role", "name", "tool_call_id", "content"],
                    "unsupported tool result field",
                )?;
                pending.bind(message)?;
                message["role"] = "tool".into();
            }
            _ => return Err(Invalid("invalid role")),
        }
        check(
            message["name"].is_null() || message["name"].is_string(),
            "invalid message name",
        )?;
        content(message, &mut images)?;
    }
    Ok(())
}

fn function_tool(function: Value) -> Value {
    let mut tool = json!({"type":"function"});
    tool["function"] = function;
    tool
}

fn function(tool: &mut Value, namespace: Option<&str>, schemas: &mut Object) -> Result<()> {
    if !tool.is_object() || (!tool["type"].is_null() && tool["type"] != "function") {
        return Err(Invalid("expected a function tool"));
    }
    if tool["function"].is_null() {
        // Responses functions and legacy definitions are flat. Namespace
        // members can use either form in the model's native template.
        take(tool, "type");
        *tool = function_tool(tool.take());
    } else {
        only(tool, &["type", "function"], "invalid function tool")?;
        tool["type"] = "function".into();
    }
    let f = &tool["function"];
    only(
        f,
        &[
            "name",
            "parameters",
            "description",
            "strict",
            "defer_loading",
        ],
        "unsupported function option",
    )?;
    non_strict(f)?;
    check(
        f["description"].is_null() || f["description"].is_string(),
        "invalid function description",
    )?;
    check(
        f["defer_loading"].is_null() || f["defer_loading"].is_boolean(),
        "invalid defer_loading",
    )?;
    let key = match namespace {
        Some(ns) => format!("{ns}.{}", component(&f["name"])?),
        None => name(&f["name"])?.to_owned(),
    };
    let params = &f["parameters"];
    check(params.is_null() || params.is_object(), "invalid parameters")?;
    check(
        params.get("properties").is_none_or(Value::is_object),
        "invalid properties",
    )?;
    check(!schemas.contains_key(&key), "duplicate function")?;
    // Channels needs the entire schema to resolve local references and unions.
    schemas.insert(
        key,
        if params.is_null() {
            json!({})
        } else {
            params.clone()
        },
    );
    Ok(())
}

fn definitions(tools: &mut [Value]) -> Result<Object> {
    let mut schemas = Map::new();
    for tool in tools {
        if tool["type"] != "namespace" {
            function(tool, None, &mut schemas)?;
            continue;
        }
        only(
            tool,
            &["type", "name", "tools", "description", "defer_loading"],
            "invalid tool namespace",
        )?;
        let prefix = component(&tool["name"])?.to_string();
        check(
            tool["description"].is_null() || tool["description"].is_string(),
            "invalid namespace description",
        )?;
        check(
            tool["defer_loading"].is_null() || tool["defer_loading"].is_boolean(),
            "invalid defer_loading",
        )?;
        let members = tool["tools"]
            .as_array_mut()
            .ok_or(Invalid("invalid namespace members"))?;
        for member in members {
            function(member, Some(&prefix), &mut schemas)?;
        }
    }
    Ok(schemas)
}

fn choice_name(choice: &Value) -> Result<&str> {
    check(choice["type"] == "function", "invalid tool_choice type")?;
    if let Some(fn_spec) = choice.get("function") {
        only(choice, &["type", "function"], "invalid tool_choice")?;
        only(fn_spec, &["name"], "invalid tool_choice function")?;
        name(&fn_spec["name"])
    } else {
        only(choice, &["type", "name"], "invalid tool_choice")?;
        name(&choice["name"])
    }
}

fn allowed_tools(choice: &Value, tools: &mut Vec<Value>, schemas: &mut Object) -> Result<bool> {
    let selection = if let Some(nested) = choice.get("allowed_tools") {
        only(choice, &["type", "allowed_tools"], "invalid allowed_tools")?;
        only(nested, &["mode", "tools"], "invalid allowed_tools")?;
        nested
    } else {
        only(choice, &["type", "mode", "tools"], "invalid allowed_tools")?;
        choice
    };
    check(
        matches!(selection["mode"].as_str(), Some("auto" | "required")),
        "invalid allowed_tools mode",
    )?;
    let allowed = selection["tools"]
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or(Invalid("missing allowed tools"))?;
    let mut keep = HashSet::new();
    for item in allowed {
        let key = choice_name(item)?;
        check(
            schemas.contains_key(key) && keep.insert(key),
            "unknown or duplicate allowed tool",
        )?;
    }
    // Keep declaration order even when allowed_tools specifies a different order.
    schemas.retain(|key, _| keep.contains(key.as_str()));
    for mut tool in std::mem::take(tools) {
        if tool["type"] == "namespace" {
            let ns = component(&tool["name"])?.to_owned();
            let deferred = tool["defer_loading"] == true;
            let members = tool["tools"]
                .as_array_mut()
                .ok_or(Invalid("invalid namespace members"))?;
            // In a deferred namespace the template only honors explicit
            // eager members when flags are mixed. Selecting those members
            // alone must not make all their schemas disappear.
            let eager = |m: &Value| m["function"]["defer_loading"] == false;
            let had_deferred = deferred && members.iter().any(|m| !eager(m));
            members.retain(|m| {
                m["function"]["name"]
                    .as_str()
                    .is_some_and(|short| keep.contains(format!("{ns}.{short}").as_str()))
            });
            if members.is_empty() {
                continue;
            }
            if had_deferred && members.iter().all(eager) {
                tool["defer_loading"] = false.into();
            }
        } else if !keep.contains(name(&tool["function"]["name"])?) {
            continue;
        }
        tools.push(tool);
    }
    Ok(selection["mode"] == "required")
}

fn tools(body: &mut Value) -> Result<(Value, Vec<String>)> {
    if body.get("functions").is_some() || body.get("function_call").is_some() {
        check(
            body.get("tools").is_none() && body.get("tool_choice").is_none(),
            "cannot mix legacy functions and tools",
        )?;
        check(
            body.get("parallel_tool_calls").is_none_or(|v| v == false),
            "legacy functions are sequential",
        )?;
        body["parallel_tool_calls"] = false.into();
        if body["functions"].is_null() {
            body["functions"] = json!([]);
        }
        let functions = body["functions"]
            .as_array()
            .ok_or(Invalid("invalid functions"))?;
        // Preserve functions as a marker for the legacy HTTP response shape.
        body["tools"] = Value::Array(functions.iter().cloned().map(function_tool).collect());
        if let Some(choice) = take(body, "function_call") {
            body["tool_choice"] = if choice.is_object() {
                function_tool(choice)
            } else {
                choice
            };
        }
    }
    let mut tools = match take(body, "tools") {
        Some(Value::Array(a)) => a,
        Some(_) => return Err(Invalid("invalid tools")),
        None => vec![],
    };
    let mut schemas = definitions(&mut tools)?;
    let choice = &body["tool_choice"];
    let mut forced = Vec::new();
    let disabled = choice == "none";
    if disabled {
        tools.clear();
    } else if choice == "required" {
        check(!schemas.is_empty(), "tool_choice requires tools")?;
        forced.extend(schemas.keys().cloned());
    } else if choice["type"] == "allowed_tools" {
        if allowed_tools(choice, &mut tools, &mut schemas)? {
            forced.extend(schemas.keys().cloned());
        }
    } else if choice.is_object() {
        let selected = choice_name(choice)?;
        check(schemas.contains_key(selected), "unknown tool_choice")?;
        forced.push(selected.to_owned());
        // Keep the prompt and cache prefix intact while enforcing the named
        // selection on subsequent invocations as well as the forced header.
        schemas.retain(|key, _| key == selected);
    } else {
        check(choice.is_null() || choice == "auto", "invalid tool_choice")?;
    }
    body["tools"] = Value::Array(tools);
    // Historical calls do not declare tools for this turn. The low-level
    // decoder treats an empty map as unrestricted, so send its disabled marker.
    Ok((
        if disabled || schemas.is_empty() {
            Value::Null
        } else {
            Value::Object(schemas)
        },
        forced,
    ))
}

pub fn normalize(body: Value, chat: bool, default_spec: &str) -> anyhow::Result<Normalized> {
    normalize_for(body, chat, default_spec, crate::configured_models()?)
}

pub(crate) fn normalize_for(
    mut body: Value,
    chat: bool,
    default_spec: &str,
    models: ModelIds,
) -> anyhow::Result<Normalized> {
    fields(&mut body, chat)?;
    if body["model"].is_null() {
        body["model"] = MODELS[0].into();
    }
    let model_id = models
        .iter()
        .position(|id| body["model"] == *id)
        .ok_or(Invalid("unknown model"))? as u8;
    sampling(&mut body, chat, default_spec)?;
    let cache_key = metadata(&body)?;
    let (schemas, forced) = if chat {
        prompt_options(&mut body)?;
        messages(&mut body)?;
        tools(&mut body)?
    } else {
        raw_prompt(&mut body)?;
        (json!({}), Vec::new())
    };
    Ok(Normalized {
        model_id,
        body,
        schemas,
        forced,
        cache_key,
    })
}

#[cfg(test)]
mod tests;
