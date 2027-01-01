//! Incremental Muse recipient, UTF-8 and ATEM decoding for both response modes.

use std::{
    collections::{HashSet, VecDeque},
    mem,
    sync::LazyLock,
};

use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use uuid::Uuid;

use crate::request::{valid_function_name, validate_generated_json};

const END: u32 = 200001;
const EOM: u32 = 200007;
const EOT: u32 = 200008;
const START: u32 = 200022;
const MESSAGE: u32 = 200023;

// The model sometimes omits EOM and START before the next recipient. Keep only
// a possible header suffix until MESSAGE confirms it, even across token splits.
static NEXT_HEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?: ?(?:t|to|to=[a-zA-Z0-9_.:-]{0,257})| )\z").unwrap());
static NAMED_TAG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^<atem:(invoke|parameter)\s+name\s*=\s*"([^"]*)"\s*>$"#).unwrap()
});

/// Invert the release tokenizer's ByteLevel alphabet before UTF-8 decoding.
/// Decoding a single ID to a String first would corrupt split code points in logprobs.
pub fn token_bytes(tok: &Tokenizer, id: u32) -> Result<Vec<u8>> {
    let token = tok.id_to_token(id).context("unknown model token")?;
    if token.is_ascii() {
        return Ok(token.into_bytes());
    }
    let mut bytes = Vec::with_capacity(token.len());
    for c in token.chars() {
        bytes.push(match c as u32 {
            0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => c as u8,
            0x100..=0x120 => (c as u32 - 0x100) as u8,
            0x121..=0x142 => (c as u32 - 0x121 + 0x7f) as u8,
            0x143 => 0xad,
            _ => return Ok(token.into_bytes()),
        });
    }
    Ok(bytes)
}

/// Hold at most three bytes. A literal U+FFFD is complete text, not a pending byte.
fn decode(tail: &mut Vec<u8>, bytes: Vec<u8>) -> String {
    tail.extend(bytes);
    let mut n = 0;
    while let Err(error) = str::from_utf8(&tail[n..]) {
        n += error.valid_up_to();
        let Some(skip) = error.error_len() else {
            let text = String::from_utf8_lossy(&tail[..n]).into_owned();
            tail.drain(..n);
            return text;
        };
        n += skip;
    }
    let text = String::from_utf8_lossy(tail).into_owned();
    tail.clear();
    text
}

/// KMP prefix lengths keep matching linear even on long, repeating stop strings.
struct Stop {
    bytes: Vec<u8>,
    prefix: Vec<usize>,
    matched: usize,
}

impl Stop {
    fn new(s: String) -> Self {
        let bytes = s.into_bytes();
        let mut prefix = vec![0; bytes.len()];
        for i in 1..bytes.len() {
            let mut n = prefix[i - 1];
            while n > 0 && bytes[n] != bytes[i] {
                n = prefix[n - 1];
            }
            prefix[i] = n + usize::from(bytes[n] == bytes[i]);
        }
        Self {
            bytes,
            prefix,
            matched: 0,
        }
    }

    fn advance(&mut self, byte: u8) -> bool {
        while self.matched > 0 && self.bytes[self.matched] != byte {
            self.matched = self.prefix[self.matched - 1];
        }
        self.matched += usize::from(self.bytes[self.matched] == byte);
        self.matched == self.bytes.len()
    }
}

// The template emits strings verbatim, even for values like "123" or "true".
// Follow local JSON pointers and alternatives without recursing on cyclic schemas.
fn argument(root: &Value, key: &str, value: &str) -> Result<String> {
    let (mut string, mut null) = (false, false);
    let mut todo = vec![(root, false)];
    let mut seen = HashSet::new();
    while let Some((s, property)) = todo.pop() {
        if !s.is_object() || !seen.insert((std::ptr::from_ref(s), property)) {
            continue;
        }
        if let Some(reference) = s["$ref"].as_str() {
            let target = reference.strip_prefix('#').and_then(|p| root.pointer(p));
            todo.push((
                target.context("unresolved tool schema reference")?,
                property,
            ));
        }
        for name in ["anyOf", "oneOf", "allOf"] {
            if let Some(branches) = s[name].as_array() {
                todo.extend(branches.iter().map(|b| (b, property)));
            }
        }
        if !property {
            if let Some(def) = s["properties"]
                .get(key)
                .or_else(|| s.get("additionalProperties"))
            {
                todo.push((def, true));
            }
            continue;
        }
        let kind = &s["type"];
        let allows = |name: &str| {
            kind == name || kind.as_array().is_some_and(|v| v.iter().any(|t| t == name))
        };
        string |= allows("string");
        null |= allows("null") || s["nullable"] == true;
        for v in s["enum"]
            .as_array()
            .into_iter()
            .flatten()
            .chain(s.get("const"))
        {
            string |= v.is_string();
            null |= v.is_null();
        }
    }
    if string && !(null && value == "null") {
        return Ok(serde_json::to_string(value)?);
    }
    match validate_generated_json(value.as_bytes()) {
        // Preserve the generated spelling of numbers, including integers wider than u64.
        Ok(()) => Ok(value.trim().into()),
        Err(e) if e.is_data() => bail!("ambiguous JSON tool argument"),
        Err(_) => Ok(serde_json::to_string(value)?),
    }
}

#[derive(PartialEq, Eq)]
enum Channel {
    Header,
    Text,
    Reasoning,
    Commentary,
    User,
    Tool,
}

struct Call {
    name: String,
    id: String,
    arguments: String,
}

impl Call {
    fn json(&self) -> Value {
        json!({"id":self.id, "type":"function", "function":{"name":self.name, "arguments":self.arguments}})
    }
}

#[derive(Default, PartialEq, Eq)]
enum Stage {
    #[default]
    Start,
    Invoke,
    Parameters,
    BareParameters,
    Close,
    Complete,
    Json,
}

#[derive(Default)]
struct Tool {
    stage: Stage,
    registered: bool,
    wrapped: bool,
    buffer: String,
    key: Option<String>,
    keys: HashSet<String>,
}

/// A single MESSAGE token can flush an old message and open a new tool call.
/// Keep the boundary out of the public Chat deltas. An empty tail still closes
/// an item, even if generation stops before the next recipient produces text.
#[derive(Default)]
pub(crate) struct Step {
    pub closed: Option<Vec<Value>>,
    pub current: Vec<Value>,
}

pub struct Channels<'a> {
    tok: &'a Tokenizer,
    channel: Channel,
    schemas: Value,
    stops: Vec<Stop>,
    header: String,
    pending: String,
    tail: Vec<u8>,
    parallel: bool,
    tool: Tool,
    calls: Vec<Call>,
    content: String,
    reasoning: String,
    reasoning_tokens: usize,
    header_tokens: VecDeque<usize>,
    done: Option<String>,
}

impl<'a> Channels<'a> {
    pub fn new(tok: &'a Tokenizer, chat: bool, schemas: Value, stops: Vec<String>) -> Self {
        Self {
            tok,
            channel: if chat { Channel::Header } else { Channel::Text },
            schemas,
            stops: stops
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(Stop::new)
                .collect(),
            header: String::new(),
            pending: String::new(),
            tail: Vec::new(),
            parallel: true,
            tool: Tool::default(),
            calls: Vec::new(),
            content: String::new(),
            reasoning: String::new(),
            reasoning_tokens: 0,
            header_tokens: VecDeque::new(),
            done: None,
        }
    }

    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn is_content(&self) -> bool {
        matches!(
            self.channel,
            Channel::Text | Channel::Commentary | Channel::User
        )
    }

    pub fn done(&self) -> Option<&str> {
        self.done.as_deref()
    }

    pub fn message(&self) -> Value {
        if self.channel == Channel::Text {
            return json!({"text": self.content});
        }
        let mut result = json!({"message":{"role":"assistant", "content":self.content}});
        let msg = &mut result["message"];
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            if self.content.is_empty() {
                msg["content"] = Value::Null;
            }
            msg["tool_calls"] = Value::Array(self.calls.iter().map(Call::json).collect());
        }
        result
    }

    fn begin(&mut self, header: &str, out: &mut Vec<Value>) -> Result<()> {
        let name = header
            .split_whitespace()
            .find_map(|s| s.strip_prefix("to="))
            .unwrap_or("user");
        self.channel = match name {
            "self" => Channel::Reasoning,
            "commentary" => Channel::Commentary,
            "user" => Channel::User,
            _ => {
                // With a generic recipient, the invoke tag supplies the name.
                if name != "tool" || self.schemas.get(name).is_some() {
                    self.register(name, out)?;
                }
                Channel::Tool
            }
        };
        Ok(())
    }

    fn register(&mut self, name: &str, out: &mut Vec<Value>) -> Result<()> {
        let allowed = self.schemas.as_object().context("tool calls disabled")?;
        // Some Muse outputs repeat an unnamespaced function as f.f. An exact
        // namespace match always wins. Never guess based on the final component.
        let name = if allowed.contains_key(name) {
            name
        } else if let Some((a, b)) = name.split_once('.')
            && a == b
            && allowed.contains_key(a)
        {
            a
        } else {
            ensure!(allowed.is_empty(), "undeclared tool recipient");
            name
        };
        ensure!(valid_function_name(name), "invalid tool recipient");
        if self.tool.registered {
            ensure!(
                self.calls.last().is_some_and(|c| c.name == name),
                "conflicting tool names"
            );
            return Ok(());
        }
        let call = Call {
            name: name.to_owned(),
            id: format!("call_{}", Uuid::new_v4().simple()),
            arguments: String::new(),
        };
        let mut first = call.json();
        first["index"] = json!(self.calls.len());
        self.calls.push(call);
        self.tool.registered = true;
        out.push(json!({"tool_calls":[first]}));
        Ok(())
    }

    fn fragment(&mut self, args: &str, out: &mut Vec<Value>) -> Result<()> {
        ensure!(self.tool.registered, "missing tool name");
        let call = self.calls.last_mut().context("missing tool call")?;
        call.arguments.push_str(args);
        out.push(
            json!({"tool_calls":[{"index":self.calls.len()-1, "function":{"arguments":args}}]}),
        );
        Ok(())
    }

    fn close_args(&mut self, out: &mut Vec<Value>) -> Result<()> {
        self.fragment(if self.tool.keys.is_empty() { "{}" } else { "}" }, out)?;
        self.tool.keys.clear();
        self.tool.registered = false;
        Ok(())
    }

    // ATEM is not XML. Only attributes use HTML entities. Parameter values can
    // contain arbitrary text, raw '<', newlines and shell commands.
    fn atem(&mut self, text: &str, out: &mut Vec<Value>) -> Result<()> {
        const CLOSE: &str = "</atem:parameter>";
        for c in text.chars() {
            if self.tool.stage == Stage::Complete {
                self.header.push(c);
                continue;
            }
            if self.tool.key.is_some() {
                self.tool.buffer.push(c);
                if c == '>' && self.tool.buffer.ends_with(CLOSE) {
                    let key = self.tool.key.take().context("missing ATEM key")?;
                    let mut value = mem::take(&mut self.tool.buffer);
                    value.truncate(value.len() - CLOSE.len());
                    let call = self.calls.last().context("missing tool call")?;
                    let val = argument(&self.schemas[&call.name], &key, &value)?;
                    let sep = if self.tool.keys.is_empty() { '{' } else { ',' };
                    let arg = format!("{sep}{}:{val}", serde_json::to_string(&key)?);
                    ensure!(self.tool.keys.insert(key), "duplicate ATEM parameter");
                    self.fragment(&arg, out)?;
                }
                continue;
            }
            if self.tool.buffer.is_empty() && c.is_whitespace() {
                continue;
            }
            if self.tool.stage == Stage::Start && self.tool.buffer.is_empty() && c == '{' {
                self.tool.stage = Stage::Json;
            }
            self.tool.buffer.push(c);
            if self.tool.stage == Stage::Json || c != '>' {
                continue;
            }
            let tag = mem::take(&mut self.tool.buffer);
            match tag.as_str() {
                "<atem:function_calls>" if self.tool.stage == Stage::Start => {
                    self.tool.wrapped = true;
                    self.tool.stage = Stage::Invoke;
                }
                "</atem:invoke>" if self.tool.stage == Stage::Parameters => {
                    self.close_args(out)?;
                    self.tool.stage = if self.tool.wrapped {
                        Stage::Close
                    } else {
                        Stage::Complete
                    };
                }
                "</atem:function_calls>" if self.tool.stage == Stage::Close => {
                    self.tool.stage = Stage::Complete;
                }
                _ => {
                    let caps = NAMED_TAG.captures(&tag).context("invalid ATEM tag")?;
                    let name = html_escape::decode_html_entities(&caps[2]);
                    if &caps[1] == "invoke" {
                        ensure!(
                            matches!(self.tool.stage, Stage::Start | Stage::Invoke | Stage::Close),
                            "unexpected ATEM invocation"
                        );
                        if self.tool.stage == Stage::Close && !self.parallel {
                            self.done = Some("tool_calls".into());
                            return Ok(());
                        }
                        self.register(&name, out)?;
                        self.tool.stage = Stage::Parameters;
                    } else {
                        if self.tool.stage == Stage::Start {
                            self.tool.stage = Stage::BareParameters;
                        }
                        ensure!(
                            self.tool.registered
                                && matches!(
                                    self.tool.stage,
                                    Stage::Parameters | Stage::BareParameters
                                ),
                            "unexpected ATEM parameter"
                        );
                        self.tool.key = Some(name.into_owned());
                    }
                }
            }
        }
        Ok(())
    }

    fn end_tool(&mut self, truncated: bool, out: &mut Vec<Value>) -> Result<()> {
        if !truncated {
            ensure!(
                self.header.trim().is_empty(),
                "unexpected text after ATEM invocation"
            );
            ensure!(self.tool.key.is_none(), "unclosed ATEM parameter");
            ensure!(
                self.tool.stage == Stage::Json || self.tool.buffer.is_empty(),
                "invalid tool body"
            );
            ensure!(
                matches!(
                    self.tool.stage,
                    Stage::Complete | Stage::BareParameters | Stage::Start | Stage::Json
                ),
                "incomplete ATEM invocation"
            );
        }
        self.header.clear();
        if self.tool.stage == Stage::Json {
            let args = mem::take(&mut self.tool.buffer);
            // Stage::Json starts only on '{'. Validate the object, but emit
            // the original text so numeric literals never round-trip via f64.
            if validate_generated_json(args.as_bytes()).is_ok() {
                self.fragment(args.trim(), out)?;
            } else if truncated {
                self.fragment(&args, out)?;
            } else {
                bail!("invalid tool arguments");
            }
        } else if self.tool.registered && truncated {
            // A length cutoff must not turn a partial call into an executable
            // empty object. Keep a JSON prefix until the invocation has closed.
            if let Some(key) = self.tool.key.take() {
                let sep = if self.tool.keys.is_empty() { '{' } else { ',' };
                let key = serde_json::to_string(&key)?;
                let value = serde_json::to_string(&self.tool.buffer)?;
                self.fragment(&format!("{sep}{key}:{value}"), out)?;
            }
        } else if self.tool.registered {
            self.close_args(out)?;
        } else if !truncated {
            ensure!(
                self.tool.stage == Stage::Complete,
                "missing tool invocation"
            );
        }
        self.tool = Tool::default();
        Ok(())
    }

    fn emit(&mut self, text: &str, out: &mut Vec<Value>) {
        if text.is_empty() {
            return;
        }
        if self.channel == Channel::Reasoning {
            self.reasoning.push_str(text);
            out.push(json!({"reasoning_content":text}));
            return;
        }
        self.content.push_str(text);
        out.push(match self.channel {
            Channel::Text => json!({"text":text}),
            Channel::Commentary => json!({"content":text,"phase":"commentary"}),
            _ => json!({"content":text}),
        });
    }

    fn accept(&mut self, text: &str, out: &mut Vec<Value>) -> Result<()> {
        match self.channel {
            Channel::Tool => return self.atem(text, out),
            Channel::Text => self.body(text, out),
            Channel::Header => self.header.push_str(text),
            _ => {
                self.header.push_str(text);
                let mut text = mem::take(&mut self.header);
                if let Some(m) = NEXT_HEADER.find(&text) {
                    self.header = text.split_off(m.start());
                }
                self.body(&text, out);
            }
        }
        Ok(())
    }

    fn body(&mut self, text: &str, out: &mut Vec<Value>) {
        if self.stops.is_empty() || !self.is_content() {
            self.emit(text, out);
            return;
        }
        let offset = self.pending.len();
        self.pending.push_str(text);
        let mut hold = 0;
        let mut cut = self.pending.len();
        for stop in &mut self.stops {
            if let Some(i) = text.bytes().position(|byte| stop.advance(byte)) {
                cut = cut.min(offset + i + 1 - stop.bytes.len());
            }
            hold = hold.max(stop.matched);
        }
        if cut < self.pending.len() {
            self.pending.truncate(cut);
            self.emit_pending(out);
            self.stop("stop");
            return;
        }
        let n = self.pending.len() - hold;
        if n > 0 {
            let other = self.pending.split_off(n);
            self.emit_pending(out);
            self.pending = other;
        }
    }

    fn emit_pending(&mut self, out: &mut Vec<Value>) {
        let text = mem::take(&mut self.pending);
        self.emit(&text, out);
    }

    fn flush(&mut self, truncated: bool, out: &mut Vec<Value>) -> Result<()> {
        if !self.tail.is_empty() {
            self.tail.clear();
            self.accept("\u{fffd}", out)?;
        }
        match self.channel {
            Channel::Tool => self.end_tool(truncated, out)?,
            Channel::Header => self.header.clear(),
            _ => {
                let remainder = mem::take(&mut self.header);
                if self.done.is_none() {
                    self.body(&remainder, out);
                    self.emit_pending(out);
                }
            }
        }
        if self.channel != Channel::Text {
            self.channel = Channel::Header;
        }
        self.header_tokens.clear();
        for stop in &mut self.stops {
            stop.matched = 0;
        }
        Ok(())
    }

    fn stop(&mut self, reason: &str) {
        self.done = Some(
            if reason == "stop" && !self.calls.is_empty() {
                "tool_calls"
            } else {
                reason
            }
            .into(),
        );
    }

    pub fn finish(&mut self, reason: &str) -> Result<Vec<Value>> {
        let mut out = Vec::new();
        if self.done.is_none() {
            self.flush(reason == "length", &mut out)?;
            if self.done.is_none() {
                self.stop(reason);
            }
        }
        Ok(out)
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<Value>> {
        let Step { closed, current } = self.step_items(token)?;
        if let Some(mut tail) = closed {
            tail.extend(current);
            return Ok(tail);
        }
        Ok(current)
    }

    pub(crate) fn step_items(&mut self, token: u32) -> Result<Step> {
        let mut out = Step::default();
        if self.done.is_some() {
            return Ok(out);
        }
        if matches!(token, END | EOT) {
            out.current = self.finish("stop")?;
            return Ok(out);
        }
        if self.channel != Channel::Text && matches!(token, EOM | START | MESSAGE) {
            let header = if token == MESSAGE
                && (self.channel == Channel::Header || self.header.trim_start().starts_with("to="))
            {
                mem::take(&mut self.header)
            } else {
                String::new()
            };
            if self.channel == Channel::Tool && !self.parallel {
                out.current = self.finish("stop")?;
                return Ok(out);
            }
            // For an implicit switch out of reasoning, exclude only whole
            // tokens in the confirmed header. Count a mixed token as reasoning.
            if self.channel == Channel::Reasoning && !header.is_empty() {
                let mut remaining = header.len();
                for &n in self.header_tokens.iter().rev() {
                    if n > remaining {
                        break;
                    }
                    remaining -= n;
                    self.reasoning_tokens -= 1;
                }
            }
            self.flush(false, out.closed.insert(Vec::new()))?;
            if token == MESSAGE && self.done.is_none() {
                self.begin(&header, &mut out.current)?;
            }
            return Ok(out);
        }
        let bytes = token_bytes(self.tok, token)?;
        let n = bytes.len();
        let text = decode(&mut self.tail, bytes);
        if !text.is_empty() {
            self.accept(&text, &mut out.current)?;
        }
        if self.channel == Channel::Reasoning {
            self.reasoning_tokens += 1;
            // A possible next recipient is a bounded ASCII suffix. Keep its
            // actual token widths, since encoding that suffix again can merge.
            if self.header.is_empty() || !self.tail.is_empty() {
                self.header_tokens.clear();
            } else {
                self.header_tokens.push_back(n);
                while self.header_tokens.len() > self.header.len() {
                    self.header_tokens.pop_front();
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        AddedToken,
        models::bpe::{BPE, Vocab},
        pre_tokenizers::byte_level::ByteLevel,
    };

    // No model assets required. With no merges every non-ASCII code point and
    // every ATEM tag spans multiple tokens, including all delimiter boundaries.
    static BYTE_TOK: LazyLock<Tokenizer> = LazyLock::new(|| {
        let mut vocab: Vocab = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let markers = [
            ("<|start|>", START),
            ("<|message|>", MESSAGE),
            ("<|eom|>", EOM),
            ("<|eot|>", EOT),
            ("<|end_of_text|>", END),
        ];
        for (s, id) in markers {
            vocab.insert(s.into(), id);
        }
        let mut tok = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        tok.with_decoder(Some(ByteLevel::default()));
        tok.add_special_tokens(markers.map(|(s, _)| AddedToken::from(s, true)))
            .unwrap();
        tok
    });

    fn run(c: &mut Channels<'_>, text: &str) -> Result<Vec<Value>> {
        let mut out = vec![];
        for &id in c.tok.encode(text, false).unwrap().get_ids() {
            out.extend(c.step(id)?);
            if c.done().is_some() {
                break;
            }
        }
        out.extend(c.finish("length")?);
        assert!(c.step(EOT)?.is_empty());
        let msg = c.message();
        for k in ["text", "content", "reasoning_content"] {
            let full = if k == "text" {
                &msg[k]
            } else {
                &msg["message"][k]
            };
            let joined: String = out.iter().filter_map(|e| e[k].as_str()).collect();
            assert_eq!(joined, full.as_str().unwrap_or_default());
        }
        for (i, call) in msg["message"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let parts: Vec<_> = out
                .iter()
                .map(|e| &e["tool_calls"][0])
                .filter(|p| p["index"] == i)
                .collect();
            assert_eq!(parts[0]["id"], call["id"]);
            assert_eq!(parts[0]["function"]["name"], call["function"]["name"]);
            let args: String = parts
                .iter()
                .map(|p| p["function"]["arguments"].as_str().unwrap())
                .collect();
            assert_eq!(args, call["function"]["arguments"]);
        }
        Ok(out)
    }

    fn channel(schemas: Value, stops: &[&str]) -> Channels<'static> {
        Channels::new(
            &BYTE_TOK,
            true,
            schemas,
            stops.iter().map(|s| s.to_string()).collect(),
        )
    }

    const CHAT: &str = concat!(
        " to=self<|message|>plan\n\nmore<|eom|><|start|>assistant to=commentary<|message|>中🌍",
        "<|eom|><|start|>assistant to=user<|message|>final二 three 🌍1234<|eot|>"
    );

    #[test]
    fn chat_stop_reasoning_and_eom() {
        let mut c = channel(json!({}), &["\n\n", "二 three 🌍", "4"]);
        let out = run(&mut c, CHAT).unwrap();
        assert_eq!(c.done(), Some("stop"));
        assert_eq!(c.reasoning_tokens(), "plan\n\nmore".len());
        assert_eq!(
            c.message()["message"],
            json!({"role":"assistant", "content":"中🌍final", "reasoning_content":"plan\n\nmore"})
        );
        let commentary: String = out
            .iter()
            .filter(|e| e["phase"] == "commentary")
            .filter_map(|e| e["content"].as_str())
            .collect();
        assert_eq!(commentary, "中🌍");
        let mut c = channel(json!({}), &["path"]);
        run(
            &mut c,
            " to=self<|message|>private to=user<|message|>text to=foo pat",
        )
        .unwrap();
        assert_eq!(c.done(), Some("length"));
        assert_eq!(c.message()["message"]["content"], "text to=foo pat");
        assert_eq!(c.message()["message"]["reasoning_content"], "private");
        assert_eq!(c.reasoning_tokens(), "private".len());
        let mut c = channel(json!({}), &[]);
        run(&mut c, " to=self<|message|>literal to=user<|eom|>").unwrap();
        assert_eq!(c.reasoning_tokens(), "literal to=user".len());
    }

    #[test]
    fn raw_and_partial_utf8() {
        let mut c = Channels::new(&BYTE_TOK, false, json!({}), vec!["aaab".into()]);
        run(&mut c, "x<|eom|>�aaaaab end").unwrap();
        assert_eq!(c.message(), json!({"text":"x<|eom|>�aa"}));
        assert_eq!(c.done(), Some("stop"));
        let first = BYTE_TOK.encode("🌍", false).unwrap().get_ids()[0];
        let mut c = Channels::new(&BYTE_TOK, false, json!({}), vec![]);
        assert!(c.step(first).unwrap().is_empty());
        assert_eq!(c.step(END).unwrap(), [json!({"text":"�"})]);
        assert_eq!(c.message(), json!({"text":"�"}));
        let mut c = channel(json!({}), &[]);
        run(&mut c, "<|message|>literal �<|end_of_text|>").unwrap();
        assert_eq!(c.message()["message"]["content"], "literal �");
    }

    #[test]
    fn stops_do_not_match_headers_or_cross_messages() {
        let mut c = channel(json!({}), &["to=", "abcd"]);
        run(
            &mut c,
            " to=commentary<|message|>ab to=user<|message|>cd to=end",
        )
        .unwrap();
        assert_eq!(c.done(), Some("stop"));
        assert_eq!(c.message()["message"]["content"], "abcd ");
        let mut c = channel(json!({}), &["abc"]);
        run(&mut c, "<|message|>ab<|eom|><|start|>assistant<|message|>c").unwrap();
        assert_eq!(c.done(), Some("length"));
        assert_eq!(c.message()["message"]["content"], "abc");
    }

    const TOOLS: &str = concat!(
        " to=mcp:read<|message|><atem:function_calls>\n<atem:invoke name=\"mcp:read\">\n",
        "<atem:parameter name=\"opt\">123</atem:parameter>\n",
        "<atem:parameter name=\"empty\">null</atem:parameter>\n",
        "<atem:parameter name=\"a&amp;b&quot;\"> \"x\"\n中🌍 &amp; <> </atem:parameter>\n",
        "<atem:parameter name=\"items\">[1,true,{\"a\":null}]</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant ",
        "to=tool<|message|><atem:function_calls><atem:invoke name=\"ns.ping\"></atem:invoke>",
        "</atem:function_calls><|eot|>"
    );

    fn schemas() -> Value {
        json!({"mcp:read":{
            "$defs":{"opt":{"anyOf":[{"type":"string"},{"type":"null"}]},
                     "values":{"properties":{"opt":{"$ref":"#/$defs/opt"},"empty":{"oneOf":[{"type":"string"},{"type":"null"}]}}}},
            "allOf":[{"$ref":"#/$defs/values"},{"$ref":"#"}]
        }, "ns.ping":{}})
    }

    #[test]
    fn typed_parallel_atem_and_call_ids() {
        let mut c = channel(schemas(), &["123"]);
        run(&mut c, TOOLS).unwrap();
        let msg = c.message();
        let calls = msg["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(msg["message"]["content"].is_null());
        assert_eq!(c.done(), Some("tool_calls"));
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        assert_eq!(
            calls[1]["function"],
            json!({"name":"ns.ping", "arguments":"{}"})
        );
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(
            args,
            json!({"opt":"123", "empty":null, "a&b\"":" \"x\"\n中🌍 &amp; <> ", "items":[1,true,{"a":null}]})
        );
        let mut c = channel(schemas(), &[]);
        c.set_parallel(false);
        run(&mut c, TOOLS).unwrap();
        assert_eq!(
            c.message()["message"]["tool_calls"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn multiple_invocations_and_json() {
        let mut c = channel(json!({"f":{}, "ns.f":{}}), &[]);
        run(
            &mut c,
            concat!(
                " to=f.f<|message|><atem:function_calls><atem:invoke name=\"f\"></atem:invoke>",
                "<atem:invoke name=\"ns.f\"></atem:invoke></atem:function_calls>",
                " to=f<|message|>{\"id\":18446744073709551617}<|eot|>"
            ),
        )
        .unwrap();
        let msg = c.message();
        let calls = msg["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0]["function"]["name"], "f");
        assert_eq!(calls[1]["function"]["name"], "ns.f");
        assert_eq!(
            calls[2]["function"]["arguments"],
            r#"{"id":18446744073709551617}"#
        );
    }

    #[test]
    fn atem_preserves_numeric_literals_without_coercion() {
        let mut c = channel(json!({"f":{"properties":{"id":{"type":"integer"}}}}), &[]);
        run(
            &mut c,
            concat!(
                " to=f<|message|><atem:invoke name=\"f\">",
                "<atem:parameter name=\"id\">18446744073709551617</atem:parameter>",
                "<atem:parameter name=\"list\">[-9223372036854775809,1.2300e-4]</atem:parameter>",
                "</atem:invoke><|eot|>"
            ),
        )
        .unwrap();
        let msg = c.message();
        assert_eq!(
            msg["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"id":18446744073709551617,"list":[-9223372036854775809,1.2300e-4]}"#
        );
    }

    #[test]
    fn absent_tools_leave_visible_literals_intact_and_disable_new_calls() {
        for mut body in [
            json!({}),
            json!({"tools":[]}),
            json!({"tool_choice":"auto"}),
            json!({"tools":[{"type":"function","name":"read"}],"tool_choice":"none"}),
        ] {
            body["messages"] = json!([
                {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"read","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"a","content":"ok"},
                {"role":"user","content":"show the syntax"}
            ]);
            let schemas = crate::request::normalize(body, true, "off")
                .unwrap()
                .schemas;
            let mut c = channel(schemas.clone(), &[]);
            let literal = r#"to=read <atem:invoke name="read"></atem:invoke>"#;
            run(&mut c, &format!(" to=user<|message|>{literal}<|eot|>")).unwrap();
            assert_eq!(c.message()["message"]["content"], literal);
            assert!(c.message()["message"]["tool_calls"].is_null());
            let mut c = channel(schemas, &[]);
            assert!(run(&mut c, " to=read<|message|>{}<|eot|>").is_err());
            assert!(c.message()["message"]["tool_calls"].is_null());
        }
    }

    #[test]
    fn reject_malformed_or_disallowed_tools() {
        for text in [
            " to=bad.f<|message|>{}",
            " to=f<|message|><atem:invoke name=\"g\"></atem:invoke>",
            " to=f<|message|><atem:parameter name=\"x\">a</atem:parameter><atem:parameter name=\"x\">b</atem:parameter>",
            " to=f<|message|><atem:parameter name=\"a\">lost",
            " to=f<|message|>{not-json}",
            " to=f<|message|>{\"a\":1,\"a\":2}",
            " to=f<|message|><atem:parameter name=\"x\">[{\"a\":1,\"a\":2}]</atem:parameter>",
            " to=f<|message|><atem:function_calls></atem:function_calls>",
        ] {
            let mut c = channel(json!({"f":{}, "g":{}}), &[]);
            assert!(run(&mut c, &format!("{text}<|eot|>")).is_err());
        }
        let mut c = channel(Value::Null, &[]);
        assert!(run(&mut c, " to=f<|message|>{}<|eot|>").is_err());
    }

    #[test]
    fn length_does_not_complete_a_partial_tool_call() {
        let mut c = channel(json!({}), &[]);
        run(&mut c, " to=f<|message|><atem:parameter name=\"a\">cut").unwrap();
        assert_eq!(c.done(), Some("length"));
        let result = c.message();
        let args = &result["message"]["tool_calls"][0]["function"]["arguments"];
        assert_eq!(args, r#"{"a":"cut""#);
        assert!(validate_generated_json(args.as_str().unwrap().as_bytes()).is_err());
    }

    #[test]
    #[ignore = "requires KOTOWARI_MODEL_DIR with the release tokenizer"]
    fn release_tokenizer() {
        let dir = std::path::PathBuf::from(std::env::var_os("KOTOWARI_MODEL_DIR").unwrap());
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let ids: Vec<_> = (0..crate::VOCAB as u32).collect();
        for chunk in ids.chunks(512) {
            let (mut tail, mut text) = (vec![], String::new());
            for &id in chunk {
                text.push_str(&decode(&mut tail, token_bytes(&tok, id).unwrap()));
            }
            text.push_str(&String::from_utf8_lossy(&tail));
            assert_eq!(text, tok.decode(chunk, false).unwrap());
        }
        let mut c = Channels::new(&tok, true, schemas(), vec!["二 three 🌍".into()]);
        run(&mut c, CHAT).unwrap();
        assert_eq!(c.message()["message"]["content"], "中🌍final");
        let mut c = Channels::new(&tok, true, schemas(), vec![]);
        run(&mut c, TOOLS).unwrap();
        assert_eq!(c.done(), Some("tool_calls"));
    }
}
