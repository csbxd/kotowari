//! Attribute probabilities once, even when a decoder holds back split UTF-8,
//! a possible recipient header, or the prefix of a stop string.
use std::collections::{BTreeMap, VecDeque};

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::{Token, channels::token_bytes};

// Keep typed entries for long non-streamed completions. A JSON tree with a
// Value per byte and a map per alternative would dwarf the response itself.
#[derive(Serialize)]
pub(super) struct Entry {
    token: String,
    bytes: Vec<u8>,
    logprob: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<Vec<Entry>>,
}

impl Entry {
    fn new(bytes: Vec<u8>, logprob: f64) -> Self {
        Self {
            token: String::from_utf8_lossy(&bytes).into_owned(),
            bytes,
            logprob,
            top_logprobs: None,
        }
    }
}

#[derive(Default, Serialize)]
#[serde(untagged)]
pub(super) enum Scores {
    #[default]
    Empty,
    Content {
        content: Vec<Entry>,
    },
    Text {
        tokens: Vec<String>,
        token_logprobs: Vec<f64>,
        top_logprobs: Vec<BTreeMap<String, f64>>,
        text_offset: Vec<usize>,
    },
}

pub(super) struct Logprobs {
    legacy: bool,
    chat: bool,
    top: usize,
    pending: VecDeque<Vec<(u32, f64)>>,
    ready: Scores,
    visible: usize,
    continuations: usize,
    pub(super) offset: usize,
}

impl Logprobs {
    pub(super) fn new(body: &Value, chat: bool) -> Self {
        let legacy = body["logprobs"].is_null();
        let key = if legacy {
            "n_probs"
        } else if chat {
            "top_logprobs"
        } else {
            "logprobs"
        };
        Self {
            legacy,
            chat,
            top: body[key].as_u64().unwrap_or_default() as usize,
            pending: VecDeque::new(),
            ready: Scores::Empty,
            visible: 0,
            continuations: 0,
            offset: 0,
        }
    }

    pub(super) fn capture(&mut self, token: Token, user_text: bool) {
        if let Some(probs) = token.probs
            && (self.legacy
                || user_text
                    && !matches!(token.id, 200001 | 200008)
                    && !(self.chat && matches!(token.id, 200007 | 200022 | 200023)))
        {
            self.pending.push_back(probs);
        }
    }

    pub(super) fn boundary(&mut self) {
        if !self.legacy {
            self.pending.clear();
            self.visible = 0;
        }
    }

    pub(super) fn emit(&mut self, tok: &Tokenizer, len: usize) -> Result<()> {
        self.visible += len;
        while let Some(probs) = self.pending.front() {
            let &(id, p) = probs.first().context("missing log probability")?;
            let bytes = token_bytes(tok, id)?;
            // A stop may cut a token in two. Never assign its probability to a fragment.
            if !self.legacy && bytes.len() > self.visible {
                break;
            }
            self.visible = self.visible.saturating_sub(bytes.len());
            let top = probs.iter().skip(1).take(self.top);
            if self.chat || self.legacy {
                let mut item = Entry::new(bytes, p);
                item.top_logprobs = Some(
                    top.map(|&(i, prob)| Ok(Entry::new(token_bytes(tok, i)?, prob)))
                        .collect::<Result<_>>()?,
                );
                if let Scores::Content { content } = &mut self.ready {
                    content.push(item);
                } else {
                    self.ready = Scores::Content {
                        content: vec![item],
                    };
                }
            } else {
                let mut alternatives = BTreeMap::new();
                for &(i, prob) in top {
                    let b = token_bytes(tok, i)?;
                    alternatives
                        .entry(String::from_utf8_lossy(&b).into_owned())
                        .or_insert(prob);
                }
                if matches!(self.ready, Scores::Empty) {
                    self.ready = Scores::Text {
                        tokens: vec![],
                        token_logprobs: vec![],
                        top_logprobs: vec![],
                        text_offset: vec![],
                    };
                }
                if let Scores::Text {
                    tokens,
                    token_logprobs,
                    top_logprobs,
                    text_offset,
                } = &mut self.ready
                {
                    tokens.push(String::from_utf8_lossy(&bytes).into_owned());
                    token_logprobs.push(p);
                    top_logprobs.push(alternatives);
                    text_offset.push(self.offset);
                }
                // Count completed Unicode scalars, so both halves of a split
                // codepoint use the same offset (including the prompt).
                for b in bytes {
                    self.continuations = match b {
                        0x80..=0xbf => self.continuations.saturating_sub(1),
                        0xc2..=0xdf => 1,
                        0xe0..=0xef => 2,
                        0xf0..=0xf4 => 3,
                        _ => 0,
                    };
                    self.offset += usize::from(self.continuations == 0);
                }
            }
            self.pending.pop_front();
        }
        Ok(())
    }

    pub(super) fn take(&mut self) -> Scores {
        std::mem::take(&mut self.ready)
    }
}
