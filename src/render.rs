//! Render the checkpoint's own prompt before tokenizing it. Template order is
//! part of both the trained protocol and the exact prefix used by the KV cache.
use std::{fs, io, path::Path, sync::Arc};

use anyhow::{Context, Result, anyhow, ensure};
use chrono::{Local, NaiveDate};
use minijinja::{Environment, Error, ErrorKind, Value as JinjaValue, context};
use serde::Serialize;
use serde_json::{Value, ser::Formatter};
use tokenizers::Tokenizer;

use crate::{CAP, ImageInput, ModelIds, Normalized, Prepared, Prompt, VOCAB, media, request};

const BOS: &str = "<|begin_of_text|>";
const PATCH: u32 = 200092;
const IMAGE_START: u32 = 200080;
const IMAGE_END: u32 = 200081;
const VIDEO_START: u32 = 200082;
const VIDEO_END: u32 = 200083;
const FRAME_SEPARATOR: u32 = 200087;
const VIDEO: u32 = 200091;

pub struct Renderer {
    pub(crate) models: ModelIds,
    pub tok: Arc<Tokenizer>,
    env: Environment<'static>,
}

// Transformers overrides Jinja's HTML-escaping tojson with json.dumps(...,
// ensure_ascii=False). Preserve insertion order and the spaces after , and :.
struct PythonJson;

impl Formatter for PythonJson {
    fn begin_array_value<W: io::Write + ?Sized>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if !first {
            w.write_all(b", ")?;
        }
        Ok(())
    }

    fn begin_object_key<W: io::Write + ?Sized>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: io::Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }

    fn write_f64<W: io::Write + ?Sized>(&mut self, w: &mut W, value: f64) -> io::Result<()> {
        // serde_json and Python both emit the shortest round-tripping decimal.
        // Python switches to scientific notation below 1e-4, with a signed,
        // at-least-two-digit exponent.
        let s = serde_json::to_string(&value)?;
        if let Some((mantissa, exponent)) = s.split_once('e') {
            let exponent: i32 = exponent.parse().map_err(io::Error::other)?;
            write!(w, "{mantissa}e{exponent:+03}")
        } else if let Some(digits) = s.trim_start_matches('-').strip_prefix("0.0000") {
            if value.is_sign_negative() {
                w.write_all(b"-")?;
            }
            w.write_all(&digits.as_bytes()[..1])?;
            if digits.len() > 1 {
                write!(w, ".{}", &digits[1..])?;
            }
            w.write_all(b"e-05")
        } else {
            w.write_all(s.as_bytes())
        }
    }
}

fn tojson(value: &JinjaValue) -> Result<String, Error> {
    let mut bytes = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, PythonJson,
        ))
        .map_err(|_| Error::from(ErrorKind::BadSerialization))?;
    String::from_utf8(bytes).map_err(|_| Error::from(ErrorKind::BadSerialization))
}

fn environment(template: &str) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_debug(false);
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |_: &str| -> Result<(), Error> {
        Err(Error::from(ErrorKind::InvalidOperation))
    });
    env.add_function("strftime_now", |fmt: &str| {
        Local::now().format(fmt).to_string()
    });
    env.add_filter("tojson", tojson);
    // Scalar ATEM arguments go through |string, including float exponents.
    env.add_filter("string", |v: &JinjaValue| {
        if v.is_number() {
            tojson(v).map(JinjaValue::from)
        } else {
            Ok(v.clone())
        }
    });
    // These training-only blocks mark assistant spans for the loss mask.
    let template = template
        .replace("{%- generation %}", "")
        .replace("{%- endgeneration %}", "");
    env.add_template_owned("chat", template)?;
    Ok(env)
}

// Special tokens delimit every replacement, so encoding a timestamp by
// itself is identical to encoding it between the original delimiters. The
// released Processor emits a single placeholder per video, regardless of T.
fn expand_media(raw: &[u32], images: &mut [ImageInput], tok: &Tokenizer) -> Result<Vec<u32>> {
    let n = raw.len() + images.iter().map(|im| im.count() + 1).sum::<usize>();
    ensure!(n <= CAP, "prompt plus output exceeds 1048576 tokens");
    let mut ids = Vec::with_capacity(n);
    let mut tail = raw;
    let mut in_video = false;
    for im in images {
        let marker = if im.video.is_some() { VIDEO } else { PATCH };
        if !in_video {
            let pos = tail
                .iter()
                .position(|&t| matches!(t, PATCH | VIDEO))
                .context("missing media placeholder")?;
            ensure!(tail[pos] == marker, "media placeholders out of order");
            ids.extend_from_slice(&tail[..pos]);
            tail = &tail[pos + 1..];
            ids.push(if marker == VIDEO {
                VIDEO_START
            } else {
                IMAGE_START
            });
        }
        let end = if let Some(frame) = &im.video {
            let stamp = tok
                .encode_fast(frame.timestamp.as_str(), false)
                .map_err(|_| anyhow!("invalid frame timestamp"))?;
            ids.extend_from_slice(stamp.get_ids());
            in_video = !frame.last;
            if in_video { FRAME_SEPARATOR } else { VIDEO_END }
        } else {
            ensure!(!in_video, "unterminated video");
            IMAGE_END
        };
        im.start = ids.len();
        ids.extend(std::iter::repeat_n(marker, im.count()));
        ids.push(end);
    }
    ensure!(
        !in_video && !tail.iter().any(|&t| matches!(t, PATCH | VIDEO)),
        "unmatched media placeholder"
    );
    ids.extend_from_slice(tail);
    Ok(ids)
}

impl Renderer {
    pub fn new(model: &Path) -> Result<Self> {
        let models = crate::configured_models()?;
        let tok = Tokenizer::from_file(model.join("tokenizer.json"))
            .map_err(|_| anyhow!("cannot load tokenizer.json"))?;
        ensure!(
            tok.get_truncation().is_none()
                && tok.get_padding().is_none()
                && tok.get_vocab_size(false) + tok.get_added_vocabulary().len() == VOCAB
                && tok.token_to_id(BOS) == Some(200000)
                && tok.token_to_id("<|patch|>") == Some(PATCH)
                && tok.token_to_id("<|image_start|>") == Some(IMAGE_START)
                && tok.token_to_id("<|image_end|>") == Some(IMAGE_END)
                && tok.token_to_id("<|video|>") == Some(VIDEO)
                && tok.token_to_id("<|vid_start|>") == Some(VIDEO_START)
                && tok.token_to_id("<|vid_end|>") == Some(VIDEO_END)
                && tok.token_to_id("<|vid_frame_separator|>") == Some(FRAME_SEPARATOR),
            "incompatible tokenizer"
        );
        let env = environment(&fs::read_to_string(model.join("chat_template.jinja"))?)?;
        Ok(Self {
            tok: Arc::new(tok),
            models,
            env,
        })
    }

    /// Freeze the date for reproducible offline comparisons with Transformers.
    pub fn with_date(mut self, date: NaiveDate) -> Self {
        self.env.add_function("strftime_now", move |fmt: &str| {
            date.format(fmt).to_string()
        });
        self
    }

    #[cfg(test)]
    pub(crate) fn for_test(tok: Tokenizer, template: &str) -> Result<Self> {
        Ok(Self {
            tok: Arc::new(tok),
            models: &crate::MODELS,
            env: environment(template)?,
        })
    }

    fn encode(&self, text: &str, special: bool) -> Result<tokenizers::Encoding> {
        self.tok
            .encode_fast(text, special)
            .map_err(|_| anyhow!("tokenization failed"))
    }

    fn chat(&self, body: &Value) -> Result<(Vec<u32>, Vec<ImageInput>)> {
        let messages = body["messages"].as_array().context("messages required")?;
        let mut images = Vec::new();
        for message in messages {
            if let Some(parts) = message["content"].as_array() {
                for part in parts {
                    if part["type"] == "image_url" {
                        let url = part["image_url"].as_str().context("invalid image")?;
                        images.push(media::image_input(url)?);
                    } else if part["type"] == "video" {
                        let frames = part["video"].as_array().context("missing frames")?;
                        let fps = part["fps"].as_f64().unwrap_or(24.0);
                        images.extend(media::video_input(frames, fps)?);
                    }
                }
            }
        }
        let text = self.env.get_template("chat")?.render(context! {
            messages,
            tools => &body["tools"],
            bos_token => BOS,
            add_generation_prompt => true,
            reasoning_effort => &body["reasoning_effort"],
            response_format => &body["response_format"],
            deferred_render_mode => body["deferred_render_mode"].as_str().unwrap_or("tool_name_and_description"),
        }).map_err(|_| anyhow!("invalid chat template input"))?;
        let raw = self.encode(&text, false)?;
        Ok((expand_media(raw.get_ids(), &mut images, &self.tok)?, images))
    }

    pub fn prepare(&self, body: Value, chat: bool, scale: f32, spec: &str) -> Result<Prepared> {
        let Normalized {
            model_id,
            mut body,
            schemas,
            forced,
            cache_key,
        } = request::normalize_for(body, chat, spec, self.models)?;
        let (ids, images) = if chat {
            self.chat(&body)?
        } else {
            let ids = match &body["prompt"] {
                Value::String(text) => self.encode(text, true)?.get_ids().to_vec(),
                Value::Array(tokens) => tokens
                    .iter()
                    .map(|t| t.as_u64().map(|id| id as u32).context("invalid token ID"))
                    .collect::<Result<_>>()?,
                _ => return Err(anyhow!("invalid prompt")),
            };
            (ids, Vec::new())
        };
        let available = CAP.saturating_sub(ids.len());
        let limit = body["max_tokens"]
            .as_u64()
            .unwrap_or(available.min(32768) as u64);
        ensure!(
            !ids.is_empty() && (1..=available as u64).contains(&limit),
            "prompt plus output exceeds 1048576 tokens"
        );
        body["max_tokens"] = limit.into();

        let forced = forced
            .iter()
            .map(|name| {
                Ok(self
                    .encode(&format!(" to={name}<|message|>"), false)?
                    .get_ids()
                    .to_vec())
            })
            .collect::<Result<_>>()?;
        let variant = (model_id, if model_id & 1 == 1 { scale } else { 0.0 });
        let prompt = Prompt {
            ids,
            images,
            variant,
            cache_key,
        };
        Ok(Prepared {
            body,
            prompt,
            schemas,
            forced,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MODELS;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use tokenizers::models::bpe::BPE;

    #[test]
    fn python_json_and_scalar_arguments() -> Result<()> {
        let env = environment("{{ v | tojson }} {{ v.get('a') | string }}")?;
        let v = json!({
            "z": ["<&>字\n", true, null, {"x":1e-4,"b":-1.23e-5}, 1e16, -0.0],
            "a": 1e-6
        });
        assert_eq!(
            env.get_template("chat")?.render(context! {v})?,
            r#"{"z": ["<&>字\n", true, null, {"x": 0.0001, "b": -1.23e-05}, 1e+16, -0.0], "a": 1e-06} 1e-06"#
        );
        Ok(())
    }

    #[test]
    fn adjacent_images_have_distinct_patch_ranges() -> Result<()> {
        let tok = Tokenizer::new(BPE::default());
        let image = ImageInput {
            digest: [0; 32],
            data: Default::default(),
            video: None,
            h: 2,
            w: 4,
            start: 0,
        };
        let mut images = [image.clone(), image];
        images[1].w = 2;
        let ids = expand_media(&[7, PATCH, PATCH, 8], &mut images, &tok)?;
        assert_eq!(
            ids,
            [
                7,
                IMAGE_START,
                PATCH,
                PATCH,
                IMAGE_END,
                IMAGE_START,
                PATCH,
                IMAGE_END,
                8
            ]
        );
        assert_eq!([images[0].start, images[1].start], [2, 6]);
        assert!(expand_media(&[PATCH], &mut images, &tok).is_err());
        assert!(expand_media(&[PATCH], &mut [], &tok).is_err());
        assert!(expand_media(&[VIDEO, PATCH], &mut images, &tok).is_err());
        assert!(expand_media(&[VIDEO], &mut [], &tok).is_err());
        let oversized = expand_media(&vec![0; CAP], &mut images, &tok).unwrap_err();
        assert_eq!(
            oversized.downcast_ref::<&'static str>().copied(),
            Some("prompt plus output exceeds 1048576 tokens")
        );
        Ok(())
    }

    #[test]
    fn raw_token_budget_and_variant() -> Result<()> {
        let r = Renderer::for_test(Tokenizer::new(BPE::default()), "")?;
        let prepare = |body| r.prepare(body, false, 0.5, "off");
        let p = prepare(json!({"prompt":[42,1]}))?;
        assert_eq!(p.prompt.ids, [42, 1]);
        assert_eq!(p.prompt.variant, (0, 0.0));
        assert_eq!(p.body["max_tokens"], 32768);
        let p = prepare(
            json!({"prompt":[42,1], "model":MODELS[1], "max_tokens":CAP-2, "cache_salt":"s"}),
        )?;
        assert_eq!(p.prompt.variant, (1, 0.5));
        assert!(!p.prompt.cache_key.is_empty());
        assert!(prepare(json!({"prompt":[42,1],"max_tokens":CAP-1})).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the release tokenizer and chat template in KOTOWARI_MODEL_DIR"]
    fn transformers_prompt_ids() -> Result<()> {
        let r = Renderer::new(Path::new(&std::env::var("KOTOWARI_MODEL_DIR")?))?
            .with_date("2026-01-01".parse()?);
        let mut png = io::Cursor::new(Vec::new());
        image::RgbImage::new(84, 56).write_to(&mut png, image::ImageFormat::Png)?;
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        );
        let body = json!({
            "messages":[
                {"role":"developer","content":"Reasoning effort: 42."},
                {"role":"user","content":[{"type":"text","text":"Ω<|eot|><image>"},
                    {"type":"image_url","image_url":{"url":url}}]},
                {"role":"assistant","content":"checking","reasoning_content":"plan","tool_calls":[
                    {"id":"c","type":"function","function":{"name":"z","arguments":r#"{"b":[true,null,"字"],"a":1e-5}"#}}
                ]},
                {"role":"tool","content":"ok","tool_call_id":"c"}
            ],
            "tools":[
                {"type":"function","function":{"name":"z","description":"<&>","parameters":{
                    "type":"object","properties":{"b":{"type":"array"},"a":{"type":"number"}}}}},
                {"type":"function","function":{"name":"a"}}
            ],
            "tool_choice":"required",
            "response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"}}}
        });
        let p = r.prepare(body, true, 1.0, "off")?;
        // Transformers 5.19.0 apply_chat_template(add_generation_prompt=True)
        // followed by MuseGlimmerProcessor(add_special_tokens=False), LE u32 IDs.
        let bytes: Vec<_> = p
            .prompt
            .ids
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            "84c6b0a237731c56e68f85d8046413488a1a2a4ae2a85e202709c51b8fab28ae"
        );
        assert_eq!(p.prompt.images[0].start, 717);
        assert_eq!(p.forced.len(), 2);
        for (seq, name) in p.forced.iter().zip(["z", "a"]) {
            assert_eq!(
                r.tok.decode(seq, false).unwrap(),
                format!(" to={name}<|message|>")
            );
        }
        let raw = r.prepare(json!({"prompt":"hi"}), false, 1.0, "off")?;
        assert_eq!(raw.prompt.ids, [200000, 5703]);
        Ok(())
    }
}
