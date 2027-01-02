//! Exclusive, doubly opt-in acceptance of the production Rust ↔ CUDA pipe.
//! Run with KOTOWARI_RUN_GPU_TESTS=1 and an explicit --ignored test filter.
//! Never emit prompt text, generated tokens, raw scores, media or cache keys.

use super::{Slot, empty};
use crate::{MODELS, Prepared, VOCAB, render::Renderer};
use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{Cursor, ErrorKind},
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

const CODE: &str = "def binary_search(arr, target):\n    \"\"\"Return the index of target in sorted arr, or -1 if missing.\"\"\"\n";

struct Trial {
    cached: usize,
    scores: Vec<u8>,
    ids: Vec<u32>,
}

impl Trial {
    fn matches(&self, other: &Self, label: &str) -> Result<()> {
        // Compare the actual bytes, including signed zero. SHA-256 is for reporting only.
        ensure!(
            self.scores == other.scores,
            "{label} changed prefill logits"
        );
        ensure!(self.ids == other.ids, "{label} changed generated IDs");
        Ok(())
    }
}

struct Suite {
    slot: Slot,
    report: Vec<Value>,
}

impl Suite {
    async fn measure(
        &mut self,
        name: &str,
        p: &Prepared,
        cache: bool,
        decode: bool,
    ) -> Result<Trial> {
        let mut params = p.body.clone();
        params["cache_prompt"] = cache.into();
        let prompt = p.prompt.clone();
        let n = prompt.ids.len();
        let start = Instant::now();
        let timing = self.slot.prefill(prompt, &params, &|| false).await?;
        ensure!(
            timing.cache_n + timing.prompt_n == n && (cache || timing.cache_n == 0),
            "{name} invalid prompt accounting"
        );
        let mut scores = vec![0; VOCAB * 4];
        self.slot
            .worker
            .rpc("scores", &[], &mut scores, empty)
            .await?;
        ensure!(
            scores
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&x| f32::from_le_bytes(x).is_finite()),
            "{name} non-finite prefill logits"
        );

        let mut ids = Vec::new();
        let mut first = None;
        let decode_start = Instant::now();
        if decode {
            self.slot
                .generate(
                    n,
                    &params,
                    &p.forced,
                    &mut |token| {
                        first.get_or_insert_with(Instant::now);
                        ids.push(token.id);
                        Ok(true)
                    },
                    &|| false,
                )
                .await?;
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.;
        // The diagnostic scores RPC reads 808,192 bytes between prefill and
        // decode. Report both the production phases and the instrumented wall time.
        let ttft_ms = first.map(|t| timing.prompt_ms + (t - decode_start).as_secs_f64() * 1000.);
        let wall_ms = first.map(|t| (t - start).as_secs_f64() * 1000.);
        ensure!(
            timing.prompt_ms.is_finite()
                && timing.prompt_ms > 0.
                && (!decode
                    || ttft_ms.is_some_and(|ms| ms.is_finite() && ms >= timing.prompt_ms)
                        && wall_ms.is_some_and(|ms| ms.is_finite() && ms > 0.)),
            "{name} missing or invalid timing"
        );
        let id_bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        self.report.push(json!({
            "case": name, "model":params["model"], "scale":p.prompt.variant.1,
            "spec": params["spec"], "cache":cache, "timing":timing,
            "scores_sha256":format!("{:x}", Sha256::digest(&scores)),
            "tokens":ids.len(), "tokens_sha256":decode.then(|| format!("{:x}", Sha256::digest(id_bytes))),
            "ttft_ms":ttft_ms, "instrumented_ttft_ms":wall_ms,
            "decode_ms":decode.then_some(decode_ms)
        }));
        Ok(Trial {
            cached: timing.cache_n,
            scores,
            ids,
        })
    }

    async fn cancellation(&mut self, renderer: &Renderer) -> Result<()> {
        let p = renderer.prepare(
            json!({"prompt": CODE.repeat(224), "max_tokens":8,
            "temperature":0,"seed":393}),
            false,
            1.,
            "dflash",
        )?;
        ensure!(
            p.prompt.ids.len() > 4096 && self.slot.checkpoints.is_empty(),
            "invalid cancellation fixture"
        );
        // A cold raw prefill checks twice before forwarding, then once before
        // each forward and save. Cancel after overwriting the next block, but
        // before saving it. Six acknowledged blocks end at 4096.
        let checks = AtomicUsize::new(0);
        let stop = || checks.fetch_add(1, Ordering::Relaxed) == 15;
        let start = Instant::now();
        let result = self.slot.prefill(p.prompt.clone(), &p.body, &stop).await;
        ensure!(
            result.is_err()
                && checks.load(Ordering::Relaxed) == 16
                && self.slot.checkpoints.last() == Some(&4096)
                && self.slot.pending.is_none()
                && self.slot.is_alive(),
            "cancellation did not retain the valid prefix"
        );
        self.report
            .push(json!({"case":"cancelled", "committed":4096,
            "elapsed_ms":start.elapsed().as_secs_f64()*1000.}));
        let resumed = self.measure("cancel_resume", &p, true, true).await?;
        let cold = self.measure("cancel_cold", &p, false, true).await?;
        ensure!(resumed.cached == 4096, "wrong resume checkpoint");
        resumed.matches(&cold, "resumed request")
    }

    async fn turns(&mut self, renderer: &Renderer) -> Result<()> {
        let text: String = (0..640)
            .map(|i| format!("Item {i}: purple orange pear.\n"))
            .collect();
        for model in MODELS {
            let mut body = json!({"model":model, "temperature":0.8, "top_p":0.9,"top_k":29,
                "min_p":0.025,"seed":393,"max_tokens":32, "reasoning_effort":"low",
                "messages":[{"role":"user","content":format!("{text}Reply only with OK.")}]});
            let chat = |b| renderer.prepare(b, true, 1., "dflash");
            let initial = chat(body.clone())?;
            let seed = self.measure("turn_seed", &initial, true, true).await?;
            ensure!(
                seed.cached == 0 && initial.prompt.ids.len() > 4096,
                "invalid turn fixture"
            );
            body["messages"].as_array_mut().unwrap().extend([
                json!({"role":"assistant","content":"OK"}),
                json!({"role":"user","content":"What fruit is in the last entry?"}),
            ]);
            let next = chat(body.clone())?;
            let appended = self.measure("turn_append", &next, true, true).await?;
            let full = self.measure("turn_repeat", &next, true, true).await?;
            ensure!(
                (2049..next.prompt.ids.len()).contains(&appended.cached)
                    && full.cached == next.prompt.ids.len(),
                "expected a long prefix and a full hit"
            );
            body["messages"][2]["content"] = "Which colors occur in the first entry?".into();
            let edit = chat(body)?;
            let branch = self.measure("turn_edit", &edit, true, true).await?;
            ensure!(
                (2049..edit.prompt.ids.len()).contains(&branch.cached),
                "expected a partial edit hit"
            );
            let edit_cold = self.measure("turn_edit_cold", &edit, false, true).await?;
            let cold = self.measure("turn_append_cold", &next, false, true).await?;
            appended.matches(&cold, "appended turn")?;
            full.matches(&cold, "repeated turn")?;
            branch.matches(&edit_cold, "edited turn")?;
        }
        Ok(())
    }

    async fn namespaces(&mut self, renderer: &Renderer) -> Result<()> {
        let mut reference = Vec::new();
        let mut projected = Vec::new();
        for (name, model, scale, salt, key) in [
            ("plain", MODELS[0], 1., "a", "x"),
            ("salt", MODELS[0], 1., "b", "x"),
            ("key", MODELS[0], 1., "b", "y"),
            ("sp", MODELS[1], 1., "b", "y"),
            ("sp_half", MODELS[1], 0.5, "b", "y"),
            ("sp_zero", MODELS[1], 0., "b", "y"),
            ("plain_again", MODELS[0], 1., "b", "y"),
        ] {
            let p = renderer.prepare(
                json!({"model":model, "prompt":CODE, "cache_salt":salt,
                "prompt_cache_key":key, "max_tokens":1, "seed":393}),
                false,
                scale,
                "off",
            )?;
            let fresh = self.measure(name, &p, true, false).await?;
            let hit = self
                .measure(&format!("{name}_repeat"), &p, true, false)
                .await?;
            ensure!(
                fresh.cached == 0 && hit.cached == p.prompt.ids.len(),
                "{name} namespace leak or false miss"
            );
            hit.matches(&fresh, name)?;
            match name {
                "plain" => reference = fresh.scores,
                "sp" => {
                    ensure!(fresh.scores != reference, "SP projection had no effect");
                    projected = fresh.scores;
                }
                "sp_half" => ensure!(
                    fresh.scores != projected && fresh.scores != reference,
                    "SP scale had no effect"
                ),
                _ => ensure!(
                    fresh.scores == reference,
                    "plain logits changed across namespaces"
                ),
            }
        }
        Ok(())
    }

    async fn coupled(&mut self, renderer: &Renderer) -> Result<()> {
        for (name, seed, temp, k, top_p, min_p, penalty) in [
            ("greedy", 0, 0., 0, 1., 0., 0.),
            ("filters", 393, 0.72, 40, 0.92, 0.02, 0.),
            ("penalties", 42, 1.12, 75, 0.8, 0.005, 0.2),
            ("unbounded_k", 7, 0.9, 0, 1., 0.01, 0.),
            ("single", -1, 0.45, 1, 0.7, 0.05, 0.),
        ] {
            let request = |spec| {
                renderer.prepare(
                    json!({"prompt":CODE, "seed":seed, "max_tokens":96,
                "temperature":temp, "top_k":k, "top_p":top_p, "min_p":min_p,
                "presence_penalty":penalty, "frequency_penalty":-penalty/2., "logprobs":3}),
                    false,
                    1.,
                    spec,
                )
            };
            let serial = self.measure(name, &request("off")?, false, true).await?;
            let speculative = self.measure(name, &request("dflash")?, false, true).await?;
            ensure!(serial.ids.len() > 5, "{name} ended before verification");
            serial.matches(&speculative, name)?;
        }
        Ok(())
    }

    async fn vision(&mut self, renderer: &Renderer) -> Result<()> {
        use image::{
            ExtendedColorType, ImageEncoder,
            codecs::png::{CompressionType, FilterType, PngEncoder},
        };
        let (png, png_origin) = fixture("tests/code.png", ImageFormat::Png)?;
        let (jpeg, jpeg_origin) = fixture("tests/circle.jpg", ImageFormat::Jpeg)?;
        let mut inverted = image::load_from_memory_with_format(&png, ImageFormat::Png)?.into_rgb8();
        let mut repacked = Vec::new();
        PngEncoder::new_with_quality(&mut repacked, CompressionType::Best, FilterType::NoFilter)
            .write_image(
                inverted.as_raw(),
                inverted.width(),
                inverted.height(),
                ExtendedColorType::Rgb8,
            )?;
        ensure!(png != repacked, "re-encoding did not change the fixture");
        image::imageops::invert(&mut inverted);
        let alternate = encode(inverted, ImageFormat::Png)?;
        let request = |mime: &str, data: &[u8], question: &str| {
            let url = format!("data:image/{mime};base64,{}", STANDARD.encode(data));
            renderer.prepare(
                json!({"temperature":0,"seed":393,"max_tokens":8,"reasoning_effort":"low",
                "messages":[{"role":"user","content":[
                    {"type":"image_url","image_url":{"url":url}},
                    {"type":"text","text":question}]}]}),
                true,
                1.,
                "dflash",
            )
        };
        let question = "What is in the picture?";
        let a = request("png", &png, question)?;
        let b = request("png", &alternate, question)?;
        let (im, changed) = (&a.prompt.images[0], &b.prompt.images[0]);
        ensure!(
            a.prompt.ids == b.prompt.ids
                && im.digest != changed.digest
                && (im.start, im.h, im.w) == (changed.start, changed.h, changed.w),
            "invalid same-grid fixture"
        );
        self.report.push(
            json!({"case":"vision_inputs","png":png_origin,"jpeg":jpeg_origin,
            "start":im.start,"image_tokens":im.count()}),
        );
        let original = self.measure("png", &a, true, true).await?;
        let repeat = self.measure("png_repeat", &a, true, true).await?;
        ensure!(repeat.cached == a.prompt.ids.len(), "image full hit missed");
        original.matches(&repeat, "identical PNG")?;
        let reencoded = request("png", &repacked, question)?;
        let hit = self
            .measure("png_reencoded", &reencoded, true, true)
            .await?;
        ensure!(
            hit.cached == a.prompt.ids.len(),
            "equal BF16 patches should fully hit"
        );
        original.matches(&hit, "re-encoded still")?;
        let swap = self.measure("png_swap", &b, true, true).await?;
        ensure!(
            swap.cached <= im.start && swap.scores != original.scores,
            "same-grid image replacement reused stale state"
        );
        let edit = request("png", &alternate, "Describe the colors.")?;
        let after = self.measure("png_text_edit", &edit, true, true).await?;
        ensure!(
            (im.start + im.count()..edit.prompt.ids.len()).contains(&after.cached),
            "text edit failed to reuse image rows"
        );
        let edit_cold = self.measure("png_text_cold", &edit, false, true).await?;
        let swap_cold = self.measure("png_swap_cold", &b, false, true).await?;
        after.matches(&edit_cold, "text edit following image")?;
        swap.matches(&swap_cold, "same-grid PNG replacement")?;
        let circle = request("jpeg", &jpeg, "What color and shape is shown?")?;
        let first = self.measure("jpeg", &circle, true, true).await?;
        let second = self.measure("jpeg_repeat", &circle, true, true).await?;
        ensure!(
            second.cached == circle.prompt.ids.len(),
            "JPEG full hit missed"
        );
        first.matches(&second, "identical JPEG")
    }

    async fn packed_vision(&mut self, renderer: &Renderer) -> Result<()> {
        let frame = |w, h, c: u8| -> Result<String> {
            let rgb = RgbImage::from_fn(w, h, |x, y| Rgb([c, (x * 7) as u8, (y * 11) as u8]));
            let bytes = encode(rgb, ImageFormat::Png)?;
            Ok(format!("data:image/png;base64,{}", STANDARD.encode(bytes)))
        };
        let a = frame(112, 84, 5)?;
        let b = frame(56, 56, 25)?;
        let other = frame(112, 84, 250)?;
        let image = |url: &str| json!({"type":"image_url","image_url":{"url":url}});
        let video = |second: &str| json!({"type":"video","fps":2,"video":[a,second,a,a]});
        let request = |parts: Vec<Value>| {
            renderer.prepare(
                json!({"temperature":0,"seed":393,"max_tokens":4,"reasoning_effort":"low",
                "messages":[{"role":"user","content":parts}]}),
                true,
                1.,
                "dflash",
            )
        };
        let one = request(vec![image(&a)])?;
        let both = request(vec![image(&a), image(&b)])?;
        let im = &one.prompt.images[0];
        ensure!(
            im.count() == 12 && both.prompt.images[1].count() == 4,
            "invalid bias fixture"
        );
        self.measure("small48", &one, true, false).await?;
        // Adding the second image changes the first image's biased GEMM.
        let packed = self.measure("pack64", &both, true, false).await?;
        ensure!(
            packed.cached <= im.start,
            "stale first image in packed call"
        );
        packed.matches(
            &self.measure("pack64_cold", &both, false, false).await?,
            "packed images",
        )?;

        let mixed = request(vec![image(&a), video(&other)])?;
        let edit = request(vec![image(&a), video(&a)])?;
        ensure!(
            mixed.prompt.ids == edit.prompt.ids && mixed.prompt.images.len() == 3,
            "invalid video test layout"
        );
        self.measure("still", &one, true, false).await?;
        let first = self.measure("mixed", &mixed, true, true).await?;
        ensure!(
            first.cached >= im.start + im.count(),
            "video invalidated independent still"
        );
        let changed = self.measure("frame_edit", &edit, true, true).await?;
        ensure!(
            (im.start + im.count()..=edit.prompt.images[1].start).contains(&changed.cached)
                && changed.scores != first.scores,
            "second frame did not invalidate the video"
        );
        let repeat = self.measure("frame_repeat", &edit, true, true).await?;
        ensure!(
            repeat.cached == edit.prompt.ids.len(),
            "video repeat missed"
        );
        changed.matches(&repeat, "same video")?;
        first.matches(
            &self.measure("mixed_cold", &mixed, false, true).await?,
            "mixed media",
        )?;
        changed.matches(
            &self.measure("frame_cold", &edit, false, true).await?,
            "edited video",
        )
    }

    async fn exercise(&mut self, renderer: &Renderer) -> Result<()> {
        self.cancellation(renderer).await?;
        self.turns(renderer).await?;
        self.namespaces(renderer).await?;
        self.coupled(renderer).await?;
        self.vision(renderer).await?;
        self.packed_vision(renderer).await
    }

    // Hold the actual block shapes fixed. A cold wide prefill would run a
    // different reduction for tokens that were originally decoded.
    async fn decode_turns(&mut self, renderer: &Renderer) -> Result<()> {
        const BYTES: usize = VOCAB * 4;
        let text: String = (0..640).map(|i| format!("values[{i}] = {i}\n")).collect();
        let ids = renderer
            .prepare(json!({"prompt":text}), false, 1., "off")?
            .prompt
            .ids;
        ensure!(ids.len() >= 2400, "unexpected tokenizer");
        for spec in ["off", "dflash"] {
            for exact in [false, true] {
                let case = format!("{spec}_{}", if exact { "exact" } else { "append" });
                let initial = renderer.prepare(
                    json!({"prompt": &ids[..2045], "max_tokens":40, "temperature":0, "seed":42}),
                    false,
                    1.,
                    spec,
                )?;
                self.slot.worker.score_blocks = Some(Vec::new());
                let seed = self
                    .measure(&format!("{case}_seed"), &initial, true, true)
                    .await?;
                let blocks = self
                    .slot
                    .worker
                    .score_blocks
                    .take()
                    .context("missing blocks")?;
                let mut prompt = initial.prompt.ids.clone();
                ensure!(seed.cached == 0 && seed.ids.len() == 40, "invalid seed");
                // The last sampled ID is the uncommitted anchor. The preceding
                // 39 inputs cross both the draft and target ring boundaries.
                prompt.extend_from_slice(&seed.ids[..seed.ids.len() - 1]);
                let committed = prompt.len();
                if !exact {
                    prompt.push(*seed.ids.last().unwrap());
                    prompt.extend_from_slice(&ids[2085..2400]);
                }
                let next = renderer.prepare(
                    json!({"prompt":prompt, "max_tokens":16, "temperature":0.8,
                           "seed":393, "frequency_penalty":0.1}),
                    false,
                    1.,
                    "dflash",
                )?;
                self.slot.worker.score_blocks = Some(Vec::new());
                let live = self.measure(&case, &next, true, true).await?;
                let continuation = self.slot.worker.score_blocks.take();
                ensure!(live.cached == committed, "{case}: wrong live prefix");
                if exact {
                    let last = &blocks.last().context("missing final block")?.1;
                    ensure!(
                        (spec == "off" || last.len() > BYTES) && last.ends_with(&live.scores),
                        "{case}: did not retain the last committed score row"
                    );
                }

                // Disable publication before driving the worker directly.
                // Begin with the next turn's sampler, replay the seed prefill,
                // then force only verified inputs, excluding rejected drafts.
                let mut params = next.body.clone();
                params["cache_prompt"] = false.into();
                let mut pos = initial.prompt.ids.len();
                self.slot
                    .prefill(initial.prompt, &params, &|| false)
                    .await?;
                let (_, k) = self.slot.pending.take().context("no replay prompt")?;
                let tokens = &next.prompt.ids;
                for (_, rows) in blocks.iter().skip(1) {
                    let end = pos + rows.len() / BYTES;
                    self.slot
                        .worker
                        .forward(pos, &tokens[pos..end], end == tokens.len())
                        .await?;
                    pos = end;
                }
                ensure!(pos == committed, "{case}: incorrect replay length");
                let plan = super::Plan::new(tokens, &[], false, self.slot.chunk);
                for end in plan.ends.into_iter().filter(|&end| end > committed) {
                    self.slot
                        .worker
                        .forward(pos, &tokens[pos..end], end == tokens.len())
                        .await?;
                    pos = end;
                }
                let mut scores = vec![0; BYTES];
                self.slot
                    .worker
                    .rpc("scores", &[], &mut scores, empty)
                    .await?;
                let mut ids = Vec::new();
                self.slot.pending = Some((pos, k));
                self.slot.worker.score_blocks = Some(Vec::new());
                self.slot
                    .generate(
                        pos,
                        &params,
                        &[],
                        &mut |token| {
                            ids.push(token.id);
                            Ok(true)
                        },
                        &|| false,
                    )
                    .await?;
                // Identical target IDs alone would not detect a changed draft
                // acceptance pattern. Compare all block lengths and score rows.
                ensure!(
                    continuation == self.slot.worker.score_blocks.take(),
                    "{case}: DFlash commits or sampled scores changed"
                );
                live.matches(
                    &Trial {
                        cached: 0,
                        scores,
                        ids,
                    },
                    &case,
                )?;
            }
        }
        Ok(())
    }
}

fn encode(img: RgbImage, format: ImageFormat) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, format)?;
    Ok(out.into_inner())
}

// Prefer the shared vision fixtures. A fresh Rust-only build can also run
// without the separate reference fixture generator or any external fonts.
fn fixture(path: &str, format: ImageFormat) -> Result<(Vec<u8>, &'static str)> {
    match fs::read(path) {
        Ok(bytes) => return Ok((bytes, "fixture")),
        Err(e) if e.kind() == ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    let img = if format == ImageFormat::Png {
        RgbImage::from_fn(504, 168, |x, y| match (x, y) {
            (20..=340, 28..=59) => Rgb([148, 212, 255]),
            (112..=410, 88..=119) => Rgb([251, 215, 148]),
            _ => Rgb([30, 38, 52]),
        })
    } else {
        RgbImage::from_fn(280, 280, |x, y| {
            if x.abs_diff(140).pow(2) + y.abs_diff(140).pow(2) <= 120 * 120 {
                Rgb([255, 0, 0])
            } else {
                Rgb([255; 3])
            }
        })
    };
    Ok((encode(img, format)?, "generated"))
}

pub(super) fn settings() -> Result<(Renderer, PathBuf, usize)> {
    let model = env::var_os("KOTOWARI_MODEL_DIR")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join("models/coder393/BF16")))
        .context("missing model directory")?;
    let binary = env::var_os("KOTOWARI_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("build/kotowari"));
    let chunk = env::var("KOTOWARI_CHUNK").map_or(Ok(8192), |v| v.parse())?;
    let renderer = Renderer::new(&model)?.with_date("2026-01-01".parse()?);
    Ok((renderer, binary, chunk))
}

#[tokio::test]
#[ignore = "requires exclusive GPUs, prepared indexes and KOTOWARI_RUN_GPU_TESTS=1"]
async fn acceptance() -> Result<()> {
    if env::var("KOTOWARI_RUN_GPU_TESTS").as_deref() != Ok("1") {
        println!(
            "\n{}",
            json!({"test":"slot_gpu","status":"skipped","reason":"opt-in required"})
        );
        return Ok(());
    }
    let (renderer, binary, chunk) = settings()?;
    let start = Instant::now();
    let slot = Slot::start(&binary, chunk, 8, 1.).await?;
    let startup_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut suite = Suite {
        slot,
        report: Vec::new(),
    };
    let result = suite.exercise(&renderer).await;
    let close = suite.slot.close().await;
    println!(
        "\n{}",
        json!({"test":"slot_gpu", "passed":result.is_ok() && close.is_ok(),
        "vocab":VOCAB, "chunk":chunk, "width":8, "startup_ms":startup_ms,
        "elapsed_ms":start.elapsed().as_secs_f64()*1000., "cases":suite.report})
    );
    result.and(close)
}

#[tokio::test]
#[ignore = "requires exclusive GPUs, prepared indexes and KOTOWARI_RUN_GPU_TESTS=1"]
async fn decode_reuse() -> Result<()> {
    ensure!(
        env::var("KOTOWARI_RUN_GPU_TESTS").as_deref() == Ok("1"),
        "missing GPU test opt-in"
    );
    let (renderer, binary, chunk) = settings()?;
    let mut suite = Suite {
        slot: Slot::start(&binary, chunk, 8, 1.).await?,
        report: Vec::new(),
    };
    let result = suite.decode_turns(&renderer).await;
    suite.slot.close().await?;
    result?;
    println!(
        "\n{}",
        json!({"test":"decode_reuse","passed":true,"cases":suite.report})
    );
    Ok(())
}
