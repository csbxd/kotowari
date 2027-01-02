//! Separate from the timing suite. Capture the rows actually sampled by the
//! worker, after BF16 softcap and before any host penalties or truncation.
use super::{EOS, Slot, gpu};
use crate::{CAP, MODELS, Prepared, VOCAB, render::Renderer};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const BYTES: usize = 4 * VOCAB;
const BUDGET: usize = 40;

struct Trace {
    ids: Vec<u32>,
    // (actual verification limit after the 64-position cut, committed rows)
    blocks: Vec<(usize, Vec<u8>)>,
}

impl Trace {
    fn rows(&self) -> impl Iterator<Item = &[u8]> {
        self.blocks.iter().flat_map(|(_, data)| data.chunks(BYTES))
    }

    fn scores_sha256(&self) -> String {
        let mut digest = Sha256::new();
        for row in self.rows() {
            digest.update(row);
        }
        format!("{:x}", digest.finalize())
    }

    fn check(&self, n: usize, width: usize) -> Result<()> {
        let mut emitted = 0;
        for (limit, block) in &self.blocks {
            let pos = n + emitted - 1;
            let expected = if emitted == 0 {
                1
            } else {
                width.min(64 - pos % 64).min(BUDGET - emitted)
            };
            ensure!(
                *limit == expected
                    && block.len().is_multiple_of(BYTES)
                    && (1..=expected).contains(&(block.len() / BYTES)),
                "invalid score block at position {pos}"
            );
            // A finite BF16 widened to f32 has 16 zero low bits.
            ensure!(
                block.as_chunks::<4>().0.iter().all(|&x| {
                    let bits = u32::from_le_bytes(x);
                    bits & 0xffff == 0 && f32::from_bits(bits).is_finite()
                }),
                "non-finite or non-BF16 target score in block at position {pos}"
            );
            emitted += block.len() / BYTES;
        }
        ensure!(
            emitted == self.ids.len()
                && emitted > 5
                && (emitted == BUDGET || EOS.contains(self.ids.last().unwrap())),
            "incomplete target trace"
        );
        Ok(())
    }

    fn matches(&self, other: &Self, n: usize) -> Result<()> {
        for (i, (a, b)) in self.rows().zip(other.rows()).enumerate() {
            if a != b {
                let index = a.iter().zip(b).position(|(x, y)| x != y).unwrap() / 4;
                bail!(
                    "target logits changed at output {i}, prefix {}, vocabulary index {index}",
                    n + i
                );
            }
            ensure!(self.ids[i] == other.ids[i], "ID changed at output {i}");
        }
        ensure!(self.ids.len() == other.ids.len(), "different trace lengths");
        Ok(())
    }
}

async fn capture(slot: &mut Slot, p: &Prepared, spec: &str) -> Result<(Trace, usize)> {
    let mut params = p.body.clone();
    params["spec"] = spec.into();
    let n = p.prompt.ids.len();
    let timing = slot.prefill(p.prompt.clone(), &params, &|| false).await?;
    slot.worker.score_blocks = Some(Vec::new());
    let mut ids = Vec::new();
    slot.generate(
        n,
        &params,
        &[],
        &mut |t| {
            ids.push(t.id);
            Ok(true)
        },
        &|| false,
    )
    .await?;
    let trace = Trace {
        ids,
        blocks: slot.worker.score_blocks.take().context("scores missing")?,
    };
    trace.check(n, if spec == "off" { 1 } else { slot.width })?;
    Ok((trace, timing.cache_n))
}

fn late_commit(prompt: usize, emitted: usize, boundary: usize, rows: usize) -> bool {
    // CAP is the endpoint, so measure progress from the prompt for this
    // case. For internal boundaries, measure from the actual transition.
    let start = if boundary == CAP { prompt } else { boundary };
    prompt + emitted > start + 16 && rows > 1
}

fn full_prompt() -> Result<Vec<u32>> {
    let bytes = std::fs::read(format!("tests/{}.bin", CAP - BUDGET))
        .context("Generate the full-context fixture with checks.needles first")?;
    ensure!(
        bytes.len() == 4 * (CAP - BUDGET),
        "wrong full prompt length"
    );
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect())
}

async fn exercise(slot: &mut Slot, renderer: &Renderer) -> Result<Vec<Value>> {
    // Use valid raw token prompts at exact lengths. The cut before each
    // multiple of 64 forces a three-row first verification, then a new block.
    let text: String = (0..10000).map(|i| format!("values[{i}] = {i}\n")).collect();
    let ids = renderer
        .prepare(json!({"prompt":text}), false, 1., "off")?
        .prompt
        .ids;
    ensure!(ids.len() >= 65533, "unexpected tokenizer");
    let mut plain: Option<Trace> = None;
    let mut cases = Vec::new();
    let mut scenarios = vec![
        ("plain", MODELS[0], 1., 8, 2048),
        ("sp", MODELS[1], 1., 16, 2048),
        ("sp_zero", MODELS[1], 0., 8, 2048),
        ("plain_again", MODELS[0], 1., 16, 2048),
        ("stripe", MODELS[0], 1., 8, 4096),
        ("split", MODELS[0], 1., 16, 8192),
        ("long", MODELS[0], 1., 8, 65536),
        ("filters", MODELS[0], 1., 8, 0),
    ];
    if std::env::var("KOTOWARI_FULL_SCORES").as_deref() == Ok("1") {
        // The archive answer can finish with an EOS before its 40-token
        // budget. Check retrieval through that EOS, then branch to a code
        // sequence with at least 40 continuations to exercise the hard cap.
        scenarios.insert(0, ("million", MODELS[0], 1., 8, CAP));
        scenarios.insert(0, ("retrieval", MODELS[0], 1., 8, CAP));
    }
    for (case, model, scale, width, boundary) in scenarios {
        let sampled = boundary == 0;
        let mut body = json!({"model":model, "seed":42, "max_tokens":BUDGET, "temperature":0,
                              "cache_prompt":true, "logprobs":3, "cache_salt":boundary.to_string()});
        if sampled {
            body["prompt"] = "def binary_search(arr, target):\n".into();
            body["temperature"] = 1.12.into();
            body["top_k"] = 75.into();
            body["top_p"] = 0.8.into();
            body["min_p"] = 0.005.into();
            body["presence_penalty"] = 0.2.into();
            body["frequency_penalty"] = (-0.1).into();
        } else if boundary == CAP {
            let mut long = full_prompt()?;
            if case == "million" {
                long[CAP - BUDGET - 4096..].copy_from_slice(&ids[4096..8192]);
            }
            body["prompt"] = Value::Array(long.into_iter().map(Value::from).collect());
        } else {
            body["prompt"] = json!(&ids[..boundary - 3]);
        }
        let mut p = renderer.prepare(body, false, scale, "off")?;
        let n = p.prompt.ids.len();
        slot.width = width;
        let (serial, reused) = capture(slot, &p, "off").await.context(case)?;
        if case == "million" {
            ensure!(
                (1_000_000..=n - 4096).contains(&reused),
                "invalid full-context fork: {reused}"
            );
        } else {
            ensure!(reused == 0, "{case}: unexpected cold hit");
        }
        let (draft, cached) = capture(slot, &p, "dflash").await.context(case)?;
        ensure!(cached == n, "{case}: expected full hit, got {cached}/{n}");
        serial.matches(&draft, n).context(case)?;
        let mut emitted = 0;
        let mut later_multi = false;
        let mut restarts = 0;
        let mut commits = Vec::new();
        for (limit, block) in &draft.blocks {
            let rows = block.len() / BYTES;
            later_multi |= late_commit(n, emitted, boundary, rows);
            emitted += rows;
            restarts += usize::from(rows < *limit && emitted < draft.ids.len());
            commits.push([*limit, rows]);
        }
        if sampled {
            ensure!(restarts > 0, "no rejection followed by restart");
        } else if case == "retrieval" {
            let reply = renderer
                .tok
                .decode(&serial.ids, false)
                .map_err(|_| anyhow::anyhow!("decode"))?;
            ensure!(
                ["PINE-7429", "LIME-5631", "RUBY-2087"]
                    .iter()
                    .all(|s| reply.contains(s)),
                "full-context retrieval failed"
            );
        } else if case == "million" {
            ensure!(
                n + emitted == CAP,
                "full-context decode ended after {emitted} rows"
            );
            ensure!(
                later_multi,
                "full-context decode never committed multiple late rows"
            );
        } else {
            ensure!(
                commits[1][0] == 3 && later_multi,
                "{case} did not commit multiple rows after the boundary"
            );
        }
        let mut report = json!({"case":case, "model":model, "scale":p.prompt.variant.1, "prompt":n,
            "serial_cached":reused, "draft_cached":cached, "eos":EOS.contains(serial.ids.last().unwrap()),
            "width":width,"rows":emitted, "blocks":commits, "restarts":restarts,
            "scores_sha256":serial.scores_sha256()});
        if case == "million" {
            // Both previous paths share the restored fork. Recompute its edited
            // prompt from position zero before certifying the cached scores.
            p.body["cache_prompt"] = false.into();
            let (cold, hit) = capture(slot, &p, "off").await.context("million cold")?;
            ensure!(hit == 0, "unexpected hit in cold full-context fork");
            serial.matches(&cold, n).context("million cold")?;
            report["cold_cached"] = hit.into();
            report["cold_rows"] = cold.ids.len().into();
            report["cold_scores_sha256"] = cold.scores_sha256().into();
        }
        cases.push(report);
        match case {
            "plain" => plain = Some(serial),
            "sp" => ensure!(
                serial.rows().next() != plain.as_ref().unwrap().rows().next(),
                "SP inactive"
            ),
            "sp_zero" | "plain_again" => {
                plain.as_ref().unwrap().matches(&serial, n).context(case)?
            }
            _ => {}
        }
    }
    Ok(cases)
}

#[test]
fn commits_near_capacity_are_measured_inside_the_window() {
    let n = CAP - BUDGET;
    assert!(!late_commit(n, 16, CAP, 8));
    assert!(late_commit(n, 17, CAP, 8));
    assert!(late_commit(n, 38, CAP, 2));
    assert!(!late_commit(n, 39, CAP, 1));
    assert!(!late_commit(2045, 19, 2048, 3));
    assert!(late_commit(2045, 20, 2048, 3));
}

#[tokio::test]
#[ignore = "requires exclusive GPUs, prepared indexes and KOTOWARI_RUN_GPU_TESTS=1"]
async fn committed() -> Result<()> {
    ensure!(
        std::env::var("KOTOWARI_RUN_GPU_TESTS").as_deref() == Ok("1"),
        "missing GPU test opt-in"
    );
    let (renderer, binary, chunk) = gpu::settings()?;
    let mut slot = Slot::start(&binary, chunk, 8, 1.).await?;
    let result = exercise(&mut slot, &renderer).await;
    slot.close().await?;
    let cases = result?;
    println!(
        "\n{}",
        json!({"test":"step_scores", "passed":true, "vocab":VOCAB, "chunk":chunk, "cases":cases})
    );
    Ok(())
}

#[test]
fn detects_unsampled_bit_change_and_missing_rows() -> Result<()> {
    // The same six IDs end with EOS, either 1+1+1+1+1+1 or 1+3+2.
    let n = 2045;
    let ids = vec![17, 18, 19, 20, 21, EOS[0]];
    let serial = Trace {
        ids: ids.clone(),
        blocks: vec![(1, vec![0; BYTES]); 6],
    };
    let mut draft = Trace {
        ids,
        blocks: vec![
            (1, vec![0; BYTES]),
            (3, vec![0; BYTES * 3]),
            (8, vec![0; BYTES * 2]),
        ],
    };
    serial.check(n, 1)?;
    draft.check(n, 8)?;
    serial.matches(&draft, n)?;
    // Last vocabulary entry on rank 1, second committed row of the last
    // (partly rejected) block. +0 and -0 compare equal as floats.
    draft.blocks[2].1[2 * BYTES - 1] = 0x80;
    draft.check(n, 8)?;
    let err = serial.matches(&draft, n).unwrap_err().to_string();
    assert!(err.contains("output 5") && err.contains("index 202047"));
    draft.blocks[2].1[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(draft.check(n, 8).is_err());
    draft.blocks[2].1[..4].fill(0);
    draft.blocks[2].1.truncate(BYTES);
    assert!(draft.check(n, 8).is_err());
    Ok(())
}

// Cold prefill on every alias change, then exact replay from a full hit.
// Keep the complete sampled score bytes to check repeated weight swaps.
async fn delta_scores(slot: &mut Slot, renderer: &Renderer, vision: bool) -> Result<Vec<Value>> {
    let mut body = json!({"seed":393,"temperature":0,"max_tokens":BUDGET,"cache_prompt":true});
    if vision {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(84, 56).write_to(&mut png, image::ImageFormat::Png)?;
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        );
        body["messages"] = json!([{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":"Describe this image in one sentence."}
        ]}]);
        body["reasoning_effort"] = "low".into();
    } else {
        let code: String = (0..640).map(|i| format!("values[{i}] = {i}\n")).collect();
        let ids = renderer
            .prepare(json!({"prompt":code}), false, 1., "off")?
            .prompt
            .ids;
        ensure!(ids.len() >= 2045, "unexpected tokenizer");
        body["prompt"] = json!(&ids[..2045]);
    }
    let mut cases = Vec::new();
    let mut references: [Option<Trace>; 4] = [None, None, None, None];
    for (index, scale) in [
        (0, 0.),
        (1, 1.),
        (2, 0.),
        (3, 1.),
        (1, 0.),
        (3, 0.),
        (1, 1.),
        (3, 1.),
        (2, 0.),
        (0, 0.),
    ] {
        let model = crate::DUAL_MODELS[index];
        body["model"] = model.into();
        let p = renderer.prepare(body.clone(), vision, scale, "off")?;
        ensure!(p.prompt.variant == (index as u8, scale), "wrong variant");
        let n = p.prompt.ids.len();
        let (serial, cold) = capture(slot, &p, "off").await?;
        let (draft, hit) = capture(slot, &p, "dflash").await?;
        ensure!(cold == 0 && hit == n, "{model} invalid cache reuse");
        serial.matches(&draft, n).context(model)?;
        cases.push(
            json!({"model":model, "scale":scale, "prompt":n, "serial_cached":cold,
            "draft_cached":hit, "rows":serial.ids.len(), "scores_sha256":serial.scores_sha256(),
            "blocks":draft.blocks.len()}),
        );
        // Zero SP strength must match the unprojected model of the same family.
        let key = if scale == 0. { index & !1 } else { index };
        if let Some(old) = &references[key] {
            old.matches(&serial, n).context(model)?;
        } else {
            for old in references.iter().flatten() {
                ensure!(
                    old.rows().next() != serial.rows().next(),
                    "{model} inactive switch"
                );
            }
            references[key] = Some(serial);
        }
    }
    Ok(cases)
}

#[tokio::test]
#[ignore = "requires exclusive GPUs, both delta variables and KOTOWARI_RUN_GPU_TESTS=1"]
async fn committed_delta() -> Result<()> {
    ensure!(
        std::env::var("KOTOWARI_RUN_GPU_TESTS").as_deref() == Ok("1"),
        "missing GPU test opt-in"
    );
    let (renderer, binary, chunk) = gpu::settings()?;
    ensure!(
        renderer.models == crate::DUAL_MODELS,
        "missing delta configuration"
    );
    let mut slot = Slot::start(&binary, chunk, 8, 1.).await?;
    let text = delta_scores(&mut slot, &renderer, false).await?;
    let vision = delta_scores(&mut slot, &renderer, true).await?;
    let mut full = Value::Null;
    if std::env::var("KOTOWARI_FULL_SCORES").as_deref() == Ok("1") {
        // The last vision case leaves Coder393 active. Switch to the official
        // checkpoint for a cold full-context retrieval, then resume at the end.
        let model = crate::DUAL_MODELS[2];
        let body = json!({"model":model, "prompt":full_prompt()?, "max_tokens":BUDGET,
                          "temperature":0, "cache_prompt":true});
        let p = renderer.prepare(body, false, 1., "off")?;
        let n = p.prompt.ids.len();
        ensure!(n + BUDGET == CAP, "truncated full prompt");
        let (serial, cold) = capture(&mut slot, &p, "off").await?;
        let (draft, hit) = capture(&mut slot, &p, "dflash").await?;
        ensure!(cold == 0 && hit == n, "wrong full-context cache hit");
        serial.matches(&draft, n)?;
        let text = renderer
            .tok
            .decode(&serial.ids, false)
            .map_err(|_| anyhow::anyhow!("decode"))?;
        ensure!(
            ["PINE-7429", "LIME-5631", "RUBY-2087"]
                .iter()
                .all(|s| text.contains(s)),
            "full-context retrieval failed"
        );
        full = json!({"model":model, "prompt":n, "serial_cached":cold, "draft_cached":hit,
                     "rows":serial.ids.len(), "scores_sha256":serial.scores_sha256(), "retrieved":3});
    }
    slot.close().await?;
    println!(
        "\n{}",
        json!({"test":"delta_scores", "passed":true, "vocab":VOCAB, "chunk":chunk,
            "delta_sha256":std::env::var("KOTOWARI_DELTA_SHA256")?,
            "text":text,"vision":vision,"full":full})
    );
    Ok(())
}
