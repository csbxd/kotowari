//! One owner of the worker pipe and the single mutable global KV prefix.
use crate::{CAP, ImageInput, Prompt, Timing, Token, VOCAB};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fmt::Write,
    path::Path,
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};

const MAX_CHECKPOINTS: usize = 16;
const DW: usize = 16;
const PATCH_BYTES: usize = 1176 * 2;
const RPC_TIMEOUT: Duration = Duration::from_secs(900);
const EOS: [u32; 2] = [200001, 200008];

#[derive(Debug, thiserror::Error)]
#[error("image decoding failed")]
pub struct ImageDecodeError;

type Cancelled<'a> = &'a (dyn Fn() -> bool + Sync);

fn check(cancelled: Cancelled<'_>) -> Result<()> {
    ensure!(!cancelled(), "request cancelled");
    Ok(())
}

// Raw prompts keep the binary tail of the cold prefill schedule. In chat,
// stop at the first well-spaced turn boundary within that same stride. An
// assistant generation prefix ends with <|start|> and the role token, so this
// cut still exists when the assistant's answer and a tool result are appended.
struct Plan {
    ends: Vec<usize>,
    system: Option<usize>,
    image: Option<usize>,
}

impl Plan {
    fn new(ids: &[u32], images: &[ImageInput], chat: bool, chunk: usize) -> Self {
        let mut cuts = Vec::new();
        let mut system = None;
        if chat {
            for (i, row) in ids.windows(3).enumerate() {
                if matches!(row, [200007 | 200008, 200022, _]) {
                    if system.is_none() {
                        system = Some(i + 1);
                        cuts.push(i + 1);
                    } else {
                        cuts.push(i + 3);
                    }
                }
            }
        }
        let image = images.first().map(|im| im.start + im.count());
        cuts.extend(images.iter().map(|im| im.start + im.count()));
        cuts.sort_unstable();
        let mut cuts = cuts.into_iter().peekable();
        let mut ends = Vec::new();
        let mut pos = 0usize;
        while pos < ids.len() {
            let stride = pos.max(128).min(chunk);
            let mut size = stride.min(ids.len() - pos);
            // Cap overhead on many tiny turns. Always materialize the common
            // system/tools block and first image, even near a chunk edge.
            let min = pos + (stride / 4).clamp(128, 2048);
            while cuts.peek().is_some_and(|&at| {
                at <= pos || (at < min && Some(at) != system && Some(at) != image)
            }) {
                cuts.next();
            }
            if let Some(&cut) = cuts.peek().filter(|&&at| at <= pos + size) {
                size = cut - pos;
            } else if (128..chunk).contains(&size) {
                size = 1 << size.ilog2();
            }
            pos += size;
            ends.push(pos);
        }
        Self {
            ends,
            system,
            image,
        }
    }

    // A native save copies up to ~119 MiB of SWA and draft state.
    // Decide before forwarding so skipped tiles need neither logits nor DMA.
    fn saves(&self, old: &[usize], cached: usize, shared: usize) -> Vec<usize> {
        let available: Vec<_> = self
            .ends
            .iter()
            .copied()
            .filter(|&at| at > cached || old.contains(&at) || Some(&at) == self.ends.last())
            .collect();
        if available.len() <= MAX_CHECKPOINTS {
            return available;
        }
        let mut keep = Vec::with_capacity(MAX_CHECKPOINTS);
        // Learn the actual fork even if the previous sparse plan missed it.
        // Eight tail entries cover the binary remainder after an 8192 tile.
        for at in [Some(cached), Some(shared), self.system, self.image]
            .into_iter()
            .flatten()
            .chain(available.iter().rev().take(8).copied())
            .chain([128, 1024, 4096, 8192])
        {
            if available.contains(&at) && !keep.contains(&at) {
                keep.push(at);
            }
        }
        while keep.len() < MAX_CHECKPOINTS {
            // Spread the remaining checkpoints across the largest gaps.
            // Break equal-distance ties toward reusable early prefixes.
            let next = available
                .iter()
                .rev()
                .max_by_key(|&&at| keep.iter().map(|&k| k.abs_diff(at)).min())
                .unwrap();
            keep.push(*next);
        }
        keep.sort_unstable();
        keep
    }
}

struct ImageKey {
    start: usize,
    h: usize,
    w: usize,
    video: bool,
    linear_rows: usize,
    digest: [u8; 32],
    patch_digest: Option<[u8; 32]>,
}

impl ImageKey {
    fn same_layout(&self, other: &Self) -> bool {
        self.start == other.start
            && self.h == other.h
            && self.w == other.w
            && self.video == other.video
            && self.linear_rows == other.linear_rows
    }

    fn matches(&self, other: &Self, probe: Option<usize>) -> bool {
        self.same_layout(other)
            && (self.digest == other.digest
                || (!self.video
                    && (probe == Some(self.start)
                        || self.patch_digest.is_some() && self.patch_digest == other.patch_digest)))
    }
}

// Keep expanded token IDs and digests only. Never retain media in the slot.
struct Prefix {
    // The plan ends at the prompt. Any IDs beyond it are exactly the
    // additional inputs committed to both live GPU histories.
    ids: Vec<u32>,
    // Never advertise a mixed decode/prefill checkpoint as a cold tile
    // on a later history edit. Exact retries may restore the whole prompt.
    cold_until: usize,
    images: Vec<ImageKey>,
    // Transformers makes independent tower calls for stills and videos.
    // Count all patches of the respective modality, even on a cache hit.
    packed: [usize; 2],
    variant: (u8, f32),
    cache_key: String,
    plan: Plan,
}

impl Prefix {
    fn new(prompt: Prompt, chat: bool, chunk: usize) -> Result<(Self, Vec<ImageInput>)> {
        let Prompt {
            ids,
            images,
            variant,
            cache_key,
        } = prompt;
        ensure!(
            !ids.is_empty() && ids.len() <= CAP && ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid prompt tokens"
        );
        ensure!(
            matches!(variant, (0 | 2, 0.0) | (1 | 3, 0.0..=2.0)),
            "invalid model variant"
        );
        let mut end = 0;
        let mut keys = Vec::with_capacity(images.len());
        let mut packed = [0usize; 2];
        for im in &images {
            ensure!(
                im.h > 0
                    && im.w > 0
                    && im.h % 2 == 0
                    && im.w % 2 == 0
                    && im.h.checked_mul(im.w).is_some_and(|n| n <= 16384)
                    && im.start >= end
                    && im.start <= ids.len()
                    && im.count() <= ids.len() - im.start,
                "invalid image layout"
            );
            end = im.start + im.count();
            let video = im.video.is_some();
            packed[usize::from(video)] += im.h * im.w;
            keys.push(ImageKey {
                start: im.start,
                h: im.h,
                w: im.w,
                video,
                linear_rows: im.h * im.w,
                digest: im.digest,
                patch_digest: None,
            });
        }
        // Mirror vision::linear_rows. A second small image can change the first
        // image's biased GEMM shape, even with identical bytes and token IDs.
        // Never reuse an image checkpoint across that change. At larger row
        // counts we can still reuse the original image when appending another.
        const FULL_ROWS: usize = 4 * ((1 << 20) / (4 * 1536 * size_of::<f32>()) + 1);
        for key in &mut keys {
            let total = packed[usize::from(key.video)];
            key.linear_rows = key.linear_rows.max(total.min(FULL_ROWS));
        }
        let plan = Plan::new(&ids, &images, chat, chunk);
        Ok((
            Self {
                cold_until: ids.len(),
                ids,
                images: keys,
                packed,
                variant,
                cache_key,
                plan,
            },
            images,
        ))
    }

    fn prompt_len(&self) -> usize {
        *self.plan.ends.last().unwrap()
    }

    fn has_decode(&self) -> bool {
        self.ids.len() > self.prompt_len()
    }

    fn shared(&self, other: &Self) -> usize {
        self.shared_bound(other, None)
    }

    // A probe ignores one still's content only to decide if decoding can
    // help. Only shared() above may authorize a restore.
    fn shared_bound(&self, other: &Self, probe: Option<usize>) -> usize {
        if self.variant.0 != other.variant.0
            || self.variant.1.to_bits() != other.variant.1.to_bits()
            || self.cache_key != other.cache_key
        {
            return 0;
        }
        let mut n = self.ids.len().min(other.ids.len());
        let same = self
            .images
            .iter()
            .zip(&other.images)
            .take_while(|(a, b)| a.matches(b, probe))
            .count();
        for image in [self.images.get(same), other.images.get(same)]
            .into_iter()
            .flatten()
        {
            n = n.min(image.start);
        }
        let common = self.ids[..n]
            .iter()
            .zip(&other.ids)
            .position(|(a, b)| a != b)
            .unwrap_or(n);
        // Only the complete committed end is resident. A partial match
        // cannot roll back the draft ring, even by a few tokens.
        if other.has_decode() && common == other.ids.len() {
            return common;
        }
        let shared = self.common_tiles(other, common);
        if shared == self.ids.len() && shared == other.prompt_len() {
            shared
        } else {
            shared.min(other.cold_until)
        }
    }

    fn common_tiles(&self, other: &Self, common: usize) -> usize {
        self.plan
            .ends
            .iter()
            .zip(&other.plan.ends)
            .take_while(|&(a, b)| a == b && *a <= common)
            .last()
            .map_or(0, |(&at, _)| at)
    }

    async fn compare_stills(
        &mut self,
        old: &Self,
        images: &[ImageInput],
        checkpoints: &[usize],
        cancelled: Cancelled<'_>,
    ) -> Result<Option<(usize, Vec<u8>)>> {
        for (i, (im, prior)) in images.iter().zip(&old.images).enumerate() {
            if !self.images[i].same_layout(prior) {
                break;
            }
            if im.digest == prior.digest {
                self.images[i].patch_digest = prior.patch_digest;
                continue;
            }
            if prior.video || prior.patch_digest.is_none() {
                break;
            }
            // Require a checkpoint covering this entire image before the
            // next unresolved difference. A later miss then cannot force us
            // to decode an already matched image twice.
            let limit = self.shared_bound(old, Some(im.start));
            if !checkpoints
                .iter()
                .any(|&p| im.start + im.count() <= p && p <= limit)
            {
                break;
            }
            let (data, digest) = patches(im.clone(), true, cancelled).await?;
            self.images[i].patch_digest = digest;
            if digest != prior.patch_digest {
                // Send this exact payload on the ordinary miss path.
                return Ok(Some((i, data)));
            }
        }
        Ok(None)
    }
}

async fn patches(
    im: ImageInput,
    cache: bool,
    cancelled: Cancelled<'_>,
) -> Result<(Vec<u8>, Option<[u8; 32]>)> {
    check(cancelled)?;
    let result = tokio::task::spawn_blocking(move || -> Result<_> {
        let data = im.patches().map_err(|_| ImageDecodeError)?;
        ensure!(
            data.len() == im.h * im.w * PATCH_BYTES,
            "invalid image payload length"
        );
        let digest = (cache && im.video.is_none()).then(|| Sha256::digest(&data).into());
        Ok((data, digest))
    })
    .await??;
    check(cancelled)?;
    Ok(result)
}

struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    reply: Vec<u8>,
    synced: bool,
    #[cfg(test)]
    score_blocks: Option<Vec<(usize, Vec<u8>)>>,
}

impl Worker {
    async fn launch(binary: &Path, chunk: usize, dual: bool) -> Result<Self> {
        let mut command = Command::new(binary);
        #[cfg(test)]
        if binary.file_name().is_some_and(|s| s == "mock-worker.sh") {
            // Another concurrent fork can briefly inherit the newly written
            // fixture's file descriptor. Read it as a script to avoid ETXTBSY.
            command = Command::new("/bin/sh");
            command.arg(binary);
        }
        let mut child = command
            .arg(CAP.to_string())
            .arg(chunk.to_string())
            .args(["0", "1", "1", "rpc"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("worker failed to start")?;
        let mut worker = Self {
            input: child.stdin.take().context("missing worker input")?,
            output: BufReader::new(child.stdout.take().context("missing worker output")?),
            child,
            reply: Vec::new(),
            synced: false,
            #[cfg(test)]
            score_blocks: None,
        };
        // Do not advertise the extra aliases with an old worker or a missing delta.
        let ready = if dual { "ready delta1" } else { "ready" };
        ensure!(
            timeout(RPC_TIMEOUT, worker.line()).await?? == ready,
            "expected worker startup response {ready:?}"
        );
        worker.synced = true;
        Ok(worker)
    }

    async fn line(&mut self) -> Result<&str> {
        // At most 16 rows of 21 (id, logprob) pairs.
        self.reply.clear();
        (&mut self.output)
            .take(16 * 1024)
            .read_until(b'\n', &mut self.reply)
            .await?;
        let line = self
            .reply
            .strip_suffix(b"\n")
            .context("incomplete worker reply")?;
        std::str::from_utf8(line).context("invalid worker reply")
    }

    // An interrupted future, timeout, broken pipe or malformed reply must
    // never leave this process eligible for a second request.
    async fn rpc<T>(
        &mut self,
        cmd: &str,
        data: &[u8],
        raw: &mut [u8],
        parse: impl FnOnce(&str) -> Result<T>,
    ) -> Result<T> {
        ensure!(self.synced, "worker unavailable");
        self.synced = false;
        let result = timeout(RPC_TIMEOUT, async {
            self.input.write_all(format!("{cmd}\n").as_bytes()).await?;
            self.input.write_all(data).await?;
            self.output.read_exact(raw).await?;
            let line = self.line().await?;
            let body = if line == "ok" {
                ""
            } else {
                line.strip_prefix("ok ").context("worker command failed")?
            };
            parse(body)
        })
        .await
        .context("worker timed out")??;
        self.synced = true;
        Ok(result)
    }

    async fn ack(&mut self, cmd: &str, data: &[u8]) -> Result<()> {
        self.rpc(cmd, data, &mut [], empty).await
    }

    async fn begin(
        &mut self,
        variant: (u8, f32),
        params: &Value,
        resume: Option<usize>,
    ) -> Result<usize> {
        let number = |name: &str, default| params[name].as_f64().unwrap_or(default);
        let seed = params["seed"]
            .as_u64()
            .or_else(|| params["seed"].as_i64().map(|x| x as u64))
            .unwrap_or_else(rand::random);
        let k = params["n_probs"].as_u64().unwrap_or(0) as usize;
        ensure!(k <= 20, "invalid logprob count");
        let start = resume.map_or_else(|| "begin".to_owned(), |pos| format!("resume {pos}"));
        let cmd = format!(
            "{start} {} {} {} {} {} {} {} {} {seed} {k}",
            variant.0,
            variant.1,
            number("temperature", 1.),
            number("top_p", 0.95),
            params["top_k"]
                .as_u64()
                .unwrap_or(if variant.0 >= 2 { 64 } else { 20 }),
            number("min_p", 0.),
            number("presence_penalty", 0.),
            number("frequency_penalty", 0.)
        );
        self.ack(&cmd, &[]).await?;
        Ok(k)
    }

    async fn forward(&mut self, pos: usize, ids: &[u32], logits: bool) -> Result<()> {
        let data: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        self.ack(
            &format!("forward {pos} {} {}", ids.len(), u8::from(logits)),
            &data,
        )
        .await
    }

    async fn vision(&mut self, im: &ImageKey, packed: usize, data: &[u8]) -> Result<()> {
        let (start, h, w) = (im.start, im.h, im.w);
        let cmd = if packed == h * w {
            format!("vision {start} {h} {w}")
        } else {
            format!("vision {start} {h} {w} {packed}")
        };
        self.ack(&cmd, data).await
    }

    async fn sample(
        &mut self,
        anchor: Option<u32>,
        pos: usize,
        width: usize,
        k: usize,
    ) -> Result<Vec<Token>> {
        let (cmd, limit) = if let Some(id) = anchor {
            (
                format!("next {id} {pos} {width}"),
                width.min(64 - pos % 64).min(CAP - pos),
            )
        } else {
            ("first".into(), 1)
        };
        let block = self
            .rpc(&cmd, &[], &mut [], |reply| samples(reply, k, limit))
            .await?;
        #[cfg(test)]
        if let Some(mut blocks) = self.score_blocks.take() {
            let mut scores = vec![0; block.len() * VOCAB * 4];
            self.rpc(
                &format!("sampled_scores {}", block.len()),
                &[],
                &mut scores,
                empty,
            )
            .await?;
            blocks.push((limit, scores));
            self.score_blocks = Some(blocks);
        }
        Ok(block)
    }

    async fn best(&mut self, allowed: &[u32]) -> Result<u32> {
        if let [only] = allowed {
            return Ok(*only);
        }
        let mut cmd = format!("best {}", allowed.len());
        for id in allowed {
            write!(cmd, " {id}")?;
        }
        self.rpc(&cmd, &[], &mut [], |reply| {
            let id = reply.parse()?;
            ensure!(
                allowed.contains(&id),
                "worker selected an invalid tool token"
            );
            Ok(id)
        })
        .await
    }

    async fn self_test(&mut self, scale: f32, width: usize) -> Result<()> {
        let params = json!({"temperature":0, "top_p":1, "top_k":0, "seed":393});
        self.begin((1, scale), &params, None).await?;
        self.forward(0, &[200000; 128], true).await?;
        let first = self.sample(None, 128, 1, 0).await?[0].id;
        let block = self.sample(Some(first), 128, width, 0).await?;
        // Fail at startup if the binary predates the live-resume RPC.
        self.begin((1, scale), &params, Some(128 + block.len()))
            .await?;

        let mut ids = [200092; 110];
        ids[0] = 200080;
        ids[109] = 200081;
        let patches = vec![0; 12 * 36 * PATCH_BYTES];
        let mut previous = None;
        for _ in 0..2 {
            self.begin((0, 0.), &params, None).await?;
            self.ack("vision 1 12 36", &patches).await?;
            self.forward(0, &ids, true).await?;
            let mut scores = vec![0; VOCAB * 4];
            self.rpc("scores", &[], &mut scores, empty).await?;
            ensure!(
                scores
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&x| f32::from_le_bytes(x).is_finite())
                    && previous.as_ref().is_none_or(|p| p == &scores),
                "worker self-test failed"
            );
            previous = Some(scores);
            self.rpc("memory", &[], &mut [], |line| {
                let mut fields = line.split_ascii_whitespace();
                for _ in 0..2 {
                    fields
                        .next()
                        .context("missing worker memory")?
                        .parse::<usize>()?;
                }
                ensure!(fields.next().is_none(), "invalid worker memory");
                Ok(())
            })
            .await?;
        }
        self.begin((0, 0.), &params, None).await?;
        Ok(())
    }
}

fn empty(reply: &str) -> Result<()> {
    ensure!(reply.is_empty(), "unexpected worker payload");
    Ok(())
}

fn samples(reply: &str, k: usize, limit: usize) -> Result<Vec<Token>> {
    let mut fields = reply.split_ascii_whitespace();
    let token = |s: &str| -> Result<u32> {
        let id = s.parse::<u32>()?;
        ensure!((id as usize) < VOCAB, "invalid worker token");
        Ok(id)
    };
    let mut out = Vec::with_capacity(limit);
    while let Some(field) = fields.next() {
        ensure!(out.len() < limit, "excess worker tokens");
        let id = token(field)?;
        let probs = if k == 0 {
            None
        } else {
            let mut pairs = Vec::with_capacity(k + 1);
            for j in 0..=k {
                let index = if j == 0 {
                    id
                } else {
                    token(fields.next().context("missing worker token")?)?
                };
                let p = fields.next().context("missing logprob")?.parse::<f64>()?;
                ensure!(p.is_finite() && p <= 0., "invalid logprob");
                pairs.push((index, p));
            }
            Some(pairs)
        };
        out.push(Token { id, probs });
        if EOS.contains(&id) {
            ensure!(fields.next().is_none(), "worker continued after stop token");
        }
    }
    ensure!(!out.is_empty(), "missing worker tokens");
    Ok(out)
}

pub struct Slot {
    models: crate::ModelIds,
    worker: Worker,
    chunk: usize,
    width: usize,
    prefix: Option<Prefix>,
    checkpoints: Vec<usize>,
    pending: Option<(usize, usize)>,
}

impl Slot {
    pub async fn start(binary: &Path, chunk: usize, width: usize, scale: f32) -> Result<Self> {
        ensure!(
            matches!(chunk, 4096 | 6144 | 8192)
                && (2..=DW).contains(&width)
                && (0.0..=2.0).contains(&scale),
            "invalid worker settings"
        );
        let models = crate::configured_models()?;
        let mut worker = Worker::launch(binary, chunk, models.len() > crate::MODELS.len()).await?;
        worker.self_test(scale, width).await?;
        Ok(Self {
            models,
            worker,
            chunk,
            width,
            prefix: None,
            checkpoints: Vec::with_capacity(MAX_CHECKPOINTS),
            pending: None,
        })
    }

    pub fn is_alive(&mut self) -> bool {
        self.worker.synced && matches!(self.worker.child.try_wait(), Ok(None))
    }

    pub async fn close(&mut self) -> Result<()> {
        self.worker.synced = false;
        self.worker.child.kill().await?;
        Ok(())
    }

    pub async fn prefill(
        &mut self,
        prompt: Prompt,
        params: &Value,
        cancelled: Cancelled<'_>,
    ) -> Result<Timing> {
        let start = Instant::now();
        self.pending = None;
        check(cancelled)?;
        let cache = params["cache_prompt"].as_bool().unwrap_or(true);
        let (mut prefix, images) =
            Prefix::new(prompt, params.get("messages").is_some(), self.chunk)?;
        ensure!(
            (prefix.variant.0 as usize) < self.models.len(),
            "model unavailable"
        );
        let n = prefix.ids.len();
        let mut staged = None;
        let shared = if let Some(old) = self.prefix.as_ref().filter(|_| cache) {
            staged = prefix
                .compare_stills(old, &images, &self.checkpoints, cancelled)
                .await?;
            prefix.shared(old)
        } else {
            0
        };
        let resume = self
            .prefix
            .as_ref()
            .is_some_and(|old| old.has_decode() && shared == old.ids.len());
        let cached = if resume {
            shared
        } else {
            self.checkpoints
                .iter()
                .copied()
                .rfind(|&x| x <= shared)
                .unwrap_or(0)
        };
        if let Some(old) = self.prefix.as_ref().filter(|old| cached > old.cold_until) {
            prefix.cold_until = prefix.common_tiles(old, old.cold_until);
        }
        let mut saves = if cache {
            prefix.plan.saves(&self.checkpoints, cached, shared)
        } else {
            Vec::new()
        };
        // A mixed path only publishes its last prompt row for retries.
        saves.retain(|&at| at <= prefix.cold_until || at == n);

        // Only a single global KV prefix exists. Drop every incompatible
        // descendant *before* writing a new branch, even on cancellation.
        for i in (0..self.checkpoints.len()).rev() {
            let at = self.checkpoints[i];
            if at > shared || !saves.contains(&at) {
                check(cancelled)?;
                self.worker.ack(&format!("drop {at}"), &[]).await?;
                self.checkpoints.remove(i);
            }
        }
        let prefix = if cache {
            self.prefix.insert(prefix)
        } else {
            self.prefix = None;
            &mut prefix
        };
        check(cancelled)?;
        // A full hit must still clear media and reset the RNG and penalties.
        let k = self
            .worker
            .begin(prefix.variant, params, resume.then_some(cached))
            .await?;
        if resume && cached == n {
            // There is no suffix forward to materialize the new prompt end.
            check(cancelled)?;
            self.worker.ack(&format!("save {n}"), &[]).await?;
            self.checkpoints.push(n);
        } else if !resume && cached > 0 {
            check(cancelled)?;
            self.worker.ack(&format!("restore {cached}"), &[]).await?;
        }
        let mut pos = cached;
        let mut images = images
            .into_iter()
            .enumerate()
            .skip_while(|(_, im)| im.start + im.count() <= cached)
            .peekable();
        for &end in prefix.plan.ends.iter().filter(|&&x| x > cached) {
            // Submit just in time, retaining the original start when the
            // checkpoint lands inside a still-needed image.
            while images.peek().is_some_and(|(_, im)| im.start < end) {
                check(cancelled)?;
                let (i, im) = images.next().unwrap();
                let key = &mut prefix.images[i];
                let data = if let Some((_, data)) = staged.take_if(|(j, _)| *j == i) {
                    data
                } else {
                    let (data, digest) = patches(im, cache, cancelled).await?;
                    key.patch_digest = digest;
                    data
                };
                let packed = prefix.packed[usize::from(key.video)];
                self.worker.vision(key, packed, &data).await?;
            }
            check(cancelled)?;
            let save = saves.contains(&end);
            self.worker
                .forward(pos, &prefix.ids[pos..end], save || end == n)
                .await?;
            if save {
                check(cancelled)?;
                self.worker.ack(&format!("save {end}"), &[]).await?;
                self.checkpoints.push(end);
            }
            pos = end;
        }
        check(cancelled)?;
        self.pending = Some((n, k));
        Ok(Timing {
            cache_n: cached,
            prompt_n: n - cached,
            prompt_ms: start.elapsed().as_secs_f64() * 1000.,
        })
    }

    pub async fn generate(
        &mut self,
        n: usize,
        params: &Value,
        forced: &[Vec<u32>],
        emit: &mut (dyn FnMut(Token) -> Result<bool> + Send),
        cancelled: Cancelled<'_>,
    ) -> Result<()> {
        let (expected, k) = self.pending.take().context("no pending prompt")?;
        let count = params["max_tokens"]
            .as_u64()
            .context("missing generation budget")? as usize;
        ensure!(
            n == expected && count > 0 && count <= CAP - n,
            "invalid generation bounds"
        );
        let width = if params["spec"] == "off" {
            1
        } else {
            self.width
        };
        let mut emitted = 0;
        // Publish once, only after consuming complete acknowledged blocks.
        // Until then the previous prompt checkpoints remain the sole fallback.
        let mut committed = Vec::new();

        // Forced header tokens consume budget and enter both KV histories,
        // but never consume sampling draws. Only branch points need logits.
        let mut choices: Vec<_> = forced.iter().map(Vec::as_slice).collect();
        ensure!(
            choices
                .iter()
                .all(|s| !s.is_empty() && s.iter().all(|&x| (x as usize) < VOCAB)),
            "invalid forced tool header"
        );
        while !choices.is_empty() {
            check(cancelled)?;
            let mut allowed: Vec<_> = choices.iter().map(|seq| seq[0]).collect();
            allowed.sort_unstable();
            allowed.dedup();
            let id = self.worker.best(&allowed).await?;
            check(cancelled)?;
            emitted += 1;
            if !emit(Token { id, probs: None })? || emitted == count {
                return Ok(());
            }
            choices.retain(|seq| seq[0] == id);
            for seq in &mut choices {
                *seq = &seq[1..];
            }
            let last = choices[0].is_empty();
            ensure!(
                choices.iter().all(|s| s.is_empty() == last),
                "ambiguous tool header"
            );
            let logits = last || choices.iter().any(|s| s[0] != choices[0][0]);
            check(cancelled)?;
            self.worker.forward(n + emitted - 1, &[id], logits).await?;
            committed.push(id);
            if last {
                break;
            }
        }

        let mut anchor = None;
        'decode: while emitted < count {
            check(cancelled)?;
            // The last sample is the uncommitted anchor of the next block.
            let pos = n + emitted - usize::from(anchor.is_some());
            let block = self
                .worker
                .sample(anchor, pos, width.min(count - emitted), k)
                .await?;
            let rows = block.len();
            for (i, token) in block.into_iter().enumerate() {
                check(cancelled)?;
                let id = token.id;
                if let Some(input) = anchor.replace(id) {
                    committed.push(input);
                }
                emitted += 1;
                if !emit(token)? || EOS.contains(&id) {
                    if i + 1 != rows {
                        // More inputs have already entered the draft ring.
                        return Ok(());
                    }
                    break 'decode;
                }
            }
        }
        if let Some(prefix) = &mut self.prefix {
            check(cancelled)?;
            debug_assert_eq!(prefix.ids.len(), n);
            debug_assert_eq!(committed.len() + 1, emitted);
            prefix.ids.extend(committed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod gpu;
#[cfg(test)]
mod step_scores;

// Re-exec the Rust test binary as a CPU worker. Keep the libtest banner off
// the binary RPC pipe. The HTTP tests use this same executable fixture.
#[cfg(test)]
pub(crate) fn mock_worker(dir: &Path, tokens: &[u32]) -> Result<std::path::PathBuf> {
    use std::{fs, os::unix::fs::symlink};
    symlink(std::env::current_exe()?, dir.join("host"))?;
    fs::write(dir.join("tokens"), serde_json::to_vec(tokens)?)?;
    let exe = dir.join("mock-worker.sh");
    fs::write(
        &exe,
        r#"#!/bin/sh
cd "${0%/*}" || exit 1
exec 3>&1
export KOTOWARI_MOCK_SLOT=1
exec ./host --exact slot::tests::worker_pipe --nocapture >/dev/null
"#,
    )?;
    Ok(exe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::BTreeMap,
        fs,
        io::{BufRead, Read, Write as _},
    };

    fn fixture() -> Result<()> {
        let mut input = std::io::stdin().lock();
        let mut output = fs::OpenOptions::new().write(true).open("/proc/self/fd/3")?;
        let mut trace = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open("commands")?;
        let tokens: Vec<u32> = serde_json::from_slice(&fs::read("tokens")?)?;
        fs::write("pid", std::process::id().to_string())?;
        let mut cache = BTreeMap::new();
        let (mut pos, mut count, mut k) = (0usize, 0, 0usize);
        let (mut state, mut logits) = (0u32, false);
        let mut variant = String::new();
        if std::env::var_os("KOTOWARI_DELTA_FILE").is_some() {
            writeln!(output, "ready delta1")?;
        } else {
            writeln!(output, "ready")?;
        }
        loop {
            let mut line = String::new();
            if input.read_line(&mut line)? == 0 {
                return Ok(());
            }
            trace.write_all(line.as_bytes())?;
            let args: Vec<_> = line.split_ascii_whitespace().collect();
            let arg = |i: usize| args[i].parse::<usize>().unwrap();
            let mut response = String::new();
            match args[0] {
                "begin" => {
                    assert_eq!(args.len(), 11);
                    variant = args[1..=2].join(" ");
                    (pos, count, k) = (0, 0, arg(10));
                    (state, logits) = (0, false);
                }
                "resume" => {
                    assert_eq!(args.len(), 12);
                    assert_eq!(pos, arg(1));
                    assert_eq!(variant, args[2..=3].join(" "));
                    assert!(logits);
                    (count, k) = (0, arg(11));
                }
                "vision" => input.read_exact(&mut vec![0; arg(2) * arg(3) * PATCH_BYTES])?,
                "forward" => {
                    while Path::new("pause").exists() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    assert_eq!(pos, arg(1));
                    assert!(cache.keys().all(|&at| at <= pos));
                    let mut data = vec![0; 4 * arg(2)];
                    input.read_exact(&mut data)?;
                    // Include block shape in the result to catch reusing a
                    // numerically incompatible prefix with identical tokens.
                    state = data.iter().fold(state ^ arg(2) as u32, |acc, &x| {
                        acc.wrapping_mul(37).wrapping_add(x.into())
                    });
                    pos += arg(2);
                    logits = arg(3) == 1;
                }
                "save" => {
                    assert!(logits && pos == arg(1) && cache.len() < MAX_CHECKPOINTS);
                    assert!(cache.insert(pos, (variant.clone(), state)).is_none());
                }
                "drop" => assert!(cache.remove(&arg(1)).is_some()),
                "restore" => {
                    pos = arg(1);
                    assert_eq!(cache[&pos].0, variant);
                    state = cache[&pos].1;
                    logits = true;
                }
                "scores" => output.write_all(&vec![0; VOCAB * 4])?,
                "memory" => response.push_str(" 300 400"),
                "best" => {
                    assert!(logits && arg(1) == args.len() - 2);
                    write!(response, " {}", args.last().unwrap())?;
                }
                "first" | "next" => {
                    let first = args[0] == "first";
                    let limit = if first {
                        if fs::remove_file("crash").is_ok() {
                            std::process::exit(1);
                        }
                        assert!(logits);
                        1
                    } else {
                        assert_eq!(arg(2), pos);
                        arg(3).min(64 - pos % 64)
                    };
                    for _ in 0..limit {
                        let id = if tokens.is_empty() {
                            state.wrapping_add(count as u32) % 200000
                        } else {
                            *tokens.get(count).unwrap_or(&200008)
                        };
                        write!(response, " {id}")?;
                        if k > 0 {
                            response.push_str(" -0.5");
                            for i in 0..k {
                                write!(response, " {i} -{}", i + 1)?;
                            }
                        }
                        count += 1;
                        pos += usize::from(!first);
                        if EOS.contains(&id) {
                            break;
                        }
                    }
                }
                "bad" => response.push_str(" malformed"),
                "stall" => continue,
                _ => panic!("unexpected RPC"),
            }
            writeln!(output, "ok{response}")?;
        }
    }

    #[tokio::test]
    async fn worker_pipe() -> Result<()> {
        if std::env::var_os("KOTOWARI_MOCK_SLOT").is_some() {
            return fixture();
        }
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[17, 18, 19, 200008])?;
        let mut slot = Slot::start(&exe, 8192, 8, 1.).await?;
        let params = json!({"max_tokens":10, "seed":-1, "n_probs":2});
        slot.prefill(prompt(61), &params, &|| false).await?;
        let mut seen = Vec::new();
        slot.generate(
            61,
            &params,
            &[vec![1, 3, 4], vec![1, 2, 4]],
            &mut |t| {
                assert_eq!(t.probs.is_some(), t.id >= 17);
                seen.push(t.id);
                Ok(true)
            },
            &|| false,
        )
        .await?;
        assert_eq!(seen, [1, 3, 4, 17, 18, 19, 200008]);
        let log = fs::read_to_string(dir.path().join("commands"))?;
        assert!(log.contains("begin 0 0 1 0.95 20 0 0 0 18446744073709551615 2\n"));
        assert!(log.contains("best 2 2 3\nforward 62 1 0\nforward 63 1 1\nfirst\nnext 17 64 6\n"));
        let hit = slot.prefill(prompt(61), &params, &|| false).await?;
        assert_eq!(hit.cache_n, 61);
        assert!(slot.worker.ack("bad", &[]).await.is_err());
        assert!(!slot.is_alive());
        slot.close().await
    }

    #[tokio::test]
    async fn live_decode_matches_only_the_complete_committed_tail() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[17, 18, 19, 200008])?;
        let mut slot = Slot::start(&exe, 4096, 8, 1.).await?;
        let params = json!({"max_tokens": 10, "seed": 37});
        let trace = || fs::read_to_string(dir.path().join("commands")).unwrap();
        let mut p = prompt(61);
        for turn in 0..3 {
            let n = p.ids.len();
            let timing = slot.prefill(p.clone(), &params, &|| false).await?;
            if turn > 0 {
                assert_eq!((timing.cache_n, timing.prompt_n), (n - 2, 2));
                assert!(trace().ends_with(&format!("forward {} 2 1\nsave {n}\n", n - 2)));
            }
            let mut ids = vec![];
            slot.generate(
                n,
                &params,
                &[vec![1, 3, 4]],
                &mut |t| {
                    ids.push(t.id);
                    // HTTP ends the stream on EOT, including the end of a verified block.
                    Ok(!EOS.contains(&t.id))
                },
                &|| false,
            )
            .await?;
            assert_eq!(ids, [1, 3, 4, 17, 18, 19, 200008]);
            p.ids.extend(ids);
            p.ids.push(27);
        }
        assert_eq!(trace().matches("resume ").count(), 3); // includes startup
        p.ids.truncate(p.ids.len() - 2);
        let end = p.ids.len();
        let retry = json!({"spec":"off","seed":123,"n_probs":1});
        let exact = slot.prefill(p.clone(), &retry, &|| false).await?;
        assert_eq!((exact.cache_n, exact.prompt_n), (end, 0));
        assert!(trace().ends_with(&format!(
            "resume {end} 0 0 1 0.95 20 0 0 0 123 1\nsave {end}\n"
        )));
        assert_eq!(
            slot.prefill(p.clone(), &params, &|| false).await?.cache_n,
            end
        );
        assert!(trace().ends_with(&format!("restore {end}\n")));
        // An edit inside a mixed prefix must not reinterpret it as a cold tile.
        p.ids[end - 1] += 1;
        assert_eq!(slot.prefill(p, &params, &|| false).await?.cache_n, 0);
        slot.close().await
    }

    #[tokio::test]
    async fn decode_fallback_covers_interruption_disable_and_changed_history() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[17, 18, 19, 20, 21, 22])?;
        let mut slot = Slot::start(&exe, 4096, 8, 1.).await?;
        let initial = prompt(256);
        let params = json!({"max_tokens": 5});
        for case in [
            "partial", "cancel", "token", "key", "variant", "disabled", "append",
        ] {
            let mut p = initial.clone();
            slot.prefill(p.clone(), &params, &|| false).await?;
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let result = slot
                .generate(
                    256,
                    &params,
                    &[],
                    &mut |t| {
                        if case == "cancel" && t.id == 18 {
                            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        Ok(case != "partial" || t.id != 18)
                    },
                    &|| cancel.load(std::sync::atomic::Ordering::Relaxed),
                )
                .await;
            assert_eq!(result.is_err(), case == "cancel");
            p.ids.extend([17, 18, 19, 20, 21, 22]);
            let mut opts = params.clone();
            let expected = match case {
                "token" => {
                    p.ids[259] += 1;
                    256
                }
                "key" => {
                    p.cache_key = "other".into();
                    0
                }
                "variant" => {
                    p.variant = (1, 0.);
                    0
                }
                "disabled" => {
                    opts["cache_prompt"] = false.into();
                    0
                }
                "append" => 260,
                _ => 256,
            };
            let timing = slot.prefill(p, &opts, &|| false).await?;
            assert_eq!(timing.cache_n, expected, "{case}");
            if case == "disabled" {
                assert!(slot.prefix.is_none() && slot.checkpoints.is_empty());
            }
        }
        assert_eq!(
            fs::read_to_string(dir.path().join("commands"))?
                .matches("resume 260 ")
                .count(),
            1
        );
        slot.close().await
    }

    #[test]
    fn live_tail_respects_media_identity_and_sp_bits() {
        let mut p = prompt(512);
        p.variant = (1, 1.);
        p.images.push(ImageInput {
            start: 490,
            h: 4,
            w: 8,
            digest: [1; 32],
            data: Default::default(),
            video: None,
        });
        let mut old = prefix(p.clone());
        old.ids.extend([21, 22, 23]);
        p.ids.extend([21, 22, 23, 24]);
        assert_eq!(prefix(p.clone()).shared(&old), 515);
        p.variant.1 = f32::from_bits(1.0f32.to_bits() + 1);
        assert_eq!(prefix(p.clone()).shared(&old), 0);
        p.variant.1 = 1.;
        p.images[0].digest[0] += 1;
        assert!(prefix(p.clone()).shared(&old) <= 490);
        p.images[0].digest[0] -= 1;
        p.images[0].start = 491;
        assert!(prefix(p).shared(&old) <= 490);
    }

    #[tokio::test]
    async fn interruption_keeps_only_acknowledged_prefixes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[])?;
        let mut slot = Slot::start(&exe, 4096, 8, 1.).await?;
        let params = json!({"max_tokens":8});
        let trace = || fs::read_to_string(dir.path().join("commands")).unwrap();
        let p = prompt(5296);
        let abort = || trace().ends_with("save 1024\n");
        assert!(slot.prefill(p.clone(), &params, &abort).await.is_err());
        let timing = slot.prefill(p.clone(), &params, &|| false).await?;
        assert_eq!(timing.cache_n, 1024);
        let mut before = Vec::new();
        slot.generate(
            5296,
            &params,
            &[],
            &mut |t| {
                before.push(t.id);
                Ok(before.len() < 2) // stop within a speculative block
            },
            &|| false,
        )
        .await?;
        let mut fork = p.clone();
        fork.ids[4999] += 1;
        let abort = || trace().ends_with("forward 4096 1024 1\n");
        assert!(slot.prefill(fork, &params, &abort).await.is_err());
        assert!(slot.is_alive());
        let timing = slot.prefill(p.clone(), &params, &|| false).await?;
        assert_eq!(timing.cache_n, 4096);
        let mut after = Vec::new();
        slot.generate(
            5296,
            &params,
            &[],
            &mut |t| {
                after.push(t.id);
                Ok(true)
            },
            &|| false,
        )
        .await?;
        assert_eq!(&after[..2], before);
        let cold = json!({"cache_prompt": false, "spec":"off", "max_tokens":8});
        assert_eq!(slot.prefill(p, &cold, &|| false).await?.cache_n, 0);
        assert!(slot.checkpoints.is_empty());
        let mut reference = Vec::new();
        slot.generate(
            5296,
            &cold,
            &[],
            &mut |t| {
                reference.push(t.id);
                Ok(true)
            },
            &|| false,
        )
        .await?;
        assert_eq!(after, reference);

        // Dropping the RPC future itself is different from a disconnected
        // client. Its incomplete frame requires the owner to discard the pipe.
        tokio::select! {
            biased;
            _ = slot.worker.ack("stall", &[]) => panic!("unexpected reply"),
            _ = std::future::ready(()) => (),
        }
        assert!(!slot.is_alive());
        slot.close().await
    }

    #[tokio::test]
    async fn delta_handshake_and_variant_cache_isolation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[])?;
        let dual = std::env::var_os("KOTOWARI_DELTA_FILE").is_some();
        assert!(Worker::launch(&exe, 4096, !dual).await.is_err());
        let mut slot = Slot::start(&exe, 4096, 8, 1.).await?;
        let mut p = prompt(129);
        let params = json!({});
        slot.models = &crate::MODELS;
        p.variant = (2, 0.);
        assert!(slot.prefill(p.clone(), &params, &|| false).await.is_err());

        slot.models = &crate::DUAL_MODELS;
        for variant in [(0, 0.), (2, 0.), (3, 0.), (3, 1.), (1, 1.), (0, 0.)] {
            p.variant = variant;
            assert_eq!(
                slot.prefill(p.clone(), &params, &|| false).await?.cache_n,
                0
            );
            assert_eq!(
                slot.prefill(p.clone(), &params, &|| false).await?.cache_n,
                129
            );
        }
        p.variant = (2, 0.);
        for k in [0, 11] {
            slot.prefill(p.clone(), &json!({"top_k": k}), &|| false)
                .await?;
        }
        let log = fs::read_to_string(dir.path().join("commands"))?;
        for expected in [
            "begin 0 0 1 0.95 20 ",
            "begin 1 1 1 0.95 20 ",
            "begin 2 0 1 0.95 64 ",
            "begin 3 1 1 0.95 64 ",
            "begin 2 0 1 0.95 0 ",
            "begin 2 0 1 0.95 11 ",
        ] {
            assert!(
                log.contains(expected),
                "missing sampler settings: {expected}"
            );
        }
        for invalid in [(2, 1.), (3, 3.), (4, 0.)] {
            p.variant = invalid;
            assert!(slot.prefill(p.clone(), &params, &|| false).await.is_err());
        }
        slot.close().await
    }

    #[tokio::test]
    async fn long_forks_are_bounded_and_reset_on_namespace_change() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[])?;
        let mut slot = Slot::start(&exe, 8192, 8, 1.).await?;
        let mut p = prompt(262144);
        for (edit, expected) in [(0, 0), (8600, 8192), (171000, 155648), (171000, 163840)] {
            p.ids[edit] += 1;
            let timing = slot.prefill(p.clone(), &json!({}), &|| false).await?;
            assert_eq!(timing.cache_n, expected);
            assert_eq!(timing.cache_n + timing.prompt_n, p.ids.len());
            assert_eq!(slot.checkpoints.len(), MAX_CHECKPOINTS);
        }
        for (variant, key) in [((0, 0.), "b"), ((1, 0.), "b"), ((1, 1.), "b")] {
            p.variant = variant;
            p.cache_key = key.into();
            assert_eq!(
                slot.prefill(p.clone(), &json!({}), &|| false)
                    .await?
                    .cache_n,
                0
            );
            let hit = slot
                .prefill(p.clone(), &json!({"seed":7}), &|| false)
                .await?;
            assert_eq!(hit.prompt_n, 0);
        }
        let trace = fs::read_to_string(dir.path().join("commands"))?;
        assert!(trace.contains("forward 8192 8192 0\n"));
        slot.close().await
    }

    #[tokio::test]
    async fn partial_image_replays_at_original_offset_then_skips_completed_rows() -> Result<()> {
        use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

        let image = |color| -> Result<ImageInput> {
            let mut png = Vec::new();
            PngEncoder::new(&mut png).write_image(
                &vec![color; 336 * 168 * 3],
                336,
                168,
                ExtendedColorType::Rgb8,
            )?;
            let mut im = crate::media::image_bytes(png)?;
            im.start = 480;
            Ok(im)
        };
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[])?;
        let mut slot = Slot::start(&exe, 8192, 8, 1.).await?;
        let trace = || fs::read_to_string(dir.path().join("commands")).unwrap();
        let mut p = prompt(1536);
        p.images.push(image(0)?);
        p.ids[480..552].fill(200092);
        let abort = || trace().ends_with("save 512\n");
        assert!(slot.prefill(p.clone(), &json!({}), &abort).await.is_err());
        let resume = slot.prefill(p.clone(), &json!({}), &|| false).await?;
        assert_eq!(resume.cache_n, 512);
        assert!(trace().contains("restore 512\nvision 480 12 24\nforward 512 40 1\n"));
        p.ids[558] += 1;
        let same = slot.prefill(p.clone(), &json!({}), &|| false).await?;
        assert_eq!(same.cache_n, 552);
        assert_eq!(trace().matches("vision 480 ").count(), 2);
        p.images[0] = image(255)?;
        let changed = slot.prefill(p.clone(), &json!({}), &|| false).await?;
        assert_eq!(changed.cache_n, 256);
        assert_eq!(trace().matches("vision 480 ").count(), 3);
        p.images[0].data = Default::default();
        p.images[0].digest = [0; 32];
        let err = slot.prefill(p, &json!({}), &|| false).await.unwrap_err();
        assert!(err.is::<ImageDecodeError>() && slot.is_alive());
        slot.close().await
    }

    #[tokio::test]
    async fn reencoded_stills_compare_the_complete_worker_payload() -> Result<()> {
        use image::{
            ExtendedColorType, ImageEncoder,
            codecs::png::{CompressionType, FilterType, PngEncoder},
        };
        let request = |compression, last| -> Result<Prompt> {
            let mut p = prompt(1536);
            for (start, color) in [(480, 31), (950, last)] {
                let mut png = Vec::new();
                let mut rgb = vec![17; 336 * 168 * 3];
                *rgb.last_mut().unwrap() = color;
                PngEncoder::new_with_quality(&mut png, compression, FilterType::NoFilter)
                    .write_image(&rgb, 336, 168, ExtendedColorType::Rgb8)?;
                let mut im = crate::media::image_bytes(png)?;
                im.start = start;
                p.ids[start..start + im.count()].fill(200092);
                p.images.push(im);
            }
            Ok(p)
        };
        let a = request(CompressionType::Best, 47)?;
        let b = request(CompressionType::Uncompressed, 47)?;
        assert_ne!(a.images[0].digest, b.images[0].digest);
        let dir = tempfile::tempdir()?;
        let exe = mock_worker(dir.path(), &[])?;
        let mut slot = Slot::start(&exe, 8192, 8, 1.).await?;
        let params = json!({});
        let trace = || fs::read_to_string(dir.path().join("commands")).unwrap();
        slot.prefill(a.clone(), &params, &|| false).await?;
        for p in [b.clone(), b.clone(), a.clone()] {
            assert_eq!(slot.prefill(p, &params, &|| false).await?.cache_n, 1536);
        }
        assert_eq!(trace().matches("vision 480 ").count(), 1);
        assert_eq!(trace().matches("vision 950 ").count(), 1);

        // A failed probe has not touched the previous branch or the pipe.
        let mut bad = b.clone();
        bad.images[1].data = Default::default();
        let before = trace();
        let err = slot.prefill(bad, &params, &|| false).await.unwrap_err();
        assert!(err.is::<ImageDecodeError>());
        assert_eq!(before, trace());
        assert_eq!(slot.prefill(a, &params, &|| false).await?.cache_n, 1536);

        // A single changed blue byte in the final pixel must miss.
        let changed = request(CompressionType::Uncompressed, 48)?;
        assert_eq!(
            slot.prefill(changed, &params, &|| false).await?.cache_n,
            552
        );
        assert_eq!(trace().matches("vision 480 ").count(), 1);
        assert_eq!(trace().matches("vision 950 ").count(), 2);
        let restored = request(CompressionType::Best, 48)?;
        assert_eq!(
            slot.prefill(restored, &params, &|| false).await?.cache_n,
            1536
        );
        slot.close().await
    }

    #[tokio::test]
    async fn still_probe_requires_a_compatible_covering_checkpoint() -> Result<()> {
        let mut p = prompt(1536);
        p.images.push(ImageInput {
            data: Default::default(),
            digest: [1; 32],
            video: None,
            start: 480,
            h: 12,
            w: 24,
        });
        let mut old = prefix(p.clone());
        old.images[0].patch_digest = Some([7; 32]);
        // Cancellation is sampled just before decoding. No ineligible
        // comparison should ever attempt to decode this empty payload.
        let mut exact = prefix(p.clone());
        exact
            .compare_stills(&old, &p.images, &[552], &|| true)
            .await?;
        assert_eq!(exact.images[0].patch_digest, Some([7; 32]));
        p.images[0].digest = [2; 32];
        for i in 0..7 {
            let mut next = prefix(p.clone());
            let mut end = 552;
            match i {
                0 => end = 512,
                1 => next.cache_key = "different".into(),
                2 => next.variant = (1, 0.),
                3 => next.ids[470] += 1,
                4 => next.plan.ends[1] -= 1,
                5 => next.images[0].linear_rows += 4,
                _ => next.images[0].start += 1,
            }
            next.compare_stills(&old, &p.images, &[end], &|| true)
                .await?;
            assert!(next.images[0].patch_digest.is_none());
        }
        let mut next = prefix(p.clone());
        let err = next
            .compare_stills(&old, &p.images, &[552], &|| true)
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "request cancelled");
        assert_eq!(next.shared(&old), 256);
        Ok(())
    }

    fn prompt(n: usize) -> Prompt {
        Prompt {
            ids: vec![11; n],
            images: vec![],
            variant: (0, 0.),
            cache_key: String::new(),
        }
    }

    fn prefix(p: Prompt) -> Prefix {
        Prefix::new(p, true, 8192).unwrap().0
    }

    #[test]
    fn compares_the_whole_cold_schedule_and_namespace() {
        let mut p = prompt(5296);
        let first = prefix(p.clone());
        assert_eq!(first.shared(&prefix(p.clone())), 5296);
        p.ids[4999] = 7;
        assert_eq!(first.shared(&prefix(p.clone())), 4096);
        p.ids[4999] = 11;
        let mut changed = prefix(p.clone());
        changed.plan.ends[2] -= 1;
        assert_eq!(first.shared(&changed), 256);
        p.cache_key = "other".into();
        assert_eq!(first.shared(&prefix(p.clone())), 0);
        p.cache_key.clear();
        p.variant = (1, 0.);
        assert_eq!(first.shared(&prefix(p.clone())), 0);
        let sp = prefix(p.clone());
        p.variant.1 = 1.;
        assert_eq!(sp.shared(&prefix(p)), 0);
    }

    #[test]
    fn small_image_pack_changes_invalidate_only_the_affected_suffix() {
        let mut p = prompt(2048);
        let image = |start, h, w| ImageInput {
            data: Default::default(),
            digest: [1; 32],
            video: None,
            start,
            h,
            w,
        };
        p.images.push(image(519, 6, 8));
        let one = prefix(p.clone());
        p.images.push(image(1000, 6, 8));
        let two = prefix(p.clone());
        assert_eq!(one.images[0].linear_rows, 48);
        assert_eq!(two.images[0].linear_rows, 96);
        assert_eq!(one.shared(&two), 512);
        p.images[0] = image(519, 12, 36);
        let two = prefix(p.clone());
        p.images.pop();
        let one = prefix(p);
        assert_eq!(one.images[0].linear_rows, 432);
        assert_eq!(two.images[0].linear_rows, 432);
        assert!(one.shared(&two) >= 627);
    }

    #[test]
    fn images_are_position_and_grid_sensitive_and_end_at_a_checkpoint() {
        let mut p = prompt(2048);
        p.images.push(ImageInput {
            data: Default::default(),
            digest: [1; 32],
            video: None,
            start: 519,
            h: 12,
            w: 36,
        });
        let a = prefix(p.clone());
        assert!(a.plan.ends.contains(&627));
        p.ids[630] += 1;
        assert_eq!(a.shared(&prefix(p.clone())), 627);
        p.images[0].digest = [2; 32];
        assert_eq!(a.shared(&prefix(p.clone())), 512);
        p.images[0].digest = [1; 32];
        p.images[0].start = 511;
        assert_eq!(a.shared(&prefix(p.clone())), 256);
        p.images[0].start = 519;
        (p.images[0].h, p.images[0].w) = (36, 12);
        assert_eq!(a.shared(&prefix(p.clone())), 512);
        p.images.clear();
        assert_eq!(a.shared(&prefix(p)), 512);
    }

    #[test]
    fn sparse_saves_learn_long_forks_without_unbounded_transfers() {
        for chunk in [4096, 6144, 8192] {
            for n in [1, 127, 128, 129, 4095, 8192, 8193, CAP - 1, CAP] {
                let plan = Plan::new(&vec![42; n], &[], false, chunk);
                let mut pos = 0;
                for &end in &plan.ends {
                    assert!((1..=chunk).contains(&(end - pos)));
                    pos = end;
                }
                assert_eq!(pos, n);
                let saves = plan.saves(&[], 0, 0);
                assert!(saves.len() <= MAX_CHECKPOINTS);
                assert_eq!(saves.last(), Some(&n));
                assert!(saves.windows(2).all(|pair| pair[0] < pair[1]));
            }
        }
        let mut p = prompt(262144);
        let first = prefix(p.clone());
        let saved = first.plan.saves(&[], 0, 0);
        assert!(saved.contains(&8192));
        assert!(saved.contains(&32768));
        p.ids[171000] += 1;
        let second = prefix(p);
        let branch = first.shared(&second);
        assert_eq!(branch, 163840);
        let cached = saved.iter().copied().rfind(|&at| at <= branch).unwrap();
        let updated = second.plan.saves(&saved, cached, branch);
        assert!(updated.contains(&branch));
        assert!(updated.contains(&cached));
        assert_eq!(updated.len(), MAX_CHECKPOINTS);
    }

    #[test]
    fn chat_landmarks_preserve_tools_and_full_turns() {
        let mut p = prompt(65536);
        p.ids[4095..4098].copy_from_slice(&[200008, 200022, 1556]);
        p.ids[65533..].copy_from_slice(&[200008, 200022, 140680]);
        let mut prev = prefix(p.clone());
        let mut saved = prev.plan.saves(&[], 0, 0);
        for _ in 0..16 {
            let n = p.ids.len();
            p.ids.resize(n + 3072, 9);
            p.ids[n + 1021..n + 1024].copy_from_slice(&[200008, 200022, 21188]);
            p.ids[n + 3069..].copy_from_slice(&[200008, 200022, 140680]);
            let current = prefix(p.clone());
            let common = prev.shared(&current);
            assert_eq!(common, n);
            assert!(saved.contains(&common));
            saved = current.plan.saves(&saved, common, common);
            assert!(saved.contains(&4096));
            assert!(saved.len() <= MAX_CHECKPOINTS);
            prev = current;
        }
        p.ids[4100] += 1;
        assert_eq!(prev.shared(&prefix(p)), 4096);
    }

    #[test]
    fn sample_blocks_preserve_chosen_then_top_and_reject_bad_frames() {
        let block = samples("12 -3 30 -1 20 -2 200008 -2 30 -1 200008 -2", 2, 8).unwrap();
        assert_eq!(block.len(), 2);
        assert_eq!(block[0].id, 12);
        assert_eq!(block[0].probs, Some(vec![(12, -3.), (30, -1.), (20, -2.)]));
        for reply in ["", "10", "3 -1 4", "7 NaN 8 -1", "202048 -1 9 -2"] {
            assert!(samples(reply, 1, 8).is_err());
        }
        assert!(samples("1 2", 0, 1).is_err());
        assert!(samples("200001 5", 0, 8).is_err());
    }
}
