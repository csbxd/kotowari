//! Validate the fixed BF16 checkpoint and write the CUDA loader's byte-offset tables.
use std::{
    collections::BTreeMap,
    fmt::Write,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{CAP, VOCAB};

const H: usize = 6656;
const FF: usize = 19968;
const LAYERS: usize = 52;

/// Bind the entire native reference to the publisher's BF16 release. This is
/// intentionally separate from the header-only checks at service startup.
pub fn verify_checkpoint(model: &Path) -> Result<Value> {
    const REVISION: &str = "3e1508a670e83a619ee9b7d932455bfc4b752ede";
    const DIGEST: &str = "e78663de494014c0e985e81746fa8dbb6fe43227af3e3a91bda5abd53d1372dd";
    let list = fs::read(model.join("SHA256SUMS")).context("read Coder393 BF16/SHA256SUMS")?;
    // Authenticate the file list before resolving any paths from it.
    ensure!(
        format!("{:x}", Sha256::digest(&list)) == DIGEST,
        "manifest does not match the pinned Coder393 BF16 release"
    );
    let mut files = 0_u32;
    let mut bytes = 0_u64;
    let mut buf = vec![0_u8; 1024 * 1024];
    for line in std::str::from_utf8(&list)?.lines() {
        let (expected, name) = line.split_once("  ").context("invalid manifest entry")?;
        let mut file = File::open(model.join(name)).with_context(|| format!("open {name}"))?;
        let mut digest = Sha256::new();
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            digest.update(&buf[..n]);
            bytes += n as u64;
        }
        ensure!(
            format!("{:x}", digest.finalize()) == expected,
            "digest mismatch for {name}"
        );
        files += 1;
    }
    ensure!(files == 23, "incomplete Coder393 BF16 checkpoint");
    Ok(json!({
        "repository": "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
        "revision": REVISION, "subdir": "BF16", "manifest_sha256": DIGEST,
        "files": files, "bytes": bytes, "verified": true
    }))
}

fn config(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

fn check(section: &str, actual: &Value, expected: Value) -> Result<()> {
    for (key, value) in expected.as_object().unwrap() {
        ensure!(
            actual[key] == *value,
            "unsupported {section}.{key}: expected {value}, got {}",
            actual[key]
        );
    }
    Ok(())
}

fn validate_config(model: &Path) -> Result<Vec<bool>> {
    let root = config(&model.join("config.json"))?;
    check(
        "config",
        &root,
        json!({
            "image_token_id": 200092, "video_token_id": 200091, "projector_hidden_act": "gelu"
        }),
    )?;
    let text = &root["text_config"];
    check(
        "text_config",
        text,
        json!({
            "vocab_size": VOCAB, "hidden_size": H, "intermediate_size": FF,
            "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
            "num_hidden_layers": LAYERS, "sliding_window": 2048,
            "qk_scale_factor": 3.87, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
            "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
            "max_position_embeddings": CAP,
        }),
    )?;
    let kinds = text["layer_types"]
        .as_array()
        .context("missing text layer_types")?;
    let theta = text["layer_rope_theta"]
        .as_array()
        .context("missing layer_rope_theta")?;
    ensure!(
        kinds.len() == LAYERS && theta.len() == LAYERS,
        "invalid text layer count"
    );
    for i in 0..LAYERS {
        let (kind, scale) = if i % 4 == 3 {
            ("full_attention", 0.0)
        } else {
            ("sliding_attention", 500000.0)
        };
        ensure!(
            kinds[i] == kind && theta[i].as_f64() == Some(scale),
            "unsupported attention or RoPE at text layer {i}"
        );
    }

    let vision = &root["vision_config"];
    check(
        "vision_config",
        vision,
        json!({
            "hidden_size": 1536, "intermediate_size": 8960, "num_hidden_layers": 50,
            "num_attention_heads": 16, "layer_norm_eps": 1e-5, "patch_size": 14,
            "patch_temporal": 2, "pos_emb_height": 32, "pos_emb_width": 32, "merge_size": 2,
            "use_ij_pos_encoding": true, "hidden_act": "gelu",
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        }),
    )?;
    let kinds = vision["layer_types"]
        .as_array()
        .context("missing vision layer_types")?;
    ensure!(
        kinds.len() == 50
            && kinds
                .iter()
                .all(|v| v == "window_attention" || v == "full_attention")
            && kinds.iter().any(|v| v == "window_attention")
            && kinds.iter().any(|v| v == "full_attention"),
        "invalid vision layer_types"
    );

    let processor = config(&model.join("processor_config.json"))?;
    check(
        "image_processor",
        &processor["image_processor"],
        json!({
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "max_image_tokens": 4096, "patch_size": 14, "temporal_patch_size": 2,
            "merge_size": 2, "resample": 1, "rescale_factor": 1.0 / 255.0,
            "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
        }),
    )?;
    check(
        "video_processor",
        &processor["video_processor"],
        json!({
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "max_video_frame_tokens": 256, "patch_size": 14, "temporal_patch_size": 2,
            "merge_size": 2, "resample": 1, "rescale_factor": 1.0 / 255.0,
            "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
            "fps": 2.0, "do_sample_frames": true, "num_frames": 600, "return_metadata": true,
            "video_processor_type": "MuseGlimmerVideoProcessor", "video_compression_ratio": 4,
        }),
    )?;
    let draft = config(&model.join("DFlash-2/config.json"))?;
    check("DFlash-2", &draft, json!({"sliding_window": 2048}))?;
    check(
        "dflash_config",
        &draft["dflash_config"],
        json!({
            "target_layer_ids": [1, 13, 25, 37, 49], "mask_token_id": 201818
        }),
    )?;
    Ok(kinds.iter().map(|v| v == "full_attention").collect())
}

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

// Preserve duplicate JSON keys so they get the same validation as duplicates
// across shards. Deserializing into a map would silently keep the last value.
fn tensor_entries(bytes: &[u8]) -> Result<Vec<(String, Tensor)>> {
    struct Entries;
    impl<'de> serde::de::Visitor<'de> for Entries {
        type Value = Vec<(String, Tensor)>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a safetensors header")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut entries = Vec::new();
            while let Some(key) = map.next_key::<String>()? {
                if key == "__metadata__" {
                    map.next_value::<BTreeMap<String, String>>()?;
                } else {
                    entries.push((key, map.next_value()?));
                }
            }
            Ok(entries)
        }
    }

    let mut parser = serde_json::Deserializer::from_slice(bytes);
    let entries = serde::Deserializer::deserialize_map(&mut parser, Entries)?;
    parser.end()?;
    Ok(entries)
}

struct Source {
    file: PathBuf,
    offset: u64,
    shape: Vec<usize>,
}

#[derive(Default)]
struct Index {
    sources: BTreeMap<String, Source>,
    lines: String,
}

impl Index {
    fn shard(&mut self, path: &Path) -> Result<()> {
        let name = path.to_str().context("checkpoint path is not UTF-8")?;
        ensure!(
            !name.contains(char::is_whitespace),
            "whitespace in checkpoint path {name}"
        );
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let len = u64::from_le_bytes(prefix);
        ensure!(
            len <= 100_000_000 && len + 8 <= size,
            "invalid safetensors header length"
        );
        let base = len + 8;
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes)?;
        let mut entries = tensor_entries(&bytes)?;
        entries.sort_unstable_by_key(|(_, tensor)| tensor.data_offsets[0]);

        // Validate every span against the actual shard, including the draft model.
        let mut cursor = 0;
        for (key, tensor) in entries {
            ensure!(tensor.dtype == "BF16", "{key}: expected BF16");
            let [start, end] = tensor.data_offsets;
            let bytes = tensor
                .shape
                .iter()
                .try_fold(2_u64, |n, dim| n.checked_mul(*dim as u64));
            ensure!(
                start == cursor && start < end && end <= size - base && bytes == Some(end - start),
                "{key}: invalid safetensors byte range"
            );
            cursor = end;
            let source = Source {
                file: path.to_owned(),
                offset: base + start,
                shape: tensor.shape,
            };
            ensure!(
                self.sources.insert(key.clone(), source).is_none(),
                "duplicate tensor {key}"
            );
        }
        ensure!(cursor == size - base, "unexpected trailing data");
        Ok(())
    }

    fn tensor(&mut self, key: &str, shape: &[usize]) -> Result<()> {
        let src = self
            .sources
            .remove(key)
            .with_context(|| format!("missing tensor {key}"))?;
        ensure!(
            src.shape == shape,
            "{key}: expected shape {shape:?}, got {:?}",
            src.shape
        );
        // The vision loader treats vectors as columns. The text and draft loaders
        // treat them as rows and flatten the leading axes of convolution kernels.
        let (n, k) = match shape {
            [n] if key.starts_with("model.vision_") => (*n, 1),
            [outer @ .., k] => (outer.iter().product(), *k),
            [] => unreachable!(),
        };
        writeln!(self.lines, "{} {} {n} {k}", src.file.display(), src.offset)?;
        Ok(())
    }

    fn weight(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.tensor(&format!("{name}.weight"), shape)
    }

    fn mlp(&mut self, prefix: &str) -> Result<()> {
        for name in ["gate", "up"] {
            self.weight(&format!("{prefix}mlp.{name}_proj"), &[FF, H])?;
        }
        self.weight(&format!("{prefix}mlp.down_proj"), &[H, FF])
    }

    fn text(&mut self) -> Result<String> {
        self.weight("model.language_model.embed_tokens", &[VOCAB, H])?;
        self.weight("model.language_model.norm", &[H])?;
        for i in 0..LAYERS {
            let l = format!("model.language_model.layers.{i}.");
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                self.weight(&format!("{l}{name}"), &[H])?;
            }
            for (name, n) in [("q", 4096), ("k", 256), ("v", 256), ("gate", 4096)] {
                self.weight(&format!("{l}self_attn.{name}_proj"), &[n, H])?;
            }
            self.weight(&format!("{l}self_attn.o_proj"), &[H, 4096])?;
            self.mlp(&l)?;
        }
        self.weight("lm_head", &[VOCAB, H])?;
        Ok(std::mem::take(&mut self.lines))
    }

    fn draft(&mut self) -> Result<String> {
        self.weight("fc", &[H, H * 5])?;
        self.weight("hidden_norm", &[H])?;
        self.weight("norm", &[H])?;
        for i in 0..5 {
            let l = format!("layers.{i}.");
            for (norm, conv) in [
                ("input_layernorm", "attention"),
                ("post_attention_layernorm", "mlp"),
            ] {
                self.weight(&format!("{l}{norm}"), &[H])?;
                self.tensor(&format!("{l}{conv}_conv.base_kernel"), &[2, 2, H])?;
                self.weight(&format!("{l}{conv}_conv.kernel_projection"), &[1664, H])?;
            }
            for name in ["q", "k"] {
                self.weight(&format!("{l}self_attn.{name}_norm"), &[128])?;
            }
            for (name, n) in [("q", 4096), ("k", 1024), ("v", 1024)] {
                self.weight(&format!("{l}self_attn.{name}_proj"), &[n, H])?;
            }
            self.weight(&format!("{l}self_attn.o_proj"), &[H, 4096])?;
            self.mlp(&l)?;
        }
        self.weight("candidate_selector.hidden_projection", &[256, H])?;
        for name in ["predecessor", "successor"] {
            self.tensor(
                &format!("candidate_selector.{name}_codebook"),
                &[VOCAB, 256],
            )?;
        }
        self.finish()
    }

    fn affine(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.weight(name, shape)?;
        self.tensor(&format!("{name}.bias"), &shape[..1])
    }

    fn vision(&mut self, full: &[bool]) -> Result<String> {
        self.weight(
            "model.vision_tower.patch_embedder.patch_embedding",
            &[1536, 1176],
        )?;
        self.weight(
            "model.vision_tower.patch_embedder.position_embedding_table",
            &[1024, 1536],
        )?;
        self.affine("model.vision_tower.ln_pre", &[1536])?;
        for (i, global) in full.iter().enumerate() {
            writeln!(self.lines, "{}", u8::from(*global))?;
            let l = format!("model.vision_tower.layers.{i}.");
            self.affine(&format!("{l}norm1"), &[1536])?;
            for name in ["q_proj", "k_proj", "v_proj", "proj"] {
                self.affine(&format!("{l}attn.{name}"), &[1536, 1536])?;
            }
            self.affine(&format!("{l}norm2"), &[1536])?;
            self.affine(&format!("{l}mlp.fc1"), &[8960, 1536])?;
            self.affine(&format!("{l}mlp.fc2"), &[1536, 8960])?;
        }
        self.affine("model.vision_tower.ln_post", &[1536])?;
        self.weight("model.vision_adapter.fc1", &[4096, 6144])?;
        self.weight("model.vision_adapter.fc2", &[4096, 4096])?;
        self.weight("model.vision_projection", &[H, 4096])?;
        self.finish()
    }

    fn finish(&mut self) -> Result<String> {
        if let Some(name) = self.sources.keys().next() {
            anyhow::bail!("unexpected tensor {name}");
        }
        Ok(std::mem::take(&mut self.lines))
    }
}

fn directions(file: &Path) -> Result<Vec<u8>> {
    // The digest pins the GGUF v3 header and directory as well as its 51
    // contiguous, little-endian F32 direction vectors in layer order.
    const SHA256: &str = "9665431790c4797100c66a4c48a0e548ee8cb06e43db078e3841bfbdd9d165fe";
    const HEADER: usize = 2432;
    const SIZE: usize = HEADER + (LAYERS - 1) * H * 4;
    let mut bytes = Vec::with_capacity(SIZE);
    File::open(file)?
        .take(SIZE as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() == SIZE && format!("{:x}", Sha256::digest(&bytes)) == SHA256,
        "unrecognized direction GGUF"
    );
    let mut output = Vec::with_capacity(SIZE - HEADER);
    for row in bytes[HEADER..].as_chunks::<{ H * 4 }>().0 {
        let values = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes) as f64);
        let norm = values.clone().map(|x| x * x).sum::<f64>().sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "invalid direction vector");
        for x in values {
            output.extend_from_slice(&((x / norm) as f32).to_le_bytes());
        }
    }
    Ok(output)
}

fn publish(output: &Path, files: &[(&str, &[u8])]) -> Result<()> {
    fs::create_dir_all(output)?;
    // Serialize publishers so concurrent checkpoint preparations cannot interleave.
    let directory = File::open(output)?;
    directory.lock()?;
    let stage = output.join(format!(".kotowari-assets-{}", std::process::id()));
    fs::create_dir(&stage)?;
    let result = (|| -> Result<()> {
        for (name, bytes) in files {
            ensure!(!output.join(name).is_dir(), "{name} is a directory");
            fs::write(stage.join(name), bytes)?;
        }
        // All files have passed validation and been staged on the same filesystem.
        for (name, _) in files {
            fs::rename(stage.join(name), output.join(name))?;
        }
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(stage);
    result?;
    Ok(cleanup?)
}

pub fn prepare(model: &Path, direction: &Path, output: &Path) -> Result<()> {
    let model = model
        .canonicalize()
        .with_context(|| format!("resolve {}", model.display()))?;
    let full = validate_config(&model)?;
    let mut base = Index::default();
    for entry in fs::read_dir(&model)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("model-") && name.ends_with(".safetensors") {
            let path = entry.path();
            base.shard(&path)
                .with_context(|| format!("read {}", path.display()))?;
        }
    }
    let text = base.text()?;
    let vision = base.vision(&full)?;
    let mut draft = Index::default();
    let path = model.join("DFlash-2/model.safetensors");
    draft
        .shard(&path)
        .with_context(|| format!("read {}", path.display()))?;
    let draft = draft.draft()?;
    let vectors = directions(direction).with_context(|| format!("read {}", direction.display()))?;
    publish(
        output,
        &[
            ("model.idx", text.as_bytes()),
            ("draft.idx", draft.as_bytes()),
            ("vision.idx", vision.as_bytes()),
            ("direction.bin", &vectors),
        ],
    )
    .with_context(|| format!("publish assets in {}", output.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn shard(path: &Path, header: &str, size: usize) -> Result<usize> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        let base = bytes.len();
        bytes.resize(base + size, 0);
        fs::write(path, bytes)?;
        Ok(base)
    }

    #[test]
    fn loader_offsets_and_vector_layouts() -> Result<()> {
        let tmp = tempdir()?;
        let file = tmp.path().join("weights");
        let base = shard(
            &file,
            r#"{
            "__metadata__":{"format":"pt"},
            "conv":{"dtype":"BF16","shape":[2,2,3],"data_offsets":[12,36]},
            "model.vision_norm":{"dtype":"BF16","shape":[3],"data_offsets":[6,12]},
            "text_norm":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}
        }"#,
            36,
        )?;
        let mut idx = Index::default();
        idx.shard(&file)?;
        idx.tensor("text_norm", &[3])?;
        idx.tensor("model.vision_norm", &[3])?;
        idx.tensor("conv", &[2, 2, 3])?;
        let name = file.display();
        assert_eq!(
            idx.finish()?,
            format!(
                "{name} {base} 1 3\n{name} {} 3 1\n{name} {} 4 3\n",
                base + 6,
                base + 12
            )
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_ranges_types_and_duplicate_names() -> Result<()> {
        let tmp = tempdir()?;
        let file = tmp.path().join("weights");
        let first = r#""x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}"#;
        let second = r#""y":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}"#;
        let valid = format!("{{{first},{second}}}");
        for (header, len) in [
            (valid.clone(), 7),
            (valid.clone(), 9),
            (valid.replace("[4,8]", "[2,6]"), 6),
            (valid.replace("BF16", "F16"), 8),
            (valid.replace("[2]", "[18446744073709551615]"), 8),
            (valid.replace("\"y\"", "\"x\""), 8),
        ] {
            shard(&file, &header, len)?;
            assert!(Index::default().shard(&file).is_err(), "{header}");
        }
        fs::write(&file, u64::MAX.to_le_bytes())?;
        assert!(Index::default().shard(&file).is_err());
        shard(&file, &valid, 8)?;
        let mut idx = Index::default();
        idx.shard(&file)?;
        assert!(idx.shard(&file).is_err());
        assert!(idx.tensor("x", &[1, 2]).is_err());
        assert!(idx.finish().is_err());
        Ok(())
    }

    #[test]
    fn failed_staging_preserves_previous_index() -> Result<()> {
        let tmp = tempdir()?;
        let output = tmp.path();
        let model = output.join("model.idx");
        let draft = output.join("draft.idx");
        fs::write(&model, "old")?;
        fs::create_dir(&draft)?;
        let files: &[(&str, &[u8])] = &[("model.idx", b"new"), ("draft.idx", b"draft")];
        assert!(publish(output, files).is_err());
        assert_eq!(fs::read(&model)?, b"old");
        assert_eq!(fs::read_dir(output)?.count(), 2);
        fs::remove_dir(&draft)?;
        publish(output, files)?;
        assert_eq!(fs::read(&model)?, b"new");
        assert_eq!(fs::read(&draft)?, b"draft");
        Ok(())
    }
}
