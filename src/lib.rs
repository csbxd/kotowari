use serde_json::Value;
use std::{
    env,
    ffi::OsStr,
    path::{Path, PathBuf},
};

pub const CAP: usize = 1_048_576;
pub const VOCAB: usize = 202_048;
// Array positions are the worker's "begin" variant IDs. Bit 0 selects SP,
// bit 1 the official weights. The first entry is the default for both API and CLI.
pub const MODELS: [&str; 2] = ["muse-glimmer-1.5-coder393", "muse-glimmer-1.5-coder393-sp"];
const DUAL_MODELS: [&str; 4] = [
    MODELS[0],
    MODELS[1],
    "muse-glimmer-1.5",
    "muse-glimmer-1.5-sp",
];

pub type ModelIds = &'static [&'static str];

/// The worker inherits the same environment and verifies the file before "ready".
pub fn configured_models() -> anyhow::Result<ModelIds> {
    delta_models(
        env::var_os("KOTOWARI_DELTA_FILE").as_deref(),
        env::var_os("KOTOWARI_DELTA_SHA256").as_deref(),
    )
}

fn delta_models(file: Option<&OsStr>, digest: Option<&OsStr>) -> anyhow::Result<ModelIds> {
    match (file, digest) {
        (None, None) => Ok(&MODELS),
        (Some(path), Some(sha))
            if Path::new(path).is_absolute()
                && sha.len() == 64
                && sha.as_encoded_bytes().iter().all(u8::is_ascii_hexdigit) =>
        {
            Ok(&DUAL_MODELS)
        }
        _ => anyhow::bail!(
            "set KOTOWARI_DELTA_FILE to an absolute path and KOTOWARI_DELTA_SHA256 to its 64-digit hex digest, or unset both"
        ),
    }
}

#[derive(Clone, Debug)]
pub struct ImageInput {
    pub digest: [u8; 32],
    pub data: bytes::Bytes,
    /// The tower consumes two temporal slices per patch. For still images
    /// the second slice is a copy. Video groups carry the second frame here.
    pub video: Option<media::VideoFrame>,
    pub h: usize,
    pub w: usize,
    pub start: usize,
}

#[derive(Clone, Debug)]
pub struct Prompt {
    pub ids: Vec<u32>,
    pub images: Vec<ImageInput>,
    pub variant: (u8, f32),
    pub cache_key: String,
}

pub struct Normalized {
    pub model_id: u8,
    pub body: Value,
    pub schemas: Value,
    pub forced: Vec<String>,
    pub cache_key: String,
}
pub struct Prepared {
    pub body: Value,
    pub prompt: Prompt,
    pub schemas: Value,
    pub forced: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Timing {
    pub cache_n: usize,
    pub prompt_n: usize,
    pub prompt_ms: f64,
}

pub struct Token {
    pub id: u32,
    pub probs: Option<Vec<(u32, f64)>>,
}

#[derive(Clone)]
pub struct Config {
    pub model: PathBuf,
    pub binary: PathBuf,
    pub host: String,
    pub port: u16,
    pub api_key_file: PathBuf,
    pub chunk: usize,
    pub width: usize,
    pub scale: f32,
    pub spec: String,
}

pub mod assets;
pub mod channels;
pub mod http;
pub mod media;
pub mod render;
pub mod request;
pub mod responses;
pub mod slot;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_requires_a_path_and_digest() {
        let file = Some(OsStr::new("/models/weights.delta"));
        let hash = "Ab".repeat(32);
        let digest = Some(OsStr::new(&hash));
        assert_eq!(delta_models(None, None).unwrap(), &MODELS);
        assert_eq!(delta_models(file, digest).unwrap(), &DUAL_MODELS);
        assert!(delta_models(file, None).is_err());
        assert!(delta_models(None, digest).is_err());
        assert!(delta_models(Some(OsStr::new("relative")), digest).is_err());
        assert!(delta_models(file, Some(OsStr::new("abcd"))).is_err());
        assert!(delta_models(file, Some(OsStr::new(&"x".repeat(64)))).is_err());
    }
}
