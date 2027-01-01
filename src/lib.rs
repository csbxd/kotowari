use serde_json::Value;
use std::path::PathBuf;

pub const CAP: usize = 1_048_576;
pub const VOCAB: usize = 202_048;
pub const MODELS: [&str; 2] = ["coder393", "coder393-sp"];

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
