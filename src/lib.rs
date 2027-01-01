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

pub mod assets;
pub mod media;
