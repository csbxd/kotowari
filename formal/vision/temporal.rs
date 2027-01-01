// Standalone check of the actual frame sampler and placeholder expansion.
// Replace external errors and tokenizer with a byte-recording test double.
type Result<T> = std::result::Result<T, &'static str>;
const CAP: usize = 1_048_576;
macro_rules! ensure {
    ($ok:expr, $msg:literal $(,)?) => {
        if !$ok {
            return Err($msg);
        }
    };
}
macro_rules! anyhow {
    ($msg:literal) => {
        $msg
    };
}
trait Context<T> {
    fn context(self, msg: &'static str) -> Result<T>;
}
impl<T> Context<T> for Option<T> {
    fn context(self, msg: &'static str) -> Result<T> {
        self.ok_or(msg)
    }
}

struct ImageInput {
    video: Option<VideoFrame>,
    start: usize,
    cells: usize,
}
struct VideoFrame {
    timestamp: String,
    last: bool,
}
impl ImageInput {
    fn count(&self) -> usize {
        self.cells
    }
}
struct Tokenizer;
struct Encoding(Vec<u32>);
impl Tokenizer {
    fn encode_fast(&self, text: &str, special: bool) -> Result<Encoding> {
        ensure!(!special && text.is_ascii(), "timestamp");
        Ok(Encoding(text.bytes().map(u32::from).collect()))
    }
}
impl Encoding {
    fn get_ids(&self) -> &[u32] {
        &self.0
    }
}

include!("source.rs");

fn main() -> Result<()> {
    use std::io::{BufWriter, Write};
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut positions = 0;
    for n in 1..=MAX_FRAMES {
        // Every structurally possible sample count. Monotonicity is
        // required by the Rust single pass over compressed frame bytes.
        for count in (2.min(n)..=n).step_by(2) {
            let idx = linspace(n, count);
            ensure!(
                idx.len() == count && idx[0] == 0 && idx[count - 1] == n - 1,
                "endpoints"
            );
            ensure!(idx.windows(2).all(|xy| xy[0] < xy[1]), "sample order");
            positions += count;
        }
        for fps in [2.0, 2.28, 2.3, 24.0, 29.97, 60.0] {
            let indices = sample_indices(n, fps)?;
            let cells = 1 + n % 256;
            let mut groups = Vec::new();
            for i in 0..indices.len().div_ceil(2) {
                let frame = include!("stamp.rs");
                groups.push(ImageInput {
                    video: Some(frame),
                    start: 0,
                    cells,
                });
            }
            let tokens = expand_media(&[VIDEO], &mut groups, &Tokenizer)?;
            for im in groups {
                ensure!(
                    tokens[im.start..im.start + cells]
                        .iter()
                        .all(|&v| v == VIDEO),
                    "start"
                );
                ensure!(
                    tokens[im.start - 1] != VIDEO && tokens[im.start + cells] != VIDEO,
                    "extent"
                );
            }
            let text: String = tokens
                .into_iter()
                .map(|v| match v {
                    VIDEO_START => '[',
                    VIDEO => '*',
                    FRAME_SEPARATOR => '|',
                    VIDEO_END => ']',
                    0..=127 => char::from(v as u8),
                    _ => panic!("unexpected placeholder"),
                })
                .collect();
            writeln!(out, "{n}\t{fps}\t{cells}\t{indices:?}\t{text}").unwrap();
        }
    }
    ensure!(positions == 18_090_101, "sampler coverage");
    Ok(())
}
