// CPU execution of the probe, skip, take_if and write path. Decode and
// resize end at synthetic RGB bytes. Use only 0 and 255, hence exact ±1.
use std::{
    cell::{Cell, RefCell},
    io::Write,
    rc::Rc,
    task::{Context, Poll, Waker},
};

type Result<T> = std::result::Result<T, &'static str>;
type Cancelled<'a> = &'a dyn Fn() -> bool;
const PATCH: usize = 14;
#[allow(non_upper_case_globals)]
const ImageDecodeError: &str = "decode";
macro_rules! ensure {
    ($ok:expr, $message:literal $(,)?) => {
        if !$ok {
            return Err($message);
        }
    };
}
fn check(cancel: Cancelled<'_>) -> Result<()> {
    ensure!(!cancel(), "cancelled");
    Ok(())
}
mod tokio {
    pub mod task {
        pub async fn spawn_blocking<T>(f: impl FnOnce() -> T) -> super::super::Result<T> {
            Ok(f())
        }
    }
}

// An exact byte interner stands in for the hash primitive, allowing the
// test to verify the entire argument without making any collision claim.
thread_local! { static HASHED: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) }; }
struct Recorded;
impl Recorded {
    fn digest(data: &[u8]) -> [u8; 32] {
        HASHED.with_borrow_mut(|log| {
            let id = log.iter().position(|v| v == data).unwrap_or_else(|| {
                log.push(data.to_vec());
                log.len() - 1
            });
            [u8::try_from(id).unwrap(); 32]
        })
    }
}

struct Exact;
impl Exact {
    fn from_f32(v: f32) -> u16 {
        // Only the two exact endpoints are ever read from this LUT.
        let bits = v.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
}
#[derive(Clone)]
struct ImageInput {
    start: usize,
    h: usize,
    w: usize,
    video: Option<()>,
    digest: [u8; 32],
    calls: Rc<Cell<usize>>,
}
struct Plan {
    ends: Vec<usize>,
}
struct Prefix {
    images: Vec<ImageKey>,
    packed: [usize; 2],
    plan: Plan,
}
struct Message {
    line: String,
    data: Vec<u8>,
    address: usize,
}
struct Worker {
    log: Vec<Message>,
}
struct Slot {
    worker: Worker,
}
impl Worker {
    async fn ack(&mut self, line: &str, data: &[u8]) -> Result<()> {
        self.log.push(Message {
            line: line.into(),
            data: data.to_vec(),
            address: data.as_ptr() as usize,
        });
        Ok(())
    }
}
include!("probe.rs");

const START: [usize; 4] = [2, 7, 13, 17];
const WIDTH: [usize; 4] = [4, 6, 4, 8];

fn sample(mask: u8, i: usize) -> ImageInput {
    ImageInput {
        start: START[i],
        h: 2,
        w: WIDTH[i],
        video: (mask & (1 << i) != 0).then_some(()),
        digest: [i as u8; 32],
        calls: Rc::new(Cell::new(0)),
    }
}

async fn run() -> Result<()> {
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    let mut cases = 0;
    let mut written = 0;
    for mask in 0u8..16 {
        let images: Vec<_> = (0..4).map(|i| sample(mask, i)).collect();
        let mut prefix = Prefix::prepare(&images)?;
        let mut baseline = Prefix::prepare(&images)?;
        let mut expected = [0usize; 2];
        for (im, key) in images.iter().zip(&mut baseline.images) {
            expected[usize::from(im.video.is_some())] += im.h * im.w;
            key.patch_digest = (!key.video).then_some([255; 32]);
        }
        ensure!(prefix.packed == expected, "mixed counts");
        // Initial build, then each legal still as first changed source.
        for pick in 0..=4 {
            if pick < 4 && images[pick].video.is_some() {
                continue;
            }
            if pick < 4 {
                baseline.images[pick].digest = [254; 32];
            }
            let stop = if pick == 4 { 22 } else { START[pick] };
            for cached in 0..=stop {
                for im in &images {
                    im.calls.set(0);
                }
                let staged = if pick < 4 {
                    prefix
                        .compare_stills(&baseline, &images, &[22], &|| false)
                        .await?
                } else {
                    None
                };
                ensure!(
                    staged.as_ref().map(|s| s.0) == (pick < 4).then_some(pick),
                    "probe index"
                );
                let address = staged.as_ref().map(|s| s.1.as_ptr() as usize);
                let mut slot = Slot {
                    worker: Worker { log: Vec::new() },
                };
                slot.replay(&mut prefix, images.clone(), cached, staged, pick < 4)
                    .await?;
                let mut observed = slot.worker.log.iter();
                for (i, im) in images.iter().enumerate() {
                    let selected = im.start + im.h * im.w / 4 > cached;
                    ensure!(
                        im.calls.get() == usize::from(selected),
                        "missing or repeated decode"
                    );
                    if !selected {
                        continue;
                    }
                    let msg = observed.next().ok_or("missing vision")?;
                    let packed = expected[usize::from(im.video.is_some())];
                    let mut cmd = format!("vision {} {} {}", im.start, im.h, im.w);
                    if packed != im.h * im.w {
                        cmd.push_str(&format!(" {packed}"));
                    }
                    ensure!(msg.line == cmd, "command or packed");
                    ensure!(msg.data.len() == im.h * im.w * 2352, "payload extent");
                    if i == pick {
                        ensure!(Some(msg.address) == address, "staged allocation");
                    }
                    let digest = prefix.images[i].patch_digest;
                    if pick < 4 && im.video.is_none() {
                        let id = digest.ok_or("missing digest")?[0];
                        ensure!(
                            HASHED.with_borrow(|log| log[id as usize] == msg.data),
                            "digest input"
                        );
                    } else {
                        ensure!(digest.is_none(), "video or uncached digest");
                    }
                    // Independently check all words. Two images have the
                    // same grid, but a different spatial pattern.
                    for (j, bits) in msg.data.chunks_exact(2).enumerate() {
                        let x = (j / 1176) % im.w * 14 + j % 14;
                        let second = im.video.is_some() && (j / 588) % 2 == 1;
                        let white = (x % 19 == im.start) ^ second;
                        ensure!(
                            bits == if white { [128, 63] } else { [128, 191] },
                            "wrong media bytes"
                        );
                    }
                    if cached == 0 || cached == stop {
                        writeln!(stdout, "{}", msg.line).unwrap();
                        stdout.write_all(&msg.data).unwrap();
                        written += 1;
                    }
                }
                ensure!(observed.next().is_none(), "extra vision");
                cases += 1;
            }
            if pick < 4 {
                // Same complete BF16 data under the different raw tag.
                baseline.images[pick].patch_digest = prefix.images[pick].patch_digest;
                let repeated = prefix
                    .compare_stills(&baseline, &images, &[22], &|| false)
                    .await?;
                ensure!(repeated.is_none(), "equal re-encoding was staged");
                baseline.images[pick].digest = images[pick].digest;
            }
        }
    }
    // Largest single still and temporal group use real patch extents.
    for (mask, side) in [(0, 128), (1, 32)] {
        let mut im = sample(mask, 0);
        im.h = side;
        im.w = side;
        let key = ImageKey {
            start: im.start,
            h: side,
            w: side,
            video: im.video.is_some(),
            linear_rows: side * side,
            digest: im.digest,
            patch_digest: None,
        };
        let (bytes, _) = patches(im, false, &|| false).await?;
        let mut worker = Worker { log: Vec::new() };
        worker.vision(&key, side * side, &bytes).await?;
        let msg = worker.log.pop().unwrap();
        writeln!(stdout, "{}", msg.line).unwrap();
        stdout.write_all(&msg.data).unwrap();
        written += 1;
    }
    ensure!(cases == 712 && written == 274, "dispatch coverage");
    eprintln!("COVER {cases} mixed staged dispatch cases, {written} binary vision messages");
    Ok(())
}

fn main() -> Result<()> {
    match std::pin::pin!(run())
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(result) => result,
        Poll::Pending => Err("unexpected asynchronous work"),
    }
}
