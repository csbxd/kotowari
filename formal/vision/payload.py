"""Still-image probe to CUDA input. Restore eligibility is checked separately."""

import re
import subprocess
from pathlib import Path

import z3 as z
from packing import CAP, span
from upstream import check


def wire_length(slot, vision, integer, prove, mutant=None):
    # Read all three extents independently: Rust payload, C++ stream, H2D.
    (stride,) = re.findall(r"const PATCH_BYTES: usize = (.*?);", slot)
    (length,) = re.findall(r"data.len\(\) == (.*?),", span(slot, "async fn patches(", "struct Worker"))
    (words,) = re.findall(r"vector<B> patches\((.*?)\);", vision)
    (read,) = re.findall(r"cin.read\(\(char \*\)patches.data\(\), (.*?)\)\);", vision)
    (copy,) = re.findall(r"r.h2d\(z, patches.data\(\), (.*?)\);", vision)
    h, w, n, packed, rows, word, byte = z.Ints("height width n packed padded word byte")
    expected = n * 2 * 3 * 14 * 14
    rust = integer(length, **{"im.h": h, "im.w": w, "PATCH_BYTES": integer(stride)})
    rust = z.substitute(rust, (h * w, n))
    count = integer(words, n=n, packed=packed, rows=rows)
    r, d = (integer(x.replace("patches.size()", "count"), count=count) for x in (read, copy))
    prove(
        mutant or "actual patch words, Rust bytes, CUDA read and H2D bytes",
        z.And(
            n >= 4,
            n <= 16384,
            n % 4 == 0,
            n <= rows,
            rows <= 16384,
            rows <= packed,
            packed <= 4 * CAP,
            word >= 0,
            word < expected,
            byte >= 0,
            byte < 2,
        ),
        z.And(
            count == expected,
            rust == 2 * expected,
            r == rust,
            d == rust,
            word * 2 + byte < d,
            d <= 38535168,
            d <= rows * 1536 * 2,
        ),
        bool(mutant),
    )


def staging(slot, integer, prove, mutant=None):
    # The probe walks the current input zipped with the prior keys. Its
    # position is in the original list, even when the forward skips a prefix.
    probe = span(slot, "    async fn compare_stills(", "async fn patches(")
    send = span(slot, "        let mut images = images\n", "            let save =")
    (return_index,) = re.findall(r"return Ok\(Some\(\((.*?), data\)\)\);", probe)
    (key_index,) = re.findall(r"let key = &mut prefix.images\[(.*?)\];", send)
    (condition,) = re.findall(r"staged.take_if\(\|\(j, _\)\| \*j (==|!=|<=|>=) i\)", send)
    check("images.iter().zip(&old.images).enumerate()" in probe, True, "probe order")
    check("patches(im.clone(), true, cancelled).await?" in probe, True, "probe operand")
    check("patches(im, cache, cancelled).await?" in send, True, "ordinary operand")
    check("self.worker.vision(key, packed, &data).await?" in send, True, "vision operand")

    total, skipped, sent, origin = z.Ints("media_count skipped sent probed_index")
    pending = z.Bool("pending")
    current = skipped + sent
    i = current if send.index(".enumerate()") < send.index(".skip_while(") else sent
    key = integer(key_index, i=i)
    j = integer(return_index, i=origin)
    take = z.And(pending, {"==": j == i, "!=": j != i, "<=": j <= i, ">=": j >= i}[condition])
    # Distinguish sources even if the two media have equal dimensions,
    # bytes or modality. A staged value is moved out exactly once.
    selected = z.If(take, origin, current)
    remains = z.And(pending, z.Not(take))
    valid = z.And(
        0 < total,
        total <= CAP,
        0 <= skipped,
        skipped <= total,
        0 <= sent,
        current < total,
        0 <= origin,
        origin < total,
    )
    prove(
        mutant or "staged still and ImageKey keep original media index across skips",
        valid,
        z.And(
            key == current,
            selected == current,
            take == z.And(pending, origin == current),
            remains == z.And(pending, origin != current),
        ),
        bool(mutant),
    )


def rust(tmp, slot, media):
    """Compile the production control flow with in-memory model inputs and an observing worker."""
    # Fragments are read only after the production digests have matched.
    intro = span(slot, "const PATCH_BYTES:", "\n") + "\n" + span(slot, "struct ImageKey {", "    fn matches(")
    create = span(slot, "        let mut end = 0;\n        let mut keys", "        let plan = Plan::new(")
    probe = span(slot, "    async fn compare_stills(", "struct Worker {").replace(
        "Sha256::digest", "Recorded::digest"
    )
    send = span(slot, "        let mut images = images\n", "            let save =")
    command = span(slot, "    async fn vision(", "    async fn sample(")
    count = span(media, "    pub fn count(", "    pub fn patches(")
    emit = span(media, "        let lut:", "#[cfg(test)]").replace("bf16::from_f32", "Exact::from_f32")
    code = (
        intro
        + """
}
impl ImageInput {
"""
        + count
        + """
    fn patches(&self) -> Result<Vec<u8>> {
        self.calls.set(self.calls.get() + 1);
        let width = self.w * PATCH;
        let first: Vec<u8> = (0..self.h * PATCH * width * 3)
            .map(|i| if (i / 3 % width) % 19 == self.start { 255 } else { 0 }).collect();
        let second = self.video.map(|_| first.iter().map(|v| !*v).collect::<Vec<_>>());
"""
        + emit
        + """
impl Prefix {
    fn prepare(images: &[ImageInput]) -> Result<Self> {
        let ids = [0; 22];
        let images = images.to_vec();
"""
        + create
        + """
        Ok(Self {images: keys, packed, plan: Plan {ends: (1..=22).collect()}})
    }
    fn shared_bound(&self, _: &Self, _: Option<usize>) -> usize { 22 }
"""
        + probe
        + """
impl Worker {
"""
        + command
        + """
}
impl Slot {
    async fn replay(&mut self, prefix: &mut Prefix, images: Vec<ImageInput>, cached: usize,
                    mut staged: Option<(usize, Vec<u8>)>, cache: bool) -> Result<()> {
        let cancelled: Cancelled<'_> = &|| false;
"""
        + send
        + """
        }
        Ok(())
    }
}
"""
    )
    (tmp / "probe.rs").write_text(code)
    (tmp / "payload.rs").write_text(Path(__file__).with_name("payload.rs").read_text())
    exe = tmp / "payload"
    subprocess.run(["rustc", "--edition=2024", "-O", str(tmp / "payload.rs"), "-o", str(exe)], check=True)
    with (tmp / "payload.bin").open("wb") as out:
        subprocess.run([str(exe)], stdout=out, check=True)
