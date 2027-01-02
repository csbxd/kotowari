//! Read the fixed model's SP control vectors independently of the GGUF producer.
use super::{H, LAYERS};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

const ROWS: usize = LAYERS - 1;
const ROW: usize = H * 4;
const MAX_HEADER: usize = 1 << 20;
const MAX_ALIGN: usize = 4096;
const MAX_SIZE: usize = MAX_HEADER + ROWS * ROW.next_multiple_of(MAX_ALIGN);

struct Header<'a>(&'a [u8]);

impl<'a> Header<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let (data, rest) = self
            .0
            .split_at_checked(len)
            .context("truncated or oversized SP header")?;
        self.0 = rest;
        Ok(data)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn size(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?).try_into()?)
    }

    fn string(&mut self) -> Result<&'a str> {
        let n = self.size()?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }

    fn metadata(&mut self) -> Result<usize> {
        let mut fields = BTreeMap::new();
        for _ in 0..self.size()? {
            let name = self.string()?;
            let kind = self.u32()?;
            let value = match kind {
                0 | 1 | 7 => self.take(1)?,
                2 | 3 => self.take(2)?,
                4..=6 => self.take(4)?,
                8 => self.string()?.as_bytes(),
                10..=12 => self.take(8)?,
                _ => bail!("unsupported SP metadata type {kind}"),
            };
            ensure!(
                fields.insert(name, (kind, value)).is_none(),
                "duplicate SP metadata"
            );
        }
        for (name, kind, expected) in [
            ("general.architecture", 8, b"controlvector".as_slice()),
            ("controlvector.model_hint", 8, b"muse-glimmer".as_slice()),
            ("controlvector.layer_count", 4, &(ROWS as u32).to_le_bytes()),
        ] {
            ensure!(
                fields.get(name) == Some(&(kind, expected)),
                "missing or invalid {name}"
            );
        }
        let align = match fields.get("general.alignment") {
            Some(&(4, bytes)) => u32::from_le_bytes(bytes.try_into()?) as usize,
            None => 32,
            _ => bail!("invalid GGUF alignment type"),
        };
        ensure!(
            (4..=MAX_ALIGN).contains(&align) && align.is_power_of_two(),
            "invalid GGUF alignment"
        );
        Ok(align)
    }
}

fn decode(bytes: &[u8]) -> Result<Vec<u8>> {
    let limit = bytes.len().min(MAX_HEADER);
    let mut h = Header(&bytes[..limit]);
    ensure!(
        h.take(4)? == b"GGUF" && h.u32()? == 3 && h.size()? == ROWS,
        "expected GGUF v3 with {ROWS} SP tensors"
    );
    let align = h.metadata()?;
    let stride = ROW.next_multiple_of(align);
    let mut offsets = BTreeMap::new();
    let mut used = [false; ROWS];
    for _ in 0..ROWS {
        let name = h.string()?;
        ensure!(
            h.u32()? == 1 && h.size()? == H && h.u32()? == 0,
            "expected 1-D F32[{H}] SP tensor"
        );
        let offset = h.size()?;
        ensure!(
            offset < ROWS * stride && offset % stride == 0 && !used[offset / stride],
            "invalid or overlapping SP tensor offset"
        );
        used[offset / stride] = true;
        ensure!(
            offsets.insert(name, offset).is_none(),
            "duplicate SP tensor"
        );
    }
    let start = (limit - h.0.len()).next_multiple_of(align);
    let end = start + (ROWS - 1) * stride + ROW;
    ensure!(
        bytes.len() == end || bytes.len() == end.next_multiple_of(align),
        "invalid SP payload size"
    );

    // Serialize in layer order even if the GGUF directory or storage is permuted.
    let mut output = Vec::with_capacity(ROWS * ROW);
    for i in 1..=ROWS {
        let name = format!("direction.{i}");
        let pos = start
            + offsets
                .get(name.as_str())
                .with_context(|| format!("missing {name}"))?;
        let row = &bytes[pos..pos + ROW];
        let values = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes) as f64);
        let norm = values.clone().map(|x| x * x).sum::<f64>().sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "invalid norm for {name}");
        for x in values {
            output.extend_from_slice(&((x / norm) as f32).to_le_bytes());
        }
    }
    Ok(output)
}

pub(super) fn load(file: &Path, expected: Option<&str>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(file)?
        .take(MAX_SIZE as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= MAX_SIZE, "SP GGUF exceeds size limit");
    let digest = format!("{:x}", Sha256::digest(&bytes));
    if let Some(pin) = expected {
        ensure!(
            pin.eq_ignore_ascii_case(&digest),
            "SP source SHA-256 mismatch, got {digest}"
        );
    }
    let output = decode(&bytes)?;
    eprintln!(
        "SP source_sha256={digest} sha256_directions={:x}",
        Sha256::digest(&output)
    );
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fixture() -> Vec<u8> {
        fn string(data: &mut Vec<u8>, s: &str) {
            data.extend((s.len() as u64).to_le_bytes());
            data.extend(s.bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((ROWS as u64).to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for (key, value) in [
            ("controlvector.model_hint", "muse-glimmer"),
            ("general.architecture", "controlvector"),
        ] {
            string(&mut b, key);
            b.extend(8u32.to_le_bytes());
            string(&mut b, value);
        }
        string(&mut b, "controlvector.layer_count");
        b.extend(4u32.to_le_bytes());
        b.extend((ROWS as u32).to_le_bytes());
        // Directory in reverse order, data in cyclic order.
        for i in (1..=ROWS).rev() {
            string(&mut b, &format!("direction.{i}"));
            b.extend(1u32.to_le_bytes());
            b.extend((H as u64).to_le_bytes());
            b.extend(0u32.to_le_bytes());
            b.extend(((i % ROWS * ROW) as u64).to_le_bytes());
        }
        let start = b.len().next_multiple_of(32);
        b.resize(start + ROWS * ROW, 0);
        for i in 1..=ROWS {
            let pos = start + i % ROWS * ROW + 4 * i;
            b[pos..pos + 4].copy_from_slice(&(-2f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn orders_and_normalizes_user_directions() -> Result<()> {
        let data = fixture();
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("input.gguf");
        fs::write(&file, &data)?;
        let output = load(&file, None)?;
        let pin = format!("{:X}", Sha256::digest(&data));
        assert_eq!(load(&file, Some(&pin))?, output);
        assert!(load(&file, Some(&"0".repeat(64))).is_err());
        for (i, row) in output.as_chunks::<ROW>().0.iter().enumerate() {
            let pos = 4 * (i + 1);
            assert_eq!(&row[pos..pos + 4], &(-1f32).to_le_bytes());
        }
        Ok(())
    }

    #[test]
    fn rejects_bad_headers_payloads_and_norms() {
        let mut b = fixture();
        for len in [0, 12, 24, 128, b.len() - 1] {
            assert!(decode(&b[..len]).is_err());
        }
        for key in ["muse-glimmer", "direction.1", "controlvector.layer_count"] {
            let pos = b
                .windows(key.len())
                .position(|w| w == key.as_bytes())
                .unwrap();
            b[pos] ^= 1;
            assert!(decode(&b).is_err());
            b[pos] ^= 1;
        }
        let pos = b.len() - ROWS * ROW + 4 * ROWS;
        for value in [0.0f32, f32::INFINITY, f32::NAN] {
            b[pos..pos + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode(&b).is_err());
        }
    }
}
