//! Coder393 processor_config.json and Transformers 5.19.0 MuseGlimmerVideoProcessor.
//! Treat the decoded frames as one RGB tensor with a constant source frame rate.
use super::{ImageInput, dimensions, inline_data, smart_resize};
use anyhow::{Context, Result, ensure};
use bytes::Bytes;
use serde_json::Value;
use sha2::{Digest, Sha256};

pub(super) const MAX_TOKENS: usize = 256;
const MAX_FRAMES: usize = 600;
const MAX_DECODED_PIXELS: u64 = 600 * 1920 * 1080;

#[derive(Clone, Debug)]
pub struct VideoFrame {
    pub timestamp: String,
    pub last: bool,
    pub(super) second: Bytes,
}

// torch.linspace(0, n - 1, count).long() uses FP32, computing each half
// from its nearer endpoint. Exact integer interpolation selects different
// frames, e.g. index 11 of 40 -> 34 is 12, not 13.
fn linspace(n: usize, count: usize) -> Vec<usize> {
    if count == 1 {
        return vec![0];
    }
    let end = (n - 1) as f32;
    let step = end / (count - 1) as f32;
    (0..count)
        .map(|i| {
            if i < count / 2 {
                (i as f32 * step) as usize
            } else {
                (end - (count - 1 - i) as f32 * step) as usize
            }
        })
        .collect()
}

fn sample_indices(n: usize, fps: f64) -> Result<Vec<usize>> {
    ensure!(
        (1..=MAX_FRAMES).contains(&n),
        "expected 1 to 600 video frames"
    );
    ensure!(
        fps > 0. && (fps as f32).is_finite() && ((n - 1) as f32 / fps as f32).is_finite(),
        "invalid video fps"
    );
    // HF uses Python floats for the count, then rounds down to a multiple
    // of temporal_patch_size. A one-frame clip is padded during patchify.
    let count = ((n as f64 * 2. / fps) as usize).min(n);
    Ok(linspace(n, (count / 2 * 2).max(2).min(n)))
}

/// Return one tower input per temporal group, in prompt order. The caller
/// supplies the source fps (24 if omitted). The sampler targets 2 fps.
pub fn video_input(frames: &[Value], fps: f64) -> Result<Vec<ImageInput>> {
    let indices = sample_indices(frames.len(), fps)?;
    let read = |frame: &Value| -> Result<Bytes> {
        Ok(inline_data(frame.as_str().context("expected an inline video frame")?)?.into())
    };
    let first = read(&frames[0])?;
    let (height, width) = dimensions(&first)?;
    ensure!(
        u64::from(height) * u64::from(width) * indices.len() as u64 <= MAX_DECODED_PIXELS,
        "video exceeds decoded pixel budget"
    );
    let (h, w) = smart_resize(height, width, MAX_TOKENS)?;
    // Validate even the skipped frames. Keep only selected compressed data.
    let mut selected = vec![first];
    for (i, frame) in frames.iter().enumerate().skip(1) {
        let data = read(frame)?;
        ensure!(
            dimensions(&data)? == (height, width),
            "video frame size mismatch"
        );
        if indices.get(selected.len()) == Some(&i) {
            selected.push(data);
        }
    }
    ensure!(selected.len() == indices.len(), "invalid video sampling");
    let mut groups = Vec::with_capacity(indices.len().div_ceil(2));
    for (i, pair) in selected.chunks(2).enumerate() {
        let second = pair.get(1).unwrap_or(&pair[0]);
        // VideoMetadata.timestamps divides a torch.long scalar by fps,
        // yielding FP32 before replace_video_token formats one decimal.
        let seconds = indices[2 * i] as f32 / fps as f32;
        let timestamp = format!("Time: {seconds:.1}s");
        let digest = Sha256::new()
            .chain_update(b"video\0")
            .chain_update((h as u32).to_le_bytes())
            .chain_update((w as u32).to_le_bytes())
            .chain_update(Sha256::digest(&pair[0]))
            .chain_update(Sha256::digest(second))
            .chain_update(&timestamp)
            .finalize()
            .into();
        groups.push(ImageInput {
            digest,
            data: pair[0].clone(),
            video: Some(VideoFrame {
                timestamp,
                last: 2 * i + 2 >= indices.len(),
                second: second.clone(),
            }),
            h,
            w,
            start: 0,
        });
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::image_input;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use image::{ExtendedColorType, ImageEncoder, Rgb, RgbImage, codecs::png::PngEncoder};

    fn png(w: u32, h: u32, i: u32) -> Value {
        let rgb = RgbImage::from_fn(w, h, |x, y| {
            Rgb([
                (x * 31 + y * 13 + i * 17) as u8,
                (x * 7 + y * 57 + i * 71) as u8,
                ((x ^ y) * 101 + i * 29) as u8,
            ])
        });
        let mut data = Vec::new();
        PngEncoder::new(&mut data)
            .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
            .unwrap();
        format!("data:image/png;base64,{}", STANDARD.encode(data)).into()
    }

    #[test]
    fn source_fps_sampling() -> Result<()> {
        assert_eq!(sample_indices(1, 24.)?, [0]);
        assert_eq!(sample_indices(3, 24.)?, [0, 2]);
        assert_eq!(sample_indices(5, 2.)?, [0, 1, 2, 4]);
        assert_eq!(sample_indices(17, 4.)?, [0, 2, 4, 6, 9, 11, 13, 16]);
        assert_eq!(sample_indices(40, 2.3)?[11], 12);
        assert_eq!(sample_indices(57, 2.28)?[28], 31);
        assert_eq!(sample_indices(600, 24.)?.len(), 50);
        let groups = video_input(&vec![png(1, 1, 0); 600], 2.)?;
        assert_eq!(groups.len(), 300);
        assert_eq!(
            groups[299].video.as_ref().unwrap().timestamp,
            "Time: 299.0s"
        );
        Ok(())
    }

    #[test]
    fn official_video_patches() -> Result<()> {
        // Coder393 AutoProcessor.video_processor on RGB tensors, Transformers
        // 5.19.0, torch 2.16 and torchvision 0.29.2 CPU. Hash consecutive
        // rows of pixel_values_videos.bfloat16().contiguous().view(torch.uint16).
        for (w, h, n, fps, (t, gh, gw), last, expected) in [
            (
                28,
                28,
                1,
                2.,
                (1, 2, 2),
                "Time: 0.0s",
                "bfe7382cadc63592a1cb89843f9a0940fd43e6c481937b9c203d530799b31f66",
            ),
            (
                168,
                112,
                5,
                2.,
                (2, 8, 12),
                "Time: 1.0s",
                "5fc9155ba703c3e5d1e22eb601c825db28069907d0a2b585245804e20236f14f",
            ),
            (
                512,
                512,
                2,
                2.,
                (1, 32, 32),
                "Time: 0.0s",
                "dba6b581186b8261c75e69ce38fb8231af761a59cac4fec231005cdfc3ca08b3",
            ),
            (
                42,
                42,
                5,
                2. / 1.15,
                (2, 2, 2),
                "Time: 1.2s",
                "389e9bc9b86484591e0ead8cf7f95ee31f0bb2662ac684d19df1c20333836c59",
            ),
            (
                37,
                31,
                40,
                2.3,
                (17, 2, 2),
                "Time: 16.1s",
                "266e6704984aabb9e08a986d67a549c42d7bed35b020f6af9a41d607f958fc01",
            ),
        ] {
            let frames: Vec<_> = (0..n).map(|i| png(w, h, i)).collect();
            let groups = video_input(&frames, fps)?;
            assert_eq!(groups.len(), t);
            assert_eq!(groups[t - 1].video.as_ref().unwrap().timestamp, last);
            let mut hash = Sha256::new();
            for (i, group) in groups.iter().enumerate() {
                assert_eq!(group.video.as_ref().unwrap().last, i + 1 == t);
                assert_eq!((group.h, group.w, group.count()), (gh, gw, gh * gw / 4));
                hash.update(group.patches()?);
            }
            assert_eq!(format!("{:x}", hash.finalize()), expected);
        }
        Ok(())
    }

    #[test]
    fn modality_order_and_time_affect_identity() -> Result<()> {
        let a = png(28, 28, 0);
        let b = png(28, 28, 1);
        let still = image_input(a.as_str().unwrap())?;
        let aa = video_input(std::slice::from_ref(&a), 2.)?;
        let ab = video_input(&[a.clone(), b.clone()], 2.)?;
        let ba = video_input(&[b, a.clone()], 2.)?;
        assert_eq!(still.patches()?, aa[0].patches()?);
        assert_ne!(still.digest, aa[0].digest);
        assert_ne!(aa[0].digest, ab[0].digest);
        assert_ne!(ab[0].digest, ba[0].digest);
        let repeated = video_input(&vec![a; 4], 2.)?;
        assert_ne!(repeated[0].digest, repeated[1].digest);
        Ok(())
    }

    #[test]
    fn bounded_uniform_frames() {
        assert!(video_input(&[], 2.).is_err());
        assert!(video_input(&vec![Value::Null; 601], 2.).is_err());
        for fps in [0., -1., f64::NAN, f64::INFINITY, 1e-100, 1e100] {
            assert!(sample_indices(5, fps).is_err());
        }
        let a = png(28, 28, 0);
        // At 24 fps the middle frame is skipped. Check the original
        // dimensions even when it would have produced the same grid.
        for bad in [
            png(28, 29, 1),
            Value::Null,
            "https://example.invalid/a".into(),
        ] {
            assert!(video_input(&[a.clone(), bad, a.clone()], 24.).is_err());
        }
        assert!(video_input(&[png(1, 7200, 0)], 2.).is_err());
        // Only a 1920 x 1081 PNG header. Reject the pixel budget before decode.
        let header = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAB4AAAAQ5CAIAAACs7YWxAAAAAElEQVQ1rwYeAAAAAElFTkSuQmCC";
        let err = video_input(&vec![header.into(); 600], 2.).unwrap_err();
        assert!(err.to_string().contains("pixel budget"));
    }
}
