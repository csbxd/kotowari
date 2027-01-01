//! Inline images and video frames. Only inspect headers until the slot needs patches.
use std::{f64::consts::PI, io::Cursor};

use anyhow::{Context, Result, anyhow, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use half::bf16;
use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, metadata::Orientation,
};
use sha2::{Digest, Sha256};

use crate::ImageInput;

mod video;
pub use video::{VideoFrame, video_input};

const PATCH: usize = 14;
const MAX_TOKENS: usize = 4096;
const MAX_PIXELS: u64 = 40_000_000;

// smart_resize in transformers 5.19.0 uses min(set(product(...)), key=...).
// Ties are common (e.g. a square with two possible square grids). Reproduce
// 64-bit CPython's tuple hash and eight-slot set order for at most four pairs.
fn candidates(a: f64, b: f64) -> impl Iterator<Item = (usize, usize)> {
    const SEED: u64 = 2_870_177_450_012_600_261;
    let mut slots = [None; 8];
    for h in [a.floor() as usize, a.ceil() as usize] {
        for w in [b.floor() as usize, b.ceil() as usize] {
            let mut hash = SEED;
            for x in [h, w] {
                hash = hash
                    .wrapping_add((x as u64).wrapping_mul(14_029_467_366_897_019_727))
                    .rotate_left(31)
                    .wrapping_mul(11_400_714_785_074_694_791);
            }
            hash = hash.wrapping_add(SEED ^ 3_527_539 ^ 2);
            let mut i = hash as usize & 7;
            while slots[i].is_some() && slots[i] != Some((h, w)) {
                hash >>= 5;
                i = (i * 5 + 1 + hash as usize) & 7;
            }
            slots[i] = Some((h, w));
        }
    }
    slots.into_iter().flatten()
}

fn smart_resize(height: u32, width: u32, max_tokens: usize) -> Result<(usize, usize)> {
    let (h, w) = (f64::from(height), f64::from(width));
    let (mut a, mut b) = (h / 28., w / 28.);
    if a * b > max_tokens as f64 {
        let ratio = b / a;
        a = (max_tokens as f64 / ratio).powf(0.5);
        b = a * ratio;
    }
    let error = |&(u, v): &(usize, usize)| (u as f64 / v as f64 - h / w).abs();
    let (u, v) = candidates(a, b)
        .filter(|&(u, v)| u != 0 && v != 0 && u * v <= max_tokens)
        .min_by(|x, y| error(x).total_cmp(&error(y)))
        .unwrap_or_else(|| {
            (
                a.round_ties_even().max(1.) as usize,
                b.round_ties_even().max(1.) as usize,
            )
        });
    ensure!(u * v <= max_tokens, "unsupported image aspect ratio");
    Ok((2 * u, 2 * v))
}

// Read metadata without allocating from untrusted chunk lengths. Pillow
// also sees PNG eXIf after IDAT, beyond what the PNG header decoder sees.
fn chunk_exif(data: &[u8], format: ImageFormat) -> Option<&[u8]> {
    let mut chunks = match format {
        ImageFormat::Png => data.get(8..)?,
        ImageFormat::WebP => {
            let size = u32::from_le_bytes(*data.get(4..)?.first_chunk()?) as usize;
            data.get(12..8 + size)?
        }
        _ => return None,
    };
    loop {
        let (header, payload) = chunks.split_first_chunk::<8>()?;
        let (size, trailer, exif) = if format == ImageFormat::Png {
            if &header[4..] == b"IEND" {
                return None;
            }
            let n = u32::from_be_bytes(*header.first_chunk()?) as usize;
            (n, 4, &header[4..] == b"eXIf") // CRC
        } else {
            let n = u32::from_le_bytes(*header.last_chunk()?) as usize;
            (n, n % 2, &header[..4] == b"EXIF") // RIFF padding
        };
        let (body, next) = payload.split_at_checked(size)?;
        if exif {
            return Some(body);
        }
        chunks = next.get(trailer..)?;
    }
}

fn header(data: &[u8]) -> Result<(ImageFormat, impl ImageDecoder + '_, Orientation)> {
    let format = image::guess_format(data)?;
    ensure!(
        matches!(
            format,
            ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
        ),
        "unsupported image"
    );
    let mut decoder = ImageReader::with_format(Cursor::new(data), format).into_decoder()?;
    let (w, h) = decoder.dimensions();
    ensure!(
        (1..=MAX_PIXELS).contains(&(u64::from(w) * u64::from(h))),
        "invalid or oversized image"
    );
    let orientation =
        |exif: &[u8]| Orientation::from_exif_chunk(exif.strip_prefix(b"Exif\0\0").unwrap_or(exif));
    let orientation = if format == ImageFormat::Jpeg {
        decoder.exif_metadata()?.as_deref().and_then(orientation)
    } else {
        chunk_exif(data, format).and_then(orientation)
    }
    .unwrap_or(Orientation::NoTransforms);
    Ok((format, decoder, orientation))
}

fn inline_data(url: &str) -> Result<Vec<u8>> {
    let (prefix, payload) = url.split_once(',').context("expected an inline image")?;
    ensure!(
        [
            "data:image/png;base64",
            "data:image/jpeg;base64",
            "data:image/jpg;base64",
            "data:image/webp;base64"
        ]
        .iter()
        .any(|s| prefix.eq_ignore_ascii_case(s)),
        "expected an inline PNG, JPEG or WebP"
    );
    STANDARD
        .decode(payload)
        .map_err(|_| anyhow!("invalid image encoding"))
}

fn dimensions(data: &[u8]) -> Result<(u32, u32)> {
    let (_, decoder, orientation) =
        header(data).map_err(|_| anyhow!("invalid or oversized image"))?;
    let (w, h) = decoder.dimensions();
    Ok(if orientation.to_exif() >= 5 {
        (w, h)
    } else {
        (h, w)
    })
}

pub fn image_input(url: &str) -> Result<ImageInput> {
    image_bytes(inline_data(url)?)
}

/// Share header checks and cache identity between inline inputs and local diagnostics.
pub fn image_bytes(data: Vec<u8>) -> Result<ImageInput> {
    let (height, width) = dimensions(&data)?;
    let (h, w) = smart_resize(height, width, MAX_TOKENS)?;
    Ok(ImageInput {
        digest: Sha256::digest(&data).into(),
        data: data.into(),
        video: None,
        h,
        w,
        start: 0,
    })
}

// Pillow converts RGB(A)16 PNGs using the high byte, while its I;16
// grayscale mode clips each integer to 255. Alpha is discarded, never blended.
fn png_rgb(image: DynamicImage, grayscale: bool) -> RgbImage {
    use image::Rgb;
    let (w, h) = (image.width(), image.height());
    match image {
        DynamicImage::ImageLuma16(p) => {
            RgbImage::from_fn(w, h, |x, y| Rgb([p[(x, y)][0].min(255) as u8; 3]))
        }
        // The Rust PNG decoder expands a grayscale tRNS key into an alpha
        // channel. Pillow leaves these in I;16, unlike true grayscale-alpha.
        DynamicImage::ImageLumaA16(p) => RgbImage::from_fn(w, h, |x, y| {
            let gray = p[(x, y)][0];
            Rgb([if grayscale { gray.min(255) } else { gray >> 8 } as u8; 3])
        }),
        DynamicImage::ImageRgb16(p) => {
            RgbImage::from_fn(w, h, |x, y| Rgb(p[(x, y)].0.map(|v| (v >> 8) as u8)))
        }
        DynamicImage::ImageRgba16(p) => RgbImage::from_fn(w, h, |x, y| {
            Rgb(std::array::from_fn(|c| (p[(x, y)][c] >> 8) as u8))
        }),
        _ => image.into_rgb8(),
    }
}

// Like Pillow, use the first fully composited canvas even for animated
// WebP. Never decode an unbounded sequence of frames for a still image.
fn webp_rgb(data: &[u8], w: u32, h: u32) -> Result<RgbImage> {
    use libwebp_sys as ffi;
    use std::ptr;

    struct Decoder(*mut ffi::WebPAnimDecoder);
    impl Drop for Decoder {
        fn drop(&mut self) {
            // SAFETY: this owns the one decoder returned by WebPAnimDecoderNew.
            unsafe { ffi::WebPAnimDecoderDelete(self.0) }
        }
    }

    let input = ffi::WebPData {
        bytes: data.as_ptr(),
        size: data.len(),
    };
    let pixels = u64::from(w) * u64::from(h);
    ensure!((1..=MAX_PIXELS).contains(&pixels), "invalid WebP size");
    // SAFETY: input and the borrowed byte slice outlive the decoder. Check
    // native dimensions before allocating the canvas. NULL options select
    // unpremultiplied RGBA. All output parameters refer to live locals.
    unsafe {
        let (mut width, mut height) = (0, 0);
        ensure!(
            ffi::WebPGetInfo(input.bytes, input.size, &mut width, &mut height) != 0
                && (width, height) == (w as i32, h as i32),
            "invalid WebP header"
        );
        let raw = ffi::WebPAnimDecoderNew(&input, ptr::null());
        ensure!(!raw.is_null(), "invalid WebP");
        let decoder = Decoder(raw);
        let mut info: ffi::WebPAnimInfo = std::mem::zeroed();
        ensure!(
            ffi::WebPAnimDecoderGetInfo(decoder.0, &mut info) != 0
                && (info.canvas_width, info.canvas_height) == (w, h),
            "invalid WebP canvas"
        );
        let mut frame = ptr::null_mut();
        let mut timestamp = 0;
        ensure!(
            ffi::WebPAnimDecoderGetNext(decoder.0, &mut frame, &mut timestamp) != 0
                && !frame.is_null(),
            "invalid WebP frame"
        );
        // GetNext guarantees 4 * canvas_width * canvas_height bytes, valid
        // until advancing, resetting or freeing the decoder. Copy RGB now.
        let rgba = std::slice::from_raw_parts(frame.cast::<[u8; 4]>(), pixels as usize);
        let mut rgb = RgbImage::new(w, h);
        for (dst, src) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(rgba) {
            dst.copy_from_slice(&src[..3]);
        }
        Ok(rgb)
    }
}

fn decode(data: &[u8]) -> Result<RgbImage> {
    let (format, decoder, orientation) = header(data)?;
    let (w, h) = decoder.dimensions();
    // Use the same JPEG and WebP libraries as Pillow for IDCT, chroma
    // upsampling and RGB conversion. Verify dimensions before native decode.
    let pixels = match format {
        // IHDR byte 9 is the original PNG color type (0 = grayscale).
        ImageFormat::Png => png_rgb(
            DynamicImage::from_decoder(decoder)?,
            data.get(25) == Some(&0),
        ),
        ImageFormat::Jpeg => {
            use turbojpeg::{Colorspace, PixelFormat};
            let info = turbojpeg::read_header(data)?;
            ensure!(
                (info.width, info.height) == (w as usize, h as usize),
                "invalid JPEG"
            );
            if matches!(info.colorspace, Colorspace::CMYK | Colorspace::YCCK) {
                // Pillow assumes Adobe's inverted CMYK samples for JPEG.
                let cmyk = turbojpeg::decompress(data, PixelFormat::CMYK)?.pixels;
                let bytes = cmyk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| {
                        p[..3]
                            .iter()
                            .map(|&c| ((u16::from(c) * u16::from(p[3]) + 127) / 255) as u8)
                    })
                    .collect();
                RgbImage::from_raw(w, h, bytes).context("invalid CMYK JPEG")?
            } else {
                let jpeg = turbojpeg::decompress(data, PixelFormat::RGB)?;
                RgbImage::from_raw(w, h, jpeg.pixels).context("invalid JPEG")?
            }
        }
        ImageFormat::WebP => webp_rgb(data, w, h)?,
        _ => unreachable!(),
    };
    let mut image = DynamicImage::ImageRgb8(pixels);
    image.apply_orientation(orientation);
    Ok(image.into_rgb8())
}

fn sinc(x: f64) -> f64 {
    if x == 0. {
        1.
    } else {
        (PI * x).sin() / (PI * x)
    }
}

// ATen CPU _upsample_lanczos2d_aa for uint8 images (torch 2.16).
// Each axis shares one precision, chosen from the largest normalized tap.
// Each pass rounds and clamps to bytes before the next one.
struct Axis {
    taps: Vec<(usize, Vec<i16>)>,
    shift: u32,
}

impl Axis {
    fn new(input: usize, output: usize) -> Self {
        let scale = input as f64 / output as f64;
        let support = 3. * scale.max(1.);
        let inv = scale.max(1.).recip();
        let mut peak = 0.0_f64;
        let mut kernels = Vec::with_capacity(output);
        for i in 0..output {
            let center = (i as f64 + 0.5) * scale;
            let start = (center - support + 0.5) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let mut weights: Vec<_> = (start..end)
                .map(|j| {
                    let x = ((j as f64 - center + 0.5) * inv).abs();
                    if x < 3. { sinc(x) * sinc(x / 3.) } else { 0. }
                })
                .collect();
            let sum: f64 = weights.iter().sum();
            for w in &mut weights {
                *w /= sum;
                peak = peak.max(*w);
            }
            kernels.push((start, weights));
        }
        let mut shift = 0;
        while shift < 22 && (peak * f64::from(2 << shift) + 0.5) < 32768. {
            shift += 1;
        }
        let taps = kernels
            .into_iter()
            .map(|(start, weights)| {
                let ints = weights
                    .into_iter()
                    .map(|w| (w * f64::from(1 << shift)).round() as i16)
                    .collect();
                (start, ints)
            })
            .collect();
        Self { taps, shift }
    }

    fn sample(&self, index: usize, src: &[u8], stride: usize) -> [u8; 3] {
        let (start, weights) = &self.taps[index];
        let mut sum = [1_i32 << (self.shift - 1); 3];
        for (k, &weight) in weights.iter().enumerate() {
            let i = (start + k) * stride;
            for c in 0..3 {
                sum[c] += i32::from(src[i + c]) * i32::from(weight);
            }
        }
        sum.map(|x| (x >> self.shift).clamp(0, 255) as u8)
    }
}

fn resize(src: RgbImage, width: usize, height: usize) -> Vec<u8> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let mut pixels = src.into_raw();
    if width != w {
        let x = Axis::new(w, width);
        let mut rows = Vec::with_capacity(3 * width * h);
        for row in pixels.chunks_exact(3 * w) {
            for i in 0..width {
                rows.extend_from_slice(&x.sample(i, row, 3));
            }
        }
        pixels = rows;
    }
    if height != h {
        let y = Axis::new(h, height);
        let mut out = Vec::with_capacity(3 * width * height);
        for i in 0..height {
            for j in 0..width {
                out.extend_from_slice(&y.sample(i, &pixels[3 * j..], 3 * width));
            }
        }
        pixels = out;
    }
    pixels
}

impl ImageInput {
    pub fn count(&self) -> usize {
        self.h * self.w / 4
    }

    pub fn patches(&self) -> Result<Vec<u8>> {
        let read = |data: &[u8]| decode(data).map_err(|_| anyhow!("image decoding failed"));
        let rgb = read(&self.data)?;
        let (src_w, src_h) = rgb.dimensions();
        let limit = if self.video.is_some() {
            video::MAX_TOKENS
        } else {
            MAX_TOKENS
        };
        ensure!(
            smart_resize(src_h, src_w, limit)? == (self.h, self.w),
            "invalid image grid"
        );
        let width = self.w * PATCH;
        let first = resize(rgb, width, self.h * PATCH);
        // Release the first full-resolution canvas before decoding the second.
        let second = if let Some(frame) = &self.video
            && frame.second != self.data
        {
            let rgb = read(&frame.second)?;
            ensure!(
                rgb.dimensions() == (src_w, src_h),
                "video frame size mismatch"
            );
            Some(resize(rgb, width, self.h * PATCH))
        } else {
            None
        };
        // Torchvision fuses rescaling with normalization. Cast only after
        // the FP32 subtraction and division. Each row holds two CHW patches.
        let lut: [[u8; 2]; 256] =
            std::array::from_fn(|v| bf16::from_f32((v as f32 - 127.5) / 127.5).to_le_bytes());
        let mut out = Vec::with_capacity(self.h * self.w * PATCH * PATCH * 3 * 2 * 2);
        for y in 0..self.h {
            for x in 0..self.w {
                let start = out.len();
                let mut append = |pixels: &[u8]| {
                    for c in 0..3 {
                        for r in 0..PATCH {
                            let row = ((y * PATCH + r) * width + x * PATCH) * 3;
                            for j in 0..PATCH {
                                out.extend_from_slice(&lut[pixels[row + j * 3 + c] as usize]);
                            }
                        }
                    }
                };
                append(&first);
                if let Some(pixels) = &second {
                    append(pixels);
                } else {
                    out.extend_from_within(start..);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ExtendedColorType, ImageEncoder, Rgb, codecs::png::PngEncoder};

    #[test]
    fn native_grids_and_limits() {
        for (height, width, grid) in [
            (1, 1, (2, 2)),
            (29, 29, (2, 2)),
            (57, 57, (6, 6)),
            (512, 512, (38, 38)),
            (1791, 1791, (126, 126)),
            (1792, 1792, (128, 128)),
            (1793, 1793, (128, 128)),
            (2160, 4096, (92, 176)),
        ] {
            assert_eq!(smart_resize(height, width, MAX_TOKENS).unwrap(), grid);
        }
        assert!(smart_resize(1, 200_000, MAX_TOKENS).is_err());
        for url in [
            "https://example.invalid/test.png",
            "data:image/gif;base64,R0lGODlh",
            "data:image/png;base64,A B=",
            "data:image/jpeg;base64,cHVibGlj",
            // PNG header with 10000 x 4001 pixels, no image data.
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAJxAAAA+hCAIAAAAY6EJbAAAAAElEQVQ1rwYeAAAAAElFTkSuQmCC",
        ] {
            assert!(image_input(url).is_err());
        }
    }

    // Expected hashes come from transformers 5.19.0 MuseGlimmerImageProcessor
    // on CPU (torch 2.16, torchvision 0.29.2), after ImageOps.exif_transpose
    // and pixel_values.bfloat16().contiguous().view(torch.uint16).
    fn check(url: &str, grid: (usize, usize), expected: &str) {
        let input = image_input(url).unwrap();
        assert_eq!((input.h, input.w), grid);
        assert_eq!(input.count(), grid.0 * grid.1 / 4);
        assert_eq!(input.digest[..], Sha256::digest(&input.data)[..]);
        let local = image_bytes(input.data.to_vec()).unwrap();
        assert_eq!(
            (local.h, local.w, local.digest),
            (grid.0, grid.1, input.digest)
        );
        let patches = input.patches().unwrap();
        assert_eq!(patches.len(), grid.0 * grid.1 * 2352);
        assert_eq!(format!("{:x}", Sha256::digest(patches)), expected);
    }

    #[test]
    fn official_png_patches() {
        for (w, h, orientation, grid, expected) in [
            (
                28,
                28,
                1,
                (2, 2),
                "bfe7382cadc63592a1cb89843f9a0940fd43e6c481937b9c203d530799b31f66",
            ),
            (
                507,
                173,
                1,
                (12, 36),
                "2e5967690a2ba036ec21d7a5da9121646819126a34538779e7f84f0fa3e2b324",
            ),
            (
                79,
                149,
                6,
                (6, 12),
                "604d30ba414411f1b1804f66a76ade49f0db6cc32e79692642583bff2c365fa2",
            ),
        ] {
            let image = RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    (x * 31 + y * 13) as u8,
                    (x * 7 + y * 57) as u8,
                    ((x ^ y) * 101) as u8,
                ])
            });
            let mut data = vec![];
            let mut encoder = PngEncoder::new(&mut data);
            let mut exif =
                b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\0\0\0\0\0\0\0".to_vec();
            exif[19] = orientation;
            encoder.set_exif_metadata(exif).unwrap();
            encoder
                .write_image(&image, w, h, ExtendedColorType::Rgb8)
                .unwrap();
            check(
                &format!("DATA:IMAGE/PNG;BASE64,{}", STANDARD.encode(data)),
                grid,
                expected,
            );
        }
    }

    #[test]
    fn official_lossy_patches() {
        // Same synthetic ramp at 7 x 5, EXIF orientation 6. Freeze Pillow's
        // encoded bytes so encoder changes cannot affect this decoder test.
        let jpeg = concat!(
            "data:image/jpg;base64,",
            "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAQD",
            "AwQDAwQEAwQFBAQFBgoHBgYGBg0JCggKDw0QEA8NDw4RExgUERIXEg4PFRwVFxkZGxsbEBQdHx0aHxgaGxr/",
            "2wBDAQQFBQYFBgwHBwwaEQ8RGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoaGhoa",
            "GhoaGhr/wAARCAAFAAcDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAP/xAAiEAABAwMDBQAAAAAA",
            "AAAAAAABAgMRAAUTBhUhBAciMUH/xAAVAQEBAAAAAAAAAAAAAAAAAAAGB//EACARAAIBAwQDAAAAAAAAAAAA",
            "AAECBAMRIQAFBjEHEkH/2gAMAwEAAhEDEQA/AJ9Vo/SvafY2jZd4RdUPmMwYxY0tmB4qkEu+uIj7PClKacei",
            "Upsao9e7EOwF2bAHQGes6r3jjbo+5cViSpN2dg1z7ML2ZgMAgdAfNf/Z",
        );
        let webp = concat!(
            "data:image/webp;base64,",
            "UklGRrIAAABXRUJQVlA4WAoAAAAIAAAABgAABAAAVlA4IHIAAAAQAgCdASoHAAUAAUAmJbACdDKKwVyqRiag",
            "AP7zY38VidVG0lLx07QyY3XdPeU//MEeKCxqVrX9xOGX/25K8Wpf/xhPUyFuDahSr/St9wao/+Ks79zO3+Lf",
            "ZmAyn3//oTX7GcPeCHyL/0UH/+CH/4AAAABFWElGGgAAAE1NACoAAAAIAAEBEgADAAAAAQAGAAAAAAAA",
        );
        check(
            jpeg,
            (2, 2),
            "61f4f04a812f54693c201164e2c6dba7dd01bedb0fa96d5f29132959572bce30",
        );
        check(
            webp,
            (2, 2),
            "ae2939155eca00ba74ed195f2ebf75779cccc68371098fb533bfeec050c4e8ec",
        );
    }
}
