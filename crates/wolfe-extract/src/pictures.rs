//! Still pictures.

use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageDecoder, ImageError, ImageReader, Limits, RgbImage, imageops::FilterType};

use crate::media::{input, refuse_playlists};
use crate::proc::{self, Cancel};

/// Larger pictures are scaled down: the embedding model looks at far fewer pixels anyway.
const MAX_SIDE: u32 = 2048;
const SHRINK: &str = "scale=w='min(2048,iw)':h='min(2048,ih)':force_original_aspect_ratio=decrease";
/// Most memory a decoded picture may take: 170 megapixels in RGB.
const MAX_BYTES: u64 = 512 << 20;
/// The same for ffmpeg.
const MAX_PIXELS: &str = "170000000";

/// Decode, turn upright, and put on a white background.
pub fn load(path: &Path, cancel: &Cancel) -> Result<RgbImage> {
    match read(ImageReader::open(path)?.with_guessed_format()?) {
        Ok(image) => Ok(finish(image)),
        Err(ImageError::Limits(e)) => bail!("the picture is too large: {e}"),
        Err(first) => {
            refuse_playlists(path)?;
            // AVIF, HEIC, PSD, and unusual flavours of the rest.
            let ffmpeg = proc::need("ffmpeg", "this kind of image").with_context(|| first.to_string())?;
            let output = proc::run(
                Command::new(ffmpeg)
                    .args(["-nostdin", "-v", "error", "-max_pixels", MAX_PIXELS, "-i"])
                    .arg(input(path))
                    .args(["-vf", SHRINK, "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"]),
                Duration::from_secs(60),
                cancel,
            )
            .context("could not decode the image")?;
            let png = ImageReader::new(Cursor::new(output.stdout)).with_guessed_format()?;
            Ok(finish(read(png).context("ffmpeg found no picture in the file")?))
        }
    }
}

/// Decode a picture held in memory.
pub fn decode(bytes: &[u8]) -> Result<RgbImage> {
    Ok(finish(read(ImageReader::new(Cursor::new(bytes)).with_guessed_format()?)?))
}

fn read(reader: ImageReader<impl std::io::BufRead + std::io::Seek>) -> image::ImageResult<DynamicImage> {
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_BYTES);
    let mut decoder = reader.into_decoder()?;
    // The buffer for the finished picture is not covered by the decoder's own limits.
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

fn finish(mut image: DynamicImage) -> RgbImage {
    if image.width().max(image.height()) > MAX_SIDE {
        image = image.resize(MAX_SIDE, MAX_SIDE, FilterType::Triangle);
    }
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        let over = |c: u8| ((c as u32 * a as u32 + 255 * (255 - a as u32) + 127) / 255) as u8;
        image::Rgb([over(r), over(g), over(b)])
    })
}
