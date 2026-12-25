//! Still pictures.

use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage, imageops::FilterType};

use crate::media::input;
use crate::proc;

/// Larger pictures are scaled down: the embedding model looks at far fewer pixels anyway.
const MAX_SIDE: u32 = 2048;

/// Decode, turn upright, and put on a white background.
pub fn load(path: &Path) -> Result<RgbImage> {
    match read(ImageReader::open(path)?.with_guessed_format()?) {
        Ok(image) => Ok(finish(image)),
        Err(first) => {
            // AVIF, HEIC, PSD, and unusual flavours of the rest.
            let ffmpeg = proc::need("ffmpeg", "this kind of image").with_context(|| first.to_string())?;
            let output = proc::run(
                Command::new(ffmpeg)
                    .args(["-nostdin", "-v", "error", "-i"])
                    .arg(input(path))
                    .args(["-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"]),
                Duration::from_secs(60),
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
    let mut decoder = reader.into_decoder()?;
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
