//! Still pictures.

use std::fs::File;
use std::io::{Cursor, Read};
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
            let heif = Heif::detect(path)?;
            let mut first = anyhow::Error::from(first);
            if heif != Heif::No {
                match heif_dec(path, cancel) {
                    Ok(Some(image)) => return Ok(finish(image)),
                    Err(e) if heif == Heif::Tiled || cancel.is_set() => return Err(e),
                    Err(e) => first = e,
                    // Older versions of ffmpeg would take one of the tiles for the whole picture.
                    Ok(None) if heif == Heif::Tiled => {
                        bail!("`heif-dec` or `heif-convert` (libheif) is needed for this picture but was not found on PATH")
                    }
                    Ok(None) => {}
                }
            }
            // AVIF, HEIC, PSD, and unusual flavours of the rest.
            let ffmpeg = proc::need("ffmpeg", "this kind of image").with_context(|| format!("{first:#}"))?;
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

/// HEIC, HEIF and AVIF share a container.
#[derive(Clone, Copy, PartialEq)]
enum Heif {
    No,
    Single,
    /// Put together from tiles, as phones do.
    Tiled,
}

impl Heif {
    fn detect(path: &Path) -> Result<Self> {
        let mut head = Vec::new();
        File::open(path)?.take(256 << 10).read_to_end(&mut head)?;
        Ok(match head.get(4..8) {
            Some(b"ftyp") if head.windows(4).any(|w| w == b"grid") => Self::Tiled,
            Some(b"ftyp") => Self::Single,
            _ => Self::No,
        })
    }
}

/// Decode with libheif's own program, if it is installed.
fn heif_dec(path: &Path, cancel: &Cancel) -> Result<Option<DynamicImage>> {
    // The name changed in libheif 1.18.
    let Some(program) = proc::find("heif-dec").or_else(|| proc::find("heif-convert")) else { return Ok(None) };
    let dir = tempfile::Builder::new().prefix("wolfe-heif-").tempdir()?;
    let mut command = Command::new(program);
    command.args(["-q", "95"]).arg(std::path::absolute(path)?).arg(dir.path().join("picture.jpg"));
    proc::run_watched(&mut command, Duration::from_secs(60), cancel, proc::at_most(MAX_BYTES, dir.path()))
        .context("could not decode the image")?;
    // Files with several pictures are numbered. There may be a depth map next to them.
    let first = ["picture.jpg", "picture-1.jpg"].map(|name| dir.path().join(name)).into_iter().find(|p| p.is_file());
    let first = first.context("libheif found no picture in the file")?;
    let mut reader = ImageReader::open(first)?.with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_BYTES);
    reader.limits(limits);
    // Already upright, whatever the metadata copied from the original says.
    Ok(Some(reader.decode()?))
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
