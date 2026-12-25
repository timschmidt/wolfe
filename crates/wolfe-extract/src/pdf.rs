//! PDF pages as text and pictures, in pure Rust.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use anyhow::{Context as _, Result, bail};
use hayro::hayro_interpret::font::GlyphRun;
use hayro::hayro_interpret::hayro_cmap::BfString;
use hayro::hayro_interpret::hayro_syntax::{DecryptionError, LoadPdfError, Pdf, page::Page};
use hayro::hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps, InterpreterCache,
    InterpreterSettings, SoftMask, TransformExt, interpret_page,
};
use hayro::kurbo::{Affine, BezPath, Point, Rect};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings, render};
use image::RgbImage;

/// Longest side of a rendered page in pixels, a little more than the embedding model looks at.
const LONG_SIDE: f32 = 1024.0;
/// Fonts and images are cached between pages; start afresh now and then to bound memory.
const PAGES_PER_CACHE: usize = 32;

/// What one page holds. Either part may be missing if the page is broken.
pub struct PageContent {
    /// From 1.
    pub number: u64,
    pub text: Result<String>,
    pub image: Result<RgbImage>,
}

/// Open `path` and hand every page to `each`.
pub fn pages(path: &Path, mut each: impl FnMut(PageContent) -> Result<()>) -> Result<()> {
    let data = std::fs::read(path).context("reading the PDF")?;
    let pdf = match catch_unwind(AssertUnwindSafe(|| Pdf::new(data))) {
        Ok(Ok(pdf)) => pdf,
        Ok(Err(LoadPdfError::Decryption(DecryptionError::PasswordProtected))) => bail!("the PDF needs a password"),
        Ok(Err(LoadPdfError::Decryption(e))) => bail!("the PDF cannot be decrypted: {e}"),
        Ok(Err(LoadPdfError::Invalid)) | Err(_) => bail!("not a valid PDF, or damaged beyond repair"),
    };
    let pages = pdf.pages();
    if pages.is_empty() {
        bail!("the PDF has no pages");
    }
    let settings = InterpreterSettings::default();
    for (block, group) in pages.chunks(PAGES_PER_CACHE).enumerate() {
        let mut text_cache = InterpreterCache::new();
        let mut render_cache = RenderCache::new();
        for (i, page) in group.iter().enumerate() {
            let text = guarded("reading the text", || page_text(page, &text_cache, &settings));
            let image = guarded("rendering", || page_image(page, &render_cache, &settings)).and_then(|image| image);
            // A panic may have left a cache half updated.
            if text.is_err() {
                text_cache = InterpreterCache::new();
            }
            if image.is_err() {
                render_cache = RenderCache::new();
            }
            each(PageContent { number: (block * PAGES_PER_CACHE + i + 1) as u64, text, image })?;
        }
    }
    Ok(())
}

fn guarded<T>(what: &str, f: impl FnOnce() -> T) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| anyhow::anyhow!("{what} failed on a malformed page"))
}

fn page_image<'a>(page: &'a Page<'a>, cache: &RenderCache<'a>, settings: &InterpreterSettings) -> Result<RgbImage> {
    let (width, height) = page.render_dimensions();
    let long = width.max(height);
    if !(long.is_finite() && long > 0.0 && width.min(height) > 0.0) {
        bail!("the page has no area");
    }
    let scale = LONG_SIDE / long;
    // Never let a sliver of a page round down to nothing.
    let (x_scale, y_scale) = (scale.max(1.5 / width), scale.max(1.5 / height));
    let pixmap = render(
        page,
        cache,
        settings,
        &RenderSettings::default(),
        &PixmapSettings { x_scale, y_scale, bg_color: WHITE },
    );
    let (w, h) = (pixmap.width() as u32, pixmap.height() as u32);
    let rgb = pixmap.data_as_u8_slice().as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    RgbImage::from_raw(w, h, rgb).context("unexpected image size")
}

fn page_text<'a>(page: &'a Page<'a>, cache: &InterpreterCache<'a>, settings: &InterpreterSettings) -> String {
    let (width, height) = page.render_dimensions();
    let area = Rect::new(0.0, 0.0, width as f64, height as f64);
    let mut context =
        Context::new(page.initial_transform(true).to_kurbo(), area, cache, page.xref(), settings.clone());
    let mut device = TextDevice::default();
    interpret_page(page, &mut context, &mut device);
    device.into_text()
}

/// Glyphs in the order they are drawn, joined into pieces of lines.
#[derive(Default)]
struct TextDevice {
    lines: Vec<Line>,
    previous_run: Vec<(Point, String)>,
}

struct Line {
    text: String,
    /// Where the line starts, y pointing down.
    start: Point,
    /// Where the next glyph is expected.
    end: Point,
    /// Unit vector along the line.
    direction: (f64, f64),
    size: f64,
}

struct GlyphBox {
    text: String,
    start: Point,
    end: Point,
    direction: (f64, f64),
    size: f64,
}

impl TextDevice {
    fn push(&mut self, glyph: GlyphBox) {
        if let Some(line) = self.lines.last_mut() {
            let size = line.size.max(glyph.size);
            let (dx, dy) = (glyph.start.x - line.end.x, glyph.start.y - line.end.y);
            let along = dx * line.direction.0 + dy * line.direction.1;
            let across = dy * line.direction.0 - dx * line.direction.1;
            let parallel = line.direction.0 * glyph.direction.0 + line.direction.1 * glyph.direction.1;
            // Superscripts stay on the line; a jump back or far ahead (a column, a table cell) does not.
            if parallel > 0.98 && across.abs() < 0.5 * size && along > -0.6 * size && along < 3.0 * size {
                let blank = |c: Option<char>| c.is_none_or(char::is_whitespace);
                if along > 0.17 * size && !blank(line.text.chars().last()) && !blank(glyph.text.chars().next()) {
                    line.text.push(' ');
                }
                line.text.push_str(&glyph.text);
                line.end = glyph.end;
                line.size = size;
                return;
            }
        }
        self.lines.push(Line {
            text: glyph.text,
            start: glyph.start,
            end: glyph.end,
            direction: glyph.direction,
            size: glyph.size,
        });
    }

    fn into_text(mut self) -> String {
        self.lines.retain(|line| !line.text.trim().is_empty());
        // Files normally draw text in reading order, which also keeps columns apart. Some draw it in
        // no useful order at all: then go by position.
        let up = self.lines.windows(2).filter(|w| w[1].start.y < w[0].start.y - 0.5 * w[0].size).count();
        if self.lines.len() > 8 && up * 5 > self.lines.len() * 2 {
            self.sort_by_position();
        }
        let mut out = String::new();
        let mut previous: Option<&Line> = None;
        for line in &self.lines {
            if let Some(before) = previous {
                let size = before.size.max(line.size);
                let drop = line.start.y - before.end.y;
                if drop.abs() < 0.5 * size && line.start.x > before.end.x {
                    out.push('\t');
                } else if drop.abs() > 1.9 * size {
                    out.push_str("\n\n");
                } else {
                    out.push('\n');
                }
            }
            out.push_str(line.text.trim());
            previous = Some(line);
        }
        out
    }

    fn sort_by_position(&mut self) {
        self.lines.sort_by(|a, b| a.start.y.total_cmp(&b.start.y));
        // Group what shares a baseline, then go left to right.
        let mut from = 0;
        while from < self.lines.len() {
            let (y, size) = (self.lines[from].start.y, self.lines[from].size);
            let count = self.lines[from..].iter().take_while(|l| l.start.y - y < 0.5 * size).count();
            self.lines[from..from + count].sort_by(|a, b| a.start.x.total_cmp(&b.start.x));
            from += count;
        }
    }
}

fn unicode(text: BfString) -> String {
    let mut out = String::new();
    let mut add = |c: char| match c {
        'ﬀ' => out.push_str("ff"),
        'ﬁ' => out.push_str("fi"),
        'ﬂ' => out.push_str("fl"),
        'ﬃ' => out.push_str("ffi"),
        'ﬄ' => out.push_str("ffl"),
        '\u{a0}' => out.push(' '),
        '\u{ad}' => out.push('-'),
        c if c.is_control() => {}
        c => out.push(c),
    };
    match text {
        BfString::Char(c) => add(c),
        BfString::String(s) => s.chars().for_each(add),
    }
    out
}

impl<'a> Device<'a> for TextDevice {
    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, _: &DrawMode) {
        let mut glyphs = Vec::with_capacity(run.glyphs().len());
        for glyph in run.glyphs() {
            let Some(text) = glyph.as_unicode().map(unicode).filter(|t| !t.is_empty()) else { continue };
            // Glyph space has 1000 units per em.
            let place: Affine = props.transform * glyph.transform();
            let start = place * Point::ORIGIN;
            let size = (place * Point::new(0.0, 1000.0) - start).hypot();
            let advance = match &**glyph {
                hayro::hayro_interpret::font::Glyph::Outline(g) => g.advance_width(),
                hayro::hayro_interpret::font::Glyph::Type3(g) => g.advance_width(),
            };
            let em = place * Point::new(1000.0, 0.0) - start;
            let length = em.hypot();
            if !(length.is_finite() && length > 0.0 && size.is_finite() && size > 0.0) {
                continue;
            }
            let end = place * Point::new(advance.filter(|a| *a > 0.0).unwrap_or(500.0) as f64, 0.0);
            glyphs.push(GlyphBox { text, start, end, direction: (em.x / length, em.y / length), size });
        }
        // Outlined or shadowed text is drawn twice in (nearly) the same place.
        let current: Vec<_> = glyphs.iter().map(|g| (g.start, g.text.clone())).collect();
        let repeated = !current.is_empty()
            && current.len() == self.previous_run.len()
            && glyphs.iter().zip(&self.previous_run).all(|(g, (point, text))| {
                g.text == *text && (g.start - *point).hypot() < 0.15 * g.size
            });
        if !repeated {
            glyphs.into_iter().for_each(|g| self.push(g));
        }
        self.previous_run = current;
    }

    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(&mut self, _: f32, _: Option<SoftMask<'a>>, _: BlendMode, _: bool, _: bool) {}
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}
