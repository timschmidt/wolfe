//! PDF pages as text and pictures, in pure Rust.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use hayro::hayro_interpret::font::GlyphRun;
use hayro::hayro_interpret::hayro_cmap::BfString;
use hayro::hayro_interpret::hayro_syntax::{DecryptionError, LoadPdfError, Pdf, page::Page};
use hayro::hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps, InterpreterCache,
    InterpreterSettings, InterpreterWarning, SoftMask, TransformExt, interpret_page,
};
use hayro::kurbo::{Affine, BezPath, Point, Rect};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings, render};
use image::RgbImage;

use crate::MAX_WHOLE_FILE;
use crate::proc::Cancel;
use crate::walk::read_whole;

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

pub enum Event {
    Page(PageContent),
    /// Something could not be shown, somewhere in the file. Sent once for each kind of problem.
    Warning(String),
}

/// How long a page may take.
pub const PAGE_TIME: Duration = Duration::from_secs(60);
/// Deeply nested objects need more than the usual two megabytes.
const STACK: usize = 64 << 20;
/// Most text of one page, in bytes. A whole novel is below one megabyte.
const MAX_TEXT: usize = 8 << 20;

/// Open `path` and hand every page to `each`.
///
/// A few bytes of PDF can ask for work without end, and the interpreter cannot be interrupted. So it
/// runs on a thread of its own, which is left to itself if a page takes longer than `limit`.
pub fn pages(
    path: &Path,
    cancel: &Cancel,
    limit: Duration,
    mut each: impl FnMut(Event) -> Result<()>,
) -> Result<()> {
    let (sender, receiver) = sync_channel(1);
    let stop = StopOnDrop(Arc::new(AtomicBool::new(false)));
    let (path, stopped) = (path.to_path_buf(), stop.0.clone());
    std::thread::Builder::new().name("pdf".into()).stack_size(STACK).spawn(move || {
        let result = work(&path, &stopped, &mut |event| sender.send(Ok(event)).is_ok());
        if let Err(e) = result {
            let _ = sender.send(Err(e));
        }
    })?;
    let mut since = Instant::now();
    loop {
        match receiver.recv_timeout(Duration::from_millis(50)) {
            Ok(event) => {
                each(event?)?;
                since = Instant::now();
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => {
                cancel.check()?;
                if since.elapsed() > limit {
                    bail!("a page took longer than {} s; the rest was skipped", limit.as_secs());
                }
            }
        }
    }
}

/// Tells the thread that nobody is waiting for it any more.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// `send` returns false when nobody is listening any more.
fn work(path: &Path, stop: &Arc<AtomicBool>, send: &mut dyn FnMut(Event) -> bool) -> Result<()> {
    let data = read_whole(path, MAX_WHOLE_FILE).context("reading the PDF")?;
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
    // Problems found so far, and how many of them were passed on.
    let problems = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let mut reported = 0;
    let found = problems.clone();
    let settings = InterpreterSettings {
        warning_sink: Arc::new(move |warning| {
            let problem = match warning {
                InterpreterWarning::UnsupportedFont => "text in an unsupported font may be missing",
                InterpreterWarning::ImageDecodeFailure => "a picture could not be decoded",
                InterpreterWarning::UnresolvedAnnotationAppearance => "an annotation could not be shown",
                _ => "something could not be shown",
            };
            let mut found = found.lock().unwrap_or_else(|e| e.into_inner());
            if !found.contains(&problem) {
                found.push(problem);
            }
        }),
        ..Default::default()
    };
    for (block, group) in pages.chunks(PAGES_PER_CACHE).enumerate() {
        let mut text_cache = InterpreterCache::new();
        let mut render_cache = RenderCache::new();
        for (i, page) in group.iter().enumerate() {
            let number = (block * PAGES_PER_CACHE + i + 1) as u64;
            // The text first: this device can stop, and what goes on forever here would there too.
            let text = guarded("reading the text", || page_text(page, &text_cache, &settings, stop));
            if stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            let image = guarded("rendering", || page_image(page, &render_cache, &settings)).and_then(|image| image);
            // A panic may have left a cache half updated.
            if text.is_err() {
                text_cache = InterpreterCache::new();
            }
            if image.is_err() {
                render_cache = RenderCache::new();
            }
            let known = problems.lock().unwrap_or_else(|e| e.into_inner()).clone();
            for problem in &known[reported..] {
                if !send(Event::Warning(format!("page {number}: {problem}"))) {
                    return Ok(());
                }
            }
            reported = known.len();
            if !send(Event::Page(PageContent { number, text, image })) {
                return Ok(());
            }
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

fn page_text<'a>(
    page: &'a Page<'a>,
    cache: &InterpreterCache<'a>,
    settings: &InterpreterSettings,
    stop: &Arc<AtomicBool>,
) -> String {
    let (width, height) = page.render_dimensions();
    let area = Rect::new(0.0, 0.0, width as f64, height as f64);
    let mut context =
        Context::new(page.initial_transform(true).to_kurbo(), area, cache, page.xref(), settings.clone());
    let mut device = TextDevice { stop: stop.clone(), lines: Vec::new(), previous_run: Vec::new(), length: 0 };
    interpret_page(page, &mut context, &mut device);
    device.into_text()
}

/// Glyphs in the order they are drawn, joined into pieces of lines.
struct TextDevice {
    stop: Arc<AtomicBool>,
    lines: Vec<Line>,
    previous_run: Vec<(Point, String)>,
    /// Bytes of text so far.
    length: usize,
}

struct Line {
    text: String,
    /// Where the glyphs start in `text`, and their left and right ends on the page.
    glyphs: Vec<(usize, Point, Point)>,
    /// The left end of the line, y pointing down, and the right one, where the next glyph is expected.
    start: Point,
    end: Point,
    /// Unit vector along the line.
    direction: (f64, f64),
    size: f64,
    /// Whether there is right-to-left writing, and how often such glyphs were drawn to the right
    /// of the previous one minus how often to the left.
    rtl: bool,
    rightwards: i32,
}

struct GlyphBox {
    text: String,
    start: Point,
    end: Point,
    direction: (f64, f64),
    size: f64,
}

impl Line {
    /// Distance from `from` to `to` along and across the line.
    fn distance(&self, from: Point, to: Point) -> (f64, f64) {
        let (dx, dy) = (to.x - from.x, to.y - from.y);
        (dx * self.direction.0 + dy * self.direction.1, dy * self.direction.0 - dx * self.direction.1)
    }

    fn add(&mut self, text: &str, (start, end): (Point, Point), space: bool) {
        let blank = |c: Option<char>| c.is_none_or(char::is_whitespace);
        if space && !blank(self.text.chars().last()) && !blank(text.chars().next()) {
            self.text.push(' ');
        }
        self.glyphs.push((self.text.len(), start, end));
        self.text.push_str(text);
    }

    /// Put right-to-left writing that was drawn from left to right into reading order.
    fn restore_order(&mut self) {
        if self.rtl && self.rightwards > 0 {
            // A space that was only a gap between glyphs is one of its own.
            let glyphs = self.pieces().flat_map(|(text, ..)| {
                let glyph = text.strip_suffix(' ').filter(|glyph| !glyph.is_empty());
                [glyph.unwrap_or(text), glyph.map_or("", |_| " ")]
            });
            let glyphs: Vec<&str> = glyphs.filter(|glyph| !glyph.is_empty()).collect();
            self.text = reading_order(&glyphs);
        }
    }

    /// The glyphs with their left and right ends.
    fn pieces(&self) -> impl Iterator<Item = (&str, Point, Point)> {
        let ends = self.glyphs.iter().skip(1).map(|g| g.0).chain([self.text.len()]);
        self.glyphs.iter().zip(ends).map(|(&(from, start, end), to)| (&self.text[from..to], start, end))
    }

    /// Whether the other piece lies on the same line within the extent of this one, or the reverse.
    fn overlaps(&self, other: &Line) -> bool {
        let size = self.size.max(other.size);
        let (to_end, across) = self.distance(self.start, other.end);
        let (to_start, _) = self.distance(other.start, self.end);
        across.abs() < 0.5 * size && to_end > 0.3 * size && to_start > 0.3 * size
    }

    /// Put the glyphs of both pieces in the order of their positions.
    fn interleave(&mut self, other: &Line) {
        let mut glyphs: Vec<_> = self.pieces().chain(other.pieces()).collect();
        let along = |p: Point| self.distance(self.start, p).0;
        glyphs.sort_by(|a, b| along(a.1).total_cmp(&along(b.1)));
        let mut merged = Line {
            text: String::new(),
            glyphs: Vec::new(),
            start: glyphs[0].1,
            end: glyphs[0].1,
            direction: self.direction,
            size: self.size.max(other.size),
            rtl: true,
            rightwards: 1,
        };
        for (text, start, end) in glyphs {
            let gap = merged.distance(merged.end, start).0;
            // Not the spaces that only stood for a gap; the gaps are different now.
            let glyph = text.strip_suffix(' ').filter(|glyph| !glyph.is_empty()).unwrap_or(text);
            merged.add(glyph, (start, end), is_space(gap, merged.size));
            merged.end = end;
        }
        *self = merged;
    }
}

/// Close enough to continue a line. Superscripts stay on the line; a jump back or far ahead (a column,
/// a table cell) does not.
fn adjacent((along, across): (f64, f64), size: f64) -> bool {
    across.abs() < 0.5 * size && along > -0.6 * size && along < 3.0 * size
}

/// A gap that stands for a space.
fn is_space(along: f64, size: f64) -> bool {
    along > 0.17 * size
}

fn is_rtl(c: char) -> bool {
    matches!(c, '\u{590}'..='\u{65f}' | '\u{66a}'..='\u{6ef}' | '\u{6fa}'..='\u{8ff}' | '\u{fb1d}'..='\u{fdff}'
        | '\u{fe70}'..='\u{fefc}' | '\u{10800}'..='\u{10fff}' | '\u{1e800}'..='\u{1efff}')
}

/// From the order on the page, left to right, to the order in which it is read. This undoes the last
/// step of the Unicode bidirectional algorithm, with levels guessed from the characters alone.
fn reading_order(glyphs: &[&str]) -> String {
    #[derive(Clone, Copy, PartialEq)]
    enum Class {
        Rtl,
        Ltr,
        Number,
        Other,
    }
    let class = |glyph: &&str| {
        if glyph.chars().any(is_rtl) {
            Class::Rtl
        } else if glyph.chars().any(char::is_numeric) {
            Class::Number
        } else if glyph.chars().any(char::is_alphabetic) {
            Class::Ltr
        } else {
            Class::Other
        }
    };
    let mut classes: Vec<Class> = glyphs.iter().map(class).collect();
    // "3.14" and "12:30" are one number.
    for i in 1..classes.len().saturating_sub(1) {
        let inside = classes[i - 1] == Class::Number && classes[i + 1] == Class::Number;
        if inside && matches!(glyphs[i], "." | "," | ":" | "/" | "-") {
            classes[i] = Class::Number;
        }
    }
    let count = |class| classes.iter().filter(|c| **c == class).count();
    let base_rtl = count(Class::Rtl) >= count(Class::Ltr);
    let strong = |mut range: Box<dyn Iterator<Item = usize>>| {
        range.find(|&i| classes[i] != Class::Other).map(|i| classes[i])
    };
    let levels: Vec<u8> = (0..glyphs.len())
        .map(|i| {
            let around = (strong(Box::new((0..i).rev())), strong(Box::new(i + 1..glyphs.len())));
            match (classes[i], around) {
                (Class::Rtl, _) => 1,
                (Class::Ltr | Class::Number, _) if base_rtl => 2,
                (Class::Other, (Some(Class::Ltr), Some(Class::Ltr))) if base_rtl => 2,
                (Class::Other, (Some(Class::Ltr), Some(Class::Number)) | (Some(Class::Number), Some(Class::Ltr)))
                    if base_rtl =>
                {
                    2
                }
                (Class::Other, _) if base_rtl => 1,
                (Class::Number, (Some(Class::Rtl), Some(Class::Rtl))) => 2,
                (Class::Other, (Some(Class::Rtl), Some(Class::Rtl))) => 1,
                _ => 0,
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..glyphs.len()).collect();
    for level in [2, 1] {
        let mut from = 0;
        while from < order.len() {
            let run = levels[from..].iter().take_while(|l| **l >= level).count();
            order[from..from + run].reverse();
            from += run.max(1);
        }
    }
    order.into_iter().map(|i| glyphs[i]).collect()
}

impl TextDevice {
    /// Leave the interpreter when nobody is waiting for the result any more.
    fn check(&self) {
        if self.stop.load(Ordering::Relaxed) {
            // Unlike a panic, this prints nothing.
            resume_unwind(Box::new("stopped"));
        }
    }

    /// `leftwards` tells whether the glyph may continue right-to-left writing at its left end.
    fn push(&mut self, glyph: GlyphBox, leftwards: bool) {
        self.length += glyph.text.len();
        if self.length > MAX_TEXT {
            return;
        }
        let rtl = glyph.text.chars().any(is_rtl);
        if let Some(line) = self.lines.last_mut() {
            let size = line.size.max(glyph.size);
            let parallel = line.direction.0 * glyph.direction.0 + line.direction.1 * glyph.direction.1;
            let ahead = line.distance(line.end, glyph.start);
            let behind = line.distance(glyph.end, line.start);
            if parallel > 0.98 && adjacent(ahead, size) {
                line.add(&glyph.text, (glyph.start, glyph.end), is_space(ahead.0, size));
                line.rightwards += (line.rtl && rtl) as i32;
                line.end = glyph.end;
                line.size = size;
                line.rtl |= rtl;
                return;
            }
            if leftwards && parallel > 0.98 && (rtl || line.rtl) && adjacent(behind, size) && behind.0 < 0.6 * size {
                line.add(&glyph.text, (glyph.start, glyph.end), is_space(behind.0, size));
                line.rightwards -= (line.rtl && rtl) as i32;
                line.start = glyph.start;
                line.size = size;
                line.rtl |= rtl;
                return;
            }
        }
        self.lines.push(Line {
            text: glyph.text,
            glyphs: vec![(0, glyph.start, glyph.end)],
            start: glyph.start,
            end: glyph.end,
            direction: glyph.direction,
            size: glyph.size,
            rtl,
            rightwards: 0,
        });
    }

    /// Right-to-left lines often come in pieces, each to the left of the one before.
    fn join_rtl(&mut self) {
        if !self.lines.iter().any(|line| line.rtl) {
            return;
        }
        // Characters missing from a font are drawn separately, in the gaps left for them.
        let mut pieces: Vec<Line> = Vec::with_capacity(self.lines.len());
        for line in self.lines.drain(..) {
            match pieces.last_mut() {
                Some(before) if (before.rtl || line.rtl) && before.overlaps(&line) => before.interleave(&line),
                _ => pieces.push(line),
            }
        }
        let mut joined: Vec<Line> = Vec::with_capacity(pieces.len());
        for mut line in pieces {
            line.restore_order();
            if let Some(before) = joined.last_mut().filter(|before| before.rtl || line.rtl) {
                let size = before.size.max(line.size);
                let gap = before.distance(line.end, before.start);
                if adjacent(gap, size) {
                    before.add(&line.text, (line.start, line.end), is_space(gap.0, size));
                    before.start = line.start;
                    before.rtl = true;
                    continue;
                }
            }
            joined.push(line);
        }
        self.lines = joined;
    }

    fn into_text(mut self) -> String {
        self.lines.retain(|line| !line.text.trim().is_empty());
        self.join_rtl();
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
        self.check();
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
            // Words drawn from left to right are placed as a whole, by `join_rtl`; so are numbers.
            let rightwards = glyphs.windows(2).any(|w| {
                let (dx, dy) = (w[1].start.x - w[0].start.x, w[1].start.y - w[0].start.y);
                dx * w[0].direction.0 + dy * w[0].direction.1 > 0.1 * w[0].size
            });
            for glyph in glyphs {
                let word = glyph.text.chars().any(|c| c.is_alphanumeric() && !is_rtl(c));
                self.push(glyph, !rightwards && !word);
            }
        }
        self.previous_run = current;
    }

    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {
        self.check();
    }
    fn push_clip_path(&mut self, _: &ClipPath) {
        self.check();
    }
    fn push_transparency_group(&mut self, _: f32, _: Option<SoftMask<'a>>, _: BlendMode, _: bool, _: bool) {
        self.check();
    }
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {
        self.check();
    }
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(visual: &str) -> String {
        let glyphs: Vec<String> = visual.chars().map(String::from).collect();
        reading_order(&glyphs.iter().map(String::as_str).collect::<Vec<_>>())
    }

    #[test]
    fn right_to_left() {
        let turned = |s: &str| s.chars().rev().collect::<String>();
        assert_eq!(order(&turned("שלום עולם")), "שלום עולם");
        // Numbers and foreign words keep their direction.
        assert_eq!(order(&format!("{} 12:30 {}", turned("בערב"), turned("בשעה"))), "בשעה 12:30 בערב");
        assert_eq!(order(&format!("{} Big Ben {}", turned("גבוה"), turned("השעון"))), "השעון Big Ben גבוה");
        assert_eq!(order(&format!("The word {} means peace", turned("שלום"))), "The word שלום means peace");
    }
}
