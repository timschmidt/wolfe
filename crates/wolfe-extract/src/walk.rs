//! Takes one file apart, following containers down to their members.

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path};

use anyhow::{Context, Result, anyhow, bail};

use crate::formats::{Kind, kind_of};
use crate::proc::Cancel;
use crate::{Extractor, Item, Modality, Outcome, Payload, Sink, Unit, chunk};

/// Containers inside containers inside ...
const MAX_DEPTH: u32 = 4;

/// The sink refused an item, so everything stops, however deeply nested.
#[derive(Debug)]
struct Aborted(anyhow::Error);

impl fmt::Display for Aborted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Aborted {}

pub struct Walk<'a> {
    pub extractor: &'a Extractor,
    sink: &'a mut dyn Sink,
    depth: u32,
    /// Bytes that may still be unpacked.
    pub budget: u64,
    pub cancel: Cancel,
}

impl<'a> Walk<'a> {
    pub fn new(extractor: &'a Extractor, sink: &'a mut dyn Sink) -> Self {
        Self { extractor, sink, depth: 0, budget: extractor.max_expanded_bytes, cancel: Cancel(extractor.cancelled.clone()) }
    }

    pub fn run(&mut self, path: &Path) -> Result<Outcome> {
        // Absolute, so that a name starting with `-` cannot be taken for an option by a program.
        let path = std::path::absolute(path)?;
        let display = path.to_string_lossy().into_owned();
        let result = self.file(&path, &display);
        // Whatever else went wrong was probably a consequence.
        self.cancel.check()?;
        result.map_err(|e| match e.downcast::<Aborted>() {
            Ok(aborted) => aborted.0,
            Err(e) => e,
        })
    }

    /// Extract the file at `path`, reporting it as `display`.
    pub fn file(&mut self, path: &Path, display: &str) -> Result<Outcome> {
        let Some(mut kind) = kind_of(display) else {
            return self.maybe_text(path, display);
        };
        // Extensions that also belong to common text formats: TypeScript, Graphviz, gettext.
        let lower = display.to_lowercase();
        if [".ts", ".dot", ".pot"].iter().any(|e| lower.ends_with(e)) {
            let start = head(path)?;
            if looks_like_text(&start) && !start.starts_with(b"{\\rtf") {
                kind = Kind::Text;
            }
        }
        match kind {
            Kind::Text => self.text_file(path, display)?,
            Kind::Html => self.html(path, display)?,
            Kind::Pdf => self.pdf(path, display)?,
            Kind::Office if crate::sheets::is_spreadsheet(display) => self.spreadsheet(path, display)?,
            Kind::Office => self.office(path, display)?,
            Kind::Djvu => self.djvu(path, display)?,
            Kind::PostScript => self.postscript(path, display)?,
            Kind::Epub => self.epub(path, display)?,
            Kind::Image => {
                let image = crate::pictures::load(path, &self.cancel)?;
                self.image(display, 0, Unit::Byte, String::new(), image)?;
            }
            Kind::Audio => self.audio(path, display)?,
            Kind::Video => self.video(path, display)?,
            Kind::Cad => self.cad(path, display)?,
            Kind::Archive => self.archive(path, display)?,
            Kind::Email => self.eml(path, display)?,
            Kind::Mailbox => self.mbox(path, display)?,
            Kind::Sqlite => self.sqlite(path, display)?,
            Kind::Notebook => self.notebook(path, display)?,
        }
        Ok(Outcome::Extracted)
    }

    fn maybe_text(&mut self, path: &Path, display: &str) -> Result<Outcome> {
        if !looks_like_text(&head(path)?) {
            return Ok(Outcome::Unsupported);
        }
        self.text_file(path, display)?;
        Ok(Outcome::Extracted)
    }

    /// An error that ends everything if the extraction was cancelled.
    pub fn check(&self) -> Result<()> {
        self.cancel.check().map_err(|e| anyhow::Error::new(Aborted(e)))
    }

    pub fn emit(&mut self, item: Item) -> Result<()> {
        self.check()?;
        self.sink.item(item).map_err(|e| anyhow::Error::new(Aborted(e)))
    }

    pub fn warn(&mut self, display: &str, message: impl fmt::Display) {
        self.sink.warn(display, message.to_string());
    }

    pub fn image(
        &mut self,
        display: &str,
        offset: u64,
        unit: Unit,
        plaintext: String,
        image: crate::RgbImage,
    ) -> Result<()> {
        self.emit(Item {
            path: display.into(),
            modality: Modality::Image,
            offset,
            unit,
            plaintext,
            payload: Payload::Image(image),
        })
    }

    /// Send `text` in chunks which all carry the same `offset`.
    pub fn text_at(&mut self, display: &str, modality: Modality, offset: u64, unit: Unit, text: &str) -> Result<()> {
        for chunk in chunk::chunks(text) {
            self.text_chunk(display, modality, offset, unit, chunk.text)?;
        }
        Ok(())
    }

    /// Send `text` in chunks with byte offsets counted from `base`.
    pub fn text(&mut self, display: &str, modality: Modality, base: u64, text: &str) -> Result<()> {
        for chunk in chunk::chunks(text) {
            self.text_chunk(display, modality, base + chunk.offset as u64, Unit::Byte, chunk.text)?;
        }
        Ok(())
    }

    fn text_chunk(&mut self, display: &str, modality: Modality, offset: u64, unit: Unit, text: &str) -> Result<()> {
        self.emit(Item {
            path: display.into(),
            modality,
            offset,
            unit,
            plaintext: text.into(),
            payload: Payload::Text(text.into()),
        })
    }

    /// Do something with a member of a container. Whatever goes wrong with it is only a warning,
    /// unless the whole extraction is being aborted.
    pub fn member(&mut self, display: &str, work: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if self.depth >= MAX_DEPTH {
            self.warn(display, format!("skipped: nested more than {MAX_DEPTH} containers deep"));
            return Ok(());
        }
        self.depth += 1;
        let result = work(self);
        self.depth -= 1;
        self.tolerate(display, result).map(|_| ())
    }

    /// Turn a failure into a warning, unless everything is being aborted. Tells whether it worked.
    pub fn tolerate(&mut self, display: &str, result: Result<()>) -> Result<bool> {
        self.check()?;
        match result {
            Ok(()) => Ok(true),
            Err(e) if e.is::<Aborted>() => Err(e),
            Err(e) => {
                self.warn(display, format!("{e:#}"));
                Ok(false)
            }
        }
    }

    /// Copy a member to a temporary file, extract that, and delete it again.
    pub fn unpacked(&mut self, display: &str, data: &mut dyn Read) -> Result<()> {
        // No need to unpack what could not be used anyway.
        let mut data = Checked { inner: data, cancel: self.cancel.clone() };
        let data = &mut data;
        let mut start = Vec::with_capacity(HEAD);
        data.take(HEAD as u64).read_to_end(&mut start).context("unpacking")?;
        if kind_of(display).is_none() && !looks_like_text(&start) {
            // Still count it, or a bomb of useless files would go unnoticed.
            self.spend(start.len() as u64)?;
            return Ok(());
        }
        let dir = tempfile::Builder::new().prefix("wolfe-").tempdir()?;
        let path = dir.path().join(temp_name(display));
        let mut file = File::create(&path)?;
        file.write_all(&start)?;
        let limit = self.budget.saturating_sub(start.len() as u64);
        let copied = std::io::copy(&mut data.take(limit.saturating_add(1)), &mut file).context("unpacking")?;
        drop(file);
        self.spend(start.len() as u64 + copied)?;
        self.file(&path, display)?;
        Ok(())
    }

    /// Account for unpacked bytes.
    pub fn spend(&mut self, bytes: u64) -> Result<()> {
        if bytes > self.budget {
            self.budget = 0;
            bail!("the archive expands to more than {} bytes; the rest is skipped", self.extractor.max_expanded_bytes);
        }
        self.budget -= bytes;
        Ok(())
    }
}

/// Fails when the extraction is cancelled.
pub struct Checked<R> {
    pub inner: R,
    pub cancel: Cancel,
}

impl<R: Read> Read for Checked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.cancel.is_set() {
            return Err(std::io::Error::other("cancelled"));
        }
        self.inner.read(buf)
    }
}

/// Read a file into memory unless it is too large for that.
pub fn read_whole(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        bail!("files of this kind are only read up to {} MB", limit >> 20);
    }
    Ok(data)
}

/// Enough of a file to recognise it.
const HEAD: usize = 64 * 1024;

pub fn head(path: &Path) -> Result<Vec<u8>> {
    let mut start = Vec::new();
    File::open(path)?.take(HEAD as u64).read_to_end(&mut start)?;
    Ok(start)
}

/// UTF-8 (a character may be cut off at the end) without NULs.
pub fn looks_like_text(start: &[u8]) -> bool {
    if start.contains(&0) {
        return false;
    }
    match std::str::from_utf8(start) {
        Ok(_) => true,
        Err(e) => e.error_len().is_none() && start.len() >= HEAD,
    }
}

/// `container!/member/path`, with `..`, roots and the like taken out.
pub fn member_path(container: &str, name: &str) -> Result<String> {
    let name = name.replace('\\', "/");
    let parts: Vec<_> = Path::new(&name)
        .components()
        .filter_map(|c| match c {
            Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        return Err(anyhow!("{container} has a member without a usable name"));
    }
    Ok(format!("{container}!/{}", parts.join("/")))
}

/// The last part of a virtual path as a file name: short enough, keeping the extension.
fn temp_name(display: &str) -> String {
    let base = display.rsplit(['/', '\\']).next().unwrap_or(display);
    let mut from = base.len().saturating_sub(100);
    while !base.is_char_boundary(from) {
        from += 1;
    }
    let name: String = base[from..].chars().map(|c| if c.is_control() { '_' } else { c }).collect();
    if name.is_empty() || name == "." || name == ".." { "member".into() } else { name }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_made_safe() {
        assert_eq!(member_path("a.zip", "../../etc/passwd").unwrap(), "a.zip!/etc/passwd");
        assert_eq!(member_path("a.zip", "/abs/./x.txt").unwrap(), "a.zip!/abs/x.txt");
        assert_eq!(member_path("a.zip", "dir\\x.txt").unwrap(), "a.zip!/dir/x.txt");
        assert!(member_path("a.zip", "../").is_err());
        assert_eq!(temp_name("a.zip!/x/.."), "member");
        assert!(temp_name(&format!("{}.docx", "é".repeat(300))).ends_with("é.docx"));
    }

    #[test]
    fn text_detection() {
        assert!(looks_like_text("héllo".as_bytes()));
        assert!(!looks_like_text(b"a\0b"));
        assert!(!looks_like_text(&[0xff, 0xfe, 0x41]));
        let mut cut = vec![b'a'; HEAD - 1];
        cut.push(0xc3);
        assert!(looks_like_text(&cut));
    }
}
