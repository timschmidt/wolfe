//! E-books: a zip file of web pages with a reading order.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};
use roxmltree::{Document, ParsingOptions};

use crate::documents::decode;
use crate::walk::Walk;
use crate::{MAX_WHOLE_FILE, Modality, Unit, html, pictures};

/// Smaller pictures are ornaments.
const MIN_PICTURE: u32 = 100;

type Zip = zip::ZipArchive<BufReader<File>>;

struct Picture {
    path: String,
    /// As written in the package file, still percent-encoded.
    file_name: String,
    used: bool,
}

/// Resolve `href` against the directory `base`.
fn resolve(base: &str, href: &str) -> String {
    let href = href.split(['#', '?']).next().unwrap_or(href);
    let href = percent_encoding::percent_decode_str(href).decode_utf8_lossy();
    let mut parts: Vec<&str> = if href.starts_with('/') { vec![] } else { base.split('/').collect() };
    for part in href.split('/') {
        match part {
            "" | "." => {}
            ".." => drop(parts.pop()),
            part => parts.push(part),
        }
    }
    parts.retain(|p| !p.is_empty());
    parts.join("/")
}

fn xml(text: &str) -> Result<Document<'_>> {
    let options = ParsingOptions { allow_dtd: true, ..Default::default() };
    Ok(Document::parse_with_options(text, options)?)
}

impl Walk<'_> {
    fn zipped(&mut self, zip: &mut Zip, name: &str) -> Result<Vec<u8>> {
        let limit = self.budget.min(MAX_WHOLE_FILE);
        let mut data = Vec::new();
        zip.by_name(name)
            .with_context(|| format!("{name} is missing"))?
            .take(limit + 1)
            .read_to_end(&mut data)
            .with_context(|| format!("reading {name}"))?;
        self.spend(data.len() as u64)?;
        if data.len() as u64 > limit {
            bail!("{name} is too large");
        }
        Ok(data)
    }

    pub fn epub(&mut self, path: &Path, display: &str) -> Result<()> {
        let mut zip = Zip::new(BufReader::new(File::open(path)?)).context("not a valid e-book")?;
        let container = decode(&self.zipped(&mut zip, "META-INF/container.xml")?);
        let package_path = xml(&container)?
            .descendants()
            .find(|n| n.tag_name().name() == "rootfile")
            .and_then(|n| n.attribute("full-path").map(String::from))
            .context("the e-book does not name its package file")?;
        let package = decode(&self.zipped(&mut zip, &package_path)?);
        let package = xml(&package).context("reading the package file")?;
        let base = package_path.rsplit_once('/').map_or("", |(dir, _)| dir);

        let mut about = String::new();
        for node in package.descendants() {
            let tag = node.tag_name();
            if tag.namespace() == Some("http://purl.org/dc/elements/1.1/")
                && ["title", "creator", "subject", "description", "publisher", "date"].contains(&tag.name())
            {
                let text = html::to_text(node.text().unwrap_or_default());
                about.push_str(&format!("{}: {text}\n", tag.name()));
            }
        }
        let mut pages = HashMap::new();
        let mut images = Vec::new();
        for item in package.descendants().filter(|n| n.tag_name().name() == "item") {
            let (Some(id), Some(href)) = (item.attribute("id"), item.attribute("href")) else { continue };
            let kind = item.attribute("media-type").unwrap_or_default();
            if kind.starts_with("image/") && kind != "image/svg+xml" {
                let file_name = href.rsplit('/').next().unwrap_or(href).to_string();
                images.push(Picture { path: resolve(base, href), file_name, used: false });
            } else {
                pages.insert(id, resolve(base, href));
            }
        }
        let spine: Vec<_> = package
            .descendants()
            .filter(|n| n.tag_name().name() == "itemref")
            .filter_map(|n| pages.get(n.attribute("idref")?).cloned())
            .collect();
        if spine.is_empty() {
            bail!("the e-book has no chapters");
        }

        self.text_at(display, Modality::Text, 1, Unit::Chapter, &about)?;
        for (i, page) in spine.iter().enumerate() {
            let result = self.chapter(&mut zip, display, page, i as u64 + 1, &mut images);
            self.tolerate(display, result)?;
        }
        // Covers are often only mentioned in the package file.
        for picture in images.iter().filter(|p| !p.used) {
            let result = self.picture(&mut zip, display, &picture.path, 1);
            self.tolerate(display, result)?;
        }
        Ok(())
    }

    fn chapter(
        &mut self,
        zip: &mut Zip,
        display: &str,
        page: &str,
        chapter: u64,
        images: &mut [Picture],
    ) -> Result<()> {
        let data = self.zipped(zip, page)?;
        if data.contains(&0) && !data.starts_with(b"\xff\xfe") && !data.starts_with(b"\xfe\xff") {
            bail!("chapter {chapter} is unreadable, probably because of copy protection");
        }
        let source = decode(&data);
        self.text_at(display, Modality::Text, chapter, Unit::Chapter, &html::to_text(&source))?;
        for picture in images.iter_mut().filter(|p| !p.used && source.contains(&p.file_name)) {
            picture.used = true;
            let result = self.picture(zip, display, &picture.path, chapter);
            self.tolerate(display, result)?;
        }
        Ok(())
    }

    fn picture(&mut self, zip: &mut Zip, display: &str, name: &str, chapter: u64) -> Result<()> {
        let data = self.zipped(zip, name)?;
        let image = pictures::decode(&data).with_context(|| format!("decoding {name}"))?;
        if image.width().min(image.height()) >= MIN_PICTURE {
            self.image(display, chapter, Unit::Chapter, String::new(), image)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn resolves_links() {
        assert_eq!(super::resolve("OEBPS/text", "../img/a%20b.png#x"), "OEBPS/img/a b.png");
        assert_eq!(super::resolve("", "ch1.xhtml"), "ch1.xhtml");
        assert_eq!(super::resolve("a", "/../../b"), "b");
    }
}
