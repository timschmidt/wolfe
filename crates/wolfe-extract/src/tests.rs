//! Whole-file tests. Every fixture is made on the spot; tests that need a program which is not
//! installed say so and pass.

use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, RgbaImage};
use tempfile::TempDir;

use crate::*;

#[derive(Default)]
struct Collected {
    items: Vec<Item>,
    warnings: Vec<(String, String)>,
    /// Refuse items after this many.
    limit: Option<usize>,
}

impl Sink for Collected {
    fn item(&mut self, item: Item) -> Result<()> {
        if self.limit == Some(self.items.len()) {
            return Err(anyhow!("cancelled"));
        }
        self.items.push(item);
        Ok(())
    }
    fn warn(&mut self, path: &str, message: String) {
        self.warnings.push((path.into(), message));
    }
}

impl Collected {
    fn of(&self, modality: Modality) -> Vec<&Item> {
        self.items.iter().filter(|i| i.modality == modality).collect()
    }
    fn text(&self) -> String {
        let texts = self.items.iter().filter(|i| matches!(i.payload, Payload::Text(_)));
        texts.map(|i| i.plaintext.as_str()).collect::<Vec<_>>().join("\n")
    }
    /// Everything found under a virtual path ending in `end`.
    fn at(&self, end: &str) -> Vec<&Item> {
        self.items.iter().filter(|i| i.path.ends_with(end)).collect()
    }
}

fn extract_with(extractor: &Extractor, path: &Path) -> Collected {
    let mut sink = Collected::default();
    let outcome = extractor.extract(path, &mut sink).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
    assert_eq!(outcome, Outcome::Extracted, "{}", path.display());
    sink
}

fn extract(path: &Path) -> Collected {
    extract_with(&Extractor::default(), path)
}

fn failure(path: &Path) -> String {
    let error = Extractor::default().extract(path, &mut Collected::default()).err();
    format!("{:#}", error.unwrap_or_else(|| panic!("{} should fail", path.display())))
}

fn dir() -> TempDir {
    tempfile::Builder::new().prefix("wolfe-test-").tempdir().unwrap()
}

fn write(dir: &TempDir, name: &str, data: impl AsRef<[u8]>) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, data).unwrap();
    path
}

fn have(tool: &str) -> bool {
    let found = proc::find(tool).is_some();
    if !found {
        eprintln!("SKIPPED: {tool} is not installed");
    }
    found
}

/// False if this ffmpeg lacks what it takes.
fn ffmpeg(args: &[&str], out: &Path) -> bool {
    let mut command = Command::new("ffmpeg");
    command.args(["-nostdin", "-v", "error", "-y"]).args(args).arg(out);
    let output = command.stdin(Stdio::null()).output().unwrap();
    if !output.status.success() {
        eprintln!("SKIPPED {}: {}", out.display(), String::from_utf8_lossy(&output.stderr));
    }
    output.status.success()
}

fn png(image: &RgbImage) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    image.write_to(&mut out, ImageFormat::Png).unwrap();
    out.into_inner()
}

fn close(a: Rgb<u8>, b: [u8; 3]) -> bool {
    a.0.iter().zip(b).all(|(a, b)| a.abs_diff(b) < 40)
}

fn picture(item: &Item) -> &RgbImage {
    let Payload::Image(image) = &item.payload else { panic!("not an image") };
    image
}

// ---------------------------------------------------------------- text

#[test]
fn text_in_any_encoding() {
    let dir = dir();
    assert_eq!(extract(&write(&dir, "a.txt", "naïve café")).text(), "naïve café");
    let latin = extract(&write(&dir, "b.csv", b"nom;ville\nRen\xe9;Orl\xe9ans\nAndr\xe9;Besan\xe7on\n"));
    assert!(latin.text().contains("René;Orléans"), "{}", latin.text());
    let mut wide = vec![0xff, 0xfe];
    wide.extend("Grüße".encode_utf16().flat_map(u16::to_le_bytes));
    assert_eq!(extract(&write(&dir, "c.txt", wide)).text(), "Grüße");
    assert_eq!(extract(&write(&dir, "Makefile", "all:\n\techo")).text(), "all:\n\techo");
    assert_eq!(extract(&write(&dir, "-x.ts", "const a: number = 1;")).text(), "const a: number = 1;");
    assert!(extract(&write(&dir, "empty.txt", "")).items.is_empty());
}

#[test]
fn unknown_binary_is_unsupported() {
    let dir = dir();
    let path = write(&dir, "blob.bin", [0u8, 1, 2, 255]);
    assert_eq!(Extractor::default().extract(&path, &mut Collected::default()).unwrap(), Outcome::Unsupported);
    assert!(Extractor::default().extract(&dir.path().join("missing"), &mut Collected::default()).is_err());
}

#[test]
fn big_text_keeps_exact_offsets() {
    let dir = dir();
    let text = (0..220_000).map(|i| format!("ligne numéro {i} öäü\n")).collect::<String>();
    assert!(text.len() > 5 << 20);
    let found = extract(&write(&dir, "big.log", &text));
    let mut covered = 0;
    for item in &found.items {
        let at = item.offset as usize;
        assert_eq!(&text[at..at + item.plaintext.len()], item.plaintext);
        assert!(at <= covered + 1);
        covered = at + item.plaintext.len();
    }
    assert_eq!(covered, text.trim_end().len());
    // A single endless line of wide characters.
    let line = "é".repeat(3 << 20);
    let found = extract(&write(&dir, "line.txt", &line));
    assert!(found.items.iter().all(|i| i.plaintext.chars().all(|c| c == 'é')));
}

// ---------------------------------------------------------------- documents

/// A PDF whose pages have the given content streams.
fn pdf(pages: &[&str]) -> Vec<u8> {
    let kids: Vec<_> = (0..pages.len()).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids.join(" "), pages.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    for (i, content) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 600] /Contents {} 0 R /Resources << /Font << /F1 3 0 R >> >> >>",
            5 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
    }
    let mut out = "%PDF-1.4\n".to_string();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{object}\nendobj\n", i + 1));
    }
    let start = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    offsets.iter().for_each(|o| out.push_str(&format!("{o:010} 00000 n \n")));
    out.push_str(&format!("trailer << /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n", objects.len() + 1));
    out.into_bytes()
}

const PAGE: &str = "BT /F1 12 Tf 50 500 Td (Hello wide world) Tj 0 -14 Td [(Ker) 20 (ned) -400 (gap)] TJ ET\n\
                    1 0 0 rg 50 50 300 200 re f";

#[test]
fn pdf_text_and_pictures() {
    let dir = dir();
    let columns = "BT /F1 10 Tf 50 500 Td (left one) Tj 0 -12 Td (left two) Tj 200 12 Td (right one) Tj 0 -12 Td (right two) Tj ET";
    let found = extract(&write(&dir, "a.pdf", pdf(&[PAGE, columns])));
    assert!(found.warnings.is_empty(), "{:?}", found.warnings);
    let texts = found.of(Modality::Text);
    assert_eq!((texts[0].plaintext.as_str(), texts[0].offset), ("Hello wide world\nKerned gap", 1));
    assert_eq!(texts[1].offset, 2);
    let order: Vec<_> = texts[1].plaintext.split_whitespace().collect();
    assert_eq!(order.join(" "), "left one left two right one right two");
    let images = found.of(Modality::Image);
    assert_eq!(images.len(), 2);
    let page = picture(images[0]);
    assert_eq!(page.height(), 1024);
    assert!(close(*page.get_pixel(page.width() / 2, 800), [255, 0, 0]));
    assert!(close(*page.get_pixel(5, 5), [255, 255, 255]));
    // The letters themselves are drawn.
    assert!((130..180).any(|y| (80..200).any(|x| close(*page.get_pixel(x, y), [0, 0, 0]))));
}

#[test]
fn bad_pdfs_are_explained() {
    let dir = dir();
    assert!(failure(&write(&dir, "junk.pdf", "this is no pdf")).contains("not a valid PDF"));
    let whole = pdf(&[PAGE]);
    // Whatever happens to a damaged file, it must not take the process with it.
    for cut in [100, 300, whole.len() - 60] {
        let path = write(&dir, "cut.pdf", &whole[..cut]);
        let _ = Extractor::default().extract(&path, &mut Collected::default());
    }
    if have("ps2pdf") {
        let open = write(&dir, "open.pdf", &whole);
        let locked = dir.path().join("locked.pdf");
        let status = Command::new("ps2pdf")
            .args(["-sOwnerPassword=a", "-sUserPassword=b"])
            .args([&open, &locked])
            .status()
            .unwrap();
        assert!(status.success());
        assert!(failure(&locked).contains("password"));
    }
}

const FLAT_ODT: &str = r#"<?xml version="1.0"?><office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" office:version="1.2"
 office:mimetype="application/vnd.oasis.opendocument.text"><office:body><office:text>
 <text:p>Quarterly office report</text:p></office:text></office:body></office:document>"#;

#[test]
fn office_documents_in_parallel() {
    if !have("soffice") {
        return;
    }
    let dir = dir();
    let odt = write(&dir, "-report 100%.fodt", FLAT_ODT);
    let html = write(&dir, "page.html", "<title>x</title><p>Hello <b>browser</b></p>");
    let extractor = Extractor::default();
    std::thread::scope(|scope| {
        let first = scope.spawn(|| extract_with(&extractor, &odt));
        let second = scope.spawn(|| extract_with(&extractor, &html));
        let (first, second) = (first.join().unwrap(), second.join().unwrap());
        assert!(first.text().contains("Quarterly office report"), "{}", first.text());
        assert_eq!(first.of(Modality::Image).len(), 1);
        assert!(first.items.iter().all(|i| i.unit == Unit::Page && i.path.ends_with(".fodt")));
        assert!(second.text().contains("Hello browser"), "{}", second.text());
    });
    let broken = write(&dir, "broken.docx", [0u8, 1, 2, 3, 4, 5]);
    assert!(extractor.extract(&broken, &mut Collected::default()).is_err() || cfg!(not(target_os = "linux")));
}

#[test]
fn documents_cannot_phone_home() {
    if !have("soffice") {
        return;
    }
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let dir = dir();
    let html = format!("<html><link rel=stylesheet href='{url}/a.css'><body>Hello <img src='{url}/b.png'></body></html>");
    let page = write(&dir, "page.html", html);
    assert!(extract(&page).text().contains("Hello"));
    // The desktop's file service would open these on LibreOffice's behalf.
    let host = server.local_addr().unwrap();
    let images = ["http", "https", "ftp", "sftp", "dav", "smb"].map(|scheme| {
        format!(
            "<text:p>{scheme}<draw:frame svg:width='2cm' svg:height='2cm'><draw:image xlink:type='simple' \
             xlink:show='embed' xlink:actuate='onLoad' xlink:href='{scheme}://{host}/share/c.png'/></draw:frame></text:p>"
        )
    });
    let spaces = "xmlns:draw='urn:oasis:names:tc:opendocument:xmlns:drawing:1.0' xmlns:xlink='http://www.w3.org/1999/xlink' \
                  xmlns:svg='urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0' xmlns:office=";
    let linked = FLAT_ODT.replacen("xmlns:office=", spaces, 1).replace("</office:text>", &(images.concat() + "</office:text>"));
    let found = extract(&write(&dir, "linked.fodt", linked));
    assert!(found.text().contains("smb"), "{}", found.text());
    assert!(server.accept().is_err(), "the document made LibreOffice contact a server");
}

#[test]
fn postscript_and_djvu() {
    let dir = dir();
    if have("ps2pdf") {
        let ps = "%!PS\n/Helvetica findfont 20 scalefont setfont 72 700 moveto (Printed words) show showpage\n";
        let found = extract(&write(&dir, "a.ps", ps));
        assert!(found.text().contains("Printed words"), "{}", found.text());
    }
    if proc::find("ddjvu").is_none() {
        assert!(failure(&write(&dir, "a.djvu", "AT&TFORM")).contains("`ddjvu` is needed"));
    }
}

#[test]
fn sqlite_database() {
    let dir = dir();
    let path = dir.path().join("odd #name?.sqlite3");
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(
        "CREATE TABLE birds (name TEXT, wingspan REAL, photo BLOB);
         INSERT INTO birds VALUES ('Heron', 1.8, x'0102'), ('Wren', 0.15, NULL);
         CREATE TABLE \"we\"\"ird\" (x INTEGER);",
    )
    .unwrap();
    drop(db);
    let text = extract(&path).text();
    for part in ["with 2 tables", "CREATE TABLE birds", "name: Heron; wingspan: 1.8; photo: <2 bytes>", "we\"ird"] {
        assert!(text.contains(part), "{part} not in {text}");
    }
    assert!(failure(&write(&dir, "bad.db3", "not a database, just some words")).contains("database"));
}

#[test]
fn notebook() {
    let dir = dir();
    let source = r##"{"cells": [
        {"cell_type": "markdown", "source": ["# Title\n", "Words"]},
        {"cell_type": "code", "source": "print(1)", "outputs": [
            {"output_type": "stream", "text": ["1\n"]},
            {"output_type": "execute_result", "data": {"text/html": "<b>bold</b>"}},
            {"output_type": "error", "ename": "ValueError", "evalue": "oops"}]}]}"##;
    let text = extract(&write(&dir, "a.ipynb", source)).text();
    for part in ["# Title\nWords", "[code cell 2]\nprint(1)", "[output of cell 2]\n1", "bold", "ValueError: oops"] {
        assert!(text.contains(part), "{part} not in {text}");
    }
}

fn zip_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in files {
        zip.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(data).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

#[test]
fn e_book() {
    let dir = dir();
    let big = png(&RgbImage::from_pixel(200, 150, Rgb([0, 0, 255])));
    let small = png(&RgbImage::from_pixel(10, 10, Rgb([0, 0, 255])));
    let container = r#"<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="O/p.opf"/></rootfiles></container>"#;
    let package = r#"<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>The Book</dc:title></metadata>
        <manifest><item id="b" href="t/two.xhtml" media-type="application/xhtml+xml"/><item id="a" href="t/one%20a.xhtml" media-type="application/xhtml+xml"/>
        <item id="i" href="img/pic.png" media-type="image/png"/><item id="s" href="img/dot.png" media-type="image/png"/></manifest>
        <spine><itemref idref="a"/><itemref idref="b"/></spine></package>"#;
    let book = zip_of(&[
        ("META-INF/container.xml", container.as_bytes()),
        ("O/p.opf", package.as_bytes()),
        ("O/t/one a.xhtml", b"<html><body><p>First chapter</p></body></html>"),
        ("O/t/two.xhtml", b"<html><body><p>Second</p><img src='../img/pic.png'/></body></html>"),
        ("O/img/pic.png", &big),
        ("O/img/dot.png", &small),
    ]);
    let found = extract(&write(&dir, "a.epub", book));
    assert!(found.warnings.is_empty(), "{:?}", found.warnings);
    let texts: Vec<_> = found.of(Modality::Text).iter().map(|i| (i.offset, i.plaintext.clone())).collect();
    assert_eq!(texts, [(1, "title: The Book".into()), (1, "First chapter".into()), (2, "Second".into())]);
    let images = found.of(Modality::Image);
    assert_eq!((images.len(), images[0].offset, images[0].unit), (1, 2, Unit::Chapter));
}

// ---------------------------------------------------------------- pictures

#[test]
fn pictures_in_native_formats() {
    let dir = dir();
    let red = RgbImage::from_pixel(64, 32, Rgb([220, 20, 20]));
    for ext in ["png", "bmp", "gif", "tiff", "tif", "webp", "jpg", "jpeg"] {
        let path = dir.path().join(format!("a.{ext}"));
        red.save(&path).unwrap();
        let found = extract(&path);
        let image = picture(&found.items[0]);
        assert_eq!((found.items.len(), image.dimensions()), (1, (64, 32)), "{ext}");
        assert!(close(*image.get_pixel(10, 10), [220, 20, 20]), "{ext}");
    }
    let clear = RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 0]));
    let path = dir.path().join("clear.png");
    clear.save(&path).unwrap();
    assert_eq!(load_image(&path).unwrap().get_pixel(0, 0).0, [255; 3]);
    assert!(Extractor::default().extract(&write(&dir, "bad.png", "nope"), &mut Collected::default()).is_err());
}

#[test]
fn pictures_are_turned_upright() {
    let dir = dir();
    let mut jpeg = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::new(64, 32)).write_to(&mut jpeg, ImageFormat::Jpeg).unwrap();
    // An EXIF block saying: rotate by 90 degrees.
    let mut exif = b"\xff\xe1\x00\x22Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0".to_vec();
    assert_eq!(exif.len(), 2 + 0x22);
    let jpeg = jpeg.into_inner();
    let mut turned = jpeg[..2].to_vec();
    turned.append(&mut exif);
    turned.extend_from_slice(&jpeg[2..]);
    let found = extract(&write(&dir, "a.jpg", turned));
    assert_eq!(picture(&found.items[0]).dimensions(), (32, 64));
}

#[test]
fn pictures_through_ffmpeg() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    // Header, three empty sections, raw planes.
    let mut psd = b"8BPS\0\x01\0\0\0\0\0\0\0\x03\0\0\0\x20\0\0\0\x40\0\x08\0\x03".to_vec();
    psd.extend([0; 14]);
    for value in [10u8, 200, 30] {
        psd.extend([value; 64 * 32]);
    }
    let found = extract(&write(&dir, "a.psd", psd));
    assert!(close(*picture(&found.items[0]).get_pixel(5, 5), [10, 200, 30]));
    let avif = dir.path().join("a.avif");
    if ffmpeg(&["-f", "lavfi", "-i", "color=red:s=64x64", "-frames:v", "1"], &avif) {
        let found = extract(&avif);
        assert!(close(*picture(&found.items[0]).get_pixel(5, 5), [255, 0, 0]));
    }
}

/// Four tiles, as phones store photos: red, green, blue and white.
#[test]
fn tiled_heic() {
    let dir = dir();
    let path = write(&dir, "a.heic", include_bytes!("../testdata/tiled.heic"));
    if !have("heif-dec") && !have("heif-convert") {
        // ffmpeg may be there, but would show the red tile only.
        return assert!(failure(&path).contains("`heif-dec` or `heif-convert`"));
    }
    let found = extract(&path);
    let picture = picture(&found.items[0]);
    assert_eq!(picture.dimensions(), (256, 256));
    for (x, y, color) in [(64, 64, [255, 0, 0]), (192, 64, [0, 255, 0]), (64, 192, [0, 0, 255]), (192, 192, [255; 3])] {
        assert!(close(*picture.get_pixel(x, y), color), "{x} {y}: {:?}", picture.get_pixel(x, y));
    }
}

// ---------------------------------------------------------------- sound and video

struct Parrot;

impl Listener for Parrot {
    fn listen(&self, samples: &[f32]) -> Result<Heard> {
        assert!(samples.len() <= (MAX_SEGMENT_SECONDS * SAMPLE_RATE) as usize);
        let loud = samples.iter().any(|x| x.abs() > 0.05);
        Ok(Heard { events: vec!["Beep".into()], transcript: if loud { "polly wants a cracker".into() } else { String::new() } })
    }
}

struct Deaf;

impl Listener for Deaf {
    fn listen(&self, _: &[f32]) -> Result<Heard> {
        Err(anyhow!("no model"))
    }
}

fn listening(listener: impl Listener + 'static) -> Extractor {
    Extractor { listener: Some(Arc::new(listener)), ..Default::default() }
}

#[test]
fn long_recording() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    let path = dir.path().join("a.wav");
    assert!(ffmpeg(&["-f", "lavfi", "-i", "sine=440:r=44100:d=70", "-ac", "2"], &path));
    let found = extract_with(&listening(Parrot), &path);
    let audio = found.of(Modality::Audio);
    assert_eq!(audio.len(), 3);
    let length = |i: &Item| if let Payload::Audio(s) = &i.payload { s.len() } else { 0 };
    let total: usize = audio.iter().map(|i| length(i)).sum();
    assert!(total.abs_diff(70 * 16000) < 200, "{total}");
    assert!(audio[0].offset == 0 && (25..=30).contains(&audio[1].offset));
    assert_eq!(audio[0].plaintext, "[Beep] polly wants a cracker");
    let text = found.of(Modality::AudioText);
    assert_eq!(text[0].plaintext, ["polly wants a cracker"; 3].join(" "));
    assert!(text[1].plaintext.starts_with("Sounds in a.wav: Beep (0:00, 0:"), "{}", text[1].plaintext);

    let deaf = extract_with(&listening(Deaf), &path);
    assert_eq!((deaf.items.len(), deaf.warnings.len()), (3, 2));
    assert_eq!(load_audio_start(&path).unwrap().len(), 30 * 16000);
}

#[test]
fn sound_formats() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    for ext in ["wav", "mp3", "flac", "ogg", "opus", "m4a", "aac", "aiff", "aif", "au", "oga", "wma", "webm"] {
        let path = dir.path().join(format!("a.{ext}"));
        if ffmpeg(&["-f", "lavfi", "-i", "sine=440:d=2:r=48000"], &path) {
            let found = extract(&path);
            assert_eq!((found.items.len(), found.items[0].modality), (1, Modality::Audio), "{ext}");
            let Payload::Audio(samples) = &found.items[0].payload else { panic!() };
            assert!(samples.len().abs_diff(32000) < 3200, "{ext}: {}", samples.len());
        }
    }
    assert!(failure(&write(&dir, "bad.mp3", [0u8; 100])).contains("ffmpeg"));
}

const SUBTITLES: &str = "1\n00:00:01,000 --> 00:00:02,000\n<i>Hello from</i>\n\n2\n00:00:02,500 --> 00:00:03,000\nthe subtitles\n";

#[test]
fn film_with_everything() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    let srt = write(&dir, "s.srt", SUBTITLES);
    let video = "testsrc=s=1920x1080:r=10:d=5";
    let base = ["-f", "lavfi", "-i", video, "-f", "lavfi", "-i", "sine=440:d=5", "-i", srt.to_str().unwrap()];
    // Keyframes every half second.
    let film = dir.path().join("a.mkv");
    let args = [&base[..], &["-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg4", "-g", "5", "-c:s", "srt"]].concat();
    assert!(ffmpeg(&args, &film));
    let found = extract_with(&listening(Parrot), &film);
    assert!(found.warnings.is_empty(), "{:?}", found.warnings);
    let subtitles = found.of(Modality::VideoText);
    assert_eq!((subtitles.len(), subtitles[0].offset), (1, 1));
    assert_eq!(subtitles[0].plaintext, "Hello from the subtitles");
    assert_eq!(found.of(Modality::Audio).len(), 1);
    let frames = found.of(Modality::Image);
    assert_eq!(frames.iter().map(|f| f.offset).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
    assert_eq!(picture(frames[0]).dimensions(), (1280, 720));
}

#[test]
fn video_formats() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    for ext in ["3gp", "avi", "m2ts", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "ts", "webm"] {
        let path = dir.path().join(format!("a.{ext}"));
        if ffmpeg(&["-f", "lavfi", "-i", "testsrc=s=176x144:r=25:d=2"], &path) {
            let found = extract(&path);
            let frames = found.of(Modality::Image);
            assert!(!frames.is_empty() && frames[0].offset == 0, "{ext}: {:?}", found.warnings);
        }
    }
}

// ---------------------------------------------------------------- CAD

#[test]
fn model() {
    if !have("f3d") {
        return;
    }
    let dir = dir();
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    let found = extract(&write(&dir, "-t.obj", obj));
    let facts = found.of(Modality::CadText);
    assert!(facts[0].plaintext.contains("format obj") && facts[0].plaintext.contains("bounding box"), "{}", found.text());
    let views = found.of(Modality::Image);
    assert_eq!(views.len(), 7);
    for view in views {
        let image = picture(view);
        assert_eq!(image.dimensions(), (1024, 1024));
        assert!(image.pixels().any(|p| p.0 != [255; 3]), "{} is blank", view.plaintext);
    }
}

// ---------------------------------------------------------------- archives

fn tar_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar = tar::Builder::new(Vec::new());
    for (name, data) in files {
        let mut header = tar::Header::new_ustar();
        header.as_old_mut().name[..name.len()].copy_from_slice(name.as_bytes());
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        tar.append(&header, *data).unwrap();
    }
    tar.into_inner().unwrap()
}

/// Stored, in the RAR 4 format.
fn rar_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let crc = |data: &[u8]| {
        let mut crc = flate2::Crc::new();
        crc.update(data);
        crc.sum()
    };
    let block = |body: Vec<u8>| [&(crc(&body) as u16).to_le_bytes()[..], &body].concat();
    let mut out = b"Rar!\x1a\x07\x00".to_vec();
    out.extend(block([&[0x73, 0, 0, 13, 0][..], &[0; 6]].concat()));
    for (name, data) in files {
        let size = (data.len() as u32).to_le_bytes();
        let mut body = vec![0x74, 0, 0x80];
        body.extend((32 + name.len() as u16).to_le_bytes());
        body.extend([size, size].concat());
        body.push(3);
        body.extend(crc(data).to_le_bytes());
        body.extend(0x5000_0000u32.to_le_bytes());
        body.extend([20, 0x30]);
        body.extend((name.len() as u16).to_le_bytes());
        body.extend(0o100644u32.to_le_bytes());
        body.extend(name.as_bytes());
        out.extend(block(body));
        out.extend_from_slice(data);
    }
    out.extend(block(vec![0x7b, 0, 0x40, 7, 0]));
    out
}

const MEMBERS: &[(&str, &[u8])] =
    &[("docs/a.txt", b"apple pie"), ("b.json", b"{\"banana\": 1}"), ("blob", b"\0\x01"), ("bad.pdf", b"x")];

fn check_members(path: &Path) {
    let found = extract(path);
    let name = path.display().to_string();
    let apple = found.at("!/docs/a.txt");
    assert_eq!((apple.len(), apple[0].plaintext.as_str()), (1, "apple pie"), "{name}");
    assert_eq!(apple[0].path, format!("{name}!/docs/a.txt"));
    assert_eq!(found.at("!/b.json").len(), 1, "{name}");
    let summary = found.of(Modality::ArchiveText);
    assert!(summary[0].plaintext.contains("with 4 files") && summary[0].plaintext.contains("docs/a.txt"), "{name}");
    assert_eq!(found.warnings.len(), 1, "{name}: {:?}", found.warnings);
    assert!(found.warnings[0].0.ends_with("!/bad.pdf"));
}

#[test]
fn every_kind_of_archive() {
    let dir = dir();
    let tar = tar_of(MEMBERS);
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(&tar).unwrap();
    let gz = gz.finish().unwrap();
    let mut bz = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::fast());
    bz.write_all(&tar).unwrap();
    let bz = bz.finish().unwrap();
    let mut xz = lzma_rust2::XzWriter::new(Vec::new(), lzma_rust2::XzOptions::with_preset(1)).unwrap();
    xz.write_all(&tar).unwrap();
    let xz = xz.finish().unwrap();
    let mut seven = sevenz_rust2::ArchiveWriter::new(Cursor::new(Vec::new())).unwrap();
    for (name, data) in MEMBERS {
        seven.push_archive_entry(sevenz_rust2::ArchiveEntry::new_file(name), Some(*data)).unwrap();
    }
    let seven = seven.finish().unwrap().into_inner();
    let zip = zip_of(MEMBERS);
    for (name, data) in [
        ("a.zip", &zip),
        ("a.cbz", &zip),
        ("a.tar", &tar),
        ("a.tar.gz", &gz),
        ("a.tgz", &gz),
        ("a.tar.bz2", &bz),
        ("a.tbz2", &bz),
        ("a.tar.xz", &xz),
        ("a.txz", &xz),
        ("a.7z", &seven),
        // Mislabelled, as comics often are.
        ("zip.cbr", &zip),
    ] {
        check_members(&write(&dir, name, data));
    }
    if proc::find("unrar").is_some() || have("7z") {
        check_members(&write(&dir, "a.cbr", rar_of(MEMBERS)));
        check_members(&write(&dir, "rar.cbz", rar_of(MEMBERS)));
    }
}

/// LZMA, solid, and with an encrypted header, as made by the original program.
#[test]
fn seven_zip_of_the_original_program() {
    if !have("7z") {
        return;
    }
    let dir = dir();
    std::fs::create_dir(dir.path().join("docs")).unwrap();
    for (name, data) in MEMBERS {
        write(&dir, name, data);
    }
    let make = |name: &str, args: &[&str]| {
        let mut command = Command::new("7z");
        command.current_dir(dir.path()).arg("a").args(args).arg(name).args(MEMBERS.iter().map(|m| m.0));
        assert!(command.stdout(Stdio::null()).status().unwrap().success());
        dir.path().join(name)
    };
    check_members(&make("solid.7z", &["-ms=on"]));
    check_members(&make("bzip.7z", &["-m0=bzip2"]));
    let error = failure(&make("locked.7z", &["-psecret", "-mhe=on"]));
    assert!(error.contains("7z file"), "{error}");
    let locked = make("locked.zip", &["-psecret"]);
    let found = extract(&locked);
    assert!(found.warnings[0].1.contains("4 members need a password"), "{:?}", found.warnings);
}

#[test]
fn hostile_names_stay_inside() {
    let dir = dir();
    let tar = tar_of(&[("../../evil.txt", b"one"), ("/etc/passwd.txt", b"two")]);
    let found = extract(&write(&dir, "a.tar", tar));
    assert_eq!(found.at("a.tar!/evil.txt").len(), 1);
    assert_eq!(found.at("a.tar!/etc/passwd.txt").len(), 1);
}

#[test]
fn nesting_is_limited() {
    let dir = dir();
    let mut data = zip_of(&[("deep.txt", b"treasure")]);
    for level in 0..3 {
        data = zip_of(&[(&format!("{level}.zip"), &data)]);
    }
    let found = extract(&write(&dir, "ok.zip", &data));
    assert_eq!(found.at("ok.zip!/2.zip!/1.zip!/0.zip!/deep.txt").len(), 1);
    let found = extract(&write(&dir, "deep.zip", zip_of(&[("3.zip", &data)])));
    assert!(found.at("deep.txt").is_empty());
    assert!(found.warnings[0].1.contains("containers deep"), "{:?}", found.warnings);
}

#[test]
fn bombs_are_defused() {
    let dir = dir();
    let zeros = vec![b'0'; 3 << 20];
    let inner = zip_of(&[("1.txt", &zeros), ("2.txt", &zeros)]);
    let tar = tar_of(&[("1.txt", &zeros), ("2.txt", &zeros)]);
    let extractor = Extractor { max_expanded_bytes: 4 << 20, ..Default::default() };
    for (name, data) in [("a.zip", zip_of(&[("in.zip", &inner), ("late.txt", b"late")])), ("a.tar", tar)] {
        let found = extract_with(&extractor, &write(&dir, name, data));
        assert!(!found.at("1.txt").is_empty(), "{name}");
        assert!(found.at("2.txt").is_empty() && found.at("late.txt").is_empty(), "{name}");
        assert!(found.warnings.iter().any(|w| w.1.contains("expands to more")), "{name}: {:?}", found.warnings);
    }
}

#[test]
fn cancelling_stops_everything() {
    let dir = dir();
    let inner = zip_of(&[("1.txt", b"one"), ("2.txt", b"two")]);
    let path = write(&dir, "a.zip", zip_of(&[("in.zip", &inner), ("3.txt", b"three")]));
    let mut sink = Collected { limit: Some(1), ..Default::default() };
    let error = Extractor::default().extract(&path, &mut sink).unwrap_err();
    assert_eq!(error.to_string(), "cancelled");
    assert_eq!((sink.items.len(), sink.warnings.len()), (1, 0));
}

// ---------------------------------------------------------------- mail

const MESSAGE: &str = "From: Ada <ada@example.com>\r\nTo: bob@example.com\r\nSubject: =?utf-8?q?Caf=C3=A9?=\r\n\
Date: Sat, 20 Nov 2021 14:22:01 +0000\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=XX\r\n\r\n\
--XX\r\nContent-Type: text/html; charset=utf-8\r\n\r\n<p>See the <b>attachment</b></p>\r\n\
--XX\r\nContent-Type: text/plain; name=\"notes.txt\"\r\nContent-Disposition: attachment; filename=\"notes.txt\"\r\n\
Content-Transfer-Encoding: base64\r\n\r\nc2VjcmV0IHBsYW5z\r\n\
--XX\r\nContent-Type: message/rfc822\r\n\r\nSubject: Inner\r\nFrom: eve@example.com\r\n\r\nForwarded words\r\n--XX--\r\n";

#[test]
fn mail_with_attachments() {
    let dir = dir();
    let found = extract(&write(&dir, "a.eml", MESSAGE));
    let main = found.at("a.eml");
    let text = &main[0].plaintext;
    assert!(text.contains("Subject: Café\nFrom: Ada <ada@example.com>\nTo: bob@example.com"), "{text}");
    assert!(text.contains("See the attachment"), "{text}");
    assert_eq!(found.at("a.eml!/notes.txt")[0].plaintext, "secret plans");
    let inner = found.items.iter().find(|i| i.plaintext.contains("Forwarded words")).unwrap();
    assert!(inner.path.contains("a.eml!/") && inner.plaintext.contains("Subject: Inner"), "{}", inner.path);

    let second = "From: x@example.com\r\nSubject: Second\r\n\r\nbye\r\n";
    let mbox = format!("From a Sat Jan  3 01:05:34 1996\r\n{MESSAGE}\r\nFrom b Sat Jan  3 01:05:34 1996\r\n{second}\r\n");
    let found = extract(&write(&dir, "a.mbox", mbox));
    assert_eq!(found.at("a.mbox!/message-1/notes.txt").len(), 1);
    let last = found.items.last().unwrap();
    assert!(last.plaintext.contains("Second") && last.offset == 2 && last.unit == Unit::Message);
}

/// As Apple Mail does it: text, picture, text.
#[test]
fn mail_with_pictures_between_the_text() {
    let dir = dir();
    let picture = png(&RgbImage::from_pixel(20, 20, Rgb([1, 2, 3])));
    // Quoted-printable, to do without a base64 encoder.
    let coded: String = picture.chunks(20).map(|c| c.iter().map(|b| format!("={b:02X}")).collect::<String>() + "=\r\n").collect();
    let part = |kind: &str, body: &str| format!("--XX\r\nContent-Type: {kind}\r\n{body}\r\n");
    let image = format!("Content-Disposition: inline; filename=a.png\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\n{coded}");
    let head = "Subject: x\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=XX\r\n\r\n";
    let mail = [head, &part("text/plain", "\r\nbefore"), &part("image/png", &image), &part("text/plain", "\r\nafter"), "--XX--\r\n"];
    let found = extract(&write(&dir, "a.eml", mail.concat()));
    assert_eq!(found.of(Modality::Image).len(), 1, "{:?}", found.warnings);
    assert!(found.items.iter().any(|i| i.path.ends_with("a.eml!/a.png")));
    assert!(found.text().contains("before") && found.text().contains("after"));

    // A useless plain version.
    let head = head.replace("mixed", "alternative");
    let html = format!("\r\n<p>{}</p>", "The real message. ".repeat(30));
    let mail = [&head, &part("text/plain", "\r\nUse another program."), &part("text/html", &html), "--XX--\r\n"];
    let found = extract(&write(&dir, "b.eml", mail.concat()));
    assert!(found.text().contains("The real message.") && !found.text().contains("Use another"), "{}", found.text());
}

// ---------------------------------------------------------------- limits

#[test]
fn cancelling_from_outside() {
    let dir = dir();
    let flag = Arc::new(AtomicBool::new(true));
    let extractor = Extractor { cancelled: Some(flag.clone()), ..Default::default() };
    let error = extractor.extract(&write(&dir, "a.txt", "text"), &mut Collected::default()).unwrap_err();
    assert_eq!(error.to_string(), "cancelled");

    let stop_in = |millis| {
        flag.store(false, Ordering::Relaxed);
        let flag = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(millis));
            flag.store(true, Ordering::Relaxed);
        });
        Instant::now()
    };
    let bomb = write(&dir, "bomb.pdf", form_bomb());
    let started = stop_in(200);
    assert_eq!(extractor.extract(&bomb, &mut Collected::default()).unwrap_err().to_string(), "cancelled");
    assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
    if have("soffice") {
        let odt = write(&dir, "a.fodt", FLAT_ODT);
        let started = stop_in(100);
        let mut sink = Collected::default();
        assert_eq!(extractor.extract(&odt, &mut sink).unwrap_err().to_string(), "cancelled");
        assert!(started.elapsed() < Duration::from_secs(3) && sink.warnings.is_empty());
    }
}

/// Ten forms, each of which draws the next one ten times.
fn form_bomb() -> Vec<u8> {
    let mut out = "%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
        2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
        3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
        /Resources << /XObject << /X 5 0 R >> >> >>\nendobj\n\
        4 0 obj\n<< /Length 5 >>\nstream\n/X Do\nendstream\nendobj\n"
        .to_string();
    for level in 5..15 {
        let content = if level == 14 { "0 0 9 9 re f".to_string() } else { "/X Do ".repeat(10) };
        out.push_str(&format!(
            "{level} 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Length {} \
             /Resources << /XObject << /X {} 0 R >> >> >>\nstream\n{content}\nendstream\nendobj\n",
            content.len(),
            level + 1
        ));
    }
    out.push_str("trailer << /Size 15 /Root 1 0 R >>\n%%EOF\n");
    out.into_bytes()
}

#[test]
fn endless_pages_are_abandoned() {
    let dir = dir();
    let bomb = write(&dir, "bomb.pdf", form_bomb());
    let started = Instant::now();
    let error = pdf::pages(&bomb, &proc::Cancel::default(), Duration::from_millis(500), |_| Ok(())).unwrap_err();
    assert!(error.to_string().contains("took longer"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(3));
}

#[test]
fn problems_in_pdfs_are_reported_once() {
    let dir = dir();
    let page = "q 100 0 0 100 0 0 cm BI /W 9 /H 9 /BPC 8 /CS /RGB /F /DCT ID nonsense EI Q";
    let found = extract(&write(&dir, "a.pdf", pdf(&[page, page, PAGE])));
    assert_eq!(found.warnings.len(), 1, "{:?}", found.warnings);
    assert!(found.warnings[0].1.contains("page 1: a picture could not be decoded"));
    assert_eq!(found.of(Modality::Image).len(), 3);
}

#[test]
fn huge_files_and_pictures_are_refused() {
    let dir = dir();
    let path = dir.path().join("a.pdf");
    std::fs::File::create(&path).unwrap().set_len(MAX_WHOLE_FILE + 1).unwrap();
    assert!(failure(&path).contains("only read up to 512 MB"));
    // 60000 x 60000 pixels in 54 bytes.
    let mut bmp = b"BM\0\0\0\0\0\0\0\0\x36\0\0\0\x28\0\0\0".to_vec();
    bmp.extend([60000u32.to_le_bytes(), 60000u32.to_le_bytes()].concat());
    bmp.extend([1, 0, 24, 0]);
    bmp.resize(54, 0);
    let error = failure(&write(&dir, "a.bmp", bmp));
    assert!(error.contains("too large"), "{error}");
}

#[test]
fn greedy_archives_are_refused() {
    let dir = dir();
    // A name of two megabytes.
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::GNULongName);
    header.set_size(2 << 20);
    header.set_cksum();
    let mut data = tar_of(&[("a.txt", b"first")]);
    data.truncate(1024);
    data.extend(header.as_bytes());
    data.resize(data.len() + (2 << 20), b'x');
    let found = extract(&write(&dir, "a.tar", data));
    assert_eq!(found.at("a.tar!/a.txt").len(), 1);
    assert!(found.warnings[0].1.contains("damaged"), "{:?}", found.warnings);

    let mut xz = lzma_rust2::XzWriter::new(Vec::new(), lzma_rust2::XzOptions::with_preset(1)).unwrap();
    xz.write_all(&tar_of(&[("a.txt", b"text")])).unwrap();
    let mut xz = xz.finish().unwrap();
    // Block header: size, flags, filter and its one property, the dictionary size: ask for 4 GB.
    assert_eq!(xz[12..16], [2, 0, 0x21, 1]);
    xz[16] = 40;
    let mut crc = flate2::Crc::new();
    crc.update(&xz[12..20]);
    xz[20..24].copy_from_slice(&crc.sum().to_le_bytes());
    let error = failure(&write(&dir, "a.tar.xz", xz));
    assert!(error.contains("memory") || error.contains("tar"), "{error}");
}

#[test]
fn sparse_tar_members() {
    if !have("tar") {
        return;
    }
    let dir = dir();
    let path = write(&dir, "a.txt", "start");
    let mut file = std::fs::File::options().write(true).open(&path).unwrap();
    std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(1 << 20)).unwrap();
    file.write_all(b"the end").unwrap();
    let tar = dir.path().join("a.tar");
    let made = Command::new("tar").arg("--format=gnu").arg("-C").arg(dir.path()).arg("-Scf").arg(&tar).arg("a.txt").status();
    if !made.is_ok_and(|s| s.success()) {
        return;
    }
    assert!(tar.metadata().unwrap().len() < 1 << 20, "the file is not sparse on this system");
    let found = extract(&tar);
    assert!(found.at("a.txt").iter().any(|i| i.plaintext.contains("the end")), "{:?}", found.warnings);
}

#[test]
fn a_late_accent_is_not_lost() {
    let dir = dir();
    let mut text = b"plain words\n".repeat(20_000);
    text.extend(b"caf\xe9 cr\xe8me\n");
    let found = extract(&write(&dir, "a.txt", &text));
    let last = &found.items.last().unwrap().plaintext;
    assert!(last.ends_with("café crème"), "{last}");
    // Damage in real UTF-8 does not change how the rest is read.
    let found = extract(&write(&dir, "b.txt", b"na\xc3\xafve \xff caf\xc3\xa9"));
    assert_eq!(found.text(), "naïve \u{fffd} café");
}

#[test]
fn databases_are_left_alone() {
    let dir = dir();
    let path = dir.path().join("a.db3");
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(
        "PRAGMA journal_mode = WAL; CREATE TABLE t (name TEXT, data BLOB, note TEXT);
         INSERT INTO t VALUES ('old', zeroblob(20000000), 'n');",
    )
    .unwrap();
    let files = || {
        let mut names: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        names.sort();
        names
    };
    // Still open: the newest rows are only in the log.
    let before = files();
    assert_eq!(before.len(), 3);
    let text = extract(&path).text();
    assert!(text.contains("name: old; data: <20000000 bytes>; note: n"), "{text}");
    assert_eq!(files(), before);
    drop(db);
    assert_eq!(files().len(), 1);
    assert!(extract(&path).text().contains("name: old"));
    assert_eq!(files().len(), 1, "{:?}", files());
}

// ---------------------------------------------------------------- spreadsheets and other scripts

fn convert(path: &Path, to: &str) -> PathBuf {
    let profile = tempfile::tempdir().unwrap();
    let status = Command::new("soffice")
        .arg(format!("-env:UserInstallation=file://{}", profile.path().display()))
        .args(["--headless", "--convert-to", to, "--outdir"])
        .args([path.parent().unwrap(), path])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(status.success());
    path.with_extension(to)
}

const FLAT_ODS: &str = r#"<?xml version="1.0"?><office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
 xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
 xmlns:number="urn:oasis:names:tc:opendocument:xmlns:datastyle:1.0" office:version="1.2"
 office:mimetype="application/vnd.oasis.opendocument.spreadsheet"><office:automatic-styles>
 <number:date-style style:name="iso"><number:year number:style="long"/><number:text>-</number:text><number:month/></number:date-style>
 <style:style style:name="day" style:family="table-cell" style:data-style-name="iso"/>
 <style:style style:name="off" style:family="table"><style:table-properties table:display="false"/></style:style>
 </office:automatic-styles><office:body><office:spreadsheet>
 <table:table table:name="Birds"><table:table-row><table:table-cell office:value-type="string"><text:p>LONG</text:p></table:table-cell>
 <table:table-cell office:value-type="float" office:value="3.14159265358979"><text:p>3.14</text:p></table:table-cell>
 <table:table-cell table:number-columns-repeated="16000"/><table:table-cell office:value-type="string"><text:p>far &amp; away</text:p></table:table-cell></table:table-row>
 <table:table-row table:number-rows-repeated="1000000"><table:table-cell table:number-columns-repeated="16384"/></table:table-row>
 <table:table-row><table:table-cell table:style-name="day" office:value-type="date" office:date-value="2024-02-29"><text:p>29/02/24</text:p></table:table-cell></table:table-row></table:table>
 <table:table table:name="Secret" table:style-name="off"><table:table-row><table:table-cell office:value-type="string"><text:p>hidden treasure</text:p></table:table-cell></table:table-row></table:table>
 </office:spreadsheet></office:body></office:document>"#;

#[test]
fn spreadsheet_cells() {
    if !have("soffice") {
        return;
    }
    let dir = dir();
    let long = format!("start {}finish", "of a very long cell ".repeat(20));
    // Few enough pages to be drawn quickly.
    let small = FLAT_ODS.replace("16000", "20").replace("1000000", "20").replace("16384", "20");
    let small = write(&dir, "small.fods", small.replace("LONG", &long));
    let paths = [small.clone(), convert(&small, "xlsx"), convert(&small, "xls"), convert(&small, "ods")];
    std::thread::scope(|scope| {
        for path in &paths {
            let long = &long;
            scope.spawn(move || {
                let found = extract(path);
                let text = found.text();
                let name = path.display();
                assert!(found.warnings.is_empty(), "{name}: {:?}", found.warnings);
                for part in ["Sheet Birds\n", "3.14159265358979", "far & away\n2024-02-29", "Sheet Secret (hidden)\nhidden treasure", long] {
                    assert!(text.contains(part), "{name}: no {part:?} in {text}");
                }
                assert!(!found.of(Modality::Image).is_empty(), "{name}");
            });
        }
    });
}

#[test]
fn empty_cells_cost_nothing() {
    let dir = dir();
    let path = write(&dir, "a.fods", FLAT_ODS);
    let mut found = Collected::default();
    let extractor = Extractor::default();
    assert!(walk::Walk::new(&extractor, &mut found).cells(&path, "a.fods").unwrap());
    assert!(found.text().contains("far & away\n2024-02-29"), "{}", found.text());
}

#[test]
fn right_to_left_documents() {
    if !have("soffice") {
        return;
    }
    let dir = dir();
    for (name, words) in [
        ("hebrew", "שלום לכל העולם בשעה 12:30 בערב"),
        ("arabic", "مرحبا بالعالم الجميل"),
        ("brackets", "שלום (לכל) העולם"),
        ("mixed", "The word שלום means peace"),
    ] {
        let found = extract(&write(&dir, &format!("{name}.fodt"), FLAT_ODT.replace("Quarterly office report", words)));
        assert_eq!(found.text(), words, "{name}");
    }
}

// ---------------------------------------------------------------- more about sound and video

#[test]
fn sound_that_starts_late() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    let film = dir.path().join("a.mkv");
    let args = ["-f", "lavfi", "-i", "testsrc=s=64x64:r=5:d=2", "-itsoffset", "1000000", "-f", "lavfi", "-i", "sine=d=2"];
    if !ffmpeg(&[&args[..], &["-map", "0", "-map", "1", "-c:v", "mpeg4"]].concat(), &film) {
        return;
    }
    let found = extract(&film);
    let audio = found.of(Modality::Audio);
    assert_eq!(audio.len(), 1);
    assert!(audio[0].offset.abs_diff(1_000_000) <= 1, "{}", audio[0].offset);
}

#[test]
fn rare_keyframes_and_more_tracks() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    let film = dir.path().join("a.mkv");
    let args = ["-f", "lavfi", "-i", "testsrc=s=64x64:r=2:d=100", "-f", "lavfi", "-i", "sine=d=3", "-map", "0", "-map", "1",
        "-map", "1", "-c:v", "mpeg4", "-g", "600", "-sc_threshold", "1000000000", "-metadata", "title=x showinfo pts_time:77 y"];
    assert!(ffmpeg(&args, &film));
    let found = extract(&film);
    let times: Vec<_> = found.of(Modality::Image).iter().map(|i| i.offset).collect();
    assert_eq!(times[0], 0, "{times:?}");
    assert!(times.windows(2).all(|w| w[1] > w[0] && w[1] - w[0] <= 30) && *times.last().unwrap() >= 70, "{times:?}");
    assert_eq!(found.warnings.len(), 1);
    assert!(found.warnings[0].1.contains("first of 2 audio tracks"), "{:?}", found.warnings);
}

#[test]
fn playlists_are_not_followed() {
    if !have("ffmpeg") {
        return;
    }
    let dir = dir();
    assert!(ffmpeg(&["-f", "lavfi", "-i", "sine=d=1"], &dir.path().join("private.wav")));
    // The NUL keeps it from being taken for text.
    let list = b"ffconcat version 1.0\nfile private.wav\n#\0\n";
    for name in ["a.mp3", "a.mp4", "a.avif"] {
        let error = failure(&write(&dir, name, list));
        assert!(error.contains("playlist"), "{name}: {error}");
    }
}
