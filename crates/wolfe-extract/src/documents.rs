//! Text files, pages, databases and notebooks.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use encoding_rs::Encoding;
use rusqlite::limits::Limit;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, ErrorCode, OpenFlags};
use serde_json::Value;
use tempfile::TempDir;

use crate::proc::Cancel;
use crate::walk::{Walk, read_whole};
use crate::{MAX_WHOLE_FILE, Modality, Unit, chunk, html, pdf};

/// Big text files are read in blocks of this size.
const BLOCK: usize = 4 << 20;
const MAX_TABLES: usize = 50;
const SAMPLE_ROWS: usize = 3;
const MAX_CELL: usize = 200;
/// Longest value or row SQLite may handle, and the size from which values are only described.
const MAX_VALUE: i32 = 8 << 20;
const LARGE_VALUE: usize = 64 << 10;
const DATABASE_TIME: Duration = Duration::from_secs(30);
/// Parsed notebooks take many times the memory of the file.
const MAX_NOTEBOOK: u64 = 128 << 20;

fn detect(bytes: &[u8]) -> &'static Encoding {
    if let Some((encoding, _)) = Encoding::for_bom(bytes) {
        return encoding;
    }
    let mut detector = chardetng::EncodingDetector::new(chardetng::Iso2022JpDetection::Allow);
    detector.feed(bytes, true);
    detector.guess(None, chardetng::Utf8Detection::Allow)
}

/// Decode text in any common encoding.
pub fn decode(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.trim_start_matches('\u{feff}').to_owned(),
        Err(_) => detect(bytes).decode(bytes).0.into_owned(),
    }
}

/// Decodes text piece by piece. It is taken for UTF-8 until that turns out to be wrong.
#[derive(Default)]
struct TextDecoder {
    other: Option<encoding_rs::Decoder>,
    /// Bytes of a character that is not complete yet.
    pending: Vec<u8>,
    /// Whether there was anything but ASCII, all of it valid.
    proven: bool,
    started: bool,
}

impl TextDecoder {
    fn feed(&mut self, bytes: &[u8], last: bool, out: &mut String) {
        if !self.started {
            self.started = true;
            if let Some((encoding, _)) = Encoding::for_bom(bytes) {
                self.other = Some(encoding.new_decoder());
            }
        }
        self.pending.extend_from_slice(bytes);
        if self.other.is_none() {
            let valid = match std::str::from_utf8(&self.pending) {
                Ok(_) => self.pending.len(),
                Err(e) if e.error_len().is_none() && !last => e.valid_up_to(),
                Err(e) if !self.proven && self.pending[..e.valid_up_to()].is_ascii() => {
                    self.other = Some(detect(&self.pending).new_decoder_without_bom_handling());
                    0
                }
                // A few damaged bytes in what is otherwise UTF-8.
                Err(_) => {
                    let cut = self.pending.len();
                    // Unless the damage is only that the block ends within a character.
                    let tail = (1..4).find(|&n| {
                        n <= cut
                            && std::str::from_utf8(&self.pending[cut - n..])
                                .is_err_and(|e| e.valid_up_to() == 0 && e.error_len().is_none())
                    });
                    cut - tail.filter(|_| !last).unwrap_or(0)
                }
            };
            self.proven |= !self.pending[..valid].is_ascii();
            out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
            self.pending.drain(..valid);
        }
        if let Some(decoder) = &mut self.other {
            out.reserve(decoder.max_utf8_buffer_length(self.pending.len()).unwrap_or(0));
            let _ = decoder.decode_to_string(&self.pending, out, last);
            self.pending.clear();
        }
    }
}

impl Walk<'_> {
    pub fn text_file(&mut self, path: &Path, display: &str) -> Result<()> {
        let mut file = File::open(path)?;
        let mut decoder = TextDecoder::default();
        let (mut raw, mut text) = (Vec::new(), String::new());
        let mut base = 0u64;
        loop {
            raw.clear();
            let last = file.by_ref().take(BLOCK as u64).read_to_end(&mut raw)? < BLOCK;
            decoder.feed(&raw, last, &mut text);
            // Keep an unfinished line for the next round, unless it is endless.
            let cut = match text.rfind('\n') {
                Some(i) if !last => i + 1,
                None if !last && text.len() < BLOCK / 2 => 0,
                _ => text.len(),
            };
            self.text(display, Modality::Text, base, &text[..cut])?;
            self.check()?;
            base += cut as u64;
            text.drain(..cut);
            if last {
                return Ok(());
            }
        }
    }

    pub fn html(&mut self, path: &Path, display: &str) -> Result<()> {
        if crate::proc::find("soffice").is_some() {
            match self.converted_pages(path, display) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => return Err(e),
            }
        }
        let text = html::to_text(&decode(&read_whole(path, MAX_WHOLE_FILE)?));
        self.text(display, Modality::Text, 0, &text)
    }

    /// Text and a picture of every page.
    pub fn pdf(&mut self, path: &Path, display: &str) -> Result<()> {
        self.pdf_pages(path, display, true)
    }

    pub fn pdf_pages(&mut self, path: &Path, display: &str, with_text: bool) -> Result<()> {
        let mut sent = false;
        let cancel = self.cancel.clone();
        let result = pdf::pages(path, &cancel, pdf::PAGE_TIME, |event| {
            let page = match event {
                pdf::Event::Page(page) => page,
                pdf::Event::Warning(message) => {
                    self.warn(display, message);
                    return Ok(());
                }
            };
            sent = true;
            let (number, unit) = (page.number, Unit::Page);
            match page.text {
                Ok(text) if with_text => self.text_at(display, Modality::Text, number, unit, &text)?,
                Ok(_) => {}
                Err(e) => self.warn(display, format!("page {number}: {e:#}")),
            }
            match page.image {
                Ok(image) => self.image(display, number, unit, String::new(), image)?,
                Err(e) => self.warn(display, format!("page {number}: {e:#}")),
            }
            Ok(())
        });
        // Whatever came before the page that failed is still good.
        if sent { self.tolerate(display, result).map(|_| ()) } else { result }
    }

    pub fn sqlite(&mut self, path: &Path, display: &str) -> Result<()> {
        let (text, warnings) = describe_database(path, display, &self.cancel).context("reading the database")?;
        warnings.iter().for_each(|w| self.warn(display, w));
        self.text(display, Modality::Text, 0, &text)
    }

    pub fn notebook(&mut self, path: &Path, display: &str) -> Result<()> {
        let notebook: Value = serde_json::from_slice(&read_whole(path, MAX_NOTEBOOK)?).context("not a valid notebook")?;
        let mut text = String::new();
        // Version 3 notebooks keep their cells in worksheets.
        let sheets = notebook["worksheets"].as_array().into_iter().flatten().filter_map(|s| s["cells"].as_array());
        let cells = notebook["cells"].as_array().into_iter().chain(sheets).flatten();
        for (i, cell) in cells.enumerate() {
            let kind = cell["cell_type"].as_str().unwrap_or("unknown");
            let source = if cell["source"].is_null() { &cell["input"] } else { &cell["source"] };
            let source = joined(source);
            if !source.trim().is_empty() {
                text.push_str(&format!("[{kind} cell {}]\n{}\n\n", i + 1, source.trim()));
            }
            for output in cell["outputs"].as_array().into_iter().flatten() {
                let output = notebook_output(output);
                if !output.is_empty() {
                    text.push_str(&format!("[output of cell {}]\n{output}\n\n", i + 1));
                }
            }
        }
        self.text(display, Modality::Text, 0, &text)
    }
}

/// Notebook strings are either strings or lists of lines.
fn joined(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(lines) => lines.iter().map(joined).collect(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn notebook_output(output: &Value) -> String {
    let mut parts = vec![joined(&output["text"])];
    let data = &output["data"];
    let plain = joined(&data["text/plain"]);
    if data["text/markdown"].is_null() && plain.is_empty() {
        parts.push(html::to_text(&joined(&data["text/html"])));
    }
    parts.push(joined(&data["text/markdown"]));
    parts.push(plain);
    parts.push(joined(&data["application/json"]));
    if let Some(error) = output["ename"].as_str() {
        parts.push(format!("{error}: {}", output["evalue"].as_str().unwrap_or_default()));
    }
    parts.retain(|p| !p.trim().is_empty());
    parts.iter().map(|p| p.trim()).collect::<Vec<_>>().join("\n")
}

/// Recent changes that are not in the database file itself yet, or must be undone in it.
fn side_files(path: &Path) -> Vec<(&'static str, PathBuf)> {
    let with = |suffix: &'static str| {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        (suffix, PathBuf::from(name))
    };
    let filled = |p: &Path| p.metadata().is_ok_and(|m| m.is_file() && m.len() > 0);
    ["-wal", "-journal"].map(with).into_iter().filter(|(_, p)| filled(p)).collect()
}

/// Open without ever writing next to the user's file, and without waiting for its locks.
fn open_database(path: &Path) -> Result<(Connection, Option<TempDir>)> {
    if side_files(path).is_empty() {
        let uri = format!("file:{}?mode=ro&immutable=1", crate::proc::url_path(path));
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI;
        return Ok((Connection::open_with_flags(uri, flags)?, None));
    }
    let state = || -> Vec<_> {
        let files = std::iter::once(path.to_path_buf()).chain(side_files(path).into_iter().map(|(_, p)| p));
        files.map(|p| p.metadata().ok().map(|m| (m.len(), m.modified().ok()))).collect()
    };
    // Someone may be writing at this very moment.
    for _ in 0..3 {
        let before = state();
        let dir = tempfile::Builder::new().prefix("wolfe-db-").tempdir()?;
        std::fs::copy(path, dir.path().join("db"))?;
        for (suffix, file) in side_files(path) {
            std::fs::copy(file, dir.path().join(format!("db{suffix}")))?;
        }
        if state() == before {
            let flags = OpenFlags::SQLITE_OPEN_READ_WRITE;
            return Ok((Connection::open_with_flags(dir.path().join("db"), flags)?, Some(dir)));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    bail!("it is being written to")
}

/// A description, and what went wrong with parts of it.
fn describe_database(path: &Path, display: &str, cancel: &Cancel) -> Result<(String, Vec<String>)> {
    // The connection goes first, then the copy.
    let (mut db, _copy) = open_database(path)?;
    db.set_limit(Limit::SQLITE_LIMIT_LENGTH, MAX_VALUE)?;
    let (cancel, started) = (cancel.clone(), Instant::now());
    db.progress_handler(10_000, Some(move || cancel.is_set() || started.elapsed() > DATABASE_TIME))?;
    db.execute_batch("PRAGMA trusted_schema = OFF")?;
    let tables: Vec<(String, Option<String>)> = db
        .prepare("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let name = display.rsplit('/').next().unwrap_or(display);
    let mut out = format!("SQLite database {name} with {} tables.\n", tables.len());
    let mut warnings = Vec::new();
    for (table, schema) in tables.iter().take(MAX_TABLES) {
        out.push_str(&format!("\nTable {table}\n"));
        if let Some(schema) = schema {
            out.push_str(&format!("{}\n", schema.split_whitespace().collect::<Vec<_>>().join(" ")));
        }
        // Virtual tables may need extensions that are not there; their schema is still useful.
        match sample(&db, table) {
            Ok(rows) => rows.iter().for_each(|row| out.push_str(&format!("{row}\n"))),
            Err(e) if e.sqlite_error_code() == Some(ErrorCode::OperationInterrupted) => {
                warnings.push(format!("gave up on the rows of table {table} after {} s", DATABASE_TIME.as_secs()));
                break;
            }
            Err(e) => warnings.push(format!("rows of table {table}: {e}")),
        }
    }
    Ok((out, warnings))
}

fn sample(db: &Connection, table: &str) -> rusqlite::Result<Vec<String>> {
    let quote = |name: &str| format!("\"{}\"", name.replace('"', "\"\""));
    let table = quote(table);
    let columns: Vec<String> =
        db.prepare(&format!("SELECT * FROM {table} LIMIT 0"))?.column_names().map(String::from).collect();
    // The size of a value is known without loading it.
    let values = columns.iter().map(|name| {
        let name = quote(name);
        let size = format!("octet_length({name})");
        format!("CASE WHEN {size} > {LARGE_VALUE} THEN '<' || {size} || ' bytes>' ELSE {name} END")
    });
    let values = values.collect::<Vec<_>>().join(", ");
    let mut query = db.prepare(&format!("SELECT {values} FROM {table} LIMIT {SAMPLE_ROWS}"))?;
    let mut rows = query.query([])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let cells = columns.iter().enumerate().map(|(i, column)| {
            let value = match row.get_ref(i) {
                Ok(ValueRef::Null) | Err(_) => "null".into(),
                Ok(ValueRef::Integer(n)) => n.to_string(),
                Ok(ValueRef::Real(x)) => x.to_string(),
                Ok(ValueRef::Text(t)) => {
                    let text = String::from_utf8_lossy(t);
                    let cut = chunk::floor(&text, MAX_CELL);
                    text[..cut].split_whitespace().collect::<Vec<_>>().join(" ")
                }
                Ok(ValueRef::Blob(b)) => format!("<{} bytes>", b.len()),
            };
            format!("{column}: {value}")
        });
        out.push(cells.collect::<Vec<_>>().join("; "));
    }
    Ok(out)
}
