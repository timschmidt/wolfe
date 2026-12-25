//! Text files, pages, databases and notebooks.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use crate::walk::{Walk, head, looks_like_text};
use crate::{Modality, Unit, chunk, html, pdf};

/// Big text files are read in blocks of this size.
const BLOCK: usize = 4 << 20;
const MAX_TABLES: usize = 50;
const SAMPLE_ROWS: usize = 3;
const MAX_CELL: usize = 200;

/// Decode text in any common encoding.
pub fn decode(bytes: &[u8]) -> String {
    if let Some((encoding, bom)) = encoding_rs::Encoding::for_bom(bytes) {
        return encoding.decode_without_bom_handling(&bytes[bom..]).0.into_owned();
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_owned();
    }
    let mut detector = chardetng::EncodingDetector::new(chardetng::Iso2022JpDetection::Allow);
    detector.feed(bytes, true);
    let encoding = detector.guess(None, chardetng::Utf8Detection::Allow);
    encoding.decode_without_bom_handling(bytes).0.into_owned()
}

impl Walk<'_> {
    pub fn text_file(&mut self, path: &Path, display: &str) -> Result<()> {
        if !looks_like_text(&head(path)?) {
            let text = decode(&std::fs::read(path)?);
            return self.text(display, Modality::Text, 0, &text);
        }
        let mut reader = BufReader::new(File::open(path)?);
        let mut pending = Vec::new();
        let mut base = 0u64;
        loop {
            let want = BLOCK - pending.len().min(BLOCK / 2);
            let last = reader.by_ref().take(want as u64).read_to_end(&mut pending)? < want;
            // Cut after a line, or failing that at a character.
            let cut = if last {
                pending.len()
            } else {
                match pending.iter().rposition(|&b| b == b'\n') {
                    Some(i) => i + 1,
                    None => pending.len() - pending.iter().rev().take(4).position(|&b| b & 0xc0 != 0x80).map_or(0, |i| i + 1),
                }
            };
            // Offsets are only exact while the text is valid UTF-8, as it was at the start.
            self.text(display, Modality::Text, base, &String::from_utf8_lossy(&pending[..cut]))?;
            base += cut as u64;
            pending.drain(..cut);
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
        let text = html::to_text(&decode(&std::fs::read(path)?));
        self.text(display, Modality::Text, 0, &text)
    }

    /// Text and a picture of every page.
    pub fn pdf(&mut self, path: &Path, display: &str) -> Result<()> {
        pdf::pages(path, |page| {
            let (number, unit) = (page.number, Unit::Page);
            match page.text {
                Ok(text) => self.text_at(display, Modality::Text, number, unit, &text)?,
                Err(e) => self.warn(display, format!("page {number}: {e:#}")),
            }
            match page.image {
                Ok(image) => self.image(display, number, unit, String::new(), image)?,
                Err(e) => self.warn(display, format!("page {number}: {e:#}")),
            }
            Ok(())
        })
    }

    pub fn sqlite(&mut self, path: &Path, display: &str) -> Result<()> {
        // A database in write-ahead mode on a read-only disk only opens as immutable.
        let text = describe_database(path, display, false).or_else(|e| {
            describe_database(path, display, true).map_err(|_| e.context("reading the database"))
        })?;
        self.text(display, Modality::Text, 0, &text)
    }

    pub fn notebook(&mut self, path: &Path, display: &str) -> Result<()> {
        let notebook: Value = serde_json::from_slice(&std::fs::read(path)?).context("not a valid notebook")?;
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

fn describe_database(path: &Path, display: &str, immutable: bool) -> Result<String> {
    let encoded = crate::proc::url_path(path);
    let uri = format!("file:{encoded}?mode=ro{}", if immutable { "&immutable=1" } else { "" });
    let db = Connection::open_with_flags(uri, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI)?;
    let tables: Vec<(String, Option<String>)> = db
        .prepare("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let name = display.rsplit('/').next().unwrap_or(display);
    let mut out = format!("SQLite database {name} with {} tables.\n", tables.len());
    for (table, schema) in tables.iter().take(MAX_TABLES) {
        out.push_str(&format!("\nTable {table}\n"));
        if let Some(schema) = schema {
            out.push_str(&format!("{}\n", schema.split_whitespace().collect::<Vec<_>>().join(" ")));
        }
        // Virtual tables may need extensions that are not there; their schema is still useful.
        if let Ok(rows) = sample(&db, table) {
            rows.iter().for_each(|row| out.push_str(&format!("{row}\n")));
        }
    }
    Ok(out)
}

fn sample(db: &Connection, table: &str) -> Result<Vec<String>> {
    let quoted = table.replace('"', "\"\"");
    let mut query = db.prepare(&format!("SELECT * FROM \"{quoted}\" LIMIT {SAMPLE_ROWS}"))?;
    let columns: Vec<String> = query.column_names().map(String::from).collect();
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
