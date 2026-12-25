//! Cells of spreadsheets. On printed pages they are cut off and rounded, and hidden sheets are
//! missing, so their text is read from the file itself.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use calamine::{Data, DataRef, ExcelDateTime, Reader, SheetVisible, Xls, Xlsb, Xlsx};
use quick_xml::events::{BytesStart, Event};

use crate::walk::{Checked, Walk};
use crate::{MAX_WHOLE_FILE, Modality};

/// Text is passed on in blocks of about this size.
const BLOCK: usize = 1 << 20;
/// How often a repeated cell or row is written out.
const MAX_REPEAT: usize = 3;

fn ends_with(name: &str, extensions: &[&str]) -> bool {
    let name = name.to_lowercase();
    extensions.iter().any(|e| name.ends_with(e))
}

pub fn is_spreadsheet(name: &str) -> bool {
    ends_with(name, &[".xls", ".xlt", ".xlsx", ".xlsm", ".xltx", ".xltm", ".xlsb", ".ods", ".ots", ".fods"])
}

/// Takes the cells of one workbook, row by row, and sends them on as text.
struct Writer<'w, 'a> {
    walk: &'w mut Walk<'a>,
    display: &'w str,
    text: String,
    base: u64,
    row: Option<u32>,
}

impl Writer<'_, '_> {
    fn sheet(&mut self, name: &str, hidden: bool) -> Result<()> {
        self.flush()?;
        self.row = None;
        self.text.push_str(&format!("Sheet {name}{}\n", if hidden { " (hidden)" } else { "" }));
        Ok(())
    }

    fn cell(&mut self, row: u32, value: &str) -> Result<()> {
        if value.trim().is_empty() {
            return Ok(());
        }
        match self.row.replace(row) {
            Some(last) if last == row => self.text.push('\t'),
            Some(_) => self.text.push('\n'),
            None => {}
        }
        value.split_whitespace().enumerate().for_each(|(i, word)| {
            if i > 0 {
                self.text.push(' ');
            }
            self.text.push_str(word);
        });
        if self.text.len() > BLOCK { self.flush() } else { self.walk.check() }
    }

    fn flush(&mut self) -> Result<()> {
        self.walk.text(self.display, Modality::Text, self.base, &self.text)?;
        self.base += self.text.len() as u64;
        self.text.clear();
        Ok(())
    }
}

fn date(value: &ExcelDateTime) -> String {
    if value.is_duration() {
        let seconds = (value.as_f64() * 86400.0).round() as i64;
        return format!("{}:{:02}:{:02}", seconds / 3600, (seconds / 60 % 60).abs(), (seconds % 60).abs());
    }
    let (year, month, day, hour, minute, second, _) = value.to_ymd_hms_milli();
    let time = format!("{hour:02}:{minute:02}:{second:02}");
    match (value.as_f64(), time.as_str()) {
        (days, _) if days.abs() < 1.0 => time,
        (_, "00:00:00") => format!("{year:04}-{month:02}-{day:02}"),
        _ => format!("{year:04}-{month:02}-{day:02} {time}"),
    }
}

fn shown(value: &DataRef<'_>) -> String {
    match value {
        DataRef::Int(n) => n.to_string(),
        DataRef::Float(x) => x.to_string(),
        DataRef::String(s) | DataRef::DateTimeIso(s) | DataRef::DurationIso(s) => s.clone(),
        DataRef::SharedString(s) => s.to_string(),
        DataRef::Bool(b) => b.to_string(),
        DataRef::DateTime(d) => date(d),
        DataRef::Error(e) => e.to_string(),
        DataRef::Empty => String::new(),
    }
}

/// The parts of the file that are held in memory must be of a reasonable size.
fn check_parts(path: &Path, walk: &Walk<'_>) -> Result<()> {
    let mut zip = zip::ZipArchive::new(BufReader::new(File::open(path)?)).context("not a valid workbook")?;
    let mut left = MAX_WHOLE_FILE;
    for i in 0..zip.len() {
        let entry = zip.by_index(i)?;
        let name = entry.name()?.into_owned();
        if ["worksheets/", "media/"].iter().any(|dir| name.contains(dir)) {
            continue;
        }
        let entry = Checked { inner: entry, cancel: walk.cancel.clone() };
        // What the header says about the size need not be true.
        let size = std::io::copy(&mut entry.take(left + 1), &mut std::io::sink())?;
        left = left.checked_sub(size).with_context(|| format!("{name} is too large"))?;
    }
    Ok(())
}

/// `$book` reads its cells one after the other, so empty regions cost nothing.
macro_rules! cells {
    ($book:expr, $out:expr) => {{
        let mut book = $book;
        for sheet in book.sheets_metadata().to_vec() {
            $out.sheet(&sheet.name, sheet.visible != SheetVisible::Visible)?;
            // Sheets with only a chart have no cells.
            let Ok(mut cells) = book.worksheet_cells_reader(&sheet.name) else { continue };
            while let Some(cell) = cells.next_cell()? {
                $out.cell(cell.get_position().0, &shown(cell.get_value()))?;
            }
        }
        Ok(())
    }};
}

fn xls(path: &Path, out: &mut Writer<'_, '_>) -> Result<()> {
    if path.metadata()?.len() > MAX_WHOLE_FILE {
        bail!("the workbook is too large");
    }
    let mut book = Xls::new(BufReader::new(File::open(path)?))?;
    for sheet in book.sheets_metadata().to_vec() {
        out.sheet(&sheet.name, sheet.visible != SheetVisible::Visible)?;
        let Ok(range) = book.worksheet_range(&sheet.name) else { continue };
        for (row, _, value) in range.used_cells() {
            let value = match value {
                Data::DateTime(d) => date(d),
                other => other.to_string(),
            };
            out.cell(row as u32, &value)?;
        }
    }
    Ok(())
}

fn attribute(tag: &BytesStart<'_>, name: &str) -> Option<String> {
    let found = tag.attributes().flatten().find(|a| a.key.as_ref() == name)?;
    Some(html_escape::decode_html_entities(&found.value).into_owned())
}

/// OpenDocument, zipped or not. Read as a stream: the format can repeat cells and rows millions of
/// times in a few bytes.
fn open_document(from: impl BufRead, out: &mut Writer<'_, '_>) -> Result<()> {
    let mut xml = quick_xml::Reader::from_reader(from);
    let mut buf = Vec::new();
    // Styles that make a table invisible, and the style being defined.
    let (mut hiding, mut style) = (Vec::new(), String::new());
    let mut row = 0u32;
    let mut row_repeats = 1;
    let mut cells: Vec<String> = Vec::new();
    // Of the current cell: exact value, displayed text, repetitions.
    let mut cell: Option<(Option<String>, String, usize)> = None;
    let finish = |cell: &mut Option<(Option<String>, String, usize)>, cells: &mut Vec<String>| {
        if let Some((value, text, repeats)) = cell.take() {
            let value = value.unwrap_or(text);
            if !value.trim().is_empty() {
                (0..repeats.min(MAX_REPEAT)).for_each(|_| cells.push(value.clone()));
            }
        }
    };
    let repeats = |tag: &BytesStart<'_>, name| attribute(tag, name).and_then(|n| n.parse().ok()).unwrap_or(1);
    loop {
        buf.clear();
        let event = xml.read_event_into(&mut buf)?;
        let empty = matches!(event, Event::Empty(_));
        match event {
            Event::Start(tag) | Event::Empty(tag) => match tag.name().as_ref() {
                "style:style" => style = attribute(&tag, "style:name").unwrap_or_default(),
                "style:table-properties" if attribute(&tag, "table:display").as_deref() == Some("false") => {
                    hiding.push(style.clone());
                }
                "table:table" => {
                    let hidden = attribute(&tag, "table:style-name").is_some_and(|s| hiding.contains(&s));
                    out.sheet(&attribute(&tag, "table:name").unwrap_or_default(), hidden)?;
                }
                "table:table-row" => row_repeats = repeats(&tag, "table:number-rows-repeated"),
                "table:table-cell" => {
                    // Text cells may have a `string-value`, but it lacks nothing the text has.
                    let value = ["office:value", "office:date-value", "office:time-value", "office:boolean-value"]
                        .iter()
                        .find_map(|name| attribute(&tag, name));
                    cell = Some((value, String::new(), repeats(&tag, "table:number-columns-repeated")));
                    if empty {
                        finish(&mut cell, &mut cells);
                    }
                }
                "text:s" | "text:tab" | "text:line-break" | "text:p" => {
                    if let Some((_, text, _)) = &mut cell {
                        text.push(' ');
                    }
                }
                _ => {}
            },
            Event::Text(part) => {
                if let Some((_, text, _)) = &mut cell {
                    text.push_str(&part);
                }
            }
            Event::GeneralRef(part) => {
                if let Some((_, text, _)) = &mut cell {
                    let entity = format!("&{};", &*part);
                    text.push_str(&html_escape::decode_html_entities(&entity));
                }
            }
            Event::End(tag) => match tag.name().as_ref() {
                "table:table-cell" => finish(&mut cell, &mut cells),
                "table:table-row" => {
                    for _ in 0..row_repeats.min(MAX_REPEAT) {
                        row += 1;
                        for value in &cells {
                            out.cell(row, value)?;
                        }
                    }
                    cells.clear();
                }
                _ => {}
            },
            Event::Eof => return Ok(()),
            _ => {}
        }
    }
}

fn read(path: &Path, out: &mut Writer<'_, '_>) -> Result<()> {
    let name = out.display;
    let file = || -> Result<_> { Ok(BufReader::new(File::open(path)?)) };
    if ends_with(name, &[".fods"]) {
        return open_document(file()?, out);
    }
    if ends_with(name, &[".ods", ".ots"]) {
        let mut zip = zip::ZipArchive::new(file()?).context("not a valid workbook")?;
        let cancel = out.walk.cancel.clone();
        let content = zip.by_name("content.xml").context("the workbook has no content, or is encrypted")?;
        // Limited, because a single text could still be endless.
        let content = Checked { inner: content.take(4 * MAX_WHOLE_FILE), cancel };
        return open_document(BufReader::new(content), out);
    }
    if crate::walk::head(path)?.starts_with(b"PK") {
        check_parts(path, out.walk)?;
        if ends_with(name, &[".xlsb"]) {
            return cells!(Xlsb::new(file()?)?, out);
        }
        return cells!(Xlsx::new(file()?)?, out);
    }
    // Encrypted new workbooks also have the old container.
    xls(path, out)
}

impl Walk<'_> {
    pub fn spreadsheet(&mut self, path: &Path, display: &str) -> Result<()> {
        // Without the cells, the text of the pages must do.
        if !self.cells(path, display)? {
            return self.office(path, display);
        }
        let pages = self.office_pictures(path, display).context("drawing the pages");
        self.tolerate(display, pages).map(|_| ())
    }

    /// Send the text of all cells. False if there was none because of an error.
    pub fn cells(&mut self, path: &Path, display: &str) -> Result<bool> {
        let mut out = Writer { walk: self, display, text: String::new(), base: 0, row: None };
        let result = catch_unwind(AssertUnwindSafe(|| {
            read(path, &mut out)?;
            out.flush()
        }))
        .unwrap_or_else(|_| Err(anyhow!("malformed workbook")));
        let sent = out.base > 0;
        Ok(self.tolerate(display, result.context("reading the cells"))? || sent)
    }
}
