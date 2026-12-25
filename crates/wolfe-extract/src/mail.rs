//! E-mail messages and mailboxes, with their attachments.

use std::cell::Cell;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context, Result, bail};
use mail_parser::mailbox::mbox::MessageIterator;
use mail_parser::{AddressList, MessageParser, MessagePart, MessageRef, PartKind};

use crate::formats::kind_of;
use crate::walk::{Walk, member_path, read_whole};
use crate::{MAX_WHOLE_FILE, Modality, Unit, html};

fn addresses(list: Option<AddressList<'_>>) -> String {
    let each = list.iter().flat_map(|l| l.mailboxes()).map(|m| match (m.name(), m.address()) {
        (Some(name), Some(address)) => format!("{name} <{address}>"),
        (name, address) => name.or(address).unwrap_or_default().to_string(),
    });
    each.filter(|a| !a.is_empty()).collect::<Vec<_>>().join(", ")
}

/// Headers and body as readable text.
fn readable(message: &MessageRef<'_>) -> String {
    let mut out = String::new();
    let mut header = |name: &str, value: &str| {
        if !value.is_empty() {
            out.push_str(&format!("{name}: {value}\n"));
        }
    };
    header("Subject", message.subject().unwrap_or_default());
    header("From", &addresses(message.from()));
    header("To", &addresses(message.to()));
    header("Cc", &addresses(message.cc()));
    header("Bcc", &addresses(message.bcc()));
    header("Date", &message.date().map(|d| d.to_string()).unwrap_or_default());
    header("Message-Id", message.message_id().unwrap_or_default());
    let read = |parts: &mut dyn Iterator<Item = MessagePart<'_>>| {
        let mut body = String::new();
        for part in parts {
            let Some(text) = part.text() else { continue };
            match part.kind() {
                PartKind::Html => body.push_str(&html::to_text(&text)),
                _ => body.push_str(text.trim()),
            }
            body.push('\n');
        }
        body
    };
    // Some senders only write "please use another program" in the plain version.
    let (plain, html) = (read(&mut message.text_body()), read(&mut message.html_body()));
    out.push('\n');
    out.push_str(if html.len() > 2 * plain.len() + 200 { &html } else { &plain });
    out
}

/// An extension for attachments that do not have a useful name.
fn extension(kind: &str) -> &'static str {
    const OFFICE: &str = "application/vnd.openxmlformats-officedocument.";
    if let Some(office) = kind.strip_prefix(OFFICE) {
        return match office {
            "wordprocessingml.document" => ".docx",
            "spreadsheetml.sheet" => ".xlsx",
            "presentationml.presentation" => ".pptx",
            _ => "",
        };
    }
    match kind {
        "image/jpeg" | "image/jpg" | "image/pjpeg" => ".jpg",
        "image/png" => ".png",
        "image/gif" => ".gif",
        "image/webp" => ".webp",
        "image/tiff" => ".tif",
        "image/heic" => ".heic",
        "application/pdf" => ".pdf",
        "application/zip" | "application/x-zip-compressed" => ".zip",
        "application/msword" => ".doc",
        "audio/mpeg" => ".mp3",
        "audio/wav" | "audio/x-wav" => ".wav",
        "audio/ogg" => ".ogg",
        "audio/mp4" => ".m4a",
        "video/mp4" => ".mp4",
        "text/html" => ".html",
        "text/calendar" => ".ics",
        "text/plain" => ".txt",
        _ => "",
    }
}

/// Fails when a single message is too large to be held in memory.
struct OneMessage {
    inner: File,
    left: Rc<Cell<u64>>,
}

impl Read for OneMessage {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        let left = self.left.get().checked_sub(n as u64);
        self.left.set(left.ok_or_else(|| io::Error::other("a message is too large"))?);
        Ok(n)
    }
}

impl Walk<'_> {
    pub fn eml(&mut self, path: &Path, display: &str) -> Result<()> {
        let data = read_whole(path, MAX_WHOLE_FILE)?;
        let message = MessageParser::new().parse(&data).context("not an e-mail message")?;
        self.message(&message.root(), display, None)
    }

    pub fn mbox(&mut self, path: &Path, display: &str) -> Result<()> {
        let mut number = 0;
        let left = Rc::new(Cell::new(MAX_WHOLE_FILE));
        let reader = OneMessage { inner: File::open(path)?, left: left.clone() };
        for raw in MessageIterator::new(BufReader::new(reader)) {
            left.set(MAX_WHOLE_FILE);
            // The iterator cannot continue after a read error.
            let raw = raw.map_err(|e| anyhow::anyhow!("reading the mailbox: {e}"))?;
            number += 1;
            match MessageParser::new().parse(raw.contents()) {
                Some(message) => self.message(&message.root(), display, Some(number))?,
                None => self.warn(display, format!("message {number} is unreadable")),
            }
        }
        if number == 0 {
            bail!("there are no messages in this mailbox");
        }
        Ok(())
    }

    /// `number` is the position in a mailbox.
    fn message(&mut self, message: &MessageRef<'_>, display: &str, number: Option<u64>) -> Result<()> {
        let text = readable(message);
        match number {
            Some(number) => self.text_at(display, Modality::Text, number, Unit::Message, &text)?,
            None => self.text(display, Modality::Text, 0, &text)?,
        }
        // Pictures shown between paragraphs count as part of the body, often of both versions.
        let inline = message.text_body().chain(message.html_body()).filter(|part| !part.is_text());
        let mut seen = Vec::new();
        for (i, part) in inline.chain(message.attachments()).enumerate() {
            if seen.contains(&part.id()) {
                continue;
            }
            seen.push(part.id());
            let content_type = part.content_type();
            let kind = content_type.map_or(String::new(), |c| {
                format!("{}/{}", c.ctype(), c.subtype().unwrap_or_default()).to_lowercase()
            });
            if kind.ends_with("signature") {
                continue;
            }
            let mut name = part.attachment_name().unwrap_or_default().replace(['/', '\\'], "_");
            if name.trim_matches(['.', ' ']).is_empty() {
                name = format!("attachment-{}", i + 1);
            }
            let nested = part.nested();
            if nested.is_some() && !name.to_lowercase().ends_with(".eml") {
                name.push_str(".eml");
            } else if kind_of(&name).is_none() {
                name.push_str(extension(&kind));
            }
            let name = number.map_or(name.clone(), |n| format!("message-{n}/{name}"));
            let inner = member_path(display, &name)?;
            self.member(&inner, |walk| match &nested {
                Some(message) => walk.message(message, &inner, None),
                None => walk.unpacked(&inner, &mut &*part.decoded()),
            })?;
            if self.budget == 0 {
                break;
            }
        }
        Ok(())
    }
}
