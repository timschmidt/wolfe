//! Turns almost any file into a stream of text, image and audio [`Item`]s ready to be embedded.
//!
//! Nothing here knows about models or the database: speech and sound recognition are injected
//! through [`Listener`], and results are pushed into a [`Sink`] as they are produced, so memory use
//! does not grow with the size of the file.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::Result;
pub use image::RgbImage;

pub mod chunk;
pub mod formats;

mod archive;
mod convert;
mod documents;
mod epub;
mod html;
mod mail;
mod media;
mod model3d;
mod pdf;
mod pictures;
mod proc;
mod sheets;
#[cfg(test)]
mod tests;
mod walk;

pub use convert::OfficeProfiles;

/// Sample rate of every [`Payload::Audio`] and of everything passed to a [`Listener`].
pub const SAMPLE_RATE: u32 = 16_000;
/// Longest audio segment ever produced, in seconds. The embedding model hears at most 30 s.
pub const MAX_SEGMENT_SECONDS: u32 = 30;

/// Largest file that is accepted in formats which must be held in memory as a whole.
pub const MAX_WHOLE_FILE: u64 = 512 << 20;

/// What gets embedded.
#[derive(Debug, Clone)]
pub enum Payload {
    Text(String),
    Image(RgbImage),
    /// Mono, 16 kHz, -1.0..=1.0, at most [`MAX_SEGMENT_SECONDS`] long.
    Audio(Vec<f32>),
}

/// Where a piece of content came from, as stored in the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    /// Text of a document, message, notebook, database, ...
    Text,
    /// A picture, rendered page, video keyframe or CAD view.
    Image,
    /// Sound itself, embedded directly.
    Audio,
    /// Text derived from sound: transcripts and sound-event tags.
    AudioText,
    /// Subtitles.
    VideoText,
    /// Metadata reported by F3D.
    CadText,
    /// The listing of an archive.
    ArchiveText,
}

impl Modality {
    pub const ALL: [Modality; 7] =
        [Self::Text, Self::Image, Self::Audio, Self::AudioText, Self::VideoText, Self::CadText, Self::ArchiveText];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::AudioText => "audio_text",
            Self::VideoText => "video_text",
            Self::CadText => "cad_text",
            Self::ArchiveText => "archive_text",
        }
    }
}

/// What [`Item::offset`] counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unit {
    /// UTF-8 byte offset into the extracted text, from 0.
    Byte,
    /// Page number, from 1.
    Page,
    /// Seconds from the start of the recording.
    Second,
    /// Message number in a mailbox, from 1.
    Message,
    /// Chapter (spine position) of an e-book, from 1.
    Chapter,
    /// Rendered view of a 3D model, from 0.
    View,
}

impl Unit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Byte => "byte",
            Self::Page => "page",
            Self::Second => "second",
            Self::Message => "message",
            Self::Chapter => "chapter",
            Self::View => "view",
        }
    }
}

/// One embeddable piece of a file.
#[derive(Debug, Clone)]
pub struct Item {
    /// Display path. Equal to the file's own path, or `container!/member/path` inside archives
    /// and e-mails.
    pub path: String,
    pub modality: Modality,
    pub offset: u64,
    pub unit: Unit,
    /// Text shown in search results. For text payloads this is normally the payload itself.
    pub plaintext: String,
    pub payload: Payload,
}

/// Receives the results of an extraction.
pub trait Sink {
    /// Called for every item, in order. An error (a cancelled job, say) aborts the extraction.
    fn item(&mut self, item: Item) -> Result<()>;
    /// Part of a file could not be read, but the rest is still being processed.
    fn warn(&mut self, path: &str, message: String);
}

/// What was recognised in one audio segment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Heard {
    /// Sound classes, most prominent first (AudioSet names: `Speech`, `Music`, `Dog`, ...).
    pub events: Vec<String>,
    /// Words spoken or sung; empty if there were none.
    pub transcript: String,
}

/// Recognises sounds and speech in a segment of at most [`MAX_SEGMENT_SECONDS`] seconds.
pub trait Listener: Send + Sync {
    fn listen(&self, samples: &[f32]) -> Result<Heard>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Extracted,
    /// Not a format Wolfe can read; nothing was sent to the sink.
    Unsupported,
}

#[derive(Clone)]
pub struct Extractor {
    /// Without a listener, audio is still segmented and embedded, just not transcribed.
    pub listener: Option<Arc<dyn Listener>>,
    /// Most bytes one archive may expand to, nested archives included.
    pub max_expanded_bytes: u64,
    /// LibreOffice profiles, kept for reuse; shared by clones and deleted with the last one.
    pub office_profiles: OfficeProfiles,
    /// Set to true to stop: programs are killed and [`Extractor::extract`] returns an error, both
    /// within a fraction of a second (except while the listener or the sink is busy).
    pub cancelled: Option<Arc<AtomicBool>>,
}

impl Default for Extractor {
    fn default() -> Self {
        Self {
            listener: None,
            max_expanded_bytes: 16 << 30,
            office_profiles: OfficeProfiles::default(),
            cancelled: None,
        }
    }
}

impl Extractor {
    /// Decompose `path`, pushing everything found into `sink`. Can be called from several threads
    /// at once. On an error, items may already have been sent.
    pub fn extract(&self, path: &Path, sink: &mut dyn Sink) -> Result<Outcome> {
        walk::Walk::new(self, sink).run(path)
    }
}

/// Decode a picture file to RGB, upright and on a white background. Used for image queries.
pub fn load_image(path: &Path) -> Result<RgbImage> {
    pictures::load(&std::path::absolute(path)?, &proc::Cancel::default())
}

/// Decode the first [`MAX_SEGMENT_SECONDS`] seconds of a recording. Used for audio queries.
pub fn load_audio_start(path: &Path) -> Result<Vec<f32>> {
    media::start_of(&std::path::absolute(path)?)
}
