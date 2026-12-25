//! Sound and moving pictures, decoded by ffmpeg.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, Read};
use std::path::Path;
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use image::RgbImage;
use serde_json::Value;

use crate::proc::{self, Stream};
use crate::walk::{Walk, head, looks_like_text};
use crate::{Heard, Item, MAX_SEGMENT_SECONDS, Modality, Payload, SAMPLE_RATE, Unit, chunk};

const RATE: usize = SAMPLE_RATE as usize;
const MAX_SEGMENT: usize = MAX_SEGMENT_SECONDS as usize * RATE;
/// How far before the end of a full segment a pause is looked for.
const SEARCH: usize = 5 * RATE;
/// Shorter recordings are padded with silence.
const MIN_SEGMENT: usize = RATE;
/// Subtitle cues are joined up to about this many bytes...
const CUE_TARGET: usize = 400;
/// ...unless nothing is said for this many seconds.
const CUE_GAP: f64 = 15.0;
const TIMEOUT: Duration = Duration::from_secs(600);

/// `path` as an ffmpeg input that cannot be mistaken for another protocol.
pub fn input(path: &Path) -> OsString {
    let mut out = OsString::from("file:");
    out.push(path);
    out
}

fn ffmpeg() -> Result<Command> {
    let mut command = Command::new(proc::need("ffmpeg", "audio and video")?);
    command.args(["-nostdin", "-hide_banner", "-v", "error"]);
    Ok(command)
}

struct Streams {
    video: bool,
    audio: bool,
    /// Stream index, and whether it is text rather than pictures of text.
    subtitles: Vec<(u64, bool)>,
}

fn probe(path: &Path) -> Result<Streams> {
    let output = proc::run(
        Command::new(proc::need("ffprobe", "video")?)
            .args(["-v", "error", "-of", "json", "-show_entries"])
            .args(["stream=index,codec_type,codec_name:stream_disposition=attached_pic", "-i"])
            .arg(input(path)),
        TIMEOUT,
    )?;
    let json: Value = serde_json::from_slice(&output.stdout).context("unexpected output from ffprobe")?;
    let mut streams = Streams { video: false, audio: false, subtitles: Vec::new() };
    for stream in json["streams"].as_array().into_iter().flatten() {
        match stream["codec_type"].as_str() {
            Some("video") => streams.video |= stream["disposition"]["attached_pic"].as_u64() != Some(1),
            Some("audio") => streams.audio = true,
            Some("subtitle") => {
                let codec = stream["codec_name"].as_str().unwrap_or_default();
                let pictures = ["hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub", "dvb_teletext"];
                streams.subtitles.extend(stream["index"].as_u64().map(|i| (i, !pictures.contains(&codec))));
            }
            _ => {}
        }
    }
    Ok(streams)
}

fn decoder(path: &Path, extra: &[&str]) -> Result<Stream> {
    Stream::start(
        ffmpeg()?
            .arg("-i")
            .arg(input(path))
            .args(["-map", "0:a:0"])
            .args(extra)
            // Start at zero even if the sound starts later than the picture.
            .args(["-af", "aresample=first_pts=0", "-ac", "1", "-ar"])
            .arg(SAMPLE_RATE.to_string())
            .args(["-f", "f32le", "-"]),
    )
}

/// Append samples until `buffer` holds `want`, or the sound ends.
fn fill(from: &mut impl Read, buffer: &mut Vec<f32>, want: usize) -> Result<()> {
    let mut bytes = Vec::new();
    from.take((want.saturating_sub(buffer.len()) * 4) as u64).read_to_end(&mut bytes)?;
    buffer.extend(bytes.as_chunks::<4>().0.iter().map(|b| {
        let sample = f32::from_le_bytes(*b);
        if sample.is_finite() { sample.clamp(-1.0, 1.0) } else { 0.0 }
    }));
    Ok(())
}

/// The middle of the quietest fifth of a second near the end of a full segment.
fn quietest(samples: &[f32]) -> usize {
    const HOP: usize = RATE / 50;
    const WINDOW: usize = 10;
    let from = samples.len() - SEARCH;
    let energy: Vec<f32> = samples[from..].as_chunks::<HOP>().0.iter().map(|c| c.iter().map(|x| x * x).sum()).collect();
    let quiet = energy
        .windows(WINDOW)
        .map(|w| w.iter().sum::<f32>())
        .enumerate()
        // The latest of equally quiet places, for longer segments.
        .min_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        .map_or(0, |(i, _)| i);
    from + (quiet + WINDOW / 2) * HOP
}

pub fn start_of(path: &Path) -> Result<Vec<f32>> {
    let mut stream = decoder(path, &["-t", &MAX_SEGMENT_SECONDS.to_string()])?;
    let mut samples = Vec::new();
    fill(&mut stream.stdout, &mut samples, MAX_SEGMENT)?;
    // Not `finish` otherwise: the program may still be waiting to write a last few samples.
    if samples.is_empty() {
        stream.finish()?;
        bail!("there is no sound in this file");
    }
    samples.resize(samples.len().max(MIN_SEGMENT), 0.0);
    Ok(samples)
}

/// Collects transcripts of consecutive segments into chunks.
#[derive(Default)]
struct Transcript {
    text: String,
    /// Second at which `text` starts.
    start: u64,
    /// Whether `text` holds anything that was not sent yet.
    fresh: bool,
}

impl Transcript {
    /// Add a segment; returns text to send, with its start, when there is enough.
    fn push(&mut self, second: u64, words: &str) -> Option<(u64, String)> {
        let words = words.trim();
        if words.is_empty() {
            return None;
        }
        if self.text.is_empty() {
            self.start = second;
        } else {
            self.text.push(' ');
        }
        self.text.push_str(words);
        self.fresh = true;
        if self.text.len() < chunk::TARGET * 3 / 4 {
            return None;
        }
        let from = chunk::floor(words, words.len().saturating_sub(chunk::OVERLAP));
        let tail = &words[from..];
        let tail = tail.find(char::is_whitespace).map_or("", |i| tail[i..].trim_start()).to_string();
        self.fresh = false;
        let start = std::mem::replace(&mut self.start, second);
        Some((start, std::mem::replace(&mut self.text, tail)))
    }

    fn finish(self) -> Option<(u64, String)> {
        self.fresh.then_some((self.start, self.text))
    }
}

/// `1:02:03`
fn clock(second: u64) -> String {
    let (h, m, s) = (second / 3600, second / 60 % 60, second % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

impl Walk<'_> {
    pub fn audio(&mut self, path: &Path, display: &str) -> Result<()> {
        let mut stream = decoder(path, &[])?;
        let mut buffer = Vec::with_capacity(MAX_SEGMENT + MIN_SEGMENT);
        let mut position = 0usize;
        let mut transcript = Transcript::default();
        // Event name and the seconds at which it was heard.
        let mut events: Vec<(String, Vec<u64>)> = Vec::new();
        let mut deaf = 0u32;
        loop {
            // One second more than needed, so that no tiny scrap remains at the end.
            fill(&mut stream.stdout, &mut buffer, MAX_SEGMENT + MIN_SEGMENT)?;
            if buffer.is_empty() {
                break;
            }
            let last = buffer.len() <= MAX_SEGMENT;
            let cut = if last { buffer.len() } else { quietest(&buffer[..MAX_SEGMENT]) };
            let mut samples: Vec<f32> = buffer.drain(..cut).collect();
            samples.resize(cut.max(MIN_SEGMENT), 0.0);
            let second = (position / RATE) as u64;
            position += cut;

            let mut heard = Heard::default();
            if let Some(listener) = &self.extractor.listener {
                match listener.listen(&samples) {
                    Ok(result) => heard = result,
                    Err(e) => {
                        // The rest is likely to fail the same way: say it once.
                        if deaf == 0 {
                            self.warn(display, format!("recognising sound at {}: {e:#}", clock(second)));
                        }
                        deaf += 1;
                    }
                }
            }
            for event in &heard.events {
                match events.iter_mut().find(|(name, _)| name == event) {
                    Some((_, seconds)) => seconds.push(second),
                    None => events.push((event.clone(), vec![second])),
                }
            }
            let mut plaintext = String::new();
            if !heard.events.is_empty() {
                plaintext = format!("[{}] ", heard.events.join(", "));
            }
            plaintext.push_str(heard.transcript.trim());
            self.emit(Item {
                path: display.into(),
                modality: Modality::Audio,
                offset: second,
                unit: Unit::Second,
                plaintext: plaintext.trim_end().into(),
                payload: Payload::Audio(samples),
            })?;
            if let Some((start, text)) = transcript.push(second, &heard.transcript) {
                self.text_at(display, Modality::AudioText, start, Unit::Second, &text)?;
            }
            if last {
                break;
            }
        }
        if deaf > 1 {
            self.warn(display, format!("sound was not recognised in {deaf} segments"));
        }
        if let Some((start, text)) = transcript.finish() {
            self.text_at(display, Modality::AudioText, start, Unit::Second, &text)?;
        }
        if !events.is_empty() {
            events.sort_by_key(|(_, seconds)| std::cmp::Reverse(seconds.len()));
            let name = display.rsplit('/').next().unwrap_or(display);
            let list = events.iter().take(30).map(|(event, seconds)| {
                let times: Vec<_> = seconds.iter().take(5).map(|&s| clock(s)).collect();
                let more = if seconds.len() > 5 { ", ..." } else { "" };
                format!("{event} ({}{more})", times.join(", "))
            });
            let text = format!("Sounds in {name}: {}", list.collect::<Vec<_>>().join("; "));
            self.text_at(display, Modality::AudioText, 0, Unit::Second, &text)?;
        }
        let ended = stream.finish();
        if position == 0 {
            ended?;
            bail!("there is no sound in this file");
        }
        // Damaged towards the end: keep what there was.
        self.tolerate(display, ended).map(|_| ())
    }

    pub fn video(&mut self, path: &Path, display: &str) -> Result<()> {
        let streams = match probe(path) {
            Ok(streams) => streams,
            Err(_) if looks_like_text(&head(path)?) => return self.text_file(path, display),
            Err(e) => return Err(e),
        };
        if !streams.video {
            ensure!(streams.audio, "there is neither picture nor sound in this file");
            return self.audio(path, display);
        }
        for (index, is_text) in streams.subtitles {
            if is_text {
                let result = self.subtitles(path, display, index);
                self.tolerate(display, result)?;
            } else {
                self.warn(display, format!("subtitles in stream {index} are pictures and were skipped"));
            }
        }
        let mut heard = false;
        if streams.audio {
            let result = self.audio(path, display);
            heard = self.tolerate(display, result)?;
        }
        let result = self.keyframes(path, display);
        if heard { self.tolerate(display, result).map(|_| ()) } else { result }
    }

    fn subtitles(&mut self, path: &Path, display: &str, index: u64) -> Result<()> {
        let output = proc::run(
            ffmpeg()?.arg("-i").arg(input(path)).arg("-map").arg(format!("0:{index}")).args(["-f", "webvtt", "-"]),
            TIMEOUT,
        )
        .context("reading subtitles")?;
        for (second, text) in join_cues(parse_vtt(&String::from_utf8_lossy(&output.stdout))) {
            self.text_at(display, Modality::VideoText, second, Unit::Second, &text)?;
        }
        Ok(())
    }

    fn keyframes(&mut self, path: &Path, display: &str) -> Result<()> {
        if self.frames(path, display, true)? == 0 && self.frames(path, display, false)? == 0 {
            bail!("no picture could be decoded");
        }
        Ok(())
    }

    /// Send keyframes at least a second apart, or else just the first frame of any kind.
    fn frames(&mut self, path: &Path, display: &str, keyframes: bool) -> Result<usize> {
        let mut command = Command::new(proc::need("ffmpeg", "video")?);
        // The times are printed by `showinfo`, which needs this log level.
        command.args(["-nostdin", "-hide_banner", "-nostats", "-v", "info"]);
        if keyframes {
            command.args(["-skip_frame", "nokey"]);
        }
        command.arg("-i").arg(input(path)).args(["-map", "0:V:0"]);
        if !keyframes {
            command.args(["-frames:v", "1"]);
        }
        let filter = "select='isnan(prev_selected_t)+gte(t-prev_selected_t,1)',scale=iw*sar:ih,setsar=1,\
                      scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease,showinfo";
        command.args(["-vf", filter, "-fps_mode", "passthrough", "-c:v", "ppm", "-f", "image2pipe", "-"]);

        let (sender, times) = mpsc::channel();
        let mut stream = Stream::start_with_stderr(&mut command, move |line| {
            if let Some((_, rest)) = line.split_once(" pts_time:") {
                let time = rest.split_whitespace().next().and_then(|t| t.parse::<f64>().ok());
                let _ = sender.send(time);
            }
            !line.contains("showinfo")
        })?;
        let mut count = 0;
        let mut second = 0;
        while let Some(frame) = read_ppm(&mut stream.stdout)? {
            // The time is always printed before the frame is written.
            if let Ok(Some(time)) = times.recv() {
                second = time.max(0.0) as u64;
            }
            self.image(display, second, Unit::Second, String::new(), frame)?;
            count += 1;
        }
        let ended = stream.finish();
        if count > 0 {
            self.tolerate(display, ended)?;
        } else if !keyframes {
            ended?;
        }
        Ok(count)
    }
}

/// The next picture of a stream of binary PPMs as written by ffmpeg.
fn read_ppm(from: &mut impl BufRead) -> Result<Option<RgbImage>> {
    let mut header = String::new();
    for _ in 0..3 {
        let mut line = Vec::new();
        from.take(64).read_until(b'\n', &mut line)?;
        header.push_str(&String::from_utf8_lossy(&line));
    }
    if header.is_empty() {
        return Ok(None);
    }
    let fields: Vec<_> = header.split_whitespace().collect();
    let ["P6", width, height, "255"] = fields[..] else { bail!("unexpected output from ffmpeg") };
    let (width, height): (u32, u32) = (width.parse()?, height.parse()?);
    ensure!(width <= 1 << 14 && height <= 1 << 14, "unexpected output from ffmpeg");
    let mut data = vec![0; width as usize * height as usize * 3];
    if from.read_exact(&mut data).is_err() {
        return Ok(None);
    }
    Ok(RgbImage::from_raw(width, height, data))
}

/// Start time and text of every cue.
fn parse_vtt(text: &str) -> Vec<(f64, String)> {
    let mut cues: Vec<(f64, String)> = Vec::new();
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        let Some(start) = line.split_once("-->").and_then(|(start, _)| timestamp(start.trim())) else { continue };
        let mut words = Vec::new();
        while let Some(line) = lines.next_if(|l| !l.trim().is_empty()) {
            words.push(clean_cue(line));
        }
        cues.push((start, words.join(" ").trim().to_string()));
    }
    cues
}

fn timestamp(text: &str) -> Option<f64> {
    text.split(':').try_fold(0.0, |total, part| Some(total * 60.0 + part.replace(',', ".").parse::<f64>().ok()?))
}

/// Remove `<i>` and `{\an8}` markup.
fn clean_cue(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(open) = rest.find(['<', '{']) {
        out.push_str(&rest[..open]);
        let close = if rest[open..].starts_with('<') { '>' } else { '}' };
        rest = rest[open..].find(close).map_or("", |i| &rest[open + i + 1..]);
    }
    out.push_str(rest);
    html_escape::decode_html_entities(&out).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Join short cues that follow each other closely.
fn join_cues(cues: Vec<(f64, String)>) -> Vec<(u64, String)> {
    let mut out: Vec<(u64, String)> = Vec::new();
    let mut previous = f64::NEG_INFINITY;
    // Styled and scrolling subtitles repeat the same words over and over.
    let mut recent: VecDeque<String> = VecDeque::new();
    for (start, text) in cues {
        if text.is_empty() || recent.contains(&text) && start - previous < 2.0 {
            continue;
        }
        recent.push_back(text.clone());
        if recent.len() > 3 {
            recent.pop_front();
        }
        match out.last_mut() {
            Some((_, joined)) if start - previous < CUE_GAP && joined.len() + text.len() < CUE_TARGET => {
                joined.push(' ');
                joined.push_str(&text);
            }
            _ => out.push((start.max(0.0) as u64, text)),
        }
        previous = start;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cues_are_cleaned_and_joined() {
        let vtt = "WEBVTT\n\n00:01.500 --> 00:02.000\n<i>Hello</i>\n{\\an8}there &amp; you\n\n\
                   00:03.000 --> 00:04.000\nagain\n\n01:00:00.000 --> 01:00:01.000\nmuch later\n";
        let cues = parse_vtt(vtt);
        assert_eq!(cues[0], (1.5, "Hello there & you".into()));
        assert_eq!(join_cues(cues), vec![(1, "Hello there & you again".into()), (3600, "much later".into())]);
    }

    #[test]
    fn splits_in_the_pause() {
        let mut samples = vec![0.5f32; MAX_SEGMENT];
        let pause = 27 * RATE;
        samples[pause..pause + RATE / 2].fill(0.0);
        let cut = quietest(&samples);
        assert!((pause..pause + RATE / 2).contains(&cut), "{cut}");
    }

    #[test]
    fn transcripts_accumulate() {
        let mut transcript = Transcript::default();
        let words = "word ".repeat(100);
        assert_eq!(transcript.push(0, &words), None);
        assert_eq!(transcript.push(30, &words), None);
        let (start, text) = transcript.push(60, &words).unwrap();
        assert_eq!((start, text.len()), (0, 1499));
        let mut other = Transcript { text: transcript.text.clone(), start: transcript.start, fresh: transcript.fresh };
        assert!(transcript.finish().is_none(), "the overlap alone is not worth sending");
        assert_eq!(other.push(90, "the end"), None);
        let (start, text) = other.finish().unwrap();
        assert!(start == 60 && text.ends_with("word the end"));
    }
}
