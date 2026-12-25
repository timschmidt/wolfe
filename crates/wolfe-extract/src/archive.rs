//! Archives, handled one member at a time so that little disk space is needed.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use tempfile::TempDir;

use crate::walk::{Walk, member_path};
use crate::{Modality, proc};

/// How many members the summary names.
const LISTED: usize = 200;
const TIMEOUT: Duration = Duration::from_secs(1800);

#[derive(Default)]
struct Listing {
    names: Vec<String>,
    count: usize,
}

impl Listing {
    fn add(&mut self, name: &str) {
        self.count += 1;
        if self.names.len() < LISTED {
            self.names.push(name.replace('\\', "/").trim_start_matches("./").to_string());
        }
    }
}

/// Things operating systems leave behind.
fn is_junk(name: &str) -> bool {
    name.starts_with("__MACOSX/") || matches!(name.rsplit('/').next(), Some(".DS_Store" | "Thumbs.db" | "desktop.ini"))
}

/// Fails once more than `left` bytes have been read, so that a bomb cannot keep us busy forever.
struct Limited<R> {
    inner: R,
    left: u64,
}

impl<R: Read> Read for Limited<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.left = self
            .left
            .checked_sub(n as u64)
            .ok_or_else(|| io::Error::other("the archive expands to more than the permitted size"))?;
        Ok(n)
    }
}

impl Walk<'_> {
    pub fn archive(&mut self, path: &Path, display: &str) -> Result<()> {
        let mut file = File::open(path)?;
        let mut magic = Vec::new();
        (&mut file).take(512).read_to_end(&mut magic)?;
        file.seek(SeekFrom::Start(0))?;
        let reader = BufReader::new(file);
        let mut listing = Listing::default();
        // By content, since comics and downloads often carry the wrong extension.
        let result = if magic.starts_with(b"PK") {
            self.zip(reader, display, &mut listing)
        } else if magic.starts_with(b"7z\xbc\xaf\x27\x1c") {
            self.seven(path, display, &mut listing)
        } else if magic.starts_with(b"Rar!") {
            self.rar(path, display, &mut listing)
        } else if magic.starts_with(b"\x1f\x8b") {
            self.tar(flate2::bufread::MultiGzDecoder::new(reader), display, &mut listing)
        } else if magic.starts_with(b"BZh") {
            self.tar(bzip2::bufread::MultiBzDecoder::new(reader), display, &mut listing)
        } else if magic.starts_with(b"\xfd7zXZ\0") {
            self.tar(lzma_rust2::XzReader::new(reader, true), display, &mut listing)
        } else if magic.get(257..262) == Some(b"ustar") || display.to_lowercase().ends_with(".tar") {
            self.tar(reader, display, &mut listing)
        } else {
            Err(anyhow!("not an archive of a known kind"))
        };
        if listing.count == 0 {
            result?;
        } else {
            self.tolerate(display, result)?;
        }
        let name = display.rsplit('/').next().unwrap_or(display);
        let more = if listing.count > listing.names.len() { ", ..." } else { "" };
        let text = format!("Archive {name} with {} files: {}{more}", listing.count, listing.names.join(", "));
        // Many names may take more than one chunk.
        self.text(display, Modality::ArchiveText, 0, &text)
    }

    /// Extract one member. False once the size limit has been reached.
    fn archive_member(&mut self, display: &str, name: &str, data: &mut dyn Read) -> Result<bool> {
        match member_path(display, name) {
            Ok(inner) => self.member(&inner, |walk| walk.unpacked(&inner, data))?,
            Err(e) => self.warn(display, e),
        }
        Ok(self.budget > 0)
    }

    fn zip(&mut self, reader: BufReader<File>, display: &str, listing: &mut Listing) -> Result<()> {
        let mut zip = zip::ZipArchive::new(reader).context("damaged zip file")?;
        let mut encrypted = 0;
        for i in 0..zip.len() {
            let found = match zip.by_index_raw(i) {
                Ok(entry) if entry.is_dir() || entry.is_symlink() => continue,
                Ok(entry) => entry.name().map(|name| (name.into_owned(), entry.encrypted())),
                Err(e) => Err(e),
            };
            let (name, locked) = match found {
                Ok(found) => found,
                Err(e) => {
                    self.warn(display, format!("member {i}: {e}"));
                    continue;
                }
            };
            if is_junk(&name) {
                continue;
            }
            listing.add(&name);
            if locked {
                encrypted += 1;
                continue;
            }
            match zip.by_index(i) {
                Ok(mut entry) => {
                    if !self.archive_member(display, &name, &mut entry)? {
                        break;
                    }
                }
                Err(e) => self.warn(display, format!("{name}: {e}")),
            }
        }
        if encrypted > 0 {
            self.warn(display, format!("{encrypted} members need a password and were skipped"));
        }
        Ok(())
    }

    fn tar(&mut self, reader: impl Read, display: &str, listing: &mut Listing) -> Result<()> {
        let mut tar = tar::Archive::new(Limited { inner: reader, left: self.budget });
        for entry in tar.entries()? {
            // Nothing after a damaged header can be found.
            let mut entry = entry.context("damaged or not a tar archive")?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let name = String::from_utf8_lossy(&entry.path_bytes()).into_owned();
            if is_junk(&name) {
                continue;
            }
            listing.add(&name);
            if !self.archive_member(display, &name, &mut entry)? {
                break;
            }
        }
        Ok(())
    }

    fn seven(&mut self, path: &Path, display: &str, listing: &mut Listing) -> Result<()> {
        let mut archive = sevenz_rust2::ArchiveReader::open(path, sevenz_rust2::Password::empty())
            .map_err(|e| anyhow!("cannot open the 7z file: {e}"))?;
        // Skipped members of a solid block must be decoded too, so go by the declared total.
        let mut left = self.budget;
        let mut failure = None;
        let result = archive.for_each_entries(|entry, data| {
            let name = entry.name();
            if entry.is_directory() || is_junk(name) {
                return Ok(true);
            }
            listing.add(name);
            let step = match left.checked_sub(entry.size()) {
                None => Err(anyhow!("the archive expands to more than the permitted size")),
                Some(rest) => {
                    left = rest;
                    self.archive_member(display, name, data)
                }
            };
            match step {
                Ok(true) => {
                    io::copy(data, &mut io::sink())?;
                    Ok(true)
                }
                Ok(false) => Err(io::Error::other("the rest of the archive was skipped").into()),
                Err(e) => {
                    failure = Some(e);
                    Err(io::Error::other("stopped").into())
                }
            }
        });
        match (failure, result) {
            (Some(e), _) => Err(e),
            (None, Err(e)) => Err(anyhow!("reading the 7z file (damaged or encrypted?): {e}")),
            (None, Ok(())) => Ok(()),
        }
    }

    /// There is no free RAR decoder in Rust. Unpacked in one go, as solid archives would otherwise
    /// have to be decoded from the start for every member.
    fn rar(&mut self, path: &Path, display: &str, listing: &mut Listing) -> Result<()> {
        let dir = tempfile::Builder::new().prefix("wolfe-rar-").tempdir()?;
        let mut command;
        if let Some(unrar) = proc::find("unrar") {
            command = Command::new(unrar);
            command.args(["x", "-o+", "-p-", "-y", "-idq", "--"]).arg(path).arg(dir.path().join(""));
        } else if let Some(seven) = proc::find("7z") {
            command = Command::new(seven);
            let mut out = std::ffi::OsString::from("-o");
            out.push(dir.path());
            command.args(["x", "-y", "-p", "-bd"]).arg(out).arg("--").arg(path);
        } else {
            bail!("`unrar` or `7z` is needed for RAR archives but neither was found on PATH");
        }
        let budget = self.budget;
        let mut checked = Instant::now();
        let unpacked = proc::run_watched(&mut command, TIMEOUT, || {
            if checked.elapsed() > Duration::from_millis(500) {
                checked = Instant::now();
                let size: u64 = files_in(&dir).iter().filter_map(|p| Some(p.symlink_metadata().ok()?.len())).sum();
                if size > budget {
                    bail!("the archive expands to more than the permitted size");
                }
            }
            Ok(())
        });
        let files = files_in(&dir);
        if files.is_empty() {
            unpacked?;
            return Ok(());
        }
        self.tolerate(display, unpacked.map(|_| ()))?;
        for file in files {
            let name = file.strip_prefix(dir.path())?.to_string_lossy().into_owned();
            if !is_junk(&name) {
                listing.add(&name);
                if !self.archive_member(display, &name, &mut File::open(&file)?)? {
                    break;
                }
            }
            let _ = std::fs::remove_file(&file);
        }
        Ok(())
    }
}

/// Regular files below `dir`, sorted. Links are left out: they could point anywhere.
fn files_in(dir: &TempDir) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.path().to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => pending.push(entry.path()),
                Ok(kind) if kind.is_file() => files.push(entry.path()),
                _ => {}
            }
        }
    }
    files.sort();
    files
}
