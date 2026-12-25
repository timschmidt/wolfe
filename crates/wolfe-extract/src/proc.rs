//! Running external programs without letting them hang, prompt, or hide their errors.

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_encode};

const STDERR_TAIL: usize = 2000;
/// The discard port, where nothing listens.
const NO_PROXY_HERE: &str = "http://127.0.0.1:9";

/// Find a program on `PATH`.
pub fn find(name: &str) -> Option<PathBuf> {
    let name = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?).map(|dir| dir.join(&name)).find(|p| p.is_file())
}

/// Find a program or explain what it is needed for.
pub fn need(name: &str, purpose: &str) -> Result<PathBuf> {
    find(name).ok_or_else(|| anyhow!("`{name}` is needed for {purpose} but was not found on PATH"))
}

/// `path` for use in a `file:` URL.
pub fn url_path(path: &Path) -> String {
    const SAFE: AsciiSet = NON_ALPHANUMERIC.remove(b'/').remove(b'.').remove(b'-').remove(b'_');
    percent_encode(path.as_os_str().as_encoded_bytes(), &SAFE).to_string()
}

/// Keep the end of `text`, where programs say what went wrong.
fn tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let text = text.trim();
    let mut from = text.len().saturating_sub(STDERR_TAIL);
    while !text.is_char_boundary(from) {
        from += 1;
    }
    text[from..].to_string()
}

/// Read to the end, remembering only the last few kilobytes (or everything, if `all`).
fn collect(mut from: impl Read + Send + 'static, all: bool) -> JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut kept = Vec::new();
        let mut buf = [0u8; 8192];
        while let Ok(n) = from.read(&mut buf) {
            if n == 0 {
                break;
            }
            kept.extend_from_slice(&buf[..n]);
            if !all && kept.len() > 4 * STDERR_TAIL {
                kept.drain(..kept.len() - 2 * STDERR_TAIL);
            }
        }
        kept
    })
}

fn spawn(command: &mut Command) -> Result<Child> {
    // Its own process group, so that wrapper scripts (soffice) are killed with their children.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    // Documents can link to pictures and style sheets on the web. Fetching them would tell their
    // author who opened the document and when, so send every request to a proxy that is not there.
    for name in ["http_proxy", "https_proxy", "ftp_proxy", "all_proxy"] {
        command.env(name, NO_PROXY_HERE).env(name.to_uppercase(), NO_PROXY_HERE);
    }
    command
        .env_remove("no_proxy")
        .env_remove("NO_PROXY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting {}", command.get_program().to_string_lossy()))
}

fn kill(child: &mut Child) {
    // SAFETY: plain syscall. The child has not been reaped yet, so its group id is still its own.
    #[cfg(unix)]
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL);
    }
    #[cfg(not(unix))]
    let _ = child.kill();
    let _ = child.wait();
}

fn name_of(command: &Command) -> String {
    Path::new(command.get_program()).file_name().unwrap_or_default().to_string_lossy().into_owned()
}

pub struct Output {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Run to completion. Fails if it exits with an error, takes longer than `timeout`, or `watch`
/// (called a few times a second) returns an error.
pub fn run_watched(command: &mut Command, timeout: Duration, mut watch: impl FnMut() -> Result<()>) -> Result<Output> {
    let name = name_of(command);
    let mut child = spawn(command)?;
    let stdout = collect(child.stdout.take().unwrap(), true);
    let stderr = collect(child.stderr.take().unwrap(), true);
    let started = Instant::now();
    let mut pause = Duration::from_millis(2);
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if started.elapsed() > timeout {
            kill(&mut child);
            bail!("{name} was stopped after {} s", timeout.as_secs());
        }
        if let Err(e) = watch() {
            kill(&mut child);
            return Err(e);
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(100));
    };
    let stdout = stdout.join().unwrap_or_default();
    let stderr = stderr.join().unwrap_or_default();
    if !status.success() {
        let said = if stderr.iter().any(|b| !b.is_ascii_whitespace()) { &stderr } else { &stdout };
        bail!("{name} failed ({status}): {}", tail(said));
    }
    Ok(Output { stdout, stderr })
}

pub fn run(command: &mut Command, timeout: Duration) -> Result<Output> {
    run_watched(command, timeout, || Ok(()))
}

/// A program whose output is read while it runs. Killed when dropped.
pub struct Stream {
    name: String,
    child: Child,
    pub stdout: BufReader<ChildStdout>,
    stderr: Option<JoinHandle<Vec<u8>>>,
}

impl Stream {
    pub fn start(command: &mut Command) -> Result<Self> {
        let mut child = spawn(command)?;
        let stderr = collect(child.stderr.take().unwrap(), false);
        Self::build(command, child, Some(stderr))
    }

    /// Like [`Stream::start`], but hand every stderr line to `line` (on another thread), which returns
    /// whether the line may be part of an error message.
    pub fn start_with_stderr(command: &mut Command, mut line: impl FnMut(&str) -> bool + Send + 'static) -> Result<Self> {
        let mut child = spawn(command)?;
        let stderr = child.stderr.take().unwrap();
        let handle = std::thread::spawn(move || {
            use std::io::BufRead;
            let mut reader = BufReader::new(stderr);
            let (mut kept, mut buf) = (Vec::new(), Vec::new());
            while reader.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
                if line(&String::from_utf8_lossy(&buf)) {
                    kept.extend_from_slice(&buf);
                }
                buf.clear();
                if kept.len() > 4 * STDERR_TAIL {
                    kept.drain(..kept.len() - 2 * STDERR_TAIL);
                }
            }
            kept
        });
        Self::build(command, child, Some(handle))
    }

    fn build(command: &Command, mut child: Child, stderr: Option<JoinHandle<Vec<u8>>>) -> Result<Self> {
        let stdout = BufReader::with_capacity(1 << 16, child.stdout.take().unwrap());
        Ok(Self { name: name_of(command), child, stdout, stderr })
    }

    /// Wait for the end; an error if the program reported one.
    pub fn finish(mut self) -> Result<()> {
        let status = self.child.wait()?;
        let stderr = self.stderr.take().and_then(|h| h.join().ok()).unwrap_or_default();
        if !status.success() {
            bail!("{} failed ({status}): {}", self.name, tail(&stderr));
        }
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            kill(&mut self.child);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kills_whole_group_on_timeout() {
        let started = Instant::now();
        let err = run(Command::new("sh").args(["-c", "sleep 30 & wait"]), Duration::from_millis(200)).err().unwrap();
        assert!(err.to_string().contains("stopped after"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn reports_stderr() {
        let err = run(Command::new("sh").args(["-c", "echo broken >&2; exit 3"]), Duration::from_secs(5)).err().unwrap();
        assert!(err.to_string().contains("broken"), "{err}");
    }
}
