//! Running external programs without letting them hang, prompt, or hide their errors.

use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_encode};
use tempfile::TempDir;

const STDERR_TAIL: usize = 2000;
/// Longest line of stderr handled in one piece.
const MAX_LINE: u64 = 64 * 1024;
/// Most that [`run`] accepts on standard output.
const MAX_OUTPUT: u64 = 256 << 20;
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

/// Set from outside to stop an extraction.
#[derive(Clone, Default)]
pub struct Cancel(pub Option<Arc<AtomicBool>>);

impl Cancel {
    pub fn is_set(&self) -> bool {
        self.0.as_ref().is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub fn check(&self) -> Result<()> {
        if self.is_set() { bail!("cancelled") } else { Ok(()) }
    }
}

/// What a thread that reads a pipe has collected, handed over when the pipe is closed.
struct Collected(Receiver<Vec<u8>>);

impl Collected {
    fn take(self) -> Vec<u8> {
        // Closed as soon as the process group is dead, unless something has left the group.
        self.0.recv_timeout(Duration::from_secs(5)).unwrap_or_default()
    }
}

/// Read all of standard output, up to a little more than [`MAX_OUTPUT`].
fn collect_output(from: ChildStdout) -> Collected {
    let (sender, receiver) = channel();
    std::thread::spawn(move || {
        let mut all = Vec::new();
        // Whoever writes more finds the pipe closed.
        let _ = from.take(MAX_OUTPUT + 1).read_to_end(&mut all);
        let _ = sender.send(all);
    });
    Collected(receiver)
}

/// Read stderr, remembering the end of it. `line` sees every line and tells whether to keep it.
fn collect_errors(from: ChildStderr, mut line: impl FnMut(&str) -> bool + Send + 'static) -> Collected {
    let (sender, receiver) = channel();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(from);
        let (mut kept, mut buf) = (Vec::new(), Vec::new());
        while (&mut reader).take(MAX_LINE).read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
            if line(&String::from_utf8_lossy(&buf)) {
                kept.extend_from_slice(&buf);
            }
            buf.clear();
            if kept.len() > 1 << 20 {
                kept.drain(..kept.len() - (1 << 19));
            }
        }
        let _ = sender.send(kept);
    });
    Collected(receiver)
}

/// Start a program without a terminal, network or anything to leave behind. The directory is its
/// `TMPDIR` and must be kept until it has ended.
///
/// On Linux it is also killed when the calling *thread* ends, so that thread must see it through;
/// everything in this module does.
fn spawn(command: &mut Command) -> Result<(Child, TempDir)> {
    let temp = tempfile::Builder::new().prefix("wolfe-tmp-").tempdir()?;
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Its own process group, so that wrapper scripts (soffice) are killed with their children.
        command.process_group(0);
        #[cfg(target_os = "linux")]
        {
            let parent = std::process::id() as i32;
            // SAFETY: only async-signal-safe system calls between fork and exec.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    // The parent may have died before the call above.
                    if libc::getppid() != parent {
                        libc::_exit(1);
                    }
                    Ok(())
                });
            }
        }
    }
    // Documents can link to pictures and style sheets on the web. Fetching them would tell their
    // author who opened the document and when, so send every request to a proxy that is not there.
    for name in ["http_proxy", "https_proxy", "ftp_proxy", "all_proxy"] {
        command.env(name, NO_PROXY_HERE).env(name.to_uppercase(), NO_PROXY_HERE);
    }
    let child = command
        .env_remove("no_proxy")
        .env_remove("NO_PROXY")
        // The desktop's file service opens smb:// and ftp:// on behalf of anyone who asks.
        .env("GIO_USE_VFS", "local")
        .env("DBUS_SESSION_BUS_ADDRESS", "disabled:")
        .env("TMPDIR", temp.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting {}", command.get_program().to_string_lossy()))?;
    Ok((child, temp))
}

/// Whether the child has ended, without reaping it: until then its process group id stays valid.
fn has_ended(child: &mut Child) -> io::Result<bool> {
    #[cfg(unix)]
    {
        // SAFETY: `info` is valid for writing, and all zeros is a valid value for it.
        unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let options = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
            if libc::waitid(libc::P_PID, child.id() as libc::id_t, &mut info, options) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(info.si_pid() != 0)
        }
    }
    #[cfg(not(unix))]
    child.try_wait().map(|status| status.is_some())
}

/// Kill whatever is left of the process group and reap the child. Call it only once.
fn end(child: &mut Child) -> io::Result<ExitStatus> {
    // SAFETY: plain system call. The child has not been reaped yet, so the group id is still its own.
    #[cfg(unix)]
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL);
    }
    #[cfg(not(unix))]
    let _ = child.kill();
    let status = child.wait();
    // The others are dying too, but may still be writing to directories about to be deleted.
    #[cfg(unix)]
    for _ in 0..100 {
        // SAFETY: signal 0 only asks whether the group still exists.
        if unsafe { libc::kill(-(child.id() as i32), 0) } != 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    status
}

/// Wait until the child has ended by itself.
fn wait(child: &mut Child, mut watch: impl FnMut() -> Result<()>) -> Result<()> {
    let mut pause = Duration::from_millis(2);
    while !has_ended(child)? {
        watch()?;
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(100));
    }
    Ok(())
}

fn name_of(command: &Command) -> String {
    Path::new(command.get_program()).file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// Regular files below `dir`, sorted. Links are left out: they could point anywhere.
pub fn files_in(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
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

/// A `watch` for [`run_watched`] that stops programs filling `out` and their temporary directory
/// with more than `limit` bytes.
pub fn at_most(limit: u64, out: &Path) -> impl FnMut(&Path) -> Result<()> {
    let out = out.to_path_buf();
    let mut checked = Instant::now();
    move |temp| {
        if checked.elapsed() > Duration::from_millis(300) {
            let files = files_in(&out).into_iter().chain(files_in(temp));
            let size: u64 = files.filter_map(|p| Some(p.symlink_metadata().ok()?.len())).sum();
            if size > limit {
                bail!("it expands to more than the permitted {limit} bytes");
            }
            checked = Instant::now();
        }
        Ok(())
    }
}

pub struct Output {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Run to completion. Fails if it exits with an error, takes longer than `timeout`, is cancelled, or
/// `watch` (called a few times a second with the program's `TMPDIR`) returns an error.
pub fn run_watched(
    command: &mut Command,
    timeout: Duration,
    cancel: &Cancel,
    mut watch: impl FnMut(&Path) -> Result<()>,
) -> Result<Output> {
    cancel.check()?;
    let name = name_of(command);
    let (mut child, temp) = spawn(command)?;
    let stdout = collect_output(child.stdout.take().unwrap());
    let stderr = collect_errors(child.stderr.take().unwrap(), |_| true);
    let started = Instant::now();
    let waited = wait(&mut child, || {
        cancel.check()?;
        if started.elapsed() > timeout {
            bail!("{name} was stopped after {} s", timeout.as_secs());
        }
        watch(temp.path())
    });
    let status = end(&mut child)?;
    waited?;
    let (stdout, stderr) = (stdout.take(), stderr.take());
    if stdout.len() as u64 > MAX_OUTPUT {
        bail!("{name} produced more than {MAX_OUTPUT} bytes");
    }
    if !status.success() {
        let said = if stderr.iter().any(|b| !b.is_ascii_whitespace()) { &stderr } else { &stdout };
        bail!("{name} failed ({status}): {}", tail(said));
    }
    Ok(Output { stdout, stderr })
}

pub fn run(command: &mut Command, timeout: Duration, cancel: &Cancel) -> Result<Output> {
    run_watched(command, timeout, cancel, |_| Ok(()))
}

/// The output of a running program. Reading fails when nothing has come for `patience`, or on
/// cancellation; the time spent between reads does not count.
pub struct Patient {
    stdout: ChildStdout,
    cancel: Cancel,
    patience: Duration,
}

impl Read for Patient {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let started = Instant::now();
            loop {
                if self.cancel.is_set() {
                    return Err(io::Error::other("cancelled"));
                }
                let mut fd = libc::pollfd { fd: self.stdout.as_raw_fd(), events: libc::POLLIN, revents: 0 };
                // SAFETY: one valid descriptor, which `stdout` keeps open.
                if unsafe { libc::poll(&mut fd, 1, 100) } > 0 {
                    break;
                }
                if started.elapsed() > self.patience {
                    let message = format!("the program has been silent for {} s", self.patience.as_secs());
                    return Err(io::Error::new(io::ErrorKind::TimedOut, message));
                }
            }
        }
        self.stdout.read(buf)
    }
}

/// A program whose output is read while it runs. Killed when dropped.
pub struct Stream {
    name: String,
    child: Child,
    ended: bool,
    pub stdout: BufReader<Patient>,
    stderr: Option<Collected>,
    _temp: TempDir,
}

impl Stream {
    /// Every line of stderr is handed to `line` (on another thread), which returns whether the line
    /// may be part of an error message.
    pub fn start(
        command: &mut Command,
        cancel: &Cancel,
        patience: Duration,
        line: impl FnMut(&str) -> bool + Send + 'static,
    ) -> Result<Self> {
        cancel.check()?;
        let (mut child, temp) = spawn(command)?;
        let stderr = Some(collect_errors(child.stderr.take().unwrap(), line));
        let stdout = Patient { stdout: child.stdout.take().unwrap(), cancel: cancel.clone(), patience };
        let stdout = BufReader::with_capacity(1 << 16, stdout);
        Ok(Self { name: name_of(command), child, ended: false, stdout, stderr, _temp: temp })
    }

    /// Wait for the end; an error if the program reported one. Only after reading everything.
    pub fn finish(mut self) -> Result<()> {
        let started = Instant::now();
        let (cancel, patience) = (self.stdout.get_ref().cancel.clone(), self.stdout.get_ref().patience);
        wait(&mut self.child, || {
            cancel.check()?;
            if started.elapsed() > patience {
                bail!("{} does not end", self.name);
            }
            Ok(())
        })?;
        self.ended = true;
        let status = end(&mut self.child)?;
        if !status.success() {
            let stderr = self.stderr.take().map(Collected::take).unwrap_or_default();
            bail!("{} failed ({status}): {}", self.name, tail(&stderr));
        }
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.ended {
            let _ = end(&mut self.child);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(60);

    fn sh(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    fn cancel_after(delay: Duration) -> Cancel {
        let flag = Arc::new(AtomicBool::new(false));
        let cancel = Cancel(Some(flag.clone()));
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            flag.store(true, Ordering::Relaxed);
        });
        cancel
    }

    #[test]
    fn kills_whole_group_on_timeout() {
        let started = Instant::now();
        let limit = Duration::from_millis(200);
        let err = run(&mut sh("sleep 30 & wait"), limit, &Cancel::default()).err().unwrap();
        assert!(err.to_string().contains("stopped after"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn reports_stderr() {
        let err = run(&mut sh("echo broken >&2; exit 3"), LONG, &Cancel::default()).err().unwrap();
        assert!(err.to_string().contains("broken"), "{err}");
    }

    #[test]
    fn a_child_left_behind_does_not_block() {
        // It keeps the pipes open after its parent has ended.
        let started = Instant::now();
        let output = run(&mut sh("sleep 30 & echo done"), LONG, &Cancel::default()).unwrap();
        assert_eq!(output.stdout, b"done\n");
        assert!(started.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn cancelling_kills() {
        let started = Instant::now();
        let cancel = cancel_after(Duration::from_millis(100));
        assert_eq!(run(&mut sh("sleep 30"), LONG, &cancel).err().unwrap().to_string(), "cancelled");
        let cancel = cancel_after(Duration::from_millis(100));
        let mut stream = Stream::start(&mut sh("echo x; sleep 30"), &cancel, LONG, |_| true).unwrap();
        assert!(stream.stdout.read_to_end(&mut Vec::new()).is_err());
        drop(stream);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn silence_ends_a_stream() {
        let patience = Duration::from_millis(300);
        let mut stream = Stream::start(&mut sh("echo x; sleep 30"), &Cancel::default(), patience, |_| true).unwrap();
        let mut heard = Vec::new();
        let error = stream.stdout.read_to_end(&mut heard).unwrap_err();
        assert_eq!((heard.as_slice(), error.kind()), (&b"x\n"[..], io::ErrorKind::TimedOut));
    }

    #[test]
    fn temporary_files_are_removed() {
        let output = run(&mut sh("mktemp"), LONG, &Cancel::default()).unwrap();
        let path = String::from_utf8(output.stdout).unwrap();
        assert!(path.contains("wolfe-tmp-") && !Path::new(path.trim()).exists(), "{path}");
    }

    #[test]
    fn output_is_limited() {
        let dir = tempfile::tempdir().unwrap();
        let mut command = sh("exec cat /dev/zero > \"$0/big\"");
        command.arg(dir.path());
        let err = run_watched(&mut command, LONG, &Cancel::default(), at_most(1 << 20, dir.path())).err().unwrap();
        assert!(err.to_string().contains("more than"), "{err}");
    }

    /// The helper that the next test runs in a process of its own.
    #[test]
    fn helper_that_waits() {
        if std::env::var_os("WOLFE_TEST_HELPER").is_some() {
            let _ = run(&mut sh("echo $$ > \"$WOLFE_TEST_HELPER\"; exec sleep 60"), LONG, &Cancel::default());
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn children_die_with_us() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("pid");
        let mut helper = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "proc::tests::helper_that_waits"])
            .env("WOLFE_TEST_HELPER", &file)
            .env("TMPDIR", dir.path())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let started = Instant::now();
        let pid = loop {
            match std::fs::read_to_string(&file) {
                Ok(pid) if pid.ends_with('\n') => break pid.trim().to_string(),
                _ => assert!(started.elapsed() < Duration::from_secs(20)),
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        helper.kill().unwrap();
        helper.wait().unwrap();
        // Gone, or a zombie until whoever inherited it takes notice.
        let alive = || std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z "));
        let started = Instant::now();
        while alive() {
            assert!(started.elapsed() < Duration::from_secs(5), "still running");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
