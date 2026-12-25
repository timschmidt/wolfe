//! Files in, index records out.
//!
//! Several threads extract files and prepare their pieces; one thread embeds them in batches; one
//! task writes finished files to the index. Every stage is bounded, so memory use does not depend
//! on how much is being ingested.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::Metadata;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, anyhow, bail};
use embeddinggemma2::PreparedInput;
use serde::Serialize;
use tokio::sync::mpsc;
use wolfe_extract::{Extractor, Item, Outcome, Sink};

use crate::engine::{Engine, EngineSlot};
use crate::ignore::{IgnoreRules, collect_files};
use crate::search::format_time;
use crate::store::{FileInfo, Record, Store};

/// Most pieces embedded in one go.
const EMBED_BATCH: usize = 64;
/// Records are written once this many have gathered, or after [`WRITE_INTERVAL`].
const WRITE_BATCH: usize = 1024;
const WRITE_INTERVAL: Duration = Duration::from_secs(5);
/// Problems kept for reporting; the counters keep counting beyond it.
const MAX_MESSAGES: usize = 100;

#[derive(Debug, Clone)]
pub struct IngestOptions {
    /// Process files again even if their size and modification time have not changed.
    pub reindex: bool,
    /// Forget indexed files below the root that no longer exist.
    pub prune: bool,
    /// Files extracted at the same time.
    pub workers: usize,
}

impl Default for IngestOptions {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        Self { reindex: false, prune: false, workers: (cores / 2).clamp(1, 8) }
    }
}

/// Counters that can be watched, and a switch to stop, while an ingest runs.
#[derive(Default)]
pub struct Progress {
    verbose: bool,
    total: AtomicUsize,
    indexed: AtomicUsize,
    unchanged: AtomicUsize,
    unsupported: AtomicUsize,
    failed: AtomicUsize,
    warnings: AtomicUsize,
    records: AtomicUsize,
    removed: AtomicUsize,
    current: Mutex<String>,
    messages: Mutex<Vec<String>>,
    cancelled: AtomicBool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, rmcp::schemars::JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
pub struct Summary {
    /// Files found.
    pub files: usize,
    /// Files newly indexed or indexed again.
    pub indexed: usize,
    /// Files skipped because they have not changed since they were last indexed.
    pub unchanged: usize,
    /// Files in a format that cannot be read.
    pub unsupported: usize,
    /// Files that could not be processed; earlier index entries for them are kept.
    pub failed: usize,
    /// Problems with parts of files that were otherwise indexed.
    pub warnings: usize,
    /// Records written.
    pub records: usize,
    /// Files removed from the index because they no longer exist.
    pub removed: usize,
}

impl Progress {
    /// Prints each file and problem to stderr.
    pub fn verbose() -> Self {
        Self { verbose: true, ..Default::default() }
    }

    pub fn summary(&self) -> Summary {
        Summary {
            files: self.total.load(Relaxed),
            indexed: self.indexed.load(Relaxed),
            unchanged: self.unchanged.load(Relaxed),
            unsupported: self.unsupported.load(Relaxed),
            failed: self.failed.load(Relaxed),
            warnings: self.warnings.load(Relaxed),
            records: self.records.load(Relaxed),
            removed: self.removed.load(Relaxed),
        }
    }

    pub fn current(&self) -> String {
        self.current.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn messages(&self) -> Vec<String> {
        self.messages.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Stop soon. Files already finished stay in the index.
    pub fn cancel(&self) {
        self.cancelled.store(true, Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Relaxed)
    }

    /// Note a problem that does not concern a particular file.
    pub fn report(&self, message: String) {
        self.warn(message);
    }

    fn message(&self, message: String) {
        if self.verbose {
            eprintln!("{message}");
        }
        let mut messages = self.messages.lock().unwrap_or_else(PoisonError::into_inner);
        if messages.len() < MAX_MESSAGES {
            messages.push(message);
        }
    }

    fn warn(&self, message: String) {
        self.warnings.fetch_add(1, Relaxed);
        self.message(message);
    }
}

/// Bring the index up to date with `root`, a file or directory.
pub async fn ingest_tree(
    store: &Store,
    engine: &Arc<EngineSlot>,
    root: &Path,
    rules: &IgnoreRules,
    options: &IngestOptions,
    progress: &Arc<Progress>,
) -> Result<()> {
    let mut rules = rules.clone();
    rules.add_path(store.path().to_path_buf());
    let files = {
        let (root, progress) = (root.to_path_buf(), progress.clone());
        tokio::task::spawn_blocking(move || collect_files(&root, &rules, |problem| progress.warn(problem))).await??
    };
    let known = store.files_on_disk(path_str(root)?).await?;
    if options.prune {
        let found: HashSet<&str> = files.iter().filter_map(|f| f.to_str()).collect();
        for path in known.keys().filter(|p| !found.contains(p.as_str()) && !Path::new(p).exists()) {
            store.remove(path).await?;
            progress.removed.fetch_add(1, Relaxed);
        }
    }
    ingest_files(store, engine, files, known, options, progress).await
}

/// Index `files`. `known` is what the index already holds about them.
pub async fn ingest_files(
    store: &Store,
    engine: &Arc<EngineSlot>,
    files: Vec<PathBuf>,
    known: BTreeMap<String, FileInfo>,
    options: &IngestOptions,
    progress: &Arc<Progress>,
) -> Result<()> {
    progress.total.fetch_add(files.len(), Relaxed);
    let mut sources = Vec::new();
    for path in files {
        match Source::new(&path, &known) {
            Ok(source) if source.unchanged && !options.reindex => {
                progress.unchanged.fetch_add(1, Relaxed);
            }
            Ok(source) => sources.push(source),
            Err(err) => {
                progress.failed.fetch_add(1, Relaxed);
                progress.message(format!("{}: {err:#}", path.display()));
            }
        }
    }
    if sources.is_empty() {
        return Ok(());
    }

    let (writes, mut finished) = mpsc::channel::<Write>(16);
    let pipeline = {
        let (engine, progress, workers) = (engine.clone(), progress.clone(), options.workers);
        tokio::task::spawn_blocking(move || {
            let engine = engine.get()?;
            run_pipeline(&engine, &sources, workers, &progress, &writes)
        })
    };

    // Write in batches: every write is a new version of the table with its own files.
    let mut replaced = Vec::new();
    let mut records = Vec::new();
    let mut last_write = Instant::now();
    let mut result = Ok(());
    while let Some(write) = finished.recv().await {
        replaced.extend(write.replaces);
        records.extend(write.records);
        if records.len() >= WRITE_BATCH || last_write.elapsed() >= WRITE_INTERVAL {
            result = flush(store, &mut replaced, &mut records, progress).await;
            last_write = Instant::now();
            if result.is_err() {
                // Dropping the receiver stops the pipeline.
                break;
            }
        }
    }
    drop(finished);
    let pipeline = pipeline.await.context("the ingest pipeline panicked")?;
    result?;
    // Also after an error or cancellation: these files are complete.
    flush(store, &mut replaced, &mut records, progress).await?;
    pipeline?;
    store.compact().await
}

async fn flush(store: &Store, replaced: &mut Vec<String>, records: &mut Vec<Record>, progress: &Progress) -> Result<()> {
    if !replaced.is_empty() || !records.is_empty() {
        store.replace(replaced, records).await.context("writing to the index")?;
        progress.records.fetch_add(records.len(), Relaxed);
        replaced.clear();
        records.clear();
    }
    Ok(())
}

/// Paths are stored as text, so files whose names are not UTF-8 cannot be indexed.
fn path_str(path: &Path) -> Result<&str> {
    path.to_str().context("the path is not valid UTF-8")
}

struct Source {
    path: PathBuf,
    name: String,
    size: u64,
    modified: String,
    in_index: bool,
    unchanged: bool,
}

impl Source {
    fn new(path: &Path, known: &BTreeMap<String, FileInfo>) -> Result<Self> {
        let name = path_str(path)?.to_string();
        let meta: Metadata = std::fs::metadata(path)?;
        let modified = format_time(meta.modified().unwrap_or(SystemTime::UNIX_EPOCH).into());
        let info = known.get(&name);
        Ok(Self {
            path: path.to_path_buf(),
            size: meta.len(),
            in_index: info.is_some(),
            unchanged: info.is_some_and(|i| i.size_bytes == meta.len() && i.modified_at == modified),
            modified,
            name,
        })
    }
}

/// Finished work for the index.
struct Write {
    /// Set on a file's first write if older records have to go.
    replaces: Option<String>,
    records: Vec<Record>,
}

/// From the extraction threads to the embedding thread. Messages about one file are in order.
enum Message {
    Piece { file: usize, record: Record, input: PreparedInput },
    Done { file: usize, result: Result<Outcome> },
}

fn run_pipeline(
    engine: &Engine,
    sources: &[Source],
    workers: usize,
    progress: &Progress,
    writes: &mpsc::Sender<Write>,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    let extractor = engine.extractor();
    let (sender, receiver) = sync_channel(EMBED_BATCH);
    std::thread::scope(|scope| {
        for _ in 0..workers.clamp(1, sources.len()) {
            let (sender, next, extractor) = (sender.clone(), &next, &extractor);
            scope.spawn(move || extract_files(engine, extractor, sources, next, progress, &sender));
        }
        drop(sender);
        // Returning drops the receiver, which makes the extraction threads stop.
        embed_pieces(engine, sources, progress, receiver, writes)
    })
}

fn extract_files(
    engine: &Engine,
    extractor: &Extractor,
    sources: &[Source],
    next: &AtomicUsize,
    progress: &Progress,
    sender: &SyncSender<Message>,
) {
    loop {
        let file = next.fetch_add(1, Relaxed);
        let Some(source) = sources.get(file) else { return };
        if progress.is_cancelled() {
            return;
        }
        if progress.verbose {
            eprintln!("ingest {}/{}: {}", file + 1, sources.len(), source.name);
        }
        *progress.current.lock().unwrap_or_else(PoisonError::into_inner) = source.name.clone();
        let mut sink = PieceSink { engine, source, file, progress, sender, chunks: HashMap::new() };
        // A malformed file must not take the whole ingest down with it.
        let result = catch_unwind(AssertUnwindSafe(|| extractor.extract(&source.path, &mut sink)))
            .unwrap_or_else(|_| Err(anyhow!("the file made its decoder panic")));
        if sender.send(Message::Done { file, result }).is_err() {
            return;
        }
    }
}

struct PieceSink<'a> {
    engine: &'a Engine,
    source: &'a Source,
    file: usize,
    progress: &'a Progress,
    sender: &'a SyncSender<Message>,
    /// Records so far for each (virtual) path.
    chunks: HashMap<String, u32>,
}

impl Sink for PieceSink<'_> {
    fn item(&mut self, item: Item) -> Result<()> {
        if self.progress.is_cancelled() {
            bail!("cancelled");
        }
        let input = match self.engine.prepare(&item) {
            Ok(input) => input,
            Err(err) => {
                self.warn(&item.path, format!("{err:#}"));
                return Ok(());
            }
        };
        let next = self.chunks.entry(item.path.clone()).or_default();
        let chunk = *next;
        *next += 1;
        let record = Record {
            source_path: self.source.name.clone(),
            path: item.path,
            modality: item.modality.as_str(),
            chunk,
            offset: item.offset,
            unit: item.unit.as_str(),
            plaintext: item.plaintext,
            size_bytes: self.source.size,
            modified_at: self.source.modified.clone(),
            embedding: Vec::new(),
        };
        self.sender.send(Message::Piece { file: self.file, record, input }).map_err(|_| anyhow!("cancelled"))
    }

    fn warn(&mut self, path: &str, message: String) {
        self.progress.warn(format!("{path}: {message}"));
    }
}

/// What has been embedded of a file but not handed to the writer.
#[derive(Default)]
struct Pending {
    records: Vec<Record>,
    partly_written: bool,
}

fn embed_pieces(
    engine: &Engine,
    sources: &[Source],
    progress: &Progress,
    receiver: Receiver<Message>,
    writes: &mpsc::Sender<Write>,
) -> Result<()> {
    let mut files: HashMap<usize, Pending> = HashMap::new();
    let send = |write| writes.blocking_send(write).map_err(|_| anyhow!("the index writer stopped"));
    while let Ok(first) = receiver.recv() {
        let mut batch = vec![first];
        while batch.len() < EMBED_BATCH
            && let Ok(message) = receiver.try_recv()
        {
            batch.push(message);
        }
        let mut pieces = Vec::new();
        let mut inputs = Vec::new();
        let mut done = Vec::new();
        for message in batch {
            match message {
                Message::Piece { file, record, input } => {
                    pieces.push((file, record));
                    inputs.push(input);
                }
                Message::Done { file, result } => done.push((file, result)),
            }
        }

        for ((file, mut record), embedding) in pieces.into_iter().zip(embed_each(engine, &inputs)) {
            match embedding {
                Ok(embedding) => {
                    record.embedding = embedding;
                    files.entry(file).or_default().records.push(record);
                }
                Err(err) => progress.warn(format!("{}: {err:#}", record.path)),
            }
        }

        // A huge archive is written in parts. Without a time stamp the parts do not count as an
        // indexed file, so it is done again if the rest never arrives.
        for (&file, pending) in files.iter_mut().filter(|(_, p)| p.records.len() >= 4 * WRITE_BATCH) {
            let mut records = std::mem::take(&mut pending.records);
            records.iter_mut().for_each(|r| r.modified_at.clear());
            let source = &sources[file];
            let replaces = (source.in_index && !pending.partly_written).then(|| source.name.clone());
            pending.partly_written = true;
            send(Write { replaces, records })?;
        }

        for (file, result) in done {
            let source = &sources[file];
            let pending = files.remove(&file).unwrap_or_default();
            let replaces = (source.in_index && !pending.partly_written).then(|| source.name.clone());
            match result {
                Ok(Outcome::Extracted) => {
                    progress.indexed.fetch_add(1, Relaxed);
                    send(Write { replaces, records: pending.records })?;
                }
                Ok(Outcome::Unsupported) => {
                    progress.unsupported.fetch_add(1, Relaxed);
                    if replaces.is_some() {
                        send(Write { replaces, records: Vec::new() })?;
                    }
                }
                Err(_) if progress.is_cancelled() => {}
                Err(err) => {
                    progress.failed.fetch_add(1, Relaxed);
                    progress.message(format!("{}: {err:#}", source.name));
                }
            }
        }
    }
    Ok(())
}

/// Embed a batch; if that fails (out of GPU memory, say), one by one to find the culprit.
fn embed_each(engine: &Engine, inputs: &[PreparedInput]) -> Vec<Result<Vec<f32>>> {
    if inputs.is_empty() {
        return Vec::new();
    }
    match engine.embed(inputs) {
        Ok(vectors) if vectors.len() == inputs.len() => vectors.into_iter().map(Ok).collect(),
        _ => inputs
            .iter()
            .map(|input| {
                engine.embed(std::slice::from_ref(input))?.pop().context("the model returned no embedding")
            })
            .collect(),
    }
}
