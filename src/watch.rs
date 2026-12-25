//! Keep the index up to date while files change.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use notify::event::{EventKind, ModifyKind};
use notify::{Config, Event, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio::time::{Instant, timeout_at};

use crate::engine::EngineSlot;
use crate::ignore::{IgnoreRules, collect_files};
use crate::ingest::{IngestOptions, Progress, ingest_files, ingest_tree, is_gone};
use crate::store::Store;

/// Changes are handled once nothing has happened for this long...
const QUIET: Duration = Duration::from_millis(750);
/// ...or, while changes keep coming, at least this often.
const MAX_WAIT: Duration = Duration::from_secs(10);
/// How often to look for cancellation when nothing changes.
const IDLE: Duration = Duration::from_millis(500);
/// With more changes than this, going through the whole tree is faster.
const MANY_PATHS: usize = 300;
/// Attempts to handle the same changes before giving up on them.
const MAX_ATTEMPTS: u32 = 5;

/// What has to be looked at again.
#[derive(Default)]
struct Changes {
    paths: BTreeSet<PathBuf>,
    /// The operating system lost track of what has changed.
    everything: bool,
}

/// Ingest `root`, then follow changes to it until cancelled through `progress`.
pub async fn watch(
    store: &Store,
    engine: &Arc<EngineSlot>,
    root: &Path,
    rules: &IgnoreRules,
    options: &IngestOptions,
    progress: &Arc<Progress>,
) -> Result<()> {
    let mut rules = rules.clone();
    rules.add_path(store.path().to_path_buf());

    // Start listening first, so changes made during the initial ingest are not missed.
    let (sender, mut events) = unbounded_channel();
    let _watcher = {
        let root = root.to_path_buf();
        // Setting up goes through the whole tree.
        tokio::task::spawn_blocking(move || {
            let send = move |event| {
                // The receiver only goes away when watching has ended.
                let _ = sender.send(event);
            };
            // Links could lead anywhere, also out of the directories an agent may read.
            let mut watcher = RecommendedWatcher::new(send, Config::default().with_follow_symlinks(false))?;
            // Editors replace files instead of writing to them, so a single file is watched through
            // its directory.
            let (watched, mode) = if root.is_dir() {
                (root.as_path(), RecursiveMode::Recursive)
            } else {
                (root.parent().context("the file has no parent directory")?, RecursiveMode::NonRecursive)
            };
            watcher.watch(watched, mode).with_context(|| format!("watching {}", watched.display()))?;
            anyhow::Ok(watcher)
        })
        .await??
    };

    ingest_tree(store, engine, root, &rules, options, progress).await?;

    // Later passes only look at what has changed.
    let options = IngestOptions { reindex: false, prune: true, ..options.clone() };
    let mut changes = Changes::default();
    let mut attempts = 0;
    while !progress.is_cancelled() {
        if !gather(&mut events, &mut changes, root, &rules, progress).await {
            return Ok(());
        }
        if changes.paths.is_empty() && !changes.everything {
            continue;
        }
        let result = if changes.everything || changes.paths.len() > MANY_PATHS {
            ingest_tree(store, engine, root, &rules, &options, progress).await
        } else {
            update(store, engine, root, &changes.paths, &rules, &options, progress).await
        };
        match result {
            Ok(()) => attempts = 0,
            Err(err) => {
                // The disk may be full or the GPU busy. Keep the changes and try again.
                progress.report(format!("updating the index: {err:#}"));
                attempts += 1;
                if attempts < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    continue;
                }
                attempts = 0;
            }
        }
        changes = Changes::default();
    }
    Ok(())
}

/// Add what happens next to `changes`. False if there will be no more events.
async fn gather(
    events: &mut UnboundedReceiver<notify::Result<Event>>,
    changes: &mut Changes,
    root: &Path,
    rules: &IgnoreRules,
    progress: &Progress,
) -> bool {
    let latest = Instant::now() + MAX_WAIT;
    let mut until = Instant::now() + if changes.paths.is_empty() { IDLE } else { QUIET };
    loop {
        match timeout_at(until.min(latest), events.recv()).await {
            Ok(Some(Ok(event))) => {
                if event.need_rescan() {
                    changes.everything = true;
                } else if is_change(&event) {
                    changes.paths.extend(event.paths.into_iter().filter(|p| p.starts_with(root) && !rules.matches(root, p)));
                } else {
                    continue;
                }
                until = Instant::now() + QUIET;
            }
            Ok(Some(Err(err))) => progress.report(format!("watching {}: {err}", root.display())),
            Ok(None) => return false,
            Err(_) => return true,
        }
    }
}

fn is_change(event: &Event) -> bool {
    match event.kind {
        EventKind::Create(_) | EventKind::Remove(_) => true,
        // Permissions, access times and the like do not change content.
        EventKind::Modify(kind) => !matches!(kind, ModifyKind::Metadata(_)),
        _ => false,
    }
}

async fn update(
    store: &Store,
    engine: &Arc<EngineSlot>,
    root: &Path,
    paths: &BTreeSet<PathBuf>,
    rules: &IgnoreRules,
    options: &IngestOptions,
    progress: &Arc<Progress>,
) -> Result<()> {
    let mut files = BTreeSet::new();
    let mut known = BTreeMap::new();
    let mut gone = Vec::new();
    for path in paths {
        let Some(name) = path.to_str() else { continue };
        let indexed = store.files_on_disk(name).await?;
        // Directories matter when they are created or moved here with files already in them.
        let is_real = path.symlink_metadata().is_ok_and(|m| m.is_dir() || m.is_file());
        if is_real && path.canonicalize().is_ok_and(|real| real == *path) {
            let (path, root, rules) = (path.clone(), root.to_path_buf(), rules.clone());
            let below = tokio::task::spawn_blocking(move || {
                // An error means that it has just vanished again, which is another event.
                let below = collect_files(&path, &IgnoreRules::default(), |_| ()).unwrap_or_default();
                below.into_iter().filter(|f| !rules.matches(&root, f)).collect::<Vec<_>>()
            });
            files.extend(below.await?);
        }
        // What was here before may have been deleted, or replaced by a directory or a link.
        gone.extend(indexed.keys().filter(|p| !files.contains(Path::new(p)) && !is_file(Path::new(p))).cloned());
        known.extend(indexed);
    }
    if !gone.is_empty() {
        store.replace(&gone, &[]).await?;
    }
    if files.is_empty() {
        return Ok(());
    }
    ingest_files(store, engine, files.into_iter().collect(), known, options, progress).await
}

/// Whether a regular file is there, or might be: an unreadable one does not count as deleted.
fn is_file(path: &Path) -> bool {
    match path.symlink_metadata() {
        Ok(meta) => meta.is_file(),
        Err(_) => !is_gone(path),
    }
}
