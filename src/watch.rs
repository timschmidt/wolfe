//! Keep the index up to date while files change.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use notify::event::{EventKind, ModifyKind};
use notify::{Event, RecursiveMode, Watcher, recommended_watcher};
use tokio::sync::mpsc::unbounded_channel;
use tokio::time::{sleep, timeout};

use crate::engine::EngineSlot;
use crate::ignore::{IgnoreRules, collect_files};
use crate::ingest::{IngestOptions, Progress, ingest_files, ingest_tree};
use crate::store::Store;

/// Changes are handled once nothing has happened for this long...
const QUIET: Duration = Duration::from_millis(750);
/// ...or, while changes keep coming, at least this often.
const MAX_ROUNDS: u32 = 20;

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
    let (sender, mut changes) = unbounded_channel();
    let mut watcher = recommended_watcher(move |event: notify::Result<Event>| {
        // The receiver only goes away when watching has ended.
        let _ = sender.send(event);
    })?;
    // Editors replace files instead of writing to them, so a single file is watched through its
    // directory.
    let (watched, mode) = if root.is_dir() {
        (root, RecursiveMode::Recursive)
    } else {
        (root.parent().context("the file has no parent directory")?, RecursiveMode::NonRecursive)
    };
    watcher.watch(watched, mode).with_context(|| format!("watching {}", watched.display()))?;

    ingest_tree(store, engine, root, &rules, options, progress).await?;

    while !progress.is_cancelled() {
        let mut paths = BTreeSet::new();
        let mut rounds = 0;
        // Wake up now and then to notice cancellation.
        let mut wait = Duration::from_millis(500);
        while rounds < MAX_ROUNDS {
            match timeout(wait, changes.recv()).await {
                Ok(Some(Ok(event))) => {
                    if is_change(&event) {
                        paths.extend(event.paths.into_iter().filter(|p| p.starts_with(root) && !rules.matches(root, p)));
                    }
                    wait = QUIET;
                }
                Ok(Some(Err(err))) => progress.report(format!("watching {}: {err}", root.display())),
                Ok(None) => return Ok(()),
                Err(_) => break,
            }
            if changes.is_empty() {
                rounds += 1;
                sleep(Duration::from_millis(50)).await;
            }
        }
        if !paths.is_empty()
            && let Err(err) = update(store, engine, root, paths, &rules, progress).await
        {
            // The database may be busy, or a file may have vanished again. Keep watching.
            progress.report(format!("updating the index: {err:#}"));
        }
    }
    Ok(())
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
    paths: BTreeSet<PathBuf>,
    rules: &IgnoreRules,
    progress: &Arc<Progress>,
) -> Result<()> {
    let mut files = BTreeSet::new();
    let mut known = BTreeMap::new();
    for path in &paths {
        let Some(name) = path.to_str() else { continue };
        match path.symlink_metadata() {
            // Directories matter when they are created or moved here with files already in them.
            Ok(meta) if meta.is_dir() || meta.is_file() => {
                let below = collect_files(path, &IgnoreRules::default(), |problem| progress.report(problem))?;
                files.extend(below.into_iter().filter(|f| !rules.matches(root, f)));
                known.extend(store.files_on_disk(name).await?);
            }
            Ok(_) => {}
            Err(_) => {
                store.remove(name).await?;
            }
        }
    }
    if files.is_empty() {
        return Ok(());
    }
    let options = IngestOptions::default();
    ingest_files(store, engine, files.into_iter().collect(), known, &options, progress).await
}
