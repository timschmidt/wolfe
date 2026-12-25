//! Ingests and watches running in the background of the MCP server.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use anyhow::Result;
use rmcp::schemars::JsonSchema;
use serde::Serialize;
use tokio::sync::watch;

use crate::ingest::{Progress, Summary};

/// Finished jobs remembered for `job_status`.
const KEEP_FINISHED: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(crate = "rmcp::schemars")]
pub enum JobKind {
    Ingest,
    /// Runs until cancelled.
    Watch,
    DownloadModels,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(crate = "rmcp::schemars")]
pub enum JobState {
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
pub struct JobInfo {
    pub id: u64,
    pub kind: JobKind,
    /// The file or directory worked on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub state: JobState,
    /// Why the job failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub progress: Summary,
    /// The file most recently started.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_file: Option<String>,
    /// The first problems met, at most 100.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<String>,
}

struct Job {
    kind: JobKind,
    path: Option<PathBuf>,
    progress: Arc<Progress>,
    /// `None` while running, then the outcome.
    outcome: watch::Receiver<Option<Result<(), String>>>,
}

impl Job {
    fn is_running(&self) -> bool {
        // A dropped sender without an outcome means the task panicked.
        self.outcome.borrow().is_none() && self.outcome.has_changed().is_ok()
    }

    fn info(&self, id: u64) -> JobInfo {
        let running = self.is_running();
        let (state, error) = match &*self.outcome.borrow() {
            None if running => (JobState::Running, None),
            None => (JobState::Failed, Some("the job panicked".to_string())),
            Some(_) if self.progress.is_cancelled() => (JobState::Cancelled, None),
            Some(Ok(())) => (JobState::Completed, None),
            Some(Err(error)) => (JobState::Failed, Some(error.clone())),
        };
        let current = self.progress.current();
        JobInfo {
            id,
            kind: self.kind,
            path: self.path.as_ref().map(|p| p.display().to_string()),
            state,
            error,
            progress: self.progress.summary(),
            current_file: (running && !current.is_empty()).then_some(current),
            messages: self.progress.messages(),
        }
    }
}

#[derive(Default)]
pub struct Jobs(Mutex<BTreeMap<u64, Job>>);

impl Jobs {
    fn lock(&self) -> MutexGuard<'_, BTreeMap<u64, Job>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `work` in the background, unless the same job is already running; either way return its id.
    pub fn start<F>(&self, kind: JobKind, path: Option<PathBuf>, work: impl FnOnce(Arc<Progress>) -> F) -> u64
    where
        F: Future<Output = Result<()>> + Send + 'static,
    {
        let mut jobs = self.lock();
        let same = |job: &Job| job.kind == kind && job.path == path && job.is_running() && !job.progress.is_cancelled();
        if let Some((&id, _)) = jobs.iter().find(|(_, job)| same(job)) {
            return id;
        }
        let finished: Vec<u64> = jobs.iter().filter(|(_, j)| !j.is_running()).map(|(&id, _)| id).collect();
        for id in finished.iter().take(finished.len().saturating_sub(KEEP_FINISHED - 1)) {
            jobs.remove(id);
        }
        let id = jobs.keys().next_back().map_or(1, |last| last + 1);
        let progress = Arc::new(Progress::default());
        let (sender, outcome) = watch::channel(None);
        let work = work(progress.clone());
        tokio::spawn(async move {
            let result = work.await.map_err(|err| format!("{err:#}"));
            sender.send_replace(Some(result));
        });
        jobs.insert(id, Job { kind, path, progress, outcome });
        id
    }

    pub fn list(&self) -> Vec<JobInfo> {
        self.lock().iter().map(|(&id, job)| job.info(id)).collect()
    }

    /// The state of a job, after waiting up to `wait` for it to finish.
    pub async fn status(&self, id: u64, wait: Duration) -> Option<JobInfo> {
        let mut outcome = self.lock().get(&id)?.outcome.clone();
        let _ = tokio::time::timeout(wait, outcome.wait_for(Option::is_some)).await;
        self.lock().get(&id).map(|job| job.info(id))
    }

    /// Ask a job to stop. False if there is no such job.
    pub fn cancel(&self, id: u64) -> bool {
        self.lock().get(&id).map(|job| if job.is_running() { job.progress.cancel() }).is_some()
    }

    /// Cancel everything and give running jobs a moment to store what they have finished.
    pub async fn shut_down(&self, patience: Duration) {
        let mut outcomes = Vec::new();
        for job in self.lock().values().filter(|job| job.is_running()) {
            job.progress.cancel();
            outcomes.push(job.outcome.clone());
        }
        let all = futures::future::join_all(outcomes.iter_mut().map(|o| o.wait_for(Option::is_some)));
        let _ = tokio::time::timeout(patience, all).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lifecycle() {
        let jobs = Jobs::default();
        let forever = |progress: Arc<Progress>| async move {
            while !progress.is_cancelled() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            Ok(())
        };
        let watching = jobs.start(JobKind::Watch, Some("/a".into()), forever);
        assert_eq!(jobs.start(JobKind::Watch, Some("/a".into()), forever), watching, "no duplicates");
        let failing = jobs.start(JobKind::Ingest, None, |_| async { anyhow::bail!("no luck") });
        let info = jobs.status(failing, Duration::from_secs(5)).await.unwrap();
        assert_eq!((info.state, info.error.as_deref()), (JobState::Failed, Some("no luck")));

        assert_eq!(jobs.status(watching, Duration::ZERO).await.unwrap().state, JobState::Running);
        assert!(jobs.cancel(watching));
        assert_eq!(jobs.status(watching, Duration::from_secs(5)).await.unwrap().state, JobState::Cancelled);
        assert!(!jobs.cancel(99));

        let panicking = jobs.start(JobKind::Ingest, None, |_| async { panic!("expected by the test") });
        assert_eq!(jobs.status(panicking, Duration::from_secs(5)).await.unwrap().state, JobState::Failed);
        for _ in 0..100 {
            let id = jobs.start(JobKind::Ingest, None, |_| async { Ok(()) });
            jobs.status(id, Duration::from_secs(5)).await.unwrap();
        }
        assert_eq!(jobs.list().len(), KEEP_FINISHED);
    }
}
