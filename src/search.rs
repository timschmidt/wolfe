//! Queries.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use time::format_description::well_known::Rfc3339;
use time::macros::format_description;
use time::{Date, OffsetDateTime, UtcOffset};

use crate::engine::{EngineSlot, Task};
use crate::store::{Filter, Hit, Store};

#[derive(Debug, Clone)]
pub enum Query {
    Text(String),
    /// Search by example, with the content of a file.
    File(PathBuf),
}

#[derive(Debug, Clone)]
pub struct SearchRequest {
    pub query: Query,
    pub task: Task,
    pub filter: Filter,
    pub offset: usize,
    pub limit: usize,
    /// Only the best hit of each file or container member.
    pub one_per_file: bool,
}

pub async fn search(store: &Store, engine: &Arc<EngineSlot>, request: SearchRequest) -> Result<Vec<Hit>> {
    let SearchRequest { query, task, filter, offset, limit, one_per_file } = request;
    let engine = engine.clone();
    let vector = tokio::task::spawn_blocking(move || {
        let engine = engine.get()?;
        match query {
            Query::Text(text) => engine.embed_query(task, &text),
            Query::File(path) => engine.embed_example(&path),
        }
    })
    .await
    .context("the embedding model panicked")??;
    if !one_per_file {
        return store.search(&vector, &filter, offset, limit).await;
    }

    // Fetch more and more until enough different files have turned up.
    let wanted = offset.saturating_add(limit);
    let mut fetch = wanted.saturating_mul(4).max(50);
    loop {
        let hits = store.search(&vector, &filter, 0, fetch).await?;
        let exhausted = hits.len() < fetch;
        let mut seen = HashSet::new();
        let best: Vec<Hit> = hits.into_iter().filter(|h| seen.insert(h.path.clone())).collect();
        if best.len() >= wanted || exhausted {
            return Ok(best.into_iter().skip(offset).take(limit).collect());
        }
        fetch = fetch.saturating_mul(4);
    }
}

/// UTC with a fixed width, so that times compare correctly as text.
pub fn format_time(time: OffsetDateTime) -> String {
    let format = format_description!("[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:6]Z");
    time.to_offset(UtcOffset::UTC).format(format).unwrap_or_default()
}

/// A date (`2026-01-31`, midnight UTC) or an RFC 3339 time, in the form stored in the index.
pub fn parse_time(text: &str) -> Result<String> {
    let text = text.trim();
    if let Ok(date) = Date::parse(text, format_description!("[year]-[month]-[day]")) {
        return Ok(format_time(date.midnight().assume_utc()));
    }
    let time = OffsetDateTime::parse(text, &Rfc3339)
        .with_context(|| format!("`{text}` is neither a date like 2026-01-31 nor an RFC 3339 time"))?;
    Ok(format_time(time))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_have_one_sortable_form() {
        assert_eq!(parse_time("2026-01-31").unwrap(), "2026-01-31T00:00:00.000000Z");
        assert_eq!(parse_time("2026-01-31T01:30:00+02:00").unwrap(), "2026-01-30T23:30:00.000000Z");
        assert!(parse_time("yesterday").is_err());
    }
}
