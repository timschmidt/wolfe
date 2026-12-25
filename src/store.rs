//! The index: one LanceDB table of embedded pieces of files.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::{CompactionOptions, OptimizeAction};
use lancedb::{Connection, DistanceType, Table};
use rmcp::schemars::JsonSchema;
use serde::Serialize;

use crate::ignore::absolute;
use crate::models::{EMBEDDING_DIM, EMBEDDING_MODEL};

/// Small fragments that are worth merging.
const MANY_FRAGMENTS: usize = 16;
const MODEL_KEY: &str = "wolfe.embedding_model";

/// One embedded piece of a file.
#[derive(Debug, Clone)]
pub struct Record {
    /// The file on disk. For content of an archive or e-mail, the outermost container.
    pub source_path: String,
    /// What is shown: `source_path`, or `source_path!/member` inside containers.
    pub path: String,
    pub modality: &'static str,
    /// Position among the records of `path`, from 0.
    pub chunk: u32,
    pub offset: u64,
    pub unit: &'static str,
    pub plaintext: String,
    pub size_bytes: u64,
    /// RFC 3339, UTC. Empty while a large file is only partly written.
    pub modified_at: String,
    pub embedding: Vec<f32>,
}

/// Everything known about a file from its records.
#[derive(Debug, Clone, Default, Serialize, JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
pub struct FileInfo {
    pub path: String,
    pub size_bytes: u64,
    pub modified_at: String,
    /// Number of records per modality.
    pub records: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
pub struct Hit {
    pub path: String,
    pub file_name: String,
    /// The file on disk that contains `path`.
    pub source_path: String,
    pub modality: String,
    pub unit: String,
    pub offset: u64,
    pub chunk: u32,
    /// Cosine similarity, higher is better.
    pub score: f32,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
#[schemars(crate = "rmcp::schemars")]
pub struct Piece {
    pub path: String,
    pub modality: String,
    pub unit: String,
    pub offset: u64,
    pub chunk: u32,
    pub text: String,
}

/// Restricts a search or listing. Empty fields do not restrict.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    /// Only this file, directory or container.
    pub under: Option<String>,
    pub modalities: Vec<String>,
    /// With or without the leading dot.
    pub extensions: Vec<String>,
    /// RFC 3339 timestamps.
    pub modified_after: Option<String>,
    pub modified_before: Option<String>,
}

impl Filter {
    fn to_sql(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(path) = &self.under {
            parts.push(under_sql("path", path));
        }
        let mut one_of = |column: &str, values: Vec<String>| {
            if !values.is_empty() {
                parts.push(format!("{column} IN ({})", values.join(", ")));
            }
        };
        one_of("modality", self.modalities.iter().map(|m| quote(m)).collect());
        one_of(
            "extension",
            self.extensions.iter().map(|e| quote(&format!(".{}", e.trim_start_matches('.').to_lowercase()))).collect(),
        );
        if let Some(t) = &self.modified_after {
            parts.push(format!("modified_at >= {}", quote(t)));
        }
        if let Some(t) = &self.modified_before {
            parts.push(format!("modified_at < {}", quote(t)));
        }
        (!parts.is_empty()).then(|| parts.join(" AND "))
    }
}

fn quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// `path` itself, anything in it if it is a directory, or any member if it is a container.
fn under_sql(column: &str, path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    format!(
        "({column} = {} OR starts_with({column}, {}) OR starts_with({column}, {}))",
        quote(trimmed),
        quote(&format!("{trimmed}/")),
        quote(&format!("{trimmed}!/")),
    )
}

pub struct Store {
    connection: Connection,
    table_name: String,
    table_path: PathBuf,
    /// Held while writing: a compaction and a deletion at the same time would conflict.
    writing: tokio::sync::Mutex<()>,
}

impl Store {
    /// `db` is either `dir/name.lance`, one table, or a directory that will hold
    /// `embeddings.lance`. Nothing is created until something is written.
    pub async fn open(db: &Path) -> Result<Self> {
        let db = absolute(db)?;
        let (root, table_name) = if db.extension().is_some_and(|e| e == "lance") {
            let name = db.file_stem().and_then(|s| s.to_str()).context("the database name is not valid UTF-8")?;
            (db.parent().context("the database path has no parent directory")?.to_path_buf(), name.to_string())
        } else {
            (db.clone(), "embeddings".to_string())
        };
        let connection = lancedb::connect(root.to_str().context("the database path is not valid UTF-8")?)
            // Always see what other Wolfe processes have written.
            .read_consistency_interval(Duration::ZERO)
            .execute()
            .await
            .with_context(|| format!("opening the database in {}", root.display()))?;
        let store = Self { table_path: root.join(format!("{table_name}.lance")), connection, table_name, writing: Default::default() };
        store.table().await?;
        Ok(store)
    }

    pub fn path(&self) -> &Path {
        &self.table_path
    }

    /// The table, or `None` if nothing has been indexed yet.
    async fn table(&self) -> Result<Option<Table>> {
        // The directory itself may exist already, empty, as a mount point in a container.
        if !self.table_path.join("_versions").exists() {
            return Ok(None);
        }
        let table = self
            .connection
            .open_table(&self.table_name)
            .execute()
            .await
            .with_context(|| format!("opening the index {}", self.table_path.display()))?;
        let schema = table.schema().await?;
        let model = schema.metadata().get(MODEL_KEY).map(String::as_str);
        if model != Some(EMBEDDING_MODEL) || schema.field_with_name("source_path").is_err() {
            bail!(
                "the index {} was built {} and cannot be searched or extended by this version, which uses \
                 {EMBEDDING_MODEL}. Move or delete it and ingest again, or choose another --db",
                self.table_path.display(),
                match model {
                    Some(model) => format!("with {model}"),
                    None => "by an older Wolfe".to_string(),
                },
            );
        }
        Ok(Some(table))
    }

    /// Replace everything stored for `sources` by `records`, or just add if `sources` is empty.
    pub async fn replace(&self, sources: &[String], records: &[Record]) -> Result<()> {
        let _writing = self.writing.lock().await;
        let table = self.table().await?;
        if let Some(table) = &table {
            for group in sources.chunks(200) {
                let list = group.iter().map(|s| quote(s)).collect::<Vec<_>>().join(", ");
                table.delete(&format!("source_path IN ({list})")).await?;
            }
        }
        if records.is_empty() {
            return Ok(());
        }
        let batch = to_batch(records)?;
        match table {
            Some(table) => {
                table.add(batch).execute().await?;
            }
            None => {
                if let Some(root) = self.table_path.parent() {
                    std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
                }
                self.connection.create_table(&self.table_name, batch).execute().await?;
            }
        }
        Ok(())
    }

    /// Forget a file, or everything in a directory. Returns the number of records removed.
    pub async fn remove(&self, path: &str) -> Result<usize> {
        let _writing = self.writing.lock().await;
        let Some(table) = self.table().await? else { return Ok(0) };
        let filter = under_sql("source_path", path);
        let count = table.count_rows(Some(filter.clone())).await?;
        if count > 0 {
            table.delete(&filter).await?;
        }
        Ok(count)
    }

    /// Set the time of records that were written before their file was complete.
    pub async fn stamp(&self, source: &str, modified_at: &str) -> Result<()> {
        let _writing = self.writing.lock().await;
        let Some(table) = self.table().await? else { return Ok(()) };
        let unfinished = format!("source_path = {} AND modified_at = ''", quote(source));
        table.update().only_if(unfinished).column("modified_at", quote(modified_at)).execute().await?;
        Ok(())
    }

    /// Merge small files if there are many and drop old versions, which otherwise pile up on disk.
    /// Failure is not fatal: the data is safe, and the next call tries again.
    pub async fn compact(&self) {
        if let Err(err) = self.try_compact().await {
            eprintln!("tidying up the index: {err:#}");
        }
    }

    async fn try_compact(&self) -> Result<()> {
        let _writing = self.writing.lock().await;
        let Some(table) = self.table().await? else { return Ok(()) };
        // Merging copies whole fragments, so doing it after every small change would be wasteful.
        if table.stats().await?.fragment_stats.num_small_fragments >= MANY_FRAGMENTS {
            let options = CompactionOptions { target_rows_per_fragment: 1 << 16, ..Default::default() };
            table.optimize(OptimizeAction::Compact { options, remap_options: None }).await?;
        }
        table
            .optimize(OptimizeAction::Prune {
                // Leaves searches running in other processes time to finish.
                older_than: Some(lancedb::table::Duration::try_minutes(10).context("invalid duration")?),
                delete_unverified: None,
                error_if_tagged_old_versions: None,
            })
            .await?;
        Ok(())
    }

    pub async fn search(&self, vector: &[f32], filter: &Filter, offset: usize, limit: usize) -> Result<Vec<Hit>> {
        let Some(table) = self.table().await? else {
            bail!("nothing has been indexed yet in {}", self.table_path.display());
        };
        let mut query = table.vector_search(vector)?.distance_type(DistanceType::Cosine).offset(offset).limit(limit);
        if let Some(sql) = filter.to_sql() {
            query = query.only_if(sql);
        }
        let columns = ["path", "source_path", "file_name", "modality", "unit", "offset", "chunk", "plaintext", "_distance"];
        let batches: Vec<RecordBatch> = query.select(Select::columns(&columns)).execute().await?.try_collect().await?;
        let mut hits = Vec::new();
        for batch in &batches {
            let row = Row(batch);
            let distance: &Float32Array = row.column("_distance")?;
            for i in 0..batch.num_rows() {
                hits.push(Hit {
                    path: row.text("path", i)?,
                    file_name: row.text("file_name", i)?,
                    source_path: row.text("source_path", i)?,
                    modality: row.text("modality", i)?,
                    unit: row.text("unit", i)?,
                    offset: row.column::<UInt64Array>("offset")?.value(i),
                    chunk: row.column::<UInt32Array>("chunk")?.value(i),
                    score: 1.0 - distance.value(i),
                    snippet: row.text("plaintext", i)?,
                });
            }
        }
        Ok(hits)
    }

    /// The stored text of a file or container member, in order.
    pub async fn pieces(&self, filter: &Filter) -> Result<Vec<Piece>> {
        let columns = ["path", "modality", "unit", "offset", "chunk", "plaintext"];
        let mut pieces = Vec::new();
        for batch in self.scan(&columns, filter.to_sql()).await? {
            let row = Row(&batch);
            for i in 0..batch.num_rows() {
                pieces.push(Piece {
                    path: row.text("path", i)?,
                    modality: row.text("modality", i)?,
                    unit: row.text("unit", i)?,
                    offset: row.column::<UInt64Array>("offset")?.value(i),
                    chunk: row.column::<UInt32Array>("chunk")?.value(i),
                    text: row.text("plaintext", i)?,
                });
            }
        }
        pieces.sort_by(|a, b| (&a.path, a.chunk).cmp(&(&b.path, b.chunk)));
        Ok(pieces)
    }

    /// Indexed files by path on disk. The filter applies to records, so a file is listed with only
    /// its matching records counted.
    pub async fn files(&self, filter: &Filter) -> Result<BTreeMap<String, FileInfo>> {
        self.files_where(filter.to_sql()).await
    }

    /// Like [`Store::files`], for the file or directory `path` on disk.
    pub async fn files_on_disk(&self, path: &str) -> Result<BTreeMap<String, FileInfo>> {
        self.files_where(Some(under_sql("source_path", path))).await
    }

    async fn files_where(&self, sql: Option<String>) -> Result<BTreeMap<String, FileInfo>> {
        let mut files: HashMap<String, FileInfo> = HashMap::new();
        for batch in self.scan(&["source_path", "modality", "size_bytes", "modified_at"], sql).await? {
            let row = Row(&batch);
            let sources: &StringArray = row.column("source_path")?;
            let modalities: &StringArray = row.column("modality")?;
            let sizes: &UInt64Array = row.column("size_bytes")?;
            let modified: &StringArray = row.column("modified_at")?;
            for i in 0..batch.num_rows() {
                let source = sources.value(i);
                if !files.contains_key(source) {
                    files.insert(source.to_string(), FileInfo { path: source.to_string(), ..Default::default() });
                }
                let info = files.get_mut(source).context("file entry vanished")?;
                info.size_bytes = sizes.value(i);
                // Partly written files have rows with an empty time; the last batch has the real one.
                if modified.value(i) > info.modified_at.as_str() {
                    info.modified_at = modified.value(i).to_string();
                }
                *info.records.entry(modalities.value(i).to_string()).or_default() += 1;
            }
        }
        Ok(files.into_iter().collect())
    }

    async fn scan(&self, columns: &[&str], filter: Option<String>) -> Result<Vec<RecordBatch>> {
        let Some(table) = self.table().await? else { return Ok(Vec::new()) };
        let mut query = table.query().select(Select::columns(columns));
        if let Some(sql) = filter {
            query = query.only_if(sql);
        }
        Ok(query.execute().await?.try_collect().await?)
    }
}

/// Typed access to the columns of a batch.
struct Row<'a>(&'a RecordBatch);

impl<'a> Row<'a> {
    fn column<T: Array + 'static>(&self, name: &str) -> Result<&'a T> {
        self.0
            .column_by_name(name)
            .with_context(|| format!("the index has no `{name}` column"))?
            .as_any()
            .downcast_ref()
            .with_context(|| format!("column `{name}` has an unexpected type"))
    }

    fn text(&self, name: &str, i: usize) -> Result<String> {
        Ok(self.column::<StringArray>(name)?.value(i).to_string())
    }
}

fn schema() -> SchemaRef {
    let text = |name| Field::new(name, DataType::Utf8, false);
    let vector = DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), EMBEDDING_DIM);
    Arc::new(Schema::new_with_metadata(
        vec![
            text("source_path"),
            text("path"),
            text("file_name"),
            text("extension"),
            text("modality"),
            Field::new("chunk", DataType::UInt32, false),
            Field::new("offset", DataType::UInt64, false),
            text("unit"),
            text("plaintext"),
            Field::new("size_bytes", DataType::UInt64, false),
            text("modified_at"),
            Field::new("embedding", vector, false),
        ],
        HashMap::from([(MODEL_KEY.to_string(), EMBEDDING_MODEL.to_string())]),
    ))
}

/// The last component of a possibly virtual path, and its lower-case extension with the dot.
fn name_and_extension(path: &str) -> (&str, String) {
    let name = path.rsplit('/').next().unwrap_or(path);
    let extension = Path::new(name).extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase()));
    (name, extension.unwrap_or_default())
}

fn to_batch(records: &[Record]) -> Result<RecordBatch> {
    if let Some(bad) = records.iter().find(|r| r.embedding.len() != EMBEDDING_DIM as usize) {
        bail!("{}: embedding has {} dimensions instead of {EMBEDDING_DIM}", bad.path, bad.embedding.len());
    }
    let text = |get: fn(&Record) -> &str| Arc::new(StringArray::from_iter_values(records.iter().map(get))) as ArrayRef;
    let large = |get: fn(&Record) -> u64| Arc::new(UInt64Array::from_iter_values(records.iter().map(get))) as ArrayRef;
    let embeddings = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        records.iter().map(|r| Some(r.embedding.iter().copied().map(Some))),
        EMBEDDING_DIM,
    );
    Ok(RecordBatch::try_new(
        schema(),
        vec![
            text(|r| &r.source_path),
            text(|r| &r.path),
            text(|r| name_and_extension(&r.path).0),
            Arc::new(StringArray::from_iter_values(records.iter().map(|r| name_and_extension(&r.path).1))),
            text(|r| r.modality),
            Arc::new(UInt32Array::from_iter_values(records.iter().map(|r| r.chunk))),
            large(|r| r.offset),
            text(|r| r.unit),
            text(|r| &r.plaintext),
            large(|r| r.size_bytes),
            text(|r| &r.modified_at),
            Arc::new(embeddings),
        ],
    )?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn record(source: &str, path: &str, chunk: u32, axis: usize) -> Record {
        let mut embedding = vec![0.0; EMBEDDING_DIM as usize];
        embedding[axis] = 1.0;
        Record {
            source_path: source.into(),
            path: path.into(),
            modality: "text",
            chunk,
            offset: 0,
            unit: "byte",
            plaintext: format!("{path} {chunk}"),
            size_bytes: 1,
            modified_at: "2026-01-01T00:00:00Z".into(),
            embedding,
        }
    }

    #[tokio::test]
    async fn round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let db = tmp.path().join("new/dir/index.lance");
        let store = Store::open(&db).await.unwrap();
        assert!(store.files(&Filter::default()).await.unwrap().is_empty());
        assert!(!db.exists(), "opening must not create anything");
        std::fs::create_dir_all(&db).unwrap();
        assert!(store.files(&Filter::default()).await.unwrap().is_empty(), "an empty directory is an empty index");

        let zip = "/d/it's.zip";
        let member = "/d/it's.zip!/in/a.TXT";
        store
            .replace(
                &[],
                &[record("/d/a.txt", "/d/a.txt", 0, 0), record(zip, zip, 0, 1), record(zip, member, 0, 2), record(zip, member, 1, 3)],
            )
            .await
            .unwrap();

        // A second handle sees it, and search ranks and filters.
        let other = Store::open(&db).await.unwrap();
        let mut axis2 = vec![0.0; EMBEDDING_DIM as usize];
        axis2[2] = 1.0;
        let hits = other.search(&axis2, &Filter::default(), 0, 10).await.unwrap();
        assert_eq!((hits.len(), hits[0].path.as_str(), hits[0].file_name.as_str()), (4, member, "a.TXT"));
        assert!((hits[0].score - 1.0).abs() < 1e-5);
        let filter = Filter { extensions: vec!["zip".into()], ..Default::default() };
        assert_eq!(other.search(&axis2, &filter, 0, 10).await.unwrap().len(), 1);
        let filter = Filter { under: Some(zip.into()), extensions: vec![".txt".into()], ..Default::default() };
        assert_eq!(other.search(&axis2, &filter, 1, 10).await.unwrap().len(), 1);

        // Replacing an archive removes its old members too.
        store.replace(&[zip.into()], &[record(zip, zip, 0, 1)]).await.unwrap();
        let files = other.files(&Filter::default()).await.unwrap();
        assert_eq!(files[zip].records["text"], 1);
        assert_eq!(other.pieces(&Filter { under: Some(member.into()), ..Default::default() }).await.unwrap().len(), 0);

        // A partly written file gets its time once it is complete.
        let mut part = record("/p", "/p", 0, 7);
        part.modified_at.clear();
        store.replace(&["/p".into()], &[part]).await.unwrap();
        assert_eq!(other.files(&Filter::default()).await.unwrap()["/p"].modified_at, "");
        store.stamp("/p", "2026-02-02T00:00:00Z").await.unwrap();
        assert_eq!(other.files(&Filter::default()).await.unwrap()["/p"].modified_at, "2026-02-02T00:00:00Z");
        store.replace(&["/p".into()], &[]).await.unwrap();

        // Removing a directory does not touch its namesakes.
        store.replace(&[], &[record("/data/b", "/data/b", 0, 5)]).await.unwrap();
        store.compact().await;
        assert_eq!(store.remove("/d").await.unwrap(), 2);
        assert_eq!(other.files(&Filter::default()).await.unwrap().keys().collect::<Vec<_>>(), ["/data/b"]);
    }

    #[tokio::test]
    async fn refuses_an_index_from_another_model() {
        let tmp = tempfile::tempdir().unwrap();
        let connection = lancedb::connect(tmp.path().to_str().unwrap()).execute().await.unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("path", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(vec!["a"]))]).unwrap();
        connection.create_table("old", batch).execute().await.unwrap();
        let err = Store::open(&tmp.path().join("old.lance")).await.err().unwrap().to_string();
        assert!(err.contains("older Wolfe"), "{err}");
    }
}
