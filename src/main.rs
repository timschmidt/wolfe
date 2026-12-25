use std::io::Write;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{ArgAction, ArgGroup, Parser};
use wolfe::engine::{DeviceChoice, EngineOptions, EngineSlot, Task};
use wolfe::ignore::{IgnoreRules, absolute};
use wolfe::ingest::{IngestOptions, Progress, ingest_tree};
use wolfe::mcp::{McpOptions, WolfeServer, serve_http, serve_stdio, shutdown_signal};
use wolfe::search::{Query, SearchRequest, parse_time, search};
use wolfe::store::{Filter, Hit, Store};
use wolfe::{models, watch};

/// Search local files by meaning: text, documents, images, audio, video and more.
#[derive(Parser, Debug)]
#[command(version, about)]
#[command(group(ArgGroup::new("mode").required(true).args([
    "path", "search", "search_file", "mcp", "mcp_http", "remove", "status", "download_models",
])))]
struct Args {
    /// Index a file, or a directory and everything below it
    #[arg(short, long, value_name = "PATH", alias = "file")]
    path: Option<PathBuf>,

    /// Search the index for content matching a description
    #[arg(long, value_name = "TEXT")]
    search: Option<String>,

    /// Search the index for content similar to a file: a picture, recording, document...
    #[arg(long, value_name = "FILE")]
    search_file: Option<PathBuf>,

    /// Serve AI agents over the Model Context Protocol on stdin and stdout
    #[arg(long)]
    mcp: bool,

    /// Serve AI agents over the Model Context Protocol at http://ADDRESS/mcp
    #[arg(long, value_name = "ADDRESS:PORT")]
    mcp_http: Option<SocketAddr>,

    /// Remove a file or directory from the index; the files themselves are not touched
    #[arg(long, value_name = "PATH")]
    remove: Option<PathBuf>,

    /// Show what is in the index
    #[arg(long)]
    status: bool,

    /// Download the models (about 4 GB) and exit
    #[arg(long)]
    download_models: bool,

    /// Where the index is kept
    #[arg(long, value_name = "PATH", default_value = "wolfe.lance", env = "WOLFE_DB")]
    db: PathBuf,

    /// Where to run the models: auto, cpu, cuda or cuda:N
    #[arg(long, default_value = "auto", env = "WOLFE_DEVICE")]
    device: DeviceChoice,

    /// Use less GPU memory by running speech recognition on the CPU
    #[arg(long)]
    low_memory: bool,

    /// Name (may contain wildcards) or path to leave out; repeatable
    #[arg(long, value_name = "NAME|PATH", action = ArgAction::Append)]
    ignore: Vec<String>,

    /// File with one name or path to leave out per line
    #[arg(long, value_name = "FILE")]
    ignore_file: Option<PathBuf>,

    /// Keep running and update the index when files change
    #[arg(long, requires = "path")]
    watch: bool,

    /// Index files again even if they have not changed
    #[arg(long, requires = "path")]
    reindex: bool,

    /// Also remove files that no longer exist from the index
    #[arg(long, requires = "path")]
    prune: bool,

    /// Files to read at the same time [default: half the CPU cores, at most 8]
    #[arg(long, value_name = "N", requires = "path")]
    jobs: Option<usize>,

    /// What the search is for
    #[arg(long, value_enum, default_value_t)]
    task: Task,

    /// Number of search results
    #[arg(long, default_value_t = 10)]
    limit: usize,

    /// Search results to return, counted from 0, without END; replaces --limit
    #[arg(long, value_name = "START:END", value_parser = parse_range)]
    range: Option<(usize, usize)>,

    /// Only search this file or directory
    #[arg(long, value_name = "PATH")]
    under: Option<PathBuf>,

    /// Only search this kind of content: text, image, audio, audio_text, video_text, cad_text, archive_text; repeatable
    #[arg(long, value_name = "KIND", value_parser = parse_modality)]
    modality: Vec<String>,

    /// Only search files with this extension; repeatable
    #[arg(long, value_name = "EXT")]
    ext: Vec<String>,

    /// Only search files modified on or after this date
    #[arg(long, value_name = "DATE")]
    after: Option<String>,

    /// Only search files modified before this date
    #[arg(long, value_name = "DATE")]
    before: Option<String>,

    /// Show at most one result per file
    #[arg(long)]
    one_per_file: bool,

    /// Print results as JSON
    #[arg(long)]
    json: bool,

    /// MCP: only read files below this directory; repeatable
    #[arg(long, value_name = "DIR")]
    allow_root: Vec<PathBuf>,

    /// MCP: do not offer tools that change the index
    #[arg(long)]
    read_only: bool,

    /// MCP: free the models after this many minutes without use; 0 keeps them loaded
    #[arg(long, value_name = "MINUTES", default_value_t = 10)]
    idle_unload: u64,

    /// MCP over HTTP: also accept requests addressed to this host name; repeatable
    #[arg(long, value_name = "HOST", requires = "mcp_http")]
    allow_host: Vec<String>,

    /// MCP over HTTP: token that clients have to send. Prefer the environment variable:
    /// command lines are visible to other users
    #[arg(long, value_name = "TOKEN", env = "WOLFE_MCP_TOKEN", hide_env_values = true)]
    mcp_token: Option<String>,
}

fn parse_range(text: &str) -> Result<(usize, usize), String> {
    let parsed = text.split_once(':').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
    match parsed {
        Some((start, end)) if start < end => Ok((start, end)),
        _ => Err("expected START:END with START below END".into()),
    }
}

fn parse_modality(text: &str) -> Result<String, String> {
    let known = wolfe_extract::Modality::ALL.map(|m| m.as_str());
    if known.contains(&text) { Ok(text.into()) } else { Err(format!("expected one of {}", known.join(", "))) }
}

fn main() -> ExitCode {
    let args = Args::parse();
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let result = runtime.block_on(run(args));
    // Do not wait for blocking work that was cancelled, such as a long document conversion.
    runtime.shutdown_background();
    match result {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run(args: Args) -> Result<ExitCode> {
    if args.download_models {
        let dirs = tokio::task::spawn_blocking(models::ensure_models).await??;
        eprintln!("models ready:\n  {}\n  {}\n  {}", dirs.embedder.display(), dirs.speech.display(), dirs.sounds.display());
        return Ok(ExitCode::SUCCESS);
    }

    let mut ignore = args.ignore.clone();
    if let Some(file) = &args.ignore_file {
        ignore.extend(IgnoreRules::read_file(file)?);
    }
    let store = Store::open(&args.db).await?;
    let engine = Arc::new(EngineSlot::new(EngineOptions { device: args.device, low_memory: args.low_memory }));

    if let Some(path) = &args.path {
        return index(&args, path, &store, &engine, IgnoreRules::new(ignore)?).await;
    }
    if let Some(path) = &args.remove {
        let path = absolute(path)?;
        let removed = store.remove(path.to_str().context("the path is not valid UTF-8")?).await?;
        store.compact().await?;
        println!("{}", serde_json::json!({ "records_removed": removed }));
        return Ok(ExitCode::SUCCESS);
    }
    if args.status {
        let files = store.files(&Filter::default()).await?;
        let mut records = std::collections::BTreeMap::<&str, usize>::new();
        for (modality, count) in files.values().flat_map(|f| &f.records) {
            *records.entry(modality).or_default() += count;
        }
        let status = serde_json::json!({ "db": store.path(), "files": files.len(), "records": records });
        println!("{status}");
        return Ok(ExitCode::SUCCESS);
    }
    if args.mcp || args.mcp_http.is_some() {
        let options = McpOptions {
            allowed_roots: args.allow_root,
            read_only: args.read_only,
            ignore,
            idle_unload: (args.idle_unload > 0).then(|| Duration::from_secs(60 * args.idle_unload)),
        };
        let server = WolfeServer::new(store, engine, options)?;
        match args.mcp_http {
            Some(address) => {
                let token = args.mcp_token.filter(|t| !t.is_empty());
                serve_http(server, address, token, args.allow_host).await?;
            }
            None => serve_stdio(server).await?,
        }
        return Ok(ExitCode::SUCCESS);
    }

    let query = match (args.search, args.search_file) {
        (Some(text), _) if text.trim().is_empty() => bail!("the search text is empty"),
        (Some(text), _) => Query::Text(text),
        (None, Some(file)) => Query::File(file),
        (None, None) => bail!("nothing to do"),
    };
    let (start, end) = args.range.unwrap_or((0, args.limit));
    let filter = Filter {
        under: args.under.map(under_text).transpose()?,
        modalities: args.modality,
        extensions: args.ext,
        modified_after: args.after.as_deref().map(parse_time).transpose()?,
        modified_before: args.before.as_deref().map(parse_time).transpose()?,
    };
    let request =
        SearchRequest { query, task: args.task, filter, offset: start, limit: end - start, one_per_file: args.one_per_file };
    print_hits(&search(&store, &engine, request).await?, args.json)?;
    Ok(ExitCode::SUCCESS)
}

/// A real path, or one inside a container as shown in search results.
fn under_text(path: PathBuf) -> Result<String> {
    let text = path.to_str().context("the path is not valid UTF-8")?;
    let (file, member) = match text.split_once("!/") {
        Some((file, member)) => (file, format!("!/{member}")),
        None => (text, String::new()),
    };
    Ok(format!("{}{member}", absolute(file.as_ref())?.display()))
}

async fn index(
    args: &Args,
    path: &std::path::Path,
    store: &Store,
    engine: &Arc<EngineSlot>,
    rules: IgnoreRules,
) -> Result<ExitCode> {
    let root = std::fs::canonicalize(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut options = IngestOptions { reindex: args.reindex, prune: args.prune, ..Default::default() };
    if let Some(jobs) = args.jobs {
        options.workers = jobs.max(1);
    }
    let progress = Arc::new(Progress::verbose());
    // The first interrupt keeps finished files; the second one kills.
    tokio::spawn({
        let progress = progress.clone();
        async move {
            shutdown_signal().await;
            eprintln!("stopping; interrupt again to stop at once");
            progress.cancel();
            shutdown_signal().await;
            std::process::exit(130);
        }
    });
    if args.watch {
        watch::watch(store, engine, &root, &rules, &options, &progress).await?;
    } else {
        ingest_tree(store, engine, &root, &rules, &options, &progress).await?;
    }
    let summary = progress.summary();
    println!("{}", serde_json::json!({ "db": store.path(), "summary": summary }));
    let failed = summary.failed > 0 || (progress.is_cancelled() && !args.watch);
    Ok(if failed { ExitCode::FAILURE } else { ExitCode::SUCCESS })
}

fn print_hits(hits: &[Hit], json: bool) -> Result<()> {
    let mut out = std::io::stdout().lock();
    let written = if json {
        writeln!(out, "{}", serde_json::to_string(hits)?)
    } else {
        hits.iter().try_for_each(|hit| {
            let snippet: String = hit.snippet.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(160).collect();
            let Hit { path, file_name, modality, unit, offset, score, .. } = hit;
            writeln!(out, "{path}\t{file_name}\t{modality}\t{unit}:{offset}\t{snippet}\t{score:.3}")
        })
    };
    match written {
        // `wolfe --search ... | head` is not an error.
        Err(err) if err.kind() != std::io::ErrorKind::BrokenPipe => Err(err.into()),
        _ => Ok(()),
    }
}
