//! The MCP server as a client sees it: the real binary, over real transports.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use rmcp::model::{CallToolRequestParams, CallToolResult};
use rmcp::service::{RoleClient, RunningService};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use rmcp::ServiceExt;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::process::{Child, Command};

type Client = RunningService<RoleClient, ()>;

fn wolfe(dir: &TempDir, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_wolfe"));
    command.arg("--db").arg(dir.path().join("index.lance")).args(args);
    command.env_remove("WOLFE_MCP_TOKEN").env_remove("WOLFE_DB").kill_on_drop(true);
    command
}

async fn connect(dir: &TempDir, args: &[&str]) -> Client {
    let mut command = wolfe(dir, args);
    command.arg("--mcp");
    ().serve(TokioChildProcess::new(command).unwrap()).await.unwrap()
}

async fn call(client: &Client, tool: &str, arguments: Value) -> CallToolResult {
    let arguments = arguments.as_object().unwrap().clone();
    client.call_tool(CallToolRequestParams::new(tool.to_string()).with_arguments(arguments)).await.unwrap()
}

async fn ok(client: &Client, tool: &str, arguments: Value) -> Value {
    let result = call(client, tool, arguments).await;
    assert_ne!(result.is_error, Some(true), "{tool}: {result:?}");
    result.structured_content.unwrap()
}

async fn error(client: &Client, tool: &str, arguments: Value) -> String {
    let result = call(client, tool, arguments).await;
    assert_eq!(result.is_error, Some(true), "{tool}: {result:?}");
    result.content[0].as_text().unwrap().text.clone()
}

fn real(dir: &TempDir) -> PathBuf {
    std::fs::canonicalize(dir.path()).unwrap()
}

#[tokio::test]
async fn an_empty_server_explains_itself() {
    let dir = tempfile::tempdir().unwrap();
    let client = connect(&dir, &[]).await;
    assert!(client.peer_info().unwrap().instructions.as_ref().unwrap().contains("`ingest`"));

    let tools = client.list_all_tools().await.unwrap();
    let mut names: Vec<_> = tools.iter().map(|t| t.name.as_ref()).collect();
    names.sort();
    let all = [
        "cancel_job", "download_models", "ingest", "job_status", "list_files", "list_formats", "read_document", "remove", "search",
        "status", "watch",
    ];
    assert_eq!(names, all);
    for tool in &tools {
        assert!(tool.description.as_ref().is_some_and(|d| d.len() > 20), "{} has no description", tool.name);
        assert!(tool.annotations.is_some() && tool.output_schema.is_some(), "{}", tool.name);
    }

    let status = ok(&client, "status", json!({})).await;
    assert_eq!((&status["files"], &status["jobs_running"]), (&json!(0), &json!(0)));
    assert_eq!(ok(&client, "list_files", json!({})).await["total"], 0);
    assert_eq!(ok(&client, "job_status", json!({})).await, json!({ "jobs": [] }));
    assert_eq!(ok(&client, "remove", json!({ "path": "/nowhere" })).await["records_removed"], 0);

    assert!(error(&client, "search", json!({})).await.contains("either"));
    assert!(error(&client, "ingest", json!({ "path": "relative" })).await.contains("not an absolute path"));
    assert!(error(&client, "ingest", json!({ "path": "/no/such/file" })).await.contains("cannot open"));
    assert!(error(&client, "list_files", json!({ "modalities": ["smell"] })).await.contains("unknown modality"));
    assert!(error(&client, "job_status", json!({ "id": 7 })).await.contains("no job 7"));
    client.cancel().await.unwrap();
}

#[tokio::test]
async fn restrictions_hold() {
    let dir = tempfile::tempdir().unwrap();
    let root = real(&dir).join("docs");
    std::fs::create_dir(&root).unwrap();
    std::os::unix::fs::symlink("/etc", root.join("escape")).unwrap();
    let client = connect(&dir, &["--allow-root", root.to_str().unwrap()]).await;
    let outside = [PathBuf::from("/etc/hostname"), root.join("escape"), root.join("../.."), root.join("escape/passwd")];
    for path in outside {
        for (tool, key) in [("ingest", "path"), ("watch", "path"), ("search", "file")] {
            let message = error(&client, tool, json!({ key: path })).await;
            assert!(message.contains("outside the directories"), "{tool} {}: {message}", path.display());
        }
    }
    client.cancel().await.unwrap();

    let client = connect(&dir, &["--read-only"]).await;
    let names: Vec<_> = client.list_all_tools().await.unwrap().into_iter().map(|t| t.name).collect();
    assert_eq!(names.len(), 6, "{names:?}");
    let refused = client.call_tool(CallToolRequestParams::new("remove").with_arguments(Default::default())).await;
    assert!(refused.is_err(), "a hidden tool must not be callable either");
    client.cancel().await.unwrap();
}

/// Start an HTTP server on a free port; returns its address.
async fn serve_http(dir: &TempDir, token: Option<&str>) -> (Child, String) {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut command = wolfe(dir, &["--mcp-http", "127.0.0.1:0"]);
    if let Some(token) = token {
        command.env("WOLFE_MCP_TOKEN", token);
    }
    let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let line = tokio::time::timeout(Duration::from_secs(20), lines.next_line()).await.unwrap().unwrap().unwrap();
    let url = line.split_whitespace().last().unwrap().to_string();
    (child, url)
}

#[tokio::test]
async fn http_needs_the_token() {
    let dir = tempfile::tempdir().unwrap();
    let (_server, url) = serve_http(&dir, Some("sesame")).await;
    let config = |token: &str| StreamableHttpClientTransportConfig::with_uri(url.clone()).auth_header(token);
    let client = ().serve(StreamableHttpClientTransport::from_config(config("sesame"))).await.unwrap();
    assert_eq!(ok(&client, "status", json!({})).await["files"], 0);
    client.cancel().await.unwrap();
    assert!(().serve(StreamableHttpClientTransport::from_config(config("wrong"))).await.is_err());
    assert!(().serve(StreamableHttpClientTransport::from_uri(url.clone())).await.is_err());

    let output = wolfe(&dir, &["--mcp-http", "0.0.0.0:0"]).output().await.unwrap();
    assert!(!output.status.success(), "must not serve the network without a token");
    assert!(String::from_utf8_lossy(&output.stderr).contains("without a token"));
}

/// A request pretending to be for another host, as after DNS rebinding, or from a web page.
#[tokio::test]
async fn http_rejects_web_pages() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let dir = tempfile::tempdir().unwrap();
    let (_server, url) = serve_http(&dir, None).await;
    let address = url.trim_start_matches("http://").trim_end_matches("/mcp").to_string();
    let request = |host: &str, extra: &str| {
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#;
        format!(
            "POST /mcp HTTP/1.1\r\nHost: {host}\r\n{extra}Accept: application/json, text/event-stream\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };
    let status = async |request: String| {
        let mut stream = tokio::net::TcpStream::connect(&address).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut answer = [0; 12];
        stream.read_exact(&mut answer).await.unwrap();
        String::from_utf8_lossy(&answer[9..]).into_owned()
    };
    assert_eq!(status(request(&address, "")).await, "200");
    assert_eq!(status(request("evil.example", "")).await, "403");
    assert_eq!(status(request(&address, "Origin: https://evil.example\r\n")).await, "403");
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

/// Needs the models, and is slow without a GPU: `cargo test --release -- --ignored`.
#[tokio::test]
#[ignore = "needs the models"]
async fn index_search_read_and_forget() {
    let dir = tempfile::tempdir().unwrap();
    let docs = real(&dir).join("docs");
    let bread = docs.join("bread.md");
    write(&bread, "Knead the dough for ten minutes, let it rise overnight, then bake it in a very hot oven.");
    write(&docs.join("orbit.txt"), "A satellite in low Earth orbit circles the planet about sixteen times a day.");
    write(&docs.join("node_modules/noise.txt"), "This must never be indexed.");
    image::RgbImage::from_pixel(256, 256, image::Rgb([220, 20, 20])).save(docs.join("a.png")).unwrap();
    image::RgbImage::from_pixel(256, 256, image::Rgb([20, 20, 220])).save(docs.join("b.png")).unwrap();

    let client = connect(&dir, &["--ignore", "node_modules"]).await;
    let ingest = json!({ "path": docs, "wait_seconds": 50 });
    let job = ok(&client, "ingest", ingest.clone()).await;
    let job = match job["state"] == "running" {
        true => ok(&client, "job_status", json!({ "id": job["id"], "wait_seconds": 50 })).await["jobs"][0].clone(),
        false => job,
    };
    assert_eq!((&job["state"], &job["progress"]["indexed"]), (&json!("completed"), &json!(4)), "{job}");
    let again = ok(&client, "ingest", ingest).await;
    assert_eq!(again["progress"]["unchanged"], 4, "{again}");

    let hits = ok(&client, "search", json!({ "query": "how to make sourdough", "limit": 1 })).await;
    assert_eq!(hits["results"][0]["path"], json!(bread));
    let hits = ok(&client, "search", json!({ "query": "a plain blue picture", "modalities": ["image"] })).await;
    assert_eq!(hits["results"][0]["path"], json!(docs.join("b.png")));
    let hits = ok(&client, "search", json!({ "file": docs.join("a.png"), "limit": 1 })).await;
    assert_eq!(hits["results"][0]["path"], json!(docs.join("a.png")));
    assert!(hits["results"][0]["score"].as_f64().unwrap() > 0.99);

    let text = ok(&client, "read_document", json!({ "path": bread })).await;
    assert!(text["passages"][0]["text"].as_str().unwrap().contains("Knead"));

    // Changes are picked up while watching, and searches work meanwhile.
    let secret = real(&dir).join("secret");
    write(&secret.join("diary.txt"), "nothing yet");
    std::os::unix::fs::symlink(&secret, docs.join("link")).unwrap();
    let watch = ok(&client, "watch", json!({ "path": docs })).await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    write(&secret.join("diary.txt"), "My secret: whales are enormous sea creatures.");
    write(&docs.join("new/whale.txt"), "Blue whales are the largest animals that have ever lived.");
    std::fs::remove_file(docs.join("orbit.txt")).unwrap();
    let mut paths = Vec::new();
    for _ in 0..60 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        let hits = ok(&client, "search", json!({ "query": "enormous sea creature" })).await;
        paths = hits["results"].as_array().unwrap().iter().map(|h| h["path"].clone()).collect();
        if paths[0] == json!(docs.join("new/whale.txt")) && !paths.contains(&json!(docs.join("orbit.txt"))) {
            break;
        }
    }
    assert_eq!(paths[0], json!(docs.join("new/whale.txt")));
    assert!(!paths.contains(&json!(docs.join("orbit.txt"))), "{paths:?}");
    let listed = ok(&client, "list_files", json!({})).await.to_string();
    assert!(!listed.contains("diary"), "links must not be followed: {listed}");
    assert!(error(&client, "remove", json!({ "path": docs })).await.contains("cancel it first"));
    let stopped = ok(&client, "cancel_job", json!({ "id": watch["id"] })).await;
    assert_eq!(stopped["state"], "cancelled");

    // Two jobs working on the same new files store them once.
    write(&docs.join("late/tea.txt"), "Green tea is steeped at eighty degrees.");
    let jobs = [ok(&client, "ingest", json!({ "path": docs, "wait_seconds": 0 })).await,
        ok(&client, "ingest", json!({ "path": docs.join("late"), "wait_seconds": 0 })).await];
    for job in jobs {
        let job = ok(&client, "job_status", json!({ "id": job["id"], "wait_seconds": 50 })).await;
        assert_eq!(job["jobs"][0]["state"], "completed", "{job}");
    }
    let tea = ok(&client, "read_document", json!({ "path": docs.join("late/tea.txt") })).await;
    assert_eq!(tea["total"], 1, "{tea}");

    ok(&client, "remove", json!({ "path": docs })).await;
    assert_eq!(ok(&client, "status", json!({})).await["files"], 0);
    assert!(bread.exists(), "only the index forgets");
    client.cancel().await.unwrap();
}
