//! Model files: pinned to exact revisions, checked against known hashes, stored in the standard
//! Hugging Face cache.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

/// A file to fetch: path in the repository, size, and SHA-256 for the large ones.
struct RemoteFile(&'static str, u64, Option<&'static str>);

struct Repo {
    id: &'static str,
    revision: &'static str,
    files: &'static [RemoteFile],
}

const EMBEDDER: Repo = Repo {
    id: "google/embeddinggemma-2",
    revision: "f9972ac22e696a105c482202646979e33e4b5a1e",
    files: &[
        RemoteFile("config.json", 4455, None),
        RemoteFile("config_sentence_transformers.json", 1565, None),
        RemoteFile("processor_config.json", 1788, None),
        RemoteFile("preprocessor_config.json", 511, None),
        RemoteFile("tokenizer_config.json", 1599, None),
        RemoteFile(
            "tokenizer.json",
            32_170_510,
            Some("4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
        ),
        RemoteFile(
            "model.safetensors",
            1_488_915_288,
            Some("197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
        ),
    ],
};

/// NVIDIA's Parakeet TDT 0.6B v3 (CC-BY-4.0), exported to ONNX by the parakeet-rs project.
const SPEECH: Repo = Repo {
    id: "altunenes/parakeet-rs",
    revision: "6dc29320cd91b7f89552bd27cf2042faebc65f70",
    files: &[
        RemoteFile("parakeet-tdt-0.6b-v3/vocab.txt", 93_939, None),
        RemoteFile(
            "parakeet-tdt-0.6b-v3/decoder_joint-model.onnx",
            72_584_074,
            Some("9ce45c12b84c88366e259d51701eb6061bb40a8f3caee486fb7c3fe52ac131ac"),
        ),
        RemoteFile(
            "parakeet-tdt-0.6b-v3/encoder-model.onnx",
            3_437_572,
            Some("8f72233edd8175da74950bbcec59f4fe8405455f6e038cdb2e530c54ab0d46ed"),
        ),
        RemoteFile(
            "parakeet-tdt-0.6b-v3/encoder-model.onnx.data",
            2_476_376_064,
            Some("40c1f3a0455a376fe906eb6caab976231bf0420df1e4e70929b11fba1410ccbc"),
        ),
    ],
};

/// Google's YAMNet, exported to ONNX.
const SOUNDS: Repo = Repo {
    id: "zeropointnine/yamnet-onnx",
    revision: "ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf",
    files: &[
        RemoteFile("yamnet_class_map.csv", 14_096, None),
        RemoteFile("yamnet.onnx", 16_093_603, Some("1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19")),
    ],
};

/// Recorded in every index: vectors from different models cannot be compared.
pub const EMBEDDING_MODEL: &str = "google/embeddinggemma-2";
pub const EMBEDDING_DIM: i32 = 768;

/// Where each model lives on disk.
#[derive(Debug, Clone)]
pub struct ModelDirs {
    pub embedder: PathBuf,
    pub speech: PathBuf,
    pub sounds: PathBuf,
}

/// Return the model directories, downloading whatever is missing.
///
/// With every file present this touches no network at all.
pub fn ensure_models() -> Result<ModelDirs> {
    // Several jobs may ask at once; the others then find the files in place.
    static DOWNLOADING: Mutex<()> = Mutex::new(());
    let _guard = DOWNLOADING.lock().unwrap_or_else(PoisonError::into_inner);
    let cache = hub_cache()?;
    Ok(ModelDirs {
        embedder: ensure_repo(&cache, &EMBEDDER)?,
        speech: ensure_repo(&cache, &SPEECH)?.join("parakeet-tdt-0.6b-v3"),
        sounds: ensure_repo(&cache, &SOUNDS)?,
    })
}

/// Bytes still to be downloaded; zero when Wolfe can run offline.
pub fn missing_bytes() -> Result<u64> {
    let cache = hub_cache()?;
    let mut missing = 0;
    for repo in [&EMBEDDER, &SPEECH, &SOUNDS] {
        let dir = snapshot_dir(&cache, repo);
        missing += repo.files.iter().filter(|f| !is_present(&dir, f)).map(|f| f.1).sum::<u64>();
    }
    Ok(missing)
}

/// The cache directory the Hugging Face libraries use, by the same rules.
fn hub_cache() -> Result<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = var("HF_HUB_CACHE") {
        return Ok(dir);
    }
    if let Some(dir) = var("HF_HOME") {
        return Ok(dir.join("hub"));
    }
    let base = match var("XDG_CACHE_HOME") {
        Some(dir) => dir,
        None => var("HOME").context("neither HF_HOME nor HOME is set")?.join(".cache"),
    };
    Ok(base.join("huggingface/hub"))
}

fn snapshot_dir(cache: &Path, repo: &Repo) -> PathBuf {
    cache.join(format!("models--{}", repo.id.replace('/', "--"))).join("snapshots").join(repo.revision)
}

fn is_present(dir: &Path, file: &RemoteFile) -> bool {
    fs::metadata(dir.join(file.0)).is_ok_and(|m| m.is_file() && m.len() == file.1)
}

fn ensure_repo(cache: &Path, repo: &Repo) -> Result<PathBuf> {
    let dir = snapshot_dir(cache, repo);
    for file in repo.files {
        if !is_present(&dir, file) {
            download(&dir, repo, file)
                .with_context(|| format!("downloading {} from {}", file.0, repo.id))?;
        }
    }
    Ok(dir)
}

fn download(dir: &Path, repo: &Repo, file: &RemoteFile) -> Result<()> {
    let RemoteFile(name, size, sha256) = *file;
    let target = dir.join(name);
    let parent = target.parent().context("model file has no parent directory")?;
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;

    if size > 50_000_000 {
        eprintln!("downloading {} {name} ({} MB)", repo.id, size / 1_000_000);
    }
    let url = format!("https://huggingface.co/{}/resolve/{}/{name}", repo.id, repo.revision);
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_recv_body(Some(Duration::from_secs(4 * 3600)))
        .build()
        .into();
    let mut body = agent.get(&url).call()?.into_body().into_reader();

    // Download beside the target and rename, so an interrupted download is never mistaken for a
    // complete file. The process id keeps two Wolfes from writing the same partial file.
    let partial = parent.join(format!(".{}.{}.part", target.file_name().unwrap_or_default().display(), std::process::id()));
    let written = (|| {
        let mut out = File::create(&partial)?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        let mut total = 0u64;
        loop {
            let n = body.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            ensure!(total <= size, "server sent more than the expected {size} bytes");
            hash.update(&buffer[..n]);
            out.write_all(&buffer[..n])?;
        }
        out.sync_all()?;
        ensure!(total == size, "got {total} of {size} bytes; try again");
        if let Some(expected) = sha256 {
            let actual: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
            if actual != expected {
                bail!("SHA-256 mismatch: expected {expected}, got {actual}");
            }
        }
        Ok(())
    })();
    match written.and_then(|()| Ok(fs::rename(&partial, &target)?)) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&partial);
            Err(err)
        }
    }
}
