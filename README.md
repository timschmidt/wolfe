# Wolfe

Multimodal semantic file search for intelligently investigating your files.

Describe what you are looking for and Wolfe finds it: in text, documents, code, pictures, recordings, videos,
e-mail, archives, databases and 3D models. Agents can do the same through the built-in
[MCP server](#for-ai-agents-mcp).

Local only. Your data stays on your computer; the network is used once, to download the models.

## How it works

Wolfe is written in Rust, inference included. There is no Python.

| Job | Model |
|---|---|
| Embedding text, images and sound in one space | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) |
| Speech recognition, 25 European languages | [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) |
| Sound events ("Dog", "Music", "Siren") | [YAMNet](https://huggingface.co/zeropointnine/yamnet-onnx) |

Files are taken apart into text, images and half-minute pieces of sound. Each piece is embedded and stored in a
[LanceDB](https://lancedb.com) table next to its path and position. A query is embedded the same way, and the
closest pieces are the results.

```mermaid
flowchart LR
    F[File] --> D{Format}
    D -->|text, notebook, database| T[Text]
    D -->|document| P[PDF] --> T
    P --> I[Page images]
    D -->|picture| I
    D -->|3D model| V[Rendered views] --> I
    V --> T
    D -->|video| K[Keyframes] --> I
    D -->|video| S[Subtitles] --> T
    D -->|audio, video| A[Sound]
    A --> R[Transcript and sound events] --> T
    D -->|archive, e-mail| M[Members] --> F
    T --> E[EmbeddingGemma 2]
    I --> E
    A --> E
    E --> L[(LanceDB)]
```

## Install

You need Rust 1.96 or newer, `protoc`, a C compiler and CMake:

```bash
cargo install --locked --git https://github.com/timschmidt/wolfe wolfe
wolfe --download-models   # about 4 GB, once
```

Or use the container from [wolfe-podman](https://github.com/timschmidt/wolfe-podman), which includes everything.

These programs are used if they are on `PATH`; without one, only its formats cannot be indexed:

| Program | Needed for |
|---|---|
| LibreOffice (`soffice`) | office documents |
| `ffmpeg`, `ffprobe` | audio, video, and AVIF and PSD pictures |
| `heif-dec` or `heif-convert` (libheif) | HEIC and HEIF pictures |
| [F3D](https://f3d.app) 3 or newer (`f3d`) | 3D models |
| `unrar` or `7z` | `.rar`, `.cbr` |
| `ddjvu` (DjVuLibre) | DjVu |
| `ps2pdf` (Ghostscript) | PostScript |

### GPU

With an NVIDIA GPU, Wolfe uses it automatically; otherwise it runs on the CPU, more slowly. The same binary works
with **CUDA 12** and **CUDA 13**. Only two libraries of the toolkit are needed at run time, and none at build time:
cuBLAS (`libcublas`, `libcublasLt`) and NVRTC (`libnvrtc`, `libnvrtc-builtins`). CUDA 13 needs driver 580 or newer.
Speech recognition uses Vulkan, which is part of the graphics driver. It has to be tuned for your GPU once, which takes
several minutes of running time. That happens in the background, with the CPU doing the work until then.

## Use

```bash
wolfe --path ~/Documents                      # index a file or directory
wolfe --search "error handling in rust"       # search
wolfe --search-file photo.jpg                 # search by example
wolfe --path ~/Documents --watch              # keep the index up to date
```

Indexing again only processes files that have changed. More examples:

```bash
wolfe --search "invoice from the plumber" --ext pdf --after 2026-01-01
wolfe --search "a dog barking" --modality audio --under ~/Videos
wolfe --search "quarterly numbers" --range 10:20 --json
wolfe --path ~/Projects --ignore node_modules --ignore target --ignore '*.log'
```

Results are printed as tab-separated path, file name, kind of content, position, text and similarity, or as JSON.
Files inside archives and e-mails appear as `/home/me/mail.zip!/letter.txt`.

### Options

| Option | |
|---|---|
| `-p, --path PATH` | Index a file, or a directory and everything below it |
| `--search TEXT` | Search for content matching a description |
| `--search-file FILE` | Search for content similar to a file |
| `--mcp`, `--mcp-http ADDRESS:PORT` | Serve agents, see below |
| `--remove PATH` | Remove a file or directory from the index |
| `--status` | Show what is in the index |
| `--download-models` | Download the models and exit |
| `--db PATH` | Where the index is kept (default `wolfe.lance`, or `WOLFE_DB`) |
| `--device DEVICE` | `auto`, `cpu`, `cuda` or `cuda:N` |
| `--low-memory` | Use less GPU memory by running speech recognition on the CPU |
| `--ignore NAME\|PATH`, `--ignore-file FILE` | Leave out names (wildcards allowed) or paths |
| `--watch`, `--reindex`, `--prune`, `--jobs N` | With `--path`: follow changes; redo unchanged files; forget deleted files; files read at once |
| `--limit N`, `--range START:END`, `--one-per-file`, `--json` | Which results to show, and how |
| `--under PATH`, `--ext EXT`, `--modality KIND`, `--after DATE`, `--before DATE` | Restrict the search |
| `--task TASK` | `retrieval`, `code`, `question-answering` or `text-matching` |

## For AI agents (MCP)

See the [agent guide](docs/agents.md) for a read-only setup, example tool calls and index updates.

`wolfe --mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server on stdin and stdout. For
Claude Code:

```bash
claude mcp add wolfe -- wolfe --mcp --db ~/wolfe.lance --allow-root ~/Documents
```

For clients with a configuration file:

```json
{
  "mcpServers": {
    "wolfe": {
      "command": "wolfe",
      "args": ["--mcp", "--db", "/home/me/wolfe.lance", "--allow-root", "/home/me/Documents"]
    }
  }
}
```

| Tool | |
|---|---|
| `search` | Find content by description or by example, with filters |
| `read_document` | Read the text stored for a file, transcripts included |
| `list_files`, `list_formats`, `status` | See what is indexed and what can be |
| `ingest`, `watch` | Index in the background, once or continuously |
| `job_status`, `cancel_job` | Follow and stop background work |
| `remove` | Forget a file or directory |
| `download_models` | Fetch the models |

- `--allow-root DIR` (repeatable) limits which files agents can have indexed or use as examples. Without it, they can
  read whatever you can. Searches cover the whole index either way.
- `--read-only` leaves out every tool that changes the index.
- The models are loaded when first needed and freed after 10 minutes without use (`--idle-unload MINUTES`).
  About 0.5 GB of GPU memory stays in use until the server exits.

To serve several agents, or a container, use HTTP:

```bash
export WOLFE_MCP_TOKEN=$(openssl rand -hex 32)
wolfe --mcp-http 127.0.0.1:8000 --db ~/wolfe.lance --allow-root ~/Documents
claude mcp add --transport http wolfe http://127.0.0.1:8000/mcp --header "Authorization: Bearer $WOLFE_MCP_TOKEN"
```

The token is optional on a loopback address, but without one every user of the computer can use the server. On other
addresses it is required. The connection is not encrypted, so put a TLS proxy in front of it on untrusted networks, and
name the host clients use with `--allow-host`.

## Supported files

- **Text**: any UTF-8 file, and other encodings for known extensions such as `.txt` `.md` `.csv` `.json` `.xml` `.log`
- **Documents**: `.pdf` `.epub` `.djvu` `.ps` `.eps` `.html`, and through LibreOffice `.doc(x)` `.xls(x)` `.ppt(x)`
  `.odt` `.ods` `.odp` `.rtf` `.svg` `.vsd(x)` `.wpd` and many more
- **Images**: `.avif` `.bmp` `.gif` `.heic` `.heif` `.jpg` `.png` `.psd` `.tif` `.webp`
- **Audio**: `.aac` `.aiff` `.au` `.flac` `.m4a` `.mp3` `.ogg` `.opus` `.wav` `.wma`
- **Video**: `.3gp` `.avi` `.m2ts` `.m4v` `.mkv` `.mov` `.mp4` `.mpg` `.ts` `.webm`
- **3D**: `.3ds` `.glb` `.gltf` `.obj` `.ply` `.stl` `.vtk` and its relatives, `.wrl` `.x3d`
- **Archives and comics**: `.zip` `.tar` (plain, gz, bz2, xz) `.7z` `.rar` `.cbz` `.cbr` `.cb7` `.cbt`
- **E-mail**: `.eml` `.mbox`, with attachments
- **Data**: `.sqlite` `.sqlite3` `.db3` `.ipynb`

The full list is in [`formats.rs`](crates/wolfe-extract/src/formats.rs).

## Coming from an earlier version

- **Indexes have to be rebuilt.** Vectors of the old model mean nothing to the new one. Wolfe recognises an old index
  and leaves it alone; move or delete it, or choose another `--db`.
- The Python environment is no longer used and can be deleted.
- `--python`, `--script`, `--translate`, `--qwen-max-memory` and `--device mps` are gone. Music is no longer described
  in words: it is embedded as sound, so searching for "slow piano" compares with the music itself.
- Transcription covers 25 European languages. Whisper knew more, such as Japanese and Arabic.
- Documents can no longer make LibreOffice fetch linked pictures from the web.

## Development

```bash
cargo test --workspace                           # without models
cargo test --workspace --release -- --ignored    # with models
```

| Crate | |
|---|---|
| `wolfe` | Index, ingest, watch, search, command line, MCP server |
| `crates/wolfe-extract` | Takes files apart |
| `crates/wolfe-audio` | Speech recognition and sound events |
| `crates/embeddinggemma2` | EmbeddingGemma 2 on CPU and CUDA ([vendored](crates/embeddinggemma2/README.md)) |
