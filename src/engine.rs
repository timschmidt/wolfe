//! The models, loaded on demand and shared by ingest and search.

use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use embeddinggemma2::{AudioClip, Device, EmbeddingGemma2, Input, Precision, PreparedInput};
use serde::{Deserialize, Serialize};
use wolfe_audio::{AudioDevice, Ears};
use wolfe_extract::{Extractor, Heard, Item, Outcome, Payload, SAMPLE_RATE, Sink};

use crate::models::{self, ModelDirs};

/// The embedding model's context window.
const MAX_TOKENS: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    /// The first NVIDIA GPU if it works, otherwise the CPU.
    Auto,
    Cpu,
    Cuda(usize),
}

impl std::str::FromStr for DeviceChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            _ => match s.strip_prefix("cuda:").map(str::parse) {
                Some(Ok(n)) => Ok(Self::Cuda(n)),
                _ => Err("expected auto, cpu, cuda or cuda:N".into()),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub device: DeviceChoice,
    /// Run speech recognition on the CPU, leaving the GPU to the embedding model.
    pub low_memory: bool,
}

/// What a query is for; selects the instruction the model was trained with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum, rmcp::schemars::JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[schemars(crate = "rmcp::schemars")]
pub enum Task {
    /// Find content about something.
    #[default]
    Retrieval,
    /// Find code from a description.
    Code,
    /// Find an answer to a question.
    QuestionAnswering,
    /// Find text that means the same.
    TextMatching,
}

impl Task {
    fn prompt_name(self) -> &'static str {
        match self {
            Self::Retrieval => "SearchQuery",
            Self::Code => "CodeRetrieval",
            Self::QuestionAnswering => "QuestionAnswering",
            Self::TextMatching => "STS",
        }
    }
}

pub struct Engine {
    model: EmbeddingGemma2,
    device: Device,
    ears: Ears,
    /// Last, so that it is dropped after everything that uses memory.
    _memory: FreedMemory,
}

impl Engine {
    /// Load the embedding model, downloading missing files first. Speech recognition loads later,
    /// when there is something to listen to.
    pub fn load(options: &EngineOptions) -> Result<Self> {
        let dirs = models::ensure_models()?;
        let (mut model, device) = load_embedder(&dirs, options.device)?;
        model.max_text_tokens = Some(MAX_TOKENS);
        let audio_device = match (device, options.device) {
            (Device::Cpu, _) => AudioDevice::Cpu,
            _ if options.low_memory => AudioDevice::Cpu,
            // Speech recognition always uses the first GPU, so leave it alone if another was asked for.
            (_, DeviceChoice::Cuda(n)) if n != 0 => AudioDevice::Cpu,
            _ => AudioDevice::Auto,
        };
        let ears = Ears::new(&dirs.sounds, &dirs.speech, audio_device)?;
        Ok(Self { model, device, ears, _memory: FreedMemory(device) })
    }

    pub fn device(&self) -> String {
        self.device.to_string()
    }

    pub fn listen(&self, samples: &[f32]) -> Result<Heard> {
        let heard = self.ears.listen(samples)?;
        Ok(Heard { events: heard.events, transcript: heard.transcript })
    }

    /// Whether the embedding model works at all, for telling a bad input from a lost GPU.
    pub fn check(&self) -> Result<()> {
        self.embed_query(Task::Retrieval, "test").map(drop)
    }

    /// The CPU half of embedding (tokenising, resizing, spectrograms); safe to run on any thread.
    pub fn prepare(&self, item: &Item) -> Result<PreparedInput> {
        let input = match &item.payload {
            Payload::Text(text) => {
                let title = item.path.rsplit('/').next().unwrap_or(&item.path);
                Input::text(plain(&format!("title: {title} | text: {text}")))
            }
            Payload::Image(image) => Input::image(image.clone()),
            Payload::Audio(samples) => Input::audio(AudioClip::new(samples.clone(), SAMPLE_RATE)),
        };
        self.model.prepare_input(&input)
    }

    pub fn embed(&self, inputs: &[PreparedInput]) -> Result<Vec<Vec<f32>>> {
        self.model.embed_prepared(inputs)
    }

    pub fn embed_query(&self, task: Task, text: &str) -> Result<Vec<f32>> {
        self.model.embed_text(Some(task.prompt_name()), &plain(text))
    }

    /// A vector for searching by example: the first page, picture, half minute of sound or
    /// passage of a file.
    pub fn embed_example(&self, path: &Path) -> Result<Vec<f32>> {
        struct First<'a>(&'a Engine, Option<Result<Vec<f32>>>);
        impl Sink for First<'_> {
            fn item(&mut self, item: Item) -> Result<()> {
                self.1 = Some(self.0.prepare(&item).and_then(|p| {
                    self.0.embed(&[p])?.pop().context("the model returned no embedding")
                }));
                bail!("found")
            }
            fn warn(&mut self, _: &str, _: String) {}
        }
        let mut first = First(self, None);
        let extractor = Extractor { listener: None, ..Default::default() };
        let outcome = extractor.extract(path, &mut first);
        match (first.1, outcome) {
            (Some(vector), _) => vector,
            (None, Err(err)) => Err(err),
            (None, Ok(Outcome::Unsupported)) => bail!("{} is not a supported format", path.display()),
            (None, Ok(Outcome::Extracted)) => bail!("{} has no content to search by", path.display()),
        }
    }
}

/// Returns the memory of a dropped engine to the system.
struct FreedMemory(Device);

impl Drop for FreedMemory {
    fn drop(&mut self) {
        if let Device::Cuda { ordinal, .. } = self.0 {
            // A lost GPU has nothing to give back.
            let _ = embeddinggemma2::gpu::release_unused_memory(ordinal);
        }
        // The C library also keeps gigabytes of freed memory for later.
        // SAFETY: may be called at any time.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
    }
}

fn load_embedder(dirs: &ModelDirs, choice: DeviceChoice) -> Result<(EmbeddingGemma2, Device)> {
    let load = |device: Device| {
        let model = EmbeddingGemma2::load_on(&dirs.embedder, device).context("loading the embedding model")?;
        anyhow::Ok((model, device))
    };
    // bf16 is the checkpoint's own format, but its fast kernels need an Ampere or newer GPU.
    let cuda = |ordinal| {
        load(Device::Cuda { ordinal, precision: Precision::Bf16 }).or_else(|first| {
            load(Device::Cuda { ordinal, precision: Precision::F32 }).map_err(|_| first)
        })
    };
    match choice {
        DeviceChoice::Cpu => load(Device::Cpu),
        DeviceChoice::Cuda(n) => cuda(n),
        DeviceChoice::Auto => cuda(0).or_else(|err| {
            eprintln!("no usable NVIDIA GPU, running on the CPU ({err:#})");
            load(Device::Cpu)
        }),
    }
}

/// The model takes `<|image|>` and its like as places to insert an image. In a file they are just text.
fn plain(text: &str) -> Cow<'_, str> {
    match ["<|image|>", "<|audio|>", "<|video|>"].iter().any(|marker| text.contains(marker)) {
        true => Cow::Owned(text.replace("<|", "< |")),
        false => Cow::Borrowed(text),
    }
}

/// Loads the engine when first needed and can drop it again after a period without use.
pub struct EngineSlot {
    options: EngineOptions,
    state: Mutex<(Option<Arc<Engine>>, Instant)>,
}

impl EngineSlot {
    pub fn new(options: EngineOptions) -> Self {
        Self { options, state: Mutex::new((None, Instant::now())) }
    }

    fn state(&self) -> MutexGuard<'_, (Option<Arc<Engine>>, Instant)> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The engine, loading it if necessary. Blocks; concurrent callers wait for one load.
    pub fn get(&self) -> Result<Arc<Engine>> {
        let mut state = self.state();
        state.1 = Instant::now();
        if let Some(engine) = &state.0 {
            return Ok(engine.clone());
        }
        let engine = Arc::new(Engine::load(&self.options)?);
        *state = (Some(engine.clone()), Instant::now());
        Ok(engine)
    }

    /// Load the models afresh next time, because `engine` has stopped working.
    pub fn discard(&self, engine: &Arc<Engine>) {
        let mut state = self.state();
        if state.0.as_ref().is_some_and(|current| Arc::ptr_eq(current, engine)) {
            state.0 = None;
        }
    }

    /// The device in use, or `None` while no model is loaded. Does not wait for a load.
    pub fn device(&self) -> Option<String> {
        self.state.try_lock().ok()?.0.as_ref().map(|e| e.device())
    }

    /// Free the models if nobody has used them for `idle`.
    pub fn unload_if_idle(&self, idle: Duration) {
        let Ok(mut state) = self.state.try_lock() else { return };
        match &state.0 {
            // Someone still holds the engine, so the idle period has not even started.
            Some(engine) if Arc::strong_count(engine) > 1 => state.1 = Instant::now(),
            Some(_) if state.1.elapsed() >= idle => state.0 = None,
            _ => {}
        }
    }
}
