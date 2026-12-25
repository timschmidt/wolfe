//! Speech recognition (Parakeet TDT) and sound-event tagging (YAMNet), without Python.
//!
//! Sound tagging runs on the CPU with tract. Speech recognition runs with burn, on the GPU through
//! Vulkan or on the CPU. Vulkan comes with the graphics driver, so speech works the same whichever
//! CUDA version is installed, or none.

use std::path::{Path, PathBuf};
#[cfg(feature = "vulkan")]
use std::sync::Arc;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Result, ensure};

#[cfg(feature = "vulkan")]
mod gpu;
mod speech;
mod yamnet;

use speech::Speech;
use yamnet::Yamnet;

/// Everything here expects mono audio at this rate.
pub const SAMPLE_RATE: u32 = 16_000;
/// Longest segment [`Ears::listen`] accepts, in seconds.
pub const MAX_SECONDS: u32 = 30;

/// Where speech recognition runs. Sound tagging always runs on the CPU: it is tiny.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDevice {
    /// A GPU if one works, otherwise the CPU.
    Auto,
    Cpu,
    /// NVIDIA GPU; an error if it cannot be used.
    Cuda,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Heard {
    /// AudioSet class names, most prominent first.
    pub events: Vec<String>,
    pub transcript: String,
}

/// Both models. Sound tagging is loaded with the first segment, and speech recognition the first
/// time a voice is detected.
pub struct Ears {
    yamnet_dir: PathBuf,
    parakeet_dir: PathBuf,
    device: AudioDevice,
    yamnet: OnceLock<Yamnet>,
    speech: Mutex<Option<Speech>>,
    /// The GPU model, once a background thread has got it ready.
    #[cfg(feature = "vulkan")]
    tuned: Arc<Mutex<Tuning>>,
}

/// Preparing the GPU for the first time takes minutes. The CPU does the work until that is done.
#[cfg(feature = "vulkan")]
#[derive(Default)]
enum Tuning {
    #[default]
    NotStarted,
    Running,
    Ready(Box<Speech>),
    /// Finished, or not possible.
    Over,
}

impl Ears {
    /// `yamnet_dir` holds `yamnet.onnx` and `yamnet_class_map.csv`; `parakeet_dir` holds
    /// `encoder-model.onnx` (+ `.data`), `decoder_joint-model.onnx` and `vocab.txt`.
    pub fn new(yamnet_dir: &Path, parakeet_dir: &Path, device: AudioDevice) -> Result<Self> {
        for file in ["yamnet.onnx", "yamnet_class_map.csv"] {
            ensure!(
                yamnet_dir.join(file).is_file(),
                "{file} not found in {}",
                yamnet_dir.display()
            );
        }
        for file in [
            "encoder-model.onnx",
            "encoder-model.onnx.data",
            "decoder_joint-model.onnx",
            "vocab.txt",
        ] {
            ensure!(
                parakeet_dir.join(file).is_file(),
                "{file} not found in {}",
                parakeet_dir.display()
            );
        }
        Ok(Self {
            yamnet_dir: yamnet_dir.to_path_buf(),
            parakeet_dir: parakeet_dir.to_path_buf(),
            device,
            yamnet: OnceLock::new(),
            speech: Mutex::new(None),
            #[cfg(feature = "vulkan")]
            tuned: Default::default(),
        })
    }

    /// Mono 16 kHz samples, at most 30 s.
    pub fn listen(&self, samples: &[f32]) -> Result<Heard> {
        ensure!(
            samples.len() <= (SAMPLE_RATE * MAX_SECONDS) as usize,
            "audio segments may be at most {MAX_SECONDS} s long"
        );
        if samples.is_empty() {
            return Ok(Heard::default());
        }
        let yamnet = self.yamnet()?;
        let scores = yamnet.score(samples)?;
        let events = yamnet::events(yamnet.classes(), &scores);
        let transcript = if yamnet::has_voice(yamnet.classes(), &scores) {
            self.transcribe(samples)?
        } else {
            String::new()
        };
        Ok(Heard { events, transcript })
    }

    /// Recognise speech without checking first whether there is any.
    pub fn transcribe(&self, samples: &[f32]) -> Result<String> {
        let mut speech = self.speech();
        #[cfg(feature = "vulkan")]
        self.tune_in_background(&mut speech)?;
        if speech.is_none() {
            *speech = Some(Speech::load(&self.parakeet_dir, self.device)?);
        }
        let model = speech.as_mut().expect("just loaded");
        match model.transcribe(samples) {
            // The GPU worked when the model was loaded, but not any more (out of memory, say).
            Err(e) if model.is_on_gpu() && self.device == AudioDevice::Auto => {
                eprintln!("speech recognition: {e:#}; continuing on the CPU");
                if let Some(broken) = speech.take() {
                    broken.unload();
                }
                speech
                    .insert(Speech::load(&self.parakeet_dir, AudioDevice::Cpu)?)
                    .transcribe(samples)
            }
            result => result,
        }
    }

    /// On the first ever use of a GPU, keep `speech` on the CPU until the GPU is ready.
    #[cfg(feature = "vulkan")]
    fn tune_in_background(&self, speech: &mut Option<Speech>) -> Result<()> {
        let mut tuning = self.tuned.lock().unwrap_or_else(PoisonError::into_inner);
        match std::mem::replace(&mut *tuning, Tuning::Over) {
            Tuning::NotStarted if self.device == AudioDevice::Auto && speech.is_none() && !gpu::is_tuned() => {
                *speech = Some(Speech::load(&self.parakeet_dir, AudioDevice::Cpu)?);
                *tuning = Tuning::Running;
                let (dir, tuned) = (self.parakeet_dir.clone(), self.tuned.clone());
                std::thread::Builder::new().name("wolfe-tune".into()).spawn(move || {
                    let ready = Speech::load(&dir, AudioDevice::Cuda).and_then(|mut model| {
                        eprintln!(
                            "speech recognition: preparing the GPU in the background, which takes a few minutes \
                             the first time; using the CPU until then"
                        );
                        // A second of quiet noise; it is padded to full length like everything else.
                        let noise: Vec<f32> =
                            (0..SAMPLE_RATE).map(|i| ((i * 7919) % 1000) as f32 * 1e-6).collect();
                        model.transcribe(&noise)?;
                        Ok(model)
                    });
                    let outcome = match ready {
                        Ok(model) => {
                            gpu::set_tuned();
                            if Arc::strong_count(&tuned) == 1 {
                                // Nobody is waiting any more.
                                model.unload();
                                return;
                            }
                            Tuning::Ready(Box::new(model))
                        }
                        Err(e) => {
                            eprintln!("speech recognition: no usable GPU ({e:#}); using the CPU");
                            Tuning::Over
                        }
                    };
                    *tuned.lock().unwrap_or_else(PoisonError::into_inner) = outcome;
                })?;
            }
            Tuning::Running => *tuning = Tuning::Running,
            Tuning::Ready(model) => *speech = Some(*model),
            Tuning::NotStarted | Tuning::Over => {}
        }
        Ok(())
    }

    /// Free the speech model; it is loaded again when next needed.
    pub fn unload(&self) {
        if let Some(speech) = self.speech().take() {
            speech.unload();
        }
        #[cfg(feature = "vulkan")]
        {
            let mut tuning = self.tuned.lock().unwrap_or_else(PoisonError::into_inner);
            if let Tuning::Ready(_) = &*tuning
                && let Tuning::Ready(model) = std::mem::replace(&mut *tuning, Tuning::Over)
            {
                model.unload();
            }
        }
    }

    /// Whether the speech model is loaded, and if so whether it runs on a GPU.
    pub fn speech_on_gpu(&self) -> Option<bool> {
        self.speech().as_ref().map(Speech::is_on_gpu)
    }

    fn speech(&self) -> MutexGuard<'_, Option<Speech>> {
        self.speech.lock().unwrap_or_else(|poisoned| {
            // A panic half way through leaves the decoder in an unknown state: start afresh.
            let mut speech = poisoned.into_inner();
            *speech = None;
            self.speech.clear_poison();
            speech
        })
    }

    fn yamnet(&self) -> Result<&Yamnet> {
        if let Some(yamnet) = self.yamnet.get() {
            return Ok(yamnet);
        }
        let yamnet = Yamnet::load(&self.yamnet_dir)?;
        Ok(self.yamnet.get_or_init(|| yamnet))
    }
}

impl Drop for Ears {
    fn drop(&mut self) {
        // Dropping the model alone would leave its GPU memory with burn.
        self.unload();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ears_are_shared_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Ears>();
    }

    #[test]
    fn missing_models_are_reported_up_front() {
        let dir = Path::new("/nonexistent");
        let error = Ears::new(dir, dir, AudioDevice::Cpu).err().unwrap();
        assert!(error.to_string().contains("yamnet.onnx"), "{error}");
    }
}
