//! Speech recognition with NVIDIA's Parakeet TDT 0.6B v3 (25 European languages), run by burn.

use std::path::Path;

use anyhow::{Result, anyhow};
use parakeet_rs::{ExecutionConfig, ExecutionProvider, ParakeetTDT, TimestampMode, Transcriber};

use crate::{AudioDevice, MAX_SECONDS, SAMPLE_RATE};

pub(crate) struct Speech {
    model: ParakeetTDT,
    on_gpu: bool,
}

impl Speech {
    pub fn load(dir: &Path, device: AudioDevice) -> Result<Self> {
        match device {
            AudioDevice::Cpu => Self::on_cpu(dir),
            AudioDevice::Cuda => Self::on_gpu(dir),
            AudioDevice::Auto => Self::on_gpu(dir).or_else(|e| {
                eprintln!("speech recognition: no usable GPU ({e:#}); using the CPU");
                Self::on_cpu(dir)
            }),
        }
    }

    /// Free the model, including the GPU memory burn would otherwise keep for later.
    pub fn unload(self) {
        let on_gpu = self.on_gpu;
        drop(self);
        #[cfg(feature = "vulkan")]
        if on_gpu {
            crate::gpu::release_memory();
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = on_gpu;
    }

    pub fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        // burn reports device problems (out of memory, a lost device) by panicking. parakeet-rs
        // already turns those into errors; this covers anything it misses.
        let mut samples = samples.to_vec();
        if self.on_gpu {
            // Every new length makes burn tune its kernels again, which takes a minute or more.
            // With a single length that happens once.
            samples.resize((SAMPLE_RATE * MAX_SECONDS) as usize, 0.0);
        }
        let model = &mut self.model;
        let result = catch(|| {
            model.transcribe_samples(samples, SAMPLE_RATE, 1, Some(TimestampMode::Words))
        })?;
        Ok(result
            .map_err(|e| anyhow!("speech recognition failed: {e}"))?
            .text
            .trim()
            .to_string())
    }

    fn on_cpu(dir: &Path) -> Result<Self> {
        Ok(Self {
            model: open(dir, ExecutionProvider::BurnCpu)?,
            on_gpu: false,
        })
    }

    #[cfg(feature = "vulkan")]
    fn on_gpu(dir: &Path) -> Result<Self> {
        crate::gpu::prepare()?;
        Ok(Self {
            model: open(dir, ExecutionProvider::BurnWgpu)?,
            on_gpu: true,
        })
    }

    #[cfg(not(feature = "vulkan"))]
    fn on_gpu(_dir: &Path) -> Result<Self> {
        Err(anyhow!(
            "this build has no GPU support for speech recognition (feature `vulkan`)"
        ))
    }
}

fn open(dir: &Path, provider: ExecutionProvider) -> Result<ParakeetTDT> {
    let config = ExecutionConfig::new().with_execution_provider(provider);
    catch(|| ParakeetTDT::from_pretrained(dir, Some(config)))?
        .map_err(|e| anyhow!("loading the speech model from {}: {e}", dir.display()))
}

/// Run `f`, turning a panic into an error.
pub(crate) fn catch<T>(f: impl FnOnce() -> T) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown panic");
        anyhow!("{message}")
    })
}
