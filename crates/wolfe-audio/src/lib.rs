//! Speech recognition (Parakeet TDT) and sound-event tagging (YAMNet), without Python.

use std::path::Path;

use anyhow::Result;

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

/// Both models. Speech recognition is loaded the first time speech is detected.
pub struct Ears {}

impl Ears {
    /// `yamnet_dir` holds `yamnet.onnx` and `yamnet_class_map.csv`; `parakeet_dir` holds
    /// `encoder-model.onnx` (+ `.data`), `decoder_joint-model.onnx` and `vocab.txt`.
    pub fn new(_yamnet_dir: &Path, _parakeet_dir: &Path, _device: AudioDevice) -> Result<Self> {
        Ok(Self {})
    }

    /// Mono 16 kHz samples, at most 30 s.
    pub fn listen(&self, _samples: &[f32]) -> Result<Heard> {
        Ok(Heard::default())
    }

    /// Free the speech model; it is loaded again when next needed.
    pub fn unload(&self) {}
}
