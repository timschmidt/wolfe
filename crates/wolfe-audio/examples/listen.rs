//! Tag and transcribe WAV files (16 kHz mono), with timings:
//! `cargo run --release -p wolfe-audio --example listen -- <yamnet dir> <parakeet dir> <auto|cpu|cuda> <wav|unload>...`

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use wolfe_audio::{AudioDevice, Ears, MAX_SECONDS, SAMPLE_RATE};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [yamnet, parakeet, device, files @ ..] = args.as_slice() else {
        bail!("usage: listen <yamnet dir> <parakeet dir> <auto|cpu|cuda> <wav|unload>...");
    };
    let device = match device.as_str() {
        "auto" => AudioDevice::Auto,
        "cpu" => AudioDevice::Cpu,
        "cuda" => AudioDevice::Cuda,
        other => bail!("unknown device {other}"),
    };
    let ears = Ears::new(Path::new(yamnet), Path::new(parakeet), device)?;
    for file in files {
        if file == "unload" {
            ears.unload();
            continue;
        }
        let samples = read_wav(file).with_context(|| format!("reading {file}"))?;
        for segment in samples.chunks((SAMPLE_RATE * MAX_SECONDS) as usize) {
            let start = Instant::now();
            let heard = ears.listen(segment)?;
            println!(
                "{file}: {:.1} s of audio in {:.2} s (speech on GPU: {:?})\n  events: {}\n  transcript: {}",
                segment.len() as f32 / SAMPLE_RATE as f32,
                start.elapsed().as_secs_f32(),
                ears.speech_on_gpu(),
                heard.events.join(", "),
                heard.transcript
            );
        }
    }
    Ok(())
}

fn read_wav(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != SAMPLE_RATE || spec.channels != 1 || spec.bits_per_sample != 16 {
        bail!("expected 16-bit mono at {SAMPLE_RATE} Hz");
    }
    Ok(reader
        .samples::<i16>()
        .map(|s| s.map(|s| s as f32 / 32768.0))
        .collect::<Result<_, _>>()?)
}
