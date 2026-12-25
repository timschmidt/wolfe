//! Tests with the real models:
//! `cargo test --release -p wolfe-audio -- --ignored --test-threads=1`
//!
//! The models are looked up in WOLFE_YAMNET_DIR and WOLFE_PARAKEET_DIR, else in the Hugging Face
//! cache. The speech is made with `flite`, which has to be installed.

use std::path::{Path, PathBuf};
use std::process::Command;

use wolfe_audio::{AudioDevice, Ears, SAMPLE_RATE};

const SENTENCE: &str =
    "The old lighthouse stood at the edge of the bay for more than a hundred years.";

fn snapshot(variable: &str, repo: &str, subfolder: &str) -> PathBuf {
    if let Some(dir) = std::env::var_os(variable) {
        return dir.into();
    }
    let home = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is not set"))
                .join(".cache/huggingface")
        });
    let snapshots = home.join("hub").join(repo).join("snapshots");
    std::fs::read_dir(&snapshots)
        .unwrap_or_else(|e| panic!("{}: {e}", snapshots.display()))
        .map(|entry| entry.unwrap().path().join(subfolder))
        .find(|dir| dir.is_dir())
        .expect("no snapshot in the Hugging Face cache")
}

fn ears(device: AudioDevice) -> Ears {
    let yamnet = snapshot("WOLFE_YAMNET_DIR", "models--zeropointnine--yamnet-onnx", "");
    let parakeet = snapshot(
        "WOLFE_PARAKEET_DIR",
        "models--altunenes--parakeet-rs",
        "parakeet-tdt-0.6b-v3",
    );
    Ears::new(&yamnet, &parakeet, device).unwrap()
}

fn speech(name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.wav"));
    // The "slt" voice speaks at 16 kHz.
    let status = Command::new("flite")
        .args(["-voice", "slt", "-t", SENTENCE, "-o"])
        .arg(&path)
        .status()
        .expect("flite is needed for this test");
    assert!(status.success());
    let mut reader = hound::WavReader::open(&path).unwrap();
    assert_eq!(reader.spec().sample_rate, SAMPLE_RATE);
    let samples = reader
        .samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect();
    std::fs::remove_file(&path).unwrap();
    samples
}

/// Lower case words without punctuation.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
                .to_lowercase()
        })
        .collect()
}

#[test]
#[ignore = "needs the YAMNet model"]
fn sounds_without_a_voice_are_not_transcribed() {
    let ears = ears(AudioDevice::Auto);

    let silence = ears.listen(&vec![0.0; 5 * SAMPLE_RATE as usize]).unwrap();
    assert_eq!(silence.events, ["Silence"]);
    assert_eq!(silence.transcript, "");

    let tone: Vec<f32> = (0..5 * SAMPLE_RATE)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / SAMPLE_RATE as f32).sin())
        .collect();
    let tone = ears.listen(&tone).unwrap();
    assert!(!tone.events.is_empty());
    assert!(
        !tone.events.iter().any(|e| e == "Speech"),
        "{:?}",
        tone.events
    );
    assert_eq!(tone.transcript, "");

    assert_eq!(
        ears.speech_on_gpu(),
        None,
        "the speech model was loaded for nothing"
    );
}

#[test]
#[ignore = "needs both models and flite"]
fn speech_is_transcribed_from_several_threads() {
    let ears = ears(AudioDevice::Auto);
    let samples = speech("threads");
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                let heard = ears.listen(&samples).unwrap();
                assert!(
                    heard.events.iter().any(|e| e == "Speech"),
                    "{:?}",
                    heard.events
                );
                assert_eq!(words(&heard.transcript), words(SENTENCE));
            });
        }
    });
    assert!(ears.speech_on_gpu().is_some());
    ears.unload();
    assert_eq!(ears.speech_on_gpu(), None);
    // Loaded again on demand.
    assert_eq!(
        words(&ears.listen(&samples).unwrap().transcript),
        words(SENTENCE)
    );
}

#[test]
#[ignore = "needs both models and flite"]
fn speech_is_transcribed_on_the_cpu() {
    let ears = ears(AudioDevice::Cpu);
    assert_eq!(
        words(&ears.transcribe(&speech("cpu")).unwrap()),
        words(SENTENCE)
    );
    assert_eq!(ears.speech_on_gpu(), Some(false));
}
