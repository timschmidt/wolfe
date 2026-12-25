//! Sound-event tagging with YAMNet (521 AudioSet classes), run by tract on the CPU.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use tract_onnx::prelude::*;

/// One YAMNet frame: 0.96 s of patch plus the STFT's window overhang, at 16 kHz.
const FRAME: usize = 15_600;
/// YAMNet's own hop between frames (0.48 s).
const HOP: usize = 7_680;

/// A class is reported if it was clearly there at some point ...
const PEAK_THRESHOLD: f32 = 0.3;
/// ... or faintly there throughout.
const MEAN_THRESHOLD: f32 = 0.1;
const MAX_EVENTS: usize = 8;

/// A missed voice loses its words for good, while a false alarm costs one wasted (and normally
/// empty) recognition pass, so this is far below the reporting threshold.
const VOICE_THRESHOLD: f32 = 0.08;

/// Classes that can carry intelligible words.
const VOICE_CLASSES: &[&str] = &[
    "Speech",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
    "Speech synthesizer",
    "Shout",
    "Yell",
    "Children shouting",
    "Whispering",
    "Singing",
    "Choir",
    "Chant",
    "Mantra",
    "Child singing",
    "Synthetic singing",
    "Rapping",
    "Vocal music",
    "A capella",
    "Hubbub, speech noise, speech babble",
    "Television",
    "Radio",
];

type Plan = Arc<TypedRunnableModel>;

pub(crate) struct Yamnet {
    plan: Plan,
    classes: Vec<String>,
}

/// Per-class scores of a segment.
pub(crate) struct Scores {
    pub mean: Vec<f32>,
    pub peak: Vec<f32>,
}

impl Yamnet {
    pub fn load(dir: &Path) -> Result<Self> {
        let csv = dir.join("yamnet_class_map.csv");
        let classes = parse_class_map(
            &std::fs::read_to_string(&csv).with_context(|| format!("reading {}", csv.display()))?,
        );
        let model = dir.join("yamnet.onnx");
        let plan = load_plan(&model).with_context(|| format!("loading {}", model.display()))?;
        ensure!(!classes.is_empty(), "{} lists no classes", csv.display());
        Ok(Self { plan, classes })
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    pub fn score(&self, samples: &[f32]) -> Result<Scores> {
        let n = self.classes.len();
        let mut mean = vec![0f32; n];
        let mut peak = vec![0f32; n];
        let starts = frame_starts(samples.len());
        for &start in &starts {
            let mut frame = vec![0f32; FRAME];
            let part = &samples[start..samples.len().min(start + FRAME)];
            frame[..part.len()].copy_from_slice(part);
            let out = self
                .plan
                .run(tvec!(Tensor::from_shape(&[FRAME], &frame)?.into()))?;
            let scores = out[0].to_plain_array_view::<f32>()?;
            ensure!(
                scores.len() == n,
                "YAMNet returned {} scores for {n} classes",
                scores.len()
            );
            for (i, &s) in scores.iter().enumerate() {
                mean[i] += s;
                peak[i] = peak[i].max(s);
            }
        }
        let frames = starts.len().max(1) as f32;
        mean.iter_mut().for_each(|m| *m /= frames);
        Ok(Scores { mean, peak })
    }
}

fn load_plan(path: &Path) -> TractResult<Plan> {
    tract_onnx::onnx()
        .model_for_path(path)?
        .with_input_fact(0, f32::fact([FRAME]).into())?
        .with_outputs_by_name(["output_0"])?
        .into_optimized()?
        .into_runnable()
}

/// Start of every frame: whole frames one hop apart, plus a last one flush with the end.
fn frame_starts(len: usize) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let last = len.saturating_sub(FRAME);
    let mut starts: Vec<usize> = (0..=last).step_by(HOP).collect();
    if starts.last() != Some(&last) {
        starts.push(last);
    }
    starts
}

/// `index,mid,display_name`, where the name may be quoted because it contains commas.
fn parse_class_map(csv: &str) -> Vec<String> {
    csv.lines()
        .skip(1)
        .filter_map(|line| line.splitn(3, ',').nth(2))
        .map(|name| name.trim().trim_matches('"').replace("\"\"", "\""))
        .collect()
}

/// The classes worth telling the user about, most prominent first.
pub(crate) fn events(classes: &[String], scores: &Scores) -> Vec<String> {
    let mut found: Vec<usize> = (0..classes.len())
        .filter(|&i| scores.peak[i] >= PEAK_THRESHOLD || scores.mean[i] >= MEAN_THRESHOLD)
        .collect();
    found.sort_by(|&a, &b| scores.mean[b].total_cmp(&scores.mean[a]));
    // "Silence" between sounds says nothing; on its own it says there is nothing to hear.
    if found.len() > 1 {
        found.retain(|&i| classes[i] != "Silence");
    }
    found.truncate(MAX_EVENTS);
    found.into_iter().map(|i| classes[i].clone()).collect()
}

/// Whether there may be words worth transcribing.
pub(crate) fn has_voice(classes: &[String], scores: &Scores) -> bool {
    classes
        .iter()
        .zip(&scores.peak)
        .any(|(class, &peak)| peak >= VOICE_THRESHOLD && VOICE_CLASSES.contains(&class.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classes(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn class_map_handles_quoted_names() {
        let csv = "index,mid,display_name\n0,/m/09x0r,Speech\n1,/m/0ytgt,\"Child speech, kid speaking\"\n";
        assert_eq!(
            parse_class_map(csv),
            ["Speech", "Child speech, kid speaking"]
        );
    }

    #[test]
    fn frames_cover_everything() {
        assert!(frame_starts(0).is_empty());
        assert_eq!(frame_starts(100), [0]);
        assert_eq!(frame_starts(FRAME), [0]);
        assert_eq!(frame_starts(FRAME + 1), [0, 1]);
        let starts = frame_starts(480_000);
        assert_eq!(starts.last().unwrap() + FRAME, 480_000);
        assert!(starts.windows(2).all(|w| w[1] - w[0] <= HOP));
    }

    #[test]
    fn events_are_ranked_and_silence_is_dropped() {
        let c = classes(&["Silence", "Dog", "Music", "Rain"]);
        let s = Scores {
            mean: vec![0.6, 0.05, 0.4, 0.01],
            peak: vec![1.0, 0.9, 0.8, 0.02],
        };
        assert_eq!(events(&c, &s), ["Music", "Dog"]);
        let s = Scores {
            mean: vec![1.0, 0.0, 0.0, 0.0],
            peak: vec![1.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(events(&c, &s), ["Silence"]);
    }

    #[test]
    fn faint_voices_are_still_transcribed() {
        let c = classes(&["Music", "Singing"]);
        let quiet = Scores {
            mean: vec![0.9, 0.01],
            peak: vec![0.9, 0.1],
        };
        assert!(has_voice(&c, &quiet));
        assert!(events(&c, &quiet).iter().all(|e| e != "Singing"));
        let none = Scores {
            mean: vec![0.9, 0.01],
            peak: vec![0.9, 0.05],
        };
        assert!(!has_voice(&c, &none));
    }
}
