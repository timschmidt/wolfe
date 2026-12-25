//! CAD and 3D models, seen through F3D.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::walk::Walk;
use crate::{Modality, Unit, pictures, proc};

const TIMEOUT: Duration = Duration::from_secs(300);

/// Name, viewing direction, and which way is up.
const VIEWS: [(&str, &str, &str); 7] = [
    ("front", "-Z", "+Y"),
    ("back", "+Z", "+Y"),
    ("left", "+X", "+Y"),
    ("right", "-X", "+Y"),
    ("top", "-Y", "+Z"),
    ("bottom", "+Y", "-Z"),
    ("isometric", "-1,-1,-1", "+Y"),
];

const FACTS: [&str; 10] = [
    "Found a reader for",
    "Number of files:",
    "Number of actors:",
    "Scene bounding box:",
    "Camera position:",
    "Camera focal point:",
    "Camera view up:",
    "data output ",
    "Version:",
    "Description:",
];

fn strip_colours(text: &str) -> String {
    let mut out = String::new();
    let mut parts = text.split("\x1b[");
    out.push_str(parts.next().unwrap_or_default());
    for part in parts {
        let end = part.find(|c: char| !(c.is_ascii_digit() || c == ';')).unwrap_or(part.len());
        out.push_str(part[end..].strip_prefix('m').unwrap_or(&part[end..]));
    }
    out
}

impl Walk<'_> {
    pub fn cad(&mut self, path: &Path, display: &str) -> Result<()> {
        let f3d = proc::need("f3d", "CAD and 3D models")?;
        let name = display.rsplit('/').next().unwrap_or(display);
        let output = proc::run(
            Command::new(&f3d).args(["--no-config", "--no-render", "--verbose=debug"]).arg(path),
            TIMEOUT,
            &self.cancel,
        )
        .context("reading the model")?;
        let output = [output.stdout, output.stderr].concat();
        let output = strip_colours(&String::from_utf8_lossy(&output));
        // The temporary name of an archive member means nothing to anyone.
        let facts = output
            .lines()
            .map(str::trim)
            .filter(|line| FACTS.iter().any(|fact| line.starts_with(fact)))
            .map(|line| line.replace(&*path.to_string_lossy(), name));
        let extension = name.rsplit_once('.').map_or("", |(_, e)| e);
        let mut text = format!("3D model {name}, format {extension}.\n");
        facts.for_each(|fact| text.push_str(&format!("{fact}\n")));
        self.text_at(display, Modality::CadText, 0, Unit::View, &text)?;

        let dir = tempfile::Builder::new().prefix("wolfe-cad-").tempdir()?;
        let picture = dir.path().join("view.png");
        for (i, (view, direction, up)) in VIEWS.iter().enumerate() {
            let _ = std::fs::remove_file(&picture);
            proc::run(
                Command::new(&f3d)
                    .args(["--no-config", "--resolution", "1024,1024", "--camera-orthographic"])
                    .arg(format!("--camera-direction={direction}"))
                    .arg(format!("--camera-view-up={up}"))
                    .args(["--axis=0", "--grid=0", "--filename=0", "--metadata=0", "--loading-progress=0"])
                    .args(["--animation-progress=0", "--background-color=#ffffff", "--edges=1", "--output"])
                    .arg(&picture)
                    .arg(path),
                TIMEOUT,
                &self.cancel,
            )
            .with_context(|| format!("rendering the {view} view (F3D must be able to render offscreen)"))?;
            if !picture.exists() {
                bail!("F3D did not write a picture; it must be able to render offscreen");
            }
            self.image(display, i as u64, Unit::View, format!("3D model, {view} view"), pictures::load(&picture, &self.cancel)?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn colours_are_removed() {
        assert_eq!(super::strip_colours("\x1b[1;31mred\x1b[0m plain"), "red plain");
    }
}
