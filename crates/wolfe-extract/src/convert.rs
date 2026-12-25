//! Documents that other programs turn into PDF.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tempfile::TempDir;

use crate::proc::{self, Cancel, at_most};
use crate::walk::Walk;
use crate::{MAX_WHOLE_FILE, Modality, Unit};

const TIMEOUT: Duration = Duration::from_secs(300);

/// No network (a manual proxy on a port where nothing listens, in case the desktop's own settings
/// take precedence over the environment) and no macros.
const SETTINGS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Inet/Settings"><prop oor:name="ooInetProxyType" oor:op="fuse"><value>2</value></prop></item>
<item oor:path="/org.openoffice.Inet/Settings"><prop oor:name="ooInetNoProxy" oor:op="fuse"><value></value></prop></item>
<item oor:path="/org.openoffice.Inet/Settings"><prop oor:name="ooInetHTTPProxyName" oor:op="fuse"><value>127.0.0.1</value></prop></item>
<item oor:path="/org.openoffice.Inet/Settings"><prop oor:name="ooInetHTTPProxyPort" oor:op="fuse"><value>9</value></prop></item>
<item oor:path="/org.openoffice.Inet/Settings"><prop oor:name="ooInetHTTPSProxyName" oor:op="fuse"><value>127.0.0.1</value></prop></item>
<item oor:path="/org.openoffice.Inet/Settings"><prop oor:name="ooInetHTTPSProxyPort" oor:op="fuse"><value>9</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="DisableMacrosExecution" oor:op="fuse"><value>true</value></prop></item>
</oor:items>
"#;

/// Private LibreOffice profiles. Each conversion has one to itself, so conversions can run side by
/// side and next to a LibreOffice the user has open. Creating one is slow, hence the pool.
#[derive(Clone, Default)]
pub struct OfficeProfiles(Arc<Mutex<Vec<TempDir>>>);

impl OfficeProfiles {
    fn take(&self) -> Result<TempDir> {
        let pooled = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        match pooled {
            Some(dir) => Ok(dir),
            None => {
                let dir = tempfile::Builder::new().prefix("wolfe-office-").tempdir()?;
                std::fs::create_dir(dir.path().join("user"))?;
                std::fs::write(dir.path().join("user/registrymodifications.xcu"), SETTINGS)?;
                Ok(dir)
            }
        }
    }

    fn give_back(&self, dir: TempDir) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(dir);
    }
}

fn to_pdf(profiles: &OfficeProfiles, path: &Path, out: &Path, cancel: &Cancel) -> Result<PathBuf> {
    let soffice = proc::need("soffice", "documents other than PDF and text (install LibreOffice)")?;
    let profile = profiles.take()?;
    let url = proc::url_path(profile.path());
    let output = proc::run_watched(
        Command::new(soffice)
            .arg(format!("-env:UserInstallation=file://{url}"))
            .args(["--headless", "--norestore", "--nolockcheck", "--convert-to", "pdf", "--outdir"])
            .arg(out)
            .arg(path),
        TIMEOUT,
        cancel,
        at_most(MAX_WHOLE_FILE, out),
    )?;
    // Only reuse a profile that has just worked.
    let pdf = std::fs::read_dir(out)?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.extension() == Some(OsStr::new("pdf")));
    match pdf {
        Some(pdf) => {
            profiles.give_back(profile);
            Ok(pdf)
        }
        // LibreOffice reports success even when it could not read the file.
        None => bail!("LibreOffice could not convert it: {}", String::from_utf8_lossy(&output.stderr).trim()),
    }
}

impl Walk<'_> {
    /// Pictures of the pages, without their text.
    pub fn office_pictures(&mut self, path: &Path, display: &str) -> Result<()> {
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        let pdf = to_pdf(&self.extractor.office_profiles, path, out.path(), &self.cancel)?;
        self.pdf_pages(&pdf, display, false)
    }

    pub fn office(&mut self, path: &Path, display: &str) -> Result<()> {
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        let pdf = to_pdf(&self.extractor.office_profiles, path, out.path(), &self.cancel)?;
        self.pdf(&pdf, display)
    }

    /// Like [`Walk::office`], but `false` if the conversion failed and nothing was sent.
    pub fn converted_pages(&mut self, path: &Path, display: &str) -> Result<bool> {
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        match to_pdf(&self.extractor.office_profiles, path, out.path(), &self.cancel) {
            Ok(pdf) => self.pdf(&pdf, display).map(|()| true),
            Err(_) => self.check().map(|()| false),
        }
    }

    pub fn djvu(&mut self, path: &Path, display: &str) -> Result<()> {
        // The PDF holds only pictures; the text of scanned books comes from another program.
        let mut has_text = false;
        if let Some(djvutxt) = proc::find("djvutxt") {
            match proc::run(Command::new(djvutxt).arg(path), TIMEOUT, &self.cancel) {
                Ok(output) => {
                    // Pages end with a form feed.
                    let text = String::from_utf8_lossy(&output.stdout).into_owned();
                    for (i, page) in text.split('\x0c').enumerate() {
                        has_text |= !page.trim().is_empty();
                        self.text_at(display, Modality::Text, i as u64 + 1, Unit::Page, page)?;
                    }
                }
                Err(e) => drop(self.tolerate(display, Err(e.context("reading the text")))?),
            }
        }
        let converted = self.converted(display, "ddjvu", "DjVu files (install DjVuLibre)", "-format=pdf", path);
        if has_text { self.tolerate(display, converted).map(|_| ()) } else { converted }
    }

    pub fn postscript(&mut self, path: &Path, display: &str) -> Result<()> {
        self.converted(display, "ps2pdf", "PostScript files (install Ghostscript)", "-dSAFER", path)
    }

    fn converted(&mut self, display: &str, tool: &str, purpose: &str, option: &str, path: &Path) -> Result<()> {
        let program = proc::need(tool, purpose)?;
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        let pdf = out.path().join("out.pdf");
        let mut command = Command::new(program);
        command.arg(option).arg(path).arg(&pdf);
        proc::run_watched(&mut command, TIMEOUT, &self.cancel, at_most(MAX_WHOLE_FILE, out.path()))?;
        self.pdf(&pdf, display).with_context(|| format!("after conversion by {tool}"))
    }
}
