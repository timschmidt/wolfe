//! Documents that other programs turn into PDF.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tempfile::TempDir;

use crate::proc;
use crate::walk::Walk;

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

fn to_pdf(profiles: &OfficeProfiles, path: &Path, out: &Path) -> Result<PathBuf> {
    let soffice = proc::need("soffice", "documents other than PDF and text (install LibreOffice)")?;
    let profile = profiles.take()?;
    let url = proc::url_path(profile.path());
    let output = proc::run(
        Command::new(soffice)
            .arg(format!("-env:UserInstallation=file://{url}"))
            .args(["--headless", "--norestore", "--nolockcheck", "--convert-to", "pdf", "--outdir"])
            .arg(out)
            .arg(path),
        TIMEOUT,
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
    pub fn office(&mut self, path: &Path, display: &str) -> Result<()> {
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        let pdf = to_pdf(&self.extractor.office_profiles, path, out.path())?;
        self.pdf(&pdf, display)
    }

    /// Like [`Walk::office`], but `false` if the conversion failed and nothing was sent.
    pub fn converted_pages(&mut self, path: &Path, display: &str) -> Result<bool> {
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        match to_pdf(&self.extractor.office_profiles, path, out.path()) {
            Ok(pdf) => self.pdf(&pdf, display).map(|()| true),
            Err(_) => Ok(false),
        }
    }

    pub fn djvu(&mut self, path: &Path, display: &str) -> Result<()> {
        let ddjvu = proc::need("ddjvu", "DjVu files (install DjVuLibre)")?;
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        let pdf = out.path().join("out.pdf");
        proc::run(Command::new(ddjvu).arg("-format=pdf").arg(path).arg(&pdf), TIMEOUT)?;
        self.pdf(&pdf, display).context("after conversion by ddjvu")
    }

    pub fn postscript(&mut self, path: &Path, display: &str) -> Result<()> {
        let ps2pdf = proc::need("ps2pdf", "PostScript files (install Ghostscript)")?;
        let out = tempfile::Builder::new().prefix("wolfe-pdf-").tempdir()?;
        let pdf = out.path().join("out.pdf");
        proc::run(Command::new(ps2pdf).arg("-dSAFER").arg(path).arg(&pdf), TIMEOUT)?;
        self.pdf(&pdf, display).context("after conversion by ps2pdf")
    }
}
