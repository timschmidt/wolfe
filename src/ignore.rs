//! Which files to leave out, and walking a tree without them.

use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use globset::{GlobBuilder, GlobSet, GlobSetBuilder};

#[derive(Debug, Clone, Default)]
pub struct IgnoreRules {
    /// Matched against every file and directory name below the root.
    names: GlobSet,
    /// Absolute files or directories.
    paths: Vec<PathBuf>,
}

impl IgnoreRules {
    /// Entries without a `/` match a name anywhere in the tree and may contain `*`, `?` and
    /// `[...]`; entries with one are paths, relative to the current directory.
    pub fn new(entries: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut names = GlobSetBuilder::new();
        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            // `target/` means the directory `target`, not a path.
            let name = entry.strip_suffix('/').unwrap_or(entry);
            if !name.is_empty() && !name.contains('/') && name != "." && name != ".." {
                let glob = GlobBuilder::new(name)
                    .literal_separator(true)
                    .build()
                    .with_context(|| format!("invalid ignore pattern `{entry}`"))?;
                names.add(glob);
            } else {
                paths.push(absolute(Path::new(entry))?);
            }
        }
        Ok(Self { names: names.build()?, paths })
    }

    /// One entry per line; blank lines and `#` comments are skipped.
    pub fn read_file(path: &Path) -> Result<Vec<String>> {
        let text = fs::read_to_string(path).with_context(|| format!("reading ignore file {}", path.display()))?;
        Ok(text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect())
    }

    /// Also leave out `path` and everything below it.
    pub fn add_path(&mut self, path: PathBuf) {
        self.paths.push(path);
    }

    /// Whether `path`, somewhere below `root`, is to be left out.
    pub fn matches(&self, root: &Path, path: &Path) -> bool {
        if self.paths.iter().any(|ignored| path.starts_with(ignored)) {
            return true;
        }
        // Only names below the root count: indexing `build/docs` while ignoring `build` is fine.
        let below = path.strip_prefix(root).unwrap_or(path);
        below.components().any(|c| matches!(c, Component::Normal(name) if self.names.is_match(name)))
    }
}

/// `path` made absolute, with symlinks resolved when it exists.
pub fn absolute(path: &Path) -> Result<PathBuf> {
    if let Ok(real) = fs::canonicalize(path) {
        return Ok(real);
    }
    let joined = std::path::absolute(path).with_context(|| format!("resolving {}", path.display()))?;
    // Resolve `..` textually, and symlinks in whatever part of the path does exist.
    let mut clean = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other),
        }
    }
    for ancestor in clean.ancestors().skip(1) {
        if let (Ok(real), Ok(rest)) = (fs::canonicalize(ancestor), clean.strip_prefix(ancestor)) {
            return Ok(real.join(rest));
        }
    }
    Ok(clean)
}

/// [`absolute`] for a path that may continue inside a container: `mail.zip!/letter.txt`.
pub fn absolute_member(path: &str) -> Result<String> {
    let (file, member) = match path.find("!/") {
        Some(i) => path.split_at(i),
        None => (path, ""),
    };
    Ok(format!("{}{member}", absolute(Path::new(file))?.display()))
}

/// Every regular file at or below `root`, sorted. Symlinks inside the tree are not followed.
/// Unreadable directories are reported through `warn` and skipped.
pub fn collect_files(root: &Path, rules: &IgnoreRules, mut warn: impl FnMut(String)) -> Result<Vec<PathBuf>> {
    let meta = fs::metadata(root).with_context(|| format!("cannot open {}", root.display()))?;
    if rules.matches(root, root) {
        return Ok(Vec::new());
    }
    if meta.is_file() {
        return Ok(vec![root.to_path_buf()]);
    }
    if !meta.is_dir() {
        bail!("{} is neither a file nor a directory", root.display());
    }
    let mut files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) => {
                warn(format!("{}: {err}", dir.display()));
                continue;
            }
        };
        for entry in entries {
            let (path, kind) = match entry.and_then(|e| Ok((e.path(), e.file_type()?))) {
                Ok(found) => found,
                Err(err) => {
                    warn(format!("{}: {err}", dir.display()));
                    continue;
                }
            };
            if rules.matches(root, &path) {
                continue;
            }
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules(entries: &[&str]) -> IgnoreRules {
        IgnoreRules::new(entries.iter().map(|s| s.to_string())).unwrap()
    }

    #[test]
    fn names_match_below_the_root_only() {
        let r = rules(&["build", "*.log", "target/"]);
        let root = Path::new("/home/build/project");
        assert!(!r.matches(root, Path::new("/home/build/project/a.txt")));
        assert!(r.matches(root, Path::new("/home/build/project/x/build/a.txt")));
        assert!(r.matches(root, Path::new("/home/build/project/x/y.log")));
        assert!(r.matches(root, Path::new("/home/build/project/target/debug")));
        assert!(!r.matches(root, Path::new("/home/build/project/rebuild")));
    }

    #[test]
    fn paths_match_whole_components() {
        let r = rules(&["/data/skip"]);
        assert!(r.matches(Path::new("/data"), Path::new("/data/skip/a")));
        assert!(!r.matches(Path::new("/data"), Path::new("/data/skipped")));
    }

    #[test]
    fn walks_without_ignored_entries_or_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(tmp.path()).unwrap();
        fs::create_dir_all(root.join("a/skip")).unwrap();
        for f in ["b.txt", "a/a.txt", "a/skip/c.txt"] {
            fs::write(root.join(f), "x").unwrap();
        }
        std::os::unix::fs::symlink(root.join("b.txt"), root.join("link")).unwrap();
        let files = collect_files(&root, &rules(&["skip"]), |w| panic!("{w}")).unwrap();
        assert_eq!(files, [root.join("a/a.txt"), root.join("b.txt")]);
        assert_eq!(collect_files(&root.join("b.txt"), &rules(&[]), |_| ()).unwrap(), [root.join("b.txt")]);
        assert!(collect_files(&root.join("nope"), &rules(&[]), |_| ()).is_err());
    }

    #[test]
    fn missing_paths_become_absolute() {
        let tmp = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(tmp.path()).unwrap();
        assert_eq!(absolute(&root.join("x/../y/z")).unwrap(), root.join("y/z"));
    }
}
