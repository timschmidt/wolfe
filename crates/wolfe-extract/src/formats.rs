//! Which extensions Wolfe understands, and how each is handled.

/// How a file is taken apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Read as it is.
    Text,
    Html,
    Pdf,
    /// Converted to PDF by LibreOffice.
    Office,
    Epub,
    /// Converted to PDF by `ddjvu`.
    Djvu,
    /// Converted to PDF by Ghostscript's `ps2pdf`.
    PostScript,
    Image,
    Audio,
    Video,
    /// Rendered by F3D.
    Cad,
    Archive,
    Email,
    Mailbox,
    Sqlite,
    Notebook,
}

/// A group of formats, for showing to people and agents.
#[derive(Debug, Clone, Copy)]
pub struct Category {
    pub name: &'static str,
    /// External programs needed, if any.
    pub requires: &'static [&'static str],
    pub kind: Kind,
    pub extensions: &'static [&'static str],
}

const CATEGORIES: &[Category] = &[
    Category {
        name: "Plain text (and any other UTF-8 file)",
        requires: &[],
        kind: Kind::Text,
        extensions: &[
            ".cfg", ".csv", ".ics", ".ini", ".json", ".jsonl", ".log", ".md", ".rst", ".srt", ".tab", ".toml", ".tsv",
            ".txt", ".vtt", ".xml", ".yaml", ".yml",
        ],
    },
    Category {
        name: "Web pages",
        requires: &["soffice (optional)"],
        kind: Kind::Html,
        extensions: &[".htm", ".html", ".xhtml"],
    },
    Category { name: "PDF", requires: &[], kind: Kind::Pdf, extensions: &[".pdf"] },
    Category { name: "E-books", requires: &[], kind: Kind::Epub, extensions: &[".epub"] },
    Category { name: "DjVu", requires: &["ddjvu"], kind: Kind::Djvu, extensions: &[".djv", ".djvu"] },
    Category { name: "PostScript", requires: &["ps2pdf"], kind: Kind::PostScript, extensions: &[".eps", ".ps"] },
    Category {
        name: "Documents through LibreOffice",
        requires: &["soffice"],
        kind: Kind::Office,
        extensions: &[
            ".dbf", ".dif", ".doc", ".docm", ".docx", ".dot", ".dotm", ".dotx", ".fodg", ".fodp", ".fods", ".fodt",
            ".mht", ".mhtml", ".odb", ".odc", ".odf", ".odg", ".odm", ".odp", ".ods", ".odt", ".otg", ".oth", ".otm",
            ".otp", ".ots", ".ott", ".pot", ".potm", ".potx", ".pps", ".ppsm", ".ppsx", ".ppt", ".pptm", ".pptx",
            ".rtf", ".sda", ".sdc", ".sdd", ".sdw", ".slk", ".svg", ".sxc", ".sxd", ".sxg", ".sxi", ".sxm", ".sxw",
            ".uof", ".uop", ".uos", ".uot", ".vdx", ".vsd", ".vsdx", ".wp", ".wp4", ".wp5", ".wp6", ".wp7", ".wpd",
            ".xls", ".xlsb", ".xlsm", ".xlsx", ".xlt", ".xltm", ".xltx",
        ],
    },
    Category {
        name: "Images",
        requires: &["ffmpeg (for avif and psd)", "heif-dec or heif-convert (for heic and heif)"],
        kind: Kind::Image,
        extensions: &[
            ".avif", ".bmp", ".gif", ".heic", ".heif", ".jpeg", ".jpg", ".png", ".psd", ".tif", ".tiff", ".webp",
        ],
    },
    Category {
        name: "Audio",
        requires: &["ffmpeg"],
        kind: Kind::Audio,
        extensions: &[
            ".aac", ".aif", ".aiff", ".au", ".flac", ".m4a", ".mp3", ".oga", ".ogg", ".opus", ".wav", ".wma",
        ],
    },
    Category {
        name: "Video",
        requires: &["ffmpeg", "ffprobe"],
        kind: Kind::Video,
        extensions: &[
            ".3gp", ".avi", ".m2ts", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".webm",
        ],
    },
    Category {
        name: "CAD / 3D models",
        requires: &["f3d"],
        kind: Kind::Cad,
        extensions: &[
            ".3ds", ".glb", ".gltf", ".obj", ".ply", ".stl", ".vti", ".vtk", ".vtm", ".vtp", ".vtr", ".vts", ".vtu",
            ".wrl", ".x3d",
        ],
    },
    Category {
        name: "Archives and comics",
        requires: &["unrar or 7z (for rar and cbr)"],
        kind: Kind::Archive,
        extensions: &[
            ".7z", ".cb7", ".cbr", ".cbt", ".cbz", ".rar", ".tar", ".tar.bz2", ".tar.gz", ".tar.xz", ".tbz2", ".tgz",
            ".txz", ".zip",
        ],
    },
    Category { name: "E-mail messages", requires: &[], kind: Kind::Email, extensions: &[".eml"] },
    Category { name: "Mailboxes", requires: &[], kind: Kind::Mailbox, extensions: &[".mbox"] },
    Category { name: "SQLite databases", requires: &[], kind: Kind::Sqlite, extensions: &[".db3", ".sqlite", ".sqlite3"] },
    Category { name: "Notebooks", requires: &[], kind: Kind::Notebook, extensions: &[".ipynb"] },
];

/// Every supported format by category.
pub fn supported() -> &'static [Category] {
    CATEGORIES
}

/// How to handle a file with this name; `None` if the extension is not known (it may still be text).
pub fn kind_of(name: &str) -> Option<Kind> {
    let name = name.to_lowercase();
    let base = name.rsplit('/').next().unwrap_or(&name);
    let mut found: Option<(usize, Kind)> = None;
    for category in CATEGORIES {
        for ext in category.extensions {
            // The stem must not be empty, so a file called `.log` has no extension. Longest wins.
            if base.len() > ext.len() && base.ends_with(ext) && found.is_none_or(|(len, _)| ext.len() > len) {
                found = Some((ext.len(), category.kind));
            }
        }
    }
    found.map(|(_, kind)| kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_extensions() {
        assert_eq!(kind_of("/a/b/Report.PDF"), Some(Kind::Pdf));
        assert_eq!(kind_of("x.tar.gz"), Some(Kind::Archive));
        assert_eq!(kind_of("x.gz"), None);
        assert_eq!(kind_of(".log"), None);
        assert_eq!(kind_of("Makefile"), None);
        assert_eq!(kind_of("a.wp"), Some(Kind::Office));
    }

    #[test]
    fn extensions_are_unique_and_lowercase() {
        let mut seen = std::collections::HashSet::new();
        for ext in supported().iter().flat_map(|c| c.extensions) {
            assert!(ext.starts_with('.') && *ext == ext.to_lowercase(), "{ext}");
            assert!(seen.insert(*ext), "{ext} listed twice");
        }
    }
}
