//! Splits text into overlapping chunks at natural boundaries.

/// Preferred chunk length in bytes: a few paragraphs, well inside the embedding model's context.
pub const TARGET: usize = 1600;
/// How much of the previous chunk is repeated, so a passage cut in two is still found.
pub const OVERLAP: usize = 200;

/// A piece of a longer text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk<'a> {
    pub text: &'a str,
    /// Byte offset of `text` in the original.
    pub offset: usize,
}

/// Split with the default sizes.
pub fn chunks(text: &str) -> Vec<Chunk<'_>> {
    chunks_with(text, TARGET, OVERLAP)
}

/// Split into chunks of at most `target` bytes (more only if one character is longer than that),
/// repeating about `overlap` bytes. Surrounding white space is trimmed; blank text gives nothing.
pub fn chunks_with(text: &str, target: usize, overlap: usize) -> Vec<Chunk<'_>> {
    let target = target.max(4);
    let overlap = overlap.min(target / 2);
    let mut out = Vec::new();
    let mut start = 0;
    loop {
        start += text[start..].len() - text[start..].trim_start().len();
        if start >= text.len() {
            break;
        }
        let end = if text.len() - start <= target {
            text.len()
        } else {
            let limit = floor(text, start + target).max(start + first_char_len(&text[start..]));
            break_before(text, start, limit)
        };
        out.push(Chunk { text: text[start..end].trim_end(), offset: start });
        if end >= text.len() {
            break;
        }
        start = overlap_start(text, start, end, overlap);
    }
    out
}

fn first_char_len(text: &str) -> usize {
    text.chars().next().map_or(1, char::len_utf8)
}

/// The largest char boundary not above `index`.
pub(crate) fn floor(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// The best place to end a chunk in the second half of `start..limit`.
fn break_before(text: &str, start: usize, limit: usize) -> usize {
    let from = floor(text, start + (limit - start) / 2);
    let window = &text[from..limit];
    let paragraph = window.rfind("\n\n").map(|i| i + 2);
    let line = || window.rfind('\n').map(|i| i + 1);
    let sentence = || {
        let mut best = None;
        let mut previous = ' ';
        for (i, c) in window.char_indices() {
            if c.is_whitespace() && matches!(previous, '.' | '!' | '?' | ':' | ';') {
                best = Some(i);
            } else if matches!(c, '。' | '！' | '？') {
                best = Some(i + c.len_utf8());
            }
            previous = c;
        }
        best
    };
    let word = || window.rfind(char::is_whitespace);
    match paragraph.or_else(line).or_else(sentence).or_else(word) {
        Some(i) if from + i > start => from + i,
        _ => limit,
    }
}

/// Where the chunk after `start..end` begins: at a line, else a word, about `overlap` bytes back.
fn overlap_start(text: &str, start: usize, end: usize, overlap: usize) -> usize {
    if overlap == 0 {
        return end;
    }
    let from = floor(text, end.saturating_sub(overlap));
    if from <= start {
        return end;
    }
    let window = &text[from..end];
    let next = |found: Option<usize>| found.map(|i| from + i).filter(|&i| i < end);
    next(window.find('\n').map(|i| i + 1))
        .or_else(|| next(window.char_indices().find(|(_, c)| c.is_whitespace()).map(|(i, c)| i + c.len_utf8())))
        .unwrap_or(from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(text: &str, target: usize, overlap: usize) -> Vec<Chunk<'_>> {
        let chunks = chunks_with(text, target, overlap);
        let mut covered = 0;
        for c in &chunks {
            assert_eq!(&text[c.offset..c.offset + c.text.len()], c.text);
            assert!(!c.text.trim().is_empty());
            assert!(c.text.len() <= target.max(4));
            if c.offset > covered {
                assert!(text[covered..c.offset].trim().is_empty(), "lost text before {}", c.offset);
            }
            covered = c.offset + c.text.len();
        }
        assert!(text[covered.min(text.len())..].trim().is_empty());
        chunks
    }

    #[test]
    fn short_and_blank() {
        assert!(chunks("").is_empty());
        assert!(chunks(" \n\t ").is_empty());
        assert_eq!(chunks("  hi \n"), vec![Chunk { text: "hi", offset: 2 }]);
    }

    #[test]
    fn prefers_paragraphs_and_overlaps() {
        let text = (0..40).map(|i| format!("Paragraph {i}. It says something.\n\n")).collect::<String>();
        let chunks = check(&text, 200, 50);
        assert!(chunks.len() > 5);
        assert!(chunks.iter().all(|c| c.text.starts_with("Paragraph") && c.text.ends_with('.')));
        assert!(chunks.windows(2).all(|w| w[1].offset > w[0].offset));
        assert!(chunks.windows(2).any(|w| w[1].offset < w[0].offset + w[0].text.len()));
    }

    #[test]
    fn never_splits_characters() {
        check(&"日本語のとても長い文章".repeat(100), 100, 20);
        check(&"🦀".repeat(300), 5, 2);
        check(&"x".repeat(5000), 1600, 200);
        check(&"é ".repeat(3000), 33, 7);
    }
}
