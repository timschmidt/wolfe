//! Readable text from HTML, without a browser.

/// Tags that end a line.
const BLOCKS: &[&str] = &[
    "address", "article", "aside", "blockquote", "body", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
    "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "option", "p",
    "pre", "section", "table", "title", "tr", "ul",
];
/// Elements whose content is not text.
const HIDDEN: &[&str] = &["script", "style", "template", "noscript", "svg"];

/// The visible text, one line per block element.
pub fn to_text(html: &str) -> String {
    let mut raw = String::with_capacity(html.len() / 2);
    let mut rest = html;
    // Line breaks in the source only count inside `<pre>`.
    let mut preformatted = false;
    let add = |raw: &mut String, text: &str, preformatted: bool| {
        if preformatted { raw.push_str(text) } else { raw.push_str(&text.replace(['\n', '\r'], " ")) }
    };
    while let Some(open) = rest.find('<') {
        add(&mut raw, &rest[..open], preformatted);
        rest = &rest[open..];
        if let Some(comment) = rest.strip_prefix("<!--") {
            rest = comment.find("-->").map_or("", |i| &comment[i + 3..]);
            continue;
        }
        let after = &rest[1..];
        if !after.starts_with(|c: char| c.is_ascii_alphabetic() || matches!(c, '/' | '!' | '?')) {
            raw.push_str("&lt;");
            rest = after;
            continue;
        }
        let Some(close) = tag_end(after) else { break };
        let tag = &after[..close];
        rest = &after[close + 1..];
        let name: String = tag
            .trim_start_matches('/')
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if name == "pre" {
            preformatted = !tag.starts_with('/');
        }
        if HIDDEN.contains(&name.as_str()) && !tag.starts_with('/') && !tag.ends_with('/') {
            rest = skip_element(rest, &name);
        } else if BLOCKS.contains(&name.as_str()) {
            raw.push('\n');
        } else if name == "td" || name == "th" {
            raw.push(' ');
        }
    }
    if !rest.starts_with('<') {
        add(&mut raw, rest, preformatted);
    }
    let text = html_escape::decode_html_entities(&raw);
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let words = line.split_whitespace().collect::<Vec<_>>();
        if !words.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&words.join(" "));
        }
    }
    out
}

/// The `>` that ends a tag, which may have `>` inside quoted attributes.
fn tag_end(tag: &str) -> Option<usize> {
    let mut quote = None;
    for (i, c) in tag.char_indices() {
        match (quote, c) {
            (None, '>') => return Some(i),
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), c) if q == c => quote = None,
            _ => {}
        }
    }
    // An unbalanced quote: settle for the first bracket.
    tag.find('>')
}

/// What follows the matching end tag.
fn skip_element<'a>(rest: &'a str, name: &str) -> &'a str {
    let mut from = 0;
    while let Some(i) = rest[from..].find("</") {
        let at = from + i + 2;
        if rest.get(at..at + name.len()).is_some_and(|t| t.eq_ignore_ascii_case(name)) {
            return rest[at..].find('>').map_or("", |i| &rest[at + i + 1..]);
        }
        from = at;
    }
    ""
}

#[cfg(test)]
mod tests {
    use super::to_text;

    #[test]
    fn extracts_visible_text() {
        let html = "<html><head><title>T &amp; Q</title><style>p{}</style></head><body><!-- no --><p>One <b>two</b>\n three</p>\
                    <SCRIPT>if (a<b) x('</p>')</SCRIPT><div title='a>b'>caf&eacute; 1 < 2</div><td>x</td><td>y</td></body></html>";
        assert_eq!(to_text(html), "T & Q\nOne two three\ncafé 1 < 2\nx y");
    }

    #[test]
    fn survives_broken_markup() {
        assert_eq!(to_text("a <b"), "a");
        assert_eq!(to_text("<script>never closed"), "");
        assert_eq!(to_text("plain"), "plain");
        assert_eq!(to_text("a\nb<pre>c\nd</pre>e\nf"), "a b\nc\nd\ne f");
        assert_eq!(to_text("<p title=\"oops>text</p>"), "text");
    }
}
