//! Syntax highlighting to per-line HTML (inline styles), via syntect.

use std::sync::OnceLock;

use syntect::easy::HighlightLines;
use syntect::highlighting::{Theme, ThemeSet};
use syntect::html::{IncludeBackground, styled_line_to_highlighted_html};
use syntect::parsing::{SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;

const DARK_THEME: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>name</key><string>LlamaDark</string>
<key>settings</key><array>
<dict><key>settings</key><dict><key>foreground</key><string>#D4D4D4</string><key>background</key><string>#1A1A1A</string></dict></dict>
<dict><key>scope</key><string>comment, punctuation.definition.comment</string><key>settings</key><dict><key>foreground</key><string>#7F848E</string></dict></dict>
<dict><key>scope</key><string>string, punctuation.definition.string</string><key>settings</key><dict><key>foreground</key><string>#98C379</string></dict></dict>
<dict><key>scope</key><string>constant.numeric, constant.language, constant.character</string><key>settings</key><dict><key>foreground</key><string>#D19A66</string></dict></dict>
<dict><key>scope</key><string>keyword, storage, keyword.operator.word</string><key>settings</key><dict><key>foreground</key><string>#C678DD</string></dict></dict>
<dict><key>scope</key><string>keyword.operator, punctuation.separator</string><key>settings</key><dict><key>foreground</key><string>#ABB2BF</string></dict></dict>
<dict><key>scope</key><string>entity.name.function, support.function, meta.function-call, variable.function</string><key>settings</key><dict><key>foreground</key><string>#61AFEF</string></dict></dict>
<dict><key>scope</key><string>entity.name.type, entity.name.class, support.type, support.class, storage.type</string><key>settings</key><dict><key>foreground</key><string>#E5C07B</string></dict></dict>
<dict><key>scope</key><string>entity.name.tag, entity.other.attribute-name.class, entity.name.selector, meta.selector</string><key>settings</key><dict><key>foreground</key><string>#E06C75</string></dict></dict>
<dict><key>scope</key><string>support.type.property-name, entity.other.attribute-name, variable.other.member, meta.property-name</string><key>settings</key><dict><key>foreground</key><string>#56B6C2</string></dict></dict>
<dict><key>scope</key><string>variable.parameter, variable.other.readwrite, variable.language</string><key>settings</key><dict><key>foreground</key><string>#E06C75</string></dict></dict>
<dict><key>scope</key><string>support.constant, constant.other, entity.name.constant</string><key>settings</key><dict><key>foreground</key><string>#56B6C2</string></dict></dict>
<dict><key>scope</key><string>markup.heading</string><key>settings</key><dict><key>foreground</key><string>#E06C75</string></dict></dict>
</array></dict></plist>"#;

fn syntaxes() -> &'static SyntaxSet {
    static SS: OnceLock<SyntaxSet> = OnceLock::new();
    SS.get_or_init(SyntaxSet::load_defaults_newlines)
}

fn theme(dark: bool) -> &'static Theme {
    static DARK: OnceLock<Theme> = OnceLock::new();
    static LIGHT: OnceLock<Theme> = OnceLock::new();
    if dark {
        DARK.get_or_init(|| {
            ThemeSet::load_from_reader(&mut std::io::Cursor::new(DARK_THEME)).expect("theme")
        })
    } else {
        LIGHT.get_or_init(|| {
            ThemeSet::load_defaults()
                .themes
                .remove("InspiredGitHub")
                .expect("theme")
        })
    }
}

fn find_syntax(hint: &str) -> &'static SyntaxReference {
    let ss = syntaxes();
    let hint = hint.trim().to_lowercase();
    let token = match hint.as_str() {
        "sh" | "shell" | "bash" | "zsh" | "console" => "sh",
        "ts" | "typescript" | "tsx" | "jsx" => "js",
        "toml" | "ini" | "cfg" => "yaml",
        h => h,
    };
    ss.find_syntax_by_token(token)
        .or_else(|| ss.find_syntax_by_extension(token))
        .unwrap_or_else(|| ss.find_syntax_plain_text())
}

/// Syntax hint from a file path (extension or well-known name).
pub fn hint_for_path(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name {
        "Makefile" => "make".into(),
        "Dockerfile" => "sh".into(),
        "Cargo.lock" => "toml".into(),
        _ => name
            .rsplit_once('.')
            .map(|(_, e)| e.to_string())
            .unwrap_or_default(),
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Highlight `code`, returning one HTML fragment per line (without trailing newline).
pub fn highlight_lines(code: &str, hint: &str, dark: bool) -> Vec<String> {
    // Very large inputs are shown plain to keep the UI responsive.
    if code.len() > 300_000 {
        return code.lines().map(escape).collect();
    }
    let syntax = find_syntax(hint);
    let mut h = HighlightLines::new(syntax, theme(dark));
    let mut out = Vec::new();
    for line in LinesWithEndings::from(code) {
        let html = match h.highlight_line(line, syntaxes()) {
            Ok(regions) => styled_line_to_highlighted_html(&regions, IncludeBackground::No)
                .unwrap_or_else(|_| escape(line)),
            Err(_) => escape(line),
        };
        // The line's own newline can end up inside the last token's <span> (Python
        // does this), where trimming the end wouldn't reach it. A line has no other
        // newline, so drop them all.
        out.push(html.replace(['\n', '\r'], ""));
    }
    out
}

/// Highlight a whole snippet as a single HTML string.
///
/// Results are cached: markdown is re-rendered while a reply streams and when
/// views remount, and highlighting is by far the slowest part of that.
pub fn highlight(code: &str, hint: &str, dark: bool) -> String {
    use std::collections::HashMap;
    use std::hash::{Hash, Hasher};
    use std::sync::Mutex;

    /// Cached HTML by hash of (code, hint, dark), and its total size.
    static CACHE: Mutex<Option<(HashMap<u64, String>, usize)>> = Mutex::new(None);
    const MAX_BYTES: usize = 16 << 20;

    let key = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (code, hint, dark).hash(&mut h);
        h.finish()
    };
    if let Some(hit) = CACHE
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|(m, _)| m.get(&key).cloned())
    {
        return hit;
    }
    let html = highlight_lines(code, hint, dark).join("\n");
    let mut guard = CACHE.lock().unwrap();
    let (map, bytes) = guard.get_or_insert_with(Default::default);
    if *bytes + html.len() > MAX_BYTES {
        map.clear();
        *bytes = 0;
    }
    *bytes += html.len();
    map.insert(key, html.clone());
    html
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_rust_and_escapes() {
        let lines = highlight_lines("fn main() {\n    let x = \"<a>\";\n}\n", "rs", true);
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("<span"));
        assert!(lines[1].contains("&lt;a&gt;"));
        assert!(!lines[1].contains("<a>"));
    }

    #[test]
    fn python_lines_have_no_newlines_inside_spans() {
        let code = "def f(n):\n    \"\"\"Doc.\"\"\"\n    return True\n\nprint(f(2))  # True\n";
        let lines = highlight_lines(code, "python", true);
        assert_eq!(lines.len(), 5);
        assert!(lines.iter().all(|l| !l.contains('\n')), "{lines:#?}");
        assert_eq!(highlight(code, "python", true).matches('\n').count(), 4);
    }

    #[test]
    fn hints() {
        assert_eq!(hint_for_path("src/main.rs"), "rs");
        assert_eq!(hint_for_path("Makefile"), "make");
        let lines = highlight_lines("echo hi | grep h", "bash", false);
        assert_eq!(lines.len(), 1);
    }
}
