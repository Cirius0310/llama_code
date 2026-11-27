//! Syntax highlighting to per-line HTML (inline styles), via syntect.

use std::sync::OnceLock;

use syntect::easy::HighlightLines;
use syntect::highlighting::{HighlightState, Theme, ThemeSet};
use syntect::html::{IncludeBackground, styled_line_to_highlighted_html};
use syntect::parsing::{ParseState, SyntaxReference, SyntaxSet};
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

/// Inputs longer than this are shown plain, to keep the UI responsive.
const MAX_HIGHLIGHT: usize = 300_000;

/// One line (with its newline, if it has one) as HTML, without the newline.
fn line_html(h: &mut HighlightLines, line: &str) -> String {
    let html = match h.highlight_line(line, syntaxes()) {
        Ok(regions) => styled_line_to_highlighted_html(&regions, IncludeBackground::No)
            .unwrap_or_else(|_| escape(line)),
        Err(_) => escape(line),
    };
    // The line's own newline can end up inside the last token's <span> (Python
    // does this), where trimming the end wouldn't reach it. A line has no other
    // newline, so drop them all.
    html.replace(['\n', '\r'], "")
}

/// Highlight `code`, returning one HTML fragment per line (without trailing newline).
pub fn highlight_lines(code: &str, hint: &str, dark: bool) -> Vec<String> {
    if code.len() > MAX_HIGHLIGHT {
        return code.lines().map(escape).collect();
    }
    let syntax = find_syntax(hint);
    let mut h = HighlightLines::new(syntax, theme(dark));
    LinesWithEndings::from(code)
        .map(|line| line_html(&mut h, line))
        .collect()
}

/// A snippet highlighted up to the end of its last whole line, and the
/// highlighter's state there. A longer version of the same snippet (a code block
/// still streaming in) goes on from there instead of highlighting every line
/// again: highlighting is line by line, so the result is the same.
struct Progress {
    hint: String,
    dark: bool,
    /// The code highlighted so far: whole lines, the last one ending in a newline.
    done: String,
    /// Its HTML, each line followed by a newline.
    html: String,
    state: (HighlightState, ParseState),
}

impl Progress {
    fn new(hint: &str, dark: bool) -> Progress {
        Progress {
            hint: hint.to_string(),
            dark,
            done: String::new(),
            html: String::new(),
            state: HighlightLines::new(find_syntax(hint), theme(dark)).state(),
        }
    }

    fn highlighter(&self) -> HighlightLines<'static> {
        let (hs, ps) = self.state.clone();
        HighlightLines::from_state(theme(self.dark), hs, ps)
    }

    /// The HTML of `code`, which starts with `done`; the progress moves on to the
    /// end of its last whole line.
    fn extend(&mut self, code: &str) -> String {
        let rest = &code[self.done.len()..];
        let (lines, partial) = rest.split_at(rest.rfind('\n').map_or(0, |i| i + 1));
        if !lines.is_empty() {
            let mut h = self.highlighter();
            for line in LinesWithEndings::from(lines) {
                self.html.push_str(&line_html(&mut h, line));
                self.html.push('\n');
            }
            self.state = h.state();
            self.done.push_str(lines);
        }
        let mut out = self.html.clone();
        if partial.is_empty() {
            out.pop(); // the newline after the last line
        } else {
            out.push_str(&line_html(&mut self.highlighter(), partial));
        }
        out
    }
}

/// `code` highlighted, going on from the furthest saved progress it extends;
/// whether there was one. A few snippets of several lines are kept: the one
/// streaming in now and the last ones drawn.
fn highlight_from_progress(code: &str, hint: &str, dark: bool) -> (String, bool) {
    use std::sync::Mutex;
    static SAVED: Mutex<Vec<Progress>> = Mutex::new(Vec::new());
    const KEEP: usize = 4;

    let found = {
        let mut saved = SAVED.lock().unwrap();
        saved
            .iter()
            .enumerate()
            .filter(|(_, p)| p.dark == dark && p.hint == hint && code.starts_with(&p.done))
            .max_by_key(|(_, p)| p.done.len())
            .map(|(i, _)| i)
            .map(|i| saved.remove(i))
    };
    let resumed = found.as_ref().is_some_and(|p| !p.done.is_empty());
    let mut progress = found.unwrap_or_else(|| Progress::new(hint, dark));
    let html = progress.extend(code);
    if !progress.done.is_empty() {
        let mut saved = SAVED.lock().unwrap();
        saved.insert(0, progress);
        saved.truncate(KEEP);
    }
    (html, resumed)
}

/// Highlight a whole snippet as a single HTML string.
///
/// Results are cached: markdown is re-rendered while a reply streams and when
/// views remount, and highlighting is by far the slowest part of that. A block
/// that is still streaming in changes with every update, so it isn't cached
/// whole; it only highlights the lines added since the last update.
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
    let html = if code.len() > MAX_HIGHLIGHT {
        highlight_lines(code, hint, dark).join("\n")
    } else {
        match highlight_from_progress(code, hint, dark) {
            // Cheap to get again while its progress is kept, and a streaming
            // block's every version would push the rest out of the cache.
            (html, true) => return html,
            (html, false) => html,
        }
    };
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

    /// Code with constructs that span lines (the highlighter's state carries over).
    const STREAMED: [(&str, &str); 2] = [
        (
            "rust",
            "/* A comment\n   over lines — with ünïcode */\nfn main() {\n    let s = \"first\n second\";\n    let r = r#\"raw\n\"#;\n\n    println!(\"{s} {r}\"); // done\n}\n\n",
        ),
        ("python", "def f(n):\n    \"\"\"Doc\n    more doc.\"\"\"\n    return n  # x\n\nprint(f(2))\n"),
    ];

    fn full(code: &str, hint: &str, dark: bool) -> String {
        highlight_lines(code, hint, dark).join("\n")
    }

    #[test]
    fn progress_gives_the_same_html_as_a_full_pass() {
        for (hint, code) in STREAMED {
            let chars: Vec<char> = code.chars().collect();
            for step in [1, 3, 7, 40] {
                for dark in [true, false] {
                    let mut p = Progress::new(hint, dark);
                    let mut end = 0;
                    while end < chars.len() {
                        end = (end + step).min(chars.len());
                        let prefix: String = chars[..end].iter().collect();
                        // Markdown passes code blocks without their last newlines.
                        let code = prefix.trim_end_matches('\n');
                        assert_eq!(p.extend(code), full(code, hint, dark), "{hint} step {step}: {code:?}");
                    }
                    // A newline at the end, as other callers may pass.
                    assert_eq!(p.extend(code), full(code, hint, dark), "{hint} with its newlines");
                }
            }
        }
        for code in ["", "\n", "\n\n", "x", "x\n"] {
            assert_eq!(Progress::new("rs", true).extend(code), full(code, "rs", true), "{code:?}");
        }
    }

    #[test]
    fn a_growing_snippet_goes_on_from_its_last_whole_line() {
        // A hint of its own, so other tests' snippets can't be the progress found.
        let hint = " rust-progress-test ";
        let a = "fn a() {\n    let x = 1;\n    let y";
        let (html, resumed) = highlight_from_progress(a, hint, true);
        assert!(!resumed, "nothing to go on from yet");
        assert_eq!(html, full(a, hint, true));
        let b = "fn a() {\n    let x = 1;\n    let y = 2;\n}";
        let (html, resumed) = highlight_from_progress(b, hint, true);
        assert!(resumed);
        assert_eq!(html, full(b, hint, true));
        // Another snippet starts over.
        assert!(!highlight_from_progress("fn b() {}\n", hint, true).1);
        assert_eq!(highlight(b, hint, true), full(b, hint, true));
    }

    #[test]
    fn hints() {
        assert_eq!(hint_for_path("src/main.rs"), "rs");
        assert_eq!(hint_for_path("Makefile"), "make");
        let lines = highlight_lines("echo hi | grep h", "bash", false);
        assert_eq!(lines.len(), 1);
    }
}
