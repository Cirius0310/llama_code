//! Unified-diff parsing and rendering with line numbers and highlighting.

use dioxus::prelude::*;

use super::highlight;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Add,
    Del,
    Ctx,
    Hunk,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiffLine {
    pub kind: Kind,
    pub old: Option<usize>,
    pub new: Option<usize>,
    pub text: String,
}

/// Parse the hunks of a single-file unified diff.
pub fn parse_unified(diff: &str) -> Vec<DiffLine> {
    let mut out = Vec::new();
    let (mut o, mut n) = (0usize, 0usize);
    for l in diff.lines() {
        if l.starts_with("+++")
            || l.starts_with("---")
            || l.starts_with('\\')
            || l.starts_with("diff ")
            || l.starts_with("index ")
        {
            continue;
        }
        if let Some(rest) = l.strip_prefix("@@") {
            // @@ -a,b +c,d @@ context
            let mut parts = rest.split_whitespace();
            let old = parts.next().unwrap_or("-0").trim_start_matches('-');
            let new = parts.next().unwrap_or("+0").trim_start_matches('+');
            o = old
                .split(',')
                .next()
                .and_then(|x| x.parse().ok())
                .unwrap_or(0);
            n = new
                .split(',')
                .next()
                .and_then(|x| x.parse().ok())
                .unwrap_or(0);
            out.push(DiffLine {
                kind: Kind::Hunk,
                old: None,
                new: None,
                text: l.to_string(),
            });
            continue;
        }
        if let Some(t) = l.strip_prefix('+') {
            out.push(DiffLine {
                kind: Kind::Add,
                old: None,
                new: Some(n),
                text: t.to_string(),
            });
            n += 1;
        } else if let Some(t) = l.strip_prefix('-') {
            out.push(DiffLine {
                kind: Kind::Del,
                old: Some(o),
                new: None,
                text: t.to_string(),
            });
            o += 1;
        } else {
            let t = l.strip_prefix(' ').unwrap_or(l);
            out.push(DiffLine {
                kind: Kind::Ctx,
                old: Some(o),
                new: Some(n),
                text: t.to_string(),
            });
            o += 1;
            n += 1;
        }
    }
    out
}

pub fn stats(lines: &[DiffLine]) -> (usize, usize) {
    (
        lines.iter().filter(|l| l.kind == Kind::Add).count(),
        lines.iter().filter(|l| l.kind == Kind::Del).count(),
    )
}

/// One file's diff: line numbers, colored rows, syntax-highlighted text.
#[component]
pub fn DiffBlock(
    diff: String,
    path: String,
    dark: bool,
    #[props(default = 400)] max_height: u32,
) -> Element {
    let lines = parse_unified(&diff);
    let code: String = lines
        .iter()
        .filter(|l| l.kind != Kind::Hunk)
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let mut hl =
        highlight::highlight_lines(&code, &highlight::hint_for_path(&path), dark).into_iter();
    let rows: Vec<(String, String, String, String)> = lines
        .iter()
        .map(|l| {
            let (class, sign) = match l.kind {
                Kind::Add => ("dl-add", "+"),
                Kind::Del => ("dl-del", "-"),
                Kind::Ctx => ("dl-ctx", " "),
                Kind::Hunk => ("dl-hunk", ""),
            };
            let num = match l.kind {
                Kind::Del => l.old.map(|x| x.to_string()).unwrap_or_default(),
                Kind::Hunk => String::new(),
                _ => l.new.map(|x| x.to_string()).unwrap_or_default(),
            };
            let html = if l.kind == Kind::Hunk {
                "⋯".to_string()
            } else {
                hl.next().unwrap_or_default()
            };
            (class.to_string(), num, sign.to_string(), html)
        })
        .collect();
    rsx! {
        div { class: "code-frame diff-frame", style: "max-height: {max_height}px",
            for (i, (class, num, sign, html)) in rows.into_iter().enumerate() {
                div { key: "{i}", class: "cl {class}",
                    span { class: "ln", "{num}" }
                    span { class: "sign", "{sign}" }
                    span { class: "lc", dangerous_inner_html: "{html}" }
                }
            }
        }
    }
}

/// A code listing with line numbers (used for Write previews, Read output, Files viewer).
#[component]
pub fn CodeBlock(
    code: String,
    hint: String,
    dark: bool,
    #[props(default = 1)] first_line: usize,
    #[props(default = false)] added: bool,
    #[props(default = 420)] max_height: u32,
) -> Element {
    let lines = highlight::highlight_lines(&code, &hint, dark);
    rsx! {
        div { class: if added { "code-frame added" } else { "code-frame" }, style: "max-height: {max_height}px",
            for (i, html) in lines.into_iter().enumerate() {
                div { key: "{i}", class: "cl",
                    span { class: "ln", "{i + first_line}" }
                    span { class: "lc", dangerous_inner_html: "{html}" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_line_numbers() {
        let d = "--- a/x\n+++ b/x\n@@ -3,3 +3,3 @@\n a\n-b\n+c\n d\n";
        let l = parse_unified(d);
        assert_eq!(l[0].kind, Kind::Hunk);
        assert_eq!(l[1].new, Some(3));
        assert_eq!(l[2].old, Some(4));
        assert_eq!(l[3].new, Some(4));
        assert_eq!(l[4].new, Some(5));
        assert_eq!(stats(&l), (1, 1));
    }
}
