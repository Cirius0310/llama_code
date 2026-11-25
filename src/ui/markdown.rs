use std::path::Path;

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd, html};

use super::{highlight, localimg};

const COPY_BTN: &str = r#"<button class="copy-btn" title="Copy" onclick="navigator.clipboard.writeText(this.parentElement.querySelector('code').innerText)"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg></button>"#;

pub fn options() -> Options {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TASKLISTS);
    opts
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Whether a link target is safe to make clickable: web, mail and relative links
/// only (not `javascript:` and other schemes, which would run in the app).
fn safe_link(dest: &str) -> bool {
    // Browsers ignore whitespace and control characters inside the scheme.
    let d: String = dest
        .chars()
        .filter(|c| !c.is_ascii_whitespace() && !c.is_control())
        .collect::<String>()
        .to_ascii_lowercase();
    let scheme = d
        .split_once(':')
        .map(|(s, _)| s)
        .filter(|s| !s.contains(['/', '?', '#']));
    match scheme {
        None => true,
        Some(s) => matches!(s, "http" | "https" | "mailto"),
    }
}

/// Render markdown to HTML. Raw HTML is escaped; fenced code is highlighted.
pub fn to_html(md: &str, dark: bool) -> String {
    to_html_in(md, dark, None, None)
}

/// Like `to_html`, showing images that point at files on disk (relative paths
/// resolve against `project`). Images that aren't local files are not loaded;
/// their alt text and address are shown instead. A finished reply shows its own
/// copies of the images (`shots`), when it has them.
pub fn to_html_in(
    md: &str,
    dark: bool,
    project: Option<&Path>,
    shots: Option<&localimg::Shots>,
) -> String {
    let mut events = Vec::new();
    let mut code: Option<(String, String)> = None;
    // Image that won't be shown: (address, alt text so far).
    let mut skipped: Option<(String, String)> = None;
    // Inside a link whose target isn't safe: its text is kept, the link isn't.
    let mut unsafe_link = false;
    for ev in Parser::new_ext(md, options()) {
        if let Some((_, alt)) = skipped.as_mut() {
            match ev {
                Event::End(TagEnd::Image) => {
                    let (dest, alt) = skipped.take().unwrap();
                    let label = if alt.trim().is_empty() { "Image".to_string() } else { alt };
                    events.push(Event::Html(
                        format!(
                            r#"<span class="md-img-missing" title="{}">{} · not shown ({})</span>"#,
                            escape(&dest),
                            escape(&label),
                            escape(&dest)
                        )
                        .into(),
                    ));
                }
                Event::Text(t) | Event::Code(t) => alt.push_str(&t),
                _ => {}
            }
            continue;
        }
        match ev {
            Event::Start(Tag::Link { ref dest_url, .. }) if !safe_link(dest_url) => {
                unsafe_link = true;
            }
            Event::End(TagEnd::Link) if unsafe_link => unsafe_link = false,
            Event::Start(Tag::Image {
                link_type,
                dest_url,
                title,
                id,
            }) => match localimg::resolve_in(&dest_url, project, shots) {
                Some(path) => events.push(Event::Start(Tag::Image {
                    link_type,
                    dest_url: localimg::url_for(&path).into(),
                    title,
                    id,
                })),
                None => skipped = Some((dest_url.to_string(), String::new())),
            },
            Event::Start(Tag::CodeBlock(kind)) => {
                let lang = match kind {
                    CodeBlockKind::Fenced(l) => l
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .next()
                        .unwrap_or("")
                        .to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
                code = Some((lang, String::new()));
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some((lang, text)) = code.take() {
                    let body = highlight::highlight(text.trim_end_matches('\n'), &lang, dark);
                    events.push(Event::Html(
                        format!(r#"<div class="code-block">{COPY_BTN}<pre><code>{body}</code></pre></div>"#).into(),
                    ));
                }
            }
            Event::Text(t) if code.is_some() => code.as_mut().unwrap().1.push_str(&t),
            Event::Html(t) | Event::InlineHtml(t) => events.push(Event::Text(t)),
            e => events.push(e),
        }
    }
    let mut out = String::new();
    html::push_html(&mut out, events.into_iter());
    out
}

/// Splits markdown into its top-level blocks (paragraphs, lists, code blocks,
/// tables, …), each with the blank lines after it. Rendered one by one they give
/// the same HTML as the whole text. While a reply streams in, only the last block
/// is still changing, so the blocks before it are rendered once and left alone.
pub fn split_blocks(md: &str) -> Vec<&str> {
    let mut starts = Vec::new();
    let mut depth = 0usize;
    for (ev, range) in Parser::new_ext(md, options()).into_offset_iter() {
        match ev {
            Event::Start(_) => {
                if depth == 0 {
                    starts.push(range.start);
                }
                depth += 1;
            }
            Event::End(_) => depth = depth.saturating_sub(1),
            _ if depth == 0 => starts.push(range.start),
            _ => {}
        }
    }
    if starts.is_empty() {
        return if md.is_empty() { Vec::new() } else { vec![md] };
    }
    // Blocks start at the beginning of a line (an indented code block's range
    // starts after its indentation).
    for s in &mut starts {
        *s = md[..*s].rfind('\n').map_or(0, |i| i + 1);
    }
    starts[0] = 0;
    starts.dedup();
    let mut out: Vec<&str> = starts
        .windows(2)
        .map(|w| &md[w[0]..w[1]])
        .collect();
    out.push(&md[*starts.last().unwrap()..]);
    out
}

/// Local images in a markdown text, as (alt text, URL) in order.
pub fn image_urls(
    md: &str,
    project: Option<&Path>,
    shots: Option<&localimg::Shots>,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur: Option<(String, String)> = None;
    for ev in Parser::new_ext(md, options()) {
        match ev {
            Event::Start(Tag::Image { dest_url, .. }) => {
                cur = localimg::resolve_in(&dest_url, project, shots)
                    .map(|p| (String::new(), localimg::url_for(&p)));
            }
            Event::Text(t) | Event::Code(t) if cur.is_some() => {
                cur.as_mut().unwrap().0.push_str(&t)
            }
            Event::End(TagEnd::Image) => out.extend(cur.take()),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn escapes_raw_html_and_highlights_code() {
        let h = super::to_html(
            "hi <script>x</script> **b**\n\n```rust\nfn a() {}\n```\n",
            true,
        );
        assert!(!h.contains("<script>"));
        assert!(h.contains("<strong>b</strong>"));
        assert!(h.contains("code-block"));
        assert!(h.contains("<span"));
    }

    #[test]
    fn blocks_render_like_the_whole_text() {
        let md = "# Title\n\nSome *text* that\ncontinues.\n\n- one\n- two\n\n  more of two\n\n\
                  3. three\n4. four\n\n```rust\nfn a() {}\n\nfn b() {}\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n\
                  ---\n\n> quote\n> more\n\n    indented code\n\nSetext\n===\n\nEnd.";
        let parts = super::split_blocks(md);
        assert_eq!(parts.concat(), md);
        assert_eq!(parts.len(), 11, "{parts:#?}");
        // (Newlines between tags may differ; they don't show.)
        let norm = |h: String| h.replace(">\n<", "><");
        let joined: String = parts.iter().map(|p| super::to_html(p, true)).collect();
        assert_eq!(norm(joined), norm(super::to_html(md, true)));
        // A code block still being written is one block, even with blank lines.
        let open = "Intro.\n\n```py\nx = 1\n\ny = 2\n";
        assert_eq!(super::split_blocks(open), vec!["Intro.\n\n", "```py\nx = 1\n\ny = 2\n"]);
        assert!(super::split_blocks("").is_empty());
        assert_eq!(super::split_blocks("\n\n"), vec!["\n\n"]);
    }

    #[test]
    fn unsafe_links_are_not_clickable() {
        let h = super::to_html(
            "[a](javascript:alert(1)) [b](<JaVa Script:x>) [c](https://example.com) [d](src/main.rs) [e](data:text/html,x)",
            true,
        );
        assert_eq!(h.matches("<a ").count(), 2, "{h}");
        assert!(!h.contains("data:text"), "{h}");
        assert!(h.contains(r#"<a href="https://example.com">c</a>"#), "{h}");
        assert!(h.contains(r#"<a href="src/main.rs">d</a>"#), "{h}");
        assert!(h.contains('a') && h.contains('b') && h.contains('e'));
    }

    #[test]
    fn local_images_shown_remote_ones_not() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("chart.png"), b"x").unwrap();
        let md = "Here: ![the chart](chart.png) and ![logo](https://example.com/l.png) and ![gone](nope.png)";
        let h = super::to_html_in(md, true, Some(dir.path()), None);
        let url = super::localimg::url_for(&dir.path().join("chart.png"));
        assert!(h.contains(&format!(r#"<img src="{url}" alt="the chart""#)), "{h}");
        assert!(!h.contains(r#"<img src="https"#), "remote image must not load: {h}");
        assert!(h.contains("logo · not shown (https://example.com/l.png)"));
        assert!(h.contains("gone · not shown (nope.png)"));
        assert_eq!(
            super::image_urls(md, Some(dir.path()), None),
            vec![("the chart".to_string(), url)]
        );
    }
}
