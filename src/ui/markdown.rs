use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd, html};

use super::highlight;

const COPY_BTN: &str = r#"<button class="copy-btn" title="Copy" onclick="navigator.clipboard.writeText(this.parentElement.querySelector('code').innerText)"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg></button>"#;

/// Render markdown to HTML. Raw HTML is escaped; fenced code is highlighted.
pub fn to_html(md: &str, dark: bool) -> String {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TASKLISTS);
    let mut events = Vec::new();
    let mut code: Option<(String, String)> = None;
    for ev in Parser::new_ext(md, opts) {
        match ev {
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
}
