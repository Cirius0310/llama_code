use pulldown_cmark::{Event, Options, Parser, html};

/// Render markdown to HTML. Raw HTML in the input is escaped, not rendered.
pub fn to_html(md: &str) -> String {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TASKLISTS);
    let parser = Parser::new_ext(md, opts).map(|ev| match ev {
        Event::Html(t) | Event::InlineHtml(t) => Event::Text(t),
        e => e,
    });
    let mut out = String::new();
    html::push_html(&mut out, parser);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn escapes_raw_html() {
        let h = super::to_html("hi <script>x</script> **b**");
        assert!(!h.contains("<script>"));
        assert!(h.contains("<strong>b</strong>"));
    }
}
