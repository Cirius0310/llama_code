//! WebSearch: Google's results for a query, loaded in the user's own Chrome
//! through the Llama Code extension (`extension.rs`) and read as a list of
//! results (`web::google_results`).
//!
//! Google only in the user's Chrome, whatever Settings say for WebFetch: Google
//! turns automated browsers away, so never the separate Chrome. When Chrome is
//! closed, connecting to the extension opens it minimized, as for WebFetch. When
//! that Chrome isn't there or Google turns the search away, Yahoo, Bing and
//! DuckDuckGo answer instead, asked directly (`metasearch.rs`).
//!
//! A search that matches nothing is asked again without its quotes (`unquoted`):
//! in the user's sessions a third of the searches found nothing, nearly all of
//! them with quoted phrases, and the same words without quotes found what was
//! wanted.

use std::sync::Arc;

use serde_json::Value;
use url::Url;

use super::web::{self, Failure, Page};
use super::{ToolContext, ToolOutput, extension, metasearch};

/// Highest results page that can be asked for.
pub const MAX_PAGE: u32 = 10;
const VIA: &str = "the user's own Chrome (logged in as the user)";
/// Characters of a page without readable results shown to the model.
const EXCERPT: usize = 3000;

/// The query from the arguments.
pub fn query(args: &Value) -> String {
    args.get("query").and_then(Value::as_str).unwrap_or("").trim().to_string()
}

/// The results page asked for (1 = the first ten results).
fn page_no(args: &Value) -> u32 {
    let n = match args.get("page") {
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    };
    n.unwrap_or(1).clamp(1, MAX_PAGE as u64) as u32
}

/// Run WebSearch.
pub async fn run(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let q = query(args);
    if q.is_empty() {
        return ToolOutput::err("Missing `query`: say what to search for.");
    }
    let page = page_no(args);
    let show = crate::config::Config::load().show_page_windows;
    let first = tokio::select! {
        f = look(&q, page, show) => f,
        _ = ctx.cancel.cancelled() => return ToolOutput::err("Interrupted."),
    };
    if !first.matched_nothing() {
        return first.output(&q, page, None);
    }
    let Some(loose) = unquoted(&q) else {
        return first.output(&q, page, None);
    };
    let second = tokio::select! {
        f = look(&loose, page, show) => f,
        _ = ctx.cancel.cancelled() => return ToolOutput::err("Interrupted."),
    };
    if second.has_results() {
        second.output(&q, page, Some(&loose))
    } else if second.matched_nothing() {
        first.output(&q, page, Some(&loose))
    } else {
        first.output(&q, page, None)
    }
}

/// Search once: Google in the user's Chrome, else the other engines.
async fn look(q: &str, page: u32, show: bool) -> Found {
    let url = web::search_url(q, page);
    let google = if extension::usable(show).await { search(&url).await } else { Err(NoGoogle::WindowsWouldShow) };
    let failure = match google {
        Ok(p) => return Found::Google(p),
        Err(f) => f,
    };
    let why = google_unavailable(&failure);
    match without_chrome(q, page).await {
        Ok(p) => Found::Engines(p, why),
        Err(e) => Found::Failed(failure, e),
    }
}

/// What one search found.
enum Found {
    /// Google's page, from the user's Chrome.
    Google(Arc<Page>),
    /// The other engines' results, and why not Google.
    Engines(Arc<Page>, String),
    /// Neither: why not Google, and why the engines didn't help.
    Failed(NoGoogle, EnginesError),
}

impl Found {
    fn has_results(&self) -> bool {
        match self {
            Found::Google(p) => p.text.starts_with(RESULTS),
            Found::Engines(..) => true,
            Found::Failed(..) => false,
        }
    }

    /// The search ran and nothing matched it.
    fn matched_nothing(&self) -> bool {
        match self {
            Found::Google(p) => !p.text.starts_with(RESULTS) && says_no_results(&p.text),
            Found::Engines(..) => false,
            Found::Failed(_, e) => e.nothing,
        }
    }

    /// As the model sees it, for `query`. `loose`: the query was asked again
    /// without its quotes, as this; these are that search's results, or it
    /// matched nothing either.
    fn output(&self, query: &str, page: u32, loose: Option<&str>) -> ToolOutput {
        match self {
            Found::Google(p) => ToolOutput::ok(render(query, page, p, loose)),
            Found::Engines(p, why) => ToolOutput::ok(render_engines(query, page, p, Some(why), loose)),
            Found::Failed(google, e) => {
                let mut s = format!(
                    "{}\nYahoo, Bing and DuckDuckGo, asked directly, didn't help: {e}.",
                    render_failure(query, &google.failure())
                );
                if let Some(loose) = loose {
                    s.push_str(&format!("\nNothing matched without the quotes either ({loose})."));
                }
                ToolOutput::err(s)
            }
        }
    }
}

/// How a list of results starts (`web::google_results`, `metasearch::markdown`).
const RESULTS: &str = "## Search results";

/// The query without its quotes, if it has any: what is asked when nothing
/// matches it. Operators (`OR`, `site:`) stay, and so do excluded phrases
/// (`-"words"`): without their quotes they would be words to look for.
pub fn unquoted(query: &str) -> Option<String> {
    let is_quote = |c: char| matches!(c, '"' | '“' | '”' | '„');
    let mut out = String::with_capacity(query.len());
    let mut changed = false;
    let mut chars = query.chars();
    while let Some(c) = chars.next() {
        if !is_quote(c) {
            out.push(c);
        } else if out.ends_with('-') {
            out.push(c);
            for d in chars.by_ref() {
                out.push(d);
                if is_quote(d) {
                    break;
                }
            }
        } else {
            out.push(' ');
            changed = true;
        }
    }
    let loose = out.split_whitespace().collect::<Vec<_>>().join(" ");
    (changed && !loose.is_empty()).then_some(loose)
}

/// Google's page says nothing matched (its labels are in English: `hl=en`).
fn says_no_results(text: &str) -> bool {
    let t = text.to_ascii_lowercase();
    ["about 0 results", "did not match any documents", "no results found for"].iter().any(|m| t.contains(m))
}

/// The line saying the results are for the query without its quotes.
fn searched_again(loose: &str) -> String {
    format!("Nothing matched this query, so it was searched again without the quotes: {loose}")
}

/// What the model is told when nothing matched.
fn nothing_found(loose: Option<&str>) -> String {
    let also = loose.map(|l| format!(", nor without the quotes ({l})")).unwrap_or_default();
    format!(
        "Google found no results for this query{also}. Search again with fewer or other words; put quotes only around an exact error message or name."
    )
}

/// The closing line under a list of results.
fn more(page: u32) -> String {
    let mut s = String::from("\n\n[Read the pages that matter with WebFetch.");
    if page < MAX_PAGE {
        s.push_str(&format!(" More results: WebSearch with page={}.", page + 1));
    }
    s.push(']');
    s
}

/// Why Google in the user's Chrome gave no results, in a line.
fn google_unavailable(f: &NoGoogle) -> String {
    match f {
        NoGoogle::NotConnected(why) => format!("it isn't connected ({why}); Settings > Web sets it up"),
        NoGoogle::WindowsWouldShow => format!("not asked: {}", extension::WINDOWS_WOULD_SHOW),
        NoGoogle::Failed(Failure::Blocked(w)) => format!("Google turned the search away: {w}"),
        NoGoogle::Failed(Failure::Denied(e) | Failure::Other(e)) => e.clone(),
    }
}

/// Why the other engines gave no results.
#[derive(Debug, Clone)]
pub struct EnginesError {
    pub why: String,
    /// At least one of them answered, and nothing matched.
    pub nothing: bool,
}

impl std::fmt::Display for EnginesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.why)
    }
}

/// The engines' merged results as a page (cached like Google's), or why there are none.
pub async fn without_chrome(query: &str, page: u32) -> Result<Arc<Page>, EnginesError> {
    let key = format!("engines:{page}:{query}");
    if let Some(p) = web::cached(&key) {
        return Ok(p);
    }
    let out = metasearch::search(query, page).await;
    let failed = out
        .failed
        .iter()
        .map(|(e, why)| format!("{} ({why})", e.name()))
        .collect::<Vec<_>>()
        .join(", ");
    if out.hits.is_empty() {
        let names: Vec<&str> = out.asked.iter().map(|e| e.name()).collect();
        let why = if failed.is_empty() {
            format!("{} found nothing either", names.join(", "))
        } else {
            format!("{} found nothing either; failed: {failed}", names.join(", "))
        };
        return Err(EnginesError { why, nothing: out.failed.len() < out.asked.len() });
    }
    let answered: Vec<&str> = out.asked.iter().filter(|e| !out.failed.iter().any(|(f, _)| f == *e)).map(|e| e.name()).collect();
    let p = Arc::new(Page {
        url: String::new(),
        title: String::new(),
        text: metasearch::markdown(&out.hits),
        needs_js: false,
        image: None,
        via: format!("{}, asked directly", answered.join(", ")),
        note: (!failed.is_empty()).then(|| format!("No answer from {failed}.")),
    });
    web::remember(key, p.clone());
    Ok(p)
}

/// The engines' results as the model sees them; `why`: why not Google; `loose`:
/// they are for the query without its quotes, this.
pub fn render_engines(query: &str, page: u32, p: &Page, why: Option<&str>, loose: Option<&str>) -> String {
    let mut s = format!("Web search: {query}");
    if page > 1 {
        s.push_str(&format!(" (page {page})"));
    }
    s.push_str(&format!("\nFrom: {}", p.via));
    if let Some(why) = why {
        s.push_str(&format!(" (Google in the user's Chrome wasn't available: {why})"));
    }
    if let Some(note) = &p.note {
        s.push_str(&format!("\n{note}"));
    }
    if let Some(loose) = loose {
        s.push_str(&format!("\n{}", searched_again(loose)));
    }
    s.push_str("\n\n");
    s.push_str(&p.text);
    s.push_str(&more(page));
    s
}

/// Load the results page in the user's Chrome (or reuse it from the cache).
async fn search(url: &Url) -> Result<Arc<Page>, NoGoogle> {
    let key = url.to_string();
    if let Some(p) = web::cached(&key).filter(|p| p.via == VIA) {
        return Ok(p);
    }
    let r = extension::load(url.as_str()).await.map_err(|e| match e {
        extension::Error::NotConnected(why) => NoGoogle::NotConnected(why),
        extension::Error::Failed(e) => NoGoogle::Failed(Failure::Other(e)),
    })?;
    let page = Arc::new(web::read_rendered(url, r, VIA.to_string()).await.map_err(NoGoogle::Failed)?);
    web::remember(key, page.clone());
    Ok(page)
}

/// Why Google in the user's Chrome gave no results.
enum NoGoogle {
    /// The extension isn't connected (why).
    NotConnected(String),
    /// Not asked: the search's window would show on this desktop.
    WindowsWouldShow,
    Failed(Failure),
}

impl NoGoogle {
    /// As the tool's error, when the other engines don't help either.
    fn failure(&self) -> Failure {
        match self {
            NoGoogle::NotConnected(why) => Failure::Other(not_connected(why)),
            NoGoogle::WindowsWouldShow => Failure::Other(format!("Google in the user's Chrome wasn't asked: {}", extension::WINDOWS_WOULD_SHOW)),
            NoGoogle::Failed(f) => f.clone(),
        }
    }
}

fn not_connected(why: &str) -> String {
    format!(
        "WebSearch runs Google in the user's own Chrome through the Llama Code extension, which isn't connected: {why}. Tell the user: Settings > Web sets it up. WebFetch can still read pages whose address you know."
    )
}

/// The results as the model sees them; `loose`: the query was asked again without
/// its quotes, as this (these are its results, or it matched nothing either).
pub fn render(query: &str, page: u32, p: &Page, loose: Option<&str>) -> String {
    let mut s = format!("Google search: {query}");
    if page > 1 {
        s.push_str(&format!(" (page {page})"));
    }
    s.push_str(&format!("\nLoaded in: {}\n", p.via));
    if p.text.starts_with(RESULTS) {
        if let Some(loose) = loose {
            s.push_str(&searched_again(loose));
            s.push('\n');
        }
        s.push('\n');
        s.push_str(&p.text);
        s.push_str(&more(page));
    } else if says_no_results(&p.text) {
        // Google's menus and filters around "About 0 results" say nothing more.
        s.push('\n');
        s.push_str(&nothing_found(loose));
    } else {
        s.push('\n');
        let text = link_texts(&p.text);
        let excerpt: String = text.chars().take(EXCERPT).collect();
        s.push_str("Google's page showed no results that could be read (nothing matched, or Google changed its page). What the page shows:\n\n");
        if excerpt.trim().is_empty() {
            s.push_str("(no text)");
        } else {
            s.push_str(&excerpt);
            if text.chars().count() > EXCERPT {
                s.push_str("\n[…]");
            }
        }
    }
    s
}

/// Markdown links reduced to their text: Google's tab and menu links carry
/// addresses of hundreds of characters, which filled the excerpt of a page
/// without results before it got to what the page says.
fn link_texts(text: &str) -> std::borrow::Cow<'_, str> {
    static LINK: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    LINK.get_or_init(|| regex::Regex::new(r"\[([^\]\n]*)\]\([^)\s]*\)").unwrap())
        .replace_all(text, "$1")
}

fn render_failure(query: &str, f: &Failure) -> String {
    let why = match f {
        Failure::Blocked(w) => format!(
            "Google turned the search away in the user's Chrome ({w}). Ask the user to solve Google's check in Chrome if one shows there, or search again later; WebFetch can still read pages whose address you know."
        ),
        Failure::Denied(e) | Failure::Other(e) => e.clone(),
    };
    format!("Google search: {query}\nError: {why}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn page(text: &str) -> Page {
        Page {
            url: "https://www.google.com/search?q=x&hl=en".into(),
            title: "x - Google Search".into(),
            text: text.into(),
            needs_js: false,
            image: None,
            via: VIA.into(),
            note: None,
        }
    }

    #[test]
    fn arguments() {
        assert_eq!(query(&json!({"query": "  rust wreq "})), "rust wreq");
        assert_eq!(query(&json!({})), "");
        assert_eq!(page_no(&json!({})), 1);
        assert_eq!(page_no(&json!({"page": 3})), 3);
        assert_eq!(page_no(&json!({"page": "2"})), 2);
        assert_eq!(page_no(&json!({"page": 0})), 1);
        assert_eq!(page_no(&json!({"page": 99})), MAX_PAGE);
    }

    #[tokio::test]
    async fn a_query_is_needed() {
        let ctx = ToolContext::new(std::env::temp_dir());
        let out = run(&json!({"query": " "}), &ctx).await;
        assert!(out.is_error && out.content.contains("query"), "{}", out.content);
    }

    #[test]
    fn results_are_listed() {
        let results = "## Search results\n\n1. [wreq - Rust](https://docs.rs/wreq)\n   An ergonomic Rust HTTP client.";
        let s = render("rust wreq", 1, &page(results), None);
        assert!(s.starts_with("Google search: rust wreq\nLoaded in: the user's own Chrome"), "{s}");
        assert!(s.contains("1. [wreq - Rust](https://docs.rs/wreq)"), "{s}");
        assert!(s.ends_with("[Read the pages that matter with WebFetch. More results: WebSearch with page=2.]"), "{s}");
        let last = render("rust wreq", MAX_PAGE, &page(results), None);
        assert!(last.contains("(page 10)") && !last.contains("More results"), "{last}");
    }

    #[test]
    fn pages_without_results_are_shown() {
        let s = render("zzqx", 1, &page("Something went wrong. Try again later."), None);
        assert!(s.contains("no results that could be read") && s.contains("Something went wrong"), "{s}");
        // Links show as their text, so long addresses don't push the message out.
        let tabs = format!("[AI Mode](/search?q=zzqx&{0})\n\n[Videos](/search?q=zzqx&{0})\n\n", "sxsrf=AKL5y&fbs=ACAhT".repeat(80));
        let s = render("zzqx", 1, &page(&format!("{}Something went wrong.", tabs.repeat(3))), None);
        assert!(s.contains("AI Mode\n\nVideos") && !s.contains("sxsrf"), "{s}");
        assert!(s.contains("Something went wrong"), "{s}");
        let long = render("x", 1, &page(&"y".repeat(EXCERPT + 10)), None);
        assert!(long.ends_with("[…]"));
        assert!(render("x", 1, &page(""), None).contains("(no text)"));
    }

    #[test]
    fn nothing_matched_is_said_plainly() {
        // Google's page as the user's Chrome showed it: menus and filters around the count.
        let empty = "Any time\n\nPast hour\n\nVerbatim\n\nAdvanced Search\n\nAbout 0 results (0.18s)\n\nAn AI Overview is not available for this search";
        let s = render("\"x-fgo\" header", 1, &page(empty), None);
        assert_eq!(
            s,
            "Google search: \"x-fgo\" header\nLoaded in: the user's own Chrome (logged in as the user)\n\nGoogle found no results for this query. Search again with fewer or other words; put quotes only around an exact error message or name."
        );
        let s = render("\"x-fgo\" header", 1, &page("Your search - zzqx - did not match any documents."), Some("x-fgo header"));
        assert!(s.contains("no results for this query, nor without the quotes (x-fgo header)."), "{s}");
        assert!(says_no_results("No results found for \"x-fgo\"."));
        // "About 10 results" is a count, not nothing.
        assert!(!says_no_results("About 10 results (0.2s)") && !says_no_results("About 100 results"));
        // Results found without the quotes say so above the list.
        let results = "## Search results\n\n1. [fgo-api](https://github.com/a/fgo-api)\n   Login.";
        let s = render("\"x-fgo\" header", 1, &page(results), Some("x-fgo header"));
        assert!(
            s.starts_with("Google search: \"x-fgo\" header\nLoaded in: the user's own Chrome (logged in as the user)\nNothing matched this query, so it was searched again without the quotes: x-fgo header\n\n## Search results"),
            "{s}"
        );
    }

    #[test]
    fn quotes_are_dropped_for_a_second_try() {
        assert_eq!(unquoted("FGO \"appCheck\" token \"x-fgo\" OR \"appcheck\" login").as_deref(), Some("FGO appCheck token x-fgo OR appcheck login"));
        assert_eq!(unquoted("“smart quotes” site:github.com -\"not this\" x").as_deref(), Some("smart quotes site:github.com -\"not this\" x"));
        assert_eq!(unquoted("no quotes here"), None);
        assert_eq!(unquoted("only -\"excluded words\""), None);
        assert_eq!(unquoted("\"\""), None);
    }

    #[test]
    fn other_engines_say_where_results_come_from() {
        let p = Page {
            url: String::new(),
            title: String::new(),
            text: "## Search results\n\n1. [tokio](https://docs.rs/tokio/)\n   A runtime.".into(),
            needs_js: false,
            image: None,
            via: "Yahoo, Bing, asked directly".into(),
            note: Some("No answer from DuckDuckGo (it asked for a CAPTCHA).".into()),
        };
        let s = render_engines("tokio", 1, &p, Some("the extension isn't connected"), None);
        assert!(s.starts_with("Web search: tokio\nFrom: Yahoo, Bing, asked directly (Google in the user's Chrome wasn't available: the extension isn't connected)\nNo answer from DuckDuckGo"), "{s}");
        assert!(s.contains("1. [tokio](https://docs.rs/tokio/)") && s.ends_with("WebSearch with page=2.]"), "{s}");
        assert_eq!(google_unavailable(&NoGoogle::Failed(Failure::Blocked("a CAPTCHA".into()))), "Google turned the search away: a CAPTCHA");
        let not_set_up = NoGoogle::NotConnected("the Llama Code extension isn't set up".into());
        assert_eq!(google_unavailable(&not_set_up), "it isn't connected (the Llama Code extension isn't set up); Settings > Web sets it up");
        assert!(matches!(not_set_up.failure(), Failure::Other(e) if e.contains("Tell the user: Settings > Web")));
    }

    #[test]
    fn failures_say_what_to_do() {
        let s = render_failure("x", &Failure::Other(not_connected("the Llama Code extension isn't set up")));
        assert!(s.contains("isn't connected: the Llama Code extension isn't set up") && s.contains("Settings > Web"), "{s}");
        let b = render_failure("x", &Failure::Blocked("the page still showed a bot check".into()));
        assert!(b.contains("turned the search away") && b.contains("solve Google's check"), "{b}");
    }
}
