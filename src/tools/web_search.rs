//! WebSearch: Google's results for a query, loaded in the user's own Chrome
//! through the Llama Code extension (`extension.rs`) and read as a list of
//! results (`web::google_results`).
//!
//! Only the user's Chrome, whatever Settings say for WebFetch: Google turns
//! automated browsers away, so there is no fallback to the separate Chrome. When
//! Chrome is closed, connecting to the extension opens it minimized, as for
//! WebFetch.

use std::sync::Arc;

use serde_json::Value;
use url::Url;

use super::web::{self, Failure, Page};
use super::{ToolContext, ToolOutput, extension};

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
    let url = web::search_url(&q, page);
    let result = tokio::select! {
        r = search(&url) => r,
        _ = ctx.cancel.cancelled() => return ToolOutput::err("Interrupted."),
    };
    match result {
        Ok(p) => ToolOutput::ok(render(&q, page, &p)),
        Err(f) => ToolOutput::err(render_failure(&q, &f)),
    }
}

/// Load the results page in the user's Chrome (or reuse it from the cache).
async fn search(url: &Url) -> Result<Arc<Page>, Failure> {
    let key = url.to_string();
    if let Some(p) = web::cached(&key).filter(|p| p.via == VIA) {
        return Ok(p);
    }
    let r = extension::load(url.as_str()).await.map_err(|e| match e {
        extension::Error::NotConnected(why) => Failure::Other(not_connected(&why)),
        extension::Error::Failed(e) => Failure::Other(e),
    })?;
    let page = Arc::new(web::read_rendered(url, r, VIA.to_string()).await?);
    web::remember(key, page.clone());
    Ok(page)
}

fn not_connected(why: &str) -> String {
    format!(
        "WebSearch runs Google in the user's own Chrome through the Llama Code extension, which isn't connected: {why}. Tell the user: Settings > Web sets it up. WebFetch can still read pages whose address you know."
    )
}

/// The results as the model sees them.
pub fn render(query: &str, page: u32, p: &Page) -> String {
    let mut s = format!("Google search: {query}");
    if page > 1 {
        s.push_str(&format!(" (page {page})"));
    }
    s.push_str(&format!("\nLoaded in: {}\n\n", p.via));
    if p.text.starts_with("## Search results") {
        s.push_str(&p.text);
        s.push_str("\n\n[Read the pages that matter with WebFetch.");
        if page < MAX_PAGE {
            s.push_str(&format!(" More results: WebSearch with page={}.", page + 1));
        }
        s.push(']');
    } else {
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
        let s = render("rust wreq", 1, &page(results));
        assert!(s.starts_with("Google search: rust wreq\nLoaded in: the user's own Chrome"), "{s}");
        assert!(s.contains("1. [wreq - Rust](https://docs.rs/wreq)"), "{s}");
        assert!(s.ends_with("[Read the pages that matter with WebFetch. More results: WebSearch with page=2.]"), "{s}");
        let last = render("rust wreq", MAX_PAGE, &page(results));
        assert!(last.contains("(page 10)") && !last.contains("More results"), "{last}");
    }

    #[test]
    fn pages_without_results_are_shown() {
        let s = render("zzqx", 1, &page("Your search - zzqx - did not match any documents."));
        assert!(s.contains("no results that could be read") && s.contains("did not match any documents"), "{s}");
        // Links show as their text, so long addresses don't push the message out.
        let tabs = format!("[AI Mode](/search?q=zzqx&{0})\n\n[Videos](/search?q=zzqx&{0})\n\n", "sxsrf=AKL5y&fbs=ACAhT".repeat(80));
        let s = render("zzqx", 1, &page(&format!("{}Your search - zzqx - did not match any documents.", tabs.repeat(3))));
        assert!(s.contains("AI Mode\n\nVideos") && !s.contains("sxsrf"), "{s}");
        assert!(s.contains("did not match any documents"), "{s}");
        let long = render("x", 1, &page(&"y".repeat(EXCERPT + 10)));
        assert!(long.ends_with("[…]"));
        assert!(render("x", 1, &page("")).contains("(no text)"));
    }

    #[test]
    fn failures_say_what_to_do() {
        let s = render_failure("x", &Failure::Other(not_connected("the Llama Code extension isn't set up")));
        assert!(s.contains("isn't connected: the Llama Code extension isn't set up") && s.contains("Settings > Web"), "{s}");
        let b = render_failure("x", &Failure::Blocked("the page still showed a bot check".into()));
        assert!(b.contains("turned the search away") && b.contains("solve Google's check"), "{b}");
    }
}
