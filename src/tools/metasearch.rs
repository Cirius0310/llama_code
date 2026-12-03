//! WebSearch without the user's Chrome: Yahoo's, Bing's and DuckDuckGo's plain HTML
//! results, asked at once over HTTP as Safari and merged into one list (a site
//! several engines rank goes up). The idea is sharp-search's
//! (github.com/Belluxx/sharp-search, MIT), which merges engines through SearXNG; the
//! requests and parsers here are the app's own.
//!
//! On 25 coding and documentation queries (2026-12-03, through SearXNG): Yahoo alone
//! had the expected site in the top 5 for 24, Yahoo and Bing merged for 24, Bing alone
//! for 18. Bing and DuckDuckGo turn Chrome's fingerprint away but not Safari's, and
//! DuckDuckGo answers a burst of queries with a CAPTCHA, so an engine that fails is
//! left out of that search and named. `LLAMA_CODE_SEARCH_ENGINES_URL` sends every
//! engine's request to a stand-in (`<base>/yahoo`, `/bing`, `/duckduckgo`; tests).

use std::collections::HashMap;
use std::time::Duration;

use dom_smoothie::dom_query::{Document, Selection};
use url::Url;

/// Results shown for a search.
pub const SHOWN: usize = 10;
/// How long one engine may take.
const ENGINE_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest snippet, in characters.
const SNIPPET: usize = 400;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Yahoo,
    Bing,
    DuckDuckGo,
}

impl Engine {
    pub fn name(self) -> &'static str {
        match self {
            Engine::Yahoo => "Yahoo",
            Engine::Bing => "Bing",
            Engine::DuckDuckGo => "DuckDuckGo",
        }
    }

    fn path(self) -> &'static str {
        match self {
            Engine::Yahoo => "yahoo",
            Engine::Bing => "bing",
            Engine::DuckDuckGo => "duckduckgo",
        }
    }
}

/// One result as an engine listed it.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub url: String,
    pub title: String,
    pub snippet: String,
}

/// A merged result and the engines that had it.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub engines: Vec<Engine>,
}

/// What a search found, and which engines failed and why.
#[derive(Debug, Default)]
pub struct Outcome {
    pub hits: Vec<Hit>,
    pub asked: Vec<Engine>,
    pub failed: Vec<(Engine, String)>,
}

fn stand_in() -> Option<String> {
    std::env::var("LLAMA_CODE_SEARCH_ENGINES_URL").ok().filter(|s| !s.trim().is_empty())
}

/// The engines for results page `page` (DuckDuckGo's later pages need a token from
/// its first, so it only answers page 1).
pub fn engines(page: u32) -> Vec<Engine> {
    if page <= 1 {
        vec![Engine::Yahoo, Engine::Bing, Engine::DuckDuckGo]
    } else {
        vec![Engine::Yahoo, Engine::Bing]
    }
}

/// Search the engines at once and merge what they found.
pub async fn search(query: &str, page: u32) -> Outcome {
    let asked = engines(page);
    let answers = futures::future::join_all(asked.iter().map(|&e| async move {
        let r = tokio::time::timeout(ENGINE_TIMEOUT, ask(e, query, page))
            .await
            .unwrap_or_else(|_| Err(format!("no answer within {} s", ENGINE_TIMEOUT.as_secs())));
        (e, r)
    }))
    .await;
    let mut lists = Vec::new();
    let mut failed = Vec::new();
    for (e, r) in answers {
        match r {
            Ok(items) => lists.push((e, items)),
            Err(why) => failed.push((e, why)),
        }
    }
    Outcome { hits: merge(&lists, SHOWN), asked, failed }
}

/// One engine's results page, parsed.
async fn ask(engine: Engine, query: &str, page: u32) -> Result<Vec<Item>, String> {
    let client = super::web::SAFARI.as_ref().map_err(|e| format!("the HTTP client failed to start: {e}"))?;
    let base = stand_in();
    let request = match engine {
        Engine::DuckDuckGo => {
            let url = match &base {
                Some(b) => format!("{}/{}", b.trim_end_matches('/'), engine.path()),
                None => "https://html.duckduckgo.com/html/".to_string(),
            };
            let form = url::form_urlencoded::Serializer::new(String::new()).append_pair("q", query).append_pair("kl", "wt-wt").finish();
            client.post(url).header("content-type", "application/x-www-form-urlencoded").body(form)
        }
        _ => client.get(request_url(engine, query, page, base.as_deref()).as_str()),
    };
    let resp = request.send().await.map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let body = resp.text().await.map_err(|e| e.to_string())?;
    if status >= 400 {
        return Err(format!("HTTP {status}"));
    }
    let items = parse(engine, &body);
    if items.is_empty() && looks_blocked(&body) {
        return Err("it asked for a CAPTCHA".into());
    }
    Ok(items)
}

/// The engine's results page for `query` (`base` replaces the engine's site).
pub fn request_url(engine: Engine, query: &str, page: u32, base: Option<&str>) -> Url {
    let site = match engine {
        Engine::Yahoo => "https://search.yahoo.com/search",
        Engine::Bing => "https://www.bing.com/search",
        Engine::DuckDuckGo => "https://html.duckduckgo.com/html/",
    };
    let address = match base {
        Some(b) => format!("{}/{}", b.trim_end_matches('/'), engine.path()),
        None => site.to_string(),
    };
    let mut url = Url::parse(&address).unwrap_or_else(|_| Url::parse(site).unwrap());
    {
        let mut q = url.query_pairs_mut();
        match engine {
            Engine::Yahoo => {
                q.append_pair("p", query);
                if page > 1 {
                    q.append_pair("b", &((page - 1) * 7 + 1).to_string()).append_pair("pz", "7");
                }
            }
            Engine::Bing => {
                q.append_pair("q", query).append_pair("setlang", "en");
                if page > 1 {
                    q.append_pair("first", &((page - 1) * 10 + 1).to_string());
                }
            }
            Engine::DuckDuckGo => {
                q.append_pair("q", query);
            }
        }
    }
    url
}

/// A page without results that asks to prove one isn't a bot.
fn looks_blocked(body: &str) -> bool {
    let head: String = body.chars().take(60_000).collect::<String>().to_ascii_lowercase();
    ["captcha", "anomaly-modal", "unusual traffic", "are you a robot", "bots use duckduckgo"].iter().any(|m| head.contains(m))
}

/// The results on an engine's page, in its order, ads left out.
pub fn parse(engine: Engine, html: &str) -> Vec<Item> {
    let doc = Document::from(html);
    let mut items: Vec<Item> = Vec::new();
    let mut push = |url: Option<String>, title: String, snippet: String| {
        let Some(url) = url.filter(|u| u.starts_with("http://") || u.starts_with("https://")) else { return };
        if title.is_empty() || items.iter().any(|i| i.url == url) {
            return;
        }
        items.push(Item { url, title, snippet: clip(&snippet) });
    };
    match engine {
        Engine::Yahoo => {
            for block in doc.select("div.algo-sr").iter() {
                let link = block.select(".compTitle a");
                let title = text(&block.select(".compTitle h3"));
                push(link.attr("href").map(|h| yahoo_target(&h)), title, text(&block.select(".compText")));
            }
        }
        Engine::Bing => {
            for block in doc.select("li.b_algo").iter() {
                // A snippet's links are Bing's own ("Read more").
                block.select("p a").remove();
                let link = block.select("h2 a");
                let caption = block.select(".b_caption p");
                let snippet = if caption.exists() { text(&caption.first()) } else { text(&block.select("p").first()) };
                push(link.attr("href").map(|h| bing_target(&h)), text(&link), snippet);
            }
        }
        Engine::DuckDuckGo => {
            for block in doc.select("div.result").iter() {
                if block.has_class("result--ad") {
                    continue;
                }
                let link = block.select("a.result__a");
                push(link.attr("href").map(|h| duckduckgo_target(&h)), text(&link), text(&block.select(".result__snippet")));
            }
        }
    }
    items
}

fn text(s: &Selection) -> String {
    s.text().split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clip(s: &str) -> String {
    match s.char_indices().nth(SNIPPET) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Yahoo's links go through its redirect, the target in `/RU=<percent-encoded>/`.
pub fn yahoo_target(href: &str) -> String {
    let Some(start) = href.find("/RU=") else { return href.to_string() };
    let rest = &href[start + 4..];
    let end = rest.find("/RK=").or_else(|| rest.find("/RS=")).unwrap_or(rest.len());
    percent_decode(&rest[..end])
}

/// Bing's links go through `bing.com/ck/a`, the target base64 in `u=a1…`.
pub fn bing_target(href: &str) -> String {
    use base64::Engine as _;
    let Ok(url) = Url::parse(href) else { return href.to_string() };
    if !url.host_str().is_some_and(|h| h.ends_with("bing.com")) || !url.path().starts_with("/ck/") {
        return href.to_string();
    }
    let Some(u) = url.query_pairs().find(|(k, _)| k == "u").map(|(_, v)| v.to_string()) else {
        return href.to_string();
    };
    let encoded = u.strip_prefix("a1").unwrap_or(&u);
    base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded.trim_end_matches('='))
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .unwrap_or_else(|| href.to_string())
}

/// DuckDuckGo's links are direct, or through `duckduckgo.com/l/?uddg=<target>`.
pub fn duckduckgo_target(href: &str) -> String {
    let full = if href.starts_with("//") { format!("https:{href}") } else { href.to_string() };
    match Url::parse(&full) {
        Ok(u) if u.host_str().is_some_and(|h| h.ends_with("duckduckgo.com")) && u.path().starts_with("/l/") => u
            .query_pairs()
            .find(|(k, _)| k == "uddg")
            .map(|(_, v)| v.to_string())
            .unwrap_or(full),
        _ => full,
    }
}

fn percent_decode(s: &str) -> String {
    url::form_urlencoded::parse(format!("x={}", s.replace('+', "%2B")).as_bytes())
        .next()
        .map(|(_, v)| v.to_string())
        .unwrap_or_else(|| s.to_string())
}

/// The same page however an engine wrote it (scheme, `www.`, a trailing slash).
fn key(url: &str) -> String {
    let Ok(u) = Url::parse(url) else { return url.to_string() };
    let host = u.host_str().unwrap_or("").trim_start_matches("www.").to_lowercase();
    let path = u.path().trim_end_matches('/');
    match u.query() {
        Some(q) => format!("{host}{path}?{q}"),
        None => format!("{host}{path}"),
    }
}

/// Merge the engines' lists: each listing adds 1/rank, a result several engines
/// have is multiplied by how many; the best `n` in order. Title and snippet come
/// from the first engine that had the result, a longer snippet from another.
pub fn merge(lists: &[(Engine, Vec<Item>)], n: usize) -> Vec<Hit> {
    let mut order: Vec<String> = Vec::new();
    let mut found: HashMap<String, (Hit, f64)> = HashMap::new();
    for (engine, items) in lists {
        for (i, item) in items.iter().enumerate() {
            let k = key(&item.url);
            let add = 1.0 / (i + 1) as f64;
            match found.get_mut(&k) {
                Some((hit, score)) => {
                    *score += add;
                    if !hit.engines.contains(engine) {
                        hit.engines.push(*engine);
                    }
                    if item.snippet.len() > hit.snippet.len() {
                        hit.snippet = item.snippet.clone();
                    }
                }
                None => {
                    order.push(k.clone());
                    let hit = Hit { url: item.url.clone(), title: item.title.clone(), snippet: item.snippet.clone(), engines: vec![*engine] };
                    found.insert(k, (hit, add));
                }
            }
        }
    }
    let mut ranked: Vec<(usize, Hit, f64)> = order
        .iter()
        .enumerate()
        .filter_map(|(i, k)| found.remove(k).map(|(h, s)| (i, h.clone(), s * h.engines.len() as f64)))
        .collect();
    ranked.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    ranked.into_iter().take(n).map(|(_, h, _)| h).collect()
}

/// The merged results as Markdown, like Google's (`web::google_results`).
pub fn markdown(hits: &[Hit]) -> String {
    let mut s = String::from("## Search results\n");
    for (i, h) in hits.iter().enumerate() {
        s.push_str(&format!("\n{}. [{}]({})", i + 1, h.title.replace(['[', ']'], ""), h.url));
        if !h.snippet.is_empty() {
            s.push_str(&format!("\n   {}", h.snippet));
        }
        s.push('\n');
    }
    s.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(url: &str) -> Item {
        Item { url: url.into(), title: format!("Title of {url}"), snippet: String::new() }
    }

    #[test]
    fn reads_yahoo() {
        let html = r#"<div class="dd algo algo-sr Sr"><div class="compTitle"><a href="https://r.search.yahoo.com/_ylt=A;_ylu=B/RV=2/RE=1/RO=10/RU=https%3a%2f%2fdocs.rs%2ftokio%2flatest%2ftokio%2ftask%2ffn.spawn_blocking.html/RK=2/RS=x-"><span>Docs.rs</span><h3 class="title"><span>spawn_blocking in tokio::task - Rust</span></h3></a></div><div class="compText"><p> Tokio will <b>spawn</b> more threads. </p></div></div>
            <div class="dd ad"><a href="https://ads.example/">An ad</a></div>"#;
        let items = parse(Engine::Yahoo, html);
        assert_eq!(items, vec![Item {
            url: "https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html".into(),
            title: "spawn_blocking in tokio::task - Rust".into(),
            snippet: "Tokio will spawn more threads.".into(),
        }]);
    }

    #[test]
    fn reads_bing() {
        let html = r#"<ol><li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=880c&amp;u=a1aHR0cHM6Ly9kb2NzLnJzL3Rva2lvLw&amp;ntb=1">tokio - Rust</a></h2><div class="b_caption"><p class="b_lineclamp2">A runtime for writing reliable network applications.<a href="https://www.bing.com/ck/a?u=x">Read more</a></p></div></li>
            <li class="b_ad"><h2><a href="https://ads.example/">Ad</a></h2></li>
            <li class="b_algo"><h2><a href="https://tokio.rs/">Tokio</a></h2><p>Build reliable network applications.</p></li></ol>"#;
        let items = parse(Engine::Bing, html);
        assert_eq!(items.len(), 2);
        assert_eq!((items[0].url.as_str(), items[0].title.as_str()), ("https://docs.rs/tokio/", "tokio - Rust"));
        assert_eq!(items[0].snippet, "A runtime for writing reliable network applications.");
        assert_eq!((items[1].url.as_str(), items[1].snippet.as_str()), ("https://tokio.rs/", "Build reliable network applications."));
    }

    #[test]
    fn reads_duckduckgo() {
        let html = r#"<div class="result results_links web-result"><h2 class="result__title"><a class="result__a" href="https://docs.rs/tokio/">tokio - <b>Rust</b></a></h2><a class="result__snippet" href="https://docs.rs/tokio/">A runtime.</a></div>
            <div class="result result--ad"><a class="result__a" href="https://ads.example/">Ad</a></div>
            <div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftokio.rs%2Ftokio%2Ftutorial&amp;rut=abc">Tutorial</a></div>"#;
        let items = parse(Engine::DuckDuckGo, html);
        assert_eq!(items.iter().map(|i| i.url.as_str()).collect::<Vec<_>>(), ["https://docs.rs/tokio/", "https://tokio.rs/tokio/tutorial"]);
        assert_eq!((items[0].title.as_str(), items[0].snippet.as_str()), ("tokio - Rust", "A runtime."));
    }

    #[test]
    fn captcha_pages_are_told_apart_from_empty_ones() {
        assert!(looks_blocked("<form id=\"challenge-form\"><div class=\"anomaly-modal__title\">Unfortunately, bots use DuckDuckGo too.</div>"));
        assert!(!looks_blocked("<p>No results found for <b>zzqx</b>.</p>"));
        assert!(parse(Engine::Bing, "<p>No results</p>").is_empty());
    }

    #[test]
    fn unwraps_redirects() {
        assert_eq!(yahoo_target("https://r.search.yahoo.com/x/RU=https%3a%2f%2fa.com%2fb%3fc%3d1%2bd/RK=2/RS=z"), "https://a.com/b?c=1+d");
        assert_eq!(yahoo_target("https://a.com/"), "https://a.com/");
        assert_eq!(bing_target("https://www.bing.com/ck/a?!&&p=1&u=a1aHR0cHM6Ly9kb2NzLnJzL3Rva2lvLw&ntb=1"), "https://docs.rs/tokio/");
        assert_eq!(bing_target("https://example.com/x?u=a1zz"), "https://example.com/x?u=a1zz");
        assert_eq!(duckduckgo_target("//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.com%2F&rut=1"), "https://a.com/");
    }

    #[test]
    fn merges_by_rank_and_agreement() {
        let lists = vec![
            (Engine::Yahoo, vec![item("https://a.com/"), item("https://b.com/"), item("https://c.com/")]),
            (Engine::Bing, vec![item("https://www.c.com"), item("https://d.com/")]),
        ];
        let hits = merge(&lists, 10);
        let urls: Vec<&str> = hits.iter().map(|h| h.url.as_str()).collect();
        // c.com: both engines (1/3 + 1/1) × 2; then a (1), b and d (1/2, in the order found).
        assert_eq!(urls, ["https://c.com/", "https://a.com/", "https://b.com/", "https://d.com/"]);
        assert_eq!(hits[0].engines, vec![Engine::Yahoo, Engine::Bing]);
        assert_eq!(merge(&lists, 2).len(), 2);
    }

    #[test]
    fn requests_page_through_results() {
        assert_eq!(request_url(Engine::Yahoo, "a b", 1, None).as_str(), "https://search.yahoo.com/search?p=a+b");
        assert_eq!(request_url(Engine::Yahoo, "a", 3, None).as_str(), "https://search.yahoo.com/search?p=a&b=15&pz=7");
        assert_eq!(request_url(Engine::Bing, "a", 2, None).as_str(), "https://www.bing.com/search?q=a&setlang=en&first=11");
        assert_eq!(request_url(Engine::Bing, "a", 1, Some("http://127.0.0.1:9/")).as_str(), "http://127.0.0.1:9/bing?q=a&setlang=en");
        assert_eq!(engines(2), vec![Engine::Yahoo, Engine::Bing]);
    }

    #[test]
    fn markdown_lists_results() {
        let hits = vec![Hit { url: "https://a.com/".into(), title: "A [site]".into(), snippet: "About A.".into(), engines: vec![Engine::Yahoo] }];
        assert_eq!(markdown(&hits), "## Search results\n\n1. [A site](https://a.com/)\n   About A.");
    }
}
