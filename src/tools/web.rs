//! WebFetch: read web pages.
//!
//! Requests go out with Chrome's TLS and HTTP/2 fingerprint and headers (`wreq`),
//! which gets past the passive bot checks that turn away ordinary HTTP clients.
//! Pages behind an active check (Cloudflare's "Just a moment…", CAPTCHAs), pages
//! that refuse the request, and pages that only show content with JavaScript are
//! loaded in a browser instead: the user's own Chrome through the Llama Code
//! extension (`extension.rs`), or a separate hidden one (`chrome.rs`), as
//! Settings say. What is still blocked there is reported, so the model looks
//! elsewhere.
//! When no browser gets the page either (none installed, turned off, or still
//! blocked there), `fetch_without_browser` tries what sharp-search
//! (github.com/Belluxx/sharp-search, MIT) does: Safari's fingerprint, then the
//! link previews of Slack and iMessage, which many sites let through.
//! HTML is reduced to its readable part (Mozilla Readability's method, via
//! `dom_smoothie`) and returned as Markdown.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime};

use dom_smoothie::dom_query::Document;
use dom_smoothie::{Config, Readability, TextMode};
use futures::StreamExt;
use serde_json::Value;
use url::Url;
use wreq::header::HeaderMap;
use wreq_util::{Emulation, Platform, Profile};

use super::chrome::Rendered;
use super::{ToolContext, ToolOutput, chrome, extension, github};
use crate::config::BrowserMode;

pub const MAX_URLS: usize = 10;
/// Characters of page text one call returns, shared by its URLs.
pub const PAGE_BUDGET: usize = 20_000;
/// Largest response read.
const MAX_BODY: usize = 10 * 1024 * 1024;
/// How long a fetched page is reused (also what `offset` reads from).
const CACHE_TTL: Duration = Duration::from_secs(15 * 60);
/// Saved full texts of long pages are removed after this.
const SAVED_TTL: Duration = Duration::from_secs(24 * 3600);
/// An article shorter than this is not trusted; the whole page is used instead.
const MIN_ARTICLE_CHARS: usize = 250;

#[derive(Debug, Clone, PartialEq)]
pub struct Page {
    /// Final URL, after redirects.
    pub url: String,
    pub title: String,
    pub text: String,
    /// The page shows little without JavaScript (probably rendered in the browser).
    pub needs_js: bool,
    /// An image, as a data URL for the model.
    pub image: Option<String>,
    /// Which browser loaded it ("" = plain HTTP).
    pub via: String,
    /// Said after the text (e.g. why it is so short).
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Failure {
    /// A bot check answered instead of the site.
    Blocked(String),
    /// HTTP 401 or 403: the site refused the request (no bot check named).
    Denied(String),
    Other(String),
}

/// URLs from the arguments: `urls` (array, or a string some models send), or `url`.
pub fn urls(args: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    match args.get("urls") {
        Some(Value::Array(a)) => out.extend(a.iter().filter_map(Value::as_str).map(str::to_string)),
        Some(Value::String(s)) => match serde_json::from_str::<Vec<String>>(s) {
            Ok(list) => out.extend(list),
            Err(_) => out.extend(s.split([',', ' ', '\n']).map(str::to_string)),
        },
        _ => {}
    }
    if let Some(u) = args.get("url").and_then(Value::as_str) {
        out.push(u.to_string());
    }
    let mut seen = Vec::new();
    for u in out {
        let u = u.trim().to_string();
        if !u.is_empty() && !seen.contains(&u) {
            seen.push(u);
        }
    }
    seen
}

/// Parse a model-supplied URL: `https://` is assumed when the scheme is missing,
/// and GitHub file pages are read as their raw file.
pub fn parse_url(raw: &str) -> Result<Url, String> {
    let raw = raw.trim().trim_matches(['<', '>', '"', '\'', '`']);
    let with_scheme = if raw.contains("://") {
        raw.to_string()
    } else {
        format!("https://{raw}")
    };
    let mut url = Url::parse(&with_scheme).map_err(|e| format!("not a valid URL ({e})"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!("only http and https URLs can be fetched, not {}:", url.scheme()));
    }
    if url.host_str().is_none_or(str::is_empty) {
        return Err("the URL has no host".into());
    }
    url.set_fragment(None);
    // github.com/<owner>/<repo>/blob/<ref>/<path>: the page is a JavaScript app
    // around the file; the raw file is what's wanted.
    if url.host_str() == Some("github.com") {
        let parts: Vec<&str> = url.path().trim_start_matches('/').splitn(4, '/').collect();
        if let [owner, repo, "blob", rest] = parts[..]
            && let Ok(raw) = Url::parse(&format!("https://raw.githubusercontent.com/{owner}/{repo}/{rest}"))
        {
            url = raw;
        }
    }
    Ok(url)
}

/// Host of a URL as shown to the user and used in permission rules (no `www.`).
pub fn host_of(raw: &str) -> String {
    parse_url(raw)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.trim_start_matches("www.").to_string()))
        .unwrap_or_else(|| raw.trim().to_string())
}

pub(super) static CLIENT: LazyLock<Result<wreq::Client, String>> = LazyLock::new(|| {
    // The platform the user agent names matches the real one, so it agrees with
    // what the network stack itself gives away.
    let platform = if cfg!(target_os = "macos") {
        Platform::MacOS
    } else if cfg!(windows) {
        Platform::Windows
    } else {
        Platform::Linux
    };
    wreq::Client::builder()
        .emulation(
            Emulation::builder()
                .profile(Profile::Chrome149)
                .platform(platform)
                .build(),
        )
        .cookie_store(true)
        .redirect(wreq::redirect::Policy::limited(10))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(|e| e.to_string())
});

/// A client with Safari's TLS and HTTP/2 fingerprint and headers: some checks let
/// Safari through where they stop Chrome's (Bing, DuckDuckGo, Bloomberg, Skyscanner
/// on 2026-12-03). Also the fallback search's client (`metasearch.rs`).
pub(super) static SAFARI: LazyLock<Result<wreq::Client, String>> = LazyLock::new(|| {
    wreq::Client::builder()
        .emulation(Emulation::builder().profile(Profile::Safari26_4).platform(Platform::MacOS).build())
        .cookie_store(true)
        .redirect(wreq::redirect::Policy::limited(10))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())
});

/// Link-preview fetchers (Slack's, then iMessage's, which names Facebook's and
/// Twitter's too): sites that turn bots away often serve their pages to these, so
/// shared links show a preview. sharp-search's list.
const PREVIEW_AGENTS: [(&str, &str); 2] = [
    ("Slack's link preview", "Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)"),
    (
        "iMessage's link preview",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_11_1) AppleWebKit/601.2.4 (KHTML, like Gecko) Version/9.0.1 Safari/601.2.4 facebookexternalhit/1.1 Facebot Twitterbot/1.0",
    ),
];

fn preview_client(agent: &str) -> Result<wreq::Client, String> {
    wreq::Client::builder()
        .user_agent(agent)
        .redirect(wreq::redirect::Policy::limited(10))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())
}

type Cache = HashMap<String, (Instant, Arc<Page>)>;
static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Default::default);

pub(super) fn cached(key: &str) -> Option<Arc<Page>> {
    let mut cache = CACHE.lock().unwrap();
    cache.retain(|_, (at, _)| at.elapsed() < CACHE_TTL);
    cache.get(key).map(|(_, p)| p.clone())
}

pub(super) fn remember(key: String, page: Arc<Page>) {
    let mut cache = CACHE.lock().unwrap();
    if cache.len() >= 64
        && let Some(oldest) = cache.iter().min_by_key(|(_, (at, _))| *at).map(|(k, _)| k.clone())
    {
        cache.remove(&oldest);
    }
    cache.insert(key, (Instant::now(), page));
}

/// Fetch one URL (or reuse it from the cache): over HTTP first, then in Chrome
/// when that is blocked, refused, or the page needs JavaScript. `browser`: go to
/// Chrome straight away (pages that need the user's login). A GitHub file that
/// isn't there is answered with where it is (`github::not_found`).
pub async fn fetch(url: Url, browser: bool) -> Result<Arc<Page>, Failure> {
    match fetch_page(url.clone(), browser).await {
        Ok(p) => Ok(match login_wall(&url, &p) {
            Some(note) => Arc::new(Page {
                note: Some(match &p.note {
                    Some(n) => format!("{n} {note}"),
                    None => note,
                }),
                ..(*p).clone()
            }),
            None => p,
        }),
        Err(Failure::Other(e)) if gone(&e) => Err(Failure::Other(match missing(&url).await {
            Some(hint) => format!("{e}. {hint}"),
            None => e,
        })),
        Err(f) => Err(f),
    }
}

/// The site says there is no such page (404, 410).
fn gone(e: &str) -> bool {
    e.starts_with("HTTP 404") || e.starts_with("HTTP 410")
}

/// Where to look for a page that isn't there: a GitHub file's real place, a
/// Wikipedia article's search.
async fn missing(url: &Url) -> Option<String> {
    match github::not_found(url).await {
        Some(hint) => Some(hint),
        None => wikipedia_search(url),
    }
}

/// For a Wikipedia article that doesn't exist: Wikipedia's search for its title.
fn wikipedia_search(url: &Url) -> Option<String> {
    let host = url.host_str().filter(|h| h.ends_with(".wikipedia.org"))?;
    let title = github::decode(url.path().strip_prefix("/wiki/")?).replace('_', " ");
    let title = title.trim();
    if title.is_empty() {
        return None;
    }
    let mut search = Url::parse(&format!("https://{host}/w/index.php")).ok()?;
    search.query_pairs_mut().append_pair("search", title).append_pair("fulltext", "1");
    Some(format!("Wikipedia has no article named \"{title}\"; its search for it: {search}"))
}

async fn fetch_page(url: Url, browser: bool) -> Result<Arc<Page>, Failure> {
    let key = url.to_string();
    if let Some(p) = cached(&key).filter(|p| !browser || !p.via.is_empty()) {
        return Ok(p);
    }
    let cfg = crate::config::Config::load();
    let mode = cfg.web_browser;
    // A plain request where it can't work only adds to what makes a site wary.
    let plain = !browser && (mode == BrowserMode::Off || plain_first(&url));
    let first = if plain { Some(fetch_http(&url).await) } else { None };
    match &first {
        Some(Ok(p)) if !p.needs_js => {
            let p = Arc::new(p.clone());
            remember(key, p.clone());
            return Ok(p);
        }
        Some(Err(Failure::Other(e))) => return Err(Failure::Other(e.clone())),
        Some(Err(Failure::Blocked(_))) => {
            if let Some(host) = url.host_str() {
                BLOCKED_HOSTS.lock().unwrap().insert(host.to_string());
            }
        }
        _ => {}
    }
    let second = if mode == BrowserMode::Off {
        Err(Failure::Other("loading pages in Chrome is turned off in Settings".into()))
    } else {
        from_chrome(&url, mode, cfg.show_page_windows).await
    };
    // No browser got it: the ways past bot checks that need none. Not when the
    // site told Chrome there is no such page.
    let second = match second {
        Err(Failure::Other(e)) if gone(&e) => Err(Failure::Other(e)),
        Err(e) => {
            let have = match &first {
                Some(Ok(p)) => p.text.len(),
                _ => 0,
            };
            fetch_without_browser(&url, have).await.ok_or(e)
        }
        ok => ok,
    };
    let result = settle(first, second);
    if let Ok(p) = &result {
        remember(key, p.clone());
    }
    result
}

/// Sites that blocked a plain request in this run: they get the browser at once.
static BLOCKED_HOSTS: LazyLock<Mutex<std::collections::HashSet<String>>> = LazyLock::new(Default::default);

/// Is a plain request worth trying first? Not for Google Search (it needs
/// JavaScript, and each plain request counts as bot traffic), nor for pages
/// that need a login, nor for sites that blocked one already.
fn plain_first(url: &Url) -> bool {
    !is_google_search(url) && !needs_login(url) && !BLOCKED_HOSTS.lock().unwrap().contains(url.host_str().unwrap_or(""))
}

/// Pages that show their content only to a logged-in visitor: GitHub's code
/// search (a plain request gets "Sign in to search code"; the user's own Chrome
/// is logged in).
fn needs_login(url: &Url) -> bool {
    url.host_str() == Some("github.com")
        && url.path() == "/search"
        && url.query_pairs().any(|(k, v)| k == "type" && v.eq_ignore_ascii_case("code"))
}

/// What to tell the model when a page that needs a login showed its sign-in
/// prompt instead (the browser used isn't logged in, or none was).
fn login_wall(url: &Url, page: &Page) -> Option<String> {
    (needs_login(url) && page.text.contains("Sign in to search code")).then(|| {
        "GitHub's code search needs a GitHub login, and this page was loaded without one. Search code with `gh search code` in Bash if the GitHub CLI is logged in, or with grep.app's API (https://grep.app/api/search?q=…).".to_string()
    })
}

fn is_google_search(url: &Url) -> bool {
    is_search_page(url, search_override().as_deref())
}

/// A Google results page, or a page under `other` (the tests' stand-in for Google).
fn is_search_page(url: &Url, other: Option<&str>) -> bool {
    let host = url.host_str().unwrap_or("");
    let google = host == "google.com" || host.ends_with(".google.com") || host.contains(".google.");
    (google && url.path() == "/search") || other.is_some_and(|base| url.as_str().starts_with(base))
}

const GOOGLE_SEARCH: &str = "https://www.google.com/search";

/// Where searches go instead of Google (`LLAMA_CODE_SEARCH_URL`; GUI tests serve a
/// results page of their own).
fn search_override() -> Option<String> {
    std::env::var("LLAMA_CODE_SEARCH_URL").ok().filter(|s| !s.trim().is_empty())
}

/// The Google results page for a query: Google's labels in English (the parser
/// knows them), `page` 1 for the first ten results.
pub fn search_url(query: &str, page: u32) -> Url {
    search_url_on(search_override().as_deref().unwrap_or(GOOGLE_SEARCH), query, page)
}

fn search_url_on(base: &str, query: &str, page: u32) -> Url {
    let mut url = Url::parse(base).unwrap_or_else(|_| Url::parse(GOOGLE_SEARCH).unwrap());
    {
        let mut q = url.query_pairs_mut();
        q.append_pair("q", query).append_pair("hl", "en");
        if page > 1 {
            q.append_pair("start", &((page - 1) * 10).to_string());
        }
    }
    url
}

/// The answer for a URL, from the plain request (`None` if it was skipped) and
/// the attempt in Chrome.
fn settle(first: Option<Result<Page, Failure>>, chrome: Result<Page, Failure>) -> Result<Arc<Page>, Failure> {
    let why_not = |e: &Failure| match e {
        Failure::Blocked(w) => format!("in Chrome it was blocked too: {w}"),
        Failure::Denied(w) | Failure::Other(w) => format!("loading it in Chrome failed: {w}"),
    };
    match (first, chrome) {
        (_, Ok(p)) => Ok(Arc::new(p)),
        // The site itself, in Chrome, says there is no such page: that is the
        // answer, whatever turned the plain request away (Wikipedia refuses plain
        // requests: a missing article read as "403 Forbidden … refused").
        (Some(Err(_)), Err(Failure::Other(e))) if gone(&e) => {
            Err(Failure::Other(format!("{e} (in Chrome; the site had turned away a plain request)")))
        }
        (None, Err(e)) => Err(e),
        (Some(Ok(p)), Err(e)) => Ok(Arc::new(Page {
            note: Some(format!(
                "This page shows little without JavaScript, and {}. Look for the same information elsewhere: an API, a raw file, other documentation.",
                why_not(&e)
            )),
            ..p
        })),
        (Some(Err(Failure::Blocked(w))), Err(e)) => Err(Failure::Blocked(format!("{w}; {}", why_not(&e)))),
        (Some(Err(Failure::Denied(w))), Err(Failure::Blocked(b))) => Err(Failure::Blocked(format!("{w}; in Chrome: {b}"))),
        (Some(Err(Failure::Denied(w))), Err(e)) => Err(Failure::Denied(format!("{w}; {}", why_not(&e)))),
        (Some(Err(f)), Err(_)) => Err(f),
    }
}

/// Load a page in Chrome and read it like a fetched one.
async fn from_chrome(url: &Url, mode: BrowserMode, show_windows: bool) -> Result<Page, Failure> {
    let separate = |why: Option<String>| async move {
        let r = chrome::load(url.as_str()).await.map_err(Failure::Other)?;
        let via = match why {
            Some(why) => format!("a separate Chrome without the user's logins ({why})"),
            None => "a separate Chrome without the user's logins".to_string(),
        };
        Ok::<_, Failure>((r, via))
    };
    let mode = if mode == BrowserMode::Yours && !extension::usable(show_windows).await { None } else { Some(mode) };
    let (r, via) = match mode {
        None => separate(Some(format!("the user's Chrome isn't used: {}", extension::WINDOWS_WOULD_SHOW))).await?,
        Some(BrowserMode::Yours) => match extension::load(url.as_str()).await {
            Ok(r) => (r, "the user's own Chrome (logged in as the user)".to_string()),
            Err(extension::Error::NotConnected(why)) => {
                separate(Some(format!("the user's Chrome isn't connected: {why}; see Settings > Web"))).await?
            }
            Err(extension::Error::Failed(e)) => return Err(Failure::Other(e)),
        },
        Some(_) => separate(None).await?,
    };
    read_rendered(url, r, via).await
}

/// A page a browser loaded (`url` was asked for), read like a fetched one: a bot
/// check still showing or an HTTP error is a failure.
pub(super) async fn read_rendered(url: &Url, r: Rendered, via: String) -> Result<Page, Failure> {
    let final_url = Url::parse(&r.url).unwrap_or_else(|_| url.clone());
    // Judged from what the page shows (`Rendered::challenge`): normal pages carry
    // the bot checks' scripts and styles too, so `detect_block` would misfire.
    if r.challenge {
        return Err(Failure::Blocked(format!(
            "the page still showed a bot check (\"{}\") after {} s",
            r.title.trim(),
            chrome::CHECK_TIMEOUT.as_secs()
        )));
    }
    if r.status == 429 {
        return Err(Failure::Blocked("the site is rate limiting requests (HTTP 429)".into()));
    }
    if r.status >= 400 {
        let e = status_line(r.status);
        return Err(if matches!(r.status, 401 | 403) { Failure::Denied(e) } else { Failure::Other(e) });
    }
    let page = |title: String, text: String| Page {
        url: final_url.to_string(),
        title,
        text,
        needs_js: false,
        image: None,
        via: via.clone(),
        note: None,
    };
    if !is_html(&r.content_type) {
        return Ok(page(r.title, r.text));
    }
    let base = final_url.to_string();
    let (title, md) = tokio::task::spawn_blocking(move || html_to_markdown(&r.html, &base))
        .await
        .map_err(|e| Failure::Other(format!("reading the page failed: {e}")))?;
    Ok(page(title, md))
}

/// Fetch one URL over HTTP.
async fn fetch_http(url: &Url) -> Result<Page, Failure> {
    let client = CLIENT
        .as_ref()
        .map_err(|e| Failure::Other(format!("the HTTP client failed to start: {e}")))?;
    fetch_http_with(client, url).await
}

/// Without a browser: ask as Safari, then as the link previews (`PREVIEW_AGENTS`).
/// The first readable page wins; a page that needs JavaScript only when it has more
/// text than `have` (what the plain request got). `None` when nothing got through.
async fn fetch_without_browser(url: &Url, have: usize) -> Option<Page> {
    let mut best: Option<Page> = None;
    let mut most = have;
    let mut consider = |p: Page, via: String| -> bool {
        if !p.needs_js {
            best = Some(Page { via, ..p });
            return true;
        }
        if p.text.len() > most {
            most = p.text.len();
            best = Some(Page { via, ..p });
        }
        false
    };
    if let Ok(safari) = SAFARI.as_ref()
        && let Ok(p) = fetch_http_with(safari, url).await
        && consider(p, "a plain request posing as Safari (no browser got the page)".into())
    {
        return best;
    }
    for (name, agent) in PREVIEW_AGENTS {
        let Ok(client) = preview_client(agent) else { continue };
        if let Ok(p) = fetch_http_with(&client, url).await
            && consider(p, format!("a plain request posing as {name} (no browser got the page)"))
        {
            return best;
        }
    }
    best
}

/// Fetch one URL over HTTP with `client`.
async fn fetch_http_with(client: &wreq::Client, url: &Url) -> Result<Page, Failure> {
    let Raw {
        status,
        headers,
        url: final_url,
        body,
    } = fetch_raw_with(client, url).await?;
    let ctype = header(&headers, "content-type");
    let mime = ctype.split(';').next().unwrap_or("").trim().to_string();
    let textual = is_textual(&mime) || (mime.is_empty() && !body.contains(&0));
    let text = if textual { decode(&body, &ctype) } else { String::new() };
    if let Some(why) = detect_block(status, &headers, &final_url, &text) {
        return Err(Failure::Blocked(why));
    }
    if status >= 400 {
        let e = status_line(status);
        if matches!(status, 401 | 403) {
            return Err(Failure::Denied(format!(
                "{e} (the site refused the request: it may need a login, or turn away automated visitors)"
            )));
        }
        return Err(Failure::Other(e));
    }
    to_page(final_url, &mime, body, text).await
}

/// "HTTP 404 Not Found".
fn status_line(status: u16) -> String {
    let reason = wreq::StatusCode::from_u16(status).ok().and_then(|s| s.canonical_reason()).unwrap_or("");
    format!("HTTP {status} {reason}").trim_end().to_string()
}

/// A response as it came, after redirects.
pub struct Raw {
    pub status: u16,
    pub headers: HeaderMap,
    pub url: Url,
    pub body: Vec<u8>,
}

pub async fn fetch_raw(url: &Url) -> Result<Raw, Failure> {
    let client = CLIENT
        .as_ref()
        .map_err(|e| Failure::Other(format!("the HTTP client failed to start: {e}")))?;
    fetch_raw_with(client, url).await
}

async fn fetch_raw_with(client: &wreq::Client, url: &Url) -> Result<Raw, Failure> {
    let resp = client
        .get(url.as_str())
        .send()
        .await
        .map_err(|e| Failure::Other(describe(&e)))?;
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let final_url = Url::parse(&resp.uri().to_string()).unwrap_or_else(|_| url.clone());
    let body = read_body(resp).await?;
    Ok(Raw {
        status,
        headers,
        url: final_url,
        body,
    })
}

/// A request error with its causes ("error sending request: connection refused").
fn describe(e: &wreq::Error) -> String {
    if e.is_timeout() {
        return "the request timed out".into();
    }
    let mut parts = vec![e.to_string()];
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        let t = s.to_string();
        if !parts.iter().any(|p| p.contains(&t)) {
            parts.push(t);
        }
        src = s.source();
    }
    parts.join(": ")
}

async fn read_body(resp: wreq::Response) -> Result<Vec<u8>, Failure> {
    let mut out = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| Failure::Other(format!("reading the response failed: {}", describe(&e))))?;
        out.extend_from_slice(&chunk);
        if out.len() > MAX_BODY {
            return Err(Failure::Other(format!(
                "the response is over {} MB; download it with curl in Bash instead",
                MAX_BODY >> 20
            )));
        }
    }
    Ok(out)
}

fn header(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn is_html(mime: &str) -> bool {
    matches!(mime, "text/html" | "application/xhtml+xml")
}

fn is_textual(mime: &str) -> bool {
    mime.starts_with("text/")
        || mime.ends_with("+json")
        || mime.ends_with("+xml")
        || matches!(
            mime,
            "application/json"
                | "application/xml"
                | "application/javascript"
                | "application/x-javascript"
                | "application/ecmascript"
                | "application/toml"
                | "application/yaml"
                | "application/x-yaml"
                | "application/x-sh"
                | "application/sql"
                | "application/graphql"
        )
}

/// Decode a text body: the charset in Content-Type, else a `<meta charset>` near
/// the top, else UTF-8 (a byte-order mark wins over both).
pub fn decode(body: &[u8], content_type: &str) -> String {
    let label = charset_in(content_type).or_else(|| {
        let head = String::from_utf8_lossy(&body[..body.len().min(4096)]).to_ascii_lowercase();
        charset_in(&head)
    });
    let enc = label
        .and_then(|l| encoding_rs::Encoding::for_label(l.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    enc.decode(body).0.into_owned()
}

fn charset_in(s: &str) -> Option<String> {
    let i = s.find("charset=")? + "charset=".len();
    let v: String = s[i..]
        .trim_start_matches(['"', '\''])
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':' | '.'))
        .collect();
    (!v.is_empty()).then_some(v)
}

/// The bot check that answered instead of the site, if any.
pub fn detect_block(status: u16, headers: &HeaderMap, url: &Url, body: &str) -> Option<String> {
    let h = |n: &str| header(headers, n);
    let head: String = body.chars().take(40_000).collect::<String>().to_ascii_lowercase();
    let has = |s: &str| head.contains(s);
    let refused = matches!(status, 401 | 403 | 405 | 429 | 503);
    let host = url.host_str().unwrap_or("");
    let path = url.path();

    if h("cf-mitigated") == "challenge" {
        return Some("Cloudflare answered with a bot check (\"Just a moment…\")".into());
    }
    if (h("server") == "cloudflare" || headers.contains_key("cf-ray"))
        && refused
        && (has("challenge-platform")
            || has("<title>just a moment")
            || has("cf-chl")
            || has("cf-turnstile")
            || has("attention required! | cloudflare")
            || has("cf-error-details"))
    {
        return Some(if has("cf-error-details") || has("attention required") {
            "Cloudflare refused the request (its firewall blocks automated visitors here)".into()
        } else {
            "Cloudflare answered with a bot check (\"Just a moment…\")".into()
        });
    }
    let google = host == "google.com" || host.ends_with(".google.com") || host.contains(".google.");
    if google && path.starts_with("/sorry/") {
        return Some("Google answered with its \"unusual traffic\" CAPTCHA page".into());
    }
    if google && path == "/search" && (has("/httpservice/retry/enablejs") || has("enablejs")) {
        return Some("Google Search needs JavaScript, which WebFetch doesn't run".into());
    }
    if has("captcha-delivery.com") || (refused && headers.contains_key("x-datadome")) {
        return Some("DataDome answered with a bot check (CAPTCHA)".into());
    }
    if has("px-captcha") || has("_pxcaptcha") || (refused && has("perimeterx")) {
        return Some("HUMAN (PerimeterX) answered with a bot check (\"Press & Hold\")".into());
    }
    if matches!(h("x-amzn-waf-action").as_str(), "captcha" | "challenge")
        || (status == 202 && has("awswafintegration"))
    {
        return Some("AWS WAF answered with a bot check".into());
    }
    if has("name=\"js_challenge\"") || has("name=\"jsc_token\"") {
        let who = if host.ends_with("reddit.com") { "Reddit" } else { "The site" };
        return Some(format!("{who} answered with a JavaScript check page"));
    }
    if h("x-vercel-mitigated") == "challenge" {
        return Some("Vercel answered with a bot check".into());
    }
    if has("_incapsula_resource") || has("incapsula incident") {
        return Some("Imperva (Incapsula) blocked the request".into());
    }
    if refused && (h("server").contains("akamaighost") || has("errors.edgesuite.net")) {
        return Some("Akamai refused the request (\"Access Denied\")".into());
    }
    // Anubis (proof of work; kernel.org, sourceware, ffmpeg) answers 200 with its
    // page; Akamai's CAPTCHA too. Markers as sharp-search found them.
    if has("id=\"anubis_version\"") {
        return Some("Anubis answered with a proof-of-work check".into());
    }
    if has("id=\"sec-if-cpt-container\"") {
        return Some("Akamai answered with a bot check (CAPTCHA)".into());
    }
    if host.ends_with("duckduckgo.com") && (has("anomaly-modal") || has("bots use duckduckgo")) {
        return Some("DuckDuckGo answered with a CAPTCHA".into());
    }
    if refused && h("server") == "ddos-guard" {
        return Some("DDoS-Guard answered with a bot check".into());
    }
    if refused && (headers.contains_key("x-sucuri-block") || has("sucuri website firewall")) {
        return Some("The Sucuri firewall blocked the request".into());
    }
    if status == 429 {
        return Some("the site is rate limiting requests (HTTP 429); wait before trying it again".into());
    }
    None
}

async fn to_page(url: Url, mime: &str, body: Vec<u8>, text: String) -> Result<Page, Failure> {
    let name = url
        .path_segments()
        .and_then(|mut s| s.next_back())
        .filter(|s| !s.is_empty())
        .unwrap_or(url.host_str().unwrap_or(""))
        .to_string();
    let page = |title: String, text: String| Page {
        url: url.to_string(),
        title,
        text,
        needs_js: false,
        image: None,
        via: String::new(),
        note: None,
    };
    let looks_html = mime.is_empty() && text.trim_start().starts_with('<');
    if is_html(mime) || looks_html {
        let base = url.to_string();
        let (title, md, needs_js) = tokio::task::spawn_blocking(move || {
            let (title, md) = html_to_markdown(&text, &base);
            let js = needs_js(&text, &md);
            (title, md, js)
        })
        .await
        .map_err(|e| Failure::Other(format!("reading the page failed: {e}")))?;
        return Ok(Page {
            needs_js,
            ..page(title, md)
        });
    }
    if mime == "application/pdf" || body.starts_with(b"%PDF-") {
        return Ok(page(name, pdf_text(&body).await?));
    }
    if let Some(kind) = mime.strip_prefix("image/")
        && matches!(kind, "png" | "jpeg" | "webp" | "gif" | "bmp")
    {
        use base64::Engine;
        let data = base64::engine::general_purpose::STANDARD.encode(&body);
        let note = format!("[{mime} image, {} KB, attached for you to look at]", body.len() / 1024);
        return Ok(Page {
            image: Some(format!("data:{mime};base64,{data}")),
            ..page(name, note)
        });
    }
    if is_textual(mime) || (mime.is_empty() && !body.contains(&0)) {
        // JSON on one long line is hard to read: pretty-print it.
        let pretty = (mime.contains("json") && text.lines().count() < 5)
            .then(|| serde_json::from_str::<Value>(&text).ok())
            .flatten()
            .and_then(|v| serde_json::to_string_pretty(&v).ok());
        return Ok(page(name, pretty.unwrap_or(text)));
    }
    Err(Failure::Other(format!(
        "it is {} ({} KB), not a page or text; download it with curl in Bash if you need the file",
        if mime.is_empty() { "binary data" } else { mime },
        body.len() / 1024
    )))
}

/// Title and Markdown of an HTML page: the main content when Readability finds
/// it, else the whole page without scripts, navigation and footers.
pub fn html_to_markdown(html: &str, url: &str) -> (String, String) {
    let cfg = Config {
        text_mode: TextMode::Markdown,
        ..Default::default()
    };
    let article = Readability::with_document(parse_html(html), Some(url), Some(cfg))
        .and_then(|mut r| r.parse())
        .ok();
    let doc = parse_html(html);
    let title = article
        .as_ref()
        .map(|a| a.title.trim().to_string())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| collapse_ws(&doc.select("title").text()));
    let article_md = article.map(|a| a.text_content.to_string()).unwrap_or_default();
    let page = Url::parse(url).ok();
    if let Some(page) = page.as_ref().filter(|u| is_google_search(u))
        && let Some(results) = google_results(html, page, &article_md)
    {
        return (title, tidy(&results, Some(page)));
    }
    let md = if visible_len(&article_md) >= MIN_ARTICLE_CHARS {
        article_md
    } else {
        whole_page_markdown(&doc)
    };
    (title, tidy(&md, Url::parse(url).ok().as_ref()))
}

/// A page's HTML, without what only adds noise: MediaWiki's "[edit]" links beside
/// each heading. Readability drops a block under 25 characters with a link in it,
/// so Wikipedia's shorter headings ("Description [edit]") went with them, 9 of the
/// Grey heron article's 12.
fn parse_html(html: &str) -> Document {
    let doc = Document::from(html);
    doc.select(".mw-editsection").remove();
    doc
}

/// A Google results page as a list: each result's title, link and snippet,
/// then the AI Overview if the page has one (all Readability would keep).
/// `None` if no results are found (Google changed its page, or a bot check).
fn google_results(html: &str, page: &Url, overview: &str) -> Option<String> {
    use dom_smoothie::dom_query::Selection;
    let doc = Document::from(html);
    doc.select("script, style, noscript, svg").remove();
    let mut results: Vec<(String, String, String)> = Vec::new();
    for h3 in doc.select("#center_col h3, #search h3, #rso h3").nodes() {
        // A result's heading sits in its link.
        let Some(a) = h3.ancestors(Some(6)).into_iter().find(|n| n.has_name("a")) else {
            continue;
        };
        let Some(link) = a.attr("href").and_then(|h| result_link(&h, page)) else {
            continue;
        };
        if results.iter().any(|r| r.1 == link) {
            continue;
        }
        let title = collapse_ws(&h3.text());
        // The snippet: in the result's block, the part Google marks as such, else
        // the block's text without the title.
        let up = a.ancestors(Some(14));
        let block = up
            .iter()
            .find(|n| n.has_attr("data-rpos") || n.has_attr("data-hveid") && Selection::from(**n).select("[data-sncf]").exists())
            .or_else(|| up.iter().find(|n| n.has_attr("data-hveid")))
            .copied();
        let snippet = block
            .map(|b| {
                let marked = Selection::from(b).select("[data-sncf=\"1\"]");
                // Links in a snippet are Google's own ("Read more").
                marked.select("a").remove();
                if marked.exists() {
                    collapse_ws(&marked.text())
                } else {
                    collapse_ws(&b.text()).replacen(&title, "", 1).trim().to_string()
                }
            })
            .unwrap_or_default();
        let snippet = match snippet.char_indices().nth(400) {
            Some((i, _)) => format!("{}…", &snippet[..i]),
            None => snippet,
        };
        results.push((title, link, snippet));
    }
    if results.is_empty() {
        return None;
    }
    let mut md = String::from("## Search results\n");
    for (i, (title, link, snippet)) in results.iter().enumerate() {
        md.push_str(&format!("\n{}. [{title}]({link})", i + 1));
        if !snippet.is_empty() {
            md.push_str(&format!("\n   {snippet}"));
        }
    }
    if let Some(overview) = ai_overview(&doc, overview, page) {
        md.push_str(&format!("\n\n## Google's AI Overview\n\n{overview}"));
    }
    Some(md)
}

/// Characters of Google's AI Overview shown to the model.
const OVERVIEW_CHARS: usize = 5000;

/// Google's AI Overview, if the page has one. The answer has its own column
/// (`main-col`), read whole: Google hides its second half from screen readers
/// until "Show more" (`aria-hidden`), and Readability drops hidden parts, so the
/// model got only the top. Its images (thumbnails, some inlined as `data:` URIs of
/// tens of KB), buttons and "[Highlight start]" labels go. Without that column,
/// what Readability kept (`article`), without Google's headings for screen readers.
/// Tidied before it is cut: cut first, a `data:` image lost its end and stayed
/// whole, filling the overview with base64.
fn ai_overview(doc: &Document, article: &str, page: &Url) -> Option<String> {
    let col = doc.select(r#"[data-container-id="main-col"]"#);
    let md = if col.exists() {
        col.select("[data-skip-highlighting]").remove();
        const SKIP: &[&str] = &["img", "button", "svg", "script", "style", "noscript", "template"];
        col.nodes().iter().map(|n| n.md(Some(SKIP)).to_string()).collect::<Vec<_>>().join("\n\n")
    } else if article.contains("AI Overview") {
        const LABELS: &[&str] = &["## AI Mode conversation", "You said:", "**AI Overview**", "### AI Mode reply for"];
        article
            .lines()
            .filter(|l| !LABELS.iter().any(|p| l.trim_start().starts_with(p)))
            .collect::<Vec<_>>()
            .join("\n")
            .replace(r"\[Highlight start\]", "")
            .replace(r"\[Highlight end\]", "")
    } else {
        return None;
    };
    let md = tidy(&md, Some(page));
    if visible_len(&md) == 0 {
        return None;
    }
    if md.chars().count() <= OVERVIEW_CHARS {
        return Some(md);
    }
    // Cut at the end of a line, so no link is cut in two.
    let end = md.char_indices().nth(OVERVIEW_CHARS).map_or(md.len(), |(i, _)| i);
    let cut = md[..end].rfind('\n').filter(|&i| i > end / 2).unwrap_or(end);
    Some(format!("{}\n[…]", md[..cut].trim_end()))
}

/// Where a result links to: Google's own pages (more searches, images, maps)
/// don't count; `/url?q=` redirects are unwrapped.
fn result_link(href: &str, page: &Url) -> Option<String> {
    let url = page.join(href).ok()?;
    let host = url.host_str().unwrap_or("");
    if host.contains("google.") {
        if url.path() == "/url" {
            let target = url.query_pairs().find(|(k, _)| k == "q" || k == "url")?.1.into_owned();
            return result_link(&target, page);
        }
        return None;
    }
    matches!(url.scheme(), "http" | "https").then(|| url.to_string())
}

fn whole_page_markdown(doc: &Document) -> String {
    const SKIP: &[&str] = &[
        "script", "style", "noscript", "template", "svg", "canvas", "iframe", "head", "meta",
        "link", "nav", "footer", "button",
    ];
    match doc.select("body").nodes().first() {
        Some(body) => body.md(Some(SKIP)).to_string(),
        None => doc.md(Some(SKIP)).to_string(),
    }
}

/// Characters other than whitespace and Markdown punctuation.
fn visible_len(md: &str) -> usize {
    md.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '#' | '*' | '_' | '|' | '-' | '>' | '`'))
        .count()
}

/// Markdown without its links, text and address alike.
fn without_links(md: &str) -> std::borrow::Cow<'_, str> {
    static LINK: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"!?\[[^\]\n]*\]\([^)\s]*\)").unwrap());
    LINK.replace_all(md, "")
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Is this page one that is rendered by JavaScript: almost no text outside its
/// links, and the marks of a script-built page (a big document, an empty mount
/// point, a "please enable JavaScript" note)? Small plain pages are just small.
/// Links don't count: script-built pages often come with their menus already
/// there (Flathub's app pages gave 30 characters besides them; the user's Chrome,
/// the app's description).
pub fn needs_js(html: &str, md: &str) -> bool {
    if visible_len(&without_links(md)) >= 200 {
        return false;
    }
    let lower = html.to_ascii_lowercase();
    const MARKS: &[&str] = &[
        "id=\"root\"",
        "id=\"app\"",
        "id=\"__next\"",
        "id=\"__nuxt\"",
        "id=\"svelte\"",
        "ng-version",
        "data-reactroot",
        "enable javascript",
        "requires javascript",
        "javascript is disabled",
        "javascript to run this app",
        "turn on javascript",
    ];
    lower.contains("<script") && (lower.len() > 20_000 || MARKS.iter().any(|m| lower.contains(m)))
}

/// Clean up extracted Markdown (see `rewrite_links`), then drop trailing spaces
/// and runs of blank lines.
fn tidy(md: &str, base: Option<&Url>) -> String {
    squeeze(&rewrite_links(md, base))
}

/// No trailing spaces, at most one blank line in a row.
fn squeeze(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = 0;
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim().to_string()
}

/// Rewrite Markdown links and images to spend less of the model's context: an
/// image becomes its alt text, a link to a place on the same page becomes plain
/// text (none for a heading's permalink mark), link titles and tracking parameters go, empty links go, and links within
/// the page's own site become paths (`/docs/x`). Link URLs can hold parentheses
/// (`/wiki/Rust_(language)`), so they are parsed, not matched with a regex.
fn rewrite_links(md: &str, base: Option<&Url>) -> String {
    let mut out = String::with_capacity(md.len());
    let mut i = 0;
    while i < md.len() {
        let rest = &md[i..];
        // Code is left alone: fenced blocks and inline spans.
        if let Some(n) = code_len(rest, i == 0 || md[..i].ends_with('\n')) {
            out.push_str(&rest[..n]);
            i += n;
            continue;
        }
        let image = rest.starts_with("![");
        if image || rest.starts_with('[') {
            let open = if image { i + 1 } else { i };
            if let Some((close, dest, after)) = parse_link(md, open) {
                let text = &md[open + 1..close];
                if image {
                    let alt = collapse_ws(text);
                    if alt.chars().count() >= 3 {
                        out.push_str(&format!("(image: {alt})"));
                    }
                } else {
                    let inner = rewrite_links(text, base);
                    match link_target(dest, base) {
                        // A heading's permalink (Sphinx's "¶", MkDocs' "#"): nothing to read.
                        None if matches!(inner.trim(), "¶" | "§" | "#" | "🔗") => {}
                        None => out.push_str(&inner),
                        Some(_) if inner.trim().is_empty() => {}
                        Some(t) => out.push_str(&format!("[{inner}]({t})")),
                    }
                }
                i = after;
                continue;
            }
        }
        let ch = rest.chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Length of the code at the start of `rest`: a fenced block (at a line start)
/// through its closing fence, or an inline span through its closing backticks.
fn code_len(rest: &str, line_start: bool) -> Option<usize> {
    let trimmed = rest.trim_start_matches(' ');
    let indent = rest.len() - trimmed.len();
    if line_start && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
        let fence = &trimmed[..3];
        let body = trimmed.find('\n').map_or(trimmed.len(), |n| n + 1);
        let end = match trimmed[body..].find(&format!("\n{fence}")) {
            Some(c) => {
                let close = body + c + 1;
                trimmed[close..].find('\n').map_or(trimmed.len(), |n| close + n)
            }
            None => trimmed.len(),
        };
        return Some(indent + end);
    }
    if rest.starts_with('`') {
        let ticks = rest.bytes().take_while(|&c| c == b'`').count();
        let end = rest[ticks..].find(&rest[..ticks])?;
        return Some(ticks + end + ticks);
    }
    None
}

/// For the `[` at `open`: the index of its `]`, the link destination, and the
/// index after the closing `)`. `None` if this isn't a link.
fn parse_link(md: &str, open: usize) -> Option<(usize, &str, usize)> {
    let b = md.as_bytes();
    let mut depth = 0usize;
    let mut j = open;
    let close = loop {
        match *b.get(j)? {
            b'\\' => {
                j += 2;
                continue;
            }
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    break j;
                }
            }
            // Links don't span paragraphs.
            b'\n' if b.get(j + 1) == Some(&b'\n') => return None,
            _ => {}
        }
        j += 1;
    };
    if b.get(close + 1) != Some(&b'(') {
        return None;
    }
    let start = close + 2;
    let mut k = start;
    let mut parens = 0usize;
    while let Some(&c) = b.get(k) {
        match c {
            b'(' => parens += 1,
            b')' if parens == 0 => break,
            b')' => parens -= 1,
            b' ' | b'\n' | b'\t' => break,
            _ => {}
        }
        k += 1;
    }
    let dest = &md[start..k];
    let mut m = k;
    while b.get(m) == Some(&b' ') {
        m += 1;
    }
    if b.get(m) == Some(&b'"') {
        m += 1;
        while *b.get(m)? != b'"' {
            if b[m] == b'\n' {
                return None;
            }
            m += 1;
        }
        m += 1;
        while b.get(m) == Some(&b' ') {
            m += 1;
        }
    }
    (b.get(m) == Some(&b')')).then_some((close, dest, m + 1))
}

/// Where a link points, as shown to the model; `None` for links that lead
/// nowhere useful (a place on the same page, `javascript:`).
fn link_target(dest: &str, base: Option<&Url>) -> Option<String> {
    let dest = dest.trim_matches(['<', '>']).replace("&amp;", "&");
    if dest.is_empty() || dest.starts_with('#') || dest.starts_with("javascript:") {
        return None;
    }
    let Some(base) = base else {
        return Some(dest);
    };
    let Ok(mut url) = base.join(&dest) else {
        return Some(dest);
    };
    if url.query_pairs().any(|(k, _)| k.starts_with("utm_")) {
        let kept: Vec<(String, String)> = url
            .query_pairs()
            .filter(|(k, _)| !k.starts_with("utm_"))
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        if kept.is_empty() {
            url.set_query(None);
        } else {
            url.query_pairs_mut().clear().extend_pairs(kept);
        }
    }
    if url.scheme() != base.scheme() || url.host_str() != base.host_str() || url.port() != base.port() {
        return Some(url.to_string());
    }
    if url.fragment().is_some() && url.path() == base.path() && url.query() == base.query() {
        return None;
    }
    let mut path = url.path().to_string();
    if let Some(q) = url.query() {
        path.push('?');
        path.push_str(q);
    }
    if let Some(f) = url.fragment() {
        path.push('#');
        path.push_str(f);
    }
    Some(path)
}

async fn pdf_text(body: &[u8]) -> Result<String, Failure> {
    let path = std::env::temp_dir().join(format!("llama_code-{}.pdf", uuid::Uuid::new_v4()));
    std::fs::write(&path, body).map_err(|e| Failure::Other(format!("saving the PDF failed: {e}")))?;
    let out = tokio::process::Command::new("pdftotext")
        .args(["-enc", "UTF-8"])
        .arg(&path)
        .arg("-")
        .output()
        .await;
    let _ = std::fs::remove_file(&path);
    match out {
        Ok(o) if o.status.success() => Ok(squeeze(&String::from_utf8_lossy(&o.stdout))),
        Ok(o) => Err(Failure::Other(format!(
            "pdftotext couldn't read this PDF: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ))),
        Err(_) => Err(Failure::Other(
            "it is a PDF, and reading PDFs needs pdftotext (the poppler-utils package)".into(),
        )),
    }
}

/// Run WebFetch.
pub async fn run(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let list = urls(args);
    if list.is_empty() {
        return ToolOutput::err("Missing `urls`: give one or more http(s) URLs.");
    }
    if list.len() > MAX_URLS {
        return ToolOutput::err(format!("At most {MAX_URLS} URLs per call ({} given).", list.len()));
    }
    let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let browser = args.get("browser").and_then(Value::as_bool).unwrap_or(false);
    let budget = (PAGE_BUDGET / list.len()).max(2_000);
    let jobs = list.iter().map(|u| async move {
        match parse_url(u) {
            Ok(url) => fetch(url, browser).await,
            Err(e) => Err(Failure::Other(e)),
        }
    });
    let results = tokio::select! {
        r = futures::future::join_all(jobs) => r,
        _ = ctx.cancel.cancelled() => return ToolOutput::err("Interrupted."),
    };
    let mut parts = Vec::new();
    let mut images = Vec::new();
    let mut fetched = 0;
    for (u, r) in list.iter().zip(results) {
        match r {
            Ok(page) => {
                fetched += 1;
                let long = offset.saturating_add(budget) < page.text.chars().count();
                let saved = if long { save_full(&page) } else { None };
                parts.push(render(&page, offset, budget, saved.as_deref()));
                images.extend(page.image.clone());
            }
            Err(f) => parts.push(render_failure(u, &f)),
        }
    }
    let text = parts.join("\n\n=====\n\n");
    let mut out = if fetched == 0 {
        ToolOutput::err(text)
    } else {
        ToolOutput::ok(text)
    };
    out.images = images;
    out
}

/// One page as the model sees it: where it came from, then (part of) its text.
/// `saved`: where the full text of a long page was saved.
pub fn render(page: &Page, offset: usize, budget: usize, saved: Option<&Path>) -> String {
    let total = page.text.chars().count();
    let start = offset.min(total);
    let slice: String = page.text.chars().skip(start).take(budget).collect();
    let end = start + slice.chars().count();
    let mut s = format!("URL: {}\n", page.url);
    if !page.title.is_empty() {
        s.push_str(&format!("Title: {}\n", page.title));
    }
    if !page.via.is_empty() {
        s.push_str(&format!("Loaded in: {}\n", page.via));
    }
    s.push('\n');
    if start > 0 {
        s.push_str(&format!("[… continuing from character {start}]\n\n"));
    }
    if slice.trim().is_empty() && start == 0 {
        s.push_str("(the page has no readable text)");
    } else {
        s.push_str(&slice);
    }
    if end < total {
        let saved = saved
            .map(|p| format!("; or Read/Grep the full text in {}", p.display()))
            .unwrap_or_default();
        let sections = outline(&page.text, end);
        let or_section = if sections.is_some() { ", or with a section's offset from the list below" } else { "" };
        s.push_str(&format!(
            "\n\n[Showing characters {start}-{end} of {total}. For more, call WebFetch again with offset={end}{or_section}{saved}.]"
        ));
        if let Some(sections) = sections {
            s.push_str(&format!("\n[Sections further on:\n{sections}]"));
        }
    } else if start >= total && total > 0 {
        s.push_str(&format!("\n\n[offset {offset} is past the end of the page ({total} characters).]"));
    }
    if let Some(note) = &page.note {
        s.push_str(&format!("\n\n[{note}]"));
    }
    s
}

/// Headings in the shown page.
const OUTLINE: usize = 30;

/// The headings after character `from`, one a line with the offset that starts
/// there: a page cut short says what is further on, so the model can go to the
/// part it needs (in the user's sessions 11 of 56 pages were cut, and none was
/// read further). Deeper levels are left out first when there are too many.
fn outline(text: &str, from: usize) -> Option<String> {
    let mut heads: Vec<(usize, usize, String)> = Vec::new();
    let (mut pos, mut code) = (0, false);
    for line in text.split_inclusive('\n') {
        let t = line.trim_end();
        if t.trim_start().starts_with("```") || t.trim_start().starts_with("~~~") {
            code = !code;
        } else if !code && pos >= from {
            let level = t.bytes().take_while(|&b| b == b'#').count();
            if (1..=6).contains(&level) && t[level..].starts_with(' ') {
                let title = collapse_ws(&LINK_TEXT.replace_all(&t[level..], "$1"));
                let title = match title.char_indices().nth(80) {
                    Some((i, _)) => format!("{}…", &title[..i]),
                    None => title,
                };
                if !title.is_empty() {
                    heads.push((pos, level, title));
                }
            }
        }
        pos += line.chars().count();
    }
    let top = heads.iter().map(|h| h.1).min()?;
    let mut deepest = 6;
    while deepest > top && heads.iter().filter(|h| h.1 <= deepest).count() > OUTLINE {
        deepest -= 1;
    }
    let kept: Vec<_> = heads.iter().filter(|h| h.1 <= deepest).collect();
    let mut lines: Vec<String> = kept
        .iter()
        .take(OUTLINE)
        .map(|(at, level, title)| format!("offset={at}  {} {title}", "#".repeat(*level)))
        .collect();
    if kept.len() > OUTLINE {
        lines.push(format!("… and {} more", kept.len() - OUTLINE));
    }
    Some(lines.join("\n"))
}

/// A Markdown link, its text captured.
static LINK_TEXT: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"\[([^\]\n]*)\]\([^)\s]*\)").unwrap());

pub fn render_failure(url: &str, f: &Failure) -> String {
    match f {
        Failure::Blocked(why) => format!(
            "URL: {url}\nBlocked: {why}. Find the information somewhere else (another site, the project's repository, an API) instead of retrying."
        ),
        Failure::Denied(e) | Failure::Other(e) => format!("URL: {url}\nError: {e}"),
    }
}

/// Save the full text of a long page where Read and Grep can get at it. Old
/// saved pages are removed.
fn save_full(page: &Page) -> Option<PathBuf> {
    use sha2::Digest;
    let dir = crate::config::data_dir().join("web");
    std::fs::create_dir_all(&dir).ok()?;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.flatten() {
            let old = e
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| SystemTime::now().duration_since(t).ok())
                .is_some_and(|age| age > SAVED_TTL);
            if old {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    let hash = format!("{:x}", sha2::Sha256::digest(page.url.as_bytes()));
    let host: String = host_of(&page.url)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '_' })
        .collect();
    let path = dir.join(format!("{host}-{}.md", &hash[..12]));
    let content = format!("URL: {}\nTitle: {}\n\n{}\n", page.url, page.title, page.text);
    std::fs::write(&path, content).ok()?;
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wreq::header::HeaderValue;

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(*k, HeaderValue::from_static(v));
        }
        h
    }

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    #[test]
    fn urls_from_arguments() {
        assert_eq!(urls(&json!({"urls": ["a.com", " b.com ", "a.com"]})), ["a.com", "b.com"]);
        assert_eq!(urls(&json!({"urls": "[\"a.com\",\"b.com\"]"})), ["a.com", "b.com"]);
        assert_eq!(urls(&json!({"urls": "a.com, b.com"})), ["a.com", "b.com"]);
        assert_eq!(urls(&json!({"url": "a.com"})), ["a.com"]);
        assert!(urls(&json!({})).is_empty());
    }

    #[test]
    fn url_parsing() {
        assert_eq!(parse_url("example.com/x").unwrap().as_str(), "https://example.com/x");
        assert_eq!(parse_url("<http://a.b/c#frag>").unwrap().as_str(), "http://a.b/c");
        assert!(parse_url("file:///etc/passwd").is_err());
        assert!(parse_url("ftp://x.org/a").is_err());
        assert_eq!(
            parse_url("https://github.com/o/r/blob/main/src/lib.rs").unwrap().as_str(),
            "https://raw.githubusercontent.com/o/r/main/src/lib.rs"
        );
        // Other GitHub pages are left alone.
        assert_eq!(
            parse_url("https://github.com/o/r/issues/3").unwrap().as_str(),
            "https://github.com/o/r/issues/3"
        );
        assert_eq!(host_of("https://www.Example.com/a"), "example.com");
    }

    #[test]
    fn cloudflare_challenges_are_detected() {
        let page = "<html><head><title>Just a moment...</title></head><body><script src=\"/cdn-cgi/challenge-platform/h/b/orchestrate/chl_page/v1\"></script></body></html>";
        let why = detect_block(403, &headers(&[("server", "cloudflare")]), &url("https://x.com/"), page).unwrap();
        assert!(why.contains("Cloudflare"), "{why}");
        // The header alone is enough.
        assert!(detect_block(403, &headers(&[("cf-mitigated", "challenge")]), &url("https://x.com/"), "").is_some());
        // Firewall block page.
        let blocked = "<title>Attention Required! | Cloudflare</title><div id=\"cf-error-details\">";
        assert!(
            detect_block(403, &headers(&[("server", "cloudflare")]), &url("https://x.com/"), blocked)
                .unwrap()
                .contains("refused")
        );
        // A normal page served through Cloudflare is not a block.
        assert_eq!(
            detect_block(200, &headers(&[("server", "cloudflare"), ("cf-ray", "1")]), &url("https://x.com/"), "<p>Just a moment, I said</p>"),
            None
        );
    }

    #[test]
    fn other_bot_checks_are_detected() {
        let none = headers(&[]);
        assert!(detect_block(302, &none, &url("https://www.google.com/sorry/index?q=1"), "").unwrap().contains("Google"));
        assert!(detect_block(200, &none, &url("https://www.google.com/search?q=x"), "<a href=\"/httpservice/retry/enablejs?sei=1\">").unwrap().contains("JavaScript"));
        assert!(detect_block(403, &none, &url("https://s.com/"), "<script src=\"https://ct.captcha-delivery.com/c.js\">").unwrap().contains("DataDome"));
        assert!(detect_block(403, &none, &url("https://s.com/"), "<div id=\"px-captcha\">").unwrap().contains("PerimeterX"));
        assert!(detect_block(202, &headers(&[("x-amzn-waf-action", "challenge")]), &url("https://s.com/"), "").unwrap().contains("AWS"));
        assert!(detect_block(403, &headers(&[("server", "AkamaiGHost")]), &url("https://s.com/"), "Access Denied").unwrap().contains("Akamai"));
        assert!(detect_block(429, &none, &url("https://s.com/"), "slow down").unwrap().contains("429"));
        let reddit = r#"<form hidden method="GET" action="/r/rust/"><input type="hidden" name="js_challenge" value="1"/><input type="hidden" name="jsc_token" value="ab"/></form>"#;
        assert!(detect_block(200, &none, &url("https://www.reddit.com/r/rust/"), reddit).unwrap().starts_with("Reddit answered with a JavaScript check"));
        // Anubis and Akamai's CAPTCHA answer 200.
        let anubis = r#"<title>LF git repositories</title><script id="anubis_version" type="application/json">"v1.21"</script>"#;
        assert!(detect_block(200, &none, &url("https://lore.kernel.org/lkml/"), anubis).unwrap().contains("Anubis"));
        assert!(detect_block(200, &none, &url("https://s.com/"), r#"<div id="sec-if-cpt-container">"#).unwrap().contains("Akamai"));
        let ddg = r#"<div class="anomaly-modal__title">Unfortunately, bots use DuckDuckGo too.</div>"#;
        assert!(detect_block(200, &none, &url("https://html.duckduckgo.com/html/?q=x"), ddg).unwrap().contains("DuckDuckGo"));
        assert_eq!(detect_block(404, &none, &url("https://s.com/"), "not found"), None);
        assert_eq!(detect_block(200, &none, &url("https://s.com/"), "<p>hello</p>"), None);
    }

    #[test]
    fn decoding_follows_the_declared_charset() {
        // "café" in Latin-1.
        let latin1 = b"caf\xe9";
        assert_eq!(decode(latin1, "text/plain; charset=ISO-8859-1"), "café");
        let html = b"<html><head><meta charset=\"windows-1252\"></head><body>caf\xe9</body></html>";
        assert!(decode(html, "text/html").contains("café"));
        assert_eq!(decode("café".as_bytes(), "text/html"), "café");
    }

    const ARTICLE: &str = r#"<html><head><title>Rust tips | Blog</title></head><body>
        <nav><a href="/">Home</a> <a href="/about">About</a></nav>
        <article><h1>Rust tips</h1>
        <p>The borrow checker makes sure references never outlive the data they point to. This paragraph is long enough to count as content for the readability scoring that picks the main part of the page.</p>
        <p>Use <code>cargo clippy</code> to catch common mistakes early, and read the <a href="/guide">guide</a> for more. The pelican code word is SALMON-42, which the test looks for.</p>
        <p>A third paragraph with more words so that the article is clearly the main content of this page, far more than the navigation or the footer could ever be.</p>
        </article>
        <footer>Copyright 2026, all rights reserved</footer>
        <script>window.track()</script></body></html>"#;

    #[test]
    fn articles_become_markdown() {
        let (title, md) = html_to_markdown(ARTICLE, "https://blog.example/posts/rust");
        assert!(title.starts_with("Rust tips"), "{title}");
        assert!(md.contains("SALMON-42"), "{md}");
        assert!(md.contains("`cargo clippy`"), "{md}");
        // Links within the site are shown as paths.
        assert!(md.contains("[guide](/guide)"), "{md}");
        assert!(!md.contains("Copyright"), "{md}");
        assert!(!md.contains("window.track"), "{md}");
        assert!(!needs_js(ARTICLE, &md));
    }

    #[test]
    fn wikipedia_keeps_its_short_headings() {
        let para = "<p>Grey herons wade in shallow water and stand still for long spells, waiting for fish, frogs and small mammals to come within reach of the beak.</p>".repeat(3);
        let section = |id: &str, title: &str, level: u8| {
            format!(
                r#"<div class="mw-heading mw-heading{level}"><h{level} id="{id}">{title}</h{level}><span class="mw-editsection"><span class="mw-editsection-bracket">[</span><a href="/w/index.php?title=Grey_heron&amp;action=edit&amp;section=1" title="Edit section: {title}"><span>edit</span></a><span class="mw-editsection-bracket">]</span></span></div>{para}"#
            )
        };
        let html = format!(
            r#"<html><head><title>Grey heron - Wikipedia</title></head><body><main><div id="mw-content-text"><div class="mw-parser-output">{para}{}{}{}{}</div></div></main></body></html>"#,
            section("Taxonomy", "Taxonomy", 2),
            section("Behaviour", "Behaviour", 2),
            section("City_life", "City life", 3),
            section("Predators_and_parasites", "Predators and parasites", 2),
        );
        let (_, md) = html_to_markdown(&html, "https://en.wikipedia.org/wiki/Grey_heron");
        for head in ["## Taxonomy\n", "## Behaviour\n", "### City life\n", "## Predators and parasites\n"] {
            assert!(md.contains(head), "{head:?} in {md}");
        }
        assert!(!md.contains("edit"), "{md}");
    }

    #[test]
    fn non_articles_fall_back_to_the_whole_page() {
        let html = r#"<html><head><title>Links</title><style>p{}</style></head><body>
            <nav>menu</nav><ul><li><a href="/a">First link</a></li><li><a href="b">Second</a></li></ul>
            <script>evil()</script></body></html>"#;
        let (title, md) = html_to_markdown(html, "https://x.org/dir/");
        assert_eq!(title, "Links");
        assert!(md.contains("[First link](/a)"), "{md}");
        assert!(md.contains("[Second](/dir/b)"), "{md}");
        assert!(!md.contains("evil") && !md.contains("menu") && !md.contains("p{}"), "{md}");
    }

    #[test]
    fn script_rendered_pages_are_flagged() {
        let html = r#"<html><head><title>App</title></head><body><div id="root"></div><script src="/app.js"></script></body></html>"#;
        let (_, md) = html_to_markdown(html, "https://app.example/");
        assert!(needs_js(html, &md));
        // A small plain page with a script (example.com) is just small.
        let small = r#"<html><head><title>Example Domain</title><script>analytics()</script></head><body><h1>Example Domain</h1><p>This domain is for use in documentation examples.</p></body></html>"#;
        let (_, md) = html_to_markdown(small, "https://example.com/");
        assert!(!needs_js(small, &md), "{md}");
        // Menus already there, the content to come from a script (Flathub): links
        // don't count as text.
        let menus = "<li><a href=\"/apps/collection/trending\">Trending applications this week</a></li>".repeat(12);
        let app = format!(
            r#"<html><head><title>Install Wine on Linux</title></head><body><div><h3>Apps</h3><ul>{menus}</ul></div><div id="__next"></div><script src="/_next/main.js"></script></body></html>"#
        );
        let (_, md) = html_to_markdown(&app, "https://flathub.org/apps/org.winehq.Wine");
        assert!(visible_len(&md) >= 200 && needs_js(&app, &md), "{md}");
    }

    #[test]
    fn tidy_cleans_markdown() {
        let md = "a  \n\n\n\nb ![x](data:image/png;base64,AAAA) [](https://x) c\n";
        assert_eq!(tidy(md, None), "a\n\nb   c");
    }

    #[test]
    fn links_are_shortened() {
        let base = url("https://en.wikipedia.org/wiki/Rust_(programming_language)");
        let t = |md: &str| tidy(md, Some(&base));
        // Parentheses inside URLs, link titles, same-site links as paths.
        assert_eq!(
            t(r#"see [CLU](https://en.wikipedia.org/wiki/CLU_(programming_language) "CLU (programming language)") now"#),
            "see [CLU](/wiki/CLU_(programming_language)) now"
        );
        // Other sites keep the full URL, without tracking parameters.
        assert_eq!(
            t("[x](https://other.org/a?utm_source=w&id=2&utm_medium=m)"),
            "[x](https://other.org/a?id=2)"
        );
        assert_eq!(t("[x](https://other.org/a?utm_source=w)"), "[x](https://other.org/a)");
        // Citation anchors and javascript: links become text.
        assert_eq!(t(r"text[\[1\]](#cite_note-1) more"), r"text\[1\] more");
        // A heading's permalink mark goes.
        assert_eq!(t("## Flags[¶](#flags \"Link to this heading\")\n### Use [#](#use)"), "## Flags\n### Use");
        assert_eq!(t("[go](javascript:void(0))"), "go");
        // Images become their alt text; linked images keep the link.
        assert_eq!(
            t("[![Rust logo](https://up.wiki/logo.png)](https://en.wikipedia.org/wiki/File:Logo.svg)"),
            "[(image: Rust logo)](/wiki/File:Logo.svg)"
        );
        assert_eq!(t("a ![](https://x/i.png) b"), "a  b");
        // Relative links resolve against the page.
        assert_eq!(tidy("[b](b) [c](../c)", Some(&url("https://x.org/dir/page"))), "[b](/dir/b) [c](/c)");
        // Not links: left as they are.
        assert_eq!(t("[not a link] (x) and [a]"), "[not a link] (x) and [a]");
        // Code is left alone.
        assert_eq!(t("use `array[0](1)` here"), "use `array[0](1)` here");
        let block = "```rust\nlet f = fns[0](1); // [x](#y)\n```\n[a](#b)";
        assert_eq!(t(block), "```rust\nlet f = fns[0](1); // [x](#y)\n```\na");
    }

    #[test]
    fn long_pages_are_shown_in_parts() {
        let page = Page {
            url: "https://e.com/long".into(),
            title: "Long".into(),
            text: "x".repeat(50),
            needs_js: false,
            image: None,
            via: String::new(),
            note: None,
        };
        let first = render(&page, 0, 20, Some(Path::new("/tmp/long.md")));
        assert!(first.starts_with("URL: https://e.com/long\nTitle: Long\n"));
        assert!(first.contains("characters 0-20 of 50") && first.contains("offset=20"), "{first}");
        assert!(first.contains("full text in /tmp/long.md"), "{first}");
        let last = render(&page, 40, 20, None);
        assert!(last.contains("continuing from character 40") && !last.contains("offset="), "{last}");
        assert!(render(&page, 99, 20, None).contains("past the end"));
    }

    #[test]
    fn cut_pages_say_what_is_further_on() {
        let text = format!(
            "# Herons\n\nIntro é.\n\n## Range\n\n{}\n\n## Nesting\n\nNests.\n\n```sh\n# not a heading\n```\n\n### [Eggs](https://e.com/eggs) and  chicks\n\n#hashtag\n\n## Calls\n",
            "ä".repeat(60)
        );
        let page = Page { text: text.clone(), ..page("", false, "") };
        let cut = render(&page, 0, 40, None);
        // Headings after the cut, each with the offset where it starts.
        let list = cut.split_once("[Sections further on:\n").map(|(_, l)| l).expect(&cut);
        let lines: Vec<&str> = list.trim_end_matches(']').lines().collect();
        assert_eq!(lines.len(), 3, "{cut}");
        for (line, want) in lines.iter().zip(["## Nesting", "### Eggs and chicks", "## Calls"]) {
            let (at, head) = line.strip_prefix("offset=").unwrap().split_once("  ").unwrap();
            assert_eq!(head, want);
            let at: usize = at.parse().unwrap();
            // Offsets count characters, as `offset` does.
            assert!(text.chars().skip(at).collect::<String>().starts_with(&want.replace("Eggs", "[Eggs](https://e.com/eggs)").replace("and chicks", "and  chicks")), "{line}");
        }
        assert!(cut.contains("with offset=40, or with a section's offset from the list below"), "{cut}");
        // Going to one of them shows it from its heading.
        let at: usize = lines[0]["offset=".len()..].split_once(' ').unwrap().0.parse().unwrap();
        assert!(render(&page, at, 40, None).contains(&format!("[… continuing from character {at}]\n\n## Nesting")));
        // No headings further on: no list.
        let plain = render(&page, 0, text.chars().count() - 3, None);
        assert!(plain.contains("[Showing") && !plain.contains("Sections") && !plain.contains("a section's offset"), "{plain}");

        // Too many: the deepest level goes first, then the list is cut.
        let many: String = (0..40).map(|i| format!("## Part {i}\n\n### Detail {i}\n\ntext\n\n")).collect();
        let list = outline(&many, 0).unwrap();
        assert!(!list.contains("###") && list.contains("offset=0  ## Part 0\n"), "{list}");
        assert_eq!(list.lines().count(), OUTLINE + 1);
        assert!(list.ends_with("… and 10 more"), "{list}");
        let few: String = (0..10).map(|i| format!("## Part {i}\n\n### Detail {i}\n\n")).collect();
        assert!(outline(&few, 0).unwrap().contains("### Detail 9"));
        // Long titles are cut.
        let long = outline(&format!("## {}\n", "word ".repeat(40)), 0).unwrap();
        assert!(long.ends_with('…') && long.chars().count() < 100, "{long}");
    }

    #[test]
    fn a_missing_page_is_reported_as_missing() {
        let gone = Failure::Other("HTTP 404 Not Found".into());
        // A plain request refused, then Chrome finds no such page: not found, not refused.
        let e = settle(Some(Err(Failure::Denied("HTTP 403 Forbidden".into()))), Err(gone.clone())).unwrap_err();
        let Failure::Other(e) = e else { panic!("{e:?}") };
        assert!(super::gone(&e) && e.contains("in Chrome"), "{e}");
        let e = settle(Some(Err(Failure::Blocked("a bot check".into()))), Err(Failure::Other("HTTP 410 Gone".into()))).unwrap_err();
        assert!(matches!(&e, Failure::Other(e) if e.starts_with("HTTP 410 Gone")), "{e:?}");
        // Other failures in Chrome keep the first reason.
        assert!(matches!(
            settle(Some(Err(Failure::Denied("HTTP 403 Forbidden".into()))), Err(Failure::Other("HTTP 500 Internal Server Error".into()))),
            Err(Failure::Denied(_))
        ));
        assert_eq!(settle(None, Err(gone.clone())).unwrap_err(), gone);
        assert_eq!(status_line(404), "HTTP 404 Not Found");
        assert_eq!(status_line(599), "HTTP 599");

        // A missing Wikipedia article: its search.
        let wiki = |u: &str| wikipedia_search(&Url::parse(u).unwrap());
        assert_eq!(
            wiki("https://en.wikipedia.org/wiki/Bishoujo_Mangekyou").unwrap(),
            "Wikipedia has no article named \"Bishoujo Mangekyou\"; its search for it: \
             https://en.wikipedia.org/w/index.php?search=Bishoujo+Mangekyou&fulltext=1"
        );
        let cafe = wiki("https://fr.wikipedia.org/wiki/Caf%C3%A9_au_lait_(boisson)#Histoire").unwrap();
        assert!(cafe.contains("\"Café au lait (boisson)\"") && cafe.contains("https://fr.wikipedia.org/w/index.php?search=Caf%C3%A9+au+lait+%28boisson%29&fulltext=1"), "{cafe}");
        for other in ["https://en.wikipedia.org/w/index.php?title=X", "https://en.wikipedia.org/wiki/", "https://wikipedia.org.evil.com/wiki/X", "https://e.com/wiki/X"] {
            assert_eq!(wiki(other), None, "{other}");
        }
    }

    fn page(text: &str, needs_js: bool, via: &str) -> Page {
        Page {
            url: "https://e.com/".into(),
            title: "E".into(),
            text: text.into(),
            needs_js,
            image: None,
            via: via.into(),
            note: None,
        }
    }

    #[test]
    fn chrome_answers_when_plain_requests_fail() {
        let chrome = || Ok(page("from chrome", false, "Chrome"));
        let blocked = |w: &str| Failure::Blocked(w.into());
        // Blocked, refused, or JavaScript-only over HTTP: Chrome's page wins.
        for first in [
            Err(blocked("Cloudflare answered with a bot check")),
            Err(Failure::Denied("HTTP 403 Forbidden".into())),
            Ok(page("", true, "")),
        ] {
            assert_eq!(settle(Some(first), chrome()).unwrap().text, "from chrome");
        }
        // Blocked in both: both reasons.
        let both = settle(Some(Err(blocked("Cloudflare answered with a bot check"))), Err(blocked("a CAPTCHA"))).unwrap_err();
        assert_eq!(both, blocked("Cloudflare answered with a bot check; in Chrome it was blocked too: a CAPTCHA"));
        // Chrome off or missing: say so.
        let off = settle(Some(Err(blocked("DataDome"))), Err(Failure::Other("loading pages in Chrome is turned off in Settings".into()))).unwrap_err();
        assert_eq!(off, blocked("DataDome; loading it in Chrome failed: loading pages in Chrome is turned off in Settings"));
        // A JavaScript page Chrome couldn't load: the little there is, with a note.
        let js = settle(Some(Ok(page("tiny", true, ""))), Err(Failure::Other("no Chrome or Chromium is installed".into()))).unwrap();
        assert_eq!(js.text, "tiny");
        assert!(js.note.as_deref().unwrap().contains("no Chrome or Chromium is installed"));
        assert!(render(&js, 0, 100, None).contains("shows little without JavaScript"));
        // Refused over HTTP, bot check in Chrome: blocked.
        assert!(matches!(
            settle(Some(Err(Failure::Denied("HTTP 403".into()))), Err(blocked("a CAPTCHA"))),
            Err(Failure::Blocked(_))
        ));
        // Asked for Chrome directly: its answer as it is.
        assert_eq!(settle(None, Err(Failure::Other("x".into()))).unwrap_err(), Failure::Other("x".into()));
        // The model is told where a page came from.
        assert!(render(&page("t", false, "the user's own Chrome"), 0, 100, None).contains("Loaded in: the user's own Chrome\n"));
    }

    #[test]
    fn google_results_become_a_list() {
        let result = |pos: u32, href: &str, title: &str, snippet: &str| {
            format!(
                r#"<div data-rpos="{pos}"><div data-snf="x" data-snhf="0"><a href="{href}"><br><h3>{title}</h3><div><cite>site › path</cite></div></a></div>
                <div data-snf="y" data-sncf="1"><span>{snippet}</span><a href="/url?q=x"><span>Read more</span></a></div><div data-snf="z" data-sncf="2"><a href="{href}#more">Sitelink</a></div></div>"#
            )
        };
        let html = format!(
            r#"<html><head><title>rust wreq - Google Search</title><style>.a{{color:red}}</style></head><body>
            <div id="searchform"><a href="/search?q=other"><h3>Not a result</h3></a></div>
            <div id="center_col"><div id="search"><div id="rso">
            <div><div>AI Overview</div><p>wreq is an HTTP client that looks like a browser.</p></div>
            {}{}{}
            <div><a href="https://www.google.com/search?q=wreq+docs"><h3>People also search</h3></a></div>
            <div data-hveid="9"><a href="/url?q=https://lib.rs/crates/wreq&amp;sa=U"><h3>wreq on lib.rs</h3></a><div>Plain block text about the crate.</div></div>
            </div></div></div></body></html>"#,
            result(1, "https://docs.rs/wreq", "wreq - Rust", "An ergonomic Rust HTTP client."),
            result(2, "https://crates.io/crates/wreq", "wreq - crates.io", "Released Nov 9, 2026."),
            result(3, "https://docs.rs/wreq", "wreq - Rust (again)", "duplicate"),
        );
        let (title, md) = html_to_markdown(&html, "https://www.google.com/search?q=rust+wreq");
        assert_eq!(title, "rust wreq - Google Search");
        assert!(md.starts_with("## Search results\n\n1. [wreq - Rust](https://docs.rs/wreq)\n   An ergonomic Rust HTTP client."), "{md}");
        assert!(md.contains("2. [wreq - crates.io](https://crates.io/crates/wreq)\n   Released Nov 9, 2026."), "{md}");
        // A plain /url?q= link, with the block's text as the snippet.
        assert!(md.contains("3. [wreq on lib.rs](https://lib.rs/crates/wreq)\n   Plain block text about the crate."), "{md}");
        // Google's own links, duplicates and sitelinks are not results.
        assert!(!md.contains("People also search") && !md.contains("Not a result") && !md.contains("again") && !md.contains("Sitelink"), "{md}");
        assert!(!md.contains("Read more"), "{md}");
        // Not a results page: the usual extraction.
        let (_, other) = html_to_markdown(&html, "https://www.google.com/maps?q=x");
        assert!(!other.starts_with("## Search results"));
        // No results found (a bot check page): None, so the usual extraction runs.
        assert!(google_results("<html><body><p>unusual traffic</p></body></html>", &url("https://www.google.com/search?q=x"), "").is_none());
    }

    #[test]
    fn ai_overview_is_read_whole() {
        // Google's layout (Nov 2026): headings for screen readers around the answer,
        // its column `main-col` with thumbnails (some inlined), "[Highlight start]"
        // labels, buttons, and the part behind "Show more" hidden (`aria-hidden`).
        let thumb = format!("data:image/webp;base64,{}", "UklGRvIgAABXRUJQ".repeat(1000));
        let html = format!(
            r#"<html><head><title>yuuka - Google Search</title></head><body><div id="center_col"><div id="rso">
            <h1>AI Mode conversation</h1><span role="heading" aria-level="2">You said: yuuka</span>
            <div role="heading" aria-level="2">AI Overview</div><h3>AI Mode reply for yuuka</h3>
            <div data-container-id="main-col"><div><a href="https://www.tiktok.com/x"><img src="{thumb}" alt="Yuuka | TikTok"></a></div>
            <div><strong>Hayase Yuuka</strong> is a student with <mark><span data-skip-highlighting="">[Highlight start]</span>navy blue pigtails<span data-skip-highlighting="">[Highlight end]</span></mark>.<button aria-label="View related links"><svg></svg></button></div>
            <ul><li><strong>Hair:</strong> Waist-length.</li><div aria-hidden="true"><li><strong>Weapon:</strong> Dual SMGs.</li></div></ul>
            <div aria-hidden="true">Details on the <a href="https://bluearchive.fandom.com/wiki/Hayase_Yuuka">wiki</a>.</div></div>
            <div data-container-id="rhs-col">Blue Archive Wiki | Fandom</div>
            <div data-rpos="1"><a href="https://bluearchive.fandom.com/wiki/Hayase_Yuuka"><h3>Hayase Yuuka</h3></a><div data-sncf="1">Appearance.</div></div>
            </div></div></body></html>"#
        );
        let (_, md) = html_to_markdown(&html, "https://www.google.com/search?q=yuuka");
        let overview = md.split("## Google's AI Overview\n\n").nth(1).unwrap_or_else(|| panic!("{md}"));
        assert!(overview.starts_with("**Hayase Yuuka** is a student with navy blue pigtails."), "{overview}");
        assert!(overview.contains("**Weapon:** Dual SMGs."), "{overview}");
        assert!(overview.ends_with("Details on the [wiki](https://bluearchive.fandom.com/wiki/Hayase_Yuuka)."), "{overview}");
        for gone in ["base64", "TikTok", "Highlight", "You said", "AI Mode", "View related", "rhs", "Blue Archive Wiki |"] {
            assert!(!overview.contains(gone), "{gone}: {overview}");
        }
        // Without that column: what Readability kept, without Google's headings,
        // its images made alt text before the cut (cut first, base64 filled it).
        let page = url("https://www.google.com/search?q=yuuka");
        let article = format!(
            "## AI Mode conversation\n\nYou said: yuuka\n\n**AI Overview**\n\n### AI Mode reply for yuuka\n\n![Yuuka \\| TikTok]({thumb})\n\n**Yuuka** has \\[Highlight start\\] navy blue pigtails \\[Highlight end\\] ."
        );
        let old = ai_overview(&Document::from("<p>results</p>"), &article, &page).unwrap();
        assert_eq!(old, "(image: Yuuka \\| TikTok)\n\n**Yuuka** has  navy blue pigtails  .");
        assert!(ai_overview(&Document::from("<p>results</p>"), "no overview here", &page).is_none());
        // A long one is cut at the end of a line.
        let long = format!("AI Overview\n\n{}", "[A source](https://example.com/a) says so.\n".repeat(200));
        let cut = ai_overview(&Document::from("<p>results</p>"), &long, &page).unwrap();
        assert!(cut.chars().count() <= OVERVIEW_CHARS + 4 && cut.ends_with("says so.\n[…]"), "{cut}");
    }

    #[test]
    fn plain_requests_skip_google_search_and_blocking_sites() {
        assert!(plain_first(&url("https://docs.rs/wreq")));
        assert!(!plain_first(&url("https://www.google.com/search?q=x")));
        assert!(!plain_first(&url("https://www.google.com.br/search?q=x")));
        assert!(plain_first(&url("https://www.google.com/maps")));
        BLOCKED_HOSTS.lock().unwrap().insert("blocks.example".into());
        assert!(!plain_first(&url("https://blocks.example/a")));
        // GitHub's code search shows its results only when logged in: the browser first.
        assert!(!plain_first(&url("https://github.com/search?q=%22x%22&type=code")));
        assert!(!plain_first(&url("https://github.com/search?type=Code&q=x")));
        assert!(plain_first(&url("https://github.com/search?q=x&type=repositories")));
        assert!(plain_first(&url("https://github.com/o/r/search?q=x&type=code")));
    }

    #[test]
    fn sign_in_pages_say_how_else_to_search() {
        let wall = Page {
            url: "https://github.com/search?q=x&type=code".into(),
            title: "Build software better, together".into(),
            text: "Sign in to search code on GitHubBefore you can access our code search functionality please sign in.".into(),
            needs_js: false,
            image: None,
            via: "a separate Chrome without the user's logins".into(),
            note: None,
        };
        let note = login_wall(&url("https://github.com/search?q=x&type=code"), &wall).unwrap();
        assert!(note.contains("gh search code") && note.contains("grep.app"), "{note}");
        let results = Page { text: "Files with identical content are grouped together.".into(), ..wall.clone() };
        assert_eq!(login_wall(&url("https://github.com/search?q=x&type=code"), &results), None);
        assert_eq!(login_wall(&url("https://example.com/search?q=x&type=code"), &wall), None);
    }

    #[test]
    fn search_urls() {
        let u = search_url_on(GOOGLE_SEARCH, "rust wreq & tls", 1);
        assert_eq!(u.as_str(), "https://www.google.com/search?q=rust+wreq+%26+tls&hl=en");
        assert_eq!(
            search_url_on(GOOGLE_SEARCH, "café", 3).as_str(),
            "https://www.google.com/search?q=caf%C3%A9&hl=en&start=20"
        );
        assert!(is_search_page(&u, None));
        // The tests' stand-in for Google counts as a results page; other local pages don't.
        let local = search_url_on("http://127.0.0.1:9/search", "x", 1);
        assert_eq!(local.as_str(), "http://127.0.0.1:9/search?q=x&hl=en");
        assert!(is_search_page(&local, Some("http://127.0.0.1:9/search")));
        assert!(!is_search_page(&local, None));
        assert!(!is_search_page(&url("http://127.0.0.1:9/notes"), Some("http://127.0.0.1:9/search")));
    }

    #[test]
    fn failures_tell_the_model_what_to_do() {
        let b = render_failure("https://x.com", &Failure::Blocked("Cloudflare answered with a bot check".into()));
        assert!(b.contains("Blocked: Cloudflare") && b.contains("instead of retrying"));
        assert_eq!(render_failure("u", &Failure::Other("HTTP 404 Not Found".into())), "URL: u\nError: HTTP 404 Not Found");
    }
}
