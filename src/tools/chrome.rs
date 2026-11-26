//! Chrome for WebFetch: pages that turn away plain HTTP requests (bot checks) or
//! that only show content with JavaScript are loaded in Chrome, run headless in
//! the background and driven over the DevTools protocol.
//!
//! Headless Chrome names itself "HeadlessChrome" in its user agent and client
//! hints, which bot checks look for; every tab gets the identity of the normal
//! browser instead. Nothing else is changed, and none of the automation helpers
//! (`--enable-automation`, `Runtime.enable`, injected scripts) are used.
//!
//! With `BrowserMode::Profile` the user's cookies and site storage are copied from
//! their Chrome profile into the app's own Chrome folder each time Chrome starts
//! (Chrome doesn't allow remote control of its default folder, and the user's
//! Chrome may be running on it). Saved passwords, payment data and history are
//! never copied.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;

use crate::config::BrowserMode;

/// Chrome is stopped after this long without a page to load.
const IDLE: Duration = Duration::from_secs(5 * 60);
/// Longest wait for one page to settle.
const PAGE_TIMEOUT: Duration = Duration::from_secs(30);
/// After a page has loaded, longest wait for its text to stop changing.
const SETTLE_MAX: Duration = Duration::from_secs(4);
/// Longest wait for a bot check to solve itself (Cloudflare's usually take a few
/// seconds; ones that want a person never do).
pub const CHECK_TIMEOUT: Duration = Duration::from_secs(15);
/// From the user's profile: cookies (logins) and site storage, nothing else.
const COPIED: &[&str] = &["Cookies", "Cookies-journal", "Local Storage"];

/// A Chromium-based browser installed on this machine.
#[derive(Debug, Clone, PartialEq)]
pub struct Install {
    pub exe: PathBuf,
    /// Brand in the client hints of the normal browser ("Google Chrome"); `None`
    /// for Chromium, which only names "Chromium".
    pub brand: Option<&'static str>,
    /// The browser's own settings folder (holding "Local State" and profiles).
    pub user_data: PathBuf,
}

/// Program name, client-hint brand, settings folder under ~/.config.
const KNOWN: &[(&str, Option<&str>, &str)] = &[
    ("google-chrome", Some("Google Chrome"), "google-chrome"),
    ("google-chrome-stable", Some("Google Chrome"), "google-chrome"),
    ("chromium", None, "chromium"),
    ("chromium-browser", None, "chromium"),
    ("brave-browser", Some("Brave"), "BraveSoftware/Brave-Browser"),
    ("microsoft-edge", Some("Microsoft Edge"), "microsoft-edge"),
];

/// The first known browser on PATH.
pub fn find() -> Option<Install> {
    let path = std::env::var_os("PATH")?;
    let config = dirs::config_dir()?;
    KNOWN.iter().find_map(|(name, brand, data)| {
        let exe = std::env::split_paths(&path)
            .map(|d| d.join(name))
            .find(|p| p.is_file())?;
        Some(Install {
            exe,
            brand: *brand,
            user_data: config.join(data),
        })
    })
}

/// A profile in the user's browser.
#[derive(Debug, Clone, PartialEq)]
pub struct ChromeProfile {
    /// Folder name ("Default", "Profile 1").
    pub dir: String,
    /// Name shown in Chrome.
    pub name: String,
}

/// The user's profiles (from "Local State") and the one used last.
pub fn profiles(user_data: &Path) -> (Vec<ChromeProfile>, Option<String>) {
    let Some(state) = std::fs::read_to_string(user_data.join("Local State"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return (Vec::new(), None);
    };
    let mut list: Vec<ChromeProfile> = state["profile"]["info_cache"]
        .as_object()
        .map(|m| {
            m.iter()
                .filter(|(dir, _)| user_data.join(dir).is_dir())
                .map(|(dir, v)| ChromeProfile {
                    dir: dir.clone(),
                    name: v["name"].as_str().unwrap_or(dir).to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    list.sort_by(|a, b| (a.dir != "Default", &a.dir).cmp(&(b.dir != "Default", &b.dir)));
    let last = state["profile"]["last_used"].as_str().map(str::to_string);
    (list, last)
}

/// The app's Chrome folder for a mode (`LLAMA_CODE_BROWSER_DIR` moves them).
pub fn browser_dir(mode: BrowserMode) -> PathBuf {
    let root = std::env::var_os("LLAMA_CODE_BROWSER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::config::data_dir().join("browser"));
    root.join(match mode {
        BrowserMode::Profile => "profile",
        _ => "separate",
    })
}

/// Copy the user's logins (cookies, site storage) from `profile` in `src_root`
/// into the app's Chrome folder `dst_root`, replacing the previous copy.
pub fn copy_profile(src_root: &Path, profile: &str, dst_root: &Path) -> std::io::Result<()> {
    let dst = dst_root.join("Default");
    std::fs::create_dir_all(&dst)?;
    private(dst_root);
    // Chrome's settings for the whole folder, including how cookies are encrypted.
    let state = src_root.join("Local State");
    if state.is_file() {
        std::fs::copy(&state, dst_root.join("Local State"))?;
    }
    for name in COPIED {
        let (from, to) = (src_root.join(profile).join(name), dst.join(name));
        if to.is_dir() {
            std::fs::remove_dir_all(&to)?;
        } else if to.exists() {
            std::fs::remove_file(&to)?;
        }
        if from.is_dir() {
            copy_dir(&from, &to)?;
        } else if from.is_file() {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let t = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_dir(&e.path(), &t)?;
        } else {
            std::fs::copy(e.path(), t)?;
        }
    }
    Ok(())
}

/// Only the user may read a folder that holds their cookies.
fn private(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
}

/// Remove the copy of the user's logins (when they stop using their profile).
/// Stops Chrome first if it is running on it.
pub async fn forget_profile_copy() {
    shutdown().await;
    let _ = std::fs::remove_dir_all(browser_dir(BrowserMode::Profile));
}

/// The normal browser's user agent for a version ("158.0.8127.88"); headless
/// Chrome would say "HeadlessChrome".
pub fn user_agent(version: &str) -> String {
    let major = version.split('.').next().unwrap_or(version);
    let platform = if cfg!(target_os = "macos") {
        "Macintosh; Intel Mac OS X 10_15_7"
    } else {
        "X11; Linux x86_64"
    };
    format!(
        "Mozilla/5.0 ({platform}) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36"
    )
}

/// Client hints as the normal browser sends them: headless Chrome's own, with
/// its "HeadlessChrome" brand renamed (or dropped, for Chromium). `Null` (send
/// none) if headless Chrome's couldn't be read: an empty brand list would stand out.
pub fn client_hints(headless: &Value, brand: Option<&str>) -> Value {
    if headless["brands"].as_array().is_none_or(|b| b.is_empty()) {
        return Value::Null;
    }
    let fix = |list: &Value| -> Value {
        let items = list.as_array().cloned().unwrap_or_default();
        Value::Array(
            items
                .into_iter()
                .filter_map(|mut b| {
                    if b["brand"] == "HeadlessChrome" {
                        b["brand"] = json!(brand?);
                    }
                    Some(b)
                })
                .collect(),
        )
    };
    json!({
        "brands": fix(&headless["brands"]),
        "fullVersionList": fix(&headless["fullVersionList"]),
        "platform": headless["platform"].as_str().unwrap_or("Linux"),
        "platformVersion": headless["platformVersion"].as_str().unwrap_or(""),
        "architecture": headless["architecture"].as_str().unwrap_or("x86"),
        "bitness": headless["bitness"].as_str().unwrap_or("64"),
        "model": headless["model"].as_str().unwrap_or(""),
        "mobile": headless["mobile"].as_bool().unwrap_or(false),
        "wow64": false,
    })
}

/// A minimal DevTools protocol client: commands and their answers. Events are
/// ignored (no domain is enabled).
struct Cdp {
    out: mpsc::UnboundedSender<String>,
    pending: StdMutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>,
    next: AtomicU64,
    closed: AtomicBool,
}

impl Cdp {
    async fn connect(url: &str) -> Result<Arc<Cdp>, String> {
        // Whole pages come back in one message.
        let config = WebSocketConfig::default()
            .max_frame_size(Some(64 << 20))
            .max_message_size(Some(128 << 20));
        let (ws, _) = tokio::time::timeout(
            Duration::from_secs(10),
            tokio_tungstenite::connect_async_with_config(url, Some(config), false),
        )
        .await
        .map_err(|_| "connecting to Chrome timed out".to_string())?
        .map_err(|e| format!("connecting to Chrome failed: {e}"))?;
        let (mut sink, mut stream) = ws.split();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let cdp = Arc::new(Cdp {
            out: tx,
            pending: StdMutex::new(HashMap::new()),
            next: AtomicU64::new(1),
            closed: AtomicBool::new(false),
        });
        tokio::spawn(async move {
            while let Some(m) = rx.recv().await {
                if sink.send(Message::text(m)).await.is_err() {
                    break;
                }
            }
        });
        let weak = Arc::downgrade(&cdp);
        tokio::spawn(async move {
            while let Some(Ok(msg)) = stream.next().await {
                let Message::Text(text) = msg else { continue };
                let Ok(v) = serde_json::from_str::<Value>(text.as_str()) else {
                    continue;
                };
                let Some(id) = v.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let Some(cdp) = weak.upgrade() else { break };
                let waiter = cdp.pending.lock().unwrap().remove(&id);
                if let Some(w) = waiter {
                    let r = match v.get("error") {
                        Some(e) => Err(e["message"].as_str().unwrap_or("error").to_string()),
                        None => Ok(v.get("result").cloned().unwrap_or(Value::Null)),
                    };
                    let _ = w.send(r);
                }
            }
            if let Some(cdp) = weak.upgrade() {
                cdp.closed.store(true, Ordering::SeqCst);
                cdp.pending.lock().unwrap().clear();
            }
        });
        Ok(cdp)
    }

    async fn call(&self, method: &str, params: Value, session: Option<&str>) -> Result<Value, String> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        let mut msg = json!({ "id": id, "method": method, "params": params });
        if let Some(s) = session {
            msg["sessionId"] = json!(s);
        }
        if self.out.send(msg.to_string()).is_err() {
            return Err("Chrome closed the connection".into());
        }
        match tokio::time::timeout(Duration::from_secs(30), rx).await {
            Ok(Ok(r)) => r.map_err(|e| format!("{method}: {e}")),
            Ok(Err(_)) => Err("Chrome closed the connection".into()),
            Err(_) => {
                self.pending.lock().unwrap().remove(&id);
                Err(format!("Chrome didn't answer {method}"))
            }
        }
    }

    /// Evaluate JavaScript in a page and return its value.
    async fn eval(&self, session: &str, expr: &str) -> Result<Value, String> {
        let r = self
            .call(
                "Runtime.evaluate",
                json!({ "expression": expr, "returnByValue": true, "awaitPromise": true }),
                Some(session),
            )
            .await?;
        if let Some(e) = r.get("exceptionDetails") {
            return Err(format!("script error: {}", e["text"].as_str().unwrap_or("?")));
        }
        Ok(r["result"]["value"].clone())
    }
}

/// A running Chrome.
struct Browser {
    mode: BrowserMode,
    cdp: Arc<Cdp>,
    /// `None` when another llama_code process started it (that one stops it).
    child: StdMutex<Option<tokio::process::Child>>,
    user_agent: String,
    hints: Value,
    last_used: StdMutex<Instant>,
}

impl Browser {
    fn alive(&self) -> bool {
        if self.cdp.closed.load(Ordering::SeqCst) {
            return false;
        }
        match self.child.lock().unwrap().as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => true,
        }
    }

    fn kill(&self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            if let Some(pid) = c.id() {
                // Its own process group: helpers go with it.
                unsafe {
                    libc::killpg(pid as i32, libc::SIGKILL);
                }
            }
            let _ = c.start_kill();
        }
    }
}

static BROWSER: Mutex<Option<Arc<Browser>>> = Mutex::const_new(None);

/// Stop Chrome if it is running.
pub async fn shutdown() {
    if let Some(b) = BROWSER.lock().await.take() {
        b.kill();
    }
}

/// The running Chrome for `mode`, started if needed.
async fn ensure(mode: BrowserMode) -> Result<Arc<Browser>, String> {
    let mut slot = BROWSER.lock().await;
    if let Some(b) = slot.as_ref() {
        if b.mode == mode && b.alive() {
            *b.last_used.lock().unwrap() = Instant::now();
            return Ok(b.clone());
        }
        b.kill();
        *slot = None;
    }
    let b = Arc::new(start(mode).await?);
    *slot = Some(b.clone());
    // Stop it once it has been idle for a while.
    let weak = Arc::downgrade(&b);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(20)).await;
            let Some(b) = weak.upgrade() else { break };
            if b.last_used.lock().unwrap().elapsed() < IDLE {
                continue;
            }
            let mut slot = BROWSER.lock().await;
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, &b)) {
                *slot = None;
            }
            b.kill();
            break;
        }
    });
    Ok(b)
}

/// The DevTools address Chrome wrote into its folder, if it answers.
async fn running_in(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("DevToolsActivePort")).ok()?;
    let mut lines = text.lines();
    let port: u16 = lines.next()?.trim().parse().ok()?;
    let path = lines.next()?.trim().to_string();
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let ok = tokio::time::timeout(Duration::from_millis(500), tokio::net::TcpStream::connect(addr))
        .await
        .is_ok_and(|r| r.is_ok());
    ok.then(|| format!("ws://127.0.0.1:{port}{path}"))
}

async fn start(mode: BrowserMode) -> Result<Browser, String> {
    let install = find().ok_or("no Chrome or Chromium is installed")?;
    let dir = browser_dir(mode);
    let version = tokio::process::Command::new(&install.exe)
        .arg("--version")
        .output()
        .await
        .map_err(|e| format!("running {} failed: {e}", install.exe.display()))?;
    let version = String::from_utf8_lossy(&version.stdout)
        .split_whitespace()
        .find(|w| w.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .unwrap_or("0")
        .to_string();
    let user_agent = user_agent(&version);

    // Another llama_code process (the app and the CLI) may have it running already.
    let (ws, child) = match running_in(&dir).await {
        Some(ws) => (ws, None),
        None => {
            if mode == BrowserMode::Profile {
                let cfg = crate::config::Config::load();
                let (_, last) = profiles(&install.user_data);
                let profile = cfg.chrome_profile.or(last).unwrap_or_else(|| "Default".into());
                copy_profile(&install.user_data, &profile, &dir)
                    .map_err(|e| format!("copying your Chrome profile failed: {e}"))?;
            } else {
                // A fresh profile each time: a cookie a bot check once set on a
                // failed visit would otherwise keep the site closed.
                let _ = std::fs::remove_dir_all(&dir);
            }
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            private(&dir);
            let _ = std::fs::remove_file(dir.join("DevToolsActivePort"));
            let child = launch(&install, &dir, &user_agent)?;
            let t = Instant::now();
            let ws = loop {
                if let Some(ws) = running_in(&dir).await {
                    break ws;
                }
                if t.elapsed() > Duration::from_secs(20) {
                    return Err("Chrome didn't start (no DevTools port after 20 s)".into());
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            };
            (ws, Some(child))
        }
    };
    let cdp = match Cdp::connect(&ws).await {
        Ok(c) => c,
        Err(e) => {
            if let Some(mut c) = child {
                let _ = c.start_kill();
            }
            return Err(e);
        }
    };
    let browser = Browser {
        mode,
        cdp,
        child: StdMutex::new(child),
        user_agent,
        hints: Value::Null,
        last_used: StdMutex::new(Instant::now()),
    };
    let headless = headless_hints(&browser.cdp).await.unwrap_or(Value::Null);
    Ok(Browser {
        hints: client_hints(&headless, install.brand),
        ..browser
    })
}

fn launch(install: &Install, dir: &Path, user_agent: &str) -> Result<tokio::process::Child, String> {
    use std::os::unix::process::CommandExt;
    let mut cmd = std::process::Command::new(&install.exe);
    cmd.args([
        "--headless=new",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--window-size=1920,1080",
        "--mute-audio",
        "--disk-cache-size=104857600",
    ])
    .arg(format!("--user-data-dir={}", dir.display()))
    .arg(format!("--user-agent={user_agent}"))
    .arg("about:blank")
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::null())
    .stderr(std::process::Stdio::null())
    .process_group(0);
    // Chrome dies with us, even if we exit without cleaning up.
    // SAFETY: prctl is async-signal-safe and only affects the child.
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    let mut cmd = tokio::process::Command::from(cmd);
    cmd.kill_on_drop(true);
    cmd.spawn()
        .map_err(|e| format!("starting {} failed: {e}", install.exe.display()))
}

/// Headless Chrome's client hints. Pages only get them in a secure context, which
/// about:blank isn't; chrome://version is.
async fn headless_hints(cdp: &Cdp) -> Result<Value, String> {
    let tab = Tab::open(cdp, "chrome://version/").await?;
    let mut v = Err("no client hints".to_string());
    for _ in 0..30 {
        v = cdp
            .eval(
                &tab.session,
                "navigator.userAgentData ? navigator.userAgentData.getHighEntropyValues(['architecture','bitness','fullVersionList','model','platformVersion','wow64']) : null",
            )
            .await;
        if v.as_ref().is_ok_and(|v| !v.is_null()) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    tab.close(cdp).await;
    v
}

/// A tab with a session attached.
struct Tab {
    target: String,
    session: String,
}

impl Tab {
    async fn open(cdp: &Cdp, url: &str) -> Result<Tab, String> {
        let t = cdp
            .call("Target.createTarget", json!({ "url": url }), None)
            .await?;
        let target = t["targetId"].as_str().ok_or("no target id")?.to_string();
        let s = cdp
            .call(
                "Target.attachToTarget",
                json!({ "targetId": target, "flatten": true }),
                None,
            )
            .await?;
        let session = s["sessionId"].as_str().ok_or("no session id")?.to_string();
        Ok(Tab { target, session })
    }

    async fn close(&self, cdp: &Cdp) {
        let _ = cdp
            .call("Target.closeTarget", json!({ "targetId": self.target }), None)
            .await;
    }
}

/// Closes a tab when a page load is dropped half-way (the run was stopped).
struct CloseOnDrop(Arc<Cdp>, String);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        let (cdp, target) = (self.0.clone(), std::mem::take(&mut self.1));
        if target.is_empty() {
            return;
        }
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                let _ = cdp
                    .call("Target.closeTarget", json!({ "targetId": target }), None)
                    .await;
            });
        }
    }
}

/// A page as Chrome showed it.
#[derive(Debug, Clone)]
pub struct Rendered {
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub title: String,
    pub html: String,
    /// The page text, for pages that aren't HTML (JSON, text).
    pub text: String,
    /// It was still showing a bot check when we stopped waiting.
    pub challenge: bool,
}

/// What the page looks like right now: loaded?, how much text, a bot check?
const PROBE: &str = r#"(() => {
  const h = document.documentElement ? document.documentElement.outerHTML.slice(0, 300000) : '';
  const t = document.title || '';
  return {
    ready: document.readyState,
    n: document.body ? document.body.innerText.length : 0,
    check: /just a moment|attention required|checking your browser|prove your humanity|access to this page has been denied|verify you are human|are you a robot/i.test(t)
      || /^(one moment|please wait)/i.test(t.trim())
      || location.pathname.startsWith('/sorry/')
      || /_cf_chl_opt|captcha-delivery\.com|<div id="px-captcha"|name="js_challenge"/.test(h),
  };
})()"#;

const SNAPSHOT: &str = r#"(() => ({
  url: location.href,
  title: document.title,
  type: document.contentType,
  status: (performance.getEntriesByType('navigation')[0] || {}).responseStatus || 0,
  html: document.documentElement ? document.documentElement.outerHTML.slice(0, 8000000) : '',
  text: document.contentType === 'text/html' ? '' : (document.body ? document.body.innerText : ''),
}))()"#;

/// Load `url` in Chrome and return the page once it has settled: loaded, its
/// text no longer growing, and no bot check showing (they often solve
/// themselves in a real browser and then reload).
pub async fn load(url: &str, mode: BrowserMode) -> Result<Rendered, String> {
    let b = ensure(mode).await?;
    let cdp = b.cdp.clone();
    let tab = Tab::open(&cdp, "about:blank").await?;
    let _close = CloseOnDrop(cdp.clone(), tab.target.clone());
    let mut identity = json!({ "userAgent": b.user_agent });
    if !b.hints.is_null() {
        identity["userAgentMetadata"] = b.hints.clone();
    }
    cdp.call("Emulation.setUserAgentOverride", identity, Some(&tab.session))
        .await?;
    let nav = cdp
        .call("Page.navigate", json!({ "url": url }), Some(&tab.session))
        .await?;
    if let Some(e) = nav["errorText"].as_str().filter(|e| !e.is_empty()) {
        return Err(format!("Chrome couldn't load the page ({e})"));
    }
    let t = Instant::now();
    let (mut last, mut steady, mut challenge) = (usize::MAX, 0, false);
    let mut check_since: Option<Instant> = None;
    // Loaded, no bot check: since when (pages with live parts never stop changing).
    let mut loaded_since: Option<Instant> = None;
    while t.elapsed() < PAGE_TIMEOUT {
        tokio::time::sleep(Duration::from_millis(300)).await;
        // Errors here are mostly a navigation in progress (the context went away).
        let Ok(p) = cdp.eval(&tab.session, PROBE).await else {
            steady = 0;
            continue;
        };
        challenge = p["check"].as_bool().unwrap_or(false);
        if !challenge {
            check_since = None;
        } else if check_since.get_or_insert_with(Instant::now).elapsed() > CHECK_TIMEOUT {
            break;
        }
        let n = p["n"].as_u64().unwrap_or(0) as usize;
        if p["ready"] == "complete" && !challenge {
            let since = *loaded_since.get_or_insert_with(Instant::now);
            steady = if n == last { steady + 1 } else { 0 };
            if steady >= 3 || since.elapsed() > SETTLE_MAX {
                last = n;
                break;
            }
        } else {
            loaded_since = None;
            steady = 0;
        }
        last = n;
    }
    *b.last_used.lock().unwrap() = Instant::now();
    if std::env::var_os("LLAMA_CODE_WEB_TRACE").is_some() {
        eprintln!(
            "[chrome] {url}: {:.1}s, bot check showing: {challenge}, text {last} chars",
            t.elapsed().as_secs_f32()
        );
    }
    let s = cdp.eval(&tab.session, SNAPSHOT).await?;
    let get = |k: &str| s[k].as_str().unwrap_or("").to_string();
    Ok(Rendered {
        url: get("url"),
        status: s["status"].as_u64().unwrap_or(0) as u16,
        content_type: get("type"),
        title: get("title"),
        html: get("html"),
        text: get("text"),
        challenge,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_agent_is_the_normal_browsers() {
        let ua = user_agent("158.0.8127.88");
        assert!(ua.contains("Chrome/158.0.0.0") && !ua.contains("Headless"), "{ua}");
    }

    #[test]
    fn client_hints_drop_the_headless_brand() {
        let headless = json!({
            "brands": [{"brand": "HeadlessChrome", "version": "158"}, {"brand": "Chromium", "version": "158"}, {"brand": "Not=A?Brand", "version": "24"}],
            "fullVersionList": [{"brand": "HeadlessChrome", "version": "158.0.8127.88"}, {"brand": "Chromium", "version": "158.0.8127.88"}],
            "platform": "Linux", "platformVersion": "6.12.0", "architecture": "x86", "bitness": "64", "model": "", "mobile": false,
        });
        let chrome = client_hints(&headless, Some("Google Chrome"));
        assert_eq!(chrome["brands"][0]["brand"], "Google Chrome");
        assert_eq!(chrome["brands"][2]["brand"], "Not=A?Brand");
        assert_eq!(chrome["fullVersionList"][0]["version"], "158.0.8127.88");
        assert_eq!(chrome["platformVersion"], "6.12.0");
        assert!(!chrome.to_string().contains("Headless"));
        // Chromium names no brand of its own.
        let chromium = client_hints(&headless, None);
        assert_eq!(chromium["brands"].as_array().unwrap().len(), 2);
        assert_eq!(chromium["brands"][0]["brand"], "Chromium");
        // Unknown: none at all rather than an empty list.
        assert_eq!(client_hints(&Value::Null, Some("Google Chrome")), Value::Null);
    }

    #[test]
    fn profile_copy_takes_logins_only() {
        let src = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let p = src.path().join("Profile 1");
        std::fs::create_dir_all(p.join("Local Storage/leveldb")).unwrap();
        std::fs::write(src.path().join("Local State"), r#"{"profile":{"last_used":"Profile 1","info_cache":{"Profile 1":{"name":"Work"},"Gone":{"name":"Deleted"}}}}"#).unwrap();
        for f in ["Cookies", "Login Data", "Web Data", "History"] {
            std::fs::write(p.join(f), f).unwrap();
        }
        std::fs::write(p.join("Local Storage/leveldb/000003.log"), "ls").unwrap();
        let out = dst.path().join("profile");
        copy_profile(src.path(), "Profile 1", &out).unwrap();
        assert_eq!(std::fs::read_to_string(out.join("Default/Cookies")).unwrap(), "Cookies");
        assert!(out.join("Default/Local Storage/leveldb/000003.log").is_file());
        assert!(out.join("Local State").is_file());
        for never in ["Login Data", "Web Data", "History"] {
            assert!(!out.join("Default").join(never).exists(), "{never} was copied");
        }
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&out).unwrap().permissions().mode() & 0o777, 0o700);
        // Copying again replaces the old copy (a logout in Chrome carries over).
        std::fs::remove_file(p.join("Cookies")).unwrap();
        copy_profile(src.path(), "Profile 1", &out).unwrap();
        assert!(!out.join("Default/Cookies").exists());
        // Profiles that still have a folder, by name.
        let (list, last) = profiles(src.path());
        assert_eq!(list, [ChromeProfile { dir: "Profile 1".into(), name: "Work".into() }]);
        assert_eq!(last.as_deref(), Some("Profile 1"));
    }
}
