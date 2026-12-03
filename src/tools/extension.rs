//! "Your Chrome" for WebFetch: pages load in the user's own running Chrome
//! through the Llama Code extension (`assets/chrome-extension`), so sites see the
//! browser they already trust (the user's logins, history, GPU) rather than an
//! automated one.
//!
//! Chrome starts the native messaging host (`llama_code native-host`) when the
//! extension connects, and it lives as long as that connection. The host listens
//! on a private Unix socket, which the app and the CLI connect to. On the socket:
//! one JSON object per line; between host and Chrome: native messaging frames
//! (a 32-bit length in native byte order, then JSON).
//!
//! When Chrome isn't running, the app opens it the normal way (the user's
//! profile and session load as usual) and records that it did (`started_marker`).
//! The host, which lives inside that Chrome, has the extension minimize its
//! windows at once, and closes Chrome again after a while without pages to load,
//! unless the user used it in the meantime.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

use super::chrome::{self, Rendered};
use super::kwin;

pub const HOST_NAME: &str = "com.llama_code.browser";
/// Fixed by the public key in the extension's manifest.
pub const EXTENSION_ID: &str = "epgljopfbmecbooldgjbfnknbkkoepja";

const MANIFEST: &str = include_str!("../../assets/chrome-extension/manifest.json");
const BACKGROUND: &str = include_str!("../../assets/chrome-extension/background.js");
const PAGE: &str = include_str!("../../assets/chrome-extension/page.html");
const ICONS: &[(&str, &[u8])] = &[
    ("icon16.png", include_bytes!("../../assets/icons/llama-code-16.png")),
    ("icon48.png", include_bytes!("../../assets/icons/llama-code-48.png")),
    ("icon128.png", include_bytes!("../../assets/icons/llama-code-128.png")),
];

/// The extension version this app ships.
pub fn version() -> String {
    serde_json::from_str::<Value>(MANIFEST)
        .ok()
        .and_then(|m| m["version"].as_str().map(str::to_string))
        .unwrap_or_default()
}

/// The folder the user loads in Chrome ("Load unpacked").
pub fn extension_dir() -> PathBuf {
    chrome::browser_root().join("extension")
}

/// Chrome's folder of native messaging hosts (`LLAMA_CODE_NATIVE_HOSTS_DIR` moves it).
pub fn hosts_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("LLAMA_CODE_NATIVE_HOSTS_DIR") {
        return Some(PathBuf::from(d));
    }
    chrome::find().map(|i| i.user_data.join("NativeMessagingHosts"))
}

fn host_manifest() -> Option<PathBuf> {
    hosts_dir().map(|d| d.join(format!("{HOST_NAME}.json")))
}

fn launcher() -> PathBuf {
    chrome::browser_root().join("native-host")
}

/// The Chrome profile folder to start, when not Chrome's default
/// (`LLAMA_CODE_CHROME_USER_DATA`; tests use a throwaway one).
fn user_data() -> Option<PathBuf> {
    std::env::var_os("LLAMA_CODE_CHROME_USER_DATA").map(PathBuf::from)
}

/// Where the app notes the Chrome it opened (its process id), next to the socket.
fn started_marker() -> PathBuf {
    socket_path().with_file_name("started-chrome")
}

/// Where the app notes that the Chrome it opened didn't connect (don't retry soon).
fn start_failed_marker() -> PathBuf {
    socket_path().with_file_name("start-failed")
}

/// Where the host listens (`LLAMA_CODE_CHROME_SOCKET` moves it).
pub fn socket_path() -> PathBuf {
    if let Some(p) = std::env::var_os("LLAMA_CODE_CHROME_SOCKET") {
        return PathBuf::from(p);
    }
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("llama_code-{}", unsafe { libc::getuid() })));
    base.join("llama_code").join("chrome.sock")
}

/// Write the extension's files (again after an app update, so they match it).
pub fn write_extension() -> io::Result<PathBuf> {
    let dir = extension_dir();
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("manifest.json"), MANIFEST)?;
    std::fs::write(dir.join("background.js"), BACKGROUND)?;
    std::fs::write(dir.join("page.html"), PAGE)?;
    for (name, bytes) in ICONS {
        std::fs::write(dir.join(name), bytes)?;
    }
    Ok(dir)
}

/// The native messaging manifest: Chrome may start `launcher`, for our extension only.
pub fn host_manifest_json(launcher: &Path) -> Value {
    json!({
        "name": HOST_NAME,
        "description": "Llama Code: lets the Llama Code extension load pages for the app",
        "path": launcher,
        "type": "stdio",
        "allowed_origins": [format!("chrome-extension://{EXTENSION_ID}/")],
    })
}

/// Register the native host with Chrome: a manifest naming a launcher that
/// runs `exe native-host` (Chrome starts hosts without arguments of our own).
pub fn register_host(exe: &Path) -> io::Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let manifest = host_manifest().ok_or_else(|| io::Error::other("no Chrome or Chromium found"))?;
    let launcher = launcher();
    std::fs::create_dir_all(chrome::browser_root())?;
    let exe = shlex::try_quote(&exe.to_string_lossy()).map_err(io::Error::other)?.into_owned();
    std::fs::write(&launcher, format!("#!/bin/sh\nexec {exe} native-host \"$@\"\n"))?;
    std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o755))?;
    if let Some(dir) = manifest.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let text = serde_json::to_string_pretty(&host_manifest_json(&launcher)).unwrap_or_default();
    std::fs::write(&manifest, text)?;
    Ok(manifest)
}

/// Everything Chrome needs from the app: the extension's files and the host.
/// Returns the folder to load in Chrome.
/// Whether the windows Chrome opens for pages can be kept out of sight here: on X11
/// Chrome minimizes them itself; on Wayland only KWin can (`kwin.rs`). Elsewhere
/// (GNOME, Sway… on Wayland) each page would show a window, so pages go to the
/// separate Chrome and searches to the other engines unless the user allows the
/// windows (`Config::show_page_windows`). `LLAMA_CODE_WINDOW_HIDING=yes|no` stands
/// in (tests). Asks KWin over D-Bus once: call it off the UI thread.
pub fn page_windows_hidden() -> bool {
    if let Ok(v) = std::env::var("LLAMA_CODE_WINDOW_HIDING")
        && !v.is_empty()
    {
        return v != "no";
    }
    static HIDDEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HIDDEN.get_or_init(|| std::env::var_os("WAYLAND_DISPLAY").is_none() || kwin::available())
}

/// The user's Chrome may be used for pages and searches: its windows stay out of
/// sight, or the user allowed them to show.
pub async fn usable(show_page_windows: bool) -> bool {
    show_page_windows || tokio::task::spawn_blocking(page_windows_hidden).await.unwrap_or(true)
}

/// Why the user's Chrome wasn't used, when its windows would show.
pub const WINDOWS_WOULD_SHOW: &str = "on this desktop (Wayland without KDE's KWin) the app can't keep the windows Chrome opens for pages out of sight; Settings > Web can allow them";

pub fn set_up(exe: &Path) -> io::Result<PathBuf> {
    let dir = write_extension()?;
    register_host(exe)?;
    Ok(dir)
}

pub fn is_set_up() -> bool {
    host_manifest().is_some_and(|p| p.is_file()) && extension_dir().join("manifest.json").is_file()
}

/// After an app update: bring the extension's files up to date (the extension
/// reloads itself the next time it is used, see `ensure_current`).
pub fn refresh() {
    if is_set_up() {
        let _ = write_extension();
    }
}

/// Undo `set_up`. Returns what was removed.
pub fn remove() -> Vec<PathBuf> {
    let mut removed = Vec::new();
    for f in [host_manifest(), Some(launcher())].into_iter().flatten() {
        if std::fs::remove_file(&f).is_ok() {
            removed.push(f);
        }
    }
    let dir = extension_dir();
    if std::fs::remove_dir_all(&dir).is_ok() {
        removed.push(dir);
    }
    removed
}

// ---------------------------------------------------------------- framing

/// A native messaging frame.
pub fn frame(msg: &Value) -> Vec<u8> {
    let body = msg.to_string();
    let mut out = (body.len() as u32).to_ne_bytes().to_vec();
    out.extend_from_slice(body.as_bytes());
    out
}

/// The next frame, or `None` at the end of the stream.
pub async fn read_frame(r: &mut (impl AsyncRead + Unpin)) -> io::Result<Option<Value>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let mut body = vec![0u8; u32::from_ne_bytes(len) as usize];
    r.read_exact(&mut body).await?;
    serde_json::from_slice(&body).map(Some).map_err(io::Error::other)
}

// ---------------------------------------------------------------- the host

/// Requests sent on to Chrome: our id -> (the client's outbox, the client's id).
type Waiters = Arc<Mutex<HashMap<u64, (mpsc::UnboundedSender<Value>, Value)>>>;

/// `llama_code native-host`, started by Chrome: relay between the extension
/// (stdin/stdout) and the app (the socket) until Chrome closes the connection.
pub async fn run_host() -> anyhow::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let path = socket_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
        chrome::private(dir);
    }
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path)?;
    let ours = std::fs::metadata(&path).map(|m| m.ino()).ok();

    let (to_chrome, mut outbox) = mpsc::unbounded_channel::<Value>();
    tokio::spawn(async move {
        let mut out = tokio::io::stdout();
        while let Some(m) = outbox.recv().await {
            if out.write_all(&frame(&m)).await.is_err() || out.flush().await.is_err() {
                break;
            }
        }
    });
    let waiters: Waiters = Arc::default();
    let hello: Arc<Mutex<Value>> = Arc::default();
    let next = Arc::new(AtomicU64::new(1));
    let last_active = Arc::new(Mutex::new(Instant::now()));
    // A Chrome the app opened: minimized at once, closed again when idle. Only
    // just after it opened: a host started later (the extension reloaded after an
    // update) must not minimize windows the user may be using by then.
    // Closing it is for this host only: one started later doesn't know what the
    // user did before it (the extension forgets on reload), so it leaves Chrome be.
    let marker = std::fs::read_to_string(started_marker()).unwrap_or_default();
    let marker_age = std::fs::metadata(started_marker())
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok());
    let adopt = started_by_app(&marker, std::os::unix::process::parent_id())
        && marker_age.is_some_and(|a| a < Duration::from_secs(60));
    let mut idle_quit = adopt.then(|| IdleQuit::new(idle_limit()));
    if adopt {
        let _ = to_chrome.send(json!({ "type": "adopt" }));
    }
    // On KDE, KWin keeps the page windows minimized (Chrome can't on Wayland).
    let chrome_pid = std::os::unix::process::parent_id();
    // Named for this host too: one exiting while the next starts (the extension
    // reloading) must not unload the next one's script.
    let script = format!("llama-code-{chrome_pid}-{}", std::process::id());
    let scripts_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    {
        let (name, dir) = (script.clone(), scripts_dir.clone());
        tokio::task::spawn_blocking(move || {
            kwin::run_script(&dir, &name, &kwin::keep_minimized_script(chrome_pid, adopt))
        });
    }
    let mut from_chrome = {
        let (waiters, hello) = (waiters.clone(), hello.clone());
        let scripts_dir_for_raise = path.parent().map(Path::to_path_buf).unwrap_or_default();
        tokio::spawn(async move {
            let mut stdin = tokio::io::stdin();
            while let Ok(Some(mut m)) = read_frame(&mut stdin).await {
                if m["type"] == "hello" {
                    *hello.lock().unwrap() = m;
                    continue;
                }
                // A page window with a bot check that wants the user: up with it.
                if m["type"] == "raise" {
                    let title = m["title"].as_str().unwrap_or("").to_string();
                    let (dir, pid) = (scripts_dir_for_raise.clone(), std::os::unix::process::parent_id());
                    if !title.is_empty() {
                        tokio::task::spawn_blocking(move || {
                            kwin::run_once(&dir, &format!("llama-code-raise-{pid}"), &kwin::raise_script(pid, &title))
                        });
                    }
                    continue;
                }
                let Some(id) = m["id"].as_u64() else { continue };
                let waiter = waiters.lock().unwrap().remove(&id);
                if let Some((client, their_id)) = waiter {
                    m["id"] = their_id;
                    let _ = client.send(m);
                }
            }
        })
    };
    let mut tick = tokio::time::interval(idle_limit().div_f32(2.0).clamp(Duration::from_secs(1), Duration::from_secs(30)));
    loop {
        tokio::select! {
            _ = &mut from_chrome => break,
            conn = listener.accept() => {
                if let Ok((stream, _)) = conn {
                    tokio::spawn(serve_client(stream, to_chrome.clone(), waiters.clone(), hello.clone(), next.clone(), last_active.clone()));
                }
            }
            _ = tick.tick(), if idle_quit.is_some() => {
                let busy = !waiters.lock().unwrap().is_empty();
                if busy {
                    *last_active.lock().unwrap() = Instant::now();
                }
                let idle = last_active.lock().unwrap().elapsed();
                if idle_quit.as_ref().is_some_and(|q| q.due(idle)) {
                    let used = ask(&to_chrome, &waiters, &next, json!({ "type": "used" })).await;
                    match used.and_then(|v| v["used"].as_bool()) {
                        // Nobody used this Chrome: close it as a user would (SIGTERM).
                        Some(false) => {
                            let _ = std::fs::remove_file(started_marker());
                            unsafe {
                                libc::kill(std::os::unix::process::parent_id() as i32, libc::SIGTERM);
                            }
                            idle_quit = None;
                        }
                        // The user opened or focused a window of their own: it's theirs now.
                        Some(true) => {
                            let _ = std::fs::remove_file(started_marker());
                            idle_quit = None;
                        }
                        None => {}
                    }
                }
            }
        }
    }
    let _ = tokio::task::spawn_blocking(move || kwin::stop_script(&scripts_dir, &script)).await;
    // Chrome closed the connection (it quit, or the extension reloaded). A new
    // host may already have taken the socket's place.
    if std::fs::metadata(&path).map(|m| m.ino()).ok() == ours {
        let _ = std::fs::remove_file(&path);
    }
    Ok(())
}

/// When the host quits the Chrome the app started.
struct IdleQuit {
    limit: Duration,
}

impl IdleQuit {
    fn new(limit: Duration) -> Self {
        Self { limit }
    }

    fn due(&self, idle: Duration) -> bool {
        idle >= self.limit
    }
}

/// How long a Chrome the app started stays without pages to load
/// (`LLAMA_CODE_CHROME_IDLE_SECS`; 5 minutes).
fn idle_limit() -> Duration {
    let secs = std::env::var("LLAMA_CODE_CHROME_IDLE_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);
    Duration::from_secs(secs)
}

/// Did the app open this Chrome? The marker holds the process id it started.
pub fn started_by_app(marker: &str, chrome_pid: u32) -> bool {
    marker.trim().parse::<u32>().is_ok_and(|pid| pid == chrome_pid)
}

/// Ask the extension something from the host itself.
async fn ask(to_chrome: &mpsc::UnboundedSender<Value>, waiters: &Waiters, next: &AtomicU64, mut msg: Value) -> Option<Value> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let id = next.fetch_add(1, Ordering::SeqCst);
    waiters.lock().unwrap().insert(id, (tx, json!(id)));
    msg["id"] = json!(id);
    to_chrome.send(msg).ok()?;
    let answer = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.ok().flatten();
    waiters.lock().unwrap().remove(&id);
    answer
}

async fn serve_client(
    stream: UnixStream,
    to_chrome: mpsc::UnboundedSender<Value>,
    waiters: Waiters,
    hello: Arc<Mutex<Value>>,
    next: Arc<AtomicU64>,
    last_active: Arc<Mutex<Instant>>,
) {
    let (read, mut write) = stream.into_split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    tokio::spawn(async move {
        while let Some(m) = rx.recv().await {
            let mut line = m.to_string();
            line.push('\n');
            if write.write_all(line.as_bytes()).await.is_err() {
                break;
            }
        }
    });
    let mut lines = BufReader::new(read).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(mut req) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let their_id = req["id"].clone();
        if req["type"] == "status" {
            let h = hello.lock().unwrap().clone();
            let _ = tx.send(json!({ "id": their_id, "ok": true, "version": h["version"], "userAgent": h["userAgent"] }));
            continue;
        }
        *last_active.lock().unwrap() = Instant::now();
        let id = next.fetch_add(1, Ordering::SeqCst);
        waiters.lock().unwrap().insert(id, (tx.clone(), their_id));
        req["id"] = json!(id);
        if to_chrome.send(req).is_err() {
            break;
        }
    }
}

// ---------------------------------------------------------------- the app's side

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The user's Chrome can't be reached; why, in words for the model and the user.
    NotConnected(String),
    Failed(String),
}

/// Why the user's Chrome isn't connected.
fn not_connected() -> Error {
    Error::NotConnected(if !is_set_up() {
        "the Llama Code extension isn't set up".into()
    } else if !chrome_running(user_data().as_deref()) {
        "Chrome isn't running".into()
    } else {
        "the Llama Code extension isn't loaded in Chrome".into()
    })
}

/// Is the user's Chrome running (on `user_data`, or Chrome's default profile)?
fn chrome_running(user_data: Option<&Path>) -> bool {
    running_chrome(user_data).is_some()
}

/// The process id of the user's Chrome, if it is running.
fn running_chrome(user_data: Option<&Path>) -> Option<u32> {
    std::fs::read_dir("/proc").ok()?.flatten().find_map(|p| {
        let pid = p.file_name().to_str()?.parse().ok()?;
        let comm = std::fs::read_to_string(p.path().join("comm")).unwrap_or_default();
        let cmd = std::fs::read(p.path().join("cmdline")).unwrap_or_default();
        is_users_browser(comm.trim(), &String::from_utf8_lossy(&cmd), user_data).then_some(pid)
    })
}

/// A Chrome browser process (not a helper, not headless) on the user's profile:
/// `user_data`, or none named (Chrome's default; the app's own Chrome names its
/// folder).
pub fn is_users_browser(comm: &str, cmdline: &str, user_data: Option<&Path>) -> bool {
    if !matches!(comm, "chrome" | "chromium" | "brave" | "msedge") {
        return false;
    }
    let args: Vec<&str> = cmdline.split('\0').filter(|a| !a.is_empty()).collect();
    // No command line: a Chrome process that has exited but not been collected
    // yet (a zombie keeps its name), not a running browser.
    if args.is_empty() || args.iter().any(|a| a.starts_with("--type=") || a.starts_with("--headless")) {
        return false;
    }
    let dir = args.iter().find_map(|a| a.strip_prefix("--user-data-dir="));
    match (dir, user_data) {
        (None, None) => true,
        (Some(d), Some(want)) => Path::new(d) == want,
        _ => false,
    }
}

async fn request(req: Value, timeout: Duration) -> Result<Value, Error> {
    let stream = match tokio::time::timeout(Duration::from_secs(2), UnixStream::connect(socket_path())).await {
        Ok(Ok(s)) => s,
        _ => return Err(not_connected()),
    };
    let (read, mut write) = stream.into_split();
    let mut line = req.to_string();
    line.push('\n');
    write.write_all(line.as_bytes()).await.map_err(|_| not_connected())?;
    let mut lines = BufReader::new(read).lines();
    let answer = tokio::time::timeout(timeout, async {
        while let Ok(Some(l)) = lines.next_line().await {
            if let Ok(v) = serde_json::from_str::<Value>(&l)
                && v["id"] == req["id"]
            {
                return Some(v);
            }
        }
        None
    })
    .await;
    match answer {
        Ok(Some(v)) => Ok(v),
        Ok(None) => Err(Error::Failed("your Chrome closed the connection".into())),
        Err(_) => Err(Error::Failed("your Chrome didn't answer in time".into())),
    }
}

/// The connected extension.
#[derive(Debug, Clone, PartialEq)]
pub struct Status {
    pub version: String,
    pub user_agent: String,
}

pub async fn status() -> Result<Status, Error> {
    let v = request(json!({ "id": 1, "type": "status" }), Duration::from_secs(5)).await?;
    Ok(Status {
        version: v["version"].as_str().unwrap_or("").to_string(),
        user_agent: v["userAgent"].as_str().unwrap_or("").to_string(),
    })
}

/// Chrome's version from its user agent ("158.0.0.0").
pub fn chrome_version(user_agent: &str) -> Option<&str> {
    user_agent
        .split_whitespace()
        .find_map(|w| w.strip_prefix("Chrome/"))
}

/// The host whose extension was last found running this app's code, by its
/// socket's inode: each host binds a socket of its own, so a Chrome opened again
/// (or an extension that reloaded) is checked again.
static CHECKED_HOST: AtomicU64 = AtomicU64::new(0);

/// Which host listens on the socket now (0: none).
fn host_id() -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(socket_path()).map(|m| m.ino()).unwrap_or(0)
}

/// What the app did about opening Chrome, and why, on stderr (the journal for
/// the app started from the menu): the only trace once the chat is gone.
fn log(what: &str) {
    eprintln!("your chrome: {what}");
}

/// The version of the code the extension runs, asked of the code itself: Chrome
/// can go on running an older copy after the files were updated (it reads the
/// new manifest at start but keeps the code), and older code doesn't say.
async fn running_code() -> Result<String, Error> {
    let v = request(json!({ "id": 1, "type": "ping" }), Duration::from_secs(5)).await?;
    Ok(v["code"].as_str().unwrap_or("").to_string())
}

/// Make sure the extension is connected and the code it runs in Chrome is the
/// one this app ships (its files were rewritten on update; Chrome loads them when
/// it reloads).
async fn ensure_current() -> Result<(), Error> {
    // Connected? Asked of the host itself (no trip to Chrome), every time: Chrome
    // may have closed since the last page (the user closed it, or the idle close).
    status().await?;
    let host = host_id();
    if host != 0 && CHECKED_HOST.load(Ordering::SeqCst) == host {
        return Ok(());
    }
    if running_code().await? != version() {
        let _ = request(json!({ "id": 1, "type": "reload" }), Duration::from_secs(5)).await;
        let t = Instant::now();
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if running_code().await.is_ok_and(|c| c == version()) {
                break;
            }
            if t.elapsed() > Duration::from_secs(20) {
                return Err(Error::Failed(
                    "the Llama Code extension didn't come back after being updated; reload it in chrome://extensions".into(),
                ));
            }
        }
    }
    CHECKED_HOST.store(host_id(), Ordering::SeqCst);
    Ok(())
}

/// Serializes opening Chrome (pages load in parallel).
static STARTING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
/// How long Chrome gets to start and the extension to connect.
const START_WAIT: Duration = Duration::from_secs(15);
/// After the extension didn't connect in a Chrome the app opened, how long until
/// the app tries again.
const RETRY_AFTER: Duration = Duration::from_secs(10 * 60);

/// Connected to the extension, opening Chrome (minimized) if it isn't running.
async fn connect() -> Result<(), Error> {
    // Since the Chrome the app opened last didn't connect, if that was lately.
    let failed_ago = std::fs::metadata(start_failed_marker())
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .filter(|age| *age < RETRY_AFTER);
    match ensure_current().await {
        Err(Error::NotConnected(_)) if is_set_up() && failed_ago.is_none() => {}
        Err(Error::NotConnected(why)) if let Some(ago) = failed_ago.filter(|_| is_set_up()) => {
            let (ago, left) = (ago.as_secs().div_ceil(60), (RETRY_AFTER - ago).as_secs().div_ceil(60));
            log(&format!(
                "not opening Chrome ({why}): the one opened {ago} min ago didn't connect; next try in {left} min"
            ));
            return Err(Error::NotConnected(format!(
                "{why}; the app opened Chrome {ago} min ago but the Llama Code extension didn't connect, so it tries again in {left} min (is the extension loaded in chrome://extensions?)"
            )));
        }
        other => return other,
    }
    let _one = STARTING.lock().await;
    if status().await.is_ok() {
        return ensure_current().await;
    }
    if let Some(pid) = running_chrome(user_data().as_deref()) {
        log(&format!(
            "not opening Chrome: it is running (process {pid}), but the Llama Code extension isn't connected"
        ));
        return Err(not_connected());
    }
    let mut child = start_chrome().inspect_err(|e| log(&format!("opening Chrome failed: {e:?}")))?;
    log(&format!("opened Chrome (process {})", child.id()));
    let t = Instant::now();
    while t.elapsed() < START_WAIT {
        tokio::time::sleep(Duration::from_millis(300)).await;
        if status().await.is_ok() {
            log(&format!("the extension connected after {:.1} s", t.elapsed().as_secs_f32()));
            reap(child);
            return ensure_current().await;
        }
        if matches!(child.try_wait(), Ok(Some(_))) {
            log(&format!("Chrome exited after {:.1} s, before the extension connected", t.elapsed().as_secs_f32()));
            break;
        }
    }
    if t.elapsed() >= START_WAIT {
        log(&format!(
            "the extension didn't connect within {} s; closing Chrome, next try in {} min",
            START_WAIT.as_secs(),
            RETRY_AFTER.as_secs() / 60
        ));
    }
    // The extension isn't loaded in this Chrome: close it again (the app just
    // opened it), and wait until it is gone so the next page doesn't find it.
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    let t = Instant::now();
    while matches!(child.try_wait(), Ok(None)) && t.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    reap(child);
    let _ = std::fs::remove_file(started_marker());
    let _ = std::fs::write(start_failed_marker(), "");
    Err(Error::NotConnected(
        "Chrome was opened, but the Llama Code extension didn't connect (is it loaded in chrome://extensions?)".into(),
    ))
}

/// Open the user's Chrome the normal way (its window is minimized once the
/// extension connects). It is the user's browser, not a child of the app: its
/// own session, and it outlives the app. Records its process id for the host.
fn start_chrome() -> Result<std::process::Child, Error> {
    use std::os::unix::process::CommandExt;
    let install = chrome::find().ok_or_else(|| Error::NotConnected("no Chrome is installed".into()))?;
    let mut cmd = std::process::Command::new(&install.exe);
    if let Some(dir) = user_data() {
        cmd.arg(format!("--user-data-dir={}", dir.display()));
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // SAFETY: setsid is async-signal-safe.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let child = cmd
        .spawn()
        .map_err(|e| Error::NotConnected(format!("opening Chrome failed: {e}")))?;
    if let Some(dir) = started_marker().parent() {
        let _ = std::fs::create_dir_all(dir);
        chrome::private(dir);
    }
    let _ = std::fs::write(started_marker(), child.id().to_string());
    Ok(child)
}

/// Collect the exit status when it comes (no zombie while the app runs).
fn reap(mut child: std::process::Child) {
    std::thread::spawn(move || {
        let _ = child.wait();
    });
}

/// Load `url` in the user's Chrome and return the page once it has settled.
pub async fn load(url: &str) -> Result<Rendered, Error> {
    connect().await?;
    let v = request(
        json!({
            "id": 1,
            "type": "load",
            "url": url,
            "timeoutMs": 30_000,
            "checkMs": chrome::CHECK_TIMEOUT.as_millis() as u64,
            "settleMs": 4_000,
        }),
        // The extension waits longer when a bot check brings its window up.
        Duration::from_secs(70),
    )
    .await?;
    if v["ok"] != true {
        return Err(Error::Failed(format!(
            "in your Chrome: {}",
            v["error"].as_str().unwrap_or("it failed")
        )));
    }
    let get = |k: &str| v[k].as_str().unwrap_or("").to_string();
    Ok(Rendered {
        url: get("url"),
        status: v["status"].as_u64().unwrap_or(0) as u16,
        content_type: get("type"),
        title: get("title"),
        html: get("html"),
        text: get("text"),
        challenge: v["challenge"].as_bool().unwrap_or(false),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    #[test]
    fn extension_id_comes_from_its_key() {
        use base64::Engine;
        let m: Value = serde_json::from_str(MANIFEST).unwrap();
        let der = base64::engine::general_purpose::STANDARD
            .decode(m["key"].as_str().unwrap())
            .unwrap();
        let hash = sha2::Sha256::digest(&der);
        let id: String = hash[..16]
            .iter()
            .flat_map(|b| [b >> 4, b & 15])
            .map(|n| (b'a' + n) as char)
            .collect();
        assert_eq!(id, EXTENSION_ID);
        assert_eq!(m["manifest_version"], 3);
        assert_eq!(version(), m["version"].as_str().unwrap());
        // The code says its own version, which must be the manifest's.
        assert!(BACKGROUND.contains(&format!("const CODE = '{}';", version())), "bump CODE in background.js with the manifest version");
    }

    #[test]
    fn host_manifest_admits_only_the_extension() {
        let m = host_manifest_json(Path::new("/x/native-host"));
        assert_eq!(m["name"], HOST_NAME);
        assert_eq!(m["path"], "/x/native-host");
        assert_eq!(m["type"], "stdio");
        assert_eq!(m["allowed_origins"], json!([format!("chrome-extension://{EXTENSION_ID}/")]));
        // The extension connects to this name.
        assert!(BACKGROUND.contains(&format!("'{HOST_NAME}'")));
        // Page windows open on the page KWin knows them by.
        assert!(BACKGROUND.contains("getURL('page.html')"));
        assert!(PAGE.contains(&format!("<title>{}</title>", kwin::PAGE_TITLE)));
    }

    #[tokio::test]
    async fn frames_round_trip() {
        let msgs = [json!({"id": 1, "type": "load", "url": "https://é.example/"}), json!({"html": "x".repeat(100_000)})];
        let mut bytes = Vec::new();
        for m in &msgs {
            bytes.extend(frame(m));
        }
        assert_eq!(&bytes[..4], &(msgs[0].to_string().len() as u32).to_ne_bytes());
        let mut r = &bytes[..];
        for m in &msgs {
            assert_eq!(read_frame(&mut r).await.unwrap().as_ref(), Some(m));
        }
        assert_eq!(read_frame(&mut r).await.unwrap(), None);
    }

    #[test]
    fn whose_chrome_is_running() {
        let users = "/opt/google/chrome/chrome\0--enable-features=X\0";
        assert!(is_users_browser("chrome", users, None));
        // Helpers, headless Chromes and other profiles are not the user's browser.
        assert!(!is_users_browser("chrome", "/opt/google/chrome/chrome\0--type=renderer\0", None));
        assert!(!is_users_browser("chrome", "/opt/google/chrome/chrome\0--headless=new\0--user-data-dir=/x\0", None));
        assert!(!is_users_browser("chrome", "/opt/google/chrome/chrome\0--user-data-dir=/data/browser/separate\0", None));
        assert!(!is_users_browser("bash", users, None));
        // A Chrome that exited but wasn't collected yet: its name, no command line.
        assert!(!is_users_browser("chrome", "", None));
        // A test's throwaway profile.
        let t = "/opt/google/chrome/chrome\0--user-data-dir=/tmp/t/chrome-user\0";
        assert!(is_users_browser("chrome", t, Some(Path::new("/tmp/t/chrome-user"))));
        assert!(!is_users_browser("chrome", users, Some(Path::new("/tmp/t/chrome-user"))));
    }

    #[test]
    fn a_chrome_the_app_opened_is_closed_when_idle() {
        assert!(started_by_app("4242\n", 4242));
        assert!(!started_by_app("4242", 4243));
        assert!(!started_by_app("", 4242));
        let q = IdleQuit::new(Duration::from_secs(300));
        assert!(!q.due(Duration::from_secs(299)));
        assert!(q.due(Duration::from_secs(300)));
    }

    #[test]
    fn chrome_version_from_user_agent() {
        let ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36";
        assert_eq!(chrome_version(ua), Some("158.0.0.0"));
        assert_eq!(chrome_version("curl/8"), None);
    }
}
