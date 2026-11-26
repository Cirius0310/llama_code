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

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

use super::chrome::{self, Rendered};

pub const HOST_NAME: &str = "com.llama_code.browser";
/// Fixed by the public key in the extension's manifest.
pub const EXTENSION_ID: &str = "epgljopfbmecbooldgjbfnknbkkoepja";

const MANIFEST: &str = include_str!("../../assets/chrome-extension/manifest.json");
const BACKGROUND: &str = include_str!("../../assets/chrome-extension/background.js");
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
    let mut from_chrome = {
        let (waiters, hello) = (waiters.clone(), hello.clone());
        tokio::spawn(async move {
            let mut stdin = tokio::io::stdin();
            while let Ok(Some(mut m)) = read_frame(&mut stdin).await {
                if m["type"] == "hello" {
                    *hello.lock().unwrap() = m;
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
    loop {
        tokio::select! {
            _ = &mut from_chrome => break,
            conn = listener.accept() => {
                if let Ok((stream, _)) = conn {
                    tokio::spawn(serve_client(stream, to_chrome.clone(), waiters.clone(), hello.clone(), next.clone()));
                }
            }
        }
    }
    // Chrome closed the connection (it quit, or the extension reloaded). A new
    // host may already have taken the socket's place.
    if std::fs::metadata(&path).map(|m| m.ino()).ok() == ours {
        let _ = std::fs::remove_file(&path);
    }
    Ok(())
}

async fn serve_client(
    stream: UnixStream,
    to_chrome: mpsc::UnboundedSender<Value>,
    waiters: Waiters,
    hello: Arc<Mutex<Value>>,
    next: Arc<AtomicU64>,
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
    } else if !chrome_running() {
        "Chrome isn't running".into()
    } else {
        "the Llama Code extension isn't loaded in Chrome".into()
    })
}

/// Is the user's Chrome running (a browser process that isn't headless)?
fn chrome_running() -> bool {
    let Ok(procs) = std::fs::read_dir("/proc") else {
        return false;
    };
    procs.flatten().any(|p| {
        let comm = std::fs::read_to_string(p.path().join("comm")).unwrap_or_default();
        if !matches!(comm.trim(), "chrome" | "chromium" | "brave" | "msedge") {
            return false;
        }
        let cmd = std::fs::read(p.path().join("cmdline")).unwrap_or_default();
        let cmd = String::from_utf8_lossy(&cmd);
        !cmd.contains("--type=") && !cmd.contains("--headless")
    })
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

static CURRENT: AtomicBool = AtomicBool::new(false);

/// Make sure the extension running in Chrome is the one this app ships (its
/// files were rewritten on update; Chrome loads them when it reloads).
async fn ensure_current() -> Result<(), Error> {
    if CURRENT.load(Ordering::SeqCst) {
        return Ok(());
    }
    if status().await?.version != version() {
        let _ = request(json!({ "id": 1, "type": "reload" }), Duration::from_secs(5)).await;
        let t = Instant::now();
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if status().await.is_ok_and(|s| s.version == version()) {
                break;
            }
            if t.elapsed() > Duration::from_secs(20) {
                return Err(Error::Failed(
                    "the Llama Code extension didn't come back after being updated; reload it in chrome://extensions".into(),
                ));
            }
        }
    }
    CURRENT.store(true, Ordering::SeqCst);
    Ok(())
}

/// Load `url` in the user's Chrome and return the page once it has settled.
pub async fn load(url: &str) -> Result<Rendered, Error> {
    ensure_current().await?;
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
    fn chrome_version_from_user_agent() {
        let ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36";
        assert_eq!(chrome_version(ua), Some("158.0.0.0"));
        assert_eq!(chrome_version("curl/8"), None);
    }
}
