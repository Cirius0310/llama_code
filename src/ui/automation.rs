//! Opt-in test automation bridge.
//!
//! When `LLAMA_CODE_AUTOMATION_PORT` is set, a tiny HTTP server on 127.0.0.1 lets
//! integration tests query the UI:
//!   POST /eval    body = JavaScript (runs in the webview; `return` a JSON value)
//!   POST /window  body = state | restore | unmaximize
//!   POST /renders body = "" | reset   (render counts of instrumented views)
//! It is never started unless that variable is set. With port 0 a free port is
//! used and written to `LLAMA_CODE_AUTOMATION_PORT_FILE`.

use dioxus::desktop::use_window;
use dioxus::prelude::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LLAMA_CODE_AUTOMATION_PORT").is_some())
}

static RENDERS: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

/// Count a render of `view` (only when the automation bridge is on), so tests can
/// check that streaming doesn't re-render the whole transcript.
pub fn count_render(view: &'static str) {
    if enabled() {
        let mut r = RENDERS.lock().unwrap();
        *r.get_or_insert_with(HashMap::new).entry(view).or_default() += 1;
    }
}

fn renders(body: &str) -> Value {
    let mut r = RENDERS.lock().unwrap();
    let out = json!({ "ok": r.clone().unwrap_or_default() });
    if body.trim() == "reset" {
        *r = None;
    }
    out
}

enum Request {
    Eval(String),
    Window(String),
}

type Job = (Request, oneshot::Sender<Value>);

pub fn use_automation() {
    let window = use_window();
    use_hook(move || {
        let Some(port) = std::env::var("LLAMA_CODE_AUTOMATION_PORT")
            .ok()
            .and_then(|p| p.parse::<u16>().ok())
        else {
            return;
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<Job>();
        tokio::spawn(serve(port, tx));
        spawn(async move {
            while let Some((req, reply)) = rx.recv().await {
                let out = match req {
                    Request::Eval(js) => eval_value(&js).await,
                    Request::Window(action) => {
                        let w = &window.window;
                        match action.trim() {
                            "restore" => w.set_minimized(false),
                            "unmaximize" => w.set_maximized(false),
                            _ => {}
                        }
                        let size = w.inner_size();
                        json!({ "ok": {
                            "maximized": w.is_maximized(),
                            "minimized": w.is_minimized(),
                            "visible": w.is_visible(),
                            "width": size.width,
                            "height": size.height,
                        }})
                    }
                };
                let _ = reply.send(out);
            }
        });
    });
}

/// Run `js` (which may `return` a value) and get the result.
///
/// The value comes back over the eval channel and the script waits for an ack:
/// Dioxus frees an eval's Rust side when the webview garbage-collects its JS
/// channel, which can happen before a plain `.await` on the eval reads the result.
async fn eval_value(js: &str) -> Value {
    let script = format!(
        "let __r;
         try {{ __r = {{ ok: await (async function () {{ {js} \n}})() ?? null }}; }}
         catch (e) {{ __r = {{ error: String(e) }}; }}
         dioxus.send(__r);
         await dioxus.recv();"
    );
    let mut ev = document::eval(&script);
    let out = match ev.recv::<Value>().await {
        Ok(v) => v,
        Err(e) => json!({ "error": e.to_string() }),
    };
    let _ = ev.send(true);
    out
}

async fn serve(port: u16, tx: mpsc::UnboundedSender<Job>) {
    let Ok(listener) = TcpListener::bind(("127.0.0.1", port)).await else {
        eprintln!("automation: could not bind 127.0.0.1:{port}");
        return;
    };
    // Port 0 picks a free port; tests read it from this file.
    if let (Ok(file), Ok(addr)) = (
        std::env::var("LLAMA_CODE_AUTOMATION_PORT_FILE"),
        listener.local_addr(),
    ) {
        let tmp = format!("{file}.tmp");
        if std::fs::write(&tmp, addr.port().to_string()).is_ok() {
            let _ = std::fs::rename(&tmp, &file);
        }
    }
    loop {
        let Ok((mut sock, _)) = listener.accept().await else {
            continue;
        };
        let tx = tx.clone();
        tokio::spawn(async move {
            let Some((path, body)) = read_request(&mut sock).await else {
                return;
            };
            let req = match path.as_str() {
                "/eval" => Request::Eval(body),
                "/window" => Request::Window(body),
                "/renders" => {
                    let _ = respond(&mut sock, 200, &renders(&body)).await;
                    return;
                }
                _ => {
                    let _ = respond(&mut sock, 404, &json!({"error": "not found"})).await;
                    return;
                }
            };
            let (rtx, rrx) = oneshot::channel();
            let _ = tx.send((req, rtx));
            let out = rrx.await.unwrap_or_else(|_| json!({"error": "ui gone"}));
            let _ = respond(&mut sock, 200, &out).await;
        });
    }
}

async fn read_request(sock: &mut tokio::net::TcpStream) -> Option<(String, String)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        let n = sock.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() > 1 << 20 {
            return None;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let path = head.split_whitespace().nth(1)?.to_string();
    let len = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())?
        })
        .unwrap_or(0);
    while buf.len() < header_end + len {
        let n = sock.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body =
        String::from_utf8_lossy(&buf[header_end..(header_end + len).min(buf.len())]).to_string();
    Some((path, body))
}

async fn respond(sock: &mut tokio::net::TcpStream, status: u16, v: &Value) -> std::io::Result<()> {
    let body = v.to_string();
    let head = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    sock.write_all(head.as_bytes()).await?;
    sock.write_all(body.as_bytes()).await?;
    sock.shutdown().await
}
