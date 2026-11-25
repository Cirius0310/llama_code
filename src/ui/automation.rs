//! Opt-in test automation bridge.
//!
//! When `LLAMA_CODE_AUTOMATION_PORT` is set, a tiny HTTP server on 127.0.0.1 lets
//! integration tests query the UI:
//!   POST /eval    body = JavaScript (runs in the webview; `return` a JSON value)
//!   POST /window  body = state | restore | unmaximize
//!   POST /renders body = "" | reset   (render counts of instrumented views)
//!   POST /present                     (frames the compositor put on screen since last time)
//!   POST /wheel   body = "secs step [flip]"  (scroll like a smooth wheel, inside the app)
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

/// Frames the compositor reported on screen since the last call, as
/// [vblank counter, time ns, refresh ns, flags, commit time ns], and how many it
/// discarded.
fn present() -> Value {
    let (frames, discarded) = super::presentation::take();
    let frames: Vec<Value> = frames
        .iter()
        .map(|p| json!([p.seq, p.ns, p.refresh, p.flags, p.committed]))
        .collect();
    json!({ "ok": { "presented": frames, "discarded": discarded } })
}

enum Request {
    Eval(String),
    Window(String),
    Wheel(String),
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
                    Request::Wheel(args) => {
                        let mut it = args.split_whitespace().map(|v| v.parse::<f64>().ok());
                        let secs = it.next().flatten().unwrap_or(5.0);
                        let step = it.next().flatten().unwrap_or(0.25);
                        let flip = it.next().flatten().unwrap_or(2.0);
                        use dioxus::desktop::wry::WebViewExtUnix;
                        use gtk::prelude::*;
                        let widget: gtk::Widget = window.webview.webview().upcast();
                        json!({ "ok": wheel(&widget, secs, step, flip) })
                    }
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

/// Scroll the page for `secs` like a high-resolution wheel or touchpad: smooth
/// GDK scroll events of `step` wheel clicks every 8 ms, delivered to the webview
/// inside this process (the path real input takes, without touching the desktop).
/// The direction reverses every `flip` seconds. Returns at once.
fn wheel(webview: &gtk::Widget, secs: f64, step: f64, flip: f64) -> bool {
    use gtk::prelude::*;
    let Some(win) = webview.window() else {
        return false;
    };
    let alloc = webview.allocation();
    // Over the transcript (right of the sidebar), in the event window's coordinates.
    let (mut x, mut y) = (alloc.width() as f64 * 0.6, alloc.height() as f64 * 0.5);
    if !webview.has_window() {
        x += alloc.x() as f64;
        y += alloc.y() as f64;
    }
    let device = win.display().default_seat().and_then(|s| s.pointer());
    let start = std::time::Instant::now();
    glib::timeout_add_local(std::time::Duration::from_millis(8), move || {
        let t = start.elapsed().as_secs_f64();
        if t > secs {
            return glib::ControlFlow::Break;
        }
        let dy = if ((t / flip.max(0.1)) as u64).is_multiple_of(2) { step } else { -step };
        use glib::translate::ToGlibPtr;
        // SAFETY: a scroll event built like GDK's own, freed after delivery
        // (gdk_event_free drops the window reference taken here).
        unsafe {
            let ev = gdk::ffi::gdk_event_new(gdk::ffi::GDK_SCROLL);
            let s = &mut *(ev as *mut gdk::ffi::GdkEventScroll);
            s.window = glib::gobject_ffi::g_object_ref(win.as_ptr().cast()).cast();
            s.send_event = 0;
            s.time = (super::vblank::monotonic_ns() / 1_000_000) as u32;
            s.x = x;
            s.y = y;
            s.x_root = x;
            s.y_root = y;
            s.state = 0;
            s.direction = gdk::ffi::GDK_SCROLL_SMOOTH;
            s.delta_x = 0.0;
            s.delta_y = dy;
            s.is_stop = 0;
            if let Some(d) = &device {
                gdk::ffi::gdk_event_set_device(ev, d.to_glib_none().0);
                gdk::ffi::gdk_event_set_source_device(ev, d.to_glib_none().0);
            }
            gtk::ffi::gtk_main_do_event(ev);
            gdk::ffi::gdk_event_free(ev);
        }
        glib::ControlFlow::Continue
    });
    true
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
                "/wheel" => Request::Wheel(body),
                "/renders" => {
                    let _ = respond(&mut sock, 200, &renders(&body)).await;
                    return;
                }
                "/trace" => {
                    let t: Vec<Value> = super::presentation::take_trace()
                        .into_iter()
                        .map(|(ns, k)| json!([ns, (k as char).to_string()]))
                        .collect();
                    let _ = respond(&mut sock, 200, &json!({ "ok": t })).await;
                    return;
                }
                "/present" => {
                    let _ = respond(&mut sock, 200, &present()).await;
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
