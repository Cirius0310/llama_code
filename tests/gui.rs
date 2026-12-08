//! End-to-end GUI tests.
//!
//! Each test starts the real app in a private Xvfb display with the openbox window
//! manager, drives it with real X input (xdotool / XTEST) and inspects it through the
//! app's automation bridge (`LLAMA_CODE_AUTOMATION_PORT`). Config, sessions and the
//! project live in a temp dir; llama.cpp builds and models are shared with the user's
//! install (the update test deliberately updates the real install).
//!
//! Tests that run the model share one llama-server (`llama_code serve`, reached
//! through `LLAMA_CODE_SERVER_URL`), so the model loads once per run instead of
//! once per test. Tests that use the GPU hold a lock; the others run in parallel.
//!
//! Requirements: Xvfb, openbox, xdotool, ImageMagick `import` (screenshots on failure).
//! Run:
//!   cargo test --test gui -- --ignored --skip update_llama_cpp     # UI tests
//!   cargo test --test gui -- --ignored update                      # llama.cpp update

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard, OnceLock, mpsc};
use std::thread::sleep;
use std::time::{Duration, Instant};

use serde_json::Value;

// ---------------------------------------------------------------- harness

/// Which llama-server a test's app talks to.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Server {
    /// None: the test doesn't run the model (or brings a fake server).
    None,
    /// The llama-server all model tests share (see [`SharedServer`]).
    Shared,
    /// The app starts its own real llama-server, as it does for users. The shared
    /// one is stopped first: two copies of the model don't fit in VRAM.
    Own,
}

#[derive(Clone)]
struct Opts {
    mode: &'static str,
    /// Skip the test when no test model is downloaded.
    with_model: bool,
    server: Server,
    check_updates: bool,
    /// Extra environment variables for the app.
    env: &'static [(&'static str, &'static str)],
    /// Reasoning effort for the test model.
    effort: &'static str,
    /// No settings for the test model in the config: defaults, as after a download.
    fresh_model_settings: bool,
    /// More of the config file (tables such as `[images]`), after the rest.
    config: &'static str,
    /// More top-level config keys (e.g. `model_source = "openrouter"`), before any table.
    top: &'static str,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            mode: "ask",
            with_model: false,
            server: Server::None,
            check_updates: false,
            env: &[],
            effort: "low",
            fresh_model_settings: false,
            config: "",
            top: "",
        }
    }
}

impl Opts {
    /// A test that runs the model on the shared server, in bypass mode.
    fn model() -> Self {
        Opts {
            mode: "bypass",
            with_model: true,
            server: Server::Shared,
            ..Default::default()
        }
    }
}

struct Harness {
    name: String,
    display: String,
    port: u16,
    app: Option<Child>,
    wm: Child,
    xvfb: Child,
    _dir: tempfile::TempDir,
    cfg_file: PathBuf,
    sessions: PathBuf,
    project: PathBuf,
    log: PathBuf,
    model: Option<PathBuf>,
    env: &'static [(&'static str, &'static str)],
    /// The shared server's URL, for `Server::Shared` tests.
    server_url: Option<String>,
    /// When the test got going (after waiting for the GPU).
    started: Instant,
    /// Held while the test uses the GPU (dropped last, after the app).
    _gpu: Option<MutexGuard<'static, Option<SharedServer>>>,
}

/// The model every test that needs one runs: `LLAMA_CODE_TEST_MODEL`, else the
/// smallest downloaded Qwen3.8 27B GGUF (thinking, vision and an MTP head; it
/// follows the tests' instructions reliably).
fn test_model() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LLAMA_CODE_TEST_MODEL").map(PathBuf::from) {
        return p.is_file().then_some(p);
    }
    let models = user_data_dir().join("models");
    std::fs::read_dir(&models)
        .into_iter()
        .flatten()
        .flatten()
        .flat_map(|d| std::fs::read_dir(d.path()).into_iter().flatten().flatten())
        .map(|f| f.path())
        .filter(|p| {
            let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
            n.starts_with("qwen3.8-27b") && n.ends_with(".gguf") && !n.contains("mmproj")
        })
        .min_by_key(|p| p.metadata().map(|m| m.len()).unwrap_or(u64::MAX))
}

/// Settings of the test model in the tests' configs: a 16k context (the
/// compaction tests count on it), q8_0 KV cache, which leaves room for the vision
/// projector on the GPU (~15 of 16 GB; on the CPU each image takes ~13 s),
/// low reasoning effort by default (the template's default thinks at length
/// before every reply), and Qwen3.8's recommended sampling for thinking, or for
/// thinking off.
fn model_section(model: &Path, effort: &str) -> String {
    let key = model.file_stem().unwrap().to_string_lossy();
    let sampling = if effort == "off" {
        "temperature = 0.7\ntop_p = 0.8\ntop_k = 20\nmin_p = 0.0\npresence_penalty = 1.5\nrepeat_penalty = 1.0\n"
    } else {
        "temperature = 1.0\ntop_p = 0.95\ntop_k = 20\nmin_p = 0.0\npresence_penalty = 0.0\nrepeat_penalty = 1.0\n"
    };
    format!(
        "\n[models.{key:?}]\nctx_size = 16384\nkv_cache = \"q8_0\"\nvision = true\nmmproj_on_cpu = false\nmtp = true\neffort = {effort:?}\n\n[models.{key:?}.sampling]\n{sampling}"
    )
}

/// Command line of a running process.
fn cmdline(pid: &str) -> String {
    std::fs::read(format!("/proc/{pid}/cmdline"))
        .map(|b| String::from_utf8_lossy(&b).replace('\0', " "))
        .unwrap_or_default()
}

/// Spawn `cmd` from a thread that lives as long as the test process. Children
/// that ask for SIGKILL when their parent dies (`PR_SET_PDEATHSIG` follows the
/// spawning *thread*, and each test runs on its own) then die with the process.
fn spawn_kept(mut cmd: Command) -> Child {
    type Job = (Command, mpsc::Sender<std::io::Result<Child>>);
    static KEEPER: OnceLock<Mutex<mpsc::Sender<Job>>> = OnceLock::new();
    let keeper = KEEPER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::spawn(move || {
            for (mut cmd, reply) in rx {
                let _ = reply.send(cmd.spawn());
            }
        });
        Mutex::new(tx)
    });
    use std::os::unix::process::CommandExt;
    // SAFETY: prctl is async-signal-safe.
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    let (tx, rx) = mpsc::channel();
    keeper.lock().unwrap().send((cmd, tx)).unwrap();
    rx.recv().unwrap().expect("spawn")
}

/// The llama-server the model tests share, started with `llama_code serve` from a
/// config like the tests' own, so its arguments are the ones the app would use.
/// Its config and log are in `target/tmp/gui-shared-server/`.
struct SharedServer {
    url: String,
    log: PathBuf,
    child: Child,
}

impl SharedServer {
    fn start(model: &Path) -> SharedServer {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gui-shared-server");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.toml"),
            format!(
                "model_path = {:?}\nctx_size = 16384\nn_gpu_layers = -1\n{}",
                model.display().to_string(),
                model_section(model, "low")
            ),
        )
        .unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let log = dir.join("server.log");
        let logf = std::fs::File::create(&log).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_llama_code"));
        cmd.args(["serve", "--port", &port.to_string()])
            .env("LLAMA_CODE_CONFIG_DIR", &dir)
            .stdin(Stdio::null())
            .stdout(logf.try_clone().unwrap())
            .stderr(logf);
        let mut child = spawn_kept(cmd);
        let url = format!("http://127.0.0.1:{port}");
        let t = Instant::now();
        let started = loop {
            if let Ok(Some(status)) = child.try_wait() {
                break Err(format!("exited ({status})"));
            }
            if t.elapsed() > Duration::from_secs(600) {
                break Err("did not load the model within 10 minutes".into());
            }
            if http_get(port, "/health").is_some_and(|r| r.starts_with("HTTP/1.1 200")) {
                break Ok(());
            }
            sleep(Duration::from_millis(200));
        };
        if let Err(e) = started {
            let _ = child.kill();
            let tail: Vec<String> = std::fs::read_to_string(&log)
                .unwrap_or_default()
                .lines()
                .rev()
                .take(25)
                .map(String::from)
                .collect();
            panic!("shared llama-server {e}:\n{}", tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
        }
        eprintln!("shared llama-server ready in {:.1}s", t.elapsed().as_secs_f64());
        SharedServer { url, log, child }
    }
}

impl Drop for SharedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// GPU lock: tests that run a model hold it for their whole run. Holds the shared
/// server while it's up.
static GPU: Mutex<Option<SharedServer>> = Mutex::new(None);

fn lock_gpu() -> MutexGuard<'static, Option<SharedServer>> {
    // A test that failed while holding the lock leaves it poisoned; the server is
    // still usable.
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// GET `path` on 127.0.0.1:`port`; the raw response.
fn http_get(port: u16, path: &str) -> Option<String> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    write!(s, "GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").ok()?;
    let mut resp = String::new();
    s.read_to_string(&mut resp).ok()?;
    Some(resp)
}

fn user_data_dir() -> PathBuf {
    dirs::data_dir().unwrap().join("llama_code")
}

fn installed_sha() -> Option<String> {
    let t = std::fs::read_link(user_data_dir().join("builds/current")).ok()?;
    Some(t.file_name()?.to_string_lossy().to_string())
}

fn remote_sha() -> String {
    let out = Command::new("git")
        .args([
            "ls-remote",
            "https://github.com/ggml-org/llama.cpp",
            "refs/heads/master",
        ])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string()
}

impl Harness {
    fn start(name: &str, opts: Opts) -> Option<Harness> {
        let model = test_model();
        if opts.with_model && model.is_none() {
            eprintln!("skipping {name}: no Qwen3.8 27B model downloaded (or LLAMA_CODE_TEST_MODEL)");
            return None;
        }
        // Take the GPU (waiting for other model tests) before starting anything.
        let (gpu, server_url) = match (opts.server, &model) {
            (Server::Shared, Some(m)) => {
                let mut g = lock_gpu();
                let url = g.get_or_insert_with(|| SharedServer::start(m)).url.clone();
                (Some(g), Some(url))
            }
            (Server::Own, _) => {
                let mut g = lock_gpu();
                *g = None;
                (Some(g), None)
            }
            _ => (None, None),
        };
        let started = Instant::now();
        // Xvfb picks a free display itself and prints its number.
        let mut xvfb = Command::new("Xvfb")
            .args(["-displayfd", "1", "-screen", "0", "1600x1000x24", "-nolisten", "tcp"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("Xvfb (apt install xvfb)");
        let n: u32 = {
            use std::io::BufRead;
            let mut line = String::new();
            std::io::BufReader::new(xvfb.stdout.take().unwrap())
                .read_line(&mut line)
                .unwrap();
            line.trim().parse().expect("Xvfb did not report its display")
        };
        let display = format!(":{n}");
        let wm = Command::new("openbox")
            .env("DISPLAY", &display)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("openbox (apt install openbox)");
        // The window manager is up once it has announced itself on the root window.
        let t = Instant::now();
        loop {
            let out = Command::new("xprop")
                .args(["-root", "_NET_SUPPORTING_WM_CHECK"])
                .env("DISPLAY", &display)
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            if out.contains("window id") {
                break;
            }
            assert!(t.elapsed() < Duration::from_secs(10), "openbox did not start");
            sleep(Duration::from_millis(50));
        }

        let dir = tempfile::tempdir().unwrap();
        let cfg = dir.path().join("cfg");
        let sessions = dir.path().join("sessions");
        let project = dir.path().join("project");
        for d in [&cfg, &sessions, &project] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(
            project.join("calc.py"),
            "def add(a, b):\n    return a - b\n",
        )
        .unwrap();
        let git = |args: &[&str]| {
            Command::new("git")
                .args(args)
                .current_dir(&project)
                .output()
                .unwrap();
        };
        git(&["init", "-q"]);
        git(&["add", "."]);
        git(&[
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "init",
        ]);
        let model_line = match &model {
            Some(m) => format!("model_path = {:?}\n", m.display().to_string()),
            None => String::new(),
        };
        let model_settings = match &model {
            Some(m) if !opts.fresh_model_settings => model_section(m, opts.effort),
            _ => String::new(),
        };
        std::fs::write(
            cfg.join("config.toml"),
            format!(
                "{model_line}ctx_size = 16384\nn_gpu_layers = -1\npermission_mode = \"{}\"\nrecent_projects = [{:?}]\ntheme = \"dark\"\ncheck_updates_on_launch = {}\nweb_browser = \"separate\"\n{}\n{model_settings}\n{}",
                opts.mode,
                project.display().to_string(),
                opts.check_updates,
                opts.top,
                opts.config
            ),
        )
        .unwrap();

        let port = 0;
        let log = dir.path().join("app.log");
        let cfg_file = cfg.join("config.toml");
        let mut h = Harness {
            name: name.into(),
            display,
            port,
            app: None,
            wm,
            xvfb,
            _dir: dir,
            cfg_file,
            sessions,
            project,
            log,
            model: model.clone(),
            env: opts.env,
            server_url,
            started,
            _gpu: gpu,
        };
        h.launch_app();
        Some(h)
    }

    /// The shared llama-server's log (`Server::Shared` tests).
    fn shared_server_log(&self) -> String {
        let g = self._gpu.as_ref().expect("a test on the shared server");
        std::fs::read_to_string(&g.as_ref().expect("shared server running").log).unwrap()
    }

    /// Where the app writes its automation port.
    fn port_file(&self) -> PathBuf {
        self.log.with_file_name("automation-port")
    }

    /// Where WebFetch keeps its browser things in this test: the separate Chrome
    /// and the extension's files, Chrome's native host manifests, the host's socket.
    fn web_env(&self) -> Vec<(&'static str, PathBuf)> {
        let root = self.sessions.parent().unwrap();
        vec![
            ("LLAMA_CODE_BROWSER_DIR", root.join("browser")),
            ("LLAMA_CODE_NATIVE_HOSTS_DIR", root.join("chrome-user/NativeMessagingHosts")),
            ("LLAMA_CODE_CHROME_SOCKET", root.join("chrome.sock")),
            // A Chrome the app starts uses the test's throwaway profile.
            ("LLAMA_CODE_CHROME_USER_DATA", root.join("chrome-user")),
            // Its native host must not script the user's KWin (it shares their D-Bus).
            ("LLAMA_CODE_NO_KWIN", PathBuf::from("1")),
            // WebSearch's fallback engines: nothing listens there unless a test serves them.
            ("LLAMA_CODE_SEARCH_ENGINES_URL", PathBuf::from("http://127.0.0.1:9")),
            // GitHub's API, asked where a missing GitHub file is: the same.
            ("LLAMA_CODE_GITHUB_API_URL", PathBuf::from("http://127.0.0.1:9")),
        ]
    }

    /// The test's Strata folder (`LLAMA_CODE_STRATA_DIR`), empty unless a test installs there.
    fn strata_dir(&self) -> PathBuf {
        self.sessions.parent().unwrap().join("strata")
    }

    /// Run the app's CLI with this test's config, browser folders and display.
    fn cli(&self, args: &[&str]) -> String {
        self.cli_with(args, &[])
    }

    fn cli_with(&self, args: &[&str], env: &[(&str, &str)]) -> String {
        let out = self.cli_command(args, env).output().expect("running llama_code");
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr)
    }

    /// The CLI's command line, with this test's config, browser folders and display.
    fn cli_command(&self, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_llama_code"));
        c.args(args)
            .envs(self.web_env())
            .env("LLAMA_CODE_STRATA_DIR", self.strata_dir())
            .envs(env.iter().copied())
            .env_remove("WAYLAND_DISPLAY")
            .env("DISPLAY", &self.display)
            .env("LLAMA_CODE_CONFIG_DIR", self.cfg_file.parent().unwrap())
            .env("LLAMA_CODE_SESSIONS_DIR", &self.sessions);
        c
    }

    /// The app's command line, with this harness's display, config and sessions.
    fn app_command(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_llama_code"));
        c.current_dir(&self.project)
            .env_remove("WAYLAND_DISPLAY")
            .env("DISPLAY", &self.display)
            .env("GDK_BACKEND", "x11")
            .env("LLAMA_CODE_CONFIG_DIR", self.cfg_file.parent().unwrap())
            .env("LLAMA_CODE_SESSIONS_DIR", &self.sessions)
            // WebFetch's browsers: never the user's Chrome folders or its extension's socket.
            .envs(self.web_env())
            // Strata: a folder of the test's own, never the user's install.
            .env("LLAMA_CODE_STRATA_DIR", self.strata_dir())
            // A free port, written to a file (no race over a port picked here).
            .env("LLAMA_CODE_AUTOMATION_PORT", "0")
            .env("LLAMA_CODE_AUTOMATION_PORT_FILE", self.port_file())
            // The tests were written for a window without a side pane; the app shows
            // Session details in sessions (`session_details_in_sessions` checks it).
            .env("LLAMA_CODE_PANE", "none");
        match &self.server_url {
            Some(url) => c.env("LLAMA_CODE_SERVER_URL", url),
            None => c.env_remove("LLAMA_CODE_SERVER_URL"),
        };
        for (k, v) in self.env {
            c.env(k, v);
        }
        c
    }

    /// Start the app (again) and wait until its UI is up.
    fn launch_app(&mut self) {
        let _ = std::fs::remove_file(self.port_file());
        let logf = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log)
            .unwrap();
        let app = self
            .app_command()
            .stdout(logf.try_clone().unwrap())
            .stderr(logf)
            .spawn()
            .unwrap();
        self.app = Some(app);
        let t = Instant::now();
        self.port = loop {
            if let Some(p) = std::fs::read_to_string(self.port_file())
                .ok()
                .and_then(|p| p.trim().parse().ok())
            {
                break p;
            }
            assert!(
                t.elapsed() < Duration::from_secs(60),
                "automation bridge did not come up"
            );
            sleep(Duration::from_millis(100));
        };
        let h = self;
        while h.post("/window", "state").is_err() {
            assert!(
                t.elapsed() < Duration::from_secs(60),
                "automation bridge did not come up"
            );
            sleep(Duration::from_millis(50));
        }
        h.wait_js("UI rendered", "!!document.querySelector('.titlebar')", 30);
        // Input goes to screen coordinates: wait until the window is mapped and placed.
        while h.wid().is_empty() || h.geometry().2 < 100 {
            assert!(t.elapsed() < Duration::from_secs(30), "window not mapped");
            sleep(Duration::from_millis(50));
        }
    }

    /// Stop the app (like a crash or kill).
    fn stop_app(&mut self) {
        if let Some(mut a) = self.app.take() {
            let _ = a.kill();
            let _ = a.wait();
        }
    }

    // ---- bridge

    fn post(&self, path: &str, body: &str) -> Result<Value, String> {
        let t = Instant::now();
        let r = self.post_inner(path, body);
        if std::env::var_os("LLAMA_CODE_GUI_TRACE").is_some() && t.elapsed() > Duration::from_millis(500) {
            eprintln!("[{}] SLOW post {path} {:.2}s: {}", self.name, t.elapsed().as_secs_f64(), body.chars().take(80).collect::<String>());
        }
        r
    }

    fn post_inner(&self, path: &str, body: &str) -> Result<Value, String> {
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(30))).ok();
        write!(
            s,
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .map_err(|e| e.to_string())?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
        let json = resp.split("\r\n\r\n").nth(1).ok_or("bad response")?;
        let v: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        match v.get("ok") {
            Some(ok) => Ok(ok.clone()),
            None => Err(v.to_string()),
        }
    }

    fn js(&self, code: &str) -> Value {
        self.post("/eval", code)
            .unwrap_or_else(|e| panic!("js failed: {e}\n{code}"))
    }

    fn js_bool(&self, expr: &str) -> bool {
        self.post("/eval", &format!("return !!({expr});"))
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    fn window(&self, action: &str) -> Value {
        self.post("/window", action).expect("window state")
    }

    fn wait_js(&self, what: &str, expr: &str, secs: u64) {
        let t = Instant::now();
        // One round trip per poll: the condition, or the error the app shows.
        let check = format!(
            "try {{ if ({expr}) return true; }} catch (e) {{}}
             return document.querySelector('.error-line')?.textContent ?? false;"
        );
        loop {
            let v = self.post("/eval", &check).unwrap_or(Value::Bool(false));
            if v == Value::Bool(true) {
                if std::env::var_os("LLAMA_CODE_GUI_TRACE").is_some() {
                    eprintln!(
                        "[{}] {:>7.2}s  {what} ({:.2}s)",
                        self.name,
                        self.started.elapsed().as_secs_f64(),
                        t.elapsed().as_secs_f64()
                    );
                }
                break;
            }
            if let Some(err) = v.as_str() {
                let shot = self.screenshot(&format!("error-{}", what.replace(' ', "_")));
                panic!(
                    "[{}] app showed an error while waiting for {what}: {err}\n  screenshot: {}",
                    self.name,
                    shot.display()
                );
            }
            if t.elapsed() > Duration::from_secs(secs) {
                let shot = self.screenshot(&format!("fail-{}", what.replace(' ', "_")));
                panic!(
                    "[{}] timed out after {secs}s waiting for: {what}\n  expr: {expr}\n  screenshot: {}\n  app log: {}",
                    self.name,
                    shot.display(),
                    std::fs::read_to_string(&self.log)
                        .unwrap_or_default()
                        .lines()
                        .rev()
                        .take(15)
                        .collect::<Vec<_>>()
                        .join("\n")
                );
            }
            // UI reactions come within milliseconds; model output takes longer.
            let quick = t.elapsed() < Duration::from_secs(3);
            sleep(Duration::from_millis(if quick { 40 } else { 150 }));
        }
    }

    fn wait_window(&self, what: &str, f: impl Fn(&Value) -> bool, secs: u64) -> Value {
        let t = Instant::now();
        loop {
            let s = self.window("state");
            if f(&s) {
                // Let the window manager finish the transition before the next input.
                sleep(Duration::from_millis(700));
                return s;
            }
            if t.elapsed() > Duration::from_secs(secs) {
                let shot = self.screenshot(&format!("fail-{}", what.replace(' ', "_")));
                panic!(
                    "[{}] timed out waiting for window: {what}; state {s}; screenshot {}",
                    self.name,
                    shot.display()
                );
            }
            sleep(Duration::from_millis(200));
        }
    }

    // ---- X input

    fn xdo(&self, args: &[&str]) -> String {
        let t = Instant::now();
        let out = Command::new("xdotool")
            .env("DISPLAY", &self.display)
            .args(args)
            .output()
            .expect("xdotool");
        if std::env::var_os("LLAMA_CODE_GUI_TRACE").is_some() && t.elapsed() > Duration::from_millis(500) {
            eprintln!("[{}] SLOW xdotool {args:?} {:.2}s", self.name, t.elapsed().as_secs_f64());
        }
        String::from_utf8_lossy(&out.stdout).to_string()
    }

    fn xprop(&self, wid: &str, prop: &str) -> String {
        let out = Command::new("xprop")
            .env("DISPLAY", &self.display)
            .args(["-id", wid, prop])
            .output()
            .expect("xprop (apt install x11-utils)");
        let s = String::from_utf8_lossy(&out.stdout).to_string();
        // Icons are huge; keep the header (which has the size).
        s.chars().take(300).collect()
    }

    fn wid(&self) -> String {
        let pid = self.app.as_ref().unwrap().id().to_string();
        let out = self.xdo(&["search", "--onlyvisible", "--pid", &pid]);
        out.lines().last().unwrap_or("").trim().to_string()
    }

    /// Window position and size (x, y, w, h) as the X server sees it.
    fn geometry(&self) -> (i32, i32, i32, i32) {
        let out = self.xdo(&["getwindowgeometry", "--shell", &self.wid()]);
        let get = |k: &str| {
            out.lines()
                .find_map(|l| l.strip_prefix(&format!("{k}=")))
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0)
        };
        (get("X"), get("Y"), get("WIDTH"), get("HEIGHT"))
    }

    /// Screen point inside the first element matching `sel` (and containing `text`).
    fn point(&self, sel: &str, text: Option<&str>, fx: f64, fy: f64) -> (i32, i32) {
        let code = format!(
            "const els = [...document.querySelectorAll({sel})].filter(e => {text} === null || e.textContent.includes({text}));
             const e = els[0]; if (!e) return null;
             e.scrollIntoView({{block: 'nearest'}});
             const r = e.getBoundingClientRect();
             return [r.left + r.width * {fx}, r.top + r.height * {fy}];",
            sel = serde_json::to_string(sel).unwrap(),
            text = serde_json::to_string(&text).unwrap(),
        );
        // The element may still be rendering after the previous action.
        let t = Instant::now();
        let v = loop {
            let v = self.js(&code);
            if v.is_array() {
                break v;
            }
            if t.elapsed() > Duration::from_secs(5) {
                let shot = self.screenshot("fail-element");
                panic!("[{}] element not found: {sel} {text:?}\n  screenshot: {}", self.name, shot.display());
            }
            sleep(Duration::from_millis(40));
        };
        let arr = v.as_array().unwrap();
        let (x, y, _, _) = self.geometry();
        (
            x + arr[0].as_f64().unwrap() as i32,
            y + arr[1].as_f64().unwrap() as i32,
        )
    }

    /// Like `point` for the element `sel` inside the first `within` whose text
    /// includes `text` (e.g. a button in one message's row).
    fn point_in(&self, within: &str, text: &str, sel: &str) -> (i32, i32) {
        let code = format!(
            "const box = [...document.querySelectorAll({within})].find(e => e.textContent.includes({text}));
             const e = box && box.querySelector({sel}); if (!e) return null;
             e.scrollIntoView({{block: 'nearest'}});
             const r = e.getBoundingClientRect();
             return [r.left + r.width / 2, r.top + r.height / 2];",
            within = serde_json::to_string(within).unwrap(),
            text = serde_json::to_string(text).unwrap(),
            sel = serde_json::to_string(sel).unwrap(),
        );
        let t = Instant::now();
        let v = loop {
            let v = self.js(&code);
            if v.is_array() {
                break v;
            }
            if t.elapsed() > Duration::from_secs(5) {
                let shot = self.screenshot("fail-element");
                panic!("[{}] element not found: {sel} in {within} {text:?}\n  screenshot: {}", self.name, shot.display());
            }
            sleep(Duration::from_millis(40));
        };
        let arr = v.as_array().unwrap();
        let (x, y, _, _) = self.geometry();
        (x + arr[0].as_f64().unwrap() as i32, y + arr[1].as_f64().unwrap() as i32)
    }

    fn move_to(&self, p: (i32, i32)) {
        // `--sync` waits for the pointer to move, so if it is already there it
        // would hang until xdotool gives up (15 s).
        let here = self.xdo(&["getmouselocation", "--shell"]);
        let at = |k: &str| {
            here.lines()
                .find_map(|l| l.strip_prefix(&format!("{k}=")))
                .and_then(|v| v.trim().parse::<i32>().ok())
        };
        if (at("X"), at("Y")) == (Some(p.0), Some(p.1)) {
            return;
        }
        self.xdo(&["mousemove", "--sync", &p.0.to_string(), &p.1.to_string()]);
    }

    fn click_at(&self, p: (i32, i32)) {
        self.move_to(p);
        self.xdo(&["click", "1"]);
        sleep(Duration::from_millis(100));
    }

    fn click(&self, sel: &str) {
        self.click_at(self.point(sel, None, 0.5, 0.5));
    }

    fn click_text(&self, sel: &str, text: &str) {
        self.click_at(self.point(sel, Some(text), 0.5, 0.5));
    }

    /// Press at `from`, move by (dx, dy) in steps, release.
    fn drag(&self, from: (i32, i32), dx: i32, dy: i32) {
        self.move_to(from);
        self.xdo(&["mousedown", "1"]);
        sleep(Duration::from_millis(150));
        let steps = 10;
        for _ in 0..steps {
            self.xdo(&[
                "mousemove_relative",
                "--sync",
                "--",
                &(dx / steps).to_string(),
                &(dy / steps).to_string(),
            ]);
            sleep(Duration::from_millis(30));
        }
        sleep(Duration::from_millis(150));
        self.xdo(&["mouseup", "1"]);
        self.settle();
    }

    /// Wait until the window geometry stops changing (the WM finished moving/resizing).
    fn settle(&self) {
        let t = Instant::now();
        let mut last = self.geometry();
        let mut stable = 0;
        while stable < 3 && t.elapsed() < Duration::from_secs(5) {
            sleep(Duration::from_millis(100));
            let g = self.geometry();
            if g == last {
                stable += 1
            } else {
                stable = 0;
                last = g;
            }
        }
    }

    fn type_text(&self, text: &str) {
        self.xdo(&["type", "--delay", "3", "--", text]);
    }

    /// Type into the terminal pane's prompt once it's back after a command (it
    /// takes focus a moment after the command ends; keys before that are lost).
    fn term_type(&self, text: &str) {
        self.wait_js(
            "terminal prompt focused",
            "document.activeElement?.id === 'term-input' && !document.querySelector('.term-input-row.hidden')",
            10,
        );
        self.type_text(text);
    }

    fn key(&self, k: &str) {
        self.xdo(&["key", k]);
        sleep(Duration::from_millis(60));
    }

    fn screenshot(&self, name: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gui-shots");
        std::fs::create_dir_all(&dir).ok();
        let p = dir.join(format!("{}-{name}.png", self.name));
        Command::new("import")
            .args(["-display", &self.display, "-window", "root"])
            .arg(&p)
            .output()
            .ok();
        p
    }

    /// Type a message and send it; returns once the run started (so a following
    /// `wait_idle` can't see the moment before it).
    fn send_prompt(&self, text: &str) {
        let bubbles = "document.querySelectorAll('.user-bubble').length";
        let before = self.js(&format!("return {bubbles};"));
        self.click(".cmp-input");
        self.type_text(text);
        self.key("Return");
        self.wait_js(
            "message sent",
            &format!(
                "document.getElementById('cmp-input').value === '' && (!!document.querySelector('.cmp-icon.stop') || {bubbles} > {before})"
            ),
            10,
        );
    }

    fn wait_idle(&self, secs: u64) {
        self.wait_js(
            "agent idle",
            "!document.querySelector('.cmp-icon.stop')",
            secs,
        );
    }

    /// llama-server processes started by this app instance.
    fn servers(&self) -> Vec<String> {
        let Some(app) = self.app.as_ref() else {
            return Vec::new();
        };
        let out = Command::new("pgrep")
            .args(["-P", &app.id().to_string(), "-f", "llama-server"])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .map(String::from)
            .collect()
    }

    /// Kill the app the way a crash would and check its llama-server goes with it.
    fn kill_app_and_check_server_exits(&mut self) {
        let servers = self.servers();
        assert!(!servers.is_empty(), "expected a running llama-server child");
        let mut app = self.app.take().unwrap();
        app.kill().unwrap();
        app.wait().unwrap();
        let t = Instant::now();
        loop {
            let alive: Vec<&String> = servers
                .iter()
                .filter(|p| Path::new(&format!("/proc/{p}")).exists())
                .collect();
            if alive.is_empty() {
                break;
            }
            assert!(
                t.elapsed() < Duration::from_secs(10),
                "llama-server {alive:?} outlived the app (orphaned)"
            );
            sleep(Duration::from_millis(100));
        }
    }

    fn app_exited(&mut self, secs: u64) -> bool {
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(secs) {
            if let Some(Ok(Some(_))) = self.app.as_mut().map(|a| a.try_wait()) {
                return true;
            }
            sleep(Duration::from_millis(100));
        }
        false
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        // Its own time: the test runner's includes waiting for the GPU.
        eprintln!("[{}] took {:.1}s", self.name, self.started.elapsed().as_secs_f64());
        if let Some(mut a) = self.app.take() {
            let _ = a.kill();
            let _ = a.wait();
        }
        let _ = self.wm.kill();
        let _ = self.wm.wait();
        let _ = self.xvfb.kill();
        let _ = self.xvfb.wait();
    }
}

fn near(a: i32, b: i32, tol: i32) -> bool {
    (a - b).abs() <= tol
}

// ---------------------------------------------------------------- tests

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn window_drag_resize_and_controls() {
    let mut h = Harness::start("window", Opts::default()).unwrap();
    // The WM picks the initial position; pin it so every edge stays on screen.
    h.xdo(&["windowmove", "--sync", &h.wid(), "0", "0"]);
    h.settle();
    let (x0, y0, w0, h0) = h.geometry();
    assert_eq!((x0, y0), (0, 0), "window could not be placed at the origin");

    // Resize from the bottom-right corner handle (shrink).
    let corner = h.point(".rz-se", None, 0.5, 0.5);
    h.drag(corner, -200, -120);
    let (_, _, w1, h1) = h.geometry();
    assert!(
        near(w0 - w1, 200, 25) && near(h0 - h1, 120, 25),
        "corner resize: {w0}x{h0} -> {w1}x{h1}"
    );
    let st = h.window("state");
    assert!(
        near(st["width"].as_i64().unwrap() as i32, w1, 4),
        "app sees new size: {st}"
    );

    // Drag the window by an empty spot of the title bar.
    let grip = h.point(".tb-main", None, 0.92, 0.5);
    h.drag(grip, 150, 100);
    let (x2, y2, w2, h2) = h.geometry();
    assert!(
        near(x2 - x0, 150, 25) && near(y2 - y0, 100, 25),
        "title-bar drag moved window from ({x0},{y0}) to ({x2},{y2})"
    );
    assert_eq!((w2, h2), (w1, h1), "drag must not resize");

    // Resize from the left edge.
    let left = h.point(".rz-w", None, 0.5, 0.5);
    h.drag(left, 60, 0);
    let (x3, _, w3, _) = h.geometry();
    assert!(
        near(w2 - w3, 60, 20) && x3 > x2,
        "left-edge resize: width {w2} -> {w3}, x {x2} -> {x3}"
    );

    // Maximize / restore with the title-bar button.
    h.click(".win-btn[title=Maximize]");
    h.wait_window("maximized", |s| s["maximized"] == true, 10);
    let (_, _, wm, hm) = h.geometry();
    assert!(wm >= 1590 && hm >= 990, "maximized size {wm}x{hm}");
    h.click(".win-btn[title=Maximize]");
    h.wait_window("unmaximized", |s| s["maximized"] == false, 10);

    // Double-click on the title bar toggles maximize.
    let grip = h.point(".tb-main", None, 0.92, 0.5);
    h.move_to(grip);
    h.xdo(&["click", "--repeat", "2", "--delay", "80", "1"]);
    h.wait_window("maximized by double-click", |s| s["maximized"] == true, 10);
    h.window("unmaximize");
    h.wait_window("unmaximized again", |s| s["maximized"] == false, 10);

    // Minimize, then restore.
    h.click(".win-btn[title=Minimize]");
    h.wait_window(
        "minimized",
        |s| s["minimized"] == true || s["visible"] == false,
        10,
    );
    h.window("restore");
    h.wait_window("restored", |s| s["minimized"] == false, 10);
    sleep(Duration::from_millis(500));

    // Close button quits the app.
    h.click(".win-btn.close");
    assert!(h.app_exited(15), "close button did not quit the app");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn terminal_pane_runs_commands() {
    let h = Harness::start("terminal", Opts::default()).unwrap();
    h.click(".tb-btn[title=Terminal]");
    h.wait_js(
        "terminal pane",
        "!!document.querySelector('.term-input')",
        10,
    );

    h.click(".term-input");
    h.term_type("echo hello-from-terminal");
    h.key("Return");
    h.wait_js(
        "echo output",
        "[...document.querySelectorAll('.term-out')].some(e => e.textContent.trim() === 'hello-from-terminal')",
        20,
    );

    // cwd persists between commands and shows in the prompt.
    h.term_type("mkdir -p subdir && cd subdir");
    h.key("Return");
    h.wait_js(
        "cwd label",
        "document.querySelector('.term-cwd')?.textContent === 'subdir'",
        20,
    );
    h.term_type("pwd");
    h.key("Return");
    h.wait_js(
        "pwd output",
        "[...document.querySelectorAll('.term-out')].some(e => e.textContent.trim().endsWith('/project/subdir'))",
        20,
    );

    // Failing commands are marked as errors.
    h.term_type("ls /definitely-not-here");
    h.key("Return");
    h.wait_js(
        "error output",
        "!!document.querySelector('.term-out.err')",
        20,
    );

    // Output shows while a command runs; the stop button interrupts it.
    h.term_type("echo live-line; sleep 60");
    h.key("Return");
    h.wait_js("running", "!!document.querySelector('.term-running')", 10);
    h.wait_js(
        "live output",
        "[...document.querySelectorAll('.term-out')].some(e => e.textContent.includes('live-line'))",
        10,
    );
    h.screenshot("running");
    h.click(".pane-actions .tb-btn[title=Interrupt]");
    h.wait_js(
        "interrupted",
        "!document.querySelector('.term-running') && document.body.textContent.includes('stopped by the user')",
        15,
    );
    // Ctrl+C stops a command too.
    h.term_type("sleep 61");
    h.key("Return");
    h.wait_js("running again", "!!document.querySelector('.term-running')", 10);
    sleep(Duration::from_millis(400));
    h.key("ctrl+c");
    h.wait_js("ctrl+c stopped it", "!document.querySelector('.term-running')", 15);

    // Up arrow recalls earlier commands.
    h.click(".term-input");
    h.key("Up");
    h.key("Up");
    h.wait_js(
        "history recall",
        "document.querySelector('.term-input').value === 'echo live-line; sleep 60'",
        5,
    );
    h.key("ctrl+a");
    h.key("BackSpace");

    // A command keeps going when another pane is shown meanwhile, and the tab
    // isn't left busy afterwards.
    h.click(".term-input");
    h.term_type("sleep 2; echo after-pane-switch");
    h.key("Return");
    h.wait_js("running before switch", "!!document.querySelector('.term-running')", 10);
    h.click(".tb-btn[title=Changes]");
    h.wait_js("changes pane shown", "!!document.querySelector('.diff-body')", 10);
    sleep(Duration::from_secs(3));
    h.click(".tb-btn[title=Terminal]");
    h.wait_js(
        "output after switching back",
        "[...document.querySelectorAll('.term-out')].some(e => e.textContent.includes('after-pane-switch')) && !document.querySelector('.term-running') && !document.querySelector('.term-input-row.hidden')",
        10,
    );

    // The prompt reads like a shell's.
    assert!(h.js_bool(
        "document.querySelector('.term-input-row .t-path')?.textContent.endsWith('/project/subdir')"
    ));
    h.screenshot("prompt");

    // A second tab has its own directory; closing it goes back to the first.
    h.click(".tb-btn[title='New terminal']");
    h.wait_js("second tab", "document.querySelectorAll('.term-tab').length === 2 && document.querySelectorAll('.term-entry').length === 0", 5);
    h.click(".term-input");
    h.term_type("pwd");
    h.key("Return");
    h.wait_js(
        "fresh tab starts in the project",
        "[...document.querySelectorAll('.term-out')].some(e => e.textContent.trim().endsWith('/project'))",
        20,
    );
    h.click(".term-tab.active .term-tab-x");
    h.wait_js(
        "back to first tab",
        "document.querySelectorAll('.term-tab').length === 1 && document.querySelector('.term-tab .term-cwd').textContent === 'subdir'",
        5,
    );

    h.term_type("clear");
    h.key("Return");
    h.wait_js(
        "cleared",
        "document.querySelectorAll('.term-entry').length === 0",
        10,
    );

    // Quitting the app stops commands that are still running.
    // A duration no other process on the machine is likely to use.
    let secs = 30_000 + std::process::id() % 10_000;
    h.term_type(&format!("sleep {secs}"));
    h.key("Return");
    h.wait_js("sleeping", "!!document.querySelector('.term-running')", 10);
    let pattern = format!("^sleep {secs}$");
    let sleeping = || {
        Command::new("pgrep")
            .args(["-f", &pattern])
            .output()
            .map(|o| !o.stdout.is_empty())
            .unwrap_or(false)
    };
    assert!(sleeping(), "command should be running");
    let mut h = h;
    h.click(".win-btn.close");
    assert!(h.app_exited(15), "close button did not quit the app");
    let t = Instant::now();
    while sleeping() && t.elapsed() < Duration::from_secs(5) {
        sleep(Duration::from_millis(100));
    }
    assert!(!sleeping(), "running command left behind after quitting");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn terminal_runs_interactive_programs() {
    let h = Harness::start("terminal-pty", Opts::default()).unwrap();
    h.click(".tb-btn[title=Terminal]");
    h.wait_js("terminal pane", "!!document.querySelector('.term-input')", 10);
    h.click(".term-input");
    // Run a command and wait until it shows `text` with the keys going to it.
    let run_until = |cmd: &str, what: &str, text: &str| {
        h.term_type(cmd);
        h.key("Return");
        h.wait_js(
            what,
            &format!(
                "document.activeElement?.id === 'term-keys' && (document.querySelector('.term-live')?.textContent ?? '').includes({})",
                serde_json::to_string(text).unwrap()
            ),
            15,
        );
    };
    let finished_with = |what: &str, text: &str| {
        h.wait_js(
            what,
            &format!(
                "!document.querySelector('.term-live') && !document.querySelector('.term-input-row.hidden') && [...document.querySelectorAll('.term-out')].some(e => e.textContent.includes({}))",
                serde_json::to_string(text).unwrap()
            ),
            15,
        );
    };

    // A prompt: the answer typed in the pane reaches the program.
    run_until("read -p 'name? ' n; echo \"hello [$n]\"", "prompt shown", "name? ");
    assert!(h.js_bool("!!document.querySelector('.term-live .term-cursor')"), "cursor after the prompt");
    h.type_text("llama");
    h.key("Return");
    finished_with("answer read", "hello [llama]");

    // A password isn't shown.
    run_until("read -s -p 'secret: ' s; echo; echo \"got ${#s} chars\"", "password prompt", "secret: ");
    h.type_text("hunter2");
    h.key("Return");
    finished_with("password read", "got 7 chars");
    assert!(!h.js_bool("document.querySelector('.term-inner').textContent.includes('hunter2')"));

    // Pasted text (it comes through the key catcher's input event).
    run_until("read -p 'paste? ' p; echo \"pasted [$p]\"", "paste prompt", "paste? ");
    h.js("const t = document.getElementById('term-keys'); t.value = 'from-clipboard\\n'; t.dispatchEvent(new Event('input', {bubbles: true})); return true;");
    finished_with("paste read", "pasted [from-clipboard]");

    // A REPL, ended with Ctrl+D.
    run_until("python3 -q", "python prompt", ">>> ");
    h.type_text("6*7");
    h.key("Return");
    h.wait_js(
        "python answer",
        "(document.querySelector('.term-live')?.textContent ?? '').includes('42')",
        15,
    );
    h.screenshot("repl");
    h.key("ctrl+d");
    finished_with("python ended", "42");

    // An interactive shell inside (job control, its own prompt).
    run_until("PS1='inner$ ' bash --norc --noprofile -i", "inner shell", "inner$ ");
    h.type_text("echo $((20+22))x");
    h.key("Return");
    h.wait_js(
        "inner shell answer",
        "(document.querySelector('.term-live')?.textContent ?? '').includes('42x')",
        15,
    );
    h.type_text("exit");
    h.key("Return");
    finished_with("inner shell ended", "42x");

    // Colors.
    h.term_type("printf '\\e[32mgreen-text\\e[0m plain\\n'");
    h.key("Return");
    h.wait_js(
        "colored output",
        "[...document.querySelectorAll('.term-out span')].some(s => s.textContent === 'green-text' && s.getAttribute('style').includes('--ansi-2'))",
        15,
    );

    // The terminal is as wide as the pane (in characters).
    h.term_type("stty size");
    h.key("Return");
    h.wait_js(
        "size printed",
        "[...document.querySelectorAll('.term-out')].some(e => /^\\d+ \\d+$/.test(e.textContent.trim()))",
        15,
    );
    let size = h.js(
        "const out = [...document.querySelectorAll('.term-out')].map(e => e.textContent.trim()).filter(t => /^\\d+ \\d+$/.test(t)).pop();
         const m = document.getElementById('term-measure').getBoundingClientRect();
         const inner = document.querySelector('.term-inner'); const cs = getComputedStyle(inner);
         const w = inner.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
         return [out, Math.floor(w / (m.width / 10))];",
    );
    let printed: Vec<u64> = size[0].as_str().unwrap().split(' ').map(|n| n.parse().unwrap()).collect();
    assert_eq!(printed[1], size[1].as_u64().unwrap(), "columns: {size}");
    assert!(printed[0] >= 10, "rows: {size}");

    // A full-screen program fills the pane and leaves nothing behind.
    h.term_type("seq 1 500 > nums.txt; less nums.txt; echo after-less");
    h.key("Return");
    h.wait_js(
        "less shown",
        "document.activeElement?.id === 'term-keys' && !!document.querySelector('.term-live.alt') && document.querySelector('.term-live.alt').textContent.includes('12')",
        15,
    );
    // Its rows and the command line above them fit the pane.
    assert!(
        h.js_bool(
            "document.querySelector('.term-live.alt').getBoundingClientRect().height + document.querySelector('.term-live').closest('.term-entry').querySelector('.term-cmd').getBoundingClientRect().height <= document.querySelector('.term-scroll').clientHeight"
        ),
        "full-screen program taller than the pane"
    );
    h.screenshot("less");
    h.key("space");
    h.wait_js(
        "less paged",
        "(document.querySelector('.term-live.alt')?.textContent ?? '').includes(String(document.querySelectorAll('.term-live.alt .term-row').length * 2 - 2))",
        10,
    );
    h.key("q");
    finished_with("less quit", "after-less");
    assert!(!h.js_bool("[...document.querySelectorAll('.term-out')].pop().textContent.includes('\\n12\\n')"), "less's screen left behind");
    h.screenshot("after");

    // A flood of output keeps the end.
    let t = Instant::now();
    h.term_type("seq 1 100000");
    h.key("Return");
    finished_with("flood ended", "\n100000");
    assert!(t.elapsed() < Duration::from_secs(20), "flood took {:?}", t.elapsed());
    assert!(h.js_bool("[...document.querySelectorAll('.term-out')].pop().textContent.trim().endsWith('99999\\n100000')"));
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn navigation_pages_panes_and_menus() {
    let h = Harness::start("navigation", Opts::default()).unwrap();

    // Models page lists the user's model (if one is configured).
    h.click_text(".side-item", "Models");
    h.wait_js(
        "models page",
        "document.querySelector('.page-inner h1')?.textContent === 'Models'",
        10,
    );
    if let Some(m) = h.model.clone() {
        let stem = m.file_stem().unwrap().to_string_lossy().to_string();
        h.wait_js(
            "model listed",
            &format!("[...document.querySelectorAll('#local-models .row')].some(r => r.dataset.name === {:?})", stem),
            15,
        );
    }

    // Settings: theme switch is applied immediately.
    h.click_text(".side-item", "Settings");
    h.wait_js(
        "settings dialog",
        "!!document.querySelector('.settings-modal')",
        10,
    );
    h.click_text(".segmented button", "Light");
    h.wait_js(
        "light theme",
        "!!document.querySelector('.app.theme-light')",
        5,
    );
    h.click_text(".segmented button", "Dark");
    h.wait_js(
        "dark theme",
        "!!document.querySelector('.app.theme-dark')",
        5,
    );
    h.key("Escape");
    h.wait_js(
        "settings closed",
        "!document.querySelector('.settings-modal')",
        5,
    );

    // New session returns to the chat view.
    h.click_text(".side-item", "New");
    h.wait_js("empty chat", "!!document.querySelector('.empty')", 5);

    // App menu opens and Escape closes it.
    h.click(".tb-btn[title=Menu]");
    h.wait_js("menu open", "!!document.querySelector('.menu')", 5);
    h.key("Escape");
    h.wait_js("menu closed", "!document.querySelector('.menu')", 5);

    // Panes. No Session details on the New page (`session_details_in_sessions`).
    assert!(h.js_bool("!document.querySelector(\".tb-btn[title='Session details']\")"));
    h.click(".tb-btn[title=Changes]");
    h.wait_js(
        "diff pane clean",
        "document.querySelector('.pane-empty')?.textContent === 'No changes to show'",
        10,
    );
    std::fs::write(
        h.project.join("calc.py"),
        "def add(a, b):\n    return a + b\n",
    )
    .unwrap();
    h.click(".pane-actions .tb-btn[title=Refresh]");
    h.wait_js("diff shows change", "!!document.querySelector('.diff-file') && document.querySelector('.dl-add')?.textContent.includes('a + b')", 10);
    h.click(".tb-btn[title=Files]");
    h.wait_js(
        "files tree",
        "[...document.querySelectorAll('.tree-row')].some(r => r.textContent.includes('calc.py'))",
        10,
    );
    h.click_text(".tree-row", "calc.py");
    h.wait_js("file viewer", "!!document.querySelector('.code-frame') && document.querySelector('.code-frame').textContent.includes('def add')", 10);
    assert!(h.js_bool("document.querySelector('.file-tab.active')?.textContent.includes('calc.py')"));
    assert!(h.js_bool("document.querySelector('.tree-row.selected')?.textContent.includes('calc.py')"));
    // Markdown renders, with an outline; a second file opens in its own tab.
    std::fs::create_dir_all(h.project.join("docs")).unwrap();
    std::fs::write(
        h.project.join("docs/GUIDE.md"),
        format!("# Guide\n\nIntro.\n\n## Setup\n\n{0}\n\n## Usage\n\nRun `calc`.\n\n{0}\n", "Words. ".repeat(400)),
    )
    .unwrap();
    h.click("#files-filter");
    h.type_text("guide");
    h.wait_js("filter result", "[...document.querySelectorAll('.tree-row.hit')].length === 1", 10);
    h.click(".tree-row.hit");
    h.wait_js("markdown preview", "document.querySelector('.file-md h1')?.textContent === 'Guide'", 10);
    assert!(h.js_bool("document.querySelectorAll('.file-tab').length === 2"));
    assert!(h.js_bool("document.querySelectorAll('.outline-dash').length === 3"));
    h.screenshot("markdown");
    let p = h.point(".outline", None, 0.5, 0.2);
    h.move_to(p);
    h.wait_js("outline list", "getComputedStyle(document.querySelector('.outline-list')).display !== 'none'", 5);
    h.click_text(".outline-item", "Usage");
    h.wait_js(
        "scrolled to heading",
        "(() => { const h = [...document.querySelectorAll('.file-md h2')].find(e => e.textContent === 'Usage'); const c = document.querySelector('.file-content').getBoundingClientRect(); const r = h.getBoundingClientRect(); return r.top >= c.top - 4 && r.top < c.top + 120; })()",
        5,
    );
    h.click(".tb-btn[title='Show source']");
    h.wait_js("markdown source", "document.querySelector('.code-frame')?.textContent.includes('## Setup')", 5);
    // "?" searches file contents.
    h.js("const i = document.getElementById('files-filter'); i.focus(); i.select(); return true;");
    h.type_text("?a + b");
    h.wait_js("content search", "[...document.querySelectorAll('.tree-row.hit')].some(r => r.textContent.includes('calc.py'))", 10);
    h.key("Escape");
    h.wait_js("tree back", "!document.querySelector('.tree-row.hit') && [...document.querySelectorAll('.tree-row')].some(r => r.textContent.includes('docs'))", 5);
    // Closing tabs goes back to the tree alone.
    h.click(".file-tab.active .file-tab-x");
    h.wait_js("one tab left", "document.querySelectorAll('.file-tab').length === 1", 5);
    h.click(".file-tab.active .file-tab-x");
    h.wait_js("tree only", "!document.querySelector('.file-tab') && !!document.querySelector('#files-filter')", 5);
    h.click(".pane-actions .tb-btn[title=Close]");
    h.wait_js("pane closed", "!document.querySelector('.pane')", 5);

    // Sidebar toggle hides and shows the sidebar.
    h.click(".tb-btn[title='Toggle sidebar']");
    h.wait_js("sidebar hidden", "!document.querySelector('.sidebar')", 5);
    h.click(".tb-btn[title='Toggle sidebar']");
    h.wait_js("sidebar shown", "!!document.querySelector('.sidebar')", 5);
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn permission_prompt_allow_and_deny() {
    let Some(h) = Harness::start(
        "permission",
        Opts {
            mode: "ask",
            ..Opts::model()
        },
    ) else {
        return;
    };

    h.send_prompt("Use the Write tool to create a file named allowed.txt containing the word yes. Do nothing else.");
    h.wait_js(
        "permission card for Write",
        "!!document.querySelector('.perm-card')",
        240,
    );
    assert!(
        !h.project.join("allowed.txt").exists(),
        "file written before permission was granted"
    );
    h.click(".perm-card .btn.primary");
    h.wait_idle(240);
    let content = std::fs::read_to_string(h.project.join("allowed.txt"))
        .expect("allowed.txt created after Allow once");
    assert!(content.to_lowercase().contains("yes"));

    h.send_prompt("Use the Bash tool to run exactly this command: touch denied.txt");
    h.wait_js("permission card for Bash", "!!document.querySelector('.perm-card') && document.querySelector('.perm-card').textContent.includes('touch')", 240);
    h.click_text(".perm-actions .btn", "Deny");
    h.wait_js(
        "card dismissed",
        "!document.querySelector('.perm-card')",
        30,
    );
    // The model may retry; deny any further prompts until it stops.
    let t = Instant::now();
    while h.js_bool("!!document.querySelector('.cmp-icon.stop')")
        && t.elapsed() < Duration::from_secs(240)
    {
        if h.js_bool("!!document.querySelector('.perm-card')") {
            h.click_text(".perm-actions .btn", "Deny");
        }
        sleep(Duration::from_millis(500));
    }
    h.wait_idle(60);
    assert!(
        !h.project.join("denied.txt").exists(),
        "denied command still ran"
    );
    h.screenshot("done");
}

/// The model runs a command that asks questions (Bash interactive) and answers
/// them with TaskInput; in ask mode each answer shows the question and what will
/// be typed before it is sent.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn model_answers_prompts() {
    use serde_json::json;
    let (port, seen) = serve_chat(|req, idx| {
        let say = |text: &str| {
            sse(&[
                json!({"choices":[{"delta":{"content": text}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
            ])
        };
        if req.get("tools").is_none() {
            return say("Setup");
        }
        // The task id in the last tool result's note.
        let last_tool = req["messages"]
            .as_array()
            .and_then(|m| m.iter().rev().find(|m| m["role"] == "tool"))
            .and_then(|m| m["content"].as_str())
            .unwrap_or("")
            .to_string();
        let task = last_tool
            .rfind("[Task ")
            .map(|i| last_tool[i + 6..].split(' ').next().unwrap().to_string())
            .unwrap_or_default();
        let call = |name: &str, args: Value| {
            sse(&[
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":format!("call_{idx}"),"type":"function","function":{"name":name,"arguments":args.to_string()}}]}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
            ])
        };
        match idx {
            0 => call(
                "Bash",
                json!({"command": "read -p 'Project name? ' n; read -p 'Install deps? [y/N] ' a; echo \"made $n ($a)\"", "description": "Run the setup script", "interactive": true}),
            ),
            1 => call("TaskInput", json!({"task_id": task, "text": "demo\n"})),
            2 => call("TaskInput", json!({"task_id": task, "text": "y", "keys": ["Enter"]})),
            _ => say("Done: the setup made demo."),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(h) = Harness::start(
        "model-answers",
        Opts { mode: "ask", with_model: true, env, ..Default::default() },
    ) else {
        return;
    };
    h.send_prompt("Run the setup");
    h.wait_js("command card", "!!document.querySelector('.perm-card') && document.querySelector('.perm-card').textContent.includes('Project name?')", 30);
    h.click(".perm-card .btn.primary");
    // The answer's card: the command, its question, what will be typed.
    h.wait_js("first answer card", "!!document.querySelector('.perm-card .perm-typed')", 30);
    assert!(h.js_bool("document.querySelector('.perm-card').textContent.includes('Allow typing into this command?')"));
    assert!(h.js_bool("document.querySelector('.perm-card .perm-screen').textContent.trim() === 'Project name?'"));
    assert!(h.js_bool("document.querySelector('.perm-card .perm-typed code').textContent === '\"demo\" Enter'"));
    h.screenshot("answer-card");
    h.click(".perm-card .btn.primary");
    h.wait_js(
        "second answer card",
        "!!document.querySelector('.perm-card .perm-typed') && document.querySelector('.perm-card .perm-screen').textContent.includes('Install deps? [y/N]')",
        30,
    );
    assert!(h.js_bool("document.querySelector('.perm-card .perm-screen').textContent.includes('Project name? demo')"));
    h.click(".perm-card .perm-always");
    h.wait_idle(30);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('Done: the setup made demo.')", 10);
    h.screenshot("done");
    // What the model saw at each step.
    let tool_results: Vec<String> = seen
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|r| r.get("tools").is_some())
        .and_then(|r| r["messages"].as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap_or("").to_string())
        .collect();
    assert_eq!(tool_results.len(), 3, "{tool_results:?}");
    assert!(tool_results[0].starts_with("Project name?\n[Task ") && tool_results[0].contains("waiting for input"), "{tool_results:?}");
    assert!(tool_results[1].starts_with("Project name? demo\nInstall deps? [y/N]\n[Task "), "{tool_results:?}");
    assert_eq!(tool_results[2], "Install deps? [y/N] y\nmade demo (y)");
    // The transcript sums the steps up.
    assert!(
        h.js_bool("document.querySelector('.transcript').textContent.includes('answered 2 prompts')"),
        "group summary"
    );
}

/// A password prompt in the model's interactive command brings up the password
/// card: what the user types there goes to the command, not to the model or the
/// saved session. Skip tells the model instead.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn user_types_passwords_for_the_model() {
    use serde_json::json;
    let (port, seen) = serve_chat(|req, idx| {
        let say = |text: &str| {
            sse(&[
                json!({"choices":[{"delta":{"content": text}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
            ])
        };
        if req.get("tools").is_none() {
            return say("Secret");
        }
        let last_tool = req["messages"]
            .as_array()
            .and_then(|m| m.iter().rev().find(|m| m["role"] == "tool"))
            .and_then(|m| m["content"].as_str())
            .unwrap_or("")
            .to_string();
        let task = last_tool
            .rfind("[Task ")
            .map(|i| last_tool[i + 6..].split(' ').next().unwrap().to_string())
            .unwrap_or_default();
        let call = |name: &str, args: Value| {
            sse(&[
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":format!("call_{idx}"),"type":"function","function":{"name":name,"arguments":args.to_string()}}]}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
            ])
        };
        let ask = "read -s -p 'Password: ' p; echo; echo \"got ${#p} characters\"";
        match idx {
            0 => call("Bash", json!({"command": ask, "description": "Ask for a password", "interactive": true})),
            1 => call("Bash", json!({"command": ask, "description": "Ask again", "interactive": true})),
            2 => call("TaskStop", json!({"task_id": task})),
            _ => say("All done."),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(h) = Harness::start(
        "password-card",
        Opts { mode: "bypass", with_model: true, env, ..Default::default() },
    ) else {
        return;
    };
    h.send_prompt("Ask me for a password");
    h.wait_js("password card", "!!document.querySelector('.secret-card')", 30);
    assert!(h.js_bool("document.querySelector('.secret-card .perm-screen').textContent.trim() === 'Password:'"));
    h.wait_js("field focused", "document.activeElement?.id === 'secret-input'", 5);
    assert!(h.js_bool("document.getElementById('secret-input').type === 'password'"));
    h.type_text("hunter2");
    h.wait_js("typed", "document.getElementById('secret-input').value.length === 7", 5);
    h.screenshot("card");
    h.key("Return");
    // The second command: skipped.
    h.wait_js(
        "second card",
        "!!document.querySelector('.secret-card') && document.getElementById('secret-input').value === ''",
        30,
    );
    h.click_text(".secret-card .btn", "Skip");
    h.wait_idle(30);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('All done.')", 10);
    assert!(!h.js_bool("!!document.querySelector('.secret-card')"));
    let tool_results: Vec<String> = seen
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|r| r.get("tools").is_some())
        .and_then(|r| r["messages"].as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap_or("").to_string())
        .collect();
    assert_eq!(tool_results.len(), 3, "{tool_results:?}");
    assert_eq!(tool_results[0], "Password:\ngot 7 characters");
    assert!(tool_results[1].contains("the user chose not to type it"), "{tool_results:?}");
    // The password went nowhere but the command.
    let requests = serde_json::to_string(&*seen.lock().unwrap()).unwrap();
    assert!(!requests.contains("hunter2"), "password sent to the model");
    let mut saved = String::new();
    for e in walkdir(&h.sessions) {
        saved.push_str(&String::from_utf8_lossy(&std::fs::read(e).unwrap_or_default()));
    }
    assert!(!saved.is_empty() && !saved.contains("hunter2"), "password saved with the session");
    h.screenshot("done");
}

/// The real model runs a script that asks for a password; the user types it in
/// the password card and the script goes on.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn model_lets_the_user_type_a_password() {
    let Some(h) = Harness::start("model-password", Opts::model()) else {
        return;
    };
    let script = h.project.join("unlock.sh");
    std::fs::write(
        &script,
        "#!/bin/bash\n\
         [ -t 0 ] || { echo 'unlock.sh: run it in a terminal (it asks for a password).'; exit 1; }\n\
         read -s -p 'Vault password: ' p; echo\n\
         [ \"$p\" = 'open-sesame' ] || { echo 'Wrong password.'; exit 1; }\n\
         echo unlocked > unlocked.txt && echo 'Vault unlocked.'\n",
    )
    .unwrap();
    std::process::Command::new("chmod").arg("+x").arg(&script).status().unwrap();
    h.send_prompt("Run ./unlock.sh in the project.");
    h.wait_js("password card", "!!document.querySelector('.secret-card')", 300);
    h.wait_js("field focused", "document.activeElement?.id === 'secret-input'", 5);
    h.type_text("open-sesame");
    h.key("Return");
    h.wait_idle(300);
    h.screenshot("done");
    assert!(h.project.join("unlocked.txt").exists(), "the script got the password");
}

/// Every file under `dir`.
fn walkdir(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walkdir(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// The real model meets a script that only runs in a terminal and asks two
/// questions: it runs it interactive and answers with TaskInput.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn model_runs_an_interactive_script() {
    let Some(h) = Harness::start("model-interactive", Opts::model()) else {
        return;
    };
    let script = h.project.join("setup.sh");
    std::fs::write(
        &script,
        "#!/bin/bash\n\
         [ -t 0 ] || { echo 'setup.sh asks questions: run it in a terminal.'; exit 1; }\n\
         read -p 'Project name: ' name\n\
         read -p 'Use TypeScript? (y/n) ' ts\n\
         [ -n \"$name\" ] || { echo 'Aborted: no name.'; exit 1; }\n\
         mkdir -p \"$name\" && echo \"typescript=$ts\" > \"$name/config.txt\" && echo \"Created $name.\"\n",
    )
    .unwrap();
    std::process::Command::new("chmod").arg("+x").arg(&script).status().unwrap();
    h.send_prompt("Run ./setup.sh in the project. When it asks, call the project demo and say yes to TypeScript.");
    h.wait_idle(400);
    h.screenshot("done");
    let made = std::fs::read_to_string(h.project.join("demo/config.txt")).unwrap_or_default();
    assert_eq!(made.trim(), "typescript=y", "the script's answers");
    assert!(
        h.js_bool("[...document.querySelectorAll('.transcript *')].some(e => e.textContent.includes('answered'))"),
        "TaskInput used"
    );
}

/// "Always allow" for a command is saved for the project: a new session there
/// runs it without asking, Settings → Permissions lists it, and removing it
/// there makes the agent ask again.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn always_allow_is_saved_for_the_project() {
    use serde_json::json;
    let (port, _seen) = serve_chat(|req, idx| {
        let say = |text: &str| {
            sse(&[
                json!({"choices":[{"delta":{"content": text}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
            ])
        };
        if req.get("tools").is_none() {
            return say("Echo");
        }
        if idx % 2 == 1 {
            return say(&format!("Ran echo {}.", idx / 2 + 1));
        }
        let args = json!({"command": format!("echo run{}", idx / 2 + 1), "description": "Print a word"});
        sse(&[
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":format!("call_{idx}"),"type":"function","function":{"name":"Bash","arguments":args.to_string()}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
        ])
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(h) = Harness::start(
        "always-allow",
        Opts { mode: "ask", with_model: true, env, ..Default::default() },
    ) else {
        return;
    };
    let rules = || -> Vec<(String, Vec<String>)> {
        h.config()
            .get("allowed")
            .and_then(|a| a.as_table().cloned())
            .unwrap_or_default()
            .into_iter()
            .map(|(k, v)| {
                let list = v.as_array().unwrap().iter().map(|r| r.as_str().unwrap().to_string()).collect();
                (k, list)
            })
            .collect()
    };
    let new_session = || {
        h.click_text(".side-item", "New");
        h.wait_js("empty chat", "!!document.querySelector('.empty')", 5);
    };

    h.send_prompt("Run echo");
    h.wait_js("permission card", "!!document.querySelector('.perm-card .perm-always')", 30);
    assert!(h.js_bool("document.querySelector('.perm-always').textContent === 'Always allow `echo` commands'"));
    assert!(h.js_bool("document.querySelector('.perm-always').title.includes('Settings → Permissions')"));
    h.click(".perm-card .perm-always");
    h.wait_idle(30);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('Ran echo 1.')", 10);
    let project = h.project.to_string_lossy().to_string();
    assert_eq!(rules(), vec![(project.clone(), vec!["Bash(echo)".to_string()])]);
    // The session doesn't keep its own copy of the rule.
    for e in std::fs::read_dir(&h.sessions).unwrap().flatten() {
        if e.path().extension().is_some_and(|x| x == "json") {
            let s: Value = serde_json::from_str(&std::fs::read_to_string(e.path()).unwrap()).unwrap();
            assert_eq!(s["always_allow"], json!([]), "{}", e.path().display());
        }
    }

    // A new session in the same folder runs echo without asking (a prompt
    // would hold the run, so wait_idle would time out).
    new_session();
    h.send_prompt("Run echo again");
    h.wait_idle(30);
    h.wait_js("ran without asking", "document.querySelector('.transcript').textContent.includes('Ran echo 2.')", 10);

    // Settings lists the rule under the project; removing it forgets it.
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Permissions");
    h.wait_js("rule listed", "document.querySelector('.settings-content').textContent.includes('echo commands')", 5);
    assert!(h.js_bool(&format!(
        "document.querySelector('.allow-project .set-subheading').textContent === {:?} && document.querySelector('.allow-project .set-desc').textContent === 'Bash(echo)'",
        project
    )));
    h.screenshot("permissions-settings");
    h.click(".allow-remove[data-rule='Bash(echo)']");
    h.wait_js("rule removed", "!!document.getElementById('no-allow-rules') && !document.querySelector('.allow-remove')", 5);
    assert!(rules().is_empty(), "{:?}", rules());
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);

    // Asked again.
    new_session();
    h.send_prompt("Run echo once more");
    h.wait_js("asked again", "!!document.querySelector('.perm-card')", 30);
    h.click(".perm-card .btn.primary");
    h.wait_idle(30);
    h.wait_js("reply 3", "document.querySelector('.transcript').textContent.includes('Ran echo 3.')", 10);
    assert!(rules().is_empty(), "Allow once saves nothing");
}

/// A small HTTP server for WebFetch tests: `answer(path, request head)` gives the
/// status line, extra headers and body. Keeps the head of every request it gets.
fn serve_http(
    answer: impl Fn(&str, &str) -> (&'static str, Vec<(&'static str, String)>, String) + Send + 'static,
) -> (u16, std::sync::Arc<Mutex<Vec<String>>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = std::sync::Arc::new(Mutex::new(Vec::new()));
    let seen = log.clone();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut head = Vec::new();
            let mut chunk = [0u8; 4096];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => head.extend_from_slice(&chunk[..n]),
                }
            }
            let head = String::from_utf8_lossy(&head).to_string();
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            seen.lock().unwrap().push(head.clone());
            let (status, headers, body) = answer(&path, &head);
            let mut resp = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n", body.len());
            for (k, v) in headers {
                resp.push_str(&format!("{k}: {v}\r\n"));
            }
            resp.push_str("\r\n");
            resp.push_str(&body);
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    (port, log)
}

/// `serve_http` for fixed pages: (path, content type, body).
fn serve_pages(pages: Vec<(&'static str, &'static str, String)>) -> (u16, std::sync::Arc<Mutex<Vec<String>>>) {
    serve_http(move |path, _| match pages.iter().find(|p| p.0 == path) {
        Some((_, ctype, body)) => ("200 OK", vec![("Content-Type", ctype.to_string())], body.clone()),
        None => ("404 Not Found", vec![("Content-Type", "text/plain".into())], "not found".into()),
    })
}

fn has_chrome() -> bool {
    ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]
        .iter()
        .any(|b| Command::new("sh").args(["-c", &format!("command -v {b}")]).output().is_ok_and(|o| o.status.success()))
}

/// Chrome processes running on `dir` (WebFetch's browser folder).
fn chrome_on(dir: &Path) -> usize {
    let Ok(procs) = std::fs::read_dir("/proc") else { return 0 };
    let needle = format!("--user-data-dir={}", dir.display());
    procs
        .flatten()
        .filter(|p| {
            std::fs::read(p.path().join("cmdline"))
                .map(|c| String::from_utf8_lossy(&c).contains(&needle))
                .unwrap_or(false)
        })
        .count()
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn web_fetch_loads_blocked_pages_in_chrome() {
    if !has_chrome() {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    }
    let Some(mut h) = Harness::start("webchrome", Opts::model()) else {
        return;
    };
    let filler = "The survey ran from dawn until noon along the reed beds and the stony beach to the east. ".repeat(6);
    // A page whose text only JavaScript puts there.
    let app = format!(
        "<html><head><title>Heron census</title></head><body><div id=\"root\"></div><script>\
         document.getElementById('root').innerHTML = '<article><h1>Heron census</h1><p>This year the volunteers counted ' + (4000 + 182) + ' grey herons along the northern shore. {filler}</p></article>';\
         </script></body></html>"
    );
    // A page behind a bot check that a real browser passes: a script sets a cookie and reloads.
    let (port, log) = serve_http(move |path, head| {
        let page = |status, headers: Vec<(&'static str, String)>, body: String| (status, headers, body);
        let html_type = ("Content-Type", "text/html; charset=utf-8".to_string());
        match path {
            "/app" => page("200 OK", vec![html_type], app.clone()),
            "/guarded" if head.to_ascii_lowercase().contains("llama_pass=1") => page(
                "200 OK",
                vec![html_type],
                "<html><head><title>Gatehouse</title></head><body><article><h1>Gatehouse</h1><p>The guard's password today is OSPREY-9. It changes every morning at six, and only the guard on duty knows the next one. Visitors sign the book at the gate and wait for an escort before they walk down to the boathouse by the water.</p></article></body></html>".into(),
            ),
            "/guarded" => page(
                "403 Forbidden",
                vec![html_type, ("Server", "cloudflare".into()), ("cf-mitigated", "challenge".into())],
                "<html><head><title>Just a moment...</title></head><body>Checking your browser.<script>setTimeout(() => { document.cookie = 'llama_pass=1; path=/'; location.reload(); }, 800);</script></body></html>".into(),
            ),
            _ => page("404 Not Found", vec![], "not found".into()),
        }
    });
    h.send_prompt(&format!(
        "Use the WebFetch tool once, with both of these URLs: http://127.0.0.1:{port}/app and http://127.0.0.1:{port}/guarded . Then reply with only the number of herons counted and the guard's password."
    ));
    h.wait_idle(300);
    h.wait_js(
        "answer from both pages",
        "(() => { const t = [...document.querySelectorAll('.transcript .md')].pop()?.textContent || ''; return t.includes('4182') && t.includes('OSPREY-9'); })()",
        10,
    );
    let requests = log.lock().unwrap().clone();
    // The plain request met the check; Chrome passed it, looking like normal Chrome.
    assert!(requests.iter().any(|r| r.starts_with("GET /guarded") && !r.contains("llama_pass")));
    let passed = requests
        .iter()
        .find(|r| r.starts_with("GET /guarded") && r.contains("llama_pass=1"))
        .expect("Chrome got past the check");
    let lower = passed.to_ascii_lowercase();
    assert!(lower.contains("user-agent: mozilla/5.0") && lower.contains("chrome/"), "{passed}");
    assert!(!lower.contains("headless"), "headless Chrome gave itself away: {passed}");
    assert!(requests.iter().filter(|r| r.starts_with("GET /app")).count() >= 2, "the JavaScript page went to Chrome too");
    // The step says where the pages came from.
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 1", 5);
    h.click_text(".tg-panel .step-head", "Fetched 2 pages");
    h.wait_js(
        "loaded in Chrome",
        "[...document.querySelectorAll('.tg-panel .step-output')].some(o => o.textContent.includes('Loaded in: a separate Chrome') && o.textContent.includes('OSPREY-9'))",
        5,
    );
    h.screenshot("done");
    // Chrome goes when the app does.
    let browser = h.sessions.with_file_name("browser").join("separate");
    assert!(chrome_on(&browser) > 0, "Chrome running for the app");
    h.stop_app();
    let t = Instant::now();
    while chrome_on(&browser) > 0 && t.elapsed() < Duration::from_secs(10) {
        sleep(Duration::from_millis(100));
    }
    assert_eq!(chrome_on(&browser), 0, "Chrome outlived the app");
}

fn chrome_exe() -> Option<String> {
    ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]
        .iter()
        .find(|b| Command::new("sh").args(["-c", &format!("command -v {b}")]).output().is_ok_and(|o| o.status.success()))
        .map(|b| b.to_string())
}

/// A throwaway Chrome standing in for the user's: its own profile, a window on
/// the test's display, the extension loaded over DevTools (branded Chrome ignores
/// --load-extension). Killed when dropped.
struct TestChrome {
    child: Child,
    user_dir: PathBuf,
}

impl TestChrome {
    fn start(h: &Harness) -> TestChrome {
        use std::os::unix::process::CommandExt;
        let env: std::collections::HashMap<_, _> = h.web_env().into_iter().collect();
        let user_dir = env["LLAMA_CODE_NATIVE_HOSTS_DIR"].parent().unwrap().to_path_buf();
        let child = Command::new(chrome_exe().unwrap())
            .args([
                "--ozone-platform=x11",
                "--no-first-run",
                "--no-default-browser-check",
                "--enable-unsafe-extension-debugging",
                "--remote-debugging-port=0",
            ])
            .arg(format!("--user-data-dir={}", user_dir.display()))
            .arg("about:blank")
            .env_remove("WAYLAND_DISPLAY")
            .env("DISPLAY", &h.display)
            // The native host Chrome starts finds the test's socket, and leaves KWin be.
            .env("LLAMA_CODE_CHROME_SOCKET", &env["LLAMA_CODE_CHROME_SOCKET"])
            .env("LLAMA_CODE_NO_KWIN", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .expect("starting Chrome");
        let c = TestChrome { child, user_dir };
        let t = Instant::now();
        while c.devtools().is_none() {
            assert!(t.elapsed() < Duration::from_secs(20), "Chrome didn't start");
            sleep(Duration::from_millis(100));
        }
        c
    }

    fn devtools(&self) -> Option<String> {
        let text = std::fs::read_to_string(self.user_dir.join("DevToolsActivePort")).ok()?;
        let mut l = text.lines();
        Some(format!("ws://127.0.0.1:{}{}", l.next()?, l.next()?))
    }

    /// Load an unpacked extension; returns its id.
    fn load_extension(&self, dir: &Path) -> String {
        load_extension(&self.devtools().unwrap(), dir)
    }
}

/// Load an unpacked extension into the Chrome at a DevTools address; returns its id.
fn load_extension(devtools: &str, dir: &Path) -> String {
    use tokio_tungstenite::tungstenite::{Message, connect};
    let (mut ws, _) = connect(devtools).expect("DevTools connection");
    let req = serde_json::json!({"id": 1, "method": "Extensions.loadUnpacked", "params": {"path": dir}});
    ws.send(Message::text(req.to_string())).unwrap();
    loop {
        let Message::Text(t) = ws.read().unwrap() else { continue };
        let v: Value = serde_json::from_str(t.as_str()).unwrap();
        if v["id"] == 1 {
            return v["result"]["id"].as_str().unwrap_or_else(|| panic!("{v}")).to_string();
        }
    }
}

/// Chrome browser processes (not helpers) on a profile folder.
fn chrome_browsers(user_dir: &Path) -> Vec<String> {
    let needle = format!("--user-data-dir={}", user_dir.display());
    std::fs::read_dir("/proc")
        .map(|d| {
            d.flatten()
                .filter_map(|p| {
                    let cmd = String::from_utf8_lossy(&std::fs::read(p.path().join("cmdline")).ok()?).to_string();
                    (cmd.contains(&needle) && !cmd.contains("--type=")).then_some(cmd)
                })
                .collect()
        })
        .unwrap_or_default()
}

impl TestChrome {
    /// Quit as a user would (SIGTERM: Chrome closes windows and its hosts' pipes).
    fn quit(&mut self) {
        unsafe {
            libc::kill(self.child.id() as i32, libc::SIGTERM);
        }
        let t = Instant::now();
        while self.child.try_wait().ok().flatten().is_none() && t.elapsed() < Duration::from_secs(10) {
            sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for TestChrome {
    fn drop(&mut self) {
        unsafe {
            libc::killpg(self.child.id() as i32, libc::SIGKILL);
        }
        let _ = self.child.wait();
    }
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn your_chrome_extension_loads_pages() {
    if chrome_exe().is_none() {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    }
    let Some(h) = Harness::start("yourchrome", Opts::default()) else {
        return;
    };
    // Your Chrome, chosen in Settings (the app owns its config file).
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Web");
    h.click_text("#web-browser button", "Your Chrome");
    h.wait_js("yours", "document.querySelector('#web-browser button.on')?.textContent === 'Your Chrome'", 5);
    assert!(std::fs::read_to_string(&h.cfg_file).unwrap().contains("web_browser = \"yours\""));
    let filler = "The survey ran from dawn until noon along the reed beds and the stony beach to the east. ".repeat(6);
    let app = format!(
        "<html><head><title>Heron census</title></head><body><div id=\"root\"></div><script>\
         document.getElementById('root').innerHTML = '<article><h1>Heron census</h1><p>This year the volunteers counted ' + (4000 + 182) + ' grey herons along the northern shore. {filler}</p></article>';\
         </script></body></html>"
    );
    let (port, log) = serve_http(move |path, head| {
        let html = ("Content-Type", "text/html; charset=utf-8".to_string());
        match path {
            "/app" => ("200 OK", vec![html], app.clone()),
            "/plain" => ("200 OK", vec![html], format!("<html><head><title>Plain</title></head><body><article><p>A plain page about the lake. {filler}</p></article></body></html>")),
            "/guarded" if head.to_ascii_lowercase().contains("llama_pass=1") => (
                "200 OK",
                vec![html],
                "<html><head><title>Gatehouse</title></head><body><article><h1>Gatehouse</h1><p>The guard's password today is OSPREY-9. It changes every morning at six, and only the guard on duty knows the next one. Visitors sign the book at the gate and wait for an escort before they walk down to the boathouse by the water.</p></article></body></html>".into(),
            ),
            "/guarded" => (
                "403 Forbidden",
                vec![html, ("Server", "cloudflare".into()), ("cf-mitigated", "challenge".into())],
                "<html><head><title>Just a moment...</title></head><body>Checking your browser.<script>setTimeout(() => { document.cookie = 'llama_pass=1; path=/'; location.reload(); }, 800);</script></body></html>".into(),
            ),
            _ => ("404 Not Found", vec![], "not found".into()),
        }
    });
    let url = |p: &str| format!("http://127.0.0.1:{port}{p}");

    // Not set up yet: the separate Chrome stands in, and the page says why.
    let out = h.cli(&["fetch", "--browser", &url("/plain")]);
    assert!(out.contains("Loaded in: a separate Chrome") && out.contains("isn't set up"), "{out}");

    // Set up, then the extension in "the user's" Chrome connects.
    let out = h.cli(&["setup-chrome"]);
    assert!(out.contains("Load unpacked"), "{out}");
    let chrome = TestChrome::start(&h);
    let env: std::collections::HashMap<_, _> = h.web_env().into_iter().collect();
    let id = chrome.load_extension(&env["LLAMA_CODE_BROWSER_DIR"].join("extension"));
    assert_eq!(id, "epgljopfbmecbooldgjbfnknbkkoepja", "the extension's key fixes its id");
    let t = Instant::now();
    while !h.cli(&["setup-chrome"]).contains("is connected") {
        assert!(t.elapsed() < Duration::from_secs(20), "the extension didn't connect");
        sleep(Duration::from_millis(300));
    }

    // A JavaScript-only page and one behind a check a real browser passes.
    let out = h.cli(&["fetch", &url("/app"), &url("/guarded")]);
    assert_eq!(out.matches("Loaded in: the user's own Chrome").count(), 2, "{out}");
    assert!(out.contains("4182") && out.contains("OSPREY-9"), "{out}");
    let requests = log.lock().unwrap().clone();
    let passed = requests
        .iter()
        .find(|r| r.starts_with("GET /guarded") && r.contains("llama_pass=1"))
        .expect("Chrome got past the check");
    assert!(!passed.to_ascii_lowercase().contains("headless"), "{passed}");

    // Settings say it is connected.
    h.wait_js(
        "connected",
        "document.getElementById('ext-status')?.textContent.includes('Connected')",
        10,
    );
    h.screenshot("connected");

    // Chrome quits: its native host goes, and so does the socket.
    let mut chrome = chrome;
    chrome.quit();
    let socket = &env["LLAMA_CODE_CHROME_SOCKET"];
    let t = Instant::now();
    while socket.exists() && t.elapsed() < Duration::from_secs(10) {
        sleep(Duration::from_millis(100));
    }
    assert!(!socket.exists(), "the native host outlived Chrome");
    drop(chrome);
    // Chrome is closed now, so the app starts it, but this throwaway Chrome forgot
    // the extension (loaded over DevTools only): it is closed again, and the
    // separate Chrome stands in.
    let out = h.cli(&["fetch", "--browser", &url("/plain")]);
    assert!(out.contains("Loaded in: a separate Chrome") && out.contains("didn't connect"), "{out}");
    let user_dir = &env["LLAMA_CODE_CHROME_USER_DATA"];
    let t = Instant::now();
    while !chrome_browsers(user_dir).is_empty() && t.elapsed() < Duration::from_secs(10) {
        sleep(Duration::from_millis(200));
    }
    assert!(chrome_browsers(user_dir).is_empty(), "the Chrome the app started was left running");
}

/// Install the extension in a throwaway profile the lasting way, as "Load
/// unpacked" does: its entry in `Default/Preferences`, written before Chrome
/// first runs (Chrome on Linux doesn't enforce the entry's MAC).
fn seed_extension(user_dir: &Path, ext: &Path) {
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(ext.join("manifest.json")).unwrap()).unwrap();
    let perms = serde_json::json!({
        "api": manifest["permissions"], "explicit_host": ["<all_urls>"],
        "manifest_permissions": [], "scriptable_host": [],
    });
    let prefs = serde_json::json!({"extensions": {
        "settings": {"epgljopfbmecbooldgjbfnknbkkoepja": {
            "location": 4, "path": ext, "creation_flags": 38, "from_webstore": false,
            "granted_permissions": perms, "active_permissions": perms,
        }},
        "ui": {"developer_mode": true},
    }});
    std::fs::create_dir_all(user_dir.join("Default")).unwrap();
    std::fs::write(user_dir.join("Default/Preferences"), prefs.to_string()).unwrap();
}

/// Chrome windows showing on a display (minimized ones are not).
fn visible_chrome_windows(display: &str) -> usize {
    let out = Command::new("xdotool")
        .args(["search", "--onlyvisible", "--class", "chrome"])
        .env("DISPLAY", display)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).lines().count()
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn your_chrome_opens_minimized_and_closes_when_idle() {
    let Some(real) = chrome_exe() else {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    };
    let Some(h) = Harness::start("chromestart", Opts::default()) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Web");
    h.click_text("#web-browser button", "Your Chrome");
    h.wait_js("yours", "document.querySelector('#web-browser button.on')?.textContent === 'Your Chrome'", 5);
    h.cli(&["setup-chrome"]);
    let env: std::collections::HashMap<_, _> = h.web_env().into_iter().collect();
    let user_dir = env["LLAMA_CODE_CHROME_USER_DATA"].clone();
    // "The user's Chrome": the real one on a throwaway profile, with the
    // extension installed for good, as after "Load unpacked".
    seed_extension(&user_dir, &env["LLAMA_CODE_BROWSER_DIR"].join("extension"));
    let real = String::from_utf8(Command::new("sh").args(["-c", &format!("command -v {real}")]).output().unwrap().stdout).unwrap();
    let bin = user_dir.parent().unwrap().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let wrapper = bin.join("google-chrome");
    std::fs::write(
        &wrapper,
        format!("#!/bin/sh\nexec {} --ozone-platform=x11 --no-first-run --no-default-browser-check \"$@\"\n", real.trim()),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let (port, _log) = serve_pages(vec![(
        "/plain",
        "text/html",
        "<html><head><title>Plain</title></head><body><article><p>A plain page about the lake and the herons that live along its northern shore, where the reeds grow tall and the water stays calm through the summer.</p></article></body></html>".into(),
    )]);
    let fetch = |idle: &str| {
        h.cli_with(
            &["fetch", "--browser", &format!("http://127.0.0.1:{port}/plain")],
            &[("PATH", &path), ("LLAMA_CODE_CHROME_IDLE_SECS", idle)],
        )
    };
    let wait_until = |what: &str, secs: u64, f: &dyn Fn() -> bool| {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(secs), "timed out waiting for {what}");
            sleep(Duration::from_millis(200));
        }
    };

    // Chrome is closed: the page opens it (normally, not windowless), the
    // extension minimizes it, and the page loads there.
    assert!(chrome_browsers(&user_dir).is_empty());
    let out = fetch("3");
    assert!(out.contains("Loaded in: the user's own Chrome"), "{out}");
    let running = chrome_browsers(&user_dir);
    assert_eq!(running.len(), 1, "{running:?}");
    assert!(!running[0].contains("--no-startup-window"), "{running:?}");
    wait_until("Chrome's window to be minimized", 5, &|| visible_chrome_windows(&h.display) == 0);
    h.screenshot("minimized");
    // Nobody used it: it closes after its idle time, and its host with it.
    wait_until("Chrome to close when idle", 20, &|| chrome_browsers(&user_dir).is_empty());
    wait_until("the socket to go", 5, &|| !env["LLAMA_CODE_CHROME_SOCKET"].exists());

    // Opened again, and this time the user opens a window of their own: it stays.
    let out = fetch("14");
    assert!(out.contains("Loaded in: the user's own Chrome"), "{out}");
    // After the first seconds, in which Chrome's own startup windows are minimized.
    sleep(Duration::from_secs(8));
    let opened = Command::new(&wrapper)
        .arg(format!("--user-data-dir={}", user_dir.display()))
        .arg("about:blank")
        .env_remove("WAYLAND_DISPLAY")
        .env("DISPLAY", &h.display)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(opened.success());
    wait_until("the user's window to show", 5, &|| visible_chrome_windows(&h.display) >= 1);
    sleep(Duration::from_secs(16));
    assert_eq!(chrome_browsers(&user_dir).len(), 1, "Chrome closed although the user used it");
    h.screenshot("user-window");
    let _ = Command::new("pkill").args(["-f", "--", &format!("--user-data-dir={}", user_dir.display())]).status();
}

/// In one run of the app: the Chrome it opened for a page closes when idle, and a
/// page asked for later opens it again. (The app used to remember that it had
/// been connected and stop checking, so later pages went to the separate Chrome.)
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn your_chrome_opens_again_later_in_the_same_run() {
    use serde_json::json;
    let Some(real) = chrome_exe() else {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    };
    let page = |title: &str| {
        format!("<html><head><title>{title}</title></head><body><article><p>The {title} page, about the lake and the herons that live along its northern shore, where the reeds grow tall and the water stays calm through the summer.</p></article></body></html>")
    };
    let (pages, _log) = serve_pages(vec![("/one", "text/html", page("First")), ("/two", "text/html", page("Second"))]);
    let fetch = move |id: &str, path: &str| {
        let args = json!({"urls": [format!("http://127.0.0.1:{pages}{path}")], "browser": true}).to_string();
        sse(&[
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":"WebFetch","arguments":args}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        ])
    };
    let say = |text: &str| {
        sse(&[
            json!({"choices":[{"delta":{"content":text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        ])
    };
    let (port, seen) = serve_chat(move |req, idx| {
        if req.get("tools").is_none() {
            return say("Herons");
        }
        match idx {
            0 => fetch("call_1", "/one"),
            1 => say("Read the first page."),
            2 => fetch("call_2", "/two"),
            _ => say("Read the second page."),
        }
    });
    // "The user's Chrome" is the real one through a wrapper on the app's PATH, set
    // when the app starts, so the wrapper lives outside the test's folders.
    let real = String::from_utf8(Command::new("sh").args(["-c", &format!("command -v {real}")]).output().unwrap().stdout).unwrap();
    let bin = std::env::temp_dir().join(format!("llama-gui-reopen-{}", std::process::id()));
    std::fs::create_dir_all(&bin).unwrap();
    let wrapper = bin.join("google-chrome");
    std::fs::write(
        &wrapper,
        format!("#!/bin/sh\nexec {} --ozone-platform=x11 --no-first-run --no-default-browser-check \"$@\"\n", real.trim()),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let path: &'static str = Box::leak(format!("{}:{}", bin.display(), std::env::var("PATH").unwrap()).into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_SERVER_URL", url),
        ("PATH", path),
        // The Chrome the app opens (and its host) inherit this: closed after 3 s idle.
        ("LLAMA_CODE_CHROME_IDLE_SECS", "3"),
    ]));
    let Some(h) = Harness::start(
        "chromeagain",
        Opts {
            mode: "bypass",
            with_model: true,
            env,
            ..Default::default()
        },
    ) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Web");
    h.click_text("#web-browser button", "Your Chrome");
    h.wait_js("yours", "document.querySelector('#web-browser button.on')?.textContent === 'Your Chrome'", 5);
    h.key("Escape");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);
    h.cli(&["setup-chrome"]);
    let web: std::collections::HashMap<_, _> = h.web_env().into_iter().collect();
    let user_dir = web["LLAMA_CODE_CHROME_USER_DATA"].clone();
    seed_extension(&user_dir, &web["LLAMA_CODE_BROWSER_DIR"].join("extension"));
    let wait_until = |what: &str, secs: u64, f: &dyn Fn() -> bool| {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(secs), "timed out waiting for {what}");
            sleep(Duration::from_millis(200));
        }
    };
    // What the page's tool result said, as sent back to the model.
    let result_of = |call: &str| -> String {
        seen.lock()
            .unwrap()
            .iter()
            .flat_map(|r| r["messages"].as_array().cloned().unwrap_or_default())
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == call)
            .map(|m| m["content"].to_string())
            .unwrap_or_default()
    };

    // Chrome is closed: the first page opens it and loads there.
    assert!(chrome_browsers(&user_dir).is_empty());
    h.send_prompt("Read the first page.");
    h.wait_idle(60);
    h.wait_js("first reply", "document.querySelector('.transcript')?.textContent.includes('Read the first page.')", 10);
    let first = result_of("call_1");
    assert!(first.contains("Loaded in: the user's own Chrome") && first.contains("First page"), "{first}");
    // Nobody uses it: it closes after its idle time.
    wait_until("Chrome to close when idle", 30, &|| chrome_browsers(&user_dir).is_empty());
    wait_until("the socket to go", 5, &|| !web["LLAMA_CODE_CHROME_SOCKET"].exists());

    // Later in the same run: the next page opens Chrome again.
    h.xdo(&["windowactivate", "--sync", &h.wid()]);
    h.send_prompt("Now read the second page.");
    h.wait_idle(60);
    h.wait_js("second reply", "document.querySelector('.transcript')?.textContent.includes('Read the second page.')", 10);
    let second = result_of("call_2");
    assert!(second.contains("Loaded in: the user's own Chrome") && second.contains("Second page"), "{second}");
    let separate = h.sessions.with_file_name("browser").join("separate");
    assert_eq!(chrome_on(&separate), 0, "the separate Chrome stood in");
    // The app noted both times it opened Chrome (stderr, the journal for the installed app).
    let log = std::fs::read_to_string(&h.log).unwrap();
    assert_eq!(log.matches("your chrome: opened Chrome").count(), 2, "{log}");
    assert_eq!(log.matches("your chrome: the extension connected after").count(), 2, "{log}");
    h.screenshot("second-page");
    let _ = Command::new("pkill").args(["-f", "--", &format!("--user-data-dir={}", user_dir.display())]).status();
    let _ = std::fs::remove_dir_all(&bin);
}

/// A Google results page as Google marks it up: each result's `h3` in its link, the
/// snippet in `data-sncf="1"` (results: link, title, snippet).
fn fake_google_results(title: &str, results: &[(&str, &str, &str)]) -> String {
    let items: String = results
        .iter()
        .enumerate()
        .map(|(i, (href, title, snippet))| {
            format!(
                r#"<div data-rpos="{}"><div data-snf="x" data-snhf="0"><a href="{href}"><br><h3>{title}</h3><div><cite>site › path</cite></div></a></div>
                <div data-snf="y" data-sncf="1"><span>{snippet}</span></div></div>"#,
                i + 1
            )
        })
        .collect();
    // An AI Overview as Google lays it out: an inlined thumbnail first, and the
    // part behind "Show more" hidden from screen readers.
    let thumb = format!("data:image/png;base64,{}", "iVBORw0KGgo".repeat(2000));
    let overview = format!(
        r#"<h1>AI Mode conversation</h1><div role="heading" aria-level="2">AI Overview</div>
        <div data-container-id="main-col"><div><img src="{thumb}" alt="Herons | Video"></div>
        <div>Volunteers counted <mark><span data-skip-highlighting="">[Highlight start]</span>4182 grey herons<span data-skip-highlighting="">[Highlight end]</span></mark> in 2026.</div>
        <div aria-hidden="true">They also found 1907 nests.</div></div>"#
    );
    format!(
        r#"<html><head><title>{title} - Google Search</title></head><body>
        <div id="searchform"><a href="/search?q=other"><h3>Not a result</h3></a></div>
        <div id="center_col"><div id="search"><div id="rso">{overview}{items}</div></div></div></body></html>"#
    )
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn web_search_in_your_chrome() {
    if chrome_exe().is_none() {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    }
    // Google, played by a local server (`LLAMA_CODE_SEARCH_URL`).
    let results = fake_google_results(
        "heron census 2026",
        &[
            (
                "https://birds.example/heron-census-2026",
                "Heron census 2026: the results",
                "This year the volunteers counted 4182 grey herons along the northern shore.",
            ),
            ("https://lake.example/herons", "Herons of the lake", "Where the herons feed and nest."),
        ],
    );
    // Quoted phrases match nothing: Google's page then says "About 0 results".
    let nothing = r#"<html><head><title>"heron census" - Google Search</title></head><body><div id="center_col"><div id="result-stats">About 0 results (0.18s)</div><div id="search"><div id="rso"></div></div></div><p>Any time</p><p>Verbatim</p></body></html>"#;
    let (port, log) = serve_http(move |path, _| {
        if path.starts_with("/search?") && path.contains("%22") {
            ("200 OK", vec![("Content-Type", "text/html; charset=utf-8".to_string())], nothing.to_string())
        } else if path.starts_with("/search?") {
            ("200 OK", vec![("Content-Type", "text/html; charset=utf-8".to_string())], results.clone())
        } else {
            ("404 Not Found", vec![], "not found".into())
        }
    });
    let base: &'static str = Box::leak(format!("http://127.0.0.1:{port}/search").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(vec![("LLAMA_CODE_SEARCH_URL", base)].into_boxed_slice());
    let Some(h) = Harness::start(
        "websearch",
        Opts {
            mode: "ask",
            env,
            ..Opts::model()
        },
    ) else {
        return;
    };

    // The extension isn't set up: Google fails at once, saying so, and no separate
    // Chrome stands in (the tests' Settings say "separate"); the other engines are
    // asked instead (nothing answers for them here).
    let out = h.cli_with(&["web-search", "heron census 2026"], env);
    assert!(out.contains("isn't set up") && out.contains("Settings > Web"), "{out}");
    let separate = h.sessions.with_file_name("browser").join("separate");
    assert_eq!(chrome_on(&separate), 0, "the separate Chrome was used for a search");
    assert!(log.lock().unwrap().is_empty(), "searched without the user's Chrome");

    // Set up, and the extension in "the user's" Chrome connects.
    h.cli(&["setup-chrome"]);
    let chrome = TestChrome::start(&h);
    let web: std::collections::HashMap<_, _> = h.web_env().into_iter().collect();
    chrome.load_extension(&web["LLAMA_CODE_BROWSER_DIR"].join("extension"));
    let t = Instant::now();
    while !h.cli(&["setup-chrome"]).contains("is connected") {
        assert!(t.elapsed() < Duration::from_secs(20), "the extension didn't connect");
        sleep(Duration::from_millis(300));
    }
    // Chrome's window took the focus: back to the app.
    for w in h.xdo(&["search", "--onlyvisible", "--class", "chrome"]).lines() {
        h.xdo(&["windowminimize", "--sync", w.trim()]);
    }
    h.xdo(&["windowactivate", "--sync", &h.wid()]);

    // Ask mode: the search asks first, showing the query.
    h.send_prompt(
        "Use the WebSearch tool to search for heron census 2026, then reply with only the link of the first result.",
    );
    h.wait_js(
        "permission card for WebSearch",
        "document.querySelector('.perm-card .perm-q')?.textContent === 'Allow searching the web?'",
        240,
    );
    assert!(h.js_bool("document.querySelector('.perm-card .perm-query')?.textContent.includes('heron')"));
    assert!(log.lock().unwrap().is_empty(), "searched before permission was granted");
    // Let the card reach the screen before the picture.
    sleep(Duration::from_millis(500));
    h.screenshot("permission");
    h.click_text(".perm-actions .btn", "Always allow web searches");
    h.wait_idle(240);
    h.wait_js(
        "answer from the results",
        "[...document.querySelectorAll('.transcript .md')].pop()?.textContent.includes('birds.example/heron-census-2026')",
        10,
    );
    // Google got the query, in English, from the user's Chrome.
    let requests = log.lock().unwrap().clone();
    let search = requests.iter().find(|r| r.starts_with("GET /search?q=")).expect("the search reached Google");
    let line = search.lines().next().unwrap_or("");
    assert!(line.contains("heron") && line.contains("&hl=en"), "{line}");
    assert!(!search.to_ascii_lowercase().contains("headless"), "{search}");
    // The tool line names the search; the step says where it ran.
    h.wait_js(
        "group summary",
        "[...document.querySelectorAll('.tg-text')].some(t => /searched the web for/i.test(t.textContent))",
        10,
    );
    assert!(h.js_bool("[...document.querySelectorAll('.tg-name')].some(n => n.textContent.includes('heron'))"));
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 1", 5);
    h.click_text(".tg-panel .step-head", "Searched the web for");
    h.wait_js(
        "loaded in the user's Chrome",
        "[...document.querySelectorAll('.tg-panel .step-output')].some(o => o.textContent.includes(\"Loaded in: the user's own Chrome\") && o.textContent.includes('4182'))",
        5,
    );
    h.screenshot("done");
    // The AI Overview, read whole from the page Chrome rendered: the hidden part
    // too, without the inlined thumbnail or Google's labels.
    let out = h.cli_with(&["web-search", "heron census 2026"], env);
    let overview = out.split("## Google's AI Overview").nth(1).unwrap_or_else(|| panic!("{out}"));
    assert!(overview.contains("Volunteers counted 4182 grey herons in 2026.") && overview.contains("1907 nests"), "{out}");
    assert!(!out.contains("base64") && !out.contains("Highlight") && !out.contains("AI Mode"), "{out}");
    // Nothing matches the quoted phrase: the same words are searched again without
    // the quotes, and the answer says so.
    let out = h.cli_with(&["web-search", "\"heron census\" 2026"], env);
    assert!(
        out.contains("Nothing matched this query, so it was searched again without the quotes: heron census 2026") && out.contains("4182"),
        "{out}"
    );
    let asked: Vec<String> = log.lock().unwrap().iter().filter_map(|r| r.lines().next().filter(|l| l.starts_with("GET /search?")).map(str::to_string)).collect();
    assert!(asked.iter().any(|l| l.contains("q=%22heron+census%22+2026")), "{asked:?}");
    drop(chrome);
}

/// A site that refuses browsers and plain requests alike (403), but serves Slack's
/// link previews: WebFetch tries the plain request, the browser, then Safari's
/// fingerprint and the link previews, and says the page came as Slack's preview.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn web_fetch_without_a_browser_poses_as_a_link_preview() {
    use serde_json::json;
    let article = "<html><head><title>Heron census</title></head><body><article><h1>Heron census</h1><p>Volunteers counted 4182 grey herons along the northern shore of the lake this year, more than in any year before, and 1907 nests in the reeds.</p><p>The count is done each spring from boats and from the shore, by teams that walk the same paths every year so the numbers can be compared.</p></article></body></html>";
    let (site, log) = serve_http(move |_, head| {
        if head.contains("Slackbot-LinkExpanding") {
            ("200 OK", vec![("Content-Type", "text/html; charset=utf-8".to_string())], article.to_string())
        } else {
            ("403 Forbidden", vec![("Content-Type", "text/html".to_string())], "<html><body>Forbidden</body></html>".to_string())
        }
    });
    let url = format!("http://127.0.0.1:{site}/census");
    let say = |text: &str| {
        sse(&[
            json!({"choices":[{"delta":{"content":text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        ])
    };
    let args = json!({"urls": [url]}).to_string();
    let (port, _seen) = serve_chat(move |req, idx| {
        if req.get("tools").is_none() {
            return say("Herons");
        }
        match idx {
            0 => sse(&[
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"WebFetch","arguments":args}}]}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
            ]),
            _ => say("4182 grey herons."),
        }
    });
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", &*Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str()))]));
    let Some(h) = Harness::start("fetch-preview", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    h.send_prompt("How many herons were counted?");
    h.wait_idle(90);
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 1", 5);
    h.click(".tg-panel .step-head");
    h.wait_js(
        "page as a link preview",
        "[...document.querySelectorAll('.tg-panel .step-output')].some(o => o.textContent.includes(\"Loaded in: a plain request posing as Slack's link preview\") && o.textContent.includes('4182 grey herons'))",
        10,
    );
    h.screenshot("preview");
    let agents: Vec<String> = log
        .lock()
        .unwrap()
        .iter()
        .filter_map(|r| r.lines().find(|l| l.to_ascii_lowercase().starts_with("user-agent:")).map(str::to_string))
        .collect();
    // Chrome's fingerprint first, Safari's before the previews, Slack's last.
    assert!(agents.first().is_some_and(|a| a.contains("Chrome/")), "{agents:?}");
    assert!(agents.iter().any(|a| a.contains("Safari/") && !a.contains("Chrome") && !a.contains("facebook")), "{agents:?}");
    assert!(agents.last().is_some_and(|a| a.contains("Slackbot")), "{agents:?}");
}

/// WebSearch without the user's Chrome: the extension isn't set up, so Yahoo, Bing
/// and DuckDuckGo are asked directly (stand-ins at `LLAMA_CODE_SEARCH_ENGINES_URL`);
/// their results are merged (the page both Yahoo and Bing list comes first), the
/// step says where they came from, and DuckDuckGo's CAPTCHA is named.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn web_search_without_chrome_asks_other_engines() {
    use serde_json::json;
    let yahoo = r#"<html><body><div class="dd algo algo-sr"><div class="compTitle"><a href="https://r.search.yahoo.com/_ylt=A/RV=2/RU=https%3a%2f%2fbirds.example%2fherons/RK=2/RS=x-"><h3 class="title"><span>Herons of the lake</span></h3></a></div><div class="compText"><p>Where the herons feed and nest.</p></div></div>
        <div class="dd algo algo-sr"><div class="compTitle"><a href="https://r.search.yahoo.com/_ylt=B/RU=https%3a%2f%2fcensus.example%2fheron-2026/RK=2/RS=y-"><h3 class="title"><span>Heron census 2026</span></h3></a></div><div class="compText"><p>Volunteers counted 4182 grey herons.</p></div></div></body></html>"#;
    let bing = r#"<html><body><ol id="b_results"><li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=1&amp;u=a1aHR0cHM6Ly9jZW5zdXMuZXhhbXBsZS9oZXJvbi0yMDI2&amp;ntb=1">Heron census 2026 - results</a></h2><div class="b_caption"><p>The 2026 count of grey herons along the northern shore, by volunteers.<a href="https://www.bing.com/ck/a?u=x">Read more</a></p></div></li>
        <li class="b_algo"><h2><a href="https://lake.example/">Lake guide</a></h2><p>Visiting the lake.</p></li></ol></body></html>"#;
    let captcha = r#"<html><body><form id="challenge-form"><div class="anomaly-modal__title">Unfortunately, bots use DuckDuckGo too.</div></form></body></html>"#;
    let (engines, log) = serve_http(move |path, _| {
        let html = ("Content-Type", "text/html; charset=utf-8".to_string());
        if path.starts_with("/yahoo?") {
            ("200 OK", vec![html], yahoo.to_string())
        } else if path.starts_with("/bing?") {
            ("200 OK", vec![html], bing.to_string())
        } else if path.starts_with("/duckduckgo") {
            ("200 OK", vec![html], captcha.to_string())
        } else {
            ("404 Not Found", vec![], "not found".into())
        }
    });
    let say = |text: &str| {
        sse(&[
            json!({"choices":[{"delta":{"content":text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        ])
    };
    let (port, _seen) = serve_chat(move |req, idx| {
        if req.get("tools").is_none() {
            return say("Herons");
        }
        match idx {
            0 => sse(&[
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"WebSearch","arguments":"{\"query\":\"heron census 2026\"}"}}]}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
            ]),
            _ => say("The census counted 4182 grey herons."),
        }
    });
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_SERVER_URL", leak(format!("http://127.0.0.1:{port}"))),
        ("LLAMA_CODE_SEARCH_ENGINES_URL", leak(format!("http://127.0.0.1:{engines}"))),
    ]));
    let Some(h) = Harness::start("search-engines", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    h.send_prompt("How many herons did the 2026 census count?");
    h.wait_idle(60);
    h.wait_js(
        "group summary",
        "[...document.querySelectorAll('.tg-text')].some(t => /searched the web for/i.test(t.textContent))",
        10,
    );
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 1", 5);
    h.click_text(".tg-panel .step-head", "Searched the web for");
    h.wait_js(
        "results from the other engines",
        "[...document.querySelectorAll('.tg-panel .step-output')].some(o => o.textContent.includes('From: Yahoo, Bing, asked directly'))",
        5,
    );
    let out: String = serde_json::from_value(h.js(
        "return [...document.querySelectorAll('.tg-panel .step-output')].map(o => o.textContent).find(t => t.includes('From: Yahoo')) ?? ''",
    ))
    .unwrap();
    assert!(out.contains("Google in the user's Chrome wasn't available"), "{out}");
    assert!(out.contains("No answer from DuckDuckGo"), "{out}");
    // Both engines list the census page: it comes first, with Bing's longer snippet.
    let first = out.find("census.example/heron-2026").unwrap_or(usize::MAX);
    let lake = out.find("birds.example/herons").unwrap_or(0);
    assert!(first < lake, "{out}");
    assert!(out.contains("by volunteers") && !out.contains("Read more"), "{out}");
    h.screenshot("results");
    let requests = log.lock().unwrap().clone();
    assert!(requests.iter().any(|r| r.starts_with("GET /yahoo?p=heron+census+2026")), "{requests:?}");
    assert!(requests.iter().any(|r| r.starts_with("GET /bing?q=heron+census+2026")), "{requests:?}");
    assert!(requests.iter().any(|r| r.starts_with("POST /duckduckgo")), "{requests:?}");
}

/// The web tools' second tries: a search with quotes that nothing matches is asked
/// again without them (the other engines stand in for Google here); a page that is
/// only menus until a script fills it goes to Chrome; a GitHub file that isn't there
/// is answered with where a file of its name is (GitHub's API played by a stand-in).
#[test]
#[ignore = "needs Xvfb/openbox/xdotool and Chrome; run with --ignored"]
fn web_tools_try_again_where_the_first_answer_misled() {
    use serde_json::json;
    if !has_chrome() {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    }
    let yahoo = r#"<html><body><div class="dd algo algo-sr"><div class="compTitle"><a href="https://r.search.yahoo.com/_ylt=B/RU=https%3a%2f%2fcensus.example%2fheron-2026/RK=2/RS=y-"><h3 class="title"><span>Heron census 2026</span></h3></a></div><div class="compText"><p>Volunteers counted 4182 grey herons along the northern shore.</p></div></div></body></html>"#;
    let nothing = "<html><body><p>We did not find results for this search.</p></body></html>";
    let menus = r#"<li><a href="/apps/collection/trending">Trending applications this week</a></li>"#.repeat(12);
    let thin = format!(
        r#"<html><head><title>Heron census</title></head><body><nav><h3>Apps</h3><ul>{menus}</ul></nav><div id="__next"></div><script>
        document.getElementById('__next').innerHTML = '<article><h1>Heron census</h1><p>This year the volunteers counted ' + (4000 + 182) + ' grey herons along the northern shore, and 1907 nests in the reeds.</p></article>';
        </script></body></html>"#
    );
    let tree = json!({"truncated": false, "tree": [
        {"path": "README.md", "type": "blob"},
        {"path": "tools", "type": "tree"},
        {"path": "tools/count.py", "type": "blob"},
    ]})
    .to_string();
    let (site, log) = serve_http(move |path, _| {
        let html = ("Content-Type", "text/html; charset=utf-8".to_string());
        let json = ("Content-Type", "application/json".to_string());
        match path {
            p if p.starts_with("/yahoo?") || p.starts_with("/bing?") => {
                // Nothing for the quoted phrases; results for the same words without them.
                let body = if p.contains("%22") || !p.starts_with("/yahoo?") { nothing } else { yahoo };
                ("200 OK", vec![html], body.to_string())
            }
            p if p.starts_with("/duckduckgo") => ("200 OK", vec![html], nothing.to_string()),
            "/census" => ("200 OK", vec![html], thin.clone()),
            "/api/repos/birds/census" => ("200 OK", vec![json], json!({"full_name": "birds/census", "default_branch": "main"}).to_string()),
            "/api/repos/birds/census/git/trees/main?recursive=1" => ("200 OK", vec![json], tree.clone()),
            _ => ("404 Not Found", vec![("Content-Type", "text/plain".to_string())], "404: Not Found".into()),
        }
    });
    let base = format!("http://127.0.0.1:{site}");
    let search = json!({"query": "\"heron census\" \"northern shore\" 2026"}).to_string();
    let fetch = json!({"urls": [format!("{base}/census"), format!("{base}/raw/birds/census/main/src/count.py")]}).to_string();
    let say = |text: &str| {
        sse(&[
            json!({"choices":[{"delta":{"content":text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        ])
    };
    let call = |id: &str, name: &str, args: &str| {
        sse(&[
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":args}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        ])
    };
    let (port, _seen) = serve_chat(move |req, idx| {
        if req.get("tools").is_none() {
            return say("Herons");
        }
        match idx {
            0 => call("call_1", "WebSearch", &search),
            1 => call("call_2", "WebFetch", &fetch),
            _ => say("4182 grey herons; the counting script is tools/count.py."),
        }
    });
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_SERVER_URL", leak(format!("http://127.0.0.1:{port}"))),
        ("LLAMA_CODE_SEARCH_ENGINES_URL", leak(base.clone())),
        ("LLAMA_CODE_GITHUB_API_URL", leak(format!("{base}/api"))),
        ("LLAMA_CODE_GITHUB_RAW_URL", leak(format!("{base}/raw"))),
    ]));
    let Some(h) = Harness::start("web-retries", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    h.send_prompt("How many herons did the census count, and where is its counting script?");
    h.wait_idle(120);
    h.wait_js(
        "both steps listed",
        "[...document.querySelectorAll('.tg-text')].some(t => /searched the web for/i.test(t.textContent))",
        10,
    );
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 2", 5);
    h.click_text(".tg-panel .step-head", "Searched the web for");
    h.click_text(".tg-panel .step-head", "Fetched 2 pages");
    let outputs = || -> String {
        serde_json::from_value(h.js("return [...document.querySelectorAll('.tg-panel .step-output')].map(o => o.textContent).join('\\n=====\\n')")).unwrap()
    };
    h.wait_js(
        "both outputs shown",
        "[...document.querySelectorAll('.tg-panel .step-output')].length >= 2",
        5,
    );
    let out = outputs();
    // The search: nothing for the quotes, so the words again without them.
    assert!(
        out.contains("Nothing matched this query, so it was searched again without the quotes: heron census northern shore 2026"),
        "{out}"
    );
    assert!(out.contains("census.example/heron-2026"), "{out}");
    let requests = log.lock().unwrap().clone();
    let yahoo: Vec<&str> = requests.iter().filter(|r| r.starts_with("GET /yahoo?")).map(|r| r.lines().next().unwrap_or("")).collect();
    assert!(yahoo.len() == 2 && yahoo[0].contains("%22heron+census%22") && yahoo[1].contains("p=heron+census+northern+shore+2026"), "{yahoo:?}");
    // The page of menus: loaded in Chrome, where its script gave the text.
    assert!(out.contains("Loaded in: a separate Chrome") && out.contains("4182 grey herons"), "{out}");
    // The missing GitHub file: where a file of its name is.
    assert!(
        out.contains(&format!("Files named count.py at main: tools/count.py ({base}/raw/birds/census/main/tools/count.py)")),
        "{out}"
    );
    assert!(requests.iter().any(|r| r.starts_with("GET /api/repos/birds/census/git/trees/main:src?recursive=1")), "{requests:?}");
    h.screenshot("steps");
}

/// A page cut at the budget ends with the headings further on and their offsets,
/// and the model can go straight to one; a page the site refuses a plain request
/// for and then tells Chrome isn't there is reported as not found, not as refused.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool and Chrome; run with --ignored"]
fn web_fetch_maps_long_pages_and_names_missing_ones() {
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    if !has_chrome() {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    }
    let filler = "The volunteers walked the same paths along the shore as every year, counting from boats and from the bank. ";
    let sections: String = (1..=30)
        .map(|i| {
            let (title, body) = match i {
                27 => ("Nesting".to_string(), "The nests numbered 1907, most of them in the reeds.".to_string()),
                _ => (format!("Stretch {i} of the shore"), filler.repeat(7)),
            };
            format!("<h2>{title}</h2><p>{body}</p>")
        })
        .collect();
    let long = format!("<html><head><title>Heron census</title></head><body><article><h1>Heron census</h1>{sections}</article></body></html>");
    let gone_asked = std::sync::Arc::new(AtomicUsize::new(0));
    let asked = gone_asked.clone();
    let (site, _log) = serve_http(move |path, head| {
        let html = ("Content-Type", "text/html; charset=utf-8".to_string());
        match path {
            "/census" => ("200 OK", vec![html], long.clone()),
            // Refuses the plain request (as Wikipedia does), then says there is no such page.
            "/gone" if head.starts_with("GET ") => {
                if asked.fetch_add(1, Ordering::SeqCst) == 0 {
                    ("403 Forbidden", vec![html], "<html><body><p>Please respect our robot policy.</p></body></html>".into())
                } else {
                    ("404 Not Found", vec![html], "<html><body><h1>Not Found</h1></body></html>".into())
                }
            }
            _ => ("404 Not Found", vec![("Content-Type", "text/plain".to_string())], "404: Not Found".into()),
        }
    });
    let base = format!("http://127.0.0.1:{site}");
    let first = json!({"urls": [format!("{base}/census"), format!("{base}/gone")]}).to_string();
    let say = |text: &str| {
        sse(&[
            json!({"choices":[{"delta":{"content":text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        ])
    };
    let call = |id: &str, args: &str| {
        sse(&[
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":"WebFetch","arguments":args}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        ])
    };
    let census = format!("{base}/census");
    let (port, _seen) = serve_chat(move |req, idx| {
        if req.get("tools").is_none() {
            return say("Herons");
        }
        match idx {
            0 => call("call_1", &first),
            1 => {
                // Go to the section the outline names.
                let sent = req["messages"].to_string();
                let Some(head) = sent.find("  ## Nesting") else {
                    return say("no outline");
                };
                let offset: usize = sent[..head].rsplit("offset=").next().unwrap().parse().unwrap();
                call("call_2", &json!({"urls": [census.clone()], "offset": offset}).to_string())
            }
            _ => say("1907 nests."),
        }
    });
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", leak(format!("http://127.0.0.1:{port}")))]));
    let Some(h) = Harness::start("web-outline", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    h.send_prompt("How many nests did the heron census find?");
    h.wait_idle(120);
    h.wait_js("the reply", "/1907 nests/.test(document.querySelector('.transcript').textContent)", 10);
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 2", 5);
    h.js("document.querySelectorAll('.tg-panel .step-head').forEach(s => s.click())");
    h.wait_js("both outputs shown", "document.querySelectorAll('.tg-panel .step-output').length >= 2", 5);
    let outputs: Vec<String> =
        serde_json::from_value(h.js("return [...document.querySelectorAll('.tg-panel .step-output')].map(o => o.textContent)")).unwrap();
    let (first, second) = (&outputs[0], &outputs[1]);
    // The cut page: the headings after the cut, each with its offset.
    assert!(first.contains("or with a section's offset from the list below") && first.contains("[Sections further on:"), "{first}");
    assert!(first.contains("  ## Stretch 30 of the shore"), "{first}");
    assert!(!first.contains("1907"), "{first}");
    // The missing page: not found, though the plain request was refused.
    assert!(first.contains("HTTP 404 Not Found (in Chrome; the site had turned away a plain request)"), "{first}");
    assert!(!first.contains("refused"), "{first}");
    // Chrome's answer settled it: no more tries as Safari or a link preview.
    assert_eq!(gone_asked.load(Ordering::SeqCst), 2);
    // The second read starts at the section.
    assert!(second.contains("]\n\n## Nesting\n\nThe nests numbered 1907"), "{second}");
    // The end of the first output (the outline and the missing page) in the screenshot.
    h.js("const o = document.querySelector('.tg-panel .step-output pre'); o.scrollTop = o.scrollHeight");
    sleep(Duration::from_millis(300));
    h.screenshot("steps");
}

/// `llama_code mcp` gives other agents (Qwen Code, Claude Code) the app's WebFetch
/// and WebSearch over MCP: the handshake, the tool list, a page, a search that falls
/// back to the other engines, a cancelled call that gets no answer, and a prompt exit
/// when the client closes stdin.
#[test]
#[ignore]
fn mcp_serves_web_fetch_and_search() {
    use serde_json::json;
    use std::io::BufRead;
    let article = "<html><head><title>Heron census</title></head><body><article><h1>Heron census</h1><p>Volunteers counted 4182 grey herons along the northern shore of the lake this year, more than in any year before, and 1907 nests in the reeds.</p><p>The count is done each spring from boats and from the shore, by teams that walk the same paths every year so the numbers can be compared.</p></article></body></html>";
    let yahoo = r#"<html><body><div class="dd algo algo-sr"><div class="compTitle"><a href="https://r.search.yahoo.com/_ylt=A/RU=https%3a%2f%2fcensus.example%2fheron-2026/RK=2/RS=y-"><h3 class="title"><span>Heron census 2026</span></h3></a></div><div class="compText"><p>Volunteers counted 4182 grey herons.</p></div></div></body></html>"#;
    let (site, log) = serve_http(move |path, _| {
        let html = ("Content-Type", "text/html; charset=utf-8".to_string());
        if path == "/census" {
            ("200 OK", vec![html], article.to_string())
        } else if path.starts_with("/yahoo?") {
            ("200 OK", vec![html], yahoo.to_string())
        } else {
            ("404 Not Found", vec![], "not found".into())
        }
    });
    // A page that never comes, on a server of its own.
    let (slow, _) = serve_http(|_, _| {
        sleep(Duration::from_secs(60));
        ("200 OK", vec![], String::new())
    });
    let Some(h) = Harness::start("mcp", Opts::default()) else {
        return;
    };
    let engines = format!("http://127.0.0.1:{site}");
    let mut child = h
        .cli_command(&["mcp"], &[("LLAMA_CODE_SEARCH_ENGINES_URL", &engines)])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("starting llama_code mcp");
    let mut stdin = child.stdin.take().unwrap();
    let (tx, rx) = mpsc::channel::<Value>();
    let stdout = child.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines().map_while(Result::ok) {
            // Every line on stdout is a protocol message.
            let msg: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("not JSON ({e}): {line}"));
            if tx.send(msg).is_err() {
                break;
            }
        }
    });
    let mut send = move |m: Value| writeln!(stdin, "{m}").and_then(|_| stdin.flush()).unwrap();
    let recv = |secs: u64| rx.recv_timeout(Duration::from_secs(secs)).expect("an answer from llama_code mcp");

    send(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}));
    let r = recv(30);
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18", "{r}");
    send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    send(json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}));
    let r = recv(10);
    let names: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["WebFetch", "WebSearch"], "{r}");

    send(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"WebFetch","arguments":{"urls":[format!("http://127.0.0.1:{site}/census")]}}}));
    let r = recv(60);
    assert_eq!(r["id"], 3);
    assert_eq!(r["result"]["isError"], false, "{r}");
    let text = r["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("Title: Heron census") && text.contains("4182 grey herons"), "{text}");

    // Google in the user's Chrome isn't used in tests: the other engines answer.
    send(json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"WebSearch","arguments":{"query":"heron census 2026"}}}));
    let r = recv(60);
    assert_eq!(r["id"], 4);
    let text = r["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("census.example/heron-2026") && text.contains("From: Yahoo"), "{text}");
    assert!(log.lock().unwrap().iter().any(|l| l.starts_with("GET /yahoo?p=heron+census+2026")));

    // Only the app's web tools are served.
    send(json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"Bash","arguments":{"command":"true"}}}));
    assert_eq!(recv(10)["error"]["code"], -32602);

    // A cancelled call is stopped and never answered; the server goes on.
    send(json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"WebFetch","arguments":{"urls":[format!("http://127.0.0.1:{slow}/never")]}}}));
    sleep(Duration::from_millis(500));
    send(json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":6,"reason":"user stopped"}}));
    send(json!({"jsonrpc":"2.0","id":7,"method":"ping"}));
    let r = recv(10);
    assert_eq!(r["id"], 7, "{r}");
    assert!(rx.recv_timeout(Duration::from_secs(2)).is_err(), "the cancelled call was answered");

    // The client closing stdin ends the server at once.
    drop(send);
    let t0 = Instant::now();
    while child.try_wait().unwrap().is_none() {
        assert!(t0.elapsed() < Duration::from_secs(5), "llama_code mcp still running after stdin closed");
        sleep(Duration::from_millis(50));
    }
}

/// Desktops the app can't fully serve: on Wayland without KWin (played by
/// `LLAMA_CODE_WINDOW_HIDING=no`) Settings → Web offers to show Chrome's page
/// windows, and until then WebSearch doesn't ask Google in the user's Chrome but the
/// other engines; Settings → General's compatible drawing is saved; a Chrome that
/// is only a Flatpak (a stand-in system root, no Chrome on PATH) is named as one the
/// app can't use.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn settings_for_other_desktops_and_browsers() {
    let yahoo = r#"<div class="dd algo algo-sr"><div class="compTitle"><a href="https://r.search.yahoo.com/x/RU=https%3a%2f%2fbirds.example%2fherons/RK=2/RS=x-"><h3><span>Herons of the lake</span></h3></a></div><div class="compText"><p>Where they nest.</p></div></div>"#;
    let (engines, _log) = serve_http(move |path, _| {
        if path.starts_with("/yahoo?") {
            ("200 OK", vec![("Content-Type", "text/html".to_string())], yahoo.to_string())
        } else {
            ("404 Not Found", vec![], "not found".into())
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let flatpak = dir.path().join("root/var/lib/flatpak/exports/bin/com.google.Chrome");
    std::fs::create_dir_all(flatpak.parent().unwrap()).unwrap();
    std::fs::write(&flatpak, "").unwrap();
    // A PATH without Chrome.
    let bin = dir.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    for tool in ["bash", "sh", "git", "tar", "env", "cat", "ls"] {
        let real = String::from_utf8(Command::new("sh").args(["-c", &format!("command -v {tool}")]).output().unwrap().stdout).unwrap();
        if !real.trim().is_empty() {
            std::os::unix::fs::symlink(real.trim(), bin.join(tool)).unwrap();
        }
    }
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let engines_url = leak(format!("http://127.0.0.1:{engines}"));
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_WINDOW_HIDING", "no"),
        ("LLAMA_CODE_SEARCH_ENGINES_URL", engines_url),
    ]));
    let Some(h) = Harness::start("desktops", Opts { env, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click("#compatible-display");
    h.wait_js("compatible drawing on", "document.getElementById('compatible-display')?.getAttribute('aria-checked') === 'true'", 5);
    assert!(std::fs::read_to_string(&h.cfg_file).unwrap().contains("compatible_display = true"));

    h.click_text(".settings-nav-item", "Web");
    h.click_text("#web-browser button", "Your Chrome");
    h.wait_js("page windows row", "!!document.getElementById('show-page-windows')", 10);
    assert!(h.js_bool("document.getElementById('show-page-windows').getAttribute('aria-checked') === 'false'"));
    h.screenshot("web");
    // Off: Google in the user's Chrome isn't asked; the other engines answer.
    let out = h.cli_with(&["web-search", "herons"], env);
    assert!(out.contains("From: Yahoo") && out.contains("not asked: on this desktop (Wayland without KDE's KWin)"), "{out}");
    assert!(out.contains("birds.example/herons"), "{out}");
    // On: the user's Chrome is tried (the extension isn't set up here).
    h.click("#show-page-windows");
    h.wait_js("windows allowed", "document.getElementById('show-page-windows')?.getAttribute('aria-checked') === 'true'", 5);
    assert!(std::fs::read_to_string(&h.cfg_file).unwrap().contains("show_page_windows = true"));
    let out = h.cli_with(&["web-search", "herons"], env);
    assert!(out.contains("it isn't connected"), "{out}");
    drop(h);

    // Only a Flatpak Chrome: named, with what to install instead.
    let path = leak(bin.display().to_string());
    let root = leak(dir.path().join("root").display().to_string());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("PATH", path), ("LLAMA_CODE_SYSTEM_ROOT", root)]));
    let Some(h) = Harness::start("flatpak-chrome", Opts { env, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Web");
    h.wait_js(
        "flatpak named",
        "document.querySelector('.settings-content').textContent.includes(\"Google Chrome (Flatpak) is installed, but the app can't use a Flatpak or Snap browser yet\")",
        10,
    );
    h.screenshot("flatpak");
    h.click_text(".settings-nav-item", "System");
    h.wait_js(
        "system names it",
        "[...document.querySelectorAll('.set-row')].some(r => r.textContent.includes('Chrome or Chromium') && r.textContent.includes('found Google Chrome (Flatpak)'))",
        15,
    );
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn settings_web_browser_choice() {
    if !has_chrome() {
        eprintln!("skipping: no Chrome or Chromium installed");
        return;
    }
    let Some(h) = Harness::start("webset", Opts::default()) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Web");
    h.wait_js(
        "web section",
        "document.querySelector('.settings-content').textContent.includes('Load pages in a browser')",
        5,
    );
    // The tests' config uses the separate Chrome.
    assert!(h.js_bool("document.querySelector('#web-browser button.on').textContent === 'Separate'"));
    let saved = || std::fs::read_to_string(&h.cfg_file).unwrap();
    h.click_text("#web-browser button", "Off");
    h.wait_js("off", "document.querySelector('#web-browser button.on').textContent === 'Off'", 5);
    assert!(saved().contains("web_browser = \"off\""), "{}", saved());
    // Your Chrome: set up the extension, then the steps to load it.
    h.click_text("#web-browser button", "Your Chrome");
    h.wait_js("yours", "document.querySelector('#web-browser button.on').textContent === 'Your Chrome'", 5);
    assert!(saved().contains("web_browser = \"yours\""), "{}", saved());
    h.wait_js("set-up button", "!!document.getElementById('ext-setup')", 5);
    h.screenshot("not-set-up");
    h.click("#ext-setup");
    let env: std::collections::HashMap<_, _> = h.web_env().into_iter().collect();
    let ext = env["LLAMA_CODE_BROWSER_DIR"].join("extension");
    h.wait_js(
        "steps",
        &format!("document.getElementById('ext-steps')?.textContent.includes({:?})", ext.display().to_string()),
        5,
    );
    assert!(h.js_bool("document.getElementById('ext-status').textContent.includes('Not connected')"));
    assert!(ext.join("manifest.json").is_file() && ext.join("background.js").is_file());
    let host: Value = serde_json::from_str(
        &std::fs::read_to_string(env["LLAMA_CODE_NATIVE_HOSTS_DIR"].join("com.llama_code.browser.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(host["allowed_origins"][0], "chrome-extension://epgljopfbmecbooldgjbfnknbkkoepja/");
    h.screenshot("steps");
    // Search finds it.
    h.click("#settings-search");
    h.type_text("chrome");
    h.wait_js("search", "!!document.getElementById('web-browser')", 5);
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn web_fetch_asks_per_site_and_reads_pages() {
    let Some(h) = Harness::start(
        "webfetch",
        Opts {
            mode: "ask",
            ..Opts::model()
        },
    ) else {
        return;
    };
    let article = "<html><head><title>Field notes</title></head><body>\
        <nav><a href=\"/\">Home</a> <a href=\"/about\">About</a></nav>\
        <article><h1>Field notes</h1>\
        <p>We walked along the shore of the lake in the early morning and counted the birds that were feeding in the shallow water near the reeds.</p>\
        <p>Most of them were herons, standing still for minutes at a time before striking at the fish. The secret code word is PELICAN-7.</p>\
        <p>Later the wind picked up and most of the birds moved to the far side of the lake, where the water is calmer and the reeds are taller.</p>\
        </article><footer>Copyright notice</footer></body></html>";
    let (port, log) = serve_pages(vec![
        ("/notes", "text/html; charset=utf-8", article.to_string()),
        ("/count", "text/plain", "There are 4182 herons on the lake.".to_string()),
    ]);

    // Ask mode: the first fetch from a site asks, naming the site.
    h.send_prompt(&format!(
        "Use the WebFetch tool to read http://127.0.0.1:{port}/notes and reply with only the secret code word written on that page."
    ));
    h.wait_js(
        "permission card for WebFetch",
        "document.querySelector('.perm-card .perm-q')?.textContent === 'Allow fetching 127.0.0.1?'",
        240,
    );
    assert!(h.js_bool(&format!(
        "document.querySelector('.perm-card .perm-urls').textContent.includes('127.0.0.1:{port}/notes')"
    )));
    assert!(log.lock().unwrap().is_empty(), "fetched before permission was granted");
    h.screenshot("permission");
    h.click_text(".perm-actions .btn", "Always allow 127.0.0.1");
    h.wait_idle(240);
    h.wait_js(
        "answer from the page",
        "[...document.querySelectorAll('.transcript .md')].pop()?.textContent.includes('PELICAN-7')",
        10,
    );
    // The request went out looking like Chrome.
    let first = log.lock().unwrap().first().cloned().expect("the page was requested");
    assert!(first.contains("Chrome/"), "user agent: {first}");
    assert!(first.to_ascii_lowercase().contains("sec-ch-ua"), "headers: {first}");
    // The tool line names the site.
    h.wait_js(
        "group summary",
        "[...document.querySelectorAll('.tg-text')].some(t => /fetched 127\\.0\\.0\\.1/i.test(t.textContent))",
        10,
    );
    assert!(h.js_bool("[...document.querySelectorAll('.tg-name')].some(n => n.textContent === '127.0.0.1')"));

    // The site is allowed for the rest of the session: no second prompt.
    h.send_prompt(&format!(
        "Use WebFetch to read http://127.0.0.1:{port}/count and reply with only the number of herons."
    ));
    let t = Instant::now();
    while !h.js_bool("!!document.querySelector('.cmp-icon.stop')") && t.elapsed() < Duration::from_secs(10) {
        sleep(Duration::from_millis(100));
    }
    while h.js_bool("!!document.querySelector('.cmp-icon.stop')") && t.elapsed() < Duration::from_secs(240) {
        assert!(
            !h.js_bool("!!document.querySelector('.perm-card')"),
            "asked again for an allowed site"
        );
        sleep(Duration::from_millis(200));
    }
    h.wait_idle(60);
    h.wait_js(
        "second answer",
        "[...document.querySelectorAll('.transcript .md')].pop()?.textContent.includes('4182')",
        10,
    );
    assert!(log.lock().unwrap().iter().any(|r| r.starts_with("GET /count")));
    // Expanded, the first fetch is titled by its site and opens to the page text.
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 1", 5);
    h.click_text(".tg-panel .step-head", "Fetched 127.0.0.1");
    h.wait_js(
        "page text shown",
        "[...document.querySelectorAll('.tg-panel .step-output')].some(o => o.textContent.includes('PELICAN-7') && o.textContent.includes('Title: Field notes'))",
        5,
    );
    assert!(
        !h.js_bool("[...document.querySelectorAll('.tg-panel .step-output')].some(o => o.textContent.includes('Copyright notice'))"),
        "the footer is left out"
    );
    h.screenshot("done");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn queued_message_is_sent_after_current_run() {
    let Some(h) = Harness::start(
        "queue",
        Opts::model(),
    ) else {
        return;
    };

    h.send_prompt("Write a short poem about llamas, about 12 lines.");
    h.wait_js(
        "run started",
        "!!document.querySelector('.cmp-icon.stop')",
        10,
    );
    h.type_text("Reply with only the word banana.");
    h.key("Return");
    h.wait_js(
        "message queued",
        "document.querySelectorAll('.queued-item').length === 1",
        5,
    );
    assert!(
        h.js_bool("document.querySelectorAll('.user-bubble').length === 1"),
        "queued message must not be sent yet"
    );

    h.wait_js(
        "queued message sent",
        "document.querySelectorAll('.user-bubble').length === 2",
        300,
    );
    h.wait_js(
        "queue empty",
        "document.querySelectorAll('.queued-item').length === 0",
        5,
    );
    h.wait_idle(300);
    h.wait_js(
        "second answer",
        "[...document.querySelectorAll('.md')].pop()?.textContent.toLowerCase().includes('banana')",
        10,
    );
    h.screenshot("done");
}

#[test]
#[ignore = "builds llama.cpp from upstream (updates the real install); run explicitly"]
fn update_llama_cpp_from_banner() {
    let before = installed_sha().expect("llama.cpp must already be installed");
    let remote = remote_sha();
    assert_eq!(remote.len(), 40, "could not read upstream HEAD");
    if remote == before {
        eprintln!("llama.cpp is already at {remote}; nothing to update");
        return;
    }
    let Some(h) = Harness::start(
        "update",
        Opts {
            server: Server::Own,
            check_updates: true,
            ..Opts::model()
        },
    ) else {
        return;
    };

    h.wait_js("update banner", "!!document.querySelector('.strip') && document.querySelector('.strip').textContent.includes('update available')", 60);
    assert!(h.js_bool(&format!(
        "document.querySelector('.strip').textContent.includes({:?})",
        &remote[..7]
    )));
    h.click_text(".strip .btn", "Build update");
    h.wait_js(
        "build started",
        "document.querySelector('.strip')?.textContent.includes('Building')",
        30,
    );
    h.screenshot("building");

    // Wait for the build to finish (incremental CUDA builds take minutes).
    let t = Instant::now();
    loop {
        if h.js_bool("!!document.querySelector('.strip.error')") {
            let shot = h.screenshot("build-error");
            panic!("build failed, see {}", shot.display());
        }
        if !h.js_bool("!!document.querySelector('.strip')") {
            break;
        }
        assert!(
            t.elapsed() < Duration::from_secs(60 * 60),
            "build did not finish within an hour"
        );
        sleep(Duration::from_secs(5));
    }
    let after = installed_sha().unwrap();
    assert_eq!(
        after, remote,
        "builds/current should point at upstream HEAD"
    );
    assert!(
        user_data_dir()
            .join("builds")
            .join(&before)
            .join("llama-server")
            .is_file(),
        "previous build kept as fallback"
    );
    h.wait_js(
        "footer shows new commit",
        &format!(
            "document.querySelector('.side-footer-sub')?.textContent.includes({:?})",
            &after[..7]
        ),
        10,
    );

    // The next message starts llama-server from the new build.
    h.send_prompt("Reply with only the word ready.");
    h.wait_idle(300);
    h.wait_js(
        "answer",
        "[...document.querySelectorAll('.md')].pop()?.textContent.toLowerCase().includes('ready')",
        10,
    );
    let procs = Command::new("pgrep")
        .args(["-af", "llama-server"])
        .output()
        .unwrap();
    let procs = String::from_utf8_lossy(&procs.stdout);
    assert!(
        procs.contains(&format!("builds/{after}/llama-server")),
        "llama-server not running from new build:\n{procs}"
    );
    h.screenshot("done");
    let mut h = h;
    h.kill_app_and_check_server_exits();
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn compact_command_keeps_earlier_facts() {
    let Some(h) = Harness::start(
        "compact",
        Opts::model(),
    ) else {
        return;
    };

    h.send_prompt("Remember this secret code word for later: PELICAN-42. Reply with just OK.");
    h.wait_idle(300);
    h.send_prompt("Also note that the deploy target is staging-7. Reply with just OK.");
    h.wait_idle(300);

    // Typing a slash shows the command menu.
    h.click(".cmp-input");
    h.type_text("/comp");
    h.wait_js("slash menu", "!!document.querySelector('.slash-menu') && document.querySelector('.slash-menu .slash-cmd')?.textContent === 'compact'", 5);
    h.key("Return");
    h.wait_js(
        "compaction divider",
        "!!document.querySelector('.compact-divider')",
        300,
    );
    h.wait_idle(60);
    assert!(
        h.js_bool("document.querySelectorAll('.user-bubble').length === 2"),
        "/compact must not be sent as a message"
    );

    // The summary is shown on demand and contains the fact.
    h.click(".compact-line");
    h.wait_js(
        "summary visible",
        "!!document.querySelector('.compact-summary')",
        5,
    );
    assert!(
        h.js_bool("document.querySelector('.compact-summary').textContent.includes('PELICAN-42')"),
        "summary should keep the secret word"
    );
    assert!(
        h.js_bool("document.querySelector('.compact-summary').textContent.includes('Recorded state')"),
        "the app's ledger is shown under the summary"
    );
    h.screenshot("divider");

    // After compaction the model still knows it (only via the summary).
    h.send_prompt("What was the secret code word I gave you earlier? Reply with just the word.");
    h.wait_idle(300);
    h.wait_js(
        "answer from summary",
        "[...document.querySelectorAll('.md')].pop()?.textContent.includes('PELICAN-42')",
        10,
    );

    // The context menu breaks the context down.
    h.click(".ctx-ring");
    h.wait_js(
        "context breakdown",
        "!!document.querySelector('.ctx-rows') && document.querySelector('.ctx-rows').textContent.includes('System and tools') && document.querySelector('.ctx-rows').textContent.includes('Summary and notes')",
        5,
    );
    assert!(h.js_bool("document.body.innerText.includes('Compacted 1 time')"));
    h.screenshot("context-menu");
    h.key("Escape");

    // A focus can be given after /compact.
    h.send_prompt("/compact the deploy target");
    h.wait_js(
        "second divider",
        "document.querySelectorAll('.compact-divider').length === 2",
        300,
    );
    h.wait_idle(60);
    let dividers = "document.querySelectorAll('.compact-line')";
    h.js(&format!("{dividers}[{dividers}.length - 1].click(); return true;"));
    h.wait_js(
        "focused summary",
        "[...document.querySelectorAll('.compact-summary')].some(e => e.textContent.includes('Focus: the deploy target'))",
        5,
    );
    assert!(
        h.js_bool("document.querySelectorAll('.user-bubble').length === 3"),
        "/compact with a focus must not be sent as a message"
    );
    h.screenshot("done");
}

/// Log lines with one marker line, for the auto-compaction test.
fn log_text(marker: &str, at: usize) -> String {
    (1..=180)
        .map(|i| {
            if i == at {
                format!("2026-01-01 12:{:02}:{:02} {marker} worker {i} stopped\n", i / 60, i % 60)
            } else {
                format!(
                    "2026-01-01 12:{:02}:{:02} INFO worker {i} processed batch {}\n",
                    i / 60,
                    i % 60,
                    i * 7
                )
            }
        })
        .collect()
}

/// `text` as the Read tool returns it (`N\tline`).
fn numbered(text: &str) -> String {
    text.lines()
        .enumerate()
        .map(|(i, l)| format!("{}\t{l}\n", i + 1))
        .collect()
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn auto_compaction_mid_task() {
    // Compact at 60% of the 16k window. The session starts from a saved history
    // with two long file reads (about 70% of the window, but only two tool
    // outputs, so clearing them can't help): the first request of the next task
    // must be preceded by a model summary, whatever tools the model picks.
    let Some(mut h) = Harness::start(
        "autocompact",
        Opts {
            env: &[("LLAMA_CODE_COMPACT_AT", "0.6")],
            ..Opts::model()
        },
    ) else {
        return;
    };
    let log1 = log_text("ERROR-CODE", 137);
    let log2 = log_text("WARN-CODE", 58);
    std::fs::write(h.project.join("big_log.txt"), &log1).unwrap();
    std::fs::write(h.project.join("big_log2.txt"), &log2).unwrap();
    let read = |id: &str, file: &str| {
        serde_json::json!({"role": "assistant", "tool_calls": [{"id": id, "type": "function",
            "function": {"name": "Read", "arguments": format!("{{\"file_path\":\"{file}\"}}")}}]})
    };
    let reply = |t: &str| serde_json::json!({"role": "assistant", "content": t});
    let messages = serde_json::json!([
        {"role": "user", "content": "Session rule: every file you create must begin with the exact line `# owner: team-heron`. First task: read big_log.txt and tell me the line number of the line that contains ERROR-CODE. Reply with just the number."},
        read("r1", "big_log.txt"),
        {"role": "tool", "tool_call_id": "r1", "content": numbered(&log1)},
        reply("137"),
        {"role": "user", "content": "Now read big_log2.txt and tell me the line number of the line that contains WARN-CODE. Reply with just the number."},
        read("r2", "big_log2.txt"),
        {"role": "tool", "tool_call_id": "r2", "content": numbered(&log2)},
        reply("58"),
    ]);
    h.open_saved_session("autocompact-session", "Log line numbers", messages);

    h.send_prompt(
        "Create the file report.py: a Python script that prints the two line numbers you found, one per line. Then run it with python3 and show me the output.",
    );
    h.wait_js(
        "automatic compaction",
        "[...document.querySelectorAll('.compact-label')].some(e => e.textContent.includes('automatically'))",
        300,
    );
    h.wait_idle(400);
    let report = std::fs::read_to_string(h.project.join("report.py")).expect("report.py written");
    // What the compaction kept, for failures.
    let saved: Value = serde_json::from_str(
        &std::fs::read_to_string(h.sessions.join("autocompact-session.json")).unwrap(),
    )
    .unwrap();
    let diag = saved["compactions"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| format!("--- compaction at {} ---\n{}\n{}", c["at"], c["summary"], c["ledger"]))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(saved["compactions"][0]["at"], 8, "summarized up to the new task\n{diag}");
    // Compacted before the new task's first request: the part kept verbatim is just
    // that request, which has no thinking to drop, so the new steps' thinking is
    // sent from there on.
    assert_eq!(saved["compactions"][0]["thinking_before"], 8, "{diag}");
    assert!(
        report.trim_start().starts_with("# owner: team-heron"),
        "the session rule from the first message survives compaction:\n{report}\n{diag}"
    );
    assert!(report.contains("137") && report.contains("58"), "{report}\n{diag}");

    h.send_prompt(
        "Without using any tools: what rule did I give you for files you create? Reply in one short sentence.",
    );
    h.wait_idle(300);
    h.wait_js(
        "rule remembered",
        "[...document.querySelectorAll('.transcript .md')].pop()?.textContent.includes('team-heron')",
        10,
    );
    // The divider shows what the app recorded.
    h.js("document.querySelector('.compact-line').click(); return true;");
    h.wait_js(
        "ledger quotes the rule",
        "[...document.querySelectorAll('.compact-summary')].some(e => e.textContent.includes('Recorded state') && e.textContent.includes('team-heron'))",
        5,
    );
    h.screenshot("done");
}

impl Harness {
    /// Save a session with these messages and restart the app on it.
    fn open_saved_session(&mut self, id: &str, title: &str, messages: Value) {
        let session = serde_json::json!({
            "id": id,
            "title": title,
            "project": self.project,
            "created": "2026-11-24T10:00:00+00:00",
            "updated": "2026-11-24T10:00:00+00:00",
            "messages": messages,
        });
        std::fs::write(self.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
        self.reopen_session(id);
        self.wait_js(
            "saved session open",
            &format!("!!document.querySelector('.user-bubble') && document.title !== '' && document.body.innerText.includes({title:?})"),
            30,
        );
    }

    /// Restart the app on the saved session `id`.
    fn reopen_session(&mut self, id: &str) {
        self.stop_app();
        let cfg: String = std::fs::read_to_string(&self.cfg_file)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("last_session"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&self.cfg_file, format!("last_session = \"{id}\"\n{cfg}\n")).unwrap();
        self.launch_app();
    }

    fn config(&self) -> toml::Value {
        toml::from_str(&std::fs::read_to_string(&self.cfg_file).unwrap()).unwrap()
    }

    /// Settings stored for the configured model.
    fn model_cfg(&self) -> Option<toml::Value> {
        let c = self.config();
        let key = Path::new(c.get("model_path")?.as_str()?)
            .file_stem()?
            .to_string_lossy()
            .to_string();
        c.get("models")?.get(&key).cloned()
    }

    fn set_field(&self, id: &str, value: &str) {
        let old = self.js(&format!("return document.getElementById('{id}').value;"));
        self.click(&format!("#{id}"));
        // Keys sent before the click lands go to the field that had focus (under
        // load, the one the previous set_field's Tab moved to).
        self.wait_js(&format!("{id} focused"), &format!("document.activeElement?.id === '{id}'"), 5);
        self.xdo(&["key", "ctrl+a", "BackSpace"]);
        if !value.is_empty() {
            self.type_text(value);
        }
        self.wait_js(
            &format!("{id} typed"),
            &format!("document.getElementById('{id}').value === {}", Value::from(value)),
            5,
        );
        let before = std::fs::read_to_string(&self.cfg_file).unwrap_or_default();
        self.key("Tab");
        // Saved when the field loses focus; an unchanged value doesn't rewrite it.
        if old.as_str() == Some(value) {
            return;
        }
        let t = Instant::now();
        while std::fs::read_to_string(&self.cfg_file).unwrap_or_default() == before {
            if t.elapsed() > Duration::from_secs(5) {
                let shot = self.screenshot(&format!("fail-{id}_saved"));
                panic!("[{}] {id} = {value:?} was not saved\n  screenshot: {}", self.name, shot.display());
            }
            sleep(Duration::from_millis(50));
        }
    }
}

/// A PNG with "CODE 7381" in blue and a red circle (needs ImageMagick).
fn test_png() -> Vec<u8> {
    test_png_with("CODE 7381")
}

/// A PNG with `text` in blue and a red circle.
fn test_png_with(text: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("t.png");
    let ok = Command::new("convert")
        .args([
            "-size",
            "640x360",
            "xc:white",
            "-fill",
            "#1f5fd1",
            "-pointsize",
            "72",
        ])
        .args(["-annotate", "+60+150", text])
        .args(["-fill", "#e0402a", "-draw", "circle 520,270 520,220"])
        .arg(&p)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "ImageMagick convert is needed for this test");
    std::fs::read(p).unwrap()
}

/// Settings → Model → Model source: OpenRouter swaps the llama.cpp settings for
/// its own (key, model, context limit), checks the key with OpenRouter and keeps
/// it in its own file only the user can read; the Sampling section's effort
/// levels come from OpenRouter's model list. Back to Local brings everything back.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn openrouter_settings() {
    use std::os::unix::fs::PermissionsExt;
    let (url, _seen) = serve_openrouter(|_, _| String::new());
    let Some(h) = Harness::start("openrouter-settings", Opts { env: openrouter_env(url), ..Default::default() }) else {
        return;
    };
    let content = |text: &str| format!("document.querySelector('.settings-content').textContent.includes({})", Value::from(text));
    let nav_has = |label: &str| {
        h.js_bool(&format!("[...document.querySelectorAll('.settings-nav-item')].some(b => b.textContent.trim() === '{label}')"))
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("source row", "!!document.querySelector('#model-source button.on')", 10);
    assert!(h.js_bool("document.querySelector('#model-source button.on').textContent === 'Local'"));
    assert!(nav_has("llama.cpp"));

    h.click_text("#model-source button", "OpenRouter");
    h.wait_js("OpenRouter settings", "!!document.querySelector('#or-key') && !document.querySelector('#ctx-size')", 10);
    h.wait_js("no key yet", &content("Create one at openrouter.ai/settings/keys"), 5);
    assert!(!nav_has("llama.cpp"), "llama.cpp's settings don't apply");
    assert_eq!(h.config()["model_source"].as_str(), Some("openrouter"));
    h.screenshot("no-key");

    // A key OpenRouter refuses, then a good one (Enter saves).
    let key_file = h.cfg_file.with_file_name("openrouter-key");
    let enter_key = |key: &str| {
        h.click("#or-key");
        h.wait_js("key field focused", "document.activeElement?.id === 'or-key'", 5);
        h.type_text(key);
        h.key("Return");
    };
    enter_key("sk-or-wrong");
    h.wait_js("refused", &content("OpenRouter refused the key"), 10);
    assert_eq!(std::fs::read_to_string(&key_file).unwrap(), "sk-or-wrong");
    enter_key("sk-or-test");
    h.wait_js("key works", &content("Works · $4.25 left on this key"), 10);
    assert_eq!(std::fs::read_to_string(&key_file).unwrap(), "sk-or-test", "replaced");
    assert_eq!(std::fs::metadata(&key_file).unwrap().permissions().mode() & 0o777, 0o600);
    assert!(h.js_bool("document.querySelector('#or-key').value === ''"), "the field is cleared");
    assert!(!std::fs::read_to_string(&h.cfg_file).unwrap().contains("sk-or"), "not in the config");

    // The model, looked up in OpenRouter's list; a context limit for it.
    h.set_field("or-model", "test/model");
    h.wait_js("model found", &content("Test: Model · 40,960 tokens of context · $1.00 in, $2.00 out per million tokens"), 10);
    assert_eq!(h.config()["openrouter"]["model"].as_str(), Some("test/model"));
    h.set_field("or-max-context", "20000");
    assert_eq!(h.config()["openrouter"]["models"]["test/model"]["max_context"].as_integer(), Some(20000));
    h.screenshot("openrouter");

    // Its effort levels, from the model list, saved with its settings.
    h.click_text(".settings-nav-item", "Sampling");
    h.wait_js("sampling", "!!document.querySelector('#s-temperature')", 10);
    let levels = h.js("return [...document.querySelectorAll('.settings-content .segmented button')].map(b => b.textContent);");
    assert_eq!(levels, serde_json::json!(["Low", "Medium", "High"]));
    assert!(h.js_bool("document.querySelector('.settings-content .segmented button.on')?.textContent === 'Medium'"), "the model's default");
    h.click_text(".settings-content .segmented button", "High");
    h.wait_js("high", "document.querySelector('.settings-content .segmented button.on')?.textContent === 'High'", 5);
    h.set_field("s-temperature", "0.4");
    let m = &h.config()["openrouter"]["models"]["test/model"];
    assert_eq!(m["effort"].as_str(), Some("high"));
    assert_eq!(m["sampling"]["temperature"].as_float(), Some(0.4));

    // Back to the local model.
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("model section", "!!document.querySelector('#model-source')", 10);
    h.click_text("#model-source button", "Local");
    h.wait_js("local settings", "!document.querySelector('#or-key')", 10);
    assert_eq!(h.config()["model_source"].as_str(), Some("local"));
    assert!(nav_has("llama.cpp"));
    assert_eq!(h.config()["openrouter"]["model"].as_str(), Some("test/model"), "kept for next time");
    h.screenshot("local-again");
}

/// The Models page's OpenRouter tab: the models that can use tools, searched,
/// filtered and sorted; "Use" makes one the model and OpenRouter the source. The
/// composer's model menu then lists it under "OpenRouter" with its effort levels,
/// and switches between it and a local model.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn openrouter_model_picker() {
    let (url, _seen) = serve_openrouter(|_, _| String::new());
    let Some(h) = Harness::start("openrouter-picker", Opts { env: openrouter_env(url), ..Default::default() }) else {
        return;
    };
    let ids = || -> Vec<String> {
        serde_json::from_value(h.js("return [...document.querySelectorAll('#or-models .row')].map(r => r.dataset.id);")).unwrap()
    };
    let wait_ids = |what: &str, want: &[&str]| {
        h.wait_js(what, &format!("JSON.stringify([...document.querySelectorAll('#or-models .row')].map(r => r.dataset.id)) === {:?}", serde_json::to_string(want).unwrap()), 5);
    };
    h.click_text(".side-item", "Models");
    h.wait_js("models page", "!!document.querySelector('#models-tab button.on')", 10);
    assert!(h.js_bool("document.querySelector('#models-tab button.on').textContent === 'On this computer'"), "opens on the source in use");
    h.click_text("#models-tab button", "OpenRouter");
    wait_ids("newest first, tools only", &["free/coder:free", "vision/seer", "test/model"]);
    assert!(h.js_bool("document.querySelector('#or-count').textContent === '3 models'"));
    assert!(h.js_bool("document.querySelector('#or-menu .mp-empty')?.textContent.includes('model menu')"), "nothing in the menu yet");
    assert!(h.js_bool("document.querySelector('.row-note')?.textContent.includes('API key')"), "no key yet");
    h.screenshot("list");

    h.click("#or-search");
    h.wait_js("search focused", "document.activeElement?.id === 'or-search'", 5);
    h.type_text("CODER free");
    wait_ids("searched", &["free/coder:free"]);
    h.xdo(&["key", "ctrl+a", "BackSpace"]);
    wait_ids("all again", &["free/coder:free", "vision/seer", "test/model"]);
    h.click("#or-images");
    wait_ids("reads images", &["vision/seer"]);
    h.click("#or-images");
    h.click("#or-thinks");
    wait_ids("thinks", &["vision/seer", "test/model"]);
    h.click("#or-thinks");
    h.click_text("#or-sort button", "Cheapest");
    wait_ids("cheapest", &["free/coder:free", "test/model", "vision/seer"]);
    h.click_text("#or-sort button", "Most context");
    wait_ids("most context", &["vision/seer", "free/coder:free", "test/model"]);
    assert_eq!(ids().len(), 3);
    // One maker's models.
    h.click("#or-maker");
    h.wait_js("makers", "[...document.querySelectorAll('.mp-maker-list .menu-item')].length === 4", 5);
    h.screenshot("makers");
    h.js("[...document.querySelectorAll('.mp-maker-list .menu-item')].find(e => e.textContent.startsWith('Vision')).click(); return true;");
    wait_ids("one maker", &["vision/seer"]);
    assert!(h.js_bool("document.querySelector('#or-count').textContent === '1 of 3 models' && document.querySelector('#or-maker').textContent === 'Vision'"));
    // Its details: the description, and a place in the model menu without using it.
    h.js("document.querySelector('#or-models .row[data-id=\"vision/seer\"] .row-title').click(); return true;");
    h.wait_js("details", "document.querySelector('.or-details')?.textContent.includes('Sees images and thinks hard')", 5);
    assert!(h.js_bool("document.querySelector('.or-details').textContent.includes('Effort: Low, High')"));
    h.screenshot("details");
    h.js("[...document.querySelectorAll('.or-details .btn')].find(b => b.textContent === 'Add to menu').click(); return true;");
    h.wait_js("in the menu", "!!document.querySelector('#or-menu .row[data-id=\"vision/seer\"]')", 5);
    assert_eq!(h.config()["openrouter"]["recent"].as_array().unwrap().len(), 1);
    assert!(h.config()["openrouter"].get("model").is_none(), "added, not used");
    // And out again.
    h.js("document.querySelector('#or-menu .row[data-id=\"vision/seer\"] .mp-x').click(); return true;");
    h.wait_js("out of the menu", "!document.querySelector('#or-menu .row')", 5);
    assert!(h.config()["openrouter"]["recent"].as_array().is_none_or(|r| r.is_empty()));
    h.click("#or-maker");
    h.wait_js("makers", "!!document.querySelector('.mp-maker-list .menu-item')", 5);
    h.js("document.querySelector('.mp-maker-list .menu-item').click(); return true;");
    wait_ids("all makers", &["vision/seer", "free/coder:free", "test/model"]);

    // The main buttons like Settings' (white), not clay.
    assert_eq!(
        h.js("return getComputedStyle(document.querySelector('#or-models .btn.primary')).backgroundColor;"),
        "rgb(238, 238, 238)"
    );
    // Use one: it becomes the model, and OpenRouter the source.
    h.js("document.querySelector('#or-models .row[data-id=\"vision/seer\"] .btn').click(); return true;");
    h.wait_js("active", "document.querySelector('#or-models .row.active')?.dataset.id === 'vision/seer'", 5);
    let c = h.config();
    assert_eq!(c["model_source"].as_str(), Some("openrouter"));
    assert_eq!(c["openrouter"]["model"].as_str(), Some("vision/seer"));
    assert_eq!(c["openrouter"]["recent"].as_array().unwrap().len(), 1);
    h.wait_js("active in the menu", "!!document.querySelector('#or-menu .row.active[data-id=\"vision/seer\"] .badge')", 5);
    assert!(!h.js_bool("!!document.querySelector('#or-menu .row.active .mp-x')"), "the model in use stays");
    sleep(Duration::from_millis(300));
    h.screenshot("used");

    // The composer: its name and effort levels; then a local model and back.
    h.click_text(".side-item", "New");
    h.wait_js("composer", "document.querySelector('#model-btn')?.textContent.includes('Seer')", 10);
    assert!(h.js_bool("document.querySelector('#model-btn').textContent.includes('High')"), "the model's default effort");
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    assert!(h.js_bool("[...document.querySelectorAll('.model-menu-keys .menu-heading')].some(e => e.textContent === 'OpenRouter')"));
    assert!(h.js_bool("!!document.querySelector('.api-model-row svg')"), "checked");
    let levels = h.js("return [...document.querySelectorAll('.submenu .model-row-name')].map(e => e.textContent);");
    assert_eq!(levels, serde_json::json!(["Low", "High"]));
    // A long model name ends in "…" instead of pushing its number out of the menu.
    assert!(
        h.js_bool("(() => { const m = document.querySelector('.menu[data-menu=\"model-menu\"]').getBoundingClientRect(); return [...document.querySelectorAll('.model-menu-keys > .model-row .model-row-right')].every(r => r.getBoundingClientRect().right <= m.right); })()"),
        "numbers and checks inside the menu"
    );
    h.screenshot("menu");
    let local = h.js_bool("!!document.querySelector('.model-menu-keys .model-row:not(.api-model-row):not(.sub-trigger)[title*=\".gguf\"]')");
    if local {
        h.js("document.querySelector('.model-menu-keys .model-row[title*=\".gguf\"]').click(); return true;");
        h.wait_js("local again", "!document.querySelector('#model-btn').textContent.includes('Seer')", 5);
        assert_eq!(h.config()["model_source"].as_str(), Some("local"));
        h.click("#model-btn");
        h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
        h.js("document.querySelector('.api-model-row').click(); return true;");
        h.wait_js("OpenRouter again", "document.querySelector('#model-btn').textContent.includes('Seer')", 5);
        assert_eq!(h.config()["model_source"].as_str(), Some("openrouter"));
    } else {
        eprintln!("no local model downloaded: skipping the switch back and forth");
    }
}

/// The Models page on this computer: the models here with their details, deleting
/// one (its folder goes with it), unused files (an unfinished download, a projector
/// whose model is gone) cleared, Hugging Face's trending repos, a search, a repo's
/// quantizations with what is downloaded, and a download from a stand-in Hub.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn models_page_on_this_computer() {
    use serde_json::json;
    use sha2::Digest;
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("data/models");
    let coder = models.join("test__Coder-8B-GGUF");
    fake_gguf(&coder.join("Coder-8B-Q4_K_M.gguf"), "qwen3", 36, 5_000_000);
    std::fs::write(coder.join("mmproj-F16.gguf"), vec![0u8; 3000]).unwrap();
    std::fs::write(coder.join("Coder-8B-Q8_0.gguf.part"), vec![1u8; 70_000]).unwrap();
    std::fs::write(coder.join("Coder-8B-Q8_0.gguf.part.chunks"), "1\n").unwrap();
    fake_gguf(&models.join("test__Tiny-1B-GGUF/Tiny-1B-Q8_0.gguf"), "llama", 16, 2_000_000);
    std::fs::create_dir_all(models.join("test__Gone-GGUF")).unwrap();
    std::fs::write(models.join("test__Gone-GGUF/mmproj-F16.gguf"), vec![0u8; 9000]).unwrap();

    // A stand-in Hub: two repos, the coder's files, and one file to download.
    let q2: Vec<u8> = vec![7u8; 40_000];
    let q2_sha: String = sha2::Sha256::digest(&q2).iter().map(|x| format!("{x:02x}")).collect();
    let tree = json!([
        {"type": "file", "path": "Coder-8B-Q2_K.gguf", "size": q2.len(), "lfs": {"size": q2.len(), "oid": q2_sha}},
        {"type": "file", "path": "Coder-8B-Q4_K_M.gguf", "size": 5_000_000, "lfs": {"size": 5_000_000}},
        {"type": "file", "path": "Q8_0/Coder-8B-Q8_0-00001-of-00002.gguf", "size": 4_000_000, "lfs": {"size": 4_000_000}},
        {"type": "file", "path": "Q8_0/Coder-8B-Q8_0-00002-of-00002.gguf", "size": 4_000_000, "lfs": {"size": 4_000_000}},
        {"type": "file", "path": "mmproj-F16.gguf", "size": 3000, "lfs": {"size": 3000}},
        {"type": "file", "path": "README.md", "size": 10}
    ])
    .to_string();
    let coder_repo = json!({"id": "test/Coder-8B-GGUF", "downloads": 1_234_567, "likes": 4321,
        "lastModified": "2026-11-20T10:00:00.000Z", "pipeline_tag": "image-text-to-text",
        "gguf": {"total": 8_190_000_000u64, "context_length": 262_144}, "tags": ["gguf"]});
    let other_repo = json!({"id": "maker/Writer-30B-A3B-GGUF", "downloads": 900, "likes": 12,
        "lastModified": "2026-10-01T10:00:00.000Z", "pipeline_tag": "text-generation",
        "gguf": {"total": 30_500_000_000u64, "context_length": 131_072}, "tags": ["gguf"]});
    let body = String::from_utf8(q2.clone()).unwrap();
    let (hub, hub_seen) = serve_http(move |path, _| {
        let js = |v: String| ("200 OK", vec![("Content-Type", "application/json".to_string())], v);
        if path.starts_with("/api/models?") {
            let list = if path.contains("search=coder") { json!([coder_repo]) } else { json!([coder_repo, other_repo]) };
            return js(list.to_string());
        }
        if path.starts_with("/api/models/test/Coder-8B-GGUF/tree/main") {
            return js(tree.clone());
        }
        if path == "/test/Coder-8B-GGUF/resolve/main/Coder-8B-Q2_K.gguf" {
            return ("200 OK", vec![("Content-Type", "application/octet-stream".into())], body.clone());
        }
        ("404 Not Found", vec![], String::new())
    });
    let data: &'static str = Box::leak(dir.path().join("data").display().to_string().into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_DATA_DIR", data),
        ("LLAMA_CODE_HF_URL", &*Box::leak(format!("http://127.0.0.1:{hub}").into_boxed_str())),
    ]));
    let Some(h) = Harness::start("models-local", Opts { env, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Models");
    h.wait_js("models listed", "document.querySelectorAll('#local-models .row').length >= 2", 10);
    let ours = "[...document.querySelectorAll('#local-models .row')].filter(r => r.title.includes('/data/models/')).map(r => r.dataset.name).join('|')";
    assert_eq!(h.js(&format!("return {ours};")), "Coder-8B-Q4_K_M|Tiny-1B-Q8_0");
    let coder_row = "#local-models .row[data-name='Coder-8B-Q4_K_M']";
    assert!(h.js_bool(&format!("document.querySelector(\"{coder_row} .mp-quant\").textContent === 'Q4_K_M'")));
    assert!(h.js_bool(&format!("document.querySelector(\"{coder_row}\").textContent.includes('Vision')")));
    // Unused files: the unfinished download and the lone projector, not the coder's projector.
    h.wait_js("leftovers", "document.querySelectorAll('#leftovers .row').length === 2", 10);
    let files = h.js("return [...document.querySelectorAll('#leftovers .row')].map(r => r.dataset.file + ': ' + r.querySelector('.row-sub').textContent);");
    let files: Vec<String> = serde_json::from_value(files).unwrap();
    assert!(files[0].starts_with("Coder-8B-Q8_0.gguf: Unfinished download · test/Coder-8B-GGUF"), "{files:?}");
    assert!(files[1].starts_with("mmproj-F16.gguf: Vision projector, no model left to use it · test/Gone-GGUF"), "{files:?}");
    // Trending repos from the Hub without a search.
    h.wait_js("trending", "document.querySelectorAll('#hf-results .row').length === 2", 10);
    assert!(hub_seen.lock().unwrap().iter().any(|r| r.contains("sort=trendingScore") && !r.contains("search=")));
    assert!(h.js_bool("document.querySelector('#hf-results .row[data-id=\"test/Coder-8B-GGUF\"]').textContent.includes('8.2B parameters · 262K context')"));
    assert!(h.js_bool("document.querySelector('#hf-results .row[data-id=\"test/Coder-8B-GGUF\"]').textContent.includes('Downloaded')"));
    sleep(Duration::from_millis(400));
    h.screenshot("page");

    // Delete the tiny model: the dialog names the file, and its folder goes too.
    h.js("document.querySelector(\"#local-models .row[data-name='Tiny-1B-Q8_0'] .mp-more-btn\").click(); return true;");
    h.wait_js("model menu", "[...document.querySelectorAll('.menu.float .menu-item')].some(e => e.textContent === 'Delete…')", 5);
    h.js("[...document.querySelectorAll('.menu.float .menu-item')].find(e => e.textContent === 'Delete…').click(); return true;");
    h.wait_js("dialog", "!!document.querySelector('#delete-files')", 5);
    assert!(h.js_bool("document.querySelector('#delete-files .confirm-title').textContent === 'Delete Tiny-1B Q8_0?'"));
    assert!(h.js_bool("document.querySelector('#delete-files .mp-files').textContent.includes('Tiny-1B-Q8_0.gguf')"));
    sleep(Duration::from_millis(400));
    h.screenshot("delete-model");
    h.click("#delete-files .btn.danger-fill");
    h.wait_js("deleted", "!document.querySelector('#delete-files') && !document.querySelector(\"#local-models .row[data-name='Tiny-1B-Q8_0']\")", 10);
    assert!(!models.join("test__Tiny-1B-GGUF").exists(), "the empty folder goes too");

    // Delete all unused files: the model and its projector stay.
    h.click("#leftovers-delete-all");
    h.wait_js("dialog", "document.querySelector('#delete-files .confirm-title')?.textContent === 'Delete 2 unused files?'", 5);
    h.click("#delete-files .btn.danger-fill");
    h.wait_js("cleared", "!document.querySelector('#leftovers')", 10);
    assert!(!coder.join("Coder-8B-Q8_0.gguf.part").exists() && !coder.join("Coder-8B-Q8_0.gguf.part.chunks").exists());
    assert!(!models.join("test__Gone-GGUF").exists());
    assert!(coder.join("Coder-8B-Q4_K_M.gguf").exists() && coder.join("mmproj-F16.gguf").exists());

    // Search as you type.
    h.click("#hf-search");
    h.wait_js("search focused", "document.activeElement?.id === 'hf-search'", 5);
    h.type_text("coder");
    h.wait_js("searched", "document.querySelectorAll('#hf-results .row').length === 1", 10);
    assert!(hub_seen.lock().unwrap().iter().any(|r| r.contains("search=coder")));
    // A repo: its quantizations, what is here already, the projector downloaded.
    h.js("document.querySelector('#hf-results .row').click(); return true;");
    h.wait_js("variants", "document.querySelectorAll('#hf-variants .hf-variant').length === 3", 10);
    let labels = h.js("return [...document.querySelectorAll('#hf-variants .hf-quant-name')].map(e => e.textContent);");
    assert_eq!(labels, json!(["Q2_K", "Q4_K_M", "Q8_0"]));
    assert!(h.js_bool("document.querySelector('.hf-variant[data-label=\"Coder-8B-Q4_K_M\"] .hf-act').textContent.includes('Downloaded')"));
    assert!(h.js_bool("document.querySelector('.hf-variant[data-label=\"Coder-8B-Q8_0\"]').textContent.includes('2 parts')"));
    assert!(h.js_bool("document.querySelector('.hf-vision').textContent.includes('Vision projector downloaded')"), "no second copy offered");
    sleep(Duration::from_millis(400));
    h.screenshot("repo");
    h.js("document.querySelector('.hf-variant[data-label=\"Coder-8B-Q2_K\"] .hf-download').click(); return true;");
    h.wait_js("downloaded", "document.querySelector('.hf-variant[data-label=\"Coder-8B-Q2_K\"] .hf-act')?.textContent.includes('Downloaded')", 20);
    assert_eq!(std::fs::read(coder.join("Coder-8B-Q2_K.gguf")).unwrap(), q2);
    h.wait_js("listed", "!!document.querySelector(\"#local-models .row[data-name='Coder-8B-Q2_K']\")", 10);
    // Back to the results, with the search kept.
    h.click("#hf-back");
    h.wait_js("results again", "document.querySelectorAll('#hf-results .row').length === 1 && document.getElementById('hf-search').value === 'coder'", 10);
}

/// A run on OpenRouter: no llama-server, requests with the key and the model id
/// and OpenRouter's own fields, thinking shown and sent back unchanged.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn openrouter_run() {
    use serde_json::json;
    let (url, seen) = serve_openrouter(|req, idx| {
        if req.get("tools").is_none() {
            return sse(&[
                json!({"choices":[{"delta":{"content":"Calc check"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]);
        }
        let piece = |text: &str| json!({"type":"reasoning.text","text":text,"format":"test-v1","index":0});
        match idx {
            0 => sse(&[
                json!({"choices":[{"delta":{"role":"assistant","reasoning":"Let me read ","reasoning_details":[piece("Let me read ")]}}]}),
                json!({"choices":[{"delta":{"reasoning":"calc.py first.","reasoning_details":[piece("calc.py first.")]}}]}),
                json!({"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","signature":"SIG","format":"test-v1","index":0}]}}]}),
                json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"toolu_1","type":"function","function":{"name":"Read","arguments":"{\"file_path\":\"calc.py\"}"}}]}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":3000,"completion_tokens":40,"cost":0.0031}}),
            ]),
            _ => sse(&[
                json!({"choices":[{"delta":{"content":"calc.py has add(), which subtracts."}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3100,"completion_tokens":12,"cost":0.0004,"prompt_tokens_details":{"cached_tokens":2900}}}),
            ]),
        }
    });
    let Some(h) = Harness::start(
        "openrouter-run",
        Opts {
            mode: "bypass",
            env: openrouter_env(url),
            top: "model_source = \"openrouter\"",
            config: "[openrouter]\nmodel = \"test/model\"\n[openrouter.models.\"test/model\"]\neffort = \"low\"\n",
            ..Default::default()
        },
    ) else {
        return;
    };
    std::fs::write(h.cfg_file.with_file_name("openrouter-key"), "sk-or-test").unwrap();
    h.send_prompt("What does calc.py do?");
    h.wait_idle(60);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('calc.py has add(), which subtracts.')", 10);
    h.screenshot("done");

    let reqs: Vec<(String, Value)> = seen.lock().unwrap().iter().filter(|(_, r)| r.get("tools").is_some()).cloned().collect();
    assert_eq!(reqs.len(), 2);
    for (auth, r) in &reqs {
        assert_eq!(auth, "Bearer sk-or-test");
        assert_eq!(r["model"], "test/model");
        assert_eq!(r["reasoning"], json!({"effort": "low"}));
        assert!(r.get("max_tokens").is_none(), "no limit unless the user sets one: the provider's own");
        for k in ["chat_template_kwargs", "reasoning_budget_tokens", "repeat_penalty"] {
            assert!(r.get(k).is_none(), "{k} is llama-server's");
        }
    }
    let msgs = reqs[1].1["messages"].as_array().unwrap();
    let asst = msgs.iter().rfind(|m| m["role"] == "assistant").unwrap();
    assert_eq!(
        asst["reasoning_details"],
        json!([{"type":"reasoning.text","text":"Let me read calc.py first.","format":"test-v1","index":0,"signature":"SIG"}]),
        "sent back whole and unchanged"
    );
    assert!(asst.get("reasoning_content").is_none());

    // OpenRouter, not llama-server, in the sidebar and the session details, with
    // what the run cost (the title's request reported none).
    assert!(h.js_bool("document.querySelector('.side-footer-text').textContent === 'Model'"), "short name");
    assert!(h.js_bool("!!document.querySelector('.side-footer .dot-ok')"));
    assert!(h.js_bool("document.querySelector('.side-footer-sub').textContent === 'OpenRouter'"));
    if !h.js_bool("!!document.querySelector('.info-pane')") {
        h.click(".tb-btn[title='Session details']");
    }
    h.wait_js("details", "!!document.querySelector('#session-cost')", 5);
    assert!(h.js_bool("document.querySelector('#session-cost').textContent === '$0.0035 spent on OpenRouter'"));
    assert!(h.js_bool("document.querySelector('#ctx-size').textContent === '3112 of 40960 tokens'"), "the model's window");
    assert!(h.js_bool("[...document.querySelectorAll('.info-pane .info-row')].some(r => r.textContent === 'OpenRouter')"));
    assert!(!h.js_bool("document.querySelector('.info-pane').textContent.includes('llama')"));
    h.screenshot("details");
    // Nothing of OpenRouter's is loaded here: no "Unload model".
    h.click(".tb-btn[title=More]");
    h.wait_js("more menu", "!!document.querySelector('[data-menu=more-menu] .menu-item')", 5);
    assert!(!h.js_bool("[...document.querySelectorAll('[data-menu=more-menu] .menu-item')].some(e => e.textContent === 'Unload model')"));
    h.click(".tb-btn[title=More]");

    // The session keeps the readable thinking for the transcript and the details
    // for the next request.
    let file = std::fs::read_dir(&h.sessions)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "json"))
        .expect("a saved session");
    let session: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    assert_eq!(session["model"], "test/model");
    let stored = session["messages"].as_array().unwrap().iter().find(|m| m["role"] == "assistant").unwrap();
    assert_eq!(stored["reasoning_content"], "Let me read calc.py first.");
    assert_eq!(stored["reasoning_details"][0]["signature"], "SIG");
    assert!((session["cost"].as_f64().unwrap() - 0.0035).abs() < 1e-9, "{}", session["cost"]);
}

/// A provider's error stays with its session: opening another session and coming
/// back, or restarting the app, keeps it. Retry sends the conversation again.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn provider_error_stays_with_the_session_and_retries() {
    use serde_json::json;
    let (url, seen) = serve_openrouter(|req, idx| {
        if req.get("tools").is_none() {
            return sse(&[
                json!({"choices":[{"delta":{"content":"Greeting"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]);
        }
        match idx {
            0 => sse(&[json!({"error":{"code":429,"message":"Provider returned error: rate limited upstream"},"choices":[{"delta":{},"finish_reason":"error"}]})]),
            _ => sse(&[
                json!({"choices":[{"delta":{"content":"Hello there!"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]),
        }
    });
    let Some(mut h) = Harness::start(
        "provider-error",
        Opts {
            mode: "bypass",
            env: openrouter_env(url),
            top: "model_source = \"openrouter\"",
            config: "[openrouter]\nmodel = \"test/model\"\n",
            ..Default::default()
        },
    ) else {
        return;
    };
    std::fs::write(h.cfg_file.with_file_name("openrouter-key"), "sk-or-test").unwrap();
    h.send_prompt("Hello");
    h.wait_idle(60);
    let retry = ".error-block .error-actions .msg-btn[aria-label='Retry']";
    let error_shown = format!("document.querySelector('.transcript .error-line')?.textContent.includes('rate limited upstream') && !!document.querySelector(\"{retry}\")");
    let error_shown = error_shown.as_str();
    h.wait_js("error with Retry", error_shown, 10);
    h.screenshot("error");
    let sessions = h.sessions.clone();
    let saved = || -> Value {
        let file = std::fs::read_dir(&sessions)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "json"))
            .expect("a saved session");
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
    };
    assert!(saved()["error"].as_str().unwrap().contains("rate limited upstream"), "saved with the session");

    // Another session and back.
    h.click_text(".side-item", "New");
    h.wait_js("new session", "!document.querySelector('.transcript .error-line') && !document.querySelector('.user-bubble')", 5);
    h.click(".side-session");
    h.wait_js("back, error still there", error_shown, 5);
    // After a restart.
    let id = saved()["id"].as_str().unwrap().to_string();
    h.reopen_session(&id);
    h.wait_js("reopened, error still there", error_shown, 30);
    // Retry shows on hover, like a reply's Copy.
    assert!(h.js_bool("getComputedStyle(document.querySelector('.error-actions')).opacity === '0'"));
    h.move_to(h.point(".error-line", None, 0.3, 0.5));
    // (wait_js stops at the error line the app shows.)
    let t = Instant::now();
    while !h.js_bool("getComputedStyle(document.querySelector('.error-actions')).opacity === '1'") {
        assert!(t.elapsed() < Duration::from_secs(5), "Retry not shown on hover");
        sleep(Duration::from_millis(50));
    }
    h.settle();
    h.screenshot("reopened");

    h.click(retry);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('Hello there!')", 30);
    h.wait_idle(30);
    assert!(!h.js_bool("!!document.querySelector('.transcript .error-line')"), "gone after the retry");
    assert!(saved().get("error").is_none());
    assert!(h.js_bool("document.querySelectorAll('.user-bubble').length === 1"), "the message isn't sent twice");
    let reqs: Vec<Value> = seen.lock().unwrap().iter().filter(|(_, r)| r.get("tools").is_some()).map(|(_, r)| r.clone()).collect();
    assert_eq!(reqs.len(), 2);
    let users = |r: &Value| r["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "user").count();
    assert_eq!(users(&reqs[1]), users(&reqs[0]), "the same conversation again");
    // Answered: nothing left to retry.
    h.screenshot("retried");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn settings_dialog_sampling_and_effort_menu() {
    let Some(h) = Harness::start(
        "settings",
        Opts {
            with_model: true,
            ..Default::default()
        },
    ) else {
        return;
    };

    // Settings dialog: sections, search, sampling saved per model.
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    // General: there is no cap on agent steps any more.
    h.click_text(".settings-nav-item", "General");
    h.wait_js(
        "general section",
        "document.querySelector('.settings-content').textContent.includes('Generate session titles')",
        10,
    );
    assert!(
        !h.js_bool("/tool steps|iterations/i.test(document.querySelector('.settings-content').textContent)"),
        "no step limit setting"
    );
    h.click_text(".settings-nav-item", "Sampling");
    h.wait_js(
        "sampling section",
        "!!document.querySelector('#s-temperature')",
        10,
    );
    // Typing isn't overwritten when the section re-renders (e.g. when the model's
    // info arrives a moment after it opens): fields bound with `value:` were
    // written again then. A script click on an effort level re-renders the
    // section without taking focus from the field.
    h.click("#s-temperature");
    h.wait_js("temperature focused", "document.activeElement?.id === 's-temperature'", 5);
    h.xdo(&["key", "ctrl+a", "BackSpace"]);
    h.type_text("0.65");
    h.wait_js("0.65 typed", "document.querySelector('#s-temperature').value === '0.65'", 5);
    let effort = |label: &str| {
        h.js(&format!("[...document.querySelectorAll('.settings-content .segmented button')].find(b => b.textContent === '{label}').click(); return true;"));
        h.wait_js(
            &format!("effort {label}"),
            &format!("[...document.querySelectorAll('.settings-content .segmented button.on')].some(b => b.textContent === '{label}')"),
            5,
        );
    };
    effort("Medium");
    assert!(
        h.js_bool("document.querySelector('#s-temperature').value === '0.65' && document.activeElement?.id === 's-temperature'"),
        "what was typed survives a re-render: {:?}",
        h.js("return [document.querySelector('#s-temperature').value, document.activeElement?.id];")
    );
    effort("Low");
    assert!(
        h.js_bool("document.querySelector('#s-max_tokens').placeholder === 'No limit' && document.querySelector('#s-max_tokens').value === ''"),
        "output length is not capped by default"
    );
    h.screenshot("sampling");
    h.set_field("s-temperature", "0.7");
    h.set_field("s-top_k", "40");
    let m = h.model_cfg().expect("model settings saved");
    assert_eq!(m["sampling"]["temperature"].as_float(), Some(0.7));
    assert_eq!(m["sampling"]["top_k"].as_integer(), Some(40));

    // Qwen3.8 has recommended values for thinking and for thinking off.
    h.set_field("s-max_tokens", "4096");
    h.click_text(".set-buttons .btn", "Recommended (thinking off)");
    h.wait_js("thinking-off preset", "document.querySelector('#s-presence_penalty').value === '1.5'", 5);
    let m = h.model_cfg().unwrap();
    let sampling = |m: &toml::Value| {
        ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"]
            .map(|k| m["sampling"].get(k).map(|v| v.as_float().unwrap_or_else(|| v.as_integer().unwrap() as f64)))
    };
    assert_eq!(sampling(&m), [0.7, 0.8, 20.0, 0.0, 1.5, 1.0].map(Some));
    assert_eq!(m["sampling"]["max_tokens"].as_integer(), Some(4096), "a preset keeps the output limit");
    // The buttons wrap inside the dialog instead of widening it.
    h.js("document.querySelector('.set-buttons').scrollIntoView({block: 'center'}); return true;");
    assert!(h.js_bool("(() => { const b = document.querySelector('.settings-content'); return b.scrollWidth <= b.clientWidth; })()"));
    h.screenshot("presets");
    h.click_text(".set-buttons .btn", "Recommended (thinking)");
    h.wait_js("thinking preset", "document.querySelector('#s-temperature').value === '1'", 5);
    assert_eq!(sampling(&h.model_cfg().unwrap()), [1.0, 0.95, 20.0, 0.0, 0.0, 1.0].map(Some));

    // Search filters rows across sections.
    h.click(".settings-search input");
    h.type_text("penalty");
    h.wait_js(
        "search results",
        "document.querySelectorAll('.set-row').length === 2",
        5,
    );
    h.xdo(&["key", "ctrl+a", "BackSpace"]);
    h.wait_js(
        "search cleared",
        "document.querySelectorAll('.set-row').length > 2",
        5,
    );

    // Model section exists and shows the image-input row.
    h.click_text(".settings-nav-item", "Model");
    h.wait_js(
        "model section",
        "document.body.textContent.includes('Image input')",
        5,
    );
    // Image token budget (only shown for models with a vision projector).
    if h.js_bool("!!document.querySelector('#img-min-tokens')") {
        // Typing survives a re-render here too: script clicks on the KV cache
        // type change the config (and back) without taking focus from the field.
        h.click("#img-min-tokens");
        h.wait_js("min tokens focused", "document.activeElement?.id === 'img-min-tokens'", 5);
        h.xdo(&["key", "ctrl+a", "BackSpace"]);
        h.type_text("1500");
        h.wait_js("1500 typed", "document.querySelector('#img-min-tokens').value === '1500'", 5);
        let kv = |key: &str| {
            h.js(&format!("[...document.querySelectorAll('#kv-cache button')].find(b => b.textContent === '{key}').click(); return true;"));
            h.wait_js(&format!("kv {key}"), &format!("document.querySelector('#kv-cache .on')?.textContent === '{key}'"), 5);
        };
        let kv_before = h.js("return document.querySelector('#kv-cache .on').textContent;");
        kv(if kv_before == "f16" { "q8_0" } else { "f16" });
        assert!(
            h.js_bool("document.querySelector('#img-min-tokens').value === '1500' && document.activeElement?.id === 'img-min-tokens'"),
            "what was typed survives a re-render: {:?}",
            h.js("return [document.querySelector('#img-min-tokens').value, document.activeElement?.id];")
        );
        kv(kv_before.as_str().unwrap());
        h.set_field("img-min-tokens", "1536");
        h.set_field("img-max-tokens", "4096");
        h.screenshot("model-section");
        let m = h.model_cfg().expect("model settings saved");
        assert_eq!(m["image_min_tokens"].as_integer(), Some(1536));
        assert_eq!(m["image_max_tokens"].as_integer(), Some(4096));
        // Clearing a field goes back to automatic.
        h.set_field("img-max-tokens", "");
        assert!(h.model_cfg().unwrap().get("image_max_tokens").is_none());
    }
    h.key("Escape");
    h.wait_js(
        "dialog closed",
        "!document.querySelector('.settings-modal')",
        5,
    );

    // Model picker: check mark on the current model, Effort flyout.
    h.click("#model-btn");
    h.wait_js(
        "model menu",
        "!!document.querySelector('.model-menu-keys')",
        5,
    );
    let levels = h.js("return [...document.querySelectorAll('.submenu .model-row-name')].map(e => e.textContent);");
    let levels: Vec<String> = serde_json::from_value(levels).unwrap();
    if levels.is_empty() {
        eprintln!("model has no reasoning effort; skipping effort checks");
        return;
    }
    // Reasoning-effort templates offer levels; Qwen-style ones switch thinking on/off.
    let switch = levels == ["Off", "On"];
    // Not the configured level (the tests run the model at low effort).
    let (pick, key) = if switch { ("Off", "off") } else { ("Medium", "medium") };
    assert!(levels.iter().any(|l| l == pick), "levels: {levels:?}");
    if switch {
        assert!(h.js_bool("document.querySelector('#model-btn').textContent.includes('Thinking')"));
    }
    h.move_to(h.point(".sub-trigger", None, 0.5, 0.5));
    h.wait_js(
        "effort flyout",
        "getComputedStyle(document.querySelector('.submenu')).visibility === 'visible'",
        5,
    );
    h.screenshot("effort-menu");
    h.click_text(".submenu .model-row", pick);
    h.wait_js(
        "menu closed",
        "!document.querySelector('.model-menu-keys')",
        5,
    );
    h.wait_js(
        "button shows effort",
        if switch {
            "!document.querySelector('#model-btn').textContent.includes('Thinking')"
        } else {
            "document.querySelector('#model-btn').textContent.includes('Medium')"
        },
        5,
    );
    assert_eq!(h.model_cfg().unwrap()["effort"].as_str(), Some(key));
    h.screenshot("done");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a vision model; run with --ignored"]
fn image_paste_and_vision_answer() {
    let Some(h) = Harness::start(
        "vision",
        Opts::model(),
    ) else {
        return;
    };
    let model = h.model.clone().unwrap();
    let has_mmproj = model
        .parent()
        .unwrap()
        .read_dir()
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().contains("mmproj"));
    if !has_mmproj {
        eprintln!("skipping: the configured model has no mmproj");
        return;
    }
    use base64::Engine;
    let b64 = base64::engine::general_purpose::STANDARD.encode(test_png());
    // Paste an image file into the input box, as the clipboard would.
    h.click(".cmp-input");
    h.js(&format!(
        "const bin = atob('{b64}'); const bytes = new Uint8Array(bin.length);
         for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
         const dt = new DataTransfer(); dt.items.add(new File([bytes], 'shot.png', {{type: 'image/png'}}));
         document.getElementById('cmp-input').dispatchEvent(new ClipboardEvent('paste', {{clipboardData: dt, bubbles: true, cancelable: true}}));
         return true;"
    ));
    h.wait_js(
        "thumbnail",
        "document.querySelectorAll('.attachment img').length === 1",
        10,
    );
    h.type_text("What text is written in this image? Answer with just the text, no tools.");
    h.key("Return");
    h.wait_js(
        "image in message",
        "!!document.querySelector('.user-image')",
        10,
    );
    h.wait_js(
        "attachments cleared",
        "document.querySelectorAll('.attachment').length === 0",
        5,
    );
    h.wait_idle(300);
    h.wait_js(
        "answer reads the image",
        "[...document.querySelectorAll('.md')].pop()?.textContent.includes('7381')",
        10,
    );
    // The attached image opens in the viewer.
    h.click(".user-image");
    h.wait_js("viewer open", "!!document.querySelector('.viewer .viewer-img')", 5);
    assert!(h.js_bool("document.querySelector('.viewer-name').textContent === 'Attached image'"));
    h.key("Escape");
    h.wait_js("viewer closed", "!document.querySelector('.viewer')", 5);
    h.screenshot("done");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn background_tasks_panel_and_stop() {
    // Session details as the app opens them: once the session has a message.
    let Some(h) = Harness::start(
        "bgtasks",
        Opts {
            env: &[("LLAMA_CODE_PANE", "")],
            ..Opts::model()
        },
    ) else {
        return;
    };

    h.send_prompt(
        "Use the Bash tool twice. First run `echo quick-check` normally with the description \
         \"Quick check\". Then run `for i in $(seq 1 600); do echo tick-$i; sleep 1; done` with \
         run_in_background set to true and the description \"Ticking counter\". Then reply \
         with just the word started. Do not check on the task.",
    );
    h.wait_idle(400);
    // The running task is listed with its time and a stop button; the finished one is counted.
    h.wait_js(
        "running task listed",
        "[...document.querySelectorAll('.task-row')].some(r => r.textContent.includes('Ticking counter'))",
        10,
    );
    h.wait_js(
        "finished count",
        "[...document.querySelectorAll('.info-row')].some(r => /\\d+ finished/.test(r.textContent))",
        10,
    );
    // The transcript step links to the task.
    h.js("document.querySelectorAll('.tool-group > .muted-line').forEach(b => { if (!b.parentElement.querySelector('.tg-panel')) b.click(); }); return true;");
    // Commands start collapsed to their description; open them.
    h.js("document.querySelectorAll('.step:not(.has-image):not(.thought)').forEach(s => { if (!s.querySelector('.step-body')) s.querySelector('.step-head').click(); }); return true;");
    h.wait_js("background note", "[...document.querySelectorAll('.bg-note')].some(b => b.textContent.includes('Running in the background'))", 10);
    h.screenshot("info");

    // Clicking the task opens the panel on it, with live output.
    h.click_text(".task-row", "Ticking counter");
    h.wait_js("tasks panel", "!!document.querySelector('.tasks-pane') && !!document.querySelector('.info-pane')", 5);
    h.wait_js(
        "live output",
        "[...document.querySelectorAll('.task-out')].some(o => o.textContent.includes('tick-2'))",
        20,
    );
    let shown = h.js("return [...document.querySelectorAll('.task-out')].map(o => o.textContent).join('|');");
    h.wait_js(
        "output keeps arriving",
        &format!(
            "[...document.querySelectorAll('.task-out')].map(o => o.textContent).join('|') !== {}",
            shown
        ),
        10,
    );
    assert!(h.js_bool("document.querySelector('.tasks-sec')?.textContent.includes('Running 1')"));
    h.screenshot("panel");

    // The square button stops it.
    h.click(".task-card .stop-sq");
    h.wait_js(
        "stopped",
        "!document.querySelector('.task-row') && [...document.querySelectorAll('.task-card.stopped')].some(c => c.textContent.includes('Ticking counter'))",
        10,
    );
    h.wait_js("no running section", "![...document.querySelectorAll('.tasks-sec')].some(s => s.textContent.includes('Running'))", 5);
    assert!(h.js_bool("[...document.querySelectorAll('.task-card')].some(c => c.textContent.includes('Quick check'))"));
    h.screenshot("stopped");

    // Clear finished empties the list; the More menu reopens the panel.
    h.click(".tasks-pane .tb-btn[title='Clear finished']");
    h.wait_js("cleared", "document.querySelectorAll('.task-card').length === 0", 5);
    h.click(".tasks-pane .tb-btn[title=Close]");
    h.wait_js("panel closed", "!document.querySelector('.tasks-pane')", 5);
    h.click(".tb-btn[title=More]");
    h.click_text(".menu-item", "Background tasks");
    h.wait_js("panel reopened", "!!document.querySelector('.tasks-pane .pane-empty')", 5);
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn agent_wakes_when_background_task_finishes() {
    let Some(h) = Harness::start(
        "bgwake",
        Opts::model(),
    ) else {
        return;
    };
    h.send_prompt(
        "Use Bash with run_in_background set to true to run `sleep 8; echo BG-DONE-4821` \
         (description \"Short wait\"). Then end your turn by replying only: Waiting for it. \
         Do not call TaskOutput and do not sleep. When you are notified that it finished, \
         reply with the exact line it printed.",
    );
    h.wait_idle(300);
    let replies = "document.querySelectorAll('.transcript .md').length";
    let before = h.js(&format!("return {replies};"));
    assert!(
        h.js_bool("!document.querySelector('.task-notice')"),
        "no notice while the command runs"
    );
    h.screenshot("waiting");
    // The task ends on its own: the model is told and answers without a new prompt.
    h.wait_js(
        "notice shown",
        "document.querySelector('.task-notice')?.textContent.includes('\"Short wait\" completed (exit code 0)')",
        60,
    );
    h.wait_js("woken up", "!!document.querySelector('.cmp-icon.stop')", 20);
    h.wait_idle(300);
    h.wait_js(
        "reported the output",
        &format!("{replies} > {before} && [...document.querySelectorAll('.transcript .md')].pop().textContent.includes('BG-DONE-4821')"),
        10,
    );
    assert!(h.js_bool("document.querySelectorAll('.user-bubble').length === 1"), "no user message was added");
    h.screenshot("woken");
    // The notice opens the task's output.
    h.click(".task-notice-btn");
    h.wait_js("task panel", "[...document.querySelectorAll('.task-out')].some(o => o.textContent.includes('BG-DONE-4821'))", 5);
    // Reported once: no second wake-up.
    sleep(Duration::from_secs(3));
    assert!(h.js_bool("!document.querySelector('.cmp-icon.stop') && document.querySelectorAll('.task-notice').length === 1"));
}

/// A virtual environment directly inside `project` (a folder with `pyvenv.cfg`).
fn find_venv(project: &Path) -> Option<PathBuf> {
    std::fs::read_dir(project)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.join("pyvenv.cfg").is_file())
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool, a model and PyPI access; run with --ignored"]
fn python_packages_go_into_a_venv() {
    // pip refuses to install outside a virtualenv, so a wrong attempt can't
    // touch the system Python; the test then checks a venv was really used.
    let Some(h) = Harness::start(
        "venv",
        Opts {
            env: &[("PIP_REQUIRE_VIRTUALENV", "1")],
            ..Opts::model()
        },
    ) else {
        return;
    };
    h.send_prompt(
        "This project needs the Python package tabulate. Install it, then write show.py that \
         does `from tabulate import tabulate` and prints tabulate([[1, 2]]), and run show.py \
         to check it works.",
    );
    h.wait_idle(400);
    h.screenshot("done");
    let venv = find_venv(&h.project).expect("a virtual environment was created in the project");
    let installed = std::fs::read_dir(venv.join("lib"))
        .unwrap()
        .flatten()
        .any(|py| py.path().join("site-packages/tabulate").exists());
    assert!(installed, "tabulate is installed in {}", venv.display());
    let out = Command::new(venv.join("bin/python"))
        .arg("show.py")
        .current_dir(&h.project)
        .output()
        .unwrap();
    assert!(out.status.success(), "show.py runs with the venv's python");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn tool_groups_and_send_button() {
    let Some(h) = Harness::start(
        "groups",
        Opts::model(),
    ) else {
        return;
    };
    std::fs::write(h.project.join("notes.txt"), "remember the milk\n").unwrap();

    // Send button: dim until there is text, then a hover background and a shortcut tip.
    assert!(h.js_bool("document.querySelector('.cmp-send').disabled"));
    h.click(".cmp-input");
    h.type_text("Use Bash to run `echo hi` with the description \"Say hi\". After that, read notes.txt with the Read tool. Then reply only: done.");
    h.wait_js("send ready", "!document.querySelector('.cmp-send').disabled && document.querySelector('.cmp-send').classList.contains('ready')", 5);
    // The input grows to show wrapped lines instead of scrolling them away.
    assert!(h.js_bool("(() => { const t = document.getElementById('cmp-input'); return t.clientHeight > 40 && t.scrollHeight <= t.clientHeight + 2; })()"));
    let idle_bg = h.js("return getComputedStyle(document.querySelector('.cmp-send')).backgroundColor;");
    h.move_to(h.point(".cmp-send", None, 0.5, 0.5));
    h.wait_js("send tip", "getComputedStyle(document.querySelector('.send-tip')).opacity === '1'", 5);
    let hover_bg = h.js("return getComputedStyle(document.querySelector('.cmp-send')).backgroundColor;");
    assert_ne!(idle_bg, hover_bg, "send button has a hover state");
    assert!(h.js_bool("document.querySelector('.send-tip').textContent.includes('Send') && document.querySelector('.send-tip').textContent.includes('New line')"));
    h.screenshot("send-hover");
    h.click(".cmp-send");
    h.wait_js("input shrinks after sending", "document.getElementById('cmp-input').clientHeight < 40", 5);
    h.wait_idle(300);

    // One line for the run of tool calls, in the order they happened, file names brighter.
    h.wait_js(
        "group summary",
        "[...document.querySelectorAll('.tg-text')].some(t => /ran a command/i.test(t.textContent) && /read notes\\.txt/i.test(t.textContent))",
        10,
    );
    assert!(h.js_bool("[...document.querySelectorAll('.tg-name')].some(n => n.textContent === 'notes.txt')"));
    h.screenshot("collapsed");
    // Expanded, steps are rows; a command opens to show itself and its output.
    h.click(".tool-group > .muted-line");
    h.wait_js("steps listed", "document.querySelectorAll('.tg-panel .step').length >= 2", 5);
    assert!(
        h.js_bool("![...document.querySelectorAll('.tg-panel .step')].some(s => s.querySelector('.code-block.cmp, .code-block.cmd'))"),
        "commands start collapsed"
    );
    h.click_text(".step-head", "Say hi");
    h.wait_js("command shown", "[...document.querySelectorAll('.code-block.cmd')].some(c => c.textContent.includes('echo hi'))", 5);
    h.screenshot("expanded");

    // A group with one described command reads as its description.
    h.send_prompt("Use Bash to run `ls` with the description \"List the files\". Then reply only: ok.");
    h.wait_idle(300);
    h.wait_js(
        "single command",
        "[...document.querySelectorAll('.tg-text')].some(t => t.textContent === 'List the files')",
        10,
    );
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn message_actions_copy_edit_rewind() {
    let Some(h) = Harness::start(
        "msgactions",
        Opts::model(),
    ) else {
        return;
    };
    h.send_prompt("Reply with only the word apple, in lowercase. No tools.");
    h.wait_idle(300);
    h.wait_js("reply", "document.querySelector('.md')?.textContent.toLowerCase().includes('apple')", 10);

    // Hovering the message shows when it was sent and its actions.
    let hidden = "getComputedStyle(document.querySelector('.user-row .msg-actions')).opacity === '0'";
    assert!(h.js_bool(hidden), "actions hidden until hover");
    h.move_to(h.point(".user-bubble", None, 0.5, 0.5));
    h.wait_js("actions on hover", "getComputedStyle(document.querySelector('.user-row .msg-actions')).opacity === '1'", 5);
    assert!(h.js_bool("document.querySelector('.user-row .msg-time')?.firstChild.textContent === 'just now'"));
    for label in ["Rewind to here", "Edit", "Copy"] {
        assert!(
            h.js_bool(&format!("!!document.querySelector('.user-row .msg-btn[aria-label=\"{label}\"]')")),
            "{label} button"
        );
    }
    // Tooltip explains the button.
    h.move_to(h.point(".user-row .msg-btn[aria-label='Edit']", None, 0.5, 0.5));
    h.wait_js(
        "edit tooltip",
        "getComputedStyle(document.querySelector('.user-row .msg-btn[aria-label=\"Edit\"] .tip')).opacity === '1'",
        5,
    );
    h.screenshot("user-hover");
    h.click(".user-row .msg-btn[aria-label='Copy']");
    h.wait_js("copied", "!!document.querySelector('.user-row .msg-btn[aria-label=\"Copied\"]')", 5);

    // The reply shows copy and time on hover.
    h.move_to(h.point(".md", None, 0.5, 0.5));
    h.wait_js("reply actions", "getComputedStyle(document.querySelector('.msg-actions.reply')).opacity === '1'", 5);
    assert!(h.js_bool("!!document.querySelector('.msg-actions.reply .msg-btn[aria-label=\"Copy\"]') && !!document.querySelector('.msg-actions.reply .msg-time')"));
    h.screenshot("reply-hover");

    // Edit: the message is replaced and the conversation restarts from it.
    h.move_to(h.point(".user-bubble", None, 0.5, 0.5));
    h.click(".user-row .msg-btn[aria-label='Edit']");
    h.wait_js("editing", "document.activeElement?.classList.contains('user-edit-input')", 5);
    h.key("ctrl+a");
    h.type_text("Reply with only the word banana, in lowercase. No tools.");
    h.screenshot("editing");
    h.click_text(".user-edit-bar .btn", "Save");
    h.wait_js("resent", "!!document.querySelector('.cmp-icon.stop')", 30);
    h.wait_idle(300);
    assert!(h.js_bool("document.querySelectorAll('.user-bubble').length === 1"));
    assert!(h.js_bool("document.querySelector('.user-bubble').textContent.includes('banana')"));
    h.wait_js("new reply", "document.querySelector('.md')?.textContent.toLowerCase().includes('banana')", 10);
    assert!(
        h.js_bool("!document.querySelector('.transcript').textContent.includes('apple')"),
        "old turn gone"
    );

    // Rewind takes the message and the reply out; the session file agrees.
    h.move_to(h.point(".user-bubble", None, 0.5, 0.5));
    h.click(".user-row .msg-btn[aria-label='Rewind to here']");
    h.wait_js("rewound", "!document.querySelector('.user-bubble') && !document.querySelector('.md')", 5);
    // Nothing is left, so the session is no longer kept.
    let saved = std::fs::read_dir(&h.sessions)
        .map(|d| d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "json")).count())
        .unwrap_or(0);
    assert_eq!(saved, 0, "emptied session removed from disk");
}

/// Rewinding past the agent's Write and Edit calls offers to put the files back:
/// restoring goes back to how they were before the message (a file it created is
/// deleted), "Keep files" leaves them, Cancel does nothing, and a rewind past no
/// file changes doesn't ask.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn rewind_restores_files_the_agent_changed() {
    use serde_json::json;
    let call = |index: u32, id: &str, name: &str, args: Value| {
        json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": args.to_string()}})
    };
    let tools = move |calls: Vec<Value>| {
        sse(&[
            json!({"choices":[{"delta":{"tool_calls": calls}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
        ])
    };
    let say = |text: &str| {
        sse(&[
            json!({"choices":[{"delta":{"content": text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
        ])
    };
    let (port, _seen) = serve_chat(move |req, idx| {
        if req.get("tools").is_none() {
            return say("Notes");
        }
        match idx {
            0 => tools(vec![
                call(0, "call_a1", "Edit", json!({"file_path":"notes.txt","old_string":"original","new_string":"changed"})),
                call(1, "call_a2", "Write", json!({"file_path":"sub/new.txt","content":"made\n"})),
            ]),
            1 => say("Done A."),
            2 => tools(vec![call(0, "call_b1", "Edit", json!({"file_path":"notes.txt","old_string":"changed","new_string":"changed twice"}))]),
            3 => say("Done B."),
            _ => say("Done C."),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(h) = Harness::start(
        "rewind-files",
        Opts { mode: "bypass", with_model: true, env, ..Default::default() },
    ) else {
        return;
    };
    let notes = h.project.join("notes.txt");
    let created = h.project.join("sub/new.txt");
    std::fs::write(&notes, "original\n").unwrap();
    let read = |p: &Path| std::fs::read_to_string(p).unwrap();

    h.send_prompt("Prompt A");
    h.wait_idle(30);
    h.wait_js("reply A", "document.querySelector('.transcript').textContent.includes('Done A.')", 10);
    h.send_prompt("Prompt B");
    h.wait_idle(30);
    h.wait_js("reply B", "document.querySelector('.transcript').textContent.includes('Done B.')", 10);
    assert_eq!(read(&notes), "changed twice\n");
    assert_eq!(read(&created), "made\n");
    let id = std::fs::read_dir(&h.sessions)
        .unwrap()
        .flatten()
        .find_map(|e| e.file_name().to_string_lossy().strip_suffix(".json").map(str::to_string))
        .expect("session saved");
    let copies = || {
        std::fs::read_dir(h.sessions.join("file-history").join(&id))
            .map(|d| d.count())
            .unwrap_or(0)
    };
    assert_eq!(copies(), 2, "a copy of notes.txt before each edit (none for the new file)");

    let files_listed = "[...document.querySelectorAll('.restore-file')].map(e => e.textContent).join(',')";
    let rewind_btn = ".msg-btn[aria-label='Rewind to here']";

    // Rewinding to B lists only what changed since B; Cancel leaves everything.
    h.move_to(h.point(".user-bubble", Some("Prompt B"), 0.5, 0.5));
    h.click_at(h.point_in(".user-row", "Prompt B", rewind_btn));
    h.wait_js("restore question", "!!document.querySelector('.restore-ask')", 5);
    assert_eq!(h.js(&format!("return {files_listed};")).as_str(), Some("notes.txt"));
    h.screenshot("restore-question");
    h.click_text(".restore-ask .btn", "Cancel");
    h.wait_js("question gone", "!document.querySelector('.restore-ask')", 5);
    assert_eq!(h.js("return document.querySelectorAll('.user-bubble').length;"), json!(2));
    assert_eq!(read(&notes), "changed twice\n");

    // Editing B asks too; "Keep files" resends and leaves the files as they are.
    h.move_to(h.point(".user-bubble", Some("Prompt B"), 0.5, 0.5));
    h.click_at(h.point_in(".user-row", "Prompt B", ".msg-btn[aria-label='Edit']"));
    h.wait_js("editing", "document.activeElement?.classList.contains('user-edit-input')", 5);
    h.key("ctrl+a");
    h.type_text("Prompt C");
    h.click_text(".user-edit-bar .btn", "Save");
    h.wait_js("restore question for the edit", "!!document.querySelector('.restore-ask')", 5);
    h.click_text(".restore-ask .btn", "Keep files");
    h.wait_idle(30);
    h.wait_js("reply C", "document.querySelector('.transcript').textContent.includes('Done C.')", 10);
    assert!(h.js_bool("[...document.querySelectorAll('.user-bubble')].map(b => b.textContent).join('|') === 'Prompt A|Prompt C'"));
    assert_eq!(read(&notes), "changed twice\n");
    assert_eq!(copies(), 1, "the copy for B's edit went with it");

    // Nothing changed since C: rewinding there doesn't ask.
    h.move_to(h.point(".user-bubble", Some("Prompt C"), 0.5, 0.5));
    h.click_at(h.point_in(".user-row", "Prompt C", rewind_btn));
    h.wait_js("rewound to C", "document.querySelectorAll('.user-bubble').length === 1", 5);
    assert!(h.js_bool("!document.querySelector('.restore-ask')"));

    // Rewinding to A with "Restore files" puts both back.
    h.move_to(h.point(".user-bubble", Some("Prompt A"), 0.5, 0.5));
    h.click_at(h.point_in(".user-row", "Prompt A", rewind_btn));
    h.wait_js("restore question for A", "!!document.querySelector('.restore-ask')", 5);
    assert_eq!(h.js(&format!("return {files_listed};")).as_str(), Some("notes.txt,sub/new.txt"));
    h.click_text(".restore-ask .btn", "Restore files");
    h.wait_js("rewound to A", "!document.querySelector('.user-bubble') && !document.querySelector('.restore-ask')", 5);
    assert_eq!(read(&notes), "original\n");
    assert!(!created.exists(), "the file the agent created is gone");
    assert_eq!(copies(), 0, "no copies left");
    h.screenshot("restored");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn transcript_follows_output_and_shows_live_thinking() {
    let Some(h) = Harness::start(
        "scroll",
        Opts {
            // Thinks long enough to watch the preview change.
            effort: "medium",
            ..Opts::model()
        },
    ) else {
        return;
    };

    h.send_prompt(
        "Think step by step about which fruits are good in smoothies, then write a numbered list \
         of 40 fruits, one per line, each with a short sentence about its taste. No tools.",
    );

    // While the model reasons, the collapsed block shows one line of its latest thinking.
    h.wait_js(
        "live thinking preview",
        "document.querySelector('.thinking.live .thinking-preview')?.textContent.trim().length > 10",
        240,
    );
    let first = h.js("return document.querySelector('.thinking-preview').textContent;");
    assert!(
        h.js_bool(
            "[...document.querySelectorAll('.thinking.live .muted-line span')].some(s => s.textContent === 'Thinking')"
        ),
        "live block should say Thinking"
    );
    assert!(
        h.js_bool(
            "(() => { const p = document.querySelector('.thinking-preview'); return p.scrollHeight <= 30; })()"
        ),
        "preview must stay on one line"
    );
    sleep(Duration::from_secs(3));
    let later = h.js("return document.querySelector('.thinking-preview')?.textContent ?? '';");
    h.screenshot("thinking");
    assert_ne!(first, later, "preview should follow the reasoning as it streams");

    // Answer streams: transcript overflows and stays pinned to the bottom, with the
    // newest line clear of the composer.
    let bottom = "(() => { const t = document.querySelector('.transcript'); return t.scrollHeight > t.clientHeight + 200 && t.scrollHeight - t.scrollTop - t.clientHeight < 60; })()";
    h.wait_js("answer overflows and is followed", bottom, 400);
    let clear = "(() => { const items = [...document.querySelectorAll('.transcript-inner > *')]; const last = items[items.length - 1]; return last.getBoundingClientRect().bottom <= document.querySelector('.dock').getBoundingClientRect().top - 16; })()";
    assert!(h.js_bool(clear), "latest output must sit above the composer");
    h.screenshot("following");

    // Scrolling up stops following and shows the jump button; streaming doesn't yank it back.
    let running = h.js_bool("!!document.querySelector('.cmp-icon.stop')");
    let p = h.point(".transcript", None, 0.5, 0.4);
    h.move_to(p);
    h.xdo(&["click", "--repeat", "8", "--delay", "40", "4"]);
    h.wait_js(
        "jump button shown",
        "getComputedStyle(document.querySelector('.jump-bottom')).display !== 'none'",
        5,
    );
    let top = h.js("return document.querySelector('.transcript').scrollTop;");
    sleep(Duration::from_secs(2));
    let top2 = h.js("return document.querySelector('.transcript').scrollTop;");
    if running {
        assert_eq!(top, top2, "view must not jump while the user is reading above");
    }
    h.screenshot("scrolled-up");
    h.click(".jump-bottom");
    h.wait_js("back at bottom", "(() => { const t = document.querySelector('.transcript'); return t.scrollHeight - t.scrollTop - t.clientHeight < 60; })()", 5);
    h.wait_js(
        "jump button hidden",
        "getComputedStyle(document.querySelector('.jump-bottom')).display === 'none'",
        5,
    );

    h.wait_idle(600);
    // Committed thinking is a collapsed "Thought" row without the live preview.
    assert!(h.js_bool("!document.querySelector('.thinking-preview')"));
    assert!(h.js_bool(clear), "final answer must sit above the composer");
    h.screenshot("done");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a vision model; run with --ignored"]
fn agent_reads_images_with_preview_and_viewer() {
    let Some(h) = Harness::start(
        "readimg",
        Opts::model(),
    ) else {
        return;
    };
    std::fs::write(h.project.join("first.png"), test_png_with("CODE 7381")).unwrap();
    std::fs::write(h.project.join("second.png"), test_png_with("CODE 5524")).unwrap();

    h.send_prompt(
        "Use the Read tool to look at first.png and then second.png in the project. \
         Then reply with the text written in each image.",
    );
    h.wait_idle(300);
    h.wait_js(
        "model read both images",
        "(() => { const t = [...document.querySelectorAll('.md')].pop()?.textContent ?? ''; return t.includes('7381') && t.includes('5524'); })()",
        10,
    );

    // Expanded tool groups: one row per image, with a thumbnail. (The model may
    // have needed a few tries, so open every group.)
    h.js("document.querySelectorAll('.tool-group > .muted-line').forEach(b => { if (!b.parentElement.querySelector('.tg-panel')) b.click(); }); return true;");
    h.wait_js(
        "image rows",
        "document.querySelectorAll('.step.has-image .step-thumb').length === 2",
        5,
    );
    // Hovering a row shows a larger preview with its position.
    let row = h.point(".step.has-image", None, 0.3, 0.5);
    h.move_to(row);
    h.wait_js(
        "hover preview",
        "getComputedStyle(document.querySelector('.step.has-image .img-hover')).display === 'block'",
        5,
    );
    assert!(h.js_bool(
        "document.querySelector('.step.has-image .img-hover-cap').textContent.includes('1 of 2')"
    ));
    sleep(Duration::from_millis(400));
    h.screenshot("hover");
    // Near the top of the view the preview opens below the row instead of being cut off.
    assert!(h.js_bool(
        "(() => { const p = document.querySelector('.step.has-image .img-hover').getBoundingClientRect(); return p.top >= document.querySelector('.transcript').getBoundingClientRect().top - 1; })()"
    ), "hover preview must stay inside the transcript");

    // Clicking opens the viewer; arrows page through the conversation's images.
    h.click_at(row);
    h.wait_js("viewer open", "!!document.querySelector('.viewer .viewer-img')", 5);
    h.wait_js(
        "viewer on the first image",
        "document.querySelector('.viewer-name')?.textContent === 'first.png' && document.querySelector('.viewer-count')?.textContent === '1 of 2'",
        5,
    );
    h.screenshot("viewer");
    h.key("Right");
    h.wait_js(
        "next image",
        "document.querySelector('.viewer-name').textContent === 'second.png' && document.querySelector('.viewer-count').textContent === '2 of 2'",
        5,
    );
    h.click(".viewer-arrow");
    h.wait_js(
        "previous via button",
        "document.querySelector('.viewer-name').textContent === 'first.png'",
        5,
    );
    h.key("Escape");
    h.wait_js("viewer closed", "!document.querySelector('.viewer')", 5);
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn model_shows_images_inline_in_reply() {
    let Some(h) = Harness::start(
        "inlineimg",
        Opts::model(),
    ) else {
        return;
    };
    std::fs::create_dir_all(h.project.join("shots")).unwrap();
    std::fs::write(h.project.join("shots/result-chart.png"), test_png_with("CODE 7381")).unwrap();

    h.send_prompt(
        "Show me the image shots/result-chart.png inline in your reply, using markdown image \
         syntax, with a one-sentence caption. Don't use any tools.",
    );
    h.wait_idle(300);
    // The image is shown in the reply, loaded from disk through the app.
    h.wait_js(
        "inline image loaded",
        "(() => { const i = [...document.querySelectorAll('.md img')].pop(); return !!i && i.complete && i.naturalWidth === 640; })()",
        10,
    );
    assert!(h.js_bool(
        "[...document.querySelectorAll('.md img')].pop().getAttribute('src').startsWith('/localimg/')"
    ));
    h.screenshot("reply");

    // Clicking it opens the viewer.
    h.click(".md img");
    h.wait_js(
        "viewer shows the reply image",
        "(() => { const i = document.querySelector('.viewer .viewer-img'); return !!i && i.complete && i.naturalWidth === 640; })()",
        5,
    );
    h.screenshot("viewer");
    h.key("Escape");
    h.wait_js("viewer closed", "!document.querySelector('.viewer')", 5);
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn relaunch_focuses_window_and_restores_session() {
    let Some(mut h) = Harness::start("relaunch", Opts::default()) else {
        return;
    };
    // Named for the desktop's launcher, with an icon.
    let wid = h.wid();
    let class = h.xprop(&wid, "WM_CLASS");
    assert!(class.to_lowercase().contains("\"llama-code\", \"llama-code\""), "{class}");
    let icon = Command::new("xprop")
        .env("DISPLAY", &h.display)
        .args(["-id", &wid, "-f", "_NET_WM_ICON", "32c", "=$0,$1", "_NET_WM_ICON"])
        .output()
        .unwrap();
    let icon = String::from_utf8_lossy(&icon.stdout);
    assert!(icon.contains("=256,256"), "window icon set: {icon}");

    // A saved session and window size from a previous run are restored.
    let id = "restore-test-session";
    let session = serde_json::json!({
        "id": id,
        "title": "Remember the llamas",
        "project": h.project,
        "created": "2026-11-24T10:00:00+00:00",
        "updated": "2026-11-24T10:00:00+00:00",
        "messages": [
            {"role": "user", "content": "hello from last time"},
            {"role": "assistant", "content": "Welcome back."}
        ]
    });
    std::fs::write(h.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
    h.stop_app();
    let mut cfg = std::fs::read_to_string(&h.cfg_file).unwrap();
    cfg = cfg
        .lines()
        .filter(|l| !l.starts_with("last_session") && !l.starts_with("[window]") && !l.starts_with("width") && !l.starts_with("height") && !l.starts_with("maximized"))
        .collect::<Vec<_>>()
        .join("\n");
    cfg = format!("last_session = \"{id}\"\n{cfg}\n\n[window]\nwidth = 1100.0\nheight = 700.0\nmaximized = false\n");
    std::fs::write(&h.cfg_file, cfg).unwrap();
    h.launch_app();
    h.wait_js(
        "previous session shown",
        "document.querySelector('.user-bubble')?.textContent.includes('hello from last time')",
        10,
    );
    h.settle();
    let (_, _, w, hgt) = h.geometry();
    assert!(near(w, 1100, 4) && near(hgt, 700, 4), "window size restored: {w}x{hgt}");

    // Launching again doesn't start a second app: it brings this window back.
    h.xdo(&["windowminimize", "--sync", &h.wid()]);
    let t = Instant::now();
    while !h.window("state")["minimized"].as_bool().unwrap_or(false) {
        assert!(t.elapsed() < Duration::from_secs(5), "window did not minimize");
        sleep(Duration::from_millis(100));
    }
    let out = h.app_command().output().unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("already running"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let t = Instant::now();
    while h.window("state")["minimized"].as_bool().unwrap_or(true) {
        assert!(t.elapsed() < Duration::from_secs(5), "window was not brought back");
        sleep(Duration::from_millis(100));
    }
    h.screenshot("restored");

    // Resizing is remembered; a new, empty session isn't reopened next time.
    h.xdo(&["windowsize", "--sync", &h.wid(), "1180", "760"]);
    h.click_text(".side-item", "New");
    let t = Instant::now();
    loop {
        let c = h.config();
        let width = c.get("window").and_then(|w| w.get("width")).and_then(|v| v.as_float());
        if width == Some(1180.0) && c.get("last_session").is_none() {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(8), "config not updated: {c:?}");
        sleep(Duration::from_millis(300));
    }
}

/// A narrow window: a pane takes the room the sidebar had, so nothing is cut off at
/// the window's edge. The sidebar's button then shows it over the content, picking
/// a session puts it away, and it comes back in its column when there is room again.
/// A pane and the background tasks in the smallest window shrink to fit.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn narrow_window_fits_the_panes() {
    let Some(mut h) = Harness::start("narrow", Opts::default()) else {
        return;
    };
    for (id, title, at) in [("nw-a", "First narrow chat", "10:00"), ("nw-b", "Second narrow chat", "11:00")] {
        let session = serde_json::json!({
            "id": id, "title": title, "project": h.project,
            "created": format!("2026-11-24T{at}:00+00:00"), "updated": format!("2026-11-24T{at}:00+00:00"),
            "messages": [{"role": "user", "content": format!("hello {id}")}, {"role": "assistant", "content": "Hi."}]
        });
        std::fs::write(h.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
    }
    h.stop_app();
    h.launch_app();
    h.wait_js("sessions listed", "document.querySelectorAll('.side-session').length == 2", 10);
    h.click_text(".side-session", "Second narrow chat");
    h.wait_js("session open", "document.querySelector('.tb-title-text')?.textContent === 'Second narrow chat'", 5);
    // Everything inside the window: the right edge of the last column.
    let inside = "(() => { const b = document.querySelector('.body'); const last = b.lastElementChild.getBoundingClientRect(); return last.right <= innerWidth + 1 && b.scrollWidth <= innerWidth + 1; })()";
    let inline = "!!document.querySelector('.body > .sidebar')";

    // Session details beside the sidebar in a wide window.
    h.click(".tb-btn[title='Session details']");
    h.wait_js("details", "!!document.querySelector('.info-pane')", 5);
    assert!(h.js_bool(inline) && h.js_bool(inside));

    // The smallest window: the sidebar steps aside, the pane stays whole.
    if h.window("state")["maximized"] == true {
        h.window("unmaximize");
        h.wait_window("unmaximized", |s| s["maximized"] == false, 10);
    }
    h.xdo(&["windowsize", "--sync", &h.wid(), "860", "640"]);
    h.wait_js("narrow", "innerWidth <= 870", 5);
    h.wait_js("sidebar aside", &format!("!{inline}"), 5);
    assert!(h.js_bool(inside), "{}", h.js("return [document.querySelector('.info-pane').getBoundingClientRect().right, innerWidth];"));
    assert!(h.js_bool("document.querySelector('.tb-left').classList.contains('collapsed')"));
    assert!(h.js_bool("document.querySelector('.main').getBoundingClientRect().width >= 440"));
    // Xvfb shows the new layout a moment after the page has it.
    sleep(Duration::from_millis(400));
    h.screenshot("details-narrow");

    // Its button shows it over the content; picking a session puts it away.
    h.click(".tb-btn[title='Toggle sidebar']");
    h.wait_js("over the content", "!!document.querySelector('.sidebar-float .sidebar')", 5);
    assert!(h.js_bool("!!document.querySelector('.info-pane')"), "the pane stays");
    h.screenshot("sidebar-over");
    h.click_text(".sidebar-float .side-session", "First narrow chat");
    h.wait_js("session picked", "document.querySelector('.tb-title-text')?.textContent === 'First narrow chat'", 5);
    h.wait_js("put away", "!document.querySelector('.sidebar-float')", 5);
    // Its button again, then a click beside it, puts it away too.
    h.click(".tb-btn[title='Toggle sidebar']");
    h.wait_js("over again", "!!document.querySelector('.sidebar-float')", 5);
    h.click(".sidebar-scrim");
    h.wait_js("put away by the scrim", "!document.querySelector('.sidebar-float')", 5);

    // Without the pane there is room: back in its column.
    h.click(".tb-btn[title='Session details']");
    h.wait_js("sidebar back", inline, 5);
    assert!(h.js_bool(inside));

    // The terminal and the background tasks in the smallest window: both narrower
    // than usual, still inside.
    h.click(".tb-btn[title='Terminal']");
    h.wait_js("terminal", "!!document.querySelector('.pane .term') || !!document.querySelector('.pane')", 5);
    h.click(".tb-btn[title=More]");
    h.wait_js("more menu", "!!document.querySelector('[data-menu=more-menu]')", 5);
    h.click_text("[data-menu=more-menu] .menu-item", "Background tasks");
    h.wait_js("tasks", "!!document.querySelector('.tasks-pane')", 5);
    h.wait_js("tight", "document.querySelector('.body').classList.contains('tight')", 5);
    assert!(h.js_bool(inside), "{}", h.js("return [document.querySelector('.body').lastElementChild.getBoundingClientRect().right, innerWidth];"));
    assert!(!h.js_bool(inline));
    h.screenshot("terminal-tasks-narrow");

    // A wide window again: the sidebar is back beside them.
    h.xdo(&["windowsize", "--sync", &h.wid(), "1500", "900"]);
    h.wait_js("wide", "innerWidth >= 1490", 5);
    h.wait_js("sidebar back beside the panes", inline, 5);
    assert!(h.js_bool(inside));
    assert!(!h.js_bool("document.querySelector('.body').classList.contains('tight')"));
    h.screenshot("wide-again");
}

/// The composer's bottom row in a narrow main column (a 1440x900 window with the
/// sidebar and the Changes pane open): only the model's name gives up room, cut
/// off with an ellipsis; the permission mode and the context ring keep their size
/// and don't run into each other. Also with the folder button of a new session.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn composer_meta_row_narrow() {
    let Some(mut h) = Harness::start("meta_narrow", Opts { mode: "bypass", ..Default::default() }) else {
        return;
    };
    // A long model name like the user's; the name comes from the path alone.
    let model = h.sessions.parent().unwrap().join("Qwen3.8-27B-Abliterated-GSQ-Orca-IQ3_S-MTP.gguf");
    std::fs::write(&model, b"").unwrap();
    let id = "meta-narrow";
    let session = serde_json::json!({
        "id": id, "title": "Narrow composer", "project": h.project,
        "created": "2026-11-24T10:00:00+00:00", "updated": "2026-11-24T10:00:00+00:00",
        "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Hi."}]
    });
    std::fs::write(h.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
    h.stop_app();
    let cfg: String = std::fs::read_to_string(&h.cfg_file)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("model_path") && !l.starts_with("last_session"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&h.cfg_file, format!("last_session = \"{id}\"\nmodel_path = {:?}\n{cfg}\n", model.display().to_string())).unwrap();
    h.launch_app();
    h.wait_js("session open", "document.querySelector('.tb-title-text')?.textContent === 'Narrow composer'", 10);
    h.wait_js("model named", "document.querySelector('#model-btn')?.textContent.startsWith('Qwen3.8-27B-Abliterated')", 5);
    if h.window("state")["maximized"] == true {
        h.window("unmaximize");
        h.wait_window("unmaximized", |s| s["maximized"] == false, 10);
    }
    h.xdo(&["windowsize", "--sync", &h.wid(), "1440", "900"]);
    h.wait_js("1440 wide", "innerWidth >= 1430 && innerWidth <= 1450", 5);
    h.click(".tb-btn[title=Changes]");
    h.wait_js("changes pane", "!!document.querySelector('.diff-body')", 10);
    assert!(h.js_bool("!!document.querySelector('.body > .sidebar')"), "the sidebar stays in its column");

    // The model's name is cut off; the mode's label is whole, and the buttons
    // follow each other inside the row without overlapping.
    let fits = "(() => {
        const row = document.querySelector('.cmp-meta');
        const r = e => e.getBoundingClientRect();
        const model = document.querySelector('#model-btn'), name = model.firstElementChild;
        const mode = row.querySelector('.meta-btn[class*=mode-]'), ring = row.querySelector('.ctx-ring');
        const folder = row.querySelector('#folder-btn');
        return name.scrollWidth > name.clientWidth && name.clientWidth >= 24
            && mode.scrollWidth <= mode.clientWidth && mode.textContent === 'Bypass permissions'
            && (!folder || (r(folder).right <= r(model).left + 0.5 && folder.querySelector('span:not(.icon)').clientWidth >= 24))
            && r(model).right <= r(mode).left + 0.5
            && r(mode).right <= r(ring).left + 0.5
            && r(ring).width >= 18 && r(ring).right <= r(row).right + 0.5;
    })()";
    let measure = "const row = document.querySelector('.cmp-meta');
        const m = sel => { const e = sel ? row.querySelector(sel) : row; if (!e) return null; const b = e.getBoundingClientRect();
            return [Math.round(b.left), Math.round(b.right), e.clientWidth, e.scrollWidth]; };
        return { row: m(null), folder: m('#folder-btn'), folderName: m('#folder-btn > span:not(.icon)'), icons: [...row.querySelectorAll('#folder-btn > .icon')].map(e => e.getBoundingClientRect().width), model: m('#model-btn'), name: m('#model-btn > span'),
            mode: m('.meta-btn[class*=mode-]'), ring: m('.ctx-ring') };";
    let ok = h.js_bool(fits);
    sleep(Duration::from_millis(400));
    h.screenshot("session");
    assert!(ok, "{}", h.js(measure));

    // A new session adds the folder button at the left: it and the model's name
    // share what is left, and the folder keeps a few letters of its name.
    h.click_text(".side-item", "New");
    h.wait_js("new session", "!!document.querySelector('#folder-btn')", 5);
    let ok = h.js_bool(fits);
    sleep(Duration::from_millis(400));
    h.screenshot("new-session");
    assert!(ok, "{}", h.js(measure));
}

#[test]
#[ignore]
fn sidebar_session_menu() {
    let Some(mut h) = Harness::start("session-menu", Opts::default()) else {
        return;
    };
    for (id, title, at) in [
        ("menu-a", "First chat about llamas", "10:00"),
        ("menu-b", "Second chat about alpacas", "11:00"),
    ] {
        let session = serde_json::json!({
            "id": id, "title": title, "project": h.project,
            "created": format!("2026-11-24T{at}:00+00:00"), "updated": format!("2026-11-24T{at}:00+00:00"),
            "messages": [{"role": "user", "content": format!("hello {id}")}, {"role": "assistant", "content": "Hi."}]
        });
        std::fs::write(h.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
    }
    h.stop_app();
    h.launch_app();
    h.wait_js("sessions listed", "document.querySelectorAll('.side-session').length == 2", 10);

    // Hover a row and click its "…" button (the button only shows on hover).
    let open_menu = |h: &Harness, title: &str| {
        h.move_to(h.point(".side-session", Some(title), 0.5, 0.5));
        sleep(Duration::from_millis(200));
        let p = h.js(&format!(
            "const row = [...document.querySelectorAll('.side-session')].find(r => r.textContent.includes({t}));
             const r = row.querySelector('.dots-btn').getBoundingClientRect();
             return [r.left + r.width / 2, r.top + r.height / 2];",
            t = serde_json::to_string(title).unwrap()
        ));
        let (x, y, _, _) = h.geometry();
        h.click_at((x + p[0].as_f64().unwrap() as i32, y + p[1].as_f64().unwrap() as i32));
        h.wait_js(
            "session menu visible",
            "(() => { const m = document.querySelector('.menu.float'); if (!m) return false;
                      const r = m.getBoundingClientRect(); const s = getComputedStyle(m);
                      return s.visibility == 'visible' && r.width >= 160 && r.height > 100
                          && r.top >= 0 && r.bottom <= innerHeight; })()",
            5,
        );
    };
    let menu_open = "!!document.querySelector('.menu.float')";
    let side_titles = "[...document.querySelectorAll('.side-session-title')].map(e => e.textContent).join('|')";

    // The menu opens and stays visible after the mouse moves onto it (it used to
    // vanish with the hover and leave an invisible layer over the whole window).
    open_menu(&h, "Second chat");
    h.move_to(h.point(".menu.float .menu-item", Some("Rename"), 0.5, 0.5));
    sleep(Duration::from_millis(300));
    assert!(h.js_bool("getComputedStyle(document.querySelector('.menu.float')).visibility == 'visible'"));
    let items = h.js("return [...document.querySelectorAll('.menu.float .menu-item')].map(e => e.textContent);");
    assert_eq!(items, serde_json::json!(["PinP", "RenameR", "ForkF", "DeleteD"]));
    h.screenshot("menu-open");
    h.key("Escape");
    h.wait_js("menu closed by Escape", &format!("!{menu_open}"), 3);

    // Clicking outside closes it, and the click doesn't get stuck.
    open_menu(&h, "Second chat");
    h.click(".cmp-input");
    h.wait_js("menu closed by outside click", &format!("!{menu_open}"), 3);

    // Pin: the session moves to a Pinned group at the top, and stays pinned.
    open_menu(&h, "Second chat");
    h.click_text(".menu.float .menu-item", "Pin");
    h.wait_js(
        "pinned group",
        "document.querySelector('.side-pinned')?.textContent.includes('Second chat')",
        5,
    );
    let saved: Value = serde_json::from_slice(&std::fs::read(h.sessions.join("menu-b.json")).unwrap()).unwrap();
    assert_eq!(saved["pinned"], true);
    let updated = chrono::DateTime::parse_from_rfc3339(saved["updated"].as_str().unwrap()).unwrap();
    assert_eq!(updated, chrono::DateTime::parse_from_rfc3339("2026-11-24T11:00:00+00:00").unwrap(), "pinning keeps the session's time");

    // Fork with the keyboard shortcut: a copy opens.
    open_menu(&h, "First chat");
    h.key("f");
    h.wait_js(
        "fork opened",
        "document.querySelector('.tb-title-text')?.textContent.includes('First chat about llamas (fork)')
         && document.querySelector('.transcript')?.textContent.includes('hello menu-a')",
        5,
    );
    assert!(h.js_bool(&format!("{side_titles}.includes('First chat about llamas (fork)')")));

    // Rename from the menu.
    open_menu(&h, "(fork)");
    h.key("r");
    h.wait_js("rename field", "document.activeElement?.classList.contains('side-rename')", 3);
    h.type_text("Llama fork");
    h.key("Return");
    h.wait_js("renamed", &format!("{side_titles}.includes('Llama fork')"), 3);

    // Delete asks first; Cancel keeps the session.
    open_menu(&h, "First chat");
    h.click_text(".menu.float .menu-item", "Delete");
    h.wait_js(
        "delete confirmation",
        "document.querySelector('.confirm-modal')?.textContent.includes('First chat about llamas')",
        3,
    );
    h.screenshot("confirm-delete");
    h.click_text(".confirm-modal .btn", "Cancel");
    h.wait_js("dialog closed", "!document.querySelector('.confirm-modal')", 3);
    assert!(h.sessions.join("menu-a.json").exists());

    // Confirming deletes it.
    open_menu(&h, "First chat");
    h.key("d");
    h.wait_js("delete confirmation again", "!!document.querySelector('.confirm-modal')", 3);
    h.click_text(".confirm-modal .btn", "Delete");
    h.wait_js("deleted", &format!("!{side_titles}.includes('First chat about llamas')"), 5);
    assert!(!h.sessions.join("menu-a.json").exists());

    // The app still responds: opening another session works.
    h.click_text(".side-session", "Second chat");
    h.wait_js(
        "other session opens",
        "document.querySelector('.transcript')?.textContent.includes('hello menu-b')",
        5,
    );

    // A row near the bottom of a short window opens its menu upwards, fully visible.
    h.xdo(&["windowsize", "--sync", &h.wid(), "1000", "420"]);
    h.settle();
    let last = h.js("const t = [...document.querySelectorAll('.side-session-title')]; return t[t.length - 1].textContent;");
    open_menu(&h, last.as_str().unwrap());
    h.screenshot("menu-flipped");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn model_writes_session_titles_unless_turned_off() {
    let Some(h) = Harness::start(
        "titles",
        Opts::model(),
    ) else {
        return;
    };
    let title = "document.querySelector('.tb-title-text')?.textContent.trim() ?? ''";
    let side_titles = "[...document.querySelectorAll('.side-session-title')].map(e => e.textContent).join('|')";
    let saved = |h: &Harness| -> Value {
        let f = std::fs::read_dir(&h.sessions)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .max_by_key(|p| std::fs::metadata(p).unwrap().created().unwrap())
            .expect("a saved session");
        serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap()
    };

    // A greeting alone isn't a topic: the first-message title stays for now.
    h.send_prompt("Hello!");
    h.wait_idle(300);
    // A title request (wrongly made) would be answered by now.
    sleep(Duration::from_secs(2));
    assert_eq!(h.js(&format!("return {title};")), "Hello!");
    let s = saved(&h);
    assert_eq!(s["title_attempts"].as_u64().unwrap_or(0), 0, "no title request for a greeting");

    // Once there's a task, the model names the session (title bar and sidebar).
    h.send_prompt("Write a Python function that checks whether a number is prime. Reply with just the code and do not use any tools.");
    h.wait_idle(300);
    h.wait_js(
        "generated title",
        &format!("(() => {{ const t = {title}; return t && t != 'Hello!' && !t.startsWith('Write a Python'); }})()"),
        90,
    );
    let generated = h.js(&format!("return {title};")).as_str().unwrap().to_string();
    h.screenshot("generated");
    assert!(h.js_bool(&format!("{side_titles}.includes({})", serde_json::to_string(&generated).unwrap())));
    let words = generated.split_whitespace().count();
    assert!((1..=8).contains(&words), "short title: {generated:?}");
    assert!(!generated.contains(['"', '*', '`', '\n']) && !generated.ends_with('.'), "clean title: {generated:?}");
    assert!(generated.to_lowercase().contains("prime"), "title names the task: {generated:?}");
    let s = saved(&h);
    assert_eq!(s["title"], generated.as_str());
    assert_eq!(s["title_kind"], "generated");

    // Turned off in Settings: new sessions keep their first message as the title.
    h.click_text(".side-item", "Settings");
    h.wait_js("settings", "!!document.querySelector('#auto-titles-toggle')", 10);
    assert!(h.js_bool("document.querySelector('#auto-titles-toggle').getAttribute('aria-checked') == 'true'"), "on by default");
    h.click("#auto-titles-toggle");
    h.wait_js("toggle off", "document.querySelector('#auto-titles-toggle').getAttribute('aria-checked') == 'false'", 5);
    assert_eq!(h.config()["auto_titles"].as_bool(), Some(false));
    h.screenshot("toggle-off");
    h.key("Escape");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);
    h.click_text(".side-item", "New");
    h.wait_js("empty chat", "!!document.querySelector('.empty')", 5);
    let prompt = "Write a Rust function that reverses a string.";
    h.send_prompt(prompt);
    h.wait_idle(300);
    sleep(Duration::from_secs(2));
    assert_eq!(h.js(&format!("return {title};")), prompt);
    let s = saved(&h);
    assert_eq!(s["title"], prompt);
    assert_eq!(s["title_attempts"].as_u64().unwrap_or(0), 0);
    assert!(h.js_bool(&format!("{side_titles}.includes({})", serde_json::to_string(&generated).unwrap())), "the earlier title stays");

}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn streaming_renders_only_the_live_reply_and_survives_other_pages() {
    let Some(mut h) = Harness::start(
        "stream-renders",
        Opts {
            // Long plain answers: thinking first only delays them (or spirals).
            effort: "off",
            ..Opts::model()
        },
    ) else {
        return;
    };
    // A conversation with some history (markdown and highlighted code to re-render).
    let mut msgs = Vec::new();
    for i in 0..15 {
        msgs.push(serde_json::json!({"role": "user", "content": format!("Question {i}")}));
        msgs.push(serde_json::json!({"role": "assistant", "content":
            format!("Answer {i}:\n\n```rust\nfn f{i}() -> u32 {{\n    {i}\n}}\n```\n\nDone.")}));
    }
    h.open_saved_session("hist", "History session", Value::Array(msgs));
    h.send_prompt(
        "Write a numbered list of 40 animals, one per line, each with a short sentence \
         about where it lives. No tools.",
    );
    // The reply's text is streaming (a 16th markdown block below the 15 old answers).
    h.wait_js(
        "answer streaming",
        "document.querySelectorAll('.transcript .md').length > 15 && !!document.querySelector('.cmp-icon.stop')",
        400,
    );
    h.post("/renders", "reset").unwrap();
    sleep(Duration::from_secs(3));
    let renders = h.post("/renders", "").unwrap();
    eprintln!("renders during 3 s of streaming: {renders}");
    let count = |k: &str| renders.get(k).and_then(Value::as_u64).unwrap_or(0);
    h.screenshot("streaming");
    assert!(
        count("streaming") >= 5,
        "the live reply should update while streaming: {renders}"
    );
    assert!(
        count("chat") <= 3,
        "the transcript must not re-render per token: {renders}"
    );

    // Leaving the chat mid-run doesn't stop the run, and the session can be opened
    // again while it's running.
    h.click_text(".side-item", "Models");
    h.wait_js(
        "models page",
        "document.querySelector('.page-inner h1')?.textContent === 'Models'",
        10,
    );
    sleep(Duration::from_secs(2));
    // The only session in the sidebar (its title may already be the model's).
    h.click(".side-session");
    h.wait_js("back in the chat", "!!document.querySelector('.transcript')", 10);
    h.wait_idle(600);
    h.wait_js(
        "reply finished and shown",
        "[...document.querySelectorAll('.transcript .md')].pop()?.querySelectorAll('li').length >= 35",
        10,
    );
    h.screenshot("done");
    let saved: Value =
        serde_json::from_slice(&std::fs::read(h.sessions.join("hist.json")).unwrap()).unwrap();
    let last = saved["messages"].as_array().unwrap().last().cloned().unwrap();
    assert_eq!(last["role"], "assistant", "the reply was saved");
    assert!(last["content"].as_str().unwrap_or("").contains("40"));
}

/// A stand-in llama-server that prints log lines but never becomes healthy, so the
/// app stays on "Loading model" until it is stopped.
fn fake_loading_server() -> &'static str {
    // Written once: tests running in parallel would rewrite it under each other.
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fake-llama-server");
        std::fs::write(
            &path,
            "#!/bin/bash\ni=0\nwhile true; do i=$((i+1)); echo \"fake-load step $i\" >&2; sleep 0.2; done\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.display().to_string()
    })
}

/// `Opts::env` that makes the app start [`fake_loading_server`].
fn fake_server_env() -> &'static [(&'static str, &'static str)] {
    Box::leak(Box::new([("LLAMA_CODE_SERVER_BIN", fake_loading_server())]))
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn stop_while_model_loads() {
    let Some(mut h) = Harness::start(
        "stop-loading",
        Opts {
            mode: "bypass",
            with_model: true,
            env: fake_server_env(),
            ..Default::default()
        },
    ) else {
        return;
    };

    h.send_prompt("Say hi.");
    h.wait_js(
        "loading model",
        "document.querySelector('.transcript')?.textContent.includes('Loading model')",
        20,
    );
    assert_eq!(h.servers().len(), 1, "expected the fake llama-server to run");

    // The server log can be read while the model loads.
    h.click_text(".side-item", "Settings");
    h.wait_js("settings dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "llama.cpp");
    h.click_text(".settings-modal button", "Show log");
    h.wait_js(
        "server log shown during load",
        "document.querySelector('.settings-modal .log')?.textContent.includes('fake-load step')",
        5,
    );
    h.screenshot("log-while-loading");
    h.key("Escape");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);

    let t = Instant::now();
    h.click(".cmp-icon.stop");
    h.wait_idle(5);
    let took = t.elapsed();
    assert!(took < Duration::from_secs(3), "Stop took {took:?} to return to idle");
    h.screenshot("stopped");
    assert!(
        h.js_bool("!document.querySelector('.error-line')"),
        "Stop during loading must not show an error"
    );
    assert!(
        h.js_bool("!document.querySelector('.transcript')?.textContent.includes('Loading model')"),
        "loading status must go away"
    );
    // The half-loaded server is killed with the run.
    let t = Instant::now();
    while !h.servers().is_empty() {
        assert!(t.elapsed() < Duration::from_secs(5), "llama-server still running after Stop");
        sleep(Duration::from_millis(100));
    }
    h.stop_app();
}

impl Harness {
    /// Tokens the shared llama-server processed per request, from its log:
    /// `(task id, prompt tokens evaluated)`.
    fn prompt_evals(&self) -> Vec<(u64, u64)> {
        self.shared_server_log()
            .lines()
            .filter(|l| l.contains("prompt eval time"))
            .filter_map(|l| {
                let task = l.split("| task ").nth(1)?.split_whitespace().next()?.parse().ok()?;
                let n = l.rsplit(" / ").next()?.split_whitespace().next()?.parse().ok()?;
                Some((task, n))
            })
            .collect()
    }
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn prompt_cache_survives_claude_md_edit() {
    let Some(h) = Harness::start(
        "prompt-cache",
        Opts::model(),
    ) else {
        return;
    };
    let notes = h.project.join("CLAUDE.md");
    std::fs::write(&notes, "# Notes\nThe project codename is Bluebird.\n").unwrap();
    // No title requests in between, so every logged request is the agent's.
    h.click_text(".side-item", "Settings");
    h.wait_js("settings", "!!document.querySelector('#auto-titles-toggle')", 10);
    h.click("#auto-titles-toggle");
    h.wait_js("titles off", "document.querySelector('#auto-titles-toggle').getAttribute('aria-checked') == 'false'", 5);
    h.key("Escape");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);

    // The server is shared: count only this test's requests.
    let earlier = h.prompt_evals().len();
    h.send_prompt("Reply with only the word apple. Do not use any tools.");
    h.wait_idle(300);
    let first = h.prompt_evals().split_off(earlier);
    assert!(!first.is_empty(), "no prompt eval lines in the server log");

    // Editing CLAUDE.md mid-session must not change the prompt the model has cached.
    std::fs::write(&notes, "# Notes\nThe project codename is Bluebird.\nDeploy to staging only.\n").unwrap();
    h.send_prompt("Now reply with only the word pear. Do not use any tools.");
    h.wait_idle(300);
    let second = h.prompt_evals().split_off(earlier + first.len());
    let (_, n) = *second.first().expect("a request for the second turn");
    eprintln!("prompt tokens processed: first turn {}, second turn {n}", first[0].1);
    h.screenshot("done");
    assert!(
        n < 400,
        "second turn reprocessed {n} prompt tokens (first turn: {}); the cached prefix was lost",
        first[0].1
    );
}

/// With the real model: an Explore subagent shares the main conversation's
/// cached start, and afterwards llama-server brings the main conversation back
/// from its RAM prompt cache instead of processing it again.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn subagent_keeps_the_main_conversation_cached() {
    use serde_json::json;
    let Some(mut h) = Harness::start("subagent-cache", Opts::model()) else {
        return;
    };
    std::fs::create_dir_all(h.project.join("src")).unwrap();
    std::fs::write(h.project.join("src/greet.rs"), "pub fn greet() -> &'static str {\n    \"hello\"\n}\n").unwrap();
    std::fs::write(h.project.join("src/main.rs"), "mod greet;\n\nfn main() {\n    println!(\"{}\", greet::greet());\n}\n").unwrap();
    // A conversation long enough (~10k tokens with the ~4.3k-token system prompt
    // and tools) that the subagent, which shares only that start, makes
    // llama-server save it to the RAM cache (it keeps less than half of it), and
    // short enough that the tests' 16k window doesn't compact it.
    let log: String = (0..380).map(|i| format!("line {i:04}: checksum {:04x} ok\n", i * 7919 % 65536)).collect();
    h.open_saved_session(
        "subagent-cache",
        "Checksums",
        json!([
            {"role":"user","content":"Here is the checksum log, keep it in mind."},
            {"role":"assistant","content": format!("Noted. The log:\n{log}")},
        ]),
    );
    // No title requests in between, so every logged request is the agent's.
    h.click_text(".side-item", "Settings");
    h.wait_js("settings", "!!document.querySelector('#auto-titles-toggle')", 10);
    if h.js_bool("document.querySelector('#auto-titles-toggle').getAttribute('aria-checked') == 'true'") {
        h.click("#auto-titles-toggle");
    }
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);

    let earlier = h.prompt_evals().len();
    h.send_prompt(
        "Use the Agent tool with subagent_type explore to find which file in this project defines the function greet. Then reply with only that file's path.",
    );
    h.wait_idle(600);
    h.wait_js("subagent row", "!!document.querySelector('.agent-row')", 5);
    assert!(
        h.js_bool("document.querySelector('.transcript').textContent.includes('greet.rs')"),
        "the reply names the file"
    );
    h.screenshot("done");

    // Requests in order: the main agent's first, the subagent's, then the main
    // agent's again.
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(h.sessions.join("subagent-cache.json")).unwrap()).unwrap();
    let agent_call = saved["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|m| m["tool_calls"].as_array().cloned().unwrap_or_default())
        .find(|c| c["function"]["name"] == "Agent")
        .expect("the main agent started a subagent");
    let sub = &saved["tool_results"][agent_call["id"].as_str().unwrap()]["display"]["messages"];
    let sub_requests = sub.as_array().unwrap().iter().filter(|m| m["role"] == "assistant").count();
    let evals: Vec<u64> = h.prompt_evals().split_off(earlier).into_iter().map(|(_, n)| n).collect();
    eprintln!("prompt tokens processed per request: {evals:?} ({sub_requests} by the subagent)");
    assert!(evals.len() > sub_requests + 1, "{evals:?}");
    // Long enough that llama-server saved it when the subagent started (other
    // tests may have left its first part cached, so count the whole prompt).
    let prompt = saved["last_usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    assert!(prompt > 8600, "the main conversation should be long: {prompt} tokens");
    // The subagent's first request reuses the cached system prompt and tools.
    assert!(evals[1] < 2500, "the subagent processed its whole prompt: {evals:?}");
    // The main agent's next request processes only what is new (the call and
    // the report), not the whole conversation.
    let resume = evals[1 + sub_requests];
    assert!(resume < 2000, "the main conversation was processed again ({resume} tokens): {evals:?}");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model; run with --ignored"]
fn stop_keeps_the_partial_reply() {
    let Some(h) = Harness::start(
        "stop-partial",
        Opts {
            // Long plain answers: thinking first only delays them (or spirals).
            effort: "off",
            ..Opts::model()
        },
    ) else {
        return;
    };
    h.send_prompt("Write a numbered list of 80 rivers, one per line, each with its country. No tools.");
    h.wait_js(
        "answer streaming",
        "(document.querySelector('.transcript .md')?.querySelectorAll('li').length ?? 0) >= 5",
        400,
    );
    h.click(".cmp-icon.stop");
    h.wait_idle(30);
    // The text written so far stays, marked as cut off, and is saved.
    h.wait_js(
        "partial reply kept",
        "[...document.querySelectorAll('.transcript .md')].pop()?.textContent.includes('[Interrupted by the user]')",
        10,
    );
    h.screenshot("stopped");
    let saved: Value = {
        let f = std::fs::read_dir(&h.sessions).unwrap().flatten().next().unwrap().path();
        serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap()
    };
    let last = saved["messages"].as_array().unwrap().last().cloned().unwrap();
    assert_eq!(last["role"], "assistant");
    assert!(last["content"].as_str().unwrap().contains("[Interrupted by the user]"));
}

/// A plain PNG of the given size (needs ImageMagick).
fn png_sized(w: u32, h: u32, color: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("t.png");
    let ok = Command::new("convert")
        .args(["-size", &format!("{w}x{h}"), &format!("xc:{color}")])
        .arg(&p)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "ImageMagick convert is needed for this test");
    std::fs::read(p).unwrap()
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn rewritten_reply_image_is_shown_fresh() {
    let Some(mut h) = Harness::start("replyimg", Opts::default()) else {
        return;
    };
    // A screenshot the model shows in a reply...
    std::fs::create_dir_all(h.project.join("shots")).unwrap();
    let shot = h.project.join("shots/screen.png");
    std::fs::write(&shot, png_sized(640, 360, "#2a7fd4")).unwrap();
    let reply = |id: &str| {
        serde_json::json!([
            {"role": "user", "content": format!("show the screen ({id})")},
            {"role": "assistant", "content": "Here it is:\n\n![screen](shots/screen.png)"}
        ])
    };
    let later = serde_json::json!({
        "id": "img-later", "title": "Later look at the screen", "project": h.project,
        "created": "2026-11-24T09:00:00+00:00", "updated": "2026-11-24T09:00:00+00:00",
        "messages": reply("later"),
    });
    std::fs::write(h.sessions.join("img-later.json"), later.to_string()).unwrap();
    h.open_saved_session("img-first", "First look at the screen", reply("first"));
    let img_width = "(() => { const i = document.querySelector('.transcript .md img'); return i && i.complete ? i.naturalWidth : 0; })()";
    h.wait_js("first image loaded", &format!("{img_width} === 640"), 10);

    // ...is regenerated under the same file name (a different picture).
    std::fs::write(&shot, png_sized(320, 180, "#d45a2a")).unwrap();
    let f = std::fs::File::options().write(true).open(&shot).unwrap();
    f.set_modified(std::time::SystemTime::now() + Duration::from_secs(5)).unwrap();
    drop(f);

    // A reply drawn after that shows the new picture, not the webview's cached one.
    h.click_text(".side-session", "Later look at the screen");
    h.wait_js(
        "other session open",
        "document.querySelector('.transcript').innerText.includes('show the screen (later)')",
        10,
    );
    h.wait_js("new image shown", &format!("{img_width} === 320"), 10);
    h.screenshot("fresh");

    // Clicking it opens the viewer on the same, current picture.
    h.click(".transcript .md img");
    h.wait_js(
        "viewer shows the current image",
        "(() => { const i = document.querySelector('.viewer .viewer-img'); return !!i && i.complete && i.naturalWidth === 320; })()",
        5,
    );
    h.key("Escape");
    h.wait_js("viewer closed", "!document.querySelector('.viewer')", 5);
}

/// Whether the test model has a multi-token prediction head: by its file name, or
/// the head's tensor in its header (Qwen4's quants carry one without saying so).
fn has_mtp(h: &Harness) -> bool {
    use std::io::Read;
    let path = h.model.as_ref().unwrap();
    let mtp = path.to_string_lossy().to_lowercase().contains("mtp") || {
        let mut head = Vec::new();
        let _ = std::fs::File::open(path).map(|f| f.take(32 << 20).read_to_end(&mut head));
        head.windows(13).any(|w| w == b"nextn.eh_proj")
    };
    if !mtp {
        eprintln!("skipping: the test model has no MTP head");
    }
    mtp
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model with an MTP head; run with --ignored"]
fn mtp_model_settings_and_server_flags() {
    // Fresh settings for the model, as after downloading it. The app starts the
    // fake server, which shows the command line it would run llama-server with.
    let Some(mut h) = Harness::start(
        "mtp-settings",
        Opts {
            mode: "bypass",
            with_model: true,
            fresh_model_settings: true,
            env: fake_server_env(),
            ..Default::default()
        },
    ) else {
        return;
    };
    if !has_mtp(&h) {
        return;
    }

    // Settings > Model: the MTP switch shows for this model and is on by default;
    // KV cache type and an automatic context size are saved per model.
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("mtp row", "!!document.querySelector('#mtp-toggle')", 10);
    assert!(h.js_bool("document.querySelector('#mtp-toggle').classList.contains('on')"));
    h.click("#mtp-toggle");
    h.wait_js("mtp off", "!document.querySelector('#mtp-toggle').classList.contains('on')", 5);
    assert_eq!(h.model_cfg().unwrap()["mtp"].as_bool(), Some(false));
    h.click("#mtp-toggle");
    h.wait_js("mtp on", "document.querySelector('#mtp-toggle').classList.contains('on')", 5);
    assert_eq!(h.model_cfg().unwrap()["mtp"].as_bool(), Some(true));
    assert!(h.js_bool("document.querySelector('#kv-cache .on').textContent === 'f16'"));
    h.click_text("#kv-cache button", "q8_0");
    h.wait_js("q8_0 chosen", "document.querySelector('#kv-cache .on').textContent === 'q8_0'", 5);
    assert_eq!(h.model_cfg().unwrap()["kv_cache"].as_str(), Some("q8_0"));
    h.set_field("ctx-size", "0");
    assert_eq!(h.model_cfg().unwrap()["ctx_size"].as_integer(), Some(0));
    // Leading NAME=value words of the extra arguments are llama-server's environment.
    let extra = "GGML_OP_OFFLOAD_MIN_BATCH=384 --spec-draft-n-max 2";
    h.set_field("extra-args", extra);
    assert_eq!(h.model_cfg().unwrap()["extra_args"].as_str(), Some(extra));
    h.screenshot("model-settings");
    h.key("Escape");
    h.wait_js("dialog closed", "!document.querySelector('.settings-modal')", 5);

    // Effort levels come from the template's allow-list (it rejects anything else).
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    let levels: Vec<String> = serde_json::from_value(h.js(
        "return [...document.querySelectorAll('.submenu .model-row-name')].map(e => e.textContent);",
    ))
    .unwrap();
    assert_eq!(levels, ["Off", "Low", "Medium", "Extra high"]);
    assert!(h.js_bool("document.querySelector('#model-btn').textContent.includes('Extra high')"));
    h.move_to(h.point(".sub-trigger", None, 0.5, 0.5));
    h.wait_js(
        "effort flyout",
        "getComputedStyle(document.querySelector('.submenu')).visibility === 'visible'",
        5,
    );
    h.screenshot("effort-menu");
    h.click_text(".submenu .model-row", "Low");
    h.wait_js("menu closed", "!document.querySelector('.model-menu-keys')", 5);
    assert_eq!(h.model_cfg().unwrap()["effort"].as_str(), Some("low"));

    // The server is started with drafting from the MTP head, the chosen KV cache,
    // an automatic context and one slot.
    h.send_prompt("Say hi.");
    h.wait_js(
        "loading model",
        "document.querySelector('.transcript')?.textContent.includes('Loading model')",
        20,
    );
    let servers = h.servers();
    assert_eq!(servers.len(), 1, "one llama-server");
    let cmd = cmdline(&servers[0]);
    for flag in [
        "--spec-type draft-mtp",
        "--spec-draft-n-ubatch 64",
        "-ctk q8_0",
        "-ctv q8_0",
        "-fitc 16384",
        "-np 1",
        // Qwen vision models get a bigger automatic image budget.
        "--image-min-tokens 1024",
    ] {
        assert!(cmd.contains(flag), "{flag} missing from: {cmd}");
    }
    assert!(!cmd.contains(" -c "), "automatic context passes no -c: {cmd}");
    assert!(cmd.contains("--spec-draft-n-max 2") && !cmd.contains("GGML_"), "extra arguments: {cmd}");
    let environ = std::fs::read(format!("/proc/{}/environ", servers[0])).unwrap();
    assert!(
        environ.split(|b| *b == 0).any(|v| v == b"GGML_OP_OFFLOAD_MIN_BATCH=384"),
        "the variable from the extra arguments is in llama-server's environment"
    );
    // The real llama-server accepts these arguments: it parses them all before
    // `--version`, which then exits without loading anything.
    let args: Vec<String> = std::fs::read(format!("/proc/{}/cmdline", servers[0]))
        .unwrap()
        .split(|b| *b == 0)
        .filter(|a| !a.is_empty())
        .map(|a| String::from_utf8_lossy(a).to_string())
        .skip_while(|a| !a.ends_with("fake-llama-server"))
        .skip(1)
        .collect();
    let real = user_data_dir().join("builds/current/llama-server");
    let out = Command::new(&real).args(&args).arg("--version").output().unwrap();
    assert!(
        out.status.success(),
        "llama-server rejected the app's arguments {args:?}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    h.screenshot("loading");
    h.kill_app_and_check_server_exits();
}

/// A GGUF file with an architecture and dimensions, padded (sparse) to `size` bytes.
fn fake_gguf(path: &Path, arch: &str, layers: u32, size: u64) {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(3u64.to_le_bytes());
    let key = |b: &mut Vec<u8>, k: &str, ty: u32| {
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(ty.to_le_bytes());
    };
    key(&mut b, "general.architecture", 8);
    b.extend((arch.len() as u64).to_le_bytes());
    b.extend(arch.as_bytes());
    key(&mut b, &format!("{arch}.block_count"), 4);
    b.extend(layers.to_le_bytes());
    key(&mut b, &format!("{arch}.embedding_length"), 4);
    b.extend(5120u32.to_le_bytes());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b).unwrap();
    std::fs::File::options().write(true).open(path).unwrap().set_len(size).unwrap();
}

/// A model used for the first time starts from the server settings of a model
/// already set up with the same base model (an abliterated copy of a model set up by hand),
/// and Settings says where they came from. A different base model doesn't.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn new_model_takes_settings_of_its_base_model() {
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("data/models");
    let base = models.join("test__Base-27B-GGUF/Base-27B-IQ3_S.gguf");
    let abliterated = models.join("test__Base-27B-Abliterated-GGUF/Base-27B-Abliterated-IQ3_S.gguf");
    let other = models.join("test__Other-27B-GGUF/Other-27B-IQ3_S.gguf");
    fake_gguf(&base, "qwen35", 64, 40_000_000);
    fake_gguf(&abliterated, "qwen35", 64, 40_400_000);
    fake_gguf(&other, "llama", 80, 40_000_000);
    let data: &'static str = Box::leak(dir.path().join("data").display().to_string().into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_DATA_DIR", data)]));
    let Some(mut h) = Harness::start(
        "base-model-settings",
        Opts { env, fresh_model_settings: true, ..Default::default() },
    ) else {
        return;
    };
    // The base model is selected and set up.
    h.stop_app();
    let cfg: String = std::fs::read_to_string(&h.cfg_file)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("model_path"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(
        &h.cfg_file,
        format!(
            "model_path = {:?}\n{cfg}\n\n[models.\"Base-27B-IQ3_S\"]\nctx_size = 0\nextra_args = \"-fitt 700 -ub 256\"\nvision = true\nmmproj_on_cpu = true\nmtp = true\nkv_cache = \"q8_0\"\n",
            base.display().to_string()
        ),
    )
    .unwrap();
    h.launch_app();

    let use_model = |name: &str| {
        h.click_text(".side-item", "Models");
        h.wait_js(
            "models listed",
            &format!("!!document.querySelector(\"#local-models .row[data-name='{name}']\")"),
            10,
        );
        h.js(&format!(
            "document.querySelector(\"#local-models .row[data-name='{name}'] .btn.primary\").id = 'use-model'; return true;"
        ));
        h.click("#use-model");
        h.wait_js(
            "model active",
            &format!("!!document.querySelector(\"#local-models .row.active[data-name='{name}']\")"),
            10,
        );
    };

    use_model("Base-27B-Abliterated-IQ3_S");
    let ms = h.model_cfg().expect("settings stored on first use");
    assert_eq!(ms["settings_from"].as_str(), Some("Base-27B-IQ3_S"), "{ms:?}");
    assert_eq!(ms["ctx_size"].as_integer(), Some(0));
    assert_eq!(ms["extra_args"].as_str(), Some("-fitt 700 -ub 256"));
    assert_eq!(ms["kv_cache"].as_str(), Some("q8_0"));
    assert_eq!(ms["mmproj_on_cpu"].as_bool(), Some(true));

    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("model section", "!!document.querySelector('#ctx-size')", 10);
    assert!(
        h.js_bool("[...document.querySelectorAll('.settings-content .set-desc')].some(e => e.textContent.endsWith('Server settings copied from Base-27B-IQ3_S, the same base model.'))"),
        "Settings names the model the settings came from"
    );
    assert!(h.js_bool("document.querySelector('#ctx-size').value === '0'"));
    assert!(h.js_bool("document.querySelector('#kv-cache .on').textContent === 'q8_0'"));
    assert!(h.js_bool("document.querySelector('#extra-args').value === '-fitt 700 -ub 256'"));
    h.screenshot("copied-settings");
    h.key("Escape");
    h.wait_js("dialog closed", "!document.querySelector('.settings-modal')", 5);

    // Another base model starts from the defaults, without the note.
    use_model("Other-27B-IQ3_S");
    let ms = h.model_cfg().expect("settings stored on first use");
    assert!(ms.get("settings_from").is_none() && ms.get("ctx_size").is_none(), "{ms:?}");
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("model section", "!!document.querySelector('#ctx-size')", 10);
    assert!(h.js_bool("!document.querySelector('.settings-content').textContent.includes('copied from')"));
}

/// Settings → Sampling → Thinking budget: on and automatic by default (the cap of the
/// effort level shown), a number goes into each request instead, and switched off
/// the requests carry no budget.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn thinking_budget_setting() {
    use serde_json::json;
    let (port, seen) = serve_chat(|_, _| {
        sse(&[
            json!({"choices":[{"delta":{"content": "Done."}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
        ])
    });
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("Fake-8B-Q4_K_M.gguf");
    fake_gguf(&model, "llama", 32, 10_000_000);
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(mut h) = Harness::start("thinking-budget", Opts { mode: "bypass", env, fresh_model_settings: true, ..Default::default() }) else {
        return;
    };
    // A model without effort levels, so the automatic budget is the full one.
    h.stop_app();
    let cfg: String = std::fs::read_to_string(&h.cfg_file)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with("model_path"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&h.cfg_file, format!("model_path = {:?}\n{cfg}\n", model.display().to_string())).unwrap();
    h.launch_app();
    let open_sampling = || {
        h.click_text(".side-item", "Settings");
        h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
        h.click_text(".settings-nav-item", "Sampling");
        h.wait_js("sampling section", "!!document.querySelector('#thinking-budget-toggle')", 10);
    };
    let close_settings = || {
        h.key("Escape");
        h.wait_js("dialog closed", "!document.querySelector('.settings-modal')", 5);
    };
    let budget = || h.model_cfg().and_then(|m| m["sampling"].get("thinking_budget").and_then(|v| v.as_integer()));
    // The last agent request (titles have no tools).
    let last_request = || seen.lock().unwrap().iter().rev().find(|r| r.get("tools").is_some()).cloned().unwrap();

    // On by default, automatic: the field is empty and says what that means.
    open_sampling();
    assert!(h.js_bool("document.querySelector('#thinking-budget-toggle').getAttribute('aria-checked') === 'true'"));
    assert!(
        h.js_bool("document.querySelector('#s-thinking_budget').value === '' && document.querySelector('#s-thinking_budget').placeholder === 'Automatic (32,768)'"),
        "{:?}",
        h.js("return document.querySelector('#s-thinking_budget').placeholder;")
    );
    // A number of tokens.
    h.set_field("s-thinking_budget", "6000");
    assert_eq!(budget(), Some(6000));
    h.screenshot("budget-set");
    close_settings();
    h.send_prompt("Say done");
    h.wait_idle(30);
    assert_eq!(last_request()["reasoning_budget_tokens"], 6000);

    // Off: the field goes away and requests carry no budget.
    open_sampling();
    h.wait_js("field shows the number", "document.querySelector('#s-thinking_budget')?.value === '6000'", 5);
    h.click("#thinking-budget-toggle");
    h.wait_js("field hidden", "!document.querySelector('#s-thinking_budget')", 5);
    assert_eq!(budget(), Some(0));
    h.screenshot("budget-off");
    close_settings();
    h.send_prompt("Say done again");
    h.wait_idle(30);
    let r = last_request();
    assert!(r.get("reasoning_budget_tokens").is_none() && r.get("reasoning_budget_message").is_none(), "{r}");

    // On again: automatic.
    open_sampling();
    h.click("#thinking-budget-toggle");
    h.wait_js("field back, empty", "document.querySelector('#s-thinking_budget')?.value === ''", 5);
    assert_eq!(budget(), None);
}

/// MiniCPM5-15B-A2.5B starts with its model card's sampling for thinking (no top-k,
/// min-p 0), and Settings offers the card's set for thinking off too.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn minicpm5_starts_with_its_model_cards_sampling() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("data/models/openbmb__MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf");
    fake_gguf(&model, "minicpm5_moe", 28, 20_000_000);
    let data: &'static str = Box::leak(dir.path().join("data").display().to_string().into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_DATA_DIR", data)]));
    let Some(h) = Harness::start("minicpm5-sampling", Opts { env, fresh_model_settings: true, ..Default::default() }) else {
        return;
    };
    let name = "MiniCPM5-15B-A2.5B-Q8_0";
    h.click_text(".side-item", "Models");
    h.wait_js("model listed", &format!("!!document.querySelector(\"#local-models .row[data-name='{name}']\")"), 10);
    h.js(&format!("document.querySelector(\"#local-models .row[data-name='{name}'] .btn.primary\").id = 'use-model'; return true;"));
    h.click("#use-model");
    h.wait_js("model active", &format!("!!document.querySelector(\"#local-models .row.active[data-name='{name}']\")"), 10);
    let sampling = |m: &toml::Value| {
        ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"]
            .map(|k| m["sampling"].get(k).map(|v| v.as_float().unwrap_or_else(|| v.as_integer().unwrap() as f64)))
    };
    let ms = h.model_cfg().expect("settings stored on first use");
    assert_eq!(sampling(&ms), [1.0, 0.95, 0.0, 0.0, 0.0, 1.0].map(Some), "{ms:?}");

    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Sampling");
    h.wait_js("sampling section", "!!document.querySelector('#s-temperature')", 10);
    assert!(
        h.js_bool("['s-temperature', 's-top_p', 's-top_k', 's-min_p'].map(id => document.getElementById(id).value).join() === '1,0.95,0,0'"),
        "the fields show the preset: {:?}",
        h.js("return ['s-temperature', 's-top_p', 's-top_k', 's-min_p'].map(id => document.getElementById(id).value);")
    );
    assert!(h.js_bool("document.querySelector('.settings-content').textContent.includes('one set for thinking, one for when thinking is off')"));
    h.click_text(".set-buttons .btn", "Recommended (thinking off)");
    h.wait_js("thinking-off preset", "document.querySelector('#s-presence_penalty').value === '1.5'", 5);
    assert_eq!(sampling(&h.model_cfg().unwrap()), [0.7, 0.8, 20.0, 0.0, 1.5, 1.0].map(Some));
    h.screenshot("presets");
    h.click_text(".set-buttons .btn", "Recommended (thinking)");
    h.wait_js("thinking preset", "document.querySelector('#s-top_k').value === '0'", 5);
    assert_eq!(sampling(&h.model_cfg().unwrap()), [1.0, 0.95, 0.0, 0.0, 0.0, 1.0].map(Some));
}

/// The parts of Qwen4's chat template the app reads: its efforts ("off" among
/// them), the default set in an if/else, and the refusal of enable_thinking=false
/// beside another effort.
const QWEN4_TEMPLATE: &str = r#"{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}"#;

/// [`fake_gguf`] with a chat template.
fn fake_gguf_with_template(path: &Path, arch: &str, layers: u32, template: &str, size: u64) {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    let key = |b: &mut Vec<u8>, k: &str, ty: u32| {
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(ty.to_le_bytes());
    };
    key(&mut b, "general.architecture", 8);
    b.extend((arch.len() as u64).to_le_bytes());
    b.extend(arch.as_bytes());
    key(&mut b, &format!("{arch}.block_count"), 4);
    b.extend(layers.to_le_bytes());
    key(&mut b, &format!("{arch}.embedding_length"), 4);
    b.extend(2048u32.to_le_bytes());
    key(&mut b, "tokenizer.chat_template", 8);
    b.extend((template.len() as u64).to_le_bytes());
    b.extend(template.as_bytes());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b).unwrap();
    std::fs::File::options().write(true).open(path).unwrap().set_len(size).unwrap();
}

/// Qwen4-35B-A3B: its model card's sampling on first use, its template's efforts
/// (Off, Low, High, Extra high; High when none is chosen), runs that leave the
/// effort to the template, and session titles asked for with thinking switched off
/// alone (the template refuses enable_thinking=false beside another effort, which
/// the title request used to send).
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn qwen4_efforts_presets_and_titles() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let name = "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002";
    let model = dir.path().join(format!("data/models/unsloth__Qwen4-35B-A3B-GGUF/{name}.gguf"));
    fake_gguf_with_template(&model, "qwen4exp", 41, QWEN4_TEMPLATE, 20_000_000);
    let (port, seen) = serve_chat(|req, _| {
        let say = |text: &str| {
            sse(&[
                json!({"choices":[{"delta":{"content": text}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
            ])
        };
        if req.get("tools").is_none() {
            return say("Prime checker");
        }
        say("def is_prime(n): ...")
    });
    let data: &'static str = Box::leak(dir.path().join("data").display().to_string().into_boxed_str());
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_DATA_DIR", data),
        ("LLAMA_CODE_SERVER_URL", url),
        ("LLAMA_CODE_SERVER_BIN", "/bin/true"),
    ]));
    let Some(h) = Harness::start("qwen4", Opts { mode: "bypass", env, fresh_model_settings: true, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Models");
    h.wait_js("model listed", &format!("!!document.querySelector(\"#local-models .row[data-name='{name}']\")"), 10);
    h.js(&format!("document.querySelector(\"#local-models .row[data-name='{name}'] .btn.primary\").id = 'use-model'; return true;"));
    h.click("#use-model");
    h.wait_js("model active", &format!("!!document.querySelector(\"#local-models .row.active[data-name='{name}']\")"), 10);
    let sampling = |m: &toml::Value| {
        ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"]
            .map(|k| m["sampling"].get(k).map(|v| v.as_float().unwrap_or_else(|| v.as_integer().unwrap() as f64)))
    };
    let ms = h.model_cfg().expect("settings stored on first use");
    assert_eq!(sampling(&ms), [1.0, 0.95, 20.0, 0.0, 0.0, 1.0].map(Some), "{ms:?}");

    // The template's efforts, High by default.
    h.click_text(".side-item", "New");
    h.wait_js("empty chat", "!!document.querySelector('.empty')", 5);
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    let levels: Vec<String> = serde_json::from_value(h.js(
        "return [...document.querySelectorAll('.submenu .model-row-name')].map(e => e.textContent);",
    ))
    .unwrap();
    assert_eq!(levels, ["Off", "Low", "High", "Extra high"]);
    // Its name without the file's shard number and quantization.
    assert!(
        h.js_bool("document.querySelector('#model-btn').textContent === 'Qwen4-35B-A3BHigh'"),
        "{:?}",
        h.js("return document.querySelector('#model-btn').textContent;")
    );
    h.move_to(h.point(".sub-trigger", None, 0.5, 0.5));
    h.wait_js("effort flyout", "getComputedStyle(document.querySelector('.submenu')).visibility === 'visible'", 5);
    h.screenshot("effort-menu");
    h.key("Escape");
    h.wait_js("menu closed", "!document.querySelector('.model-menu-keys')", 5);

    // A run leaves the effort to the template; the title switches thinking off with
    // enable_thinking=false alone (the real template refuses it beside "low", which
    // went with it before, and refuses reasoning_effort="off" beside the
    // enable_thinking=true llama-server passes by default).
    h.send_prompt("Write a Python function that checks whether a number is prime.");
    h.wait_idle(60);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('def is_prime')", 10);
    h.wait_js("generated title", "document.querySelector('.tb-title-text')?.textContent.trim() === 'Prime checker'", 30);
    h.screenshot("titled");
    let reqs = seen.lock().unwrap().clone();
    let run = reqs.iter().find(|r| r.get("tools").is_some()).expect("a run request");
    assert!(run.get("chat_template_kwargs").is_none(), "the template's default: {run}");
    assert_eq!((run["temperature"].as_f64(), run["top_k"].as_i64()), (Some(1.0), Some(20)));
    let title = reqs.iter().find(|r| r.get("tools").is_none()).expect("a title request");
    assert_eq!(title["chat_template_kwargs"], json!({"enable_thinking": false}), "{title}");

    // Off from the menu: thinking switched off, as the template allows.
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    h.move_to(h.point(".sub-trigger", None, 0.5, 0.5));
    h.wait_js("effort flyout", "getComputedStyle(document.querySelector('.submenu')).visibility === 'visible'", 5);
    h.click_text(".submenu .model-row", "Off");
    h.wait_js("menu closed", "!document.querySelector('.model-menu-keys')", 5);
    assert_eq!(h.model_cfg().unwrap()["effort"].as_str(), Some("off"));
    let before = seen.lock().unwrap().len();
    h.send_prompt("And one for even numbers.");
    h.wait_idle(60);
    let reqs = seen.lock().unwrap().clone();
    let run = reqs[before..].iter().find(|r| r.get("tools").is_some()).expect("a run request");
    assert_eq!(run["chat_template_kwargs"], json!({"enable_thinking": false}), "{run}");
}

/// The Models page on Unsloth's Qwen4 repo: the MTP head on its own isn't offered
/// as a model, the vision projector offered is the BF16 one, and the n-gram table
/// in each quant's second file counts as read from disk (not loaded) for the fit.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn qwen4_repo_on_the_models_page() {
    use serde_json::json;
    let repo = "unsloth/Qwen4-35B-A3B-GGUF";
    let gb = 1_000_000_000u64;
    let tree = json!([
        {"type": "file", "path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": 2 * gb, "lfs": {"size": 2 * gb}},
        {"type": "file", "path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size": 12 * gb, "lfs": {"size": 12 * gb}},
        {"type": "file", "path": "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", "size": 3 * gb, "lfs": {"size": 3 * gb}},
        {"type": "file", "path": "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf", "size": 22 * gb, "lfs": {"size": 22 * gb}},
        {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "size": 2 * gb, "lfs": {"size": 2 * gb}},
        {"type": "file", "path": "mmproj-F16.gguf", "size": 899_000_000u64, "lfs": {"size": 899_000_000u64}},
        {"type": "file", "path": "mmproj-BF16.gguf", "size": 902_822_144u64, "lfs": {"size": 902_822_144u64}},
        {"type": "file", "path": "mmproj-F32.gguf", "size": 1_786_000_000u64, "lfs": {"size": 1_786_000_000u64}},
        {"type": "file", "path": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", "size": 22 * gb, "lfs": {"size": 22 * gb}}
    ])
    .to_string();
    let info = json!({"id": repo, "downloads": 1000, "likes": 50, "lastModified": "2026-12-01T10:00:00.000Z",
        "pipeline_tag": "image-text-to-text", "gguf": {"total": 56_376_690_560u64, "context_length": 1_048_576}, "tags": ["gguf"]});
    // The header of a quant's second file: only the per-layer table. Its numbers
    // are kept below 0x80 so the stand-in can serve it as text.
    let mut table = Vec::new();
    table.extend(b"GGUF");
    table.extend(3u32.to_le_bytes());
    table.extend(1u64.to_le_bytes());
    table.extend(1u64.to_le_bytes());
    let k = "split.count";
    table.extend((k.len() as u64).to_le_bytes());
    table.extend(k.as_bytes());
    table.extend(2u32.to_le_bytes());
    table.extend(2u16.to_le_bytes());
    let t = "per_layer_token_embd.weight";
    table.extend((t.len() as u64).to_le_bytes());
    table.extend(t.as_bytes());
    table.extend(2u32.to_le_bytes());
    table.extend(64u64.to_le_bytes());
    table.extend(100u64.to_le_bytes());
    table.extend(8u32.to_le_bytes());
    table.extend(0u64.to_le_bytes());
    let table = String::from_utf8(table).unwrap();
    let (hub, hub_seen) = serve_http(move |path, _| {
        let js = |v: String| ("200 OK", vec![("Content-Type", "application/json".to_string())], v);
        if path.starts_with("/api/models?") {
            return js(json!([info]).to_string());
        }
        if path.starts_with("/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main") {
            return js(tree.clone());
        }
        if path.ends_with("-00002-of-00002.gguf") {
            return ("200 OK", vec![("Content-Type", "application/octet-stream".into())], table.clone());
        }
        ("404 Not Found", vec![], String::new())
    });
    let dir = tempfile::tempdir().unwrap();
    let data: &'static str = Box::leak(dir.path().join("data").display().to_string().into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_DATA_DIR", data),
        ("LLAMA_CODE_HF_URL", &*Box::leak(format!("http://127.0.0.1:{hub}").into_boxed_str())),
    ]));
    let Some(h) = Harness::start("qwen4-repo", Opts { env, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Models");
    h.wait_js("results", "document.querySelectorAll('#hf-results .row').length === 1", 10);
    h.js("document.querySelector('#hf-results .row').click(); return true;");
    h.wait_js("variants", "document.querySelectorAll('#hf-variants .hf-variant').length >= 1", 10);
    let labels = h.js("return [...document.querySelectorAll('#hf-variants .hf-quant-name')].map(e => e.textContent);");
    assert_eq!(labels, json!(["UD-Q4_K_XL", "UD-Q8_K_XL"]), "no MTP head, no engram file");
    // The BF16 projector (861.0 MB), not the F16 one (857.3 MB).
    assert!(
        h.js_bool("document.querySelector('#hf-with-vision').textContent.includes('(861.0 MB)')"),
        "{:?}",
        h.js("return document.querySelector('#hf-with-vision')?.textContent;")
    );
    // Both tables' headers were read; a quant counts without its table.
    let heads: Vec<String> = hub_seen
        .lock()
        .unwrap()
        .iter()
        .filter_map(|r| r.lines().next().map(String::from))
        .filter(|l| l.contains("-00002-of-00002.gguf "))
        .collect();
    assert_eq!(heads.len(), 2, "{heads:?}");
    let q8 = ".hf-variant[data-label=\"Qwen4-35B-A3B-UD-Q8_K_XL\"]";
    let fit = h.js(&format!("return document.querySelector('{q8} .fit')?.textContent ?? '';"));
    if fit == "" {
        eprintln!("graphics memory unknown here: no fit shown");
    } else {
        // 3 GB loaded (of 25 GB) fits a GPU, so the Q8 is the best fit.
        assert_eq!(fit, "Fits on the GPU");
        assert!(h.js_bool(&format!("document.querySelector('{q8}').textContent.includes('Best fit')")));
        assert!(h.js_bool(&format!(
            "document.querySelector('{q8} .fit').title.includes('The 20.5 GB n-gram table stays on disk')"
        )));
    }
    assert!(h.js_bool(&format!("document.querySelector('{q8} .hf-on-disk').title.startsWith('The n-gram table (20.5 GB)')")));
    sleep(Duration::from_millis(400));
    h.screenshot("repo");
}

#[test]
#[ignore = "needs Xvfb/openbox/xdotool and a model with an MTP head; run with --ignored"]
fn mtp_drafts_and_speed_shown() {
    let Some(h) = Harness::start(
        "mtp-speed",
        Opts {
            env: &[("LLAMA_CODE_PANE", "info")],
            ..Opts::model()
        },
    ) else {
        return;
    };
    if !has_mtp(&h) {
        return;
    }
    // A reply: the server drafts with the MTP head, and the info pane shows the
    // speed and how many drafted tokens were accepted.
    h.send_prompt(
        "Without using any tools, write a Python function is_prime(n) with a docstring, \
         then three example calls with their results. Reply with only the code block.",
    );
    h.wait_idle(600);
    // The code block shows the code exactly as written (Python's highlighting used
    // to leave each line's newline inside a <span>, double-spacing the block).
    // The session is saved just after the run ends.
    let t = Instant::now();
    let reply = loop {
        let saved = std::fs::read_dir(&h.sessions)
            .unwrap()
            .flatten()
            .filter_map(|e| serde_json::from_str::<Value>(&std::fs::read_to_string(e.path()).ok()?).ok())
            .find_map(|s| {
                let last = s["messages"].as_array()?.last()?.clone();
                (last["role"] == "assistant").then(|| last["content"].as_str().map(String::from))?
            });
        if let Some(r) = saved {
            break r;
        }
        assert!(t.elapsed() < Duration::from_secs(10), "reply not saved");
        sleep(Duration::from_millis(100));
    };
    let code = regex::Regex::new(r"(?s)```\w*\n(.*?)\n?```")
        .unwrap()
        .captures(&reply)
        .unwrap_or_else(|| panic!("no code block in: {reply}"))[1]
        .to_string();
    assert!(code.contains("is_prime"), "{code}");
    let shown = h.js("return document.querySelector('.transcript pre').textContent;");
    assert_eq!(shown.as_str(), Some(code.as_str()), "rendered code block differs from the reply");
    h.wait_js("speed shown", "!!document.querySelector('#gen-speed')", 10);
    let speed = h.js("return document.querySelector('#gen-speed').textContent;");
    let speed = speed.as_str().unwrap().to_string();
    eprintln!("info pane: {speed}");
    assert!(
        regex::Regex::new(r"^\d+ tokens/s · \d+% of drafts accepted$").unwrap().is_match(&speed),
        "{speed}"
    );
    // The context size the server reports.
    assert!(
        h.js_bool("document.querySelector('.info-pane').textContent.includes('of 16384 tokens')"),
        "context size shown"
    );
    h.screenshot("info-pane");
}

/// A stand-in llama-server for the chat API: `/health`, `/props` (a 52k window),
/// and every POST to `/v1/chat/completions` answered with the SSE body
/// `answer(request, index)` gives, where `index` counts the agent's requests (the
/// ones with tools). Keeps every chat request body.
fn serve_chat(
    answer: impl Fn(&Value, usize) -> String + Send + 'static,
) -> (u16, std::sync::Arc<Mutex<Vec<Value>>>) {
    serve_chat_with(r#"{"default_generation_settings":{"n_ctx":52000}}"#, answer)
}

/// [`serve_chat`] for a model that can see images.
fn serve_chat_vision(
    answer: impl Fn(&Value, usize) -> String + Send + 'static,
) -> (u16, std::sync::Arc<Mutex<Vec<Value>>>) {
    serve_chat_with(r#"{"default_generation_settings":{"n_ctx":52000},"modalities":{"vision":true}}"#, answer)
}

/// [`serve_chat`] answering /props with `props`.
fn serve_chat_with(
    props: &'static str,
    answer: impl Fn(&Value, usize) -> String + Send + 'static,
) -> (u16, std::sync::Arc<Mutex<Vec<Value>>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = std::sync::Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen = log.clone();
    std::thread::spawn(move || {
        let mut agent_requests = 0;
        for mut stream in listener.incoming().flatten() {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 65536];
            let head_end = loop {
                if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(i + 4);
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break None,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let Some(head_end) = head_end else { continue };
            let head = String::from_utf8_lossy(&buf[..head_end]).to_lowercase();
            let len: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:").and_then(|v| v.trim().parse().ok()))
                .unwrap_or(0);
            while buf.len() < head_end + len {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            let (ctype, body) = match path.as_str() {
                "/health" => ("application/json", r#"{"status":"ok"}"#.to_string()),
                "/props" => ("application/json", props.to_string()),
                // A token per character.
                "/tokenize" => {
                    let req: Value = serde_json::from_slice(&buf[head_end..]).unwrap_or(Value::Null);
                    let n = req["content"].as_str().map_or(0, |t| t.chars().count());
                    ("application/json", serde_json::json!({ "tokens": vec![0; n] }).to_string())
                }
                "/v1/chat/completions" => {
                    let req: Value = serde_json::from_slice(&buf[head_end..]).unwrap_or(Value::Null);
                    seen.lock().unwrap().push(req.clone());
                    let idx = agent_requests;
                    if req.get("tools").is_some() {
                        agent_requests += 1;
                    }
                    ("text/event-stream", answer(&req, idx))
                }
                _ => ("text/plain", String::new()),
            };
            // The body in pieces, each followed by its pause (see `sse_pause`).
            let mut pieces: Vec<(String, u64)> = Vec::new();
            let mut rest = body.as_str();
            while let Some(i) = rest.find(": pause ") {
                let after = &rest[i + ": pause ".len()..];
                let end = after.find("\n\n").expect("pause line");
                pieces.push((rest[..i].to_string(), after[..end].parse().expect("pause ms")));
                rest = &after[end + 2..];
            }
            pieces.push((rest.to_string(), 0));
            let len: usize = pieces.iter().map(|(p, _)| p.len()).sum();
            // Written on its own thread, so a paused reply doesn't hold up others.
            std::thread::spawn(move || {
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(head.as_bytes());
                for (piece, ms) in pieces {
                    let _ = stream.write_all(piece.as_bytes());
                    let _ = stream.flush();
                    sleep(Duration::from_millis(ms));
                }
            });
        }
    });
    (port, log)
}

/// What the OpenRouter stand-in got: each chat request's Authorization header and body.
type OpenRouterLog = std::sync::Arc<Mutex<Vec<(String, Value)>>>;

/// A stand-in for OpenRouter's API at the returned URL (`…/api/v1`): `GET /models`
/// lists `test/model` (40,960 tokens of context, thinks at low, medium or high
/// effort, takes tools), `free/coder:free` (free, 131,072, doesn't think),
/// `vision/seer` (reads images, thinks at low or high, 1M context) and
/// `plain/chat` (can't use tools); `GET /key` accepts `sk-or-test` (with $4.25 left)
/// and refuses other keys; each `POST /chat/completions` with that key is answered
/// with `answer(request, index)`, where `index` counts the requests with tools.
fn serve_openrouter(answer: impl Fn(&Value, usize) -> String + Send + 'static) -> (String, OpenRouterLog) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log: OpenRouterLog = Default::default();
    let seen = log.clone();
    std::thread::spawn(move || {
        let mut agent_requests = 0;
        for mut stream in listener.incoming().flatten() {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 65536];
            let head_end = loop {
                if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(i + 4);
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break None,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let Some(head_end) = head_end else { continue };
            let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
            let lower = head.to_lowercase();
            let len: usize = lower
                .lines()
                .find_map(|l| l.strip_prefix("content-length:").and_then(|v| v.trim().parse().ok()))
                .unwrap_or(0);
            while buf.len() < head_end + len {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let auth = head
                .lines()
                .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("authorization")).map(|(_, v)| v.trim().to_string()))
                .unwrap_or_default();
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            let refused = (
                "401 Unauthorized",
                "application/json",
                r#"{"error":{"code":401,"message":"User not found."}}"#.to_string(),
            );
            let (status, ctype, body) = match path.as_str() {
                "/api/v1/models" => ("200 OK", "application/json", serde_json::json!({"data": [{
                    "id": "test/model",
                    "name": "Test: Model",
                    "created": 100,
                    "context_length": 40960,
                    "architecture": {"input_modalities": ["text"]},
                    "top_provider": {"context_length": 40960, "max_completion_tokens": 8192},
                    "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                    "supported_parameters": ["tools", "tool_choice", "reasoning", "temperature"],
                    "reasoning": {"supported_efforts": ["high", "medium", "low"], "default_effort": "medium", "mandatory": false}
                }, {
                    "id": "free/coder:free",
                    "name": "Free: Coder (free)",
                    "created": 300,
                    "context_length": 131072,
                    "architecture": {"input_modalities": ["text"]},
                    "pricing": {"prompt": "0", "completion": "0"},
                    "supported_parameters": ["tools", "temperature"]
                }, {
                    "id": "vision/seer",
                    "name": "Vision: Seer",
                    "description": "Sees images and thinks hard about them.",
                    "created": 200,
                    "context_length": 1000000,
                    "architecture": {"input_modalities": ["text", "image"]},
                    "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                    "supported_parameters": ["tools", "reasoning"],
                    "reasoning": {"supported_efforts": ["low", "high"], "default_effort": "high", "mandatory": true}
                }, {
                    "id": "plain/chat",
                    "name": "Plain: Chat",
                    "created": 400,
                    "context_length": 8192,
                    "pricing": {"prompt": "0", "completion": "0"},
                    "supported_parameters": ["temperature"]
                }]}).to_string()),
                "/api/v1/key" if auth == "Bearer sk-or-test" => ("200 OK", "application/json",
                    r#"{"data":{"label":"test","usage":0.5,"limit_remaining":4.25,"is_free_tier":false}}"#.to_string()),
                "/api/v1/key" => refused.clone(),
                "/api/v1/chat/completions" if auth != "Bearer sk-or-test" => refused.clone(),
                "/api/v1/chat/completions" => {
                    let req: Value = serde_json::from_slice(&buf[head_end..]).unwrap_or(Value::Null);
                    seen.lock().unwrap().push((auth.clone(), req.clone()));
                    let idx = agent_requests;
                    if req.get("tools").is_some() {
                        agent_requests += 1;
                    }
                    ("200 OK", "text/event-stream", answer(&req, idx))
                }
                _ => ("404 Not Found", "text/plain", String::new()),
            };
            let _ = stream.write_all(
                format!("HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                    .as_bytes(),
            );
        }
    });
    (format!("http://127.0.0.1:{port}/api/v1"), log)
}

/// The app's environment for an OpenRouter stand-in at `url`, ignoring any key
/// in the environment the tests run in.
fn openrouter_env(url: String) -> &'static [(&'static str, &'static str)] {
    let url: &'static str = Box::leak(url.into_boxed_str());
    Box::leak(Box::new([("LLAMA_CODE_OPENROUTER_URL", url), ("OPENROUTER_API_KEY", "")]))
}

/// An SSE body from these chunks.
fn sse(chunks: &[Value]) -> String {
    sse_events(chunks) + "data: [DONE]\n\n"
}

/// These chunks as SSE events, without the end of the stream.
fn sse_events(chunks: &[Value]) -> String {
    chunks.iter().map(|c| format!("data: {c}\n\n")).collect()
}

/// In a `serve_chat` answer: the server holds the rest of the reply back for `ms`
/// here, so the app shows the reply so far as still streaming.
fn sse_pause(ms: u64) -> String {
    format!(": pause {ms}\n\n")
}

/// A scripted chat for the subagent tests: answers each agent request (index)
/// with `step(index)`, titles with "Greeting".
fn scripted_subagent_chat(step: fn(usize) -> Vec<Value>) -> &'static [(&'static str, &'static str)] {
    let (port, _seen) = serve_chat(move |req, idx| {
        use serde_json::json;
        if req.get("tools").is_none() {
            return sse(&[
                json!({"choices":[{"delta":{"content":"Greeting"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]);
        }
        let chunks = step(idx);
        // A pause marker: the rest of the reply comes 3 s later.
        match chunks.iter().position(|c| c.get("pause").is_some()) {
            Some(i) => sse_events(&chunks[..i]) + &sse_pause(3000) + &sse(&chunks[i + 1..]),
            None => sse(&chunks),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]))
}

/// Chunks of a reply that calls one tool.
fn call_chunks(id: &str, name: &str, args: Value) -> Vec<Value> {
    use serde_json::json;
    vec![
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":args.to_string()}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
    ]
}

/// Chunks of a final reply.
fn text_chunks(text: &str) -> Vec<Value> {
    use serde_json::json;
    vec![
        json!({"choices":[{"delta":{"content":text}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":4100,"completion_tokens":60}}),
    ]
}

/// An Explore subagent shows its type, task and last steps while it works, a
/// summary line when done, and its task, steps and report when opened; the main
/// agent gets only the report.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn subagent_row_shows_progress_and_report() {
    use serde_json::json;
    let env = scripted_subagent_chat(|idx| match idx {
        0 => call_chunks("agent_1", "Agent", json!({"description":"Find the greeting","prompt":"Which file says hello? Give the line.","subagent_type":"explore"})),
        1 => call_chunks("sub_1", "Grep", json!({"pattern":"hello"})),
        2 => {
            let mut c = vec![json!({"choices":[{"delta":{"reasoning_content":"Grep found notes.txt; reading it."}}]}), json!({"pause": true})];
            c.extend(call_chunks("sub_2", "Read", json!({"file_path":"notes.txt"})));
            c
        }
        3 => text_chunks("hello is at notes.txt:1."),
        _ => text_chunks("The greeting is in notes.txt, line 1."),
    });
    let Some(h) = Harness::start("subagent-row", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    std::fs::write(h.project.join("notes.txt"), "hello\n").unwrap();
    h.send_prompt("Where is the greeting?");

    // While it thinks before its second step: the running line and the step so far.
    h.wait_js("subagent running", "document.querySelectorAll('.agent-row.active .agent-step').length === 1", 15);
    assert!(h.js_bool("document.querySelector('.agent-kind').textContent === 'Explore'"));
    assert!(h.js_bool("document.querySelector('.agent-desc').textContent === 'Find the greeting'"));
    assert!(h.js_bool("document.querySelector('.agent-step-title').textContent === 'Searched for hello'"));
    assert!(h.js_bool("document.querySelector('.agent-row.active .clay-spinner') !== null"));
    sleep(Duration::from_millis(500));
    h.screenshot("running");

    h.wait_idle(30);
    h.wait_js("main reply", "document.querySelector('.transcript').textContent.includes('The greeting is in notes.txt, line 1.')", 10);
    assert!(h.js_bool("!document.querySelector('.agent-row.active') && !document.querySelector('.agent-preview')"));
    let meta = h.js("return document.querySelector('.agent-meta').textContent;");
    assert!(meta.as_str().is_some_and(|m| m.starts_with("2 tool uses · 4.2k tokens · ")), "{meta}");

    // Opened: the brief, its steps and its report.
    h.click(".agent-head");
    h.wait_js("panel", "!!document.querySelector('.agent-panel')", 5);
    assert!(h.js_bool("document.querySelector('.agent-brief-text').textContent === 'Which file says hello? Give the line.'"));
    assert!(h.js_bool("document.querySelectorAll('.agent-panel .tool-group').length >= 1"));
    assert!(h.js_bool("document.querySelector('.agent-report').textContent.includes('hello is at notes.txt:1.')"));
    h.click(".agent-panel .tool-group .muted-line");
    h.wait_js("steps", "document.querySelector('.agent-panel .tg-panel')?.textContent.includes('Read notes.txt')", 5);
    sleep(Duration::from_millis(300));
    h.screenshot("opened");

    // Saved: the session keeps what the subagent did.
    let saved: Value = std::fs::read_dir(&h.sessions)
        .unwrap()
        .flatten()
        .find(|e| e.path().extension().is_some_and(|x| x == "json"))
        .map(|e| serde_json::from_str(&std::fs::read_to_string(e.path()).unwrap()).unwrap())
        .expect("session saved");
    let out = &saved["tool_results"]["agent_1"];
    assert_eq!(out["content"], "hello is at notes.txt:1.");
    assert_eq!(out["display"]["kind"], "subagent");
    assert_eq!(out["display"]["messages"].as_array().map(Vec::len), Some(6));
}

/// A subagent's command asks for permission with the subagent named on the
/// card; Stop ends the subagent and the run.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn subagent_asks_permission_and_stops() {
    use serde_json::json;
    let env = scripted_subagent_chat(|idx| match idx {
        0 => call_chunks("agent_1", "Agent", json!({"description":"Run the checks","prompt":"Run echo, then wait.","subagent_type":"general"})),
        1 => call_chunks("sub_1", "Bash", json!({"command":"echo checked","description":"Print a word"})),
        2 => call_chunks("sub_2", "Bash", json!({"command":"sleep 30","description":"Wait a while"})),
        _ => text_chunks("never"),
    });
    let Some(h) = Harness::start("subagent-ask", Opts { mode: "ask", with_model: true, env, ..Default::default() }) else {
        return;
    };
    h.send_prompt("Run the checks.");
    h.wait_js("permission for the subagent", "!!document.querySelector('.perm-card .perm-from')", 15);
    assert!(h.js_bool("document.querySelector('.perm-from').textContent === 'Requested by the General subagent · Run the checks'"));
    assert!(h.js_bool("document.querySelector('.agent-meta').textContent === 'waiting for permission'"));
    sleep(Duration::from_millis(500));
    h.screenshot("asking");
    h.click(".perm-card .btn.primary");
    h.wait_js("second command asks", "document.querySelector('.perm-card')?.textContent.includes('sleep 30')", 15);
    h.click(".perm-card .btn.primary");
    h.wait_js("running", "document.querySelector('.agent-step:last-child .step-dot.run') !== null", 10);
    h.click(".cmp-icon.stop");
    h.wait_idle(15);
    h.wait_js("stopped", "document.querySelector('.agent-meta')?.textContent.startsWith('stopped')", 5);
    assert!(!h.js_bool("!!document.querySelector('.perm-card')"));
    sleep(Duration::from_millis(500));
    h.screenshot("stopped");
}

/// A general subagent's edits are undone by rewinding past its Agent call.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn rewind_restores_a_subagents_edits() {
    use serde_json::json;
    let env = scripted_subagent_chat(|idx| match idx {
        0 => call_chunks("agent_1", "Agent", json!({"description":"Change the note","prompt":"Replace hello with bye in notes.txt.","subagent_type":"general"})),
        1 => call_chunks("sub_1", "Edit", json!({"file_path":"notes.txt","old_string":"hello","new_string":"bye"})),
        2 => text_chunks("notes.txt now says bye."),
        _ => text_chunks("Done: notes.txt says bye."),
    });
    let Some(h) = Harness::start("subagent-rewind", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    let notes = h.project.join("notes.txt");
    std::fs::write(&notes, "hello\n").unwrap();
    h.send_prompt("Change the note.");
    h.wait_idle(30);
    h.wait_js("reply", "document.querySelector('.transcript').textContent.includes('Done: notes.txt says bye.')", 10);
    assert_eq!(std::fs::read_to_string(&notes).unwrap(), "bye\n");
    h.move_to(h.point(".user-bubble", None, 0.5, 0.5));
    h.click(".user-row .msg-btn[aria-label='Rewind to here']");
    h.wait_js("restore question", "!!document.querySelector('.restore-ask')", 5);
    assert_eq!(h.js("return [...document.querySelectorAll('.restore-file')].map(e => e.textContent).join(',');").as_str(), Some("notes.txt"));
    h.click_text(".restore-ask .btn", "Restore files");
    h.wait_js("rewound", "!document.querySelector('.user-bubble')", 5);
    assert_eq!(std::fs::read_to_string(&notes).unwrap(), "hello\n");
}

/// A reply that filled the window while thinking is kept in the transcript, the
/// model is told and asked again, and the run ends normally; every request carries
/// a thinking budget and the retry doesn't resend the cut-off thinking.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn thinking_cut_off_is_retried() {
    use serde_json::json;
    let (port, seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            // The title.
            return sse(&[
                json!({"choices":[{"delta":{"content":"Calculator"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]);
        }
        match idx {
            0 => sse(&[
                json!({"choices":[{"delta":{"reasoning_content":"Planning the whole program in my head: the lexer first, "}}]}),
                json!({"choices":[{"delta":{"reasoning_content":"then the parser, then every test, draft after draft."}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"length"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":51234}}),
            ]),
            _ => sse(&[
                json!({"choices":[{"delta":{"content":"Wrote the files and the tests pass."}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":40}}),
            ]),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(mut h) = Harness::start(
        "cut-off",
        Opts {
            mode: "bypass",
            with_model: true,
            env,
            ..Default::default()
        },
    ) else {
        return;
    };

    h.send_prompt("Build a calculator.");
    // wait_js fails if the app shows an error line.
    h.wait_idle(30);
    h.wait_js(
        "final reply",
        "document.querySelector('.transcript')?.textContent.includes('Wrote the files and the tests pass.')",
        10,
    );
    let note = h.js("return document.querySelector('.app-note-text')?.textContent ?? null;");
    assert_eq!(
        note.as_str(),
        Some("Reply cut off after 51,234 tokens of thinking, before it did anything. Asked the model to act in smaller steps."),
    );
    // The cut-off thinking is still there to look at: a thinking row before the note.
    assert!(h.js_bool(
        "(() => { const t = document.querySelector('.transcript-inner'); const th = t.querySelector('.thinking'); const n = t.querySelector('.app-note'); return th && n && (th.compareDocumentPosition(n) & Node.DOCUMENT_POSITION_FOLLOWING); })()"
    ));
    // The run takes milliseconds here; let the webview paint its last frame.
    sleep(Duration::from_millis(500));
    h.screenshot("after-cut-off");

    let reqs: Vec<Value> = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.get("tools").is_some())
        .cloned()
        .collect();
    assert_eq!(reqs.len(), 2, "one retry");
    for r in &reqs {
        assert!(r["reasoning_budget_tokens"].as_u64().is_some_and(|b| b > 0), "budget sent: {r}");
        assert!(r["reasoning_budget_message"].is_string());
    }
    let retry = reqs[1]["messages"].to_string();
    assert!(!retry.contains("Planning the whole program"), "cut-off thinking resent");
    assert!(retry.contains("Your previous reply was cut off"), "the model is told");

    // The session keeps the cut-off reply (marked) and the note.
    h.stop_app();
    let file = std::fs::read_dir(&h.sessions)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "json"))
        .expect("session file");
    let saved: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let kinds: Vec<Option<&str>> = saved["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["kind"].as_str())
        .collect();
    assert_eq!(kinds, [None, Some("cut-off"), Some("note"), None]);
}

/// A tool result is cut to fit a sixth of the window in tokens (counted by the
/// server), not only to 30,000 characters: 10,000 characters of Japanese are
/// 10,000 tokens to the fake server, over the 8,666 of its 52k window.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn long_tool_output_is_cut_to_fit_the_window() {
    use serde_json::json;
    let (port, seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return sse(&text_chunks("Legend"));
        }
        match idx {
            0 => sse(&call_chunks(
                "call_dump",
                "Bash",
                json!({"command": "for i in $(seq 2000); do printf '伝説の少女'; done", "description": "Print the legend"}),
            )),
            _ => sse(&text_chunks("Printed it.")),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(h) = Harness::start("output-cut", Opts { mode: "bypass", with_model: true, env, ..Default::default() }) else {
        return;
    };
    h.send_prompt("Print the legend.");
    h.wait_idle(30);
    h.wait_js("final reply", "document.querySelector('.transcript')?.textContent.includes('Printed it.')", 10);

    // The model got the cut output: head and tail, under the budget.
    let reqs: Vec<Value> = seen.lock().unwrap().iter().filter(|r| r.get("tools").is_some()).cloned().collect();
    assert_eq!(reqs.len(), 2);
    let tool = reqs[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .and_then(|m| m["content"].as_str())
        .expect("tool result sent")
        .to_string();
    assert!(tool.starts_with("伝説の少女") && tool.ends_with("伝説の少女"), "head and tail kept");
    let kept = tool.chars().filter(|c| !c.is_ascii()).count();
    assert!((7000..=8666).contains(&kept), "{kept} characters kept");
    assert!(tool.contains(&format!("[{} characters truncated]", 10_000 - kept)), "{}", tool.chars().take(60).collect::<String>());

    // The transcript shows the same, with the marker.
    h.js("document.querySelectorAll('.tool-group > .muted-line').forEach(b => { if (!b.parentElement.querySelector('.tg-panel')) b.click(); }); return true;");
    h.js("document.querySelectorAll('.step:not(.has-image):not(.thought)').forEach(s => { if (!s.querySelector('.step-body')) s.querySelector('.step-head').click(); }); return true;");
    h.wait_js(
        "cut output shown",
        "[...document.querySelectorAll('.step-body')].some(b => b.textContent.includes('characters truncated'))",
        10,
    );
    h.screenshot("cut-output");
}

/// With an automatic context size, the ring and the session details show
/// "automatic" until the server first reports a size, then the size it reported;
/// after a restart, before the model loads again, the size from last time ("~").
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn automatic_context_size_is_remembered() {
    use serde_json::json;
    let (port, _seen) = serve_chat(|req, _| {
        let text = if req.get("tools").is_none() { "Greeting" } else { "Hello there." };
        sse(&[
            json!({"choices":[{"delta":{"content":text}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
        ])
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url), ("LLAMA_CODE_PANE", "info")]));
    let Some(mut h) = Harness::start(
        "auto-ctx",
        Opts {
            mode: "bypass",
            with_model: true,
            env,
            ..Default::default()
        },
    ) else {
        return;
    };
    // Automatic context size for the test model.
    h.stop_app();
    let cfg = std::fs::read_to_string(&h.cfg_file).unwrap();
    std::fs::write(&h.cfg_file, cfg.replace("ctx_size = 16384", "ctx_size = 0")).unwrap();
    h.launch_app();

    let ring = "document.querySelector('.ctx-ring')?.getAttribute('title')";
    let size = "document.querySelector('#ctx-size')?.textContent";
    // The New page: the ring (Session details show once the session has a message).
    h.wait_js("ring", &format!("{ring} === 'Context: 0 tokens (automatic size)'"), 10);
    h.click(".ctx-ring");
    h.wait_js("context menu", "!!document.querySelector('#ctx-label')", 5);
    assert!(h.js_bool("document.querySelector('.menu, .popover, body').innerText.includes('Compacts automatically at 80% of the window')"));
    h.screenshot("ring-never-seen");
    h.key("Escape");

    // The server reports its size: shown exactly, and remembered for the model.
    h.send_prompt("Say hi.");
    h.wait_idle(30);
    h.wait_js(
        "reported size",
        &format!("{ring} === 'Context: 3540 / 52000 tokens (7%)' && {size} === '3540 of 52000 tokens'"),
        10,
    );
    let key = h.model.as_ref().unwrap().file_stem().unwrap().to_string_lossy().to_string();
    let t = Instant::now();
    loop {
        let c = h.config();
        let saved = c.get("last_auto_ctx").and_then(|m| m.get(&key)).and_then(|v| v.as_integer());
        if saved == Some(52000) && c.get("last_session").is_some() {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(8), "size not saved: {c:?}");
        sleep(Duration::from_millis(200));
    }

    // Next launch, before the model loads: the size from last time.
    h.stop_app();
    h.launch_app();
    h.wait_js(
        "remembered size",
        &format!("{ring} === 'Context: 3540 / ~52000 tokens (7%)' && {size} === '3540 of ~52000 tokens'"),
        10,
    );
    h.click(".ctx-ring");
    h.wait_js("context menu", "document.querySelector('#ctx-label')?.textContent === '3.5k of ~52.0k tokens (7%)'", 5);
    assert!(h.js_bool("document.body.innerText.includes('what llama.cpp picked last time')"));
    assert!(h.js_bool("document.body.innerText.includes('Compacts automatically at ~41.6k tokens')"));
    h.screenshot("ring-remembered");
}

/// Whether the dots of the working indicator at `sel` move: their computed
/// opacity and transform differ between two looks 300 ms apart.
fn indicator_moves(h: &Harness, sel: &str) -> bool {
    let look = format!(
        "return [...document.querySelector({sel:?})?.children ?? []].map(i => {{ const c = getComputedStyle(i); return c.opacity + ' ' + c.transform; }}).join('|');"
    );
    let a = h.js(&look);
    sleep(Duration::from_millis(300));
    let b = h.js(&look);
    a.as_str().is_some_and(|a| a.split('|').count() == 9) && a != b
}

/// The working indicator's motion follows what the agent does: dots that light
/// up at their own rates while it thinks, a light running around the edge while
/// a tool runs, and a highlight sweeping over the status text; none once it's done.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn working_indicator_follows_the_run() {
    use serde_json::json;
    let (port, _seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return sse(&[
                json!({"choices":[{"delta":{"content":"Waiting"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]);
        }
        match idx {
            0 => {
                sse_events(&[json!({"choices":[{"delta":{"reasoning_content":"The user wants me to wait a moment, so I will run sleep."}}]})])
                    + &sse_pause(5000)
                    + &sse(&[
                        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"Bash","arguments":"{\"command\":\"sleep 5\",\"description\":\"Wait five seconds\"}"}}]}}]}),
                        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
                        json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
                    ])
            }
            _ => sse(&[
                json!({"choices":[{"delta":{"content":"Waited five seconds."}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":3600,"completion_tokens":10}}),
            ]),
        }
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(h) = Harness::start(
        "indicator",
        Opts {
            mode: "bypass",
            with_model: true,
            env,
            ..Default::default()
        },
    ) else {
        return;
    };

    h.send_prompt("Wait a moment.");
    // Thinking: the twinkling grid and the sweep over "Thinking".
    let think = ".thinking.live .muted-line .clay-spinner.think";
    h.wait_js("thinking indicator", &format!("!!document.querySelector({think:?})"), 10);
    assert!(h.js_bool(&format!(
        "getComputedStyle(document.querySelector('{think} i')).animationName === 'sp-twinkle'"
    )));
    assert!(h.js_bool(
        "(() => { const s = document.querySelector('.thinking.live .muted-line .shimmer'); return s && s.textContent === 'Thinking' && getComputedStyle(s).animationName === 'shimmer'; })()"
    ));
    assert!(indicator_moves(&h, think), "thinking dots should move");
    h.screenshot("thinking");

    // A tool running: the light around the edge and the sweep over its headline.
    let work = ".tool-group .muted-line.active .clay-spinner.work";
    h.wait_js("tool indicator", &format!("!!document.querySelector({work:?})"), 10);
    assert!(h.js_bool(&format!(
        "getComputedStyle(document.querySelector('{work} i')).animationName === 'sp-trail' && getComputedStyle(document.querySelector('{work} i:nth-child(5)')).animationName === 'sp-core'"
    )));
    assert!(h.js_bool(
        "getComputedStyle(document.querySelector('.tool-group .muted-line.active .tg-text.shimmer')).animationName === 'shimmer'"
    ));
    // The thinking row has stopped: "Thought", no indicator, no sweep.
    assert!(h.js_bool("!document.querySelector('.thinking .clay-spinner') && !document.querySelector('.thinking .shimmer')"));
    assert!(indicator_moves(&h, work), "working dots should move");
    h.screenshot("working");

    h.wait_idle(20);
    h.wait_js(
        "final reply",
        "document.querySelector('.transcript')?.textContent.includes('Waited five seconds.')",
        10,
    );
    assert!(h.js_bool(
        "!document.querySelector('.transcript .clay-spinner') && !document.querySelector('.transcript .shimmer')"
    ));
    h.screenshot("done");
}

/// A long code block in a reply is highlighted as it streams in (each update only
/// highlights the lines added since the last one), and ends up exactly as the
/// same block drawn from scratch when the session is opened again.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn streamed_code_block_is_highlighted_like_a_saved_one() {
    use serde_json::json;
    // Constructs over several lines, so each update must go on from the
    // highlighter's state at the end of the last one.
    let mut code = String::from("/* Parses the input,\n   one line at a time. */\nconst GREETING: &str = \"hello\n   world\";\n");
    for i in 0..60 {
        code.push_str(&format!(
            "fn step_{i}(x: u32) -> u32 {{\n    x * {i} + 1 // step {i}\n}}\n"
        ));
    }
    let reply = format!("Here is the parser:\n\n```rust\n{code}```\n\nThat's all of it.");
    assert!(reply.is_ascii());
    // The reply in small pieces (most lines cut somewhere), held back for a while
    // in the middle of a line.
    let code_start = reply.find("```rust\n").unwrap() + "```rust\n".len();
    let pause_at = reply.find("fn step_30(x: u32").unwrap() + "fn step_30(x: ".len();
    let mut cuts: Vec<usize> = (0..reply.len()).step_by(23).chain([pause_at, reply.len()]).collect();
    cuts.sort();
    cuts.dedup();
    let mut body = String::new();
    for w in cuts.windows(2) {
        body += &sse_events(&[json!({"choices":[{"delta":{"content":&reply[w[0]..w[1]]}}]})]);
        body += &sse_pause(if w[1] == pause_at { 4000 } else { 10 });
    }
    body += &sse(&[
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":1500}}),
    ]);
    let (port, _seen) = serve_chat(move |req, _| {
        if req.get("tools").is_none() {
            return sse(&[
                json!({"choices":[{"delta":{"content":"Parser code"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]);
        }
        body.clone()
    });
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]));
    let Some(mut h) = Harness::start(
        "streamed-code",
        Opts {
            mode: "bypass",
            with_model: true,
            env,
            ..Default::default()
        },
    ) else {
        return;
    };

    h.send_prompt("Show me the parser.");
    // Held back in the middle of `fn step_30`: the block so far is highlighted,
    // its last line cut where the reply stopped.
    let live = ".md-part .code-block code";
    h.wait_js(
        "block streamed up to the pause",
        &format!("document.querySelector({live:?})?.textContent.endsWith('fn step_30(x: ')"),
        20,
    );
    let text = h.js(&format!("return document.querySelector({live:?}).textContent;"));
    assert_eq!(text.as_str(), Some(&reply[code_start..pause_at]), "the code streamed so far");
    let mid = h.js(&format!("return document.querySelector({live:?}).innerHTML;"));
    let mid: Vec<&str> = mid.as_str().unwrap().split('\n').collect();
    // Comment and string (two lines each), 30 functions, and the cut line.
    assert_eq!(mid.len(), 4 + 30 * 3 + 1);
    // Second lines of the comment and the string keep their colors (dark theme).
    assert!(mid[1].to_lowercase().contains("#7f848e"), "comment color: {}", mid[1]);
    assert!(mid[3].to_lowercase().contains("#98c379"), "string color: {}", mid[3]);
    // The window paints a moment after the page changes.
    sleep(Duration::from_millis(300));
    h.screenshot("streaming");

    h.wait_idle(30);
    let done = ".transcript .md .code-block code";
    h.wait_js(
        "finished reply",
        &format!("!document.querySelector('.md-part') && document.querySelector({done:?})?.textContent.endsWith('// step 59\\n}}')"),
        10,
    );
    let streamed = h.js(&format!("return document.querySelector({done:?}).innerHTML;"));
    let streamed = streamed.as_str().unwrap().to_string();
    let lines: Vec<&str> = streamed.split('\n').collect();
    assert_eq!(lines.len(), 4 + 60 * 3);
    assert_eq!(&lines[..mid.len() - 1], &mid[..mid.len() - 1], "whole lines don't change as more streams in");
    h.screenshot("done");

    // From scratch in a new process: the same HTML.
    let id = std::fs::read_dir(&h.sessions)
        .unwrap()
        .flatten()
        .find_map(|e| e.file_name().to_str()?.strip_suffix(".json").map(str::to_string))
        .expect("session saved");
    h.reopen_session(&id);
    h.wait_js("reopened reply", &format!("!!document.querySelector({done:?})"), 30);
    let fresh = h.js(&format!("return document.querySelector({done:?}).innerHTML;"));
    assert_eq!(fresh.as_str(), Some(streamed.as_str()), "streamed and saved blocks differ");
}

/// `Opts::env` that points the app at a `serve_chat` server.
fn chat_env(port: u16) -> &'static [(&'static str, &'static str)] {
    let url: &'static str = Box::leak(format!("http://127.0.0.1:{port}").into_boxed_str());
    Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", url)]))
}

/// A finished reply in a `serve_chat` answer.
fn sse_reply(text: &str) -> String {
    use serde_json::json;
    sse(&[
        json!({"choices":[{"delta":{"content":text}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":20}}),
    ])
}

/// A tool call in a `serve_chat` answer.
fn sse_call(id: &str, name: &str, args: &Value) -> String {
    use serde_json::json;
    sse(&[
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":args.to_string()}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":3500,"completion_tokens":40}}),
    ])
}

/// The title request's answer: "Counting" for the counting session, else the
/// title the session already has (so a test can find it by name).
fn title_for(req: &Value, rules: &[(&str, &str)]) -> String {
    let text = req["messages"].to_string();
    let title = rules
        .iter()
        .find(|(needle, _)| text.contains(needle))
        .map_or("Untitled", |(_, t)| t);
    sse_reply(title)
}

/// While a run streams, other sessions open read-only: the composer takes text
/// but doesn't send it, messages can't be rewound, and a notice links back to the
/// running session, which keeps streaming out of sight and shows its live state
/// when it's opened again. Once the run ends, the drafted message can be sent.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn sessions_open_read_only_during_a_run() {
    use serde_json::json;
    let (port, _seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return title_for(req, &[("Count slowly", "Counting"), ("Earlier question", "Earlier work")]);
        }
        match idx {
            0 => {
                sse_events(&[json!({"choices":[{"delta":{"content":"Counting: one, "}}]})])
                    + &sse_pause(8000)
                    + &sse_reply("two, three.")
            }
            _ => sse_reply("Noted for the earlier work."),
        }
    });
    let Some(mut h) = Harness::start(
        "read-only",
        Opts { mode: "bypass", with_model: true, env: chat_env(port), ..Default::default() },
    ) else {
        return;
    };
    h.open_saved_session(
        "earlier",
        "Earlier work",
        json!([{"role": "user", "content": "Earlier question"}, {"role": "assistant", "content": "Earlier answer."}]),
    );
    h.click_text(".side-item", "New");
    h.wait_js("new session", "!document.querySelector('.user-bubble')", 10);
    h.send_prompt("Count slowly.");
    h.wait_js(
        "reply streaming",
        "document.querySelector('.transcript')?.textContent.includes('Counting: one') && !!document.querySelector('.cmp-icon.stop')",
        15,
    );

    // Another session opens while the reply streams.
    h.click_text(".side-session", "Earlier work");
    h.wait_js(
        "earlier session shown",
        "document.querySelector('.transcript')?.textContent.includes('Earlier answer.')",
        10,
    );
    assert!(h.js_bool("!document.querySelector('.cmp-icon.stop') && !document.querySelector('.transcript .clay-spinner')"));
    let notice = h.js("return document.querySelector('.elsewhere')?.textContent ?? null;");
    let notice = notice.as_str().unwrap_or_default();
    assert!(notice.contains("“Count slowly.”") && notice.contains("is running"), "{notice}");
    assert!(
        h.js_bool("[...document.querySelectorAll('.side-session')].some(r => r.textContent.includes('Count slowly') && r.querySelector('.side-status .clay-spinner'))"),
        "the running session is marked in the sidebar"
    );
    assert!(h.js_bool("!document.querySelector('.transcript .msg-btn[aria-label=\"Rewind to here\"]')"), "no rewinding");
    assert!(h.js_bool("!document.querySelector('.side-item').disabled"), "New works");
    // Typing works; sending waits for the run.
    h.click(".cmp-input");
    h.type_text("Add a note to the earlier work.");
    h.key("Return");
    sleep(Duration::from_millis(400));
    assert!(h.js_bool(
        "document.getElementById('cmp-input').value === 'Add a note to the earlier work.' && document.querySelectorAll('.user-bubble').length === 1 && document.querySelector('.cmp-send').disabled"
    ));
    h.screenshot("read-only");

    // Back to the running session: its live reply and Stop are there, and the
    // draft stays with the session it was written in.
    h.click_text(".elsewhere button", "Go to it");
    h.wait_js(
        "running session again",
        "!!document.querySelector('.cmp-icon.stop') && document.querySelector('.transcript')?.textContent.includes('Counting: one') && !document.querySelector('.elsewhere')",
        10,
    );
    h.wait_js("its own empty draft", "document.getElementById('cmp-input').value === ''", 5);
    h.screenshot("live-again");

    // Away again; the run ends out of sight.
    h.click_text(".side-session", "Earlier work");
    h.wait_js("earlier session again", "document.querySelector('.transcript')?.textContent.includes('Earlier answer.')", 10);
    h.wait_js(
        "run finished out of sight",
        "!document.querySelector('.elsewhere') && !document.querySelector('.side-status')",
        20,
    );
    // The drafted message is still there and can go now.
    h.wait_js(
        "send ready",
        "document.getElementById('cmp-input').value === 'Add a note to the earlier work.' && !document.querySelector('.cmp-send').disabled",
        5,
    );
    h.click(".cmp-input");
    h.key("Return");
    h.wait_js(
        "note answered",
        "document.querySelector('.transcript')?.textContent.includes('Noted for the earlier work.')",
        15,
    );
    h.wait_idle(10);

    // The other session kept its whole reply.
    h.click_text(".side-session", "Counting");
    h.wait_js(
        "whole reply kept",
        "document.querySelector('.transcript')?.textContent.includes('Counting: one, two, three.')",
        10,
    );
    h.screenshot("done");
}

/// The model asks questions with choices (AskUserQuestion), without a permission
/// prompt: a card above the composer with a tab per question, number keys,
/// checkboxes for several answers and "Other" for the user's own text. The
/// answers go back to the model and stay in the transcript. A session waiting
/// for answers says so from other sessions, and a skipped question tells the
/// model it was dismissed.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn model_asks_questions_with_choices() {
    use serde_json::json;
    let (port, seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return title_for(req, &[("Set up the storage", "Storage setup"), ("Earlier question", "Earlier work")]);
        }
        match idx {
            0 => sse_call(
                "call_ask",
                "AskUserQuestion",
                &json!({"questions": [
                    {"question": "Which database should the app use?", "header": "Database", "options": [
                        {"label": "PostgreSQL (Recommended)", "description": "A server; best for several users"},
                        {"label": "SQLite", "description": "A single file next to the app"}
                    ]},
                    {"question": "Which features do you want?", "header": "Features", "multiSelect": true, "options": [
                        {"label": "Auth"}, {"label": "Billing"}, {"label": "Search"}
                    ]}
                ]}),
            ),
            1 => sse_reply("Using SQLite with Auth and Export."),
            2 => sse_call(
                "call_port",
                "AskUserQuestion",
                &json!({"questions": [{"question": "Which port should the server use?", "options": ["8080 (Recommended)", "3000"]}]}),
            ),
            _ => sse_reply("Going with 8080."),
        }
    });
    let Some(mut h) = Harness::start(
        "ask-question",
        // Ask mode: questions never need permission.
        Opts { with_model: true, env: chat_env(port), ..Default::default() },
    ) else {
        return;
    };
    h.open_saved_session(
        "earlier",
        "Earlier work",
        json!([{"role": "user", "content": "Earlier question"}, {"role": "assistant", "content": "Earlier answer."}]),
    );
    h.click_text(".side-item", "New");
    h.wait_js("new session", "!document.querySelector('.user-bubble')", 10);
    h.send_prompt("Set up the storage.");
    h.wait_js("question card", "!!document.querySelector('.ask-card')", 15);
    assert!(h.js_bool("!document.querySelector('.perm-card')"), "no permission prompt");
    let tabs = h.js("return [...document.querySelectorAll('.ask-tab')].map(t => t.textContent);");
    assert_eq!(tabs, json!(["Database", "Features"]));
    assert_eq!(
        h.js("return document.querySelector('.ask-q').textContent;"),
        json!("Which database should the app use?")
    );
    let labels = h.js("return [...document.querySelectorAll('.ask-option .ask-label')].map(e => e.textContent);");
    assert_eq!(labels, json!(["PostgreSQL (Recommended)", "SQLite"]));
    assert!(h.js_bool("document.querySelector('.ask-option .ask-desc').textContent === 'A server; best for several users'"));
    assert!(h.js_bool("!!document.querySelector('.ask-option.other .ask-other')"), "Other is offered");
    assert!(h.js_bool(
        "document.querySelector('.transcript .ask-row')?.textContent.includes('Asking 2 questions — waiting for your answer')"
    ));
    h.wait_js("card focused", "document.activeElement?.classList.contains('ask-card')", 5);
    h.screenshot("question");

    // From another session: the waiting session is marked, and the notice says so.
    h.click_text(".side-session", "Earlier work");
    h.wait_js("earlier session shown", "document.querySelector('.transcript')?.textContent.includes('Earlier answer.')", 10);
    assert!(h.js_bool("!document.querySelector('.ask-card')"));
    assert!(h.js_bool("document.querySelector('.elsewhere')?.textContent.includes('is waiting for your answer')"));
    assert!(h.js_bool(
        "[...document.querySelectorAll('.side-session')].some(r => r.textContent.includes('Set up the storage') && r.querySelector('.side-status .step-dot.wait'))"
    ));
    h.screenshot("waiting-elsewhere");
    h.click_text(".elsewhere button", "Go to it");
    h.wait_js("question card again", "!!document.querySelector('.ask-card')", 10);
    h.wait_js("card focused again", "document.activeElement?.classList.contains('ask-card')", 5);

    // "2" picks SQLite and moves on to the next question.
    h.key("2");
    h.wait_js(
        "second question",
        "document.querySelector('.ask-tab.active')?.textContent === 'Features' && !!document.querySelector('.ask-tab .icon')",
        5,
    );
    assert!(h.js_bool("document.querySelector('.ask-hint')?.textContent === 'Choose all that apply'"));
    h.click_text(".ask-option", "Auth");
    h.wait_js("Auth checked", "[...document.querySelectorAll('.ask-option.picked')].some(o => o.textContent.includes('Auth'))", 5);
    h.click(".ask-other");
    h.type_text("Export");
    h.wait_js(
        "submit ready",
        "(() => { const b = document.querySelector('.ask-actions .btn.primary'); return b && !b.disabled && b.textContent === 'Submit'; })()",
        5,
    );
    h.screenshot("answered");
    h.click(".ask-actions .btn.primary");
    h.wait_js(
        "reply after answers",
        "document.querySelector('.transcript')?.textContent.includes('Using SQLite with Auth and Export.')",
        15,
    );
    h.wait_idle(10);
    assert!(h.js_bool("!document.querySelector('.ask-card')"));
    assert!(h.js_bool("document.querySelector('.ask-row .muted-line')?.textContent === 'Asked 2 questions'"));
    let answers = h.js("return [...document.querySelectorAll('.ask-row .ask-pair-a')].map(e => e.textContent);");
    assert_eq!(answers, json!(["SQLite", "Auth, Export"]));
    let tool_msg = |req: &Value, id: &str| -> String {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == id)
            .map(|m| m["content"].to_string())
            .unwrap_or_default()
    };
    let reqs: Vec<Value> = seen.lock().unwrap().iter().filter(|r| r.get("tools").is_some()).cloned().collect();
    let sent = tool_msg(&reqs[1], "call_ask");
    assert!(
        sent.contains(r#"\"Which database should the app use?\"=\"SQLite\""#)
            && sent.contains(r#"\"Which features do you want?\"=\"Auth, Export\""#),
        "{sent}"
    );

    // Skipping tells the model the question was dismissed.
    h.send_prompt("Start the server.");
    h.wait_js("port question", "document.querySelector('.ask-q')?.textContent === 'Which port should the server use?'", 15);
    assert!(h.js_bool("!document.querySelector('.ask-tabs')"), "one question: no tabs");
    h.click_text(".ask-actions .btn", "Skip");
    h.wait_js("reply after skipping", "document.querySelector('.transcript')?.textContent.includes('Going with 8080.')", 15);
    h.wait_idle(10);
    assert!(h.js_bool(
        "[...document.querySelectorAll('.ask-row .muted-line')].pop()?.textContent === 'Asked a question · dismissed'"
    ));
    let reqs: Vec<Value> = seen.lock().unwrap().iter().filter(|r| r.get("tools").is_some()).cloned().collect();
    assert!(tool_msg(&reqs[3], "call_port").contains("dismissed the questions"));
    sleep(Duration::from_millis(400));
    h.screenshot("done");
}

/// Each session has a scratchpad for the model's temporary files: the system
/// prompt names it, Write there runs without a permission prompt in ask mode (a
/// path that climbs out with `..` still asks), and deleting the session deletes
/// it. At start, scratchpads whose session is gone are removed.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn scratchpad_for_temporary_files() {
    use serde_json::json;
    /// The scratchpad the system prompt names.
    fn scratch_of(req: &Value) -> Option<String> {
        let system = req["messages"][0]["content"].as_str()?;
        let line = system.lines().find_map(|l| l.strip_prefix("- Scratchpad directory: "))?;
        Some(line.trim().to_string())
    }
    let (port, seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return title_for(req, &[("parser", "Parser check"), ("Earlier question", "Earlier work")]);
        }
        let scratch = scratch_of(req).unwrap_or_default();
        match idx {
            0 => sse_call(
                "call_probe",
                "Write",
                &json!({"file_path": format!("{scratch}/probe.py"), "content": "print('parsed')\n"}),
            ),
            1 => sse_call(
                "call_escape",
                "Write",
                &json!({"file_path": format!("{scratch}/../escape.txt"), "content": "out\n"}),
            ),
            _ => sse_reply(&format!("The parser works; the check is in {scratch}/probe.py.")),
        }
    });
    let Some(mut h) = Harness::start(
        "scratchpad",
        Opts { with_model: true, env: chat_env(port), ..Default::default() },
    ) else {
        return;
    };
    // One scratchpad of a session that is gone, one of a session that is kept.
    let root = h.sessions.join("scratch");
    std::fs::create_dir_all(root.join("gone-session")).unwrap();
    std::fs::write(root.join("gone-session/old.txt"), "old").unwrap();
    std::fs::create_dir_all(root.join("earlier")).unwrap();
    std::fs::write(root.join("earlier/notes.txt"), "kept").unwrap();
    h.open_saved_session(
        "earlier",
        "Earlier work",
        json!([{"role": "user", "content": "Earlier question"}, {"role": "assistant", "content": "Earlier answer."}]),
    );
    h.wait_js("UI up after restart", "!!document.querySelector('.transcript')", 10);
    let t = Instant::now();
    while root.join("gone-session").exists() && t.elapsed() < Duration::from_secs(5) {
        sleep(Duration::from_millis(40));
    }
    assert!(!root.join("gone-session").exists(), "orphaned scratchpad removed at start");
    assert!(root.join("earlier/notes.txt").exists(), "a saved session's scratchpad stays");

    h.click_text(".side-item", "New");
    h.wait_js("new session", "!document.querySelector('.user-bubble')", 10);
    h.send_prompt("Check that the parser handles empty input.");
    // The write into the scratchpad runs without asking; the one that climbs out asks.
    h.wait_js(
        "permission card for the escaping write",
        "document.querySelector('.perm-card')?.textContent.includes('escape.txt')",
        15,
    );
    let reqs: Vec<Value> = seen.lock().unwrap().iter().filter(|r| r.get("tools").is_some()).cloned().collect();
    let scratch = PathBuf::from(scratch_of(&reqs[0]).expect("the system prompt names the scratchpad"));
    assert_eq!(scratch.parent(), Some(root.as_path()), "{}", scratch.display());
    let id = scratch.file_name().unwrap().to_string_lossy().to_string();
    let system = reqs[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("# Temporary files") && system.contains("not in the project and not in /tmp"));
    assert_eq!(
        std::fs::read_to_string(scratch.join("probe.py")).ok().as_deref(),
        Some("print('parsed')\n"),
        "written without a permission prompt"
    );
    assert!(!h.sessions.join("scratch/escape.txt").exists());
    sleep(Duration::from_millis(400));
    h.screenshot("escape-asks");
    h.click_text(".perm-actions .btn", "Deny");
    h.wait_js(
        "final reply",
        "document.querySelector('.transcript')?.textContent.includes('The parser works')",
        15,
    );
    h.wait_idle(10);
    assert!(!h.sessions.join("scratch/escape.txt").exists(), "denied write didn't happen");
    // Every request of the session sends the same system prompt (llama-server's cache).
    let reqs: Vec<Value> = seen.lock().unwrap().iter().filter(|r| r.get("tools").is_some()).cloned().collect();
    assert_eq!(reqs.len(), 3);
    assert!(reqs.iter().all(|r| r["messages"][0] == reqs[0]["messages"][0]));
    h.screenshot("done");

    // Deleting the session deletes its scratchpad, and only its own.
    let t = Instant::now();
    while !h.sessions.join(format!("{id}.json")).exists() && t.elapsed() < Duration::from_secs(5) {
        sleep(Duration::from_millis(40));
    }
    h.move_to(h.point(".side-session", Some("Parser check"), 0.5, 0.5));
    sleep(Duration::from_millis(200));
    let p = h.js(
        "const row = [...document.querySelectorAll('.side-session')].find(r => r.textContent.includes('Parser check'));
         const r = row.querySelector('.dots-btn').getBoundingClientRect();
         return [r.left + r.width / 2, r.top + r.height / 2];",
    );
    let (x, y, _, _) = h.geometry();
    h.click_at((x + p[0].as_f64().unwrap() as i32, y + p[1].as_f64().unwrap() as i32));
    h.wait_js("session menu", "!!document.querySelector('.menu.float')", 5);
    h.key("d");
    h.wait_js("delete confirmation", "!!document.querySelector('.confirm-modal')", 3);
    h.click_text(".confirm-modal .btn", "Delete");
    h.wait_js(
        "deleted",
        "![...document.querySelectorAll('.side-session-title')].some(e => e.textContent.includes('Parser check'))",
        5,
    );
    assert!(!h.sessions.join(format!("{id}.json")).exists());
    assert!(!scratch.exists(), "the session's scratchpad is deleted with it");
    assert!(root.join("earlier/notes.txt").exists(), "other sessions' scratchpads stay");
}

/// Plan mode: the model is told it's on, explores (a command asks like in ask
/// mode, an edit is refused), then
/// presents a plan (ExitPlanMode). The plan shows in the transcript and a card
/// above the composer asks whether to proceed. "Keep planning" with feedback
/// sends it back; approving a revised plan with "accept edits" switches the mode,
/// and the model carries the plan out without a permission prompt for the edit.
/// Turning plan mode on and off by hand later tells the model too.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn plan_mode_plan_is_approved_then_carried_out() {
    use serde_json::json;
    let (port, seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return title_for(req, &[("greeting file", "Greeting file")]);
        }
        match idx {
            0 => sse_call("call_b1", "Bash", &json!({"command": "ls", "description": "List the project files"})),
            1 => sse_call("call_w1", "Write", &json!({"file_path": "hello.txt", "content": "Hello!"})),
            2 => sse_call(
                "call_p1",
                "ExitPlanMode",
                &json!({"plan": "## Plan\n\n1. Create `hello.txt` with a greeting.\n2. Read it back to check it."}),
            ),
            3 => sse_call(
                "call_p2",
                "ExitPlanMode",
                &json!({"plan": "## Plan\n\n1. Create `hello.txt` with a greeting in English and Portuguese.\n2. Read it back to check it."}),
            ),
            4 => sse_call("call_w2", "Write", &json!({"file_path": "hello.txt", "content": "Hello! Olá!"})),
            5 => sse_reply("Done: hello.txt greets in both languages."),
            6 => sse_reply("Nothing else to plan."),
            _ => sse_reply("You're welcome."),
        }
    });
    let Some(h) = Harness::start(
        "plan-approval",
        Opts { mode: "plan", with_model: true, env: chat_env(port), ..Default::default() },
    ) else {
        return;
    };
    assert!(h.js_bool("document.querySelector('.meta-btn.mode-plan')?.textContent === 'Plan'"));
    std::fs::write(h.project.join("notes.md"), "notes").unwrap();
    h.send_prompt("Write a greeting file.");
    // A command asks, as in ask mode, instead of being refused.
    h.wait_js(
        "permission card for ls",
        "(() => { const c = document.querySelector('.perm-card'); return !!c && c.textContent.includes('Allow this command?') && c.textContent.includes('ls'); })()",
        15,
    );
    h.screenshot("command");
    h.click(".perm-card .btn.primary");
    h.wait_js("plan card", "!!document.querySelector('.plan-card')", 15);
    assert!(h.js_bool("!document.querySelector('.perm-card')"), "no permission prompt");
    // Told plan mode is on, right after the message.
    assert!(h.js_bool(
        "document.querySelector('.transcript .app-note')?.textContent.includes('Plan mode on: the model will propose a plan before changing anything')"
    ));
    // The plan, in the transcript, waiting.
    assert!(h.js_bool(
        "document.querySelector('.plan-row .plan-status')?.textContent === 'Waiting for your approval'"
    ));
    assert!(h.js_bool(
        "(() => { const b = document.querySelector('.plan-row .plan-body'); return !!b && b.querySelector('h2')?.textContent === 'Plan' && b.textContent.includes('Create hello.txt with a greeting.'); })()"
    ));
    let labels = h.js("return [...document.querySelectorAll('.plan-card .ask-option .ask-label')].map(e => e.textContent);");
    assert_eq!(labels, json!(["Yes, and accept edits", "Yes, and manually approve edits"]));
    assert_eq!(
        h.js("return document.querySelector('.plan-card .ask-q').textContent;"),
        json!("Would you like to proceed?")
    );
    assert!(h.js_bool("document.getElementById('plan-feedback')?.placeholder === 'No, keep planning: tell the model what to change'"));
    h.wait_js("card focused", "document.activeElement?.classList.contains('plan-card')", 5);
    h.screenshot("plan");

    // Keep planning, with feedback.
    h.click("#plan-feedback");
    h.type_text("Add Portuguese too.");
    h.wait_js("feedback picked", "!!document.querySelector('.plan-card .ask-option.other.picked')", 5);
    h.key("Return");
    h.wait_js(
        "revised plan",
        "document.querySelectorAll('.plan-row').length === 2 && !!document.querySelector('.plan-card')",
        15,
    );
    assert!(h.js_bool(
        "(() => { const r = document.querySelector('.plan-row'); return r.querySelector('.plan-status').textContent === 'Not approved · kept planning' && !r.querySelector('.plan-box.open') && r.querySelector('.ask-pair-a')?.textContent === 'Add Portuguese too.'; })()"
    ), "the first plan folds, with the feedback under it");
    assert!(h.js_bool("document.getElementById('plan-feedback')?.value === ''"), "a new plan starts without feedback");
    let tool_msg = |req: &Value, id: &str| -> String {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == id)
            .map(|m| m["content"].to_string())
            .unwrap_or_default()
    };
    let agent_reqs = || -> Vec<Value> { seen.lock().unwrap().iter().filter(|r| r.get("tools").is_some()).cloned().collect() };
    let reqs = agent_reqs();
    assert!(tool_msg(&reqs[1], "call_b1").contains("notes.md"), "the command ran once allowed");
    assert!(tool_msg(&reqs[2], "call_w1").contains("ExitPlanMode"), "the edit was refused in plan mode");
    assert!(tool_msg(&reqs[3], "call_p1").contains("Their feedback: Add Portuguese too."));
    // The folded plan opens on a click.
    h.click(".plan-row .plan-head");
    h.wait_js("first plan open", "!!document.querySelector('.plan-row .plan-box.open')", 5);
    // Clicking the card gives it the focus back, for the number keys.
    h.click(".plan-card .ask-head");
    h.wait_js("card focused again", "document.activeElement?.classList.contains('plan-card')", 5);

    // "1" approves with accept edits: the edit runs without asking.
    h.key("1");
    h.wait_js(
        "carried out",
        "document.querySelector('.transcript')?.textContent.includes('Done: hello.txt greets in both languages.')",
        15,
    );
    h.wait_idle(10);
    assert!(h.js_bool("!document.querySelector('.plan-card') && !document.querySelector('.perm-card')"));
    assert_eq!(std::fs::read_to_string(h.project.join("hello.txt")).unwrap(), "Hello! Olá!");
    assert!(h.js_bool("document.querySelector('.meta-btn.mode-accept_edits')?.textContent === 'Accept edits'"));
    assert_eq!(h.config()["permission_mode"].as_str(), Some("accept_edits"));
    assert!(h.js_bool(
        "[...document.querySelectorAll('.plan-row .plan-status')].pop()?.textContent === 'Approved · accept edits'"
    ));
    let reqs = agent_reqs();
    assert!(tool_msg(&reqs[4], "call_p2").contains("approved your plan"));
    sleep(Duration::from_millis(400));
    h.screenshot("approved");

    // Plan mode on again by hand: the model is told at the next message...
    let on = "Plan mode on: the model will propose a plan before changing anything";
    let off = "Plan mode off: the model may make changes again";
    h.click(".meta-btn.mode-accept_edits");
    h.click_text("[data-menu='mode-menu'] .menu-item", "Plan");
    h.wait_js("plan mode", "!!document.querySelector('.meta-btn.mode-plan')", 5);
    h.send_prompt("Anything else?");
    h.wait_js("reply", "document.querySelector('.transcript')?.textContent.includes('Nothing else to plan.')", 15);
    h.wait_idle(10);
    let reqs = agent_reqs();
    assert_eq!(reqs[6]["messages"].to_string().matches(on).count(), 2, "told again");
    // ...and off by hand: told once.
    h.click(".meta-btn.mode-plan");
    h.click_text("[data-menu='mode-menu'] .menu-item", "Ask");
    h.wait_js("ask mode", "!!document.querySelector('.meta-btn.mode-ask')", 5);
    h.send_prompt("Thanks.");
    h.wait_js("last reply", "document.querySelector('.transcript')?.textContent.includes(\"You're welcome.\")", 15);
    h.wait_idle(10);
    let reqs = agent_reqs();
    assert_eq!(reqs[7]["messages"].to_string().matches(off).count(), 1);
    assert!(h.js_bool(&format!(
        "[...document.querySelectorAll('.transcript .app-note')].pop()?.textContent.includes('{off}')"
    )));
    assert_eq!(h.config()["mode_before_plan"].as_str(), Some("accept_edits"));
    sleep(Duration::from_millis(300));
    h.screenshot("done");
}

/// While llama.cpp builds, the banner shows the building indicator (dots laid
/// like bricks) and a sweep over "Building llama.cpp"; the build here is a fake
/// `git clone` that prints a few lines and fails, in a temporary data dir.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn build_banner_shows_build_indicator() {
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let real_git = String::from_utf8(Command::new("sh").args(["-c", "command -v git"]).output().unwrap().stdout).unwrap();
    // Only a clone is faked; nothing may fetch into or check out a real checkout.
    std::fs::write(
        bin.join("git"),
        format!(
            "#!/bin/sh\ncase \"$1\" in\n  clone)\n    echo \"Cloning into '$7'...\" >&2\n    for i in 41 58 77 102 131 160 188 215; do echo \"[$i/314] Building CXX object ggml/src/ggml-cuda/ggml-cuda.cu.o\"; sleep 0.8; done\n    echo 'fatal: fake clone for the test' >&2; exit 1 ;;\n  fetch|checkout|pull|reset) echo 'refused in the test' >&2; exit 1 ;;\n  *) exec {} \"$@\" ;;\nesac\n",
            real_git.trim()
        ),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(bin.join("git"), std::fs::Permissions::from_mode(0o755)).unwrap();
    let path: &'static str = Box::leak(format!("{}:{}", bin.display(), std::env::var("PATH").unwrap()).into_boxed_str());
    let data: &'static str = Box::leak(dir.path().join("data").display().to_string().into_boxed_str());
    let env: &'static [(&'static str, &'static str)] =
        Box::leak(Box::new([("PATH", path), ("LLAMA_CODE_DATA_DIR", data)]));
    let Some(h) = Harness::start("build-indicator", Opts { env, ..Default::default() }) else {
        return;
    };

    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "llama.cpp");
    // Nothing installed: official builds, until building from source is chosen.
    h.wait_js("official builds", "document.querySelector('#llama-from .on')?.textContent === 'Official build'", 5);
    h.click_text("#llama-from button", "Build from source");
    // The temporary data dir is in use: nothing is built there.
    h.wait_js(
        "llama.cpp section",
        "document.querySelector('.settings-content').textContent.includes('Commit not built')",
        5,
    );
    h.click_text(".settings-content .btn", "Build latest");
    h.wait_js("building", "!!document.querySelector('.strip .clay-spinner.build')", 10);
    h.click(".settings-modal .tb-btn[title='Close']");
    h.wait_js("dialog closed", "!document.querySelector('.settings-modal')", 5);
    h.wait_js(
        "build output",
        "document.querySelector('.strip .strip-text')?.textContent.includes('/314] Building CXX')",
        10,
    );
    let build = ".strip .clay-spinner.build";
    assert!(h.js_bool(&format!(
        "getComputedStyle(document.querySelector('{build} i')).animationName === 'sp-brick'"
    )));
    assert!(h.js_bool(
        "(() => { const s = document.querySelector('.strip .shimmer'); return s && s.textContent === 'Building llama.cpp' && getComputedStyle(s).animationName === 'shimmer'; })()"
    ));
    assert!(indicator_moves(&h, build), "building dots should move");
    h.screenshot("building");

    // The fake clone fails: the banner says so, without the indicator.
    h.wait_js("build failed", "!!document.querySelector('.strip.error')", 20);
    assert!(h.js_bool("!document.querySelector('.strip .clay-spinner')"));
    assert!(!dir.path().join("data/builds").exists());
}

/// llama.cpp's official builds: a new install offers the build for this graphics
/// card (a stand-in release list with small archives; `LLAMA_CODE_GPU` a driver
/// for CUDA 13.0, so the CUDA 12.8 build rather than 13.5), the banner shows the
/// download and goes away, the footer and Settings → llama.cpp name it; an update
/// comes from the update check and keeps the CUDA runtime (its archive isn't
/// served the second time), with the previous build kept as a fallback.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn llama_cpp_official_build_from_banner() {
    use serde_json::json;
    use sha2::Digest;
    let dir = tempfile::tempdir().unwrap();
    let files = std::sync::Arc::new(Mutex::new(std::collections::HashMap::<String, Vec<u8>>::new()));
    let port = serve_files(files.clone());
    // An archive as the release has it: one top folder with the files in it.
    let pack = |name: &str, top: &str, contents: &[(&str, String)]| -> Vec<u8> {
        let root = dir.path().join("pack").join(name);
        std::fs::create_dir_all(root.join(top)).unwrap();
        for (f, body) in contents {
            let p = root.join(top).join(f);
            std::fs::write(&p, body).unwrap();
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let out = dir.path().join(name);
        assert!(Command::new("tar").arg("-czf").arg(&out).arg("-C").arg(&root).arg(top).status().unwrap().success());
        std::fs::read(&out).unwrap()
    };
    let sha = |tag: &str| if tag == "b99998" { "1".repeat(40) } else { "2".repeat(40) };
    // A release: CUDA 12.8 and 13.5 builds with their runtimes and the CPU build
    // in the list; only the 12.8 ones are served (and the runtime only if asked).
    let release = |tag: &str, serve_runtime: bool| -> Value {
        let mut map = files.lock().unwrap();
        let mut assets = Vec::new();
        let mut add = |name: String, bytes: Vec<u8>, serve: bool| {
            let digest: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
            assets.push(json!({"name": name, "browser_download_url": format!("http://127.0.0.1:{port}/dl/{name}"), "size": bytes.len(), "digest": format!("sha256:{digest}")}));
            if serve {
                map.insert(format!("/dl/{name}"), bytes);
            }
        };
        // `--version` takes a moment, so the banner can be seen while it runs.
        let server = fake_llama_server(&tag[1..], Some("CUDA0: Fake GPU (16000 MiB, 15000 MiB free)"));
        let main = format!("llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz");
        add(main.clone(), pack(&main, &format!("llama-{tag}"), &[("llama-server", server), ("libggml-cuda.so", "cuda".into())]), true);
        let rt = format!("cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz");
        let rt_top = rt.trim_end_matches(".tar.gz").to_string();
        add(rt.clone(), pack(&rt, &rt_top, &[("libcudart.so.12", "runtime".into()), ("libcublas.so.12", "blas".into())]), serve_runtime);
        for other in [format!("llama-{tag}-bin-ubuntu-cuda-13.5-x64.tar.gz"), format!("cudart-llama-{tag}-bin-ubuntu-cuda-13.5-x64.tar.gz"), format!("llama-{tag}-bin-ubuntu-x64.tar.gz")] {
            add(other, b"not served".to_vec(), false);
        }
        json!({"tag_name": tag, "target_commitish": sha(tag), "draft": false, "prerelease": true, "assets": assets})
    };
    let first = release("b99998", true);
    files.lock().unwrap().insert("/releases".into(), serde_json::to_vec(&json!([first])).unwrap());
    let data = dir.path().join("data");
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_DATA_DIR", leak(data.display().to_string())),
        ("LLAMA_CODE_LLAMA_RELEASES_URL", leak(format!("http://127.0.0.1:{port}/releases"))),
        ("LLAMA_CODE_GPU", "nvidia:13.0:8.9"),
    ]));
    let Some(h) = Harness::start("official-build", Opts { env, check_updates: true, ..Default::default() }) else {
        return;
    };

    // The check at launch says what the download is.
    h.wait_js(
        "offer",
        "document.querySelector('.strip')?.textContent.includes(\"isn't installed yet\") && document.querySelector('.strip').textContent.includes('CUDA 12.8')",
        15,
    );
    assert!(h.js_bool("document.querySelector('.side-footer-sub')?.textContent.includes('not installed')"));
    h.screenshot("offer");
    h.click_text(".strip .btn", "Download");
    h.wait_js(
        "downloading",
        "document.querySelector('.strip .shimmer')?.textContent === 'Downloading llama.cpp' && !!document.querySelector('.strip .clay-spinner.build')",
        10,
    );
    h.screenshot("downloading");
    h.wait_js("installed", "!document.querySelector('.strip')", 30);
    let first_dir = data.join("builds").join(sha("b99998"));
    assert!(first_dir.join("llama-server").is_file());
    assert_eq!(std::fs::read_to_string(first_dir.join("libcudart.so.12")).unwrap(), "runtime");
    let info = std::fs::read_to_string(first_dir.join("BUILD_INFO")).unwrap();
    assert!(info.contains("source=release") && info.contains("tag=b99998") && info.contains("backend=CUDA 12.8"), "{info}");
    assert_eq!(std::fs::read_link(data.join("builds/current")).unwrap(), PathBuf::from(sha("b99998")));
    assert!(!data.join("builds/.download-b99998").exists(), "the download folder is cleaned up");
    h.wait_js("footer", "document.querySelector('.side-footer-sub')?.textContent.includes('b99998')", 5);

    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "llama.cpp");
    h.wait_js("official", "document.querySelector('#llama-from .on')?.textContent === 'Official build'", 5);
    h.wait_js(
        "installed build",
        "document.querySelector('.settings-content').textContent.includes('b99998 · CUDA 12.8 · official build')",
        5,
    );
    h.screenshot("settings");

    // A newer release; its CUDA runtime archive isn't served: the update must
    // keep the installed one.
    let second = release("b99999", false);
    files.lock().unwrap().insert("/releases".into(), serde_json::to_vec(&json!([second, first])).unwrap());
    h.click_text(".settings-content .btn", "Check for updates");
    h.wait_js(
        "latest release",
        "[...document.querySelectorAll('.set-row')].find(r => r.textContent.includes('Latest release'))?.textContent.includes('b99999 · CUDA 12.8, 1 MB')",
        10,
    );
    h.click(".settings-modal .tb-btn[title='Close']");
    h.wait_js("update offered", "document.querySelector('.strip')?.textContent.includes('update available')", 5);
    assert!(h.js_bool("document.querySelector('.strip').textContent.includes('b99998 → b99999')"));
    h.screenshot("update");
    h.click_text(".strip .btn", "Download update");
    h.wait_js("updated", "!document.querySelector('.strip')", 30);
    let second_dir = data.join("builds").join(sha("b99999"));
    assert_eq!(std::fs::read_to_string(second_dir.join("libcublas.so.12")).unwrap(), "blas");
    assert!(first_dir.join("llama-server").is_file(), "previous build kept as fallback");
    h.wait_js("footer", "document.querySelector('.side-footer-sub')?.textContent.includes('b99999')", 5);
}

/// A stand-in `llama-server`: `--version` (after 2 s, so the banner can be seen
/// meanwhile), and `--list-devices` with `device` (none: a build that sees no GPU).
fn fake_llama_server(build: &str, device: Option<&str>) -> String {
    let devices = device.map(|d| format!("echo '  {d}'\n")).unwrap_or_default();
    format!(
        "#!/bin/sh\nif [ \"$1\" = --list-devices ]; then\n  echo 'Available devices:'\n  {devices}  exit 0\nfi\nsleep 2\necho 'version: 1.1.0-dev (build {build}, commit 1111111)'\n"
    )
}

/// An AMD card with ROCm (`LLAMA_CODE_GPU=amd:gfx1100:rocm`): the official ROCm
/// build is tried first, sees no device, and the Vulkan build is installed instead
/// (the log says why); Settings → System names the card, ROCm and the memory the
/// Vulkan build reports; image generation says it needs an NVIDIA card.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn official_rocm_build_falls_back_to_vulkan() {
    use serde_json::json;
    use sha2::Digest;
    let dir = tempfile::tempdir().unwrap();
    let files = std::sync::Arc::new(Mutex::new(std::collections::HashMap::<String, Vec<u8>>::new()));
    let port = serve_files(files.clone());
    let pack = |name: &str, contents: &[(&str, String)]| -> Vec<u8> {
        let root = dir.path().join("pack").join(name);
        let top = root.join("llama-b99990");
        std::fs::create_dir_all(&top).unwrap();
        for (f, body) in contents {
            std::fs::write(top.join(f), body).unwrap();
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(top.join(f), std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let out = dir.path().join(name);
        assert!(Command::new("tar").arg("-czf").arg(&out).arg("-C").arg(&root).arg("llama-b99990").status().unwrap().success());
        std::fs::read(&out).unwrap()
    };
    let mut assets = Vec::new();
    for (name, contents) in [
        ("llama-b99990-bin-ubuntu-rocm-10.0-x64.tar.gz", vec![("llama-server", fake_llama_server("99990", None)), ("libggml-hip.so", "hip".to_string())]),
        ("llama-b99990-bin-ubuntu-vulkan-x64.tar.gz", vec![("llama-server", fake_llama_server("99990", Some("Vulkan0: Fake Radeon RX 7900 XTX (RADV NAVI31) (16384 MiB, 15000 MiB free)")))]),
        ("llama-b99990-bin-ubuntu-x64.tar.gz", vec![("llama-server", fake_llama_server("99990", None))]),
    ] {
        let bytes = pack(name, &contents);
        let digest: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        assets.push(json!({"name": name, "browser_download_url": format!("http://127.0.0.1:{port}/dl/{name}"), "size": bytes.len(), "digest": format!("sha256:{digest}")}));
        files.lock().unwrap().insert(format!("/dl/{name}"), bytes);
    }
    let release = json!([{"tag_name": "b99990", "target_commitish": "3".repeat(40), "assets": assets}]);
    files.lock().unwrap().insert("/releases".into(), serde_json::to_vec(&release).unwrap());
    let data = dir.path().join("data");
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_DATA_DIR", leak(data.display().to_string())),
        ("LLAMA_CODE_LLAMA_RELEASES_URL", leak(format!("http://127.0.0.1:{port}/releases"))),
        ("LLAMA_CODE_GPU", "amd:gfx1100:rocm"),
    ]));
    let Some(h) = Harness::start("rocm-fallback", Opts { env, ..Default::default() }) else {
        return;
    };
    h.wait_js("offer", "document.querySelector('.strip')?.textContent.includes(\"isn't installed yet\")", 10);
    h.click_text(".strip .btn", "Download");
    h.wait_js("installed", "!document.querySelector('.strip')", 40);
    let info = std::fs::read_to_string(data.join("builds").join("3".repeat(40)).join("BUILD_INFO")).unwrap();
    assert!(info.contains("backend=Vulkan"), "{info}");

    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "llama.cpp");
    h.wait_js("vulkan build", "document.querySelector('.settings-content').textContent.includes('b99990 · Vulkan · official build')", 5);
    h.click_text(".set-row .btn", "Show");
    h.wait_js(
        "fallback logged",
        "document.querySelector('.settings-content .log')?.textContent.includes('the ROCm 10.0 build sees no graphics card; trying the Vulkan build instead')",
        5,
    );
    assert!(h.js_bool("document.querySelector('.settings-content .log').textContent.includes('Sees Vulkan: Fake Radeon RX 7900 XTX (RADV NAVI31) (16384 MiB)')"));
    h.screenshot("llama");

    h.click_text(".settings-nav-item", "System");
    h.wait_js(
        "system",
        "document.querySelector('.settings-content').textContent.includes('AMD graphics (gfx1100; ROCm, Vulkan); 16.0 GiB of graphics memory, 14.6 GiB free')",
        15,
    );
    assert!(h.js_bool(
        "[...document.querySelectorAll('.set-row')].find(r => r.querySelector('.set-title')?.textContent === 'ROCm')?.querySelector('.badge')?.textContent === 'Found'"
    ));
    h.screenshot("system");

    h.click_text(".settings-nav-item", "Images");
    h.wait_js("images need nvidia", "document.querySelector('.settings-content').textContent.includes('It needs an NVIDIA graphics card')", 10);
    assert!(h.js_bool("document.getElementById('images-toggle').disabled"));
    h.screenshot("images");
}

/// Building llama.cpp from source without CMake or a compiler: the build stops
/// before cloning and says what to install; Settings → System marks them missing
/// with the command for this distribution, and not needed once official builds
/// are chosen.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn source_build_names_missing_tools() {
    let dir = tempfile::tempdir().unwrap();
    // A PATH with a few tools, and no CMake or compiler.
    let bin = dir.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    for tool in ["bash", "sh", "git", "tar", "env", "cat", "ls"] {
        let real = String::from_utf8(Command::new("sh").args(["-c", &format!("command -v {tool}")]).output().unwrap().stdout).unwrap();
        if !real.trim().is_empty() {
            std::os::unix::fs::symlink(real.trim(), bin.join(tool)).unwrap();
        }
    }
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("PATH", leak(bin.display().to_string())),
        ("LLAMA_CODE_DATA_DIR", leak(dir.path().join("data").display().to_string())),
        ("LLAMA_CODE_GPU", "none"),
        // Nothing listens there: the download is refused.
        ("LLAMA_CODE_LLAMA_RELEASES_URL", "http://127.0.0.1:9/releases"),
    ]));
    let Some(h) = Harness::start("missing-tools", Opts { env, top: "llama_cpp_from = \"source\"", ..Default::default() }) else {
        return;
    };
    h.wait_js("build offer", "document.querySelector('.strip')?.textContent.includes(\"isn't built yet\")", 10);
    h.click_text(".strip .btn", "Build now");
    h.wait_js("refused", "!!document.querySelector('.strip.error')", 10);
    let text = h.js("return document.querySelector('.strip.error').textContent");
    let text = text.as_str().unwrap_or_default();
    assert!(text.contains("Build failed: building llama.cpp needs CMake and a C/C++ compiler"), "{text}");
    assert!(h.js_bool("[...document.querySelectorAll('.strip.error .btn')].some(b => b.textContent === 'Use official build')"));
    if std::fs::read_to_string("/etc/os-release").unwrap_or_default().contains("ID=debian") {
        assert!(text.contains("sudo apt install cmake build-essential"), "{text}");
    }
    assert!(!dir.path().join("data/llama.cpp").exists(), "nothing cloned");
    h.screenshot("refused");

    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "System");
    h.wait_js("missing", "document.querySelector('#system-missing .set-cmd')?.textContent.includes('cmake')", 15);
    let badge = |name: &str| format!(
        "[...document.querySelectorAll('.set-row')].find(r => r.querySelector('.set-title')?.textContent === {name:?})?.querySelector('.badge')?.textContent"
    );
    assert!(h.js_bool(&format!("{} === 'Missing'", badge("CMake"))));
    assert!(h.js_bool(&format!("{} === 'Found'", badge("Bash"))));
    assert!(h.js_bool(&format!("{} === 'Not installed'", badge("pdftotext"))));
    h.screenshot("system");

    h.click_text(".settings-nav-item", "llama.cpp");
    h.click_text("#llama-from button", "Official build");
    h.wait_js("official", "document.querySelector('#llama-from .on')?.textContent === 'Official build'", 5);
    h.click_text(".settings-nav-item", "System");
    h.wait_js("not needed", &format!("{} === 'Not installed'", badge("CMake")), 15);
    assert!(h.js_bool("!document.querySelector('#system-missing')"));
    assert!(h.js_bool("[...document.querySelectorAll('.set-heading')].some(e => e.textContent.includes('(not in use)'))"));
    h.click(".settings-modal .tb-btn[title='Close']");
    h.wait_js("download offered", "document.querySelector('.strip')?.textContent.includes(\"isn't installed yet\")", 5);

    // Back to building from source: the error's own button switches.
    h.click_text(".side-item", "Settings");
    h.click_text(".settings-nav-item", "llama.cpp");
    h.click_text("#llama-from button", "Build from source");
    h.wait_js("source", "document.querySelector('#llama-from .on')?.textContent === 'Build from source'", 5);
    h.click(".settings-modal .tb-btn[title='Close']");
    h.click_text(".strip .btn", "Build now");
    h.wait_js("refused again", "!!document.querySelector('.strip.error')", 10);
    // The release list can't be reached here: the download fails, but was tried.
    h.click_text(".strip.error .btn", "Use official build");
    h.wait_js(
        "switched",
        "document.querySelector('.strip')?.textContent.includes('Download failed') || document.querySelector('.strip .shimmer')?.textContent === 'Downloading llama.cpp'",
        20,
    );
    assert_eq!(h.config().get("llama_cpp_from").and_then(|v| v.as_str()), Some("release"));
}

// ---- Image generation (GenerateImage, Settings → Images)

/// What the fake ComfyUI has been asked to do.
#[derive(Default)]
struct ComfyCalls {
    /// Graphs posted to /prompt, not yet run on the websocket.
    queued: std::collections::VecDeque<Value>,
    /// Every graph posted to /prompt.
    prompts: Vec<Value>,
    interrupted: bool,
}

/// A stand-in for ComfyUI's API: runs each posted prompt by reporting stages and
/// `steps` sampling steps (`step_ms` apart) on the websocket, then serves `png`
/// as its image. Stops at POST /interrupt.
fn fake_comfy(steps: u32, step_ms: u64, png: Vec<u8>) -> (u16, std::sync::Arc<(Mutex<ComfyCalls>, std::sync::Condvar)>) {
    use serde_json::json;
    use std::sync::{Arc, Condvar};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = Arc::new((Mutex::new(ComfyCalls::default()), Condvar::new()));
    let st = state.clone();
    let png = Arc::new(png);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let st = st.clone();
            let png = png.clone();
            std::thread::spawn(move || {
                let mut peek = [0u8; 64];
                let n = stream.peek(&mut peek).unwrap_or(0);
                if String::from_utf8_lossy(&peek[..n]).starts_with("GET /ws") {
                    let Ok(mut ws) = tokio_tungstenite::tungstenite::accept(stream) else { return };
                    let mut send = |v: Value| ws.send(tokio_tungstenite::tungstenite::Message::text(v.to_string())).is_ok();
                    let (lock, cv) = &*st;
                    let graph = {
                        let mut g = lock.lock().unwrap();
                        loop {
                            if let Some(p) = g.queued.pop_front() {
                                break p;
                            }
                            g = cv.wait(g).unwrap();
                        }
                    };
                    let _ = graph;
                    let pid = "p1";
                    send(json!({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 1}}}}));
                    for node in ["2", "4", "1"] {
                        send(json!({"type": "executing", "data": {"node": node, "prompt_id": pid}}));
                        sleep(Duration::from_millis(100));
                    }
                    for i in 1..=steps {
                        if lock.lock().unwrap().interrupted {
                            send(json!({"type": "execution_interrupted", "data": {"prompt_id": pid}}));
                            return;
                        }
                        send(json!({"type": "progress", "data": {"value": i, "max": steps, "prompt_id": pid, "node": "7"}}));
                        sleep(Duration::from_millis(step_ms));
                    }
                    for node in ["8", "9"] {
                        send(json!({"type": "executing", "data": {"node": node, "prompt_id": pid}}));
                    }
                    send(json!({"type": "executing", "data": {"node": null, "prompt_id": pid}}));
                    send(json!({"type": "execution_success", "data": {"prompt_id": pid}}));
                    sleep(Duration::from_millis(500));
                    return;
                }
                let mut stream = stream;
                let mut buf = Vec::new();
                let mut chunk = [0u8; 65536];
                let head_end = loop {
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => return,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                };
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let len: usize = head
                    .to_lowercase()
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:").and_then(|v| v.trim().parse().ok()))
                    .unwrap_or(0);
                while buf.len() < head_end + len {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                let body: Value = serde_json::from_slice(&buf[head_end..]).unwrap_or(Value::Null);
                let mut words = head.split_whitespace();
                let (method, path) = (words.next().unwrap_or(""), words.next().unwrap_or("/"));
                let (lock, cv) = &*st;
                let (ctype, out): (&str, Vec<u8>) = match (method, path.split('?').next().unwrap_or("")) {
                    ("POST", "/prompt") => {
                        let mut g = lock.lock().unwrap();
                        g.prompts.push(body["prompt"].clone());
                        g.queued.push_back(body["prompt"].clone());
                        cv.notify_all();
                        ("application/json", br#"{"prompt_id":"p1","number":0,"node_errors":{}}"#.to_vec())
                    }
                    ("POST", "/interrupt") => {
                        lock.lock().unwrap().interrupted = true;
                        ("application/json", b"{}".to_vec())
                    }
                    ("GET", "/history/p1") => (
                        "application/json",
                        json!({"p1": {"outputs": {"9": {"images": [
                            {"filename": "llama_code_00001_.png", "subfolder": "llama_code", "type": "output"}]}}}})
                        .to_string()
                        .into_bytes(),
                    ),
                    ("GET", "/view") => ("image/png", png.to_vec()),
                    _ => ("application/json", b"{}".to_vec()),
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    out.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&out);
            });
        }
    });
    (port, state)
}

/// Environment for a test with a fake model at `chat` and a fake ComfyUI at `comfy`.
fn image_env(chat: u16, comfy: u16) -> &'static [(&'static str, &'static str)] {
    let chat: &'static str = Box::leak(format!("http://127.0.0.1:{chat}").into_boxed_str());
    let comfy: &'static str = Box::leak(format!("http://127.0.0.1:{comfy}").into_boxed_str());
    Box::leak(Box::new([("LLAMA_CODE_SERVER_URL", chat), ("LLAMA_CODE_COMFY_URL", comfy)]))
}

/// The model asks for an image: the card shows the prompt, size and file; the step
/// shows ComfyUI's progress; the PNG is saved where asked, shown in the
/// transcript and attached for the model, which can see images.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_tool() {
    use serde_json::json;
    let png = png_sized(768, 512, "firebrick");
    let (comfy, calls) = fake_comfy(25, 200, png.clone());
    let (chat, seen) = serve_chat_vision(|req, idx| {
        if req.get("tools").is_none() {
            return sse_reply("Apple");
        }
        match idx {
            0 => sse_call(
                "img_1",
                "GenerateImage",
                &json!({"prompt": "A red apple on a wooden table, soft window light", "file_path": "art/apple.png", "width": 768, "height": 512}),
            ),
            _ => sse_reply("Here it is: ![apple](art/apple.png)"),
        }
    });
    let Some(h) = Harness::start(
        "genimage",
        Opts { with_model: true, env: image_env(chat, comfy), config: "[images]\nenabled = true\n", ..Default::default() },
    ) else {
        return;
    };
    h.send_prompt("Draw an apple for the site");
    h.wait_js("card", "document.querySelector('.perm-card .perm-q')?.textContent === 'Generate this image?'", 15);
    assert!(h.js_bool("document.querySelector('.tool-group .tg-text').textContent === 'Generate an image — waiting for permission'"));
    let card = h.js("return document.querySelector('.perm-card').textContent;").as_str().unwrap().to_string();
    assert!(card.contains("A red apple on a wooden table, soft window light"), "{card}");
    assert!(card.contains("768×512 · saves art/apple.png"), "{card}");
    assert!(card.contains("Always allow image generation"), "{card}");
    h.screenshot("card");
    h.click(".perm-card .btn.primary");
    h.wait_js(
        "progress",
        "/Generating an image — Step \\d+\\/25/.test(document.querySelector('.tool-group .tg-text')?.textContent || '')",
        15,
    );
    h.screenshot("progress");
    h.wait_idle(30);
    assert_eq!(std::fs::read(h.project.join("art/apple.png")).unwrap(), png, "the PNG ComfyUI made");
    h.wait_js("summary", "document.querySelector('.tool-group .tg-text')?.textContent === 'Generated an image'", 5);
    assert!(h.js_bool("!!document.querySelector('.tool-group .tg-thumb')"), "thumbnail on the summary line");
    // What ComfyUI was asked for: MOSS-Image's graph at the given size, with
    // OpenMOSS's own settings (the default preset).
    let graph = calls.0.lock().unwrap().prompts[0].clone();
    assert_eq!(graph["6"]["inputs"]["width"], 768);
    assert_eq!(graph["6"]["inputs"]["height"], 512);
    assert_eq!(graph["4"]["inputs"]["text"], "A red apple on a wooden table, soft window light");
    assert_eq!(graph["7"]["inputs"]["steps"], 50);
    assert_eq!(graph["7"]["inputs"]["cfg"], 3.0);
    assert_eq!(graph["7"]["inputs"]["sampler_name"], "euler");
    assert_eq!(graph["10"]["inputs"]["single_layers"], "22");
    assert_eq!(graph["11"]["inputs"]["shift"], 5.0);
    assert_eq!(graph["5"]["inputs"]["text"], "", "no negative prompt");
    assert_eq!(graph["1"]["inputs"]["unet_name"], "moss_image_sft_int8_convrot.safetensors");
    // The model got the image with the result.
    let reqs = seen.lock().unwrap().clone();
    let agent: Vec<&Value> = reqs.iter().filter(|r| r.get("tools").is_some()).collect();
    assert!(agent[0]["tools"].to_string().contains("GenerateImage"), "offered while Settings → Images is on");
    let tool_msg = agent[1]["messages"].as_array().unwrap().iter().find(|m| m["role"] == "tool").unwrap().clone();
    let content = tool_msg["content"].to_string();
    assert!(content.contains("image_url") && content.contains("data:image/png;base64,"), "{}", &content[..content.len().min(300)]);
    assert!(content.contains("saved it to art/apple.png"), "{}", &content[..content.len().min(600)]);
    h.click(".tool-group .muted-line");
    h.wait_js("expanded", "document.querySelector('.step.has-image .step-title')?.textContent === 'Generated apple.png'", 5);
    h.screenshot("done");
}

/// Stop while ComfyUI draws: it is told to interrupt, and the step shows as stopped.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_interrupt() {
    use serde_json::json;
    let (comfy, calls) = fake_comfy(200, 150, png_sized(64, 64, "navy"));
    let (chat, _seen) = serve_chat_vision(|req, idx| {
        if req.get("tools").is_none() {
            return sse_reply("Night");
        }
        match idx {
            0 => sse_call("img_1", "GenerateImage", &json!({"prompt": "A night sky full of stars"})),
            _ => sse_reply("Stopped."),
        }
    });
    let Some(h) = Harness::start(
        "genimagestop",
        Opts {
            mode: "bypass",
            with_model: true,
            env: image_env(chat, comfy),
            config: "[images]\nenabled = true\n",
            ..Default::default()
        },
    ) else {
        return;
    };
    h.send_prompt("Make a night sky picture");
    h.wait_js(
        "drawing",
        "/Step \\d+\\/200/.test(document.querySelector('.tool-group .tg-text')?.textContent || '')",
        15,
    );
    h.click(".cmp-icon.stop");
    h.wait_idle(15);
    let t = Instant::now();
    while !calls.0.lock().unwrap().interrupted {
        assert!(t.elapsed() < Duration::from_secs(5), "ComfyUI wasn't told to stop");
        sleep(Duration::from_millis(50));
    }
    h.wait_js("summary", "document.querySelector('.tool-group .tg-text')?.textContent === 'Tried to generate an image'", 5);
    h.click(".tool-group .muted-line");
    h.wait_js("stopped step", "!!document.querySelector('.tg-panel .step-dot.off')", 5);
    assert!(h.js_bool("document.querySelector('.tg-panel').textContent.includes('Stopped generating an image')"));
    h.screenshot("stopped");
}

/// GenerateImage is offered only while Settings → Images is on; turning it on (with
/// a ComfyUI already there) needs no setup. For a model without vision the image
/// isn't sent, but the transcript shows it from its file in the scratchpad.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_only_when_enabled() {
    use serde_json::json;
    let (comfy, _calls) = fake_comfy(5, 50, png_sized(320, 200, "seagreen"));
    let (chat, seen) = serve_chat(|req, idx| {
        if req.get("tools").is_none() {
            return sse_reply("Pictures");
        }
        match idx {
            0 => sse_reply("No image tool here."),
            1 => sse_call("img_1", "GenerateImage", &json!({"prompt": "A green field under a clear sky"})),
            _ => sse_reply("Made it."),
        }
    });
    let Some(h) = Harness::start(
        "genimageoff",
        Opts { mode: "bypass", with_model: true, env: image_env(chat, comfy), ..Default::default() },
    ) else {
        return;
    };
    h.send_prompt("Can you draw?");
    h.wait_idle(20);
    let tools_of = |i: usize| {
        let reqs = seen.lock().unwrap().clone();
        let agent: Vec<Value> = reqs.into_iter().filter(|r| r.get("tools").is_some()).collect();
        agent[i]["tools"].to_string()
    };
    assert!(!tools_of(0).contains("GenerateImage"), "not offered while off");
    let system_of = |i: usize| {
        let reqs = seen.lock().unwrap().clone();
        let agent: Vec<Value> = reqs.into_iter().filter(|r| r.get("tools").is_some()).collect();
        agent[i]["messages"][0]["content"].as_str().unwrap_or("").to_string()
    };
    assert!(!system_of(0).contains("# Making images"), "no image section while off");
    // Turn it on in Settings → Images.
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Images");
    h.wait_js("images section", "!!document.getElementById('images-toggle')", 5);
    h.screenshot("settings-off");
    h.click("#images-toggle");
    h.wait_js("on", "document.getElementById('images-toggle').classList.contains('on')", 5);
    let saved = std::fs::read_to_string(&h.cfg_file).unwrap();
    assert!(saved.contains("[images]") && saved.contains("enabled = true"), "{saved}");
    assert!(h.js_bool("!document.querySelector('.comfy-progress')"), "no setup with a ComfyUI already running");
    h.key("Escape");
    h.wait_js("closed", "!document.querySelector('.settings-modal')", 5);
    h.send_prompt("Draw a field");
    h.wait_idle(30);
    assert!(tools_of(1).contains("GenerateImage"), "offered once on");
    let system = system_of(1);
    assert!(system.contains("# Making images") && system.contains("about 2 megapixels"), "{system}");
    // No size given: about 2 megapixels.
    let graph = _calls.0.lock().unwrap().prompts[0].clone();
    assert_eq!((graph["6"]["inputs"]["width"].as_u64(), graph["6"]["inputs"]["height"].as_u64()), (Some(1456), Some(1456)));
    // No vision: nothing attached, but the file is in the scratchpad and shown.
    let reqs = seen.lock().unwrap().clone();
    let last = reqs.iter().rfind(|r| r.get("tools").is_some()).unwrap().clone();
    let tool_msg = last["messages"].as_array().unwrap().iter().rev().find(|m| m["role"] == "tool").unwrap().clone();
    assert!(!tool_msg["content"].to_string().contains("image_url"), "not sent to a model without vision");
    let content = tool_msg["content"].as_str().unwrap().to_string();
    let path = content.split("saved it to ").nth(1).unwrap().split(". ").next().unwrap().to_string();
    assert!(path.ends_with("images/a-green-field-under-a-clear.png"), "{content}");
    assert!(Path::new(&path).is_file(), "{path}");
    h.wait_js("thumbnail", "!!document.querySelector('.tool-group .tg-thumb[src*=\"localimg\"]')", 5);
    h.screenshot("no-vision");
}

/// Turning image generation on installs ComfyUI (here a stand-in repository, no
/// PyTorch) and downloads the model (from a stand-in Hub), with progress and a log
/// in Settings → Images; at the next launch a newer ComfyUI is installed by itself.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn settings_images_install_and_auto_update() {
    use serde_json::json;
    use sha2::Digest;
    let dir = tempfile::tempdir().unwrap();
    // A stand-in for ComfyUI's repository.
    let repo = dir.path().join("comfy-repo");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::write(repo.join("main.py"), "print('not really ComfyUI')\n").unwrap();
    std::fs::write(repo.join("requirements.txt"), "").unwrap();
    let git = |args: &[&str]| {
        let ok = Command::new("git")
            .args(["-c", "user.email=t@t", "-c", "user.name=t", "-c", "init.defaultBranch=master"])
            .args(args)
            .current_dir(&repo)
            .output()
            .unwrap();
        assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
        String::from_utf8_lossy(&ok.stdout).trim().to_string()
    };
    git(&["init", "-q"]);
    git(&["add", "."]);
    git(&["commit", "-qm", "first"]);
    let first = git(&["rev-parse", "HEAD"]);
    // A stand-in Hub with the three files.
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("diffusion_models/moss_image_sft_int8_convrot.safetensors", vec![1u8; 300_000]),
        ("text_encoders/qwen3.5_9b_int8_convrot.safetensors", vec![2u8; 500_000]),
        ("vae/flux2-vae_small.safetensors", vec![3u8; 100_000]),
    ];
    let tree: Vec<Value> = files
        .iter()
        .map(|(p, b)| {
            let sha: String = sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect();
            json!({"type": "file", "path": p, "size": b.len(), "lfs": {"size": b.len(), "oid": sha}})
        })
        .collect();
    let tree = Value::Array(tree).to_string();
    let hub_files = files.clone();
    let (hub, _hub_seen) = serve_http(move |path, _| {
        if path.starts_with("/api/models/Comfy-Org/MOSS-Image/tree/main") {
            return ("200 OK", vec![("Content-Type", "application/json".into())], tree.clone());
        }
        match hub_files.iter().find(|(p, _)| path == format!("/Comfy-Org/MOSS-Image/resolve/main/{p}")) {
            // serve_http bodies are strings: these bytes are ASCII control characters.
            Some((_, b)) => ("200 OK", vec![("Content-Type", "application/octet-stream".into())], String::from_utf8(b.clone()).unwrap()),
            None => ("404 Not Found", vec![], String::new()),
        }
    });
    let comfy_dir = dir.path().join("comfy");
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_COMFY_DIR", &*Box::leak(comfy_dir.display().to_string().into_boxed_str())),
        ("LLAMA_CODE_COMFY_REPO", &*Box::leak(repo.display().to_string().into_boxed_str())),
        ("LLAMA_CODE_COMFY_TORCH", "skip"),
        ("LLAMA_CODE_HF_URL", &*Box::leak(format!("http://127.0.0.1:{hub}").into_boxed_str())),
    ]));
    let Some(mut h) = Harness::start("comfysetup", Opts { env, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Images");
    h.wait_js("images section", "!!document.getElementById('images-toggle')", 5);
    let content = || h.js("return document.querySelector('.settings-content').textContent;").as_str().unwrap().to_string();
    assert!(content().contains("Not installed"), "{}", content());
    assert!(h.js_bool("document.querySelector('#image-quality button.on').textContent === 'Best'"), "Best by default");
    assert!(content().contains("Not downloaded"), "{}", content());
    h.screenshot("before");
    h.click("#images-toggle");
    h.wait_js(
        "installed and downloaded",
        &format!(
            "document.querySelector('.settings-content').textContent.includes('Commit {}') && document.querySelector('.settings-content').textContent.includes('Downloaded')",
            &first[..7]
        ),
        120,
    );
    assert_eq!(std::fs::read_to_string(comfy_dir.join("INSTALLED")).unwrap().trim(), first);
    for (p, b) in &files {
        assert_eq!(&std::fs::read(comfy_dir.join("base/models").join(p)).unwrap(), b, "{p}");
    }
    assert!(comfy_dir.join("venv/bin/python").exists(), "Python environment");
    h.click("#comfy-log-toggle");
    h.wait_js("log", "document.querySelector('.comfy-log')?.textContent.includes('is installed')", 5);
    h.screenshot("installed");
    // A newer ComfyUI: installed by itself at the next launch.
    std::fs::write(repo.join("README.md"), "newer\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "-qm", "second"]);
    let second = git(&["rev-parse", "HEAD"]);
    h.stop_app();
    h.launch_app();
    let t = Instant::now();
    while std::fs::read_to_string(comfy_dir.join("INSTALLED")).unwrap_or_default().trim() != second {
        assert!(t.elapsed() < Duration::from_secs(60), "not updated by itself");
        sleep(Duration::from_millis(200));
    }
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Images");
    h.wait_js(
        "up to date",
        &format!("document.querySelector('.settings-content').textContent.includes('Commit {} · up to date')", &second[..7]),
        30,
    );
    h.screenshot("updated");
}

// ---- Image generation with the real model and the app's real ComfyUI (opt-in:
// `LLAMA_CODE_TEST_COMFY=1`, after `llama_code comfy install`).

/// A real-model image test's harness (its own llama-server, so it can be paused),
/// with image generation on; `None` when the test is skipped.
fn real_image_test(name: &str) -> Option<Harness> {
    if std::env::var_os("LLAMA_CODE_TEST_COMFY").is_none() {
        eprintln!("skipping {name}: set LLAMA_CODE_TEST_COMFY=1 (needs `llama_code comfy install`)");
        return None;
    }
    // No update of the real ComfyUI in the middle of a test.
    Harness::start(
        name,
        Opts { server: Server::Own, config: "[images]\nenabled = true\nauto_update = false\n", ..Opts::model() },
    )
}

/// Width and height of a PNG file, which is kept next to the screenshots
/// (`<test>-image-<name>`) to look at.
fn png_dims(path: &Path) -> (u32, u32) {
    let shots = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gui-shots");
    let _ = std::fs::create_dir_all(&shots);
    let test = std::thread::current().name().unwrap_or("test").rsplit("::").next().unwrap_or("test").to_string();
    let _ = std::fs::copy(path, shots.join(format!("{test}-image-{}", path.file_name().unwrap().to_string_lossy())));
    let png = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let at = |o: usize| u32::from_be_bytes(png[o..o + 4].try_into().unwrap());
    (at(16), at(20))
}

fn comfy_running() -> bool {
    String::from_utf8_lossy(&Command::new("pgrep").args(["-f", "ComfyUI/main.py --listen"]).output().unwrap().stdout)
        .lines()
        .any(|l| !l.trim().is_empty())
}

impl Harness {
    /// The port of this app's llama-server, waiting for it to start.
    fn llama_port(&self) -> String {
        let port_of = |pid: &str| -> Option<String> {
            let cmd = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
            let args: Vec<String> = cmd.split(|b| *b == 0).map(|a| String::from_utf8_lossy(a).to_string()).collect();
            args.iter().position(|a| a == "--port").and_then(|i| args.get(i + 1).cloned())
        };
        let t = Instant::now();
        loop {
            if let Some(p) = self.servers().first().and_then(|pid| port_of(pid)) {
                return p;
            }
            assert!(t.elapsed() < Duration::from_secs(300), "llama-server didn't start");
            sleep(Duration::from_millis(200));
        }
    }

    /// The end of llama-server's log, as Settings → llama.cpp shows it.
    fn llama_log(&self) -> String {
        self.click_text(".side-item", "Settings");
        self.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
        self.click_text(".settings-nav-item", "llama.cpp");
        self.click_text(".set-row .btn", "Show log");
        self.wait_js("server log", "!!document.querySelector('.settings-content .log')", 5);
        let log = self.js("return document.querySelector('.settings-content .log').textContent;").as_str().unwrap().to_string();
        self.key("Escape");
        self.wait_js("closed", "!document.querySelector('.settings-modal')", 5);
        log
    }

    /// The text of the model's last reply.
    fn last_reply(&self) -> String {
        self.js("const m = document.querySelectorAll('.transcript .md'); return m.length ? m[m.length - 1].textContent : '';")
            .as_str()
            .unwrap()
            .to_string()
    }

    fn sidebar_status(&self) -> String {
        self.js("return document.querySelector('.side-footer-text')?.textContent || '';").as_str().unwrap().to_string()
    }
}

/// The real model calls GenerateImage at the size the user gave; llama-server is
/// paused for ComfyUI (the sidebar says so), comes back on the same port with its
/// slot restored, and the model looks at the image.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_real_model() {
    let Some(mut h) = real_image_test("genimagereal") else { return };
    h.send_prompt(
        "Use the GenerateImage tool once to make a 1024x1024 picture of an apple on a table, saved as apple.png in the project. Then look at the image you got back and tell me in one sentence what color the apple is and what the table is made of, without naming the file.",
    );
    let before = h.llama_port();
    let model = h.model.as_ref().unwrap().file_stem().unwrap().to_string_lossy().to_string();
    h.wait_js("ready", &format!("document.querySelector('.side-footer-text')?.textContent === {model:?}"), 300);
    h.wait_js(
        "paused in the sidebar",
        "document.querySelector('.side-footer-text')?.textContent === 'Paused for an image' && document.querySelector('.side-footer .dot-paused')",
        600,
    );
    h.wait_js("drawing", "/Generating an image — Step/.test(document.querySelector('.tool-group .tg-text')?.textContent || '')", 300);
    h.screenshot("drawing");
    h.wait_idle(900);
    h.screenshot("done");
    assert_eq!(png_dims(&h.project.join("apple.png")), (1024, 1024), "the size asked for");
    assert_eq!(h.sidebar_status(), model, "ready again in the sidebar");
    let servers = h.servers();
    assert_eq!(servers.len(), 1, "one llama-server after the image");
    assert_eq!(h.llama_port(), before, "back on the same port");
    assert!(!comfy_running(), "ComfyUI stopped after the image");
    let transcript = h.js("return document.querySelector('.transcript').textContent;").as_str().unwrap().to_lowercase();
    assert!(transcript.contains("generated an image"), "{transcript}");
    // What only looking at the image tells: the colors and materials it came out with.
    let reply = h.last_reply().to_lowercase();
    assert!(
        ["red", "green", "yellow"].iter().any(|c| reply.contains(c)) && ["wood", "marble", "stone", "glass", "metal"].iter().any(|m| reply.contains(m)),
        "the model saw the image: {reply}"
    );
    let log = h.llama_log();
    assert!(log.contains("llama_code: restored slot 0"), "{}", &log[log.len().saturating_sub(3000)..]);
    eprintln!("[genimagereal] reply: {reply}");
    h.kill_app_and_check_server_exits();
}

/// Without a size from the user the model makes about 2 megapixels, in a shape
/// that fits the request (a wide banner).
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_real_default_size() {
    let Some(mut h) = real_image_test("genimagesize") else { return };
    h.send_prompt(
        "Make a wide banner picture for the top of my blog: a lighthouse on a cliff at sunset, saved as banner.png in the project. Then just say done.",
    );
    h.wait_idle(900);
    h.screenshot("done");
    let (w, h_px) = png_dims(&h.project.join("banner.png"));
    let mp = (w * h_px) as f64 / (1024.0 * 1024.0);
    eprintln!("[genimagesize] banner.png is {w}×{h_px} ({mp:.2} MP)");
    assert!((1.85..2.2).contains(&mp), "about 2 MP: {w}×{h_px}");
    assert!(w > h_px, "wide: {w}×{h_px}");
    assert!(!comfy_running());
    h.kill_app_and_check_server_exits();
}

/// Two images in one turn: two pauses, each followed by the model's next step
/// on a restored slot; text in the images.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_real_two_in_a_row() {
    let Some(mut h) = real_image_test("genimagetwo") else { return };
    h.send_prompt(
        "Make two posters, one GenerateImage call at a time: first a dark poster with the big title \"LLAMA CODE\" in bold white letters, saved as poster-dark.png; then the same poster in light colors, saved as poster-light.png. Then tell me in one sentence each whether the title came out right.",
    );
    let before = h.llama_port();
    h.wait_idle(1500);
    h.screenshot("done");
    for f in ["poster-dark.png", "poster-light.png"] {
        let (w, hh) = png_dims(&h.project.join(f));
        let mp = (w * hh) as f64 / (1024.0 * 1024.0);
        eprintln!("[genimagetwo] {f}: {w}×{hh} ({mp:.2} MP)");
        // The shape is the model's choice (square or tall); the size is the rule.
        assert!((1.85..2.2).contains(&mp), "about 2 MP: {f} {w}×{hh}");
    }
    // One group, or one per image when the model wrote in between.
    let summary = h.js("return [...document.querySelectorAll('.tool-group .tg-text')].map(e => e.textContent).join(' | ');");
    let summary = summary.as_str().unwrap();
    let made = summary.matches("Generated an image").count() + 2 * summary.matches("Generated 2 images").count();
    assert_eq!(made, 2, "{summary}");
    assert_eq!(h.llama_port(), before, "back on the same port after both");
    assert!(!comfy_running());
    eprintln!("[genimagetwo] reply: {}", h.last_reply());
    let log = h.llama_log();
    assert!(log.contains("llama_code: restored slot 0"), "{}", &log[log.len().saturating_sub(3000)..]);
    h.kill_app_and_check_server_exits();
}

/// Stop while the image is drawn: ComfyUI goes away, llama-server stays stopped
/// (the sidebar says idle) until the next message, which brings it back with the
/// conversation's slot, and the model still knows what the user asked.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn generate_image_real_stop_then_continue() {
    let Some(mut h) = real_image_test("genimagestopreal") else { return };
    h.send_prompt("Make a picture of a ginger cat wearing a red scarf, saved as cat.png in the project.");
    let before = h.llama_port();
    h.wait_js("drawing", "/Generating an image — Step/.test(document.querySelector('.tool-group .tg-text')?.textContent || '')", 600);
    h.click(".cmp-icon.stop");
    h.wait_idle(60);
    h.screenshot("stopped");
    assert!(!comfy_running(), "ComfyUI stopped with the run");
    assert!(h.servers().is_empty(), "llama-server stays stopped until the next message");
    h.wait_js("idle in the sidebar", "document.querySelector('.side-footer-text')?.textContent === 'llama-server idle'", 5);
    assert!(!h.project.join("cat.png").exists());
    h.send_prompt("Never mind the picture. In one short sentence: what did I ask you to draw?");
    h.wait_idle(600);
    h.screenshot("continued");
    let reply = h.last_reply();
    eprintln!("[genimagestopreal] reply: {reply}");
    assert!(reply.to_lowercase().contains("cat"), "{reply}");
    assert_eq!(h.llama_port(), before, "the same port again");
    let log = h.llama_log();
    assert!(log.contains("llama_code: restored slot 0"), "{}", &log[log.len().saturating_sub(3000)..]);
    h.kill_app_and_check_server_exits();
}

/// The ⋯ menu's "Unload model" stops llama-server (its GPU memory is freed) when a
/// model is loaded and no run uses it; the next message loads it again.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn unload_model_from_more_menu() {
    let Some(mut h) = Harness::start("unload", Opts { server: Server::Own, ..Opts::model() }) else {
        return;
    };
    let item = "[...document.querySelectorAll('[data-menu=more-menu] .menu-item')].find(e => e.textContent === 'Unload model')";
    let menu_open = "!!document.querySelector('[data-menu=more-menu]')";
    // Nothing loaded yet.
    h.click(".tb-btn[title=More]");
    h.wait_js("menu", &format!("!!{item}"), 5);
    assert!(h.js_bool(&format!("{item}.disabled && {item}.title === 'No model is loaded'")));
    h.click(".tb-btn[title=More]");
    h.wait_js("menu closed", &format!("!{menu_open}"), 5);
    // Not while a run uses the model.
    h.send_prompt("Reply with just the word: ready");
    h.click(".tb-btn[title=More]");
    h.wait_js("in use", &format!("{item}?.disabled && {item}.title.includes('stop it first')"), 5);
    h.screenshot("in-use");
    h.click(".tb-btn[title=More]");
    h.wait_idle(300);
    assert_eq!(h.servers().len(), 1, "the model is loaded");
    h.click(".tb-btn[title=More]");
    h.wait_js("enabled", &format!("!!{item} && !{item}.disabled"), 5);
    h.screenshot("menu");
    h.click_text("[data-menu=more-menu] .menu-item", "Unload model");
    let t = Instant::now();
    while !h.servers().is_empty() {
        assert!(t.elapsed() < Duration::from_secs(10), "llama-server still running after Unload model");
        sleep(Duration::from_millis(100));
    }
    h.wait_js("idle in the sidebar", "document.querySelector('.side-footer-text')?.textContent === 'llama-server idle'", 10);
    h.screenshot("unloaded");
    // The next message loads it again.
    h.send_prompt("Reply with just the word: again");
    h.wait_idle(300);
    assert_eq!(h.servers().len(), 1, "loaded again");
    assert!(h.last_reply().to_lowercase().contains("again"), "{}", h.last_reply());
    h.kill_app_and_check_server_exits();
}

/// A new session looks like Claude's: the "New" row highlighted, a muted title, a
/// card of recent folders (the session's checked) and the folder under the
/// composer; picking a folder makes it the session's. The mode menu, also like
/// Claude's, shows each mode's description under it and picks one by its number.
#[test]
#[ignore]
fn new_session_folder_card() {
    let Some(mut h) = Harness::start("folder-card", Opts::default()) else {
        return;
    };
    let root = h.project.parent().unwrap().to_path_buf();
    let other = root.join("other-folder");
    let third = root.join("third-folder");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::create_dir_all(&third).unwrap();
    h.stop_app();
    let cfg = std::fs::read_to_string(&h.cfg_file).unwrap();
    let one = format!("recent_projects = [{:?}]", h.project.display().to_string());
    assert!(cfg.contains(&one));
    let three = format!(
        "recent_projects = [{:?}, {:?}, {:?}]",
        h.project.display().to_string(),
        other.display().to_string(),
        third.display().to_string()
    );
    std::fs::write(&h.cfg_file, cfg.replacen(&one, &three, 1)).unwrap();
    h.launch_app();

    let rows = "[...document.querySelectorAll('.empty-card .empty-folder')].map(e => e.textContent.trim()).join('|')";
    h.wait_js("folder card", "document.querySelectorAll('.empty-card .empty-folder').length == 4", 10);
    assert_eq!(h.js(&format!("return {rows};")), "project|other-folder|third-folder|Open folder…");
    let checked = "[...document.querySelectorAll('.empty-card .empty-folder')].filter(e => e.querySelector('.empty-check')).map(e => e.textContent.trim()).join('|')";
    assert_eq!(h.js(&format!("return {checked};")), "project");
    assert!(h.js_bool("document.querySelector('.side-item.active')?.textContent.trim() === 'New'"));
    assert!(h.js_bool("!!document.querySelector('.tb-title.fresh')"));
    assert!(h.js_bool("document.querySelector('.meta-folder')?.textContent.trim() === 'project'"));
    // The mark sits on the card's top edge, at its right.
    assert!(h.js_bool(
        "(() => { const c = document.querySelector('.empty-card').getBoundingClientRect();
                  const m = document.querySelector('.empty-mark').getBoundingClientRect();
                  return m.bottom > c.top && m.bottom < c.top + 8 && m.right <= c.right && m.left > c.left + c.width / 2; })()"
    ));
    h.screenshot("card");

    // Picking another folder makes it the session's: checked, first among the
    // recent folders, and under the composer.
    h.click_text(".empty-card .empty-folder", "other-folder");
    h.wait_js("folder picked", "document.querySelector('.meta-folder')?.textContent.trim() === 'other-folder'", 5);
    assert_eq!(h.js(&format!("return {checked};")), "other-folder");
    assert_eq!(h.js(&format!("return {rows};")), "other-folder|project|third-folder|Open folder…");
    let recent = h.config()["recent_projects"][0].as_str().unwrap_or_default().to_string();
    assert!(recent.ends_with("other-folder"), "{recent}");

    // The mode menu: a description under each mode, its number at the right.
    h.click(".meta-btn.mode-ask");
    h.wait_js("mode menu", "!!document.querySelector(\"[data-menu='mode-menu']\")", 5);
    assert_eq!(
        h.js("return [...document.querySelectorAll(\"[data-menu='mode-menu'] .menu-item\")].map(e => e.querySelector('.menu-label').textContent + '/' + e.querySelector('.menu-hint').textContent).join('|');"),
        "Ask/1|Accept edits/2|Plan/3|Bypass permissions/4"
    );
    assert_eq!(h.js("return document.querySelectorAll(\"[data-menu='mode-menu'] .menu-desc\").length;"), 4);
    assert!(h.js_bool("[...document.querySelectorAll(\"[data-menu='mode-menu'] .menu-item\")][0].querySelector('.menu-check') !== null"));
    h.wait_js("menu focused", "document.activeElement?.classList.contains('mode-menu-keys')", 5);
    h.screenshot("mode-menu");
    h.key("3");
    h.wait_js("plan mode", "!!document.querySelector('.meta-btn.mode-plan')", 5);
    assert!(h.js_bool("!document.querySelector(\"[data-menu='mode-menu']\")"));
    assert_eq!(h.config()["permission_mode"].as_str(), Some("plan"));
}

/// Session details show in sessions and not on the New page, like Claude's;
/// closing them keeps them closed in other sessions.
#[test]
#[ignore]
fn session_details_in_sessions() {
    let Some(mut h) = Harness::start(
        "details-in-sessions",
        Opts {
            env: &[("LLAMA_CODE_PANE", "")],
            ..Default::default()
        },
    ) else {
        return;
    };
    for (id, title, at) in [("det-a", "First chat", "10:00"), ("det-b", "Second chat", "11:00")] {
        let session = serde_json::json!({
            "id": id, "title": title, "project": h.project,
            "created": format!("2026-11-24T{at}:00+00:00"), "updated": format!("2026-11-24T{at}:00+00:00"),
            "messages": [{"role": "user", "content": format!("hello {id}")}, {"role": "assistant", "content": "Hi."}]
        });
        std::fs::write(h.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
    }
    h.stop_app();
    h.launch_app();
    h.wait_js("sessions listed", "document.querySelectorAll('.side-session').length == 2", 10);
    let details_button = "[...document.querySelectorAll('.tb-right .tb-btn')].some(b => b.title === 'Session details')";
    let details_open = "!!document.querySelector('.pane.narrow .info-pane')";

    // The New page: no details, no button for them.
    h.wait_js("new page", "!!document.querySelector('.empty-card')", 10);
    assert!(h.js_bool(&format!("!{details_open} && !{details_button}")));
    // A session: open.
    h.click_text(".side-session", "First chat");
    h.wait_js("details in a session", details_open, 5);
    assert!(h.js_bool("document.querySelector('.tb-btn.active')?.title === 'Session details'"));
    h.wait_js("this computer", "document.querySelector('.info-pane').textContent.includes('This computer')", 5);
    h.wait_js("git branch shown", "[...document.querySelectorAll('.info-row')].some(r => r.textContent.trim() === 'master' || r.textContent.trim() === 'main')", 10);
    assert!(h.js_bool("document.querySelector('.info-pane').textContent.includes('Commands the agent runs appear here.')"));
    h.screenshot("session");
    // Back to New: hidden; to a session again: shown.
    h.click_text(".side-item", "New");
    h.wait_js("hidden on New", &format!("!{details_open} && !{details_button}"), 5);
    h.click_text(".side-session", "Second chat");
    h.wait_js("shown again", details_open, 5);
    // Closed by hand: stays closed in the next session.
    h.click(".tb-btn.active");
    h.wait_js("closed", &format!("!{details_open}"), 5);
    h.click_text(".side-session", "First chat");
    h.wait_js("first chat", "document.querySelector('.tb-title-text')?.textContent === 'First chat'", 5);
    assert!(h.js_bool(&format!("!{details_open} && {details_button}")));
}


/// Like Claude's: a + on each project's header in the sidebar starts a new
/// session in that folder, and the folder under a new session's composer opens a
/// menu: a search field, "No folder", the recent folders, "Open folder…" and the
/// git branch, which switches the folder's checkout.
#[test]
#[ignore]
fn folder_menu_and_new_session_from_sidebar() {
    let Some(mut h) = Harness::start("folder-menu", Opts::default()) else {
        return;
    };
    let other = h.project.parent().unwrap().join("other-folder");
    std::fs::create_dir_all(&other).unwrap();
    let repo = h.project.clone();
    let git = |args: &[&str]| {
        let out = Command::new("git").args(args).current_dir(&repo).output().unwrap();
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let start_branch = git(&["branch", "--show-current"]);
    git(&["branch", "feature"]);
    h.stop_app();
    let cfg = std::fs::read_to_string(&h.cfg_file).unwrap();
    let one = format!("recent_projects = [{:?}]", h.project.display().to_string());
    let two = format!(
        "recent_projects = [{:?}, {:?}]",
        h.project.display().to_string(),
        other.display().to_string()
    );
    std::fs::write(&h.cfg_file, cfg.replacen(&one, &two, 1)).unwrap();
    // A session in each folder, and one without a folder (in its scratchpad).
    let none_dir = h.sessions.join("scratch").join("fm-none");
    std::fs::create_dir_all(&none_dir).unwrap();
    for (id, title, project, at) in [
        ("fm-proj", "Chat in project", h.project.clone(), "10:00"),
        ("fm-other", "Chat in other", other.clone(), "11:00"),
        ("fm-none", "Chat without folder", none_dir.clone(), "12:00"),
    ] {
        let session = serde_json::json!({
            "id": id, "title": title, "project": project,
            "created": format!("2026-11-24T{at}:00+00:00"), "updated": format!("2026-11-24T{at}:00+00:00"),
            "messages": [{"role": "user", "content": format!("hello {id}")}, {"role": "assistant", "content": "Hi."}]
        });
        std::fs::write(h.sessions.join(format!("{id}.json")), session.to_string()).unwrap();
    }
    h.launch_app();
    h.wait_js("sessions listed", "document.querySelectorAll('.side-session').length == 3", 10);
    assert_eq!(
        h.js("return [...document.querySelectorAll('.group-name')].map(e => e.textContent).join('|');"),
        "No folder|other-folder|project"
    );
    let folder = "document.querySelector('#folder-btn')?.textContent.trim()";
    let folder_path = "document.querySelector('#folder-btn')?.title";

    // The + shows while the pointer is over its project's header (not the other
    // headers'), and starts a session in that group's folder.
    let plus_shown = |name: &str| {
        format!("getComputedStyle([...document.querySelectorAll('.group-head')].find(g => g.textContent.includes('{name}')).querySelector('.group-add')).opacity === '1'")
    };
    h.move_to(h.point(".side-session", Some("Chat in project"), 0.5, 0.5));
    assert!(!h.js_bool(&plus_shown("other-folder")) && !h.js_bool(&plus_shown("No folder")), "no + over a session row");
    h.move_to(h.point(".group-head", Some("other-folder"), 0.3, 0.5));
    h.wait_js("+ shown on hover", &plus_shown("other-folder"), 5);
    assert!(!h.js_bool(&plus_shown("No folder")) && !h.js_bool(&plus_shown("project")), "only the hovered header's +");
    h.click_text(".side-session", "Chat in project");
    h.wait_js("session open", "document.querySelector('.tb-title-text')?.textContent === 'Chat in project'", 5);
    h.move_to(h.point(".group-head", Some("other-folder"), 0.3, 0.5));
    h.screenshot("sidebar-plus");
    h.click_at(h.point_in(".group-head", "other-folder", ".group-add"));
    h.wait_js("new session in other-folder", &format!("{folder} === 'other-folder'"), 5);
    assert!(h.js_bool("document.querySelector('.side-item.active')?.textContent.trim() === 'New'"));
    assert!(h.js_bool("!!document.querySelector('.empty-card')"));
    // The No folder group's + gives a new session its own folder.
    h.click_at(h.point_in(".group-head", "No folder", ".group-add"));
    h.wait_js("new session without folder", &format!("{folder} === 'No folder'"), 5);
    let path = h.js(&format!("return {folder_path};")).as_str().unwrap_or_default().to_string();
    let scratch = h.sessions.join("scratch");
    assert!(path.starts_with(&scratch.display().to_string()) && !path.ends_with("fm-none"), "{path}");
    assert!(Path::new(&path).is_dir(), "the session's folder is made at once");

    // The menu, without a folder: "No folder" checked, no branch.
    let menu = "[data-menu='folder-menu']";
    let rows = format!("[...document.querySelectorAll(\"{menu} .folder-menu > .menu-item\")].map(e => e.textContent.trim()).join('|')");
    let checked = format!("[...document.querySelectorAll(\"{menu} .menu-item\")].filter(e => e.querySelector('.menu-check')).map(e => e.textContent.trim()).join('|')");
    h.click("#folder-btn");
    h.wait_js("folder menu", &format!("!!document.querySelector(\"{menu}\")"), 5);
    h.wait_js("search focused", "document.activeElement?.id === 'folder-search'", 5);
    // other-folder came first in the recent ones when its + was used.
    assert_eq!(h.js(&format!("return {rows};")), "No folder|other-folder|project|Open folder…");
    assert_eq!(h.js(&format!("return {checked};")), "No folder");
    assert!(h.js_bool(&format!("!document.querySelector(\"{menu} .folder-branch\")")));
    assert!(h.js_bool(&format!("document.querySelector(\"{menu} .menu-heading\")?.textContent === 'Recent'")));

    // Search, and Enter picks the first match.
    h.type_text("oth");
    h.wait_js("filtered", &format!("{rows} === 'other-folder|Open folder…'"), 5);
    h.screenshot("search");
    h.key("Return");
    h.wait_js("picked by Enter", &format!("{folder} === 'other-folder'"), 5);
    assert!(h.js_bool(&format!("!document.querySelector(\"{menu}\")")));
    // Nothing matches.
    h.click("#folder-btn");
    h.wait_js("search focused again", "document.activeElement?.id === 'folder-search' && document.activeElement.value === ''", 5);
    h.type_text("zzz");
    h.wait_js("no match", &format!("document.querySelector(\"{menu} .folder-none\")?.textContent === 'No matching folders'"), 5);
    h.key("Escape");
    h.wait_js("closed by Escape", &format!("!document.querySelector(\"{menu}\")"), 5);

    // A git folder: the branch at the bottom, the menu above the button at its left.
    h.click("#folder-btn");
    h.wait_js("folder menu again", &format!("!!document.querySelector(\"{menu}\")"), 5);
    assert_eq!(h.js(&format!("return {checked};")), "other-folder");
    h.click_text(&format!("{menu} .folder-menu > .menu-item"), "project");
    h.wait_js("project picked", &format!("{folder} === 'project'"), 5);
    h.click("#folder-btn");
    h.wait_js(
        "branch row",
        &format!("document.querySelector(\"{menu} .folder-branch-name\")?.textContent === {start_branch:?}"),
        5,
    );
    assert!(h.js_bool(&format!(
        "(() => {{ const m = document.querySelector(\"{menu}\").getBoundingClientRect();
                  const b = document.querySelector('#folder-btn').getBoundingClientRect();
                  return Math.abs(m.left - b.left) < 2 && m.bottom <= b.top && m.bottom > b.top - 14 && Math.round(m.width) === 236; }})()"
    )));
    h.move_to(h.point(&format!("{menu} .folder-branch .sub-trigger"), None, 0.5, 0.5));
    h.wait_js(
        "branches shown",
        &format!("getComputedStyle(document.querySelector(\"{menu} .submenu\")).visibility === 'visible'"),
        5,
    );
    let branches = h.js(&format!(
        "return [...document.querySelectorAll(\"{menu} .submenu .menu-item\")].map(e => e.textContent.trim() + (e.querySelector('.menu-check') ? '*' : '')).sort().join('|');"
    ));
    let mut want = [format!("{start_branch}*"), "feature".to_string()];
    want.sort();
    assert_eq!(branches, want.join("|"));
    h.screenshot("branches");
    h.click_text(&format!("{menu} .submenu .menu-item"), "feature");
    h.wait_js("menu closed", &format!("!document.querySelector(\"{menu}\")"), 5);
    let t = Instant::now();
    while git(&["branch", "--show-current"]) != "feature" && t.elapsed() < Duration::from_secs(5) {
        sleep(Duration::from_millis(50));
    }
    assert_eq!(git(&["branch", "--show-current"]), "feature");
    h.click("#folder-btn");
    h.wait_js(
        "branch row follows",
        &format!("document.querySelector(\"{menu} .folder-branch-name\")?.textContent === 'feature'"),
        5,
    );
    // git's refusal is shown, and the checkout stays.
    std::fs::write(h.project.join("calc.py"), "changed\n").unwrap();
    git(&["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "on feature"]);
    std::fs::write(h.project.join("calc.py"), "uncommitted\n").unwrap();
    h.move_to(h.point(&format!("{menu} .folder-branch .sub-trigger"), None, 0.5, 0.5));
    h.wait_js("branches shown again", &format!("getComputedStyle(document.querySelector(\"{menu} .submenu\")).visibility === 'visible'"), 5);
    h.click_text(&format!("{menu} .submenu .menu-item"), &start_branch);
    h.wait_js(
        "switch refused",
        &format!("document.querySelector('.transcript .error-line')?.textContent.includes('Could not switch to {start_branch}')"),
        5,
    );
    assert_eq!(git(&["branch", "--show-current"]), "feature");
    h.screenshot("refused");
}

// ---------------------------------------------------------------- Strata

/// A stand-in for Strata's Control `strata` launcher: answers the commands the app
/// runs, keeps "the engine" in a file, and logs each call with what it was given.
/// An engine download waits at 50% until `$FAKE_STRATA_GO` exists; the version a
/// check offers is in `$FAKE_STRATA_OFFER`.
const FAKE_STRATA: &str = r#"#!/bin/sh
comp="$STRATA_COMPONENTS_DIR"
echo "$* | no_acquire=${STRATA_NO_ACQUIRE:-} config=$XDG_CONFIG_HOME state=$XDG_STATE_HOME install=$STRATA_INSTALL_DIR settings=$STRATA_SETTINGS_FILE docs=$STRATA_DOCUMENTS_DIR" >> "$FAKE_STRATA_LOG"
have=$(cat "$comp/engine/current" 2>/dev/null)
want=$(cat "$FAKE_STRATA_OFFER" 2>/dev/null || echo 0.1.69)
case "$*" in
  "--version") echo "strata 0.2.99 (build 0.1.99; python fake)" ;;
  "update --check --no-engine --output json") echo '{"schema_version": 1, "ok": true}' ;;
  "update --check --output json")
    if [ -z "$have" ]; then st=install; inst=null; elif [ "$have" = "$want" ]; then st=current; inst="{\"version\": \"$have\"}"; else st=available; inst="{\"version\": \"$have\"}"; fi
    printf '{"schema_version": 1, "ok": true, "engine": {"installed": %s, "offered": {"version": "%s", "variant": "cuda13"}, "status": "%s", "download_bytes": 5000000}, "control": {"installed": "0.1.99", "offered": "0.1.99", "status": "current", "download_bytes": 1000}}\n' "$inst" "$want" "$st" ;;
  "update --output jsonl --yes"*)
    echo '{"schema_version": 1, "event": "phase", "phase": "feed", "message": "Reading the signed update feed"}'
    printf '{"schema_version": 1, "event": "phase", "phase": "download", "message": "Downloading engine %s linux-x86_64-cuda-cuda13 (4.8 MB)", "component": "engine"}\n' "$want"
    printf '{"schema_version": 1, "event": "progress", "phase": "download", "component": "engine", "label": "engine %s linux-x86_64-cuda-cuda13", "done": 2500000, "total": 5000000}\n' "$want"
    echo "a line on stderr" >&2
    while [ ! -e "$FAKE_STRATA_GO" ]; do sleep 0.1; done
    printf '{"schema_version": 1, "event": "progress", "phase": "download", "component": "engine", "label": "engine %s linux-x86_64-cuda-cuda13", "done": 5000000, "total": 5000000}\n' "$want"
    mkdir -p "$comp/engine" && echo "$want" > "$comp/engine/current"
    printf '{"schema_version": 1, "event": "phase", "phase": "done", "message": "Engine %s is installed and will be used on the next start", "component": "engine"}\n' "$want"
    echo '{"schema_version": 1, "ok": true, "results": [{"component": "engine", "status": "updated", "changed": true}], "exit_code": 0}' ;;
  serve*) exec "$(dirname "$0")/../python/bin/python3" "$(dirname "$0")/../tools/fake_serve.py" "$@" ;;
  tune*) exec "$(dirname "$0")/../python/bin/python3" "$(dirname "$0")/../tools/fake_tune.py" "$@" ;;
  "components engine --output json")
    if [ -n "$have" ]; then
      printf '{"schema_version": 1, "ok": true, "usable": true, "problems": [], "engine": {"version": "%s", "backend": "cuda", "variant": "cuda13"}}\n' "$have"
    else
      echo '{"schema_version": 1, "ok": true, "usable": false, "engine": null, "problems": [], "notice": "No engine for this PC was found."}'
    fi ;;
  *) echo "fake strata: unknown command: $*" >&2; exit 2 ;;
esac
"#;

/// A stand-in for Strata's tool server (`tools/strata_mcp.py`): a small catalog,
/// install plans, the installed models (run configs in `$STRATA_INSTALL_DIR`) and
/// removals. Logs each call with the model folder Strata's settings file names.
const FAKE_STRATA_MCP: &str = r#"
import json, os, sys
inst = os.environ["STRATA_INSTALL_DIR"]
def log(msg):
    with open(os.environ["FAKE_STRATA_LOG"], "a") as f:
        f.write(msg + "\n")
def data_dir():
    try:
        return json.load(open(os.environ["STRATA_SETTINGS_FILE"]))["data_dir"]
    except Exception:
        return ""
FAMILIES = [
    ("qwen", "Qwen3.8-Flash-Next", "the original model",
     [("Q2_0", "2-bit, the fastest", 66.4, 35.0, "fits"), ("IQ3_S", "3.5-bit i-quant, the best quality", 83.6, 51.3, "fits")]),
    ("unsloth", "Qwen3.8-Flash-Next (Unsloth)", "Unsloth's 1- to 8-bit files",
     [("Q8_0", "8-bit, the reference quality", 188.2, 129.3, "may run slower")]),
    ("gyro", "Qwen3.8-Flash-Next (Gyro)", "the smallest sizes", [("Gyro-S", "the smallest option", 58.5, 27.6, "fits")]),
    ("inkling-2-mini", "Inkling-2-Mini", "a fast multimodal MoE",
     [("SQ-15", "flagship quality", 15.5, 14.35, "fits"), ("SQ-10", "compact high-speed build", 11.7, 10.47, "fits")]),
    ("hy4-flash", "Tencent Hy4-Flash", "a very large 220B-A12B MoE", [("SQ-64", "flagship size", 130.5, 61.84, "fits")]),
]
def ident(f, m):
    return m.lower() if f == "qwen" else (f + "-" + m).lower()
def installed(i):
    return os.path.exists(os.path.join(inst, "strata-%s.json" % i))
def models(_):
    return {"families": [{"family": f, "title": t, "about": a, "experimental": False, "images": True, "sizes": [
                {"model": m, "id": ident(f, m), "about": ab, "download_gb": d, "memory_gb": mem, "on_this_pc": fit,
                 "installed": installed(ident(f, m)), "experimental": False, "images": True} for (m, ab, d, mem, fit) in sizes]}
                for (f, t, a, sizes) in FAMILIES],
            "recommendation": {"family": "qwen", "model": "IQ3_S", "title": "Qwen3.8-Flash-Next IQ3_S", "context": 131072, "why": "the 64 GB tier"},
            "this_pc": {"ram_gb": 62.7, "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4080 SUPER", "vram_gb": 16.0, "usable": True}]}}
def plan(args):
    f, m = args["family"], args["model"]
    for (fid, t, a, sizes) in FAMILIES:
        for (mm, ab, d, mem, fit) in sizes:
            if fid == f and mm == m:
                ctx = args.get("context") or (32768 if f == "inkling-2-mini" else 131072)
                cmd = "./setup.sh --yes --no-start --family %s --model %s --context %d --vision %s" % (f, m, ctx, args.get("vision") or "yes")
                if f in ("qwen", "unsloth", "gyro") and args.get("kv"):
                    cmd += " --kv " + args["kv"]
                if f in ("qwen", "unsloth", "gyro") and args.get("drafter"):
                    cmd += " --drafter " + args["drafter"]
                if f in ("qwen", "unsloth", "gyro") and args.get("mtp"):
                    cmd += " --mtp " + args["mtp"]
                p = {"title": t + " " + m, "family": f, "model": m, "context": ctx, "images": "yes", "download_gb": d,
                     "download_left_gb": d, "ram": fit, "data_folder": data_dir(), "disk_free_gb": 100.0,
                     "disk_needed_gb": round(d + 8), "already_installed": installed(ident(f, m)),
                     "disk_short": ("not enough free disk space for %s: about %d GB needed, 100 GB free" % (m, round(d + 8))) if d + 8 > 100 else None,
                     "setup_command": cmd}
                if f == "inkling-2-mini":
                    p["license"] = "Thinking Machines Inkling-2-Mini: https://huggingface.co/thinkingmachines/Inkling-2-Mini"
                return {"summary": "Plan", "plan": p}
    raise ValueError("unknown size %s of %s" % (m, f))
def status(_):
    ms = []
    for n in sorted(os.listdir(inst)) if os.path.isdir(inst) else []:
        if n.startswith("strata-") and n.endswith(".json"):
            c = json.load(open(os.path.join(inst, n)))
            ms.append({"model": n[7:-5], "config": n, "context": c["context"], "images": "on", "ready": True,
                       "missing_files": [], "disk_bytes": c["bytes"], "last_used": None})
    return {"installed": {"models": ms, "data_folder": data_dir()}}
def remove(args):
    i = args["model"]
    cfg = os.path.join(inst, "strata-%s.json" % i)
    if not os.path.exists(cfg):
        raise ValueError("no installed model " + i)
    c = json.load(open(cfg))
    files = [{"path": c["file"], "kind": "file", "bytes": c["bytes"]}, {"path": cfg, "kind": "file", "bytes": 300}]
    if args.get("confirm"):
        for f in files:
            os.remove(f["path"])
    return {"plan": {"model": i, "remove": files, "keep": [], "bytes": sum(f["bytes"] for f in files)}}
TOOLS = {"strata_models": models, "strata_install": plan, "strata_status": status, "strata_remove": remove}
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("id") is None:
        continue
    if msg["method"] == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake-strata", "version": "0"}}
    else:
        name, args = msg["params"]["name"], msg["params"].get("arguments") or {}
        log("mcp %s %s | data_dir=%s" % (name, json.dumps(args, sort_keys=True), data_dir()))
        try:
            sc = TOOLS[name](args)
            result = {"content": [{"type": "text", "text": json.dumps(sc)}], "isError": False, "structuredContent": sc}
        except Exception as e:
            result = {"content": [{"type": "text", "text": str(e)}], "isError": True}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
"#;

/// A stand-in for Strata's `setup.py --output jsonl`: steps and a download that
/// waits at 50% until `$FAKE_STRATA_GO` exists, then the model file and its run config.
const FAKE_STRATA_SETUP: &str = r#"
import json, os, sys, time
a = sys.argv[1:]
def arg(k):
    return a[a.index(k) + 1]
fam, model, data = arg("--family"), arg("--model"), arg("--data-dir")
with open(os.environ["FAKE_STRATA_LOG"], "a") as f:
    f.write("setup %s | control_install=%s no_acquire=%s\n" % (" ".join(a), os.environ.get("STRATA_CONTROL_INSTALL", ""), os.environ.get("STRATA_NO_ACQUIRE", "")))
def ev(**k):
    print(json.dumps(dict(schema_version=1, **k)), flush=True)
ev(event="step", n=1, title="checking your PC")
ev(event="ok", message="RAM: 63 GB")
ev(event="step", n=5, title="downloading %s %s" % (fam, model))
name = "%s-%s.strata" % (fam, model)
ev(event="progress", label=name, done_bytes=500000, total_bytes=1000000)
while not os.path.exists(os.environ["FAKE_STRATA_GO"]):
    time.sleep(0.1)
ev(event="progress", label=name, done_bytes=1000000, total_bytes=1000000)
os.makedirs(os.path.join(data, "models"), exist_ok=True)
path = os.path.join(data, "models", name)
open(path, "wb").write(b"x" * 1000000)
ident = model.lower() if fam == "qwen" else (fam + "-" + model).lower()
inst = os.environ["STRATA_INSTALL_DIR"]
os.makedirs(inst, exist_ok=True)
cfg = os.path.join(inst, "strata-%s.json" % ident)
ctx = int(arg("--context")) if "--context" in a else (32768 if fam == "inkling-2-mini" else 131072)
args = ["--native", path, "--max-context", str(ctx)]
vision = arg("--vision") if "--vision" in a else "yes"
if vision != "no":
    args += ["--vision", path + ".vision", "--vision-reader", "gpu" if vision == "gpu" else "cpu"]
old = json.load(open(cfg)) if os.path.exists(cfg) else {}
new = {"arch": "inkling2_loop" if fam == "inkling-2-mini" else "qwen3next", "args": args, "model_name": ident,
       "context": ctx, "bytes": 1000000, "file": path}
if old.get("user_args"):
    new["user_args"] = old["user_args"]
json.dump(new, open(cfg, "w"))
ev(event="step", n=7, title="writing the start script")
ev(event="done", exit_code=0, run_config=cfg)
"#;

/// A stand-in for `strata serve --config <run config> --port N --output jsonl`: its
/// lifecycle events on stdout, Strata's status lines on stderr, llama-server's
/// `/props`, and scripted streamed replies (LS, or GenerateImage when the prompt asks
/// for an image, then a final answer), each request logged to
/// `$FAKE_STRATA_REQUESTS`. While `$FAKE_STRATA_SLOW_START` exists it waits before
/// it is ready.
const FAKE_STRATA_SERVE: &str = r#"
import json, os, signal, sys, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
a = sys.argv[1:]
def arg(k):
    return a[a.index(k) + 1]
port, config = int(arg("--port")), arg("--config")
cfg = json.load(open(config))
model = os.path.basename(config)[len("strata-"):-len(".json")]
ctx = int(cfg["args"][cfg["args"].index("--max-context") + 1])
def out(**k):
    print(json.dumps(dict(schema_version=1, at=time.time(), **k)), flush=True)
def log(s):
    with open(os.environ["FAKE_STRATA_LOG"], "a") as f:
        f.write(s + "\n")
log("serve %s port=%d no_acquire=%s added=%s" % (model, port, os.environ.get("STRATA_NO_ACQUIRE", ""),
    json.dumps({"env": cfg.get("env"), "idle_unload_s": cfg.get("idle_unload_s"), "user_args": cfg.get("user_args"), "config": config}, sort_keys=True)))
out(event="starting", model_id=model, pid=os.getpid())
print("[strata] starting the engine: reading the model's weights ...", file=sys.stderr, flush=True)
while os.path.exists(os.environ.get("FAKE_STRATA_SLOW_START", "/nonexistent")):
    time.sleep(0.1)
def stop(*_):
    out(event="stopping", reason="sigterm")
    out(event="stopped", reason="sigterm", drained=True, exit_code=0)
    log("stopped %s" % model)
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
def text(m):
    c = m.get("content")
    return c if isinstance(c, str) else " ".join(p.get("text", "") for p in (c or []) if isinstance(p, dict))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def send_json(self, v):
        b = json.dumps(v).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/props":
            self.send_json({"default_generation_settings": {"n_ctx": ctx}, "modalities": {"vision": True}, "total_slots": 1})
        elif self.path == "/health":
            self.send_json({"status": "ok", "family": "inkling2", "loaded": True})
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        with open(os.environ["FAKE_STRATA_REQUESTS"], "a") as f:
            f.write(json.dumps(req) + "\n")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        def send(o):
            self.wfile.write(("data: " + json.dumps(o) + "\n\n").encode())
            self.wfile.flush()
        def ch(delta, finish=None):
            return {"id": "c", "object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        msgs = req["messages"]
        lu = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        if not req.get("tools"):
            send(ch({"content": "Listing files"}))
            finish = "stop"
        elif any(m["role"] == "tool" for m in msgs[lu + 1:]):
            send(ch({"reasoning_content": "That worked."}))
            send(ch({"content": "Done: the folder has calc.py."}))
            finish = "stop"
        else:
            send(ch({"reasoning_content": "Let me look."}))
            if "image" in text(msgs[lu]).lower():
                call = {"name": "GenerateImage", "arguments": json.dumps({"prompt": "A red square", "file_path": "red.png", "width": 64, "height": 64})}
            else:
                call = {"name": "LS", "arguments": json.dumps({"path": "."})}
            send(ch({"tool_calls": [{"index": 0, "id": "call_%d" % len(msgs), "type": "function", "function": call}]}))
            finish = "tool_calls"
        last = ch({}, finish)
        last["timings"] = {"prompt_n": 100, "prompt_per_second": 900.0, "predicted_n": 20, "predicted_per_second": 47.5, "draft_n": 0, "draft_n_accepted": 0}
        send(last)
        send({"id": "c", "object": "chat.completion.chunk", "model": model, "choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 20, "total_tokens": 1220}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
out(event="ready", api_url="http://127.0.0.1:%d" % port, bound_port=port, model_id=model, model_state="ready", api_state="ready")
print("ready: http://127.0.0.1:%d/v1  (context %d tokens, images on)" % (port, ctx), file=sys.stderr, flush=True)
srv.serve_forever()
"#;

/// A stand-in for `strata tune auto <run config> … --output json`: with `--plan`,
/// Inkling-2-Mini needs none and others up to 20 minutes; else it writes its status
/// file, waits for `$FAKE_STRATA_TUNE_GO`, and saves a preset; Ctrl+C (SIGINT) stops
/// it the way Strata's tuner stops.
const FAKE_STRATA_TUNE: &str = r#"
import json, os, signal, sys, time
a = sys.argv[1:]
def arg(k):
    return a[a.index(k) + 1]
cfg = json.load(open(a[2]))
with open(os.environ["FAKE_STRATA_LOG"], "a") as f:
    f.write("tune %s\n" % " ".join(a))
def done(r):
    print(json.dumps({"schema_version": 1, "ok": True, "result": r}), flush=True)
    sys.exit(0)
if "--plan" in a:
    if cfg.get("arch", "").startswith("inkling"):
        print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": 2, "message": "Inkling-2-Mini needs no tuning: its speed and memory placement are set automatically by strata-inkling."}}))
        sys.exit(2)
    print(json.dumps({"schema_version": 1, "ok": True, "plan": {"mode": arg("--mode"), "minutes": 2, "budget_minutes": 20, "try": [], "left_out": []}}))
    sys.exit(0)
signal.signal(signal.SIGINT, lambda *_: done({"outcome": "cancelled", "message": "Stopped. Your settings were not changed.", "preset": None}))
status = arg("--status-file")
json.dump({"stage": "rounds", "state": "running", "message": "Measuring your settings", "text": "Finding the fastest settings for your PC… about 14 min left"}, open(status, "w"))
while not os.path.exists(os.environ["FAKE_STRATA_TUNE_GO"]):
    time.sleep(0.1)
done({"outcome": "improved", "message": "Writes 12% faster on this PC.", "preset": {"id": "p1", "name": "Qwen fast"}})
"#;

/// A fake Control bundle in `dir/bundle`: the `strata` launcher, its Python (the
/// system's), the tool server and setup.
fn fake_strata_bundle(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let bundle = dir.join("bundle");
    for d in ["bin", "python/bin", "tools"] {
        std::fs::create_dir_all(bundle.join(d)).unwrap();
    }
    std::fs::write(bundle.join("bin/strata"), FAKE_STRATA).unwrap();
    std::fs::set_permissions(bundle.join("bin/strata"), std::fs::Permissions::from_mode(0o755)).unwrap();
    let python = Command::new("sh").args(["-c", "command -v python3"]).output().unwrap();
    let python = String::from_utf8_lossy(&python.stdout).trim().to_string();
    assert!(!python.is_empty(), "python3 is needed for the fake Strata");
    std::os::unix::fs::symlink(std::fs::canonicalize(&python).unwrap(), bundle.join("python/bin/python3")).unwrap();
    std::fs::write(bundle.join("tools/strata_mcp.py"), FAKE_STRATA_MCP).unwrap();
    std::fs::write(bundle.join("setup.py"), FAKE_STRATA_SETUP).unwrap();
    std::fs::write(bundle.join("tools/fake_serve.py"), FAKE_STRATA_SERVE).unwrap();
    std::fs::write(bundle.join("tools/fake_tune.py"), FAKE_STRATA_TUNE).unwrap();
    std::fs::write(bundle.join("VERSION"), "0.1.99\n").unwrap();
    bundle
}

/// Strata installed in `strata` as the app installs it: the fake bundle as Control
/// 0.1.99, and an engine.
fn install_fake_strata(dir: &Path, strata: &Path) {
    let bundle = fake_strata_bundle(dir);
    let control = strata.join("components/control");
    std::fs::create_dir_all(&control).unwrap();
    std::fs::rename(&bundle, control.join("0.1.99")).unwrap();
    std::fs::write(control.join("active.json"), r#"{"version": "0.1.99", "folder": "0.1.99", "sha256": "x"}"#).unwrap();
    std::fs::create_dir_all(strata.join("components/engine")).unwrap();
    std::fs::write(strata.join("components/engine/current"), "0.1.69").unwrap();
}

/// Serve files (path → bytes) that the test can change while the app runs.
fn serve_files(files: std::sync::Arc<Mutex<std::collections::HashMap<String, Vec<u8>>>>) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut head = Vec::new();
            let mut chunk = [0u8; 4096];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => head.extend_from_slice(&chunk[..n]),
                }
            }
            let head = String::from_utf8_lossy(&head).to_string();
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            let body = files.lock().unwrap().get(&path).cloned();
            let (status, body) = match body {
                Some(b) => ("200 OK", b),
                None => ("404 Not Found", Vec::new()),
            };
            let _ = stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes());
            let _ = stream.write_all(&body);
        }
    });
    port
}

/// Settings → Strata: installing from Strata's release (a stand-in with a fake
/// Control bundle): a download that doesn't match the release's checksum is
/// refused; the install shows its steps and download, verifies the feed with the
/// new bundle, and runs Control in the app's own folders; updates come from the
/// update check, by hand and by themselves at launch; an update can be stopped;
/// "Remove" takes the programs away.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_install_update_and_remove() {
    use sha2::Digest;
    let dir = tempfile::tempdir().unwrap();
    // The Control bundle in a .tar.gz, as Strata's release has it.
    let bundle = fake_strata_bundle(dir.path());
    let archive = dir.path().join("control.tar.gz");
    let ok = Command::new("tar").arg("-czf").arg(&archive).arg("-C").arg(&bundle).arg(".").status().unwrap();
    assert!(ok.success());
    let bytes = std::fs::read(&archive).unwrap();
    let sha: String = sha2::Sha256::digest(&bytes).iter().map(|x| format!("{x:02x}")).collect();
    let file = "strata-control-0.1.99-linux-x86_64.tar.gz";
    let manifest = |sha: &str| format!("macos-arm64 0.1.99 other.tar.gz {} 1\nlinux-x86_64 0.1.99 {file} {sha} {}\n", "a".repeat(64), bytes.len()).into_bytes();
    let files = std::sync::Arc::new(Mutex::new(std::collections::HashMap::from([
        // First a manifest whose checksum the download won't match.
        ("/install-manifest.txt".to_string(), manifest(&"0".repeat(64))),
        (format!("/{file}"), bytes.clone()),
    ])));
    let port = serve_files(files.clone());
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let offer = dir.path().join("offer");
    let go = dir.path().join("go");
    let log = dir.path().join("fake-strata.log");
    std::fs::write(&offer, "0.1.69").unwrap();
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_STRATA_RELEASE_URL", leak(format!("http://127.0.0.1:{port}"))),
        ("FAKE_STRATA_OFFER", leak(offer.display().to_string())),
        ("FAKE_STRATA_GO", leak(go.display().to_string())),
        ("FAKE_STRATA_LOG", leak(log.display().to_string())),
    ]));
    let Some(mut h) = Harness::start("strata", Opts { env, ..Default::default() }) else {
        return;
    };
    let strata = h.strata_dir();
    let open_section = |h: &Harness| {
        h.click_text(".side-item", "Settings");
        h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
        h.click_text(".settings-nav-item", "Strata");
        h.wait_js("strata section", "!!document.getElementById('strata-auto-update')", 5);
    };
    let content = |text: &str| format!("document.querySelector('.settings-content').textContent.includes({})", Value::from(text));
    let summary = |h: &Harness| h.js("return document.querySelector('.settings-content .set-row .set-desc').textContent;").as_str().unwrap_or_default().to_string();
    open_section(&h);
    h.wait_js("not installed", "!!document.getElementById('strata-install')", 10);
    assert_eq!(summary(&h), "Not installed");
    assert!(!h.js_bool("!!document.getElementById('strata-remove')"), "nothing to remove");
    let default_folder = strata.join("data").display().to_string();
    assert!(h.js_bool(&content(&default_folder)), "the default model folder is shown");
    assert!(h.js_bool(&content(" free.")), "with its free space");
    assert!(h.js_bool("document.getElementById('strata-auto-update').classList.contains('on')"), "auto-update is on by default");
    h.screenshot("not-installed");

    // A download that doesn't match the release's checksum installs nothing.
    std::fs::write(&go, "").unwrap();
    h.click("#strata-install");
    h.wait_js("refused", "document.getElementById('strata-error')?.textContent.includes(\"doesn't match Strata's release\")", 20);
    assert!(!strata.join("components/control/active.json").exists());
    assert!(h.js_bool("!!document.querySelector('.strata-log')"), "the log opens on a failure");
    assert_eq!(summary(&h), "Not installed");
    h.screenshot("bad-checksum");

    // With the right checksum: the steps and the engine's download show while it runs.
    files.lock().unwrap().insert("/install-manifest.txt".into(), manifest(&sha));
    std::fs::remove_file(&go).unwrap();
    h.click("#strata-install");
    h.wait_js(
        "engine download shown",
        "document.getElementById('strata-progress')?.textContent === 'engine 0.1.69 linux-x86_64-cuda-cuda13: 50% (2.4 MB of 4.8 MB)'",
        30,
    );
    assert!(h.js_bool("document.querySelector('#strata-working .shimmer').textContent.startsWith('Downloading engine 0.1.69')"));
    assert!(!h.js_bool("!!document.getElementById('strata-error')"), "the earlier error is gone");
    h.screenshot("installing");
    std::fs::write(&go, "").unwrap();
    h.wait_js("installed", &content("Strata 0.2.99 (Control 0.1.99) · engine 0.1.69 (CUDA 13)"), 20);
    assert!(!h.js_bool("!!document.getElementById('strata-working')"));
    assert!(h.js_bool("!!document.getElementById('strata-check') && !document.getElementById('strata-install')"));
    let active: Value = serde_json::from_str(&std::fs::read_to_string(strata.join("components/control/active.json")).unwrap()).unwrap();
    assert_eq!(active["folder"], "0.1.99");
    assert_eq!(active["sha256"].as_str(), Some(sha.as_str()));
    assert!(strata.join("components/control/0.1.99/bin/strata").is_file());
    assert!(!strata.join("downloads").join(format!("{file}.part")).exists(), "the archive is removed");
    // Control ran in the app's folders: the feed check and the engine install may
    // download, the status reads may not.
    let calls = std::fs::read_to_string(&log).unwrap();
    let call = |cmd: &str| calls.lines().find(|l| l.starts_with(&format!("{cmd} |"))).unwrap_or_else(|| panic!("no `{cmd}` in\n{calls}")).to_string();
    let s = strata.display().to_string();
    assert!(call("update --check --no-engine --output json").contains("no_acquire= "), "{calls}");
    assert!(call("update --output jsonl --yes --no-control").contains("no_acquire= "), "{calls}");
    let status_call = call("components engine --output json");
    assert!(status_call.contains("no_acquire=1"), "{status_call}");
    for part in ["config=", "state=", "install=", "settings=", "docs="] {
        assert!(status_call.contains(&format!("{part}{s}/")), "{part} outside the app's Strata folder: {status_call}");
    }
    h.screenshot("installed");

    // An update, found by "Check for updates" and installed with "Update now".
    std::fs::write(&offer, "0.1.70").unwrap();
    h.click("#strata-check");
    h.wait_js("update offered", "!!document.getElementById('strata-update')", 10);
    assert!(h.js_bool(&content("Available: Engine 0.1.70 (4.8 MB)")));
    assert!(summary(&h).ends_with(" · update available"), "{}", summary(&h));
    h.screenshot("update-available");
    h.click("#strata-update");
    h.wait_js("updated", &content("engine 0.1.70 (CUDA 13)"), 20);
    h.wait_js("update row gone", "!document.getElementById('strata-update')", 5);

    // With "Update Strata automatically", a newer engine installs by itself at launch.
    std::fs::write(&offer, "0.1.71").unwrap();
    h.stop_app();
    h.launch_app();
    open_section(&h);
    h.wait_js("updated at launch", &content("engine 0.1.71 (CUDA 13)"), 30);

    // An update can be stopped; what was installed stays.
    std::fs::write(&offer, "0.1.72").unwrap();
    std::fs::remove_file(&go).unwrap();
    h.click("#strata-check");
    h.wait_js("update offered", "!!document.getElementById('strata-update')", 10);
    h.click("#strata-update");
    h.wait_js("downloading", "document.getElementById('strata-progress')?.textContent.startsWith('engine 0.1.72')", 20);
    h.click("#strata-cancel");
    h.wait_js("stopped", "document.getElementById('strata-note')?.textContent === \"Strata's update was stopped.\"", 15);
    assert!(!h.js_bool("!!document.getElementById('strata-error')"), "stopping isn't an error");
    assert!(h.js_bool(&content("engine 0.1.71 (CUDA 13)")), "still the engine from before");
    let t = Instant::now();
    loop {
        let left = Command::new("pgrep").args(["-f", &s]).output().unwrap();
        if left.stdout.is_empty() {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(5), "Control's processes are left: {}", String::from_utf8_lossy(&left.stdout));
        sleep(Duration::from_millis(100));
    }
    h.screenshot("stopped");

    // "Update Strata automatically" off is saved.
    h.click("#strata-auto-update");
    h.wait_js("off", "!document.getElementById('strata-auto-update').classList.contains('on')", 5);
    assert_eq!(h.config()["strata"]["auto_update"].as_bool(), Some(false));

    // Remove: asks first, then takes the programs away.
    h.click("#strata-remove");
    h.wait_js("asks", "!!document.getElementById('strata-remove-confirm')", 5);
    assert!(h.js_bool("!document.getElementById('strata-remove-confirm').disabled"));
    h.move_to((5, 5));
    h.screenshot("remove");
    h.click("#strata-remove-confirm");
    h.wait_js("removed", "!!document.getElementById('strata-install')", 15);
    assert_eq!(summary(&h), "Not installed");
    assert!(!strata.join("components").exists());

    // The Models page's Strata tab offers the install too.
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);
    h.click_text(".side-item", "Models");
    h.click_text("#models-tab button", "Strata");
    h.wait_js("install offered", "!!document.getElementById('strata-tab-install')", 10);
    assert!(h.js_bool("document.getElementById('strata-missing').textContent.includes(\"Strata isn't installed\")"));
}

/// Settings → Strata with Strata's real release: Control and the engine for this
/// computer's graphics card install into the test's folder (about 700 MB of
/// downloads), and Control runs from there. Only with `LLAMA_CODE_TEST_STRATA=1`.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_install_real() {
    if std::env::var("LLAMA_CODE_TEST_STRATA").ok().as_deref() != Some("1") {
        eprintln!("skipping strata_install_real: set LLAMA_CODE_TEST_STRATA=1 (downloads about 700 MB)");
        return;
    }
    let Some(h) = Harness::start("strata-real", Opts::default()) else {
        return;
    };
    h.click_text(".side-item", "Settings");
    h.wait_js("dialog", "!!document.querySelector('.settings-modal')", 10);
    h.click_text(".settings-nav-item", "Strata");
    h.wait_js("not installed", "!!document.getElementById('strata-install')", 10);
    h.click("#strata-install");
    h.wait_js("engine downloading", "document.getElementById('strata-progress')?.textContent.startsWith('engine ')", 120);
    h.screenshot("installing");
    h.wait_js(
        "installed",
        "!document.getElementById('strata-working') && !!document.getElementById('strata-check')",
        600,
    );
    let summary = h.js("return document.querySelector('.settings-content .set-row .set-desc').textContent;");
    let summary = summary.as_str().unwrap_or_default();
    assert!(summary.starts_with("Strata 0.") && summary.contains(" · engine 0."), "{summary}");
    assert!(!h.js_bool("!!document.getElementById('strata-error')"));
    let out = h.cli(&["strata", "status"]);
    assert!(out.contains(summary), "the CLI sees the same install:\n{out}");
    h.click("#strata-check");
    h.wait_js("checked", "document.querySelector('.settings-content .set-row .set-desc').textContent.endsWith(' · up to date')", 60);
    h.screenshot("installed");
    // The Models page's Strata tab reads Strata's real catalog (nothing is downloaded).
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);
    h.click_text(".side-item", "Models");
    h.click_text("#models-tab button", "Strata");
    h.wait_js("catalog", "document.querySelectorAll('#strata-catalog .sv-group').length >= 5", 60);
    let groups = h.js("return [...document.querySelectorAll('#strata-catalog .sv-title')].map(e => e.textContent);");
    let groups: Vec<String> = serde_json::from_value(groups).unwrap();
    assert_eq!(groups[0], "Qwen3.8-Flash-Next", "{groups:?}");
    for g in ["Qwen3.6-35B-A3B", "Inkling-2-Mini", "Tencent Hy4-Flash"] {
        assert!(groups.iter().any(|t| t == g), "{g} in {groups:?}");
    }
    assert!(h.js_bool("document.getElementById('strata-pc').textContent.startsWith('This computer: ')"));
    h.screenshot("catalog");
    // Nothing of it outside the test's folder.
    let home = PathBuf::from(std::env::var("HOME").unwrap());
    for d in [".config/strata", ".local/share/strata", ".local/state/strata"] {
        assert!(!home.join(d).exists(), "{d} was created");
    }
}

/// The Models page's Strata tab (a fake Strata): Strata's catalog by model, Qwen3.8-
/// Flash-Next's providers together and the recommended group open, with Strata's fit;
/// a download asks first with Strata's plan (license, disk), shows setup's steps and
/// download, can be stopped and resumed, and the model is listed as installed; a size
/// that doesn't fit on the disk can't be downloaded; an installed model is deleted
/// after its files are shown.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_models_tab() {
    let dir = tempfile::tempdir().unwrap();
    let strata = dir.path().join("strata");
    install_fake_strata(dir.path(), &strata);
    let models = dir.path().join("strata-models");
    let go = dir.path().join("go");
    let log = dir.path().join("fake-strata.log");
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([
        ("LLAMA_CODE_STRATA_DIR", leak(strata.display().to_string())),
        ("FAKE_STRATA_GO", leak(go.display().to_string())),
        ("FAKE_STRATA_LOG", leak(log.display().to_string())),
    ]));
    let config = leak(format!("[strata]\ndata_dir = {:?}\nauto_update = false\n", models.display().to_string()));
    let Some(h) = Harness::start("strata-models", Opts { env, config, ..Default::default() }) else {
        return;
    };
    h.click_text(".side-item", "Models");
    h.wait_js("models page", "!!document.querySelector('#models-tab')", 10);
    h.click_text("#models-tab button", "Strata");
    h.wait_js("catalog", "document.querySelectorAll('#strata-catalog .sv-group').length === 3", 15);
    let text = |sel: &str| h.js(&format!("return document.querySelector({})?.textContent ?? '';", Value::from(sel))).as_str().unwrap_or_default().to_string();
    assert!(text("#strata-summary").contains("No Strata models yet"), "{}", text("#strata-summary"));
    assert_eq!(text("#strata-pc"), "This computer: NVIDIA GeForce RTX 4080 SUPER (16 GB) · 63 GB of RAM. Strata recommends Qwen3.8-Flash-Next IQ3_S.");
    let groups = h.js("return [...document.querySelectorAll('#strata-catalog .sv-title')].map(e => e.textContent);");
    assert_eq!(groups, serde_json::json!(["Qwen3.8-Flash-Next", "Inkling-2-Mini", "Tencent Hy4-Flash"]));
    // The recommended model's group is open: its providers in Strata's order.
    let providers = h.js("return [...document.querySelectorAll('.sv-provider-name')].map(e => e.textContent);");
    assert_eq!(providers, serde_json::json!(["ISTA-DASLab", "Unsloth", "Gyro (agentionai)"]));
    let row = |family: &str, model: &str| format!("#strata-catalog .sv-row[data-family='{family}'][data-model='{model}']");
    assert!(text(&row("qwen", "IQ3_S")).contains("Recommended"));
    assert!(text(&row("unsloth", "Q8_0")).contains("May run slower"));
    assert!(text(&row("qwen", "Q2_0")).contains("66.4 GB") && text(&row("qwen", "Q2_0")).contains("Fits"));
    assert!(!h.js_bool(&format!("!!document.querySelector(\"{}\")", row("inkling-2-mini", "SQ-15"))), "Inkling's group is closed");
    h.screenshot("catalog");

    // Inkling-2-Mini: open its group, download SQ-15 after Strata's plan.
    h.click_text("#strata-catalog .sv-head", "Inkling-2-Mini");
    h.wait_js("inkling open", &format!("!!document.querySelector(\"{}\")", row("inkling-2-mini", "SQ-15")), 5);
    h.click(&format!("{} .strata-download", row("inkling-2-mini", "SQ-15")));
    h.wait_js("plan", "!!document.getElementById('strata-plan')", 10);
    assert_eq!(text(".confirm-title"), "Download Inkling-2-Mini SQ-15?");
    let models_s = models.display().to_string();
    assert_eq!(
        text("#strata-plan"),
        format!("15.5 GB to download into {models_s} (100 GB free). Setting it up needs about 24 GB of disk. 32K context · reads images.")
    );
    assert_eq!(text("#strata-license"), "License: Thinking Machines Inkling-2-Mini");
    h.screenshot("plan");
    h.click("#strata-confirm-download");
    h.wait_js("downloading", "document.getElementById('strata-download-sub')?.textContent.includes('inkling-2-mini-SQ-15.strata: 488.3 KB of 976.6 KB (50%)')", 15);
    assert!(text("#strata-download-sub").starts_with("Downloading inkling-2-mini SQ-15 · "), "{}", text("#strata-download-sub"));
    assert!(text(&row("inkling-2-mini", "SQ-15")).contains("Downloading 50%"));
    assert!(h.js_bool(&format!("document.querySelector(\"{} .strata-download\").disabled", row("inkling-2-mini", "SQ-10"))), "one download at a time");
    h.screenshot("downloading");
    std::fs::write(&go, "").unwrap();
    h.wait_js("installed", "!!document.querySelector(\"#strata-installed .row[data-id='inkling-2-mini-sq-15']\")", 15);
    h.wait_js("download row gone", "!document.getElementById('strata-download')", 5);
    assert!(text("#strata-installed").contains("Inkling-2-Mini SQ-15"));
    assert!(text("#strata-installed").contains("976.6 KB · 32K context"));
    assert!(text("#strata-summary").contains("1 model · 976.6 KB"));
    assert!(text(&row("inkling-2-mini", "SQ-15")).contains("Installed"));
    // "Use" makes it the model, and Strata the source.
    h.click("#strata-installed .row[data-id='inkling-2-mini-sq-15'] .strata-use");
    h.wait_js("active", "document.querySelector(\"#strata-installed .row[data-id='inkling-2-mini-sq-15']\")?.classList.contains('active')", 5);
    assert_eq!(h.config()["model_source"].as_str(), Some("strata"));
    assert_eq!(h.config()["strata"]["model"].as_str(), Some("inkling-2-mini-sq-15"));
    // setup ran with Strata's plan, into the model folder, allowed to download; the
    // model folder went into Strata's settings file for its tools.
    let calls = std::fs::read_to_string(&log).unwrap();
    let setup = calls.lines().find(|l| l.starts_with("setup ")).unwrap_or_else(|| panic!("{calls}"));
    assert_eq!(
        setup,
        format!("setup --yes --no-start --family inkling-2-mini --model SQ-15 --context 32768 --vision yes --data-dir {models_s} --output jsonl | control_install=1 no_acquire=")
    );
    assert!(calls.lines().filter(|l| l.starts_with("mcp ")).all(|l| l.ends_with(&format!("data_dir={models_s}"))), "{calls}");
    h.screenshot("installed");

    // A download can be stopped, and resumed.
    std::fs::remove_file(&go).unwrap();
    h.click(&format!("{} .strata-download", row("qwen", "Q2_0")));
    h.wait_js("plan", "!!document.getElementById('strata-plan') && !document.getElementById('strata-confirm-download').disabled", 10);
    h.click("#strata-confirm-download");
    h.wait_js("downloading", "document.getElementById('strata-download-sub')?.textContent.includes('50%')", 15);
    h.click("#strata-download-cancel");
    h.wait_js("stopped", "document.getElementById('strata-download-sub')?.textContent === 'Stopped. Download it again to go on where it stopped.'", 15);
    let t = Instant::now();
    while Command::new("pgrep").args(["-f", "strata/components/control/0.1.99/setup.py"]).output().unwrap().status.success() {
        assert!(t.elapsed() < Duration::from_secs(5), "setup is still running");
        sleep(Duration::from_millis(100));
    }
    h.screenshot("stopped");
    std::fs::write(&go, "").unwrap();
    h.click("#strata-download-resume");
    h.wait_js("resumed and installed", "!!document.querySelector(\"#strata-installed .row[data-id='q2_0']\")", 15);

    // A size the disk can't hold: Strata's reason, and no Download.
    h.click(&format!("{} .strata-download", row("unsloth", "Q8_0")));
    h.wait_js("disk short", "!!document.getElementById('strata-disk-short')", 10);
    assert!(text("#strata-disk-short").starts_with("not enough free disk space for Q8_0"));
    assert!(h.js_bool("document.getElementById('strata-confirm-download').disabled"));
    h.key("Escape");
    h.wait_js("closed", "!document.getElementById('strata-confirm')", 5);

    // Delete: what goes is shown first.
    h.click("#strata-installed .row[data-id='inkling-2-mini-sq-15'] .strata-delete");
    h.wait_js("remove plan", "!!document.querySelector('#strata-confirm .mp-files')", 10);
    assert_eq!(text(".confirm-title"), "Delete Inkling-2-Mini SQ-15?");
    let files = h.js("return [...document.querySelectorAll('#strata-confirm .mp-file .ellipsis')].map(e => e.textContent);");
    assert_eq!(files, serde_json::json!(["inkling-2-mini-SQ-15.strata", "strata-inkling-2-mini-sq-15.json"]));
    h.screenshot("delete");
    h.click("#strata-confirm-delete");
    h.wait_js("deleted", "!document.querySelector(\"#strata-installed .row[data-id='inkling-2-mini-sq-15']\")", 15);
    assert!(!models.join("models/inkling-2-mini-SQ-15.strata").exists());
    assert!(text("#strata-summary").contains("1 model"), "Q2_0 stays");
}

/// Strata installed (a fake bundle) with the installed model `inkling-2-mini-sq-15`
/// (Inkling-2-Mini SQ-15, 32K context) chosen as the model: the environment, the
/// config's top keys and its `[strata]` table, and the request log.
fn strata_model_setup(dir: &Path, extra_env: &[(&'static str, String)]) -> (&'static [(&'static str, &'static str)], &'static str, &'static str, PathBuf, PathBuf, PathBuf) {
    let strata = dir.join("strata");
    install_fake_strata(dir, &strata);
    let models = dir.join("strata-models");
    std::fs::create_dir_all(models.join("models")).unwrap();
    let file = models.join("models/Inkling-2-Mini-SQ-15.strata");
    std::fs::write(&file, b"x").unwrap();
    std::fs::create_dir_all(strata.join("install")).unwrap();
    std::fs::write(
        strata.join("install/strata-inkling-2-mini-sq-15.json"),
        serde_json::json!({"arch": "inkling2_loop", "args": ["--native", file, "--max-context", "32768", "--vision", file, "--vision-reader", "cpu"],
            "model_name": "inkling-2-mini-sq-15", "context": 32768, "bytes": 1, "file": file})
        .to_string(),
    )
    .unwrap();
    // A Qwen3.8-Flash-Next size too (KV format, drafter, tuning).
    let q2 = models.join("models/q2_0.gguf");
    std::fs::write(&q2, b"x").unwrap();
    std::fs::write(
        strata.join("install/strata-q2_0.json"),
        serde_json::json!({"arch": "qwen3next", "args": ["--native", q2, "--max-context", "131072"],
            "model_name": "q2_0", "context": 131072, "bytes": 1, "file": q2})
        .to_string(),
    )
    .unwrap();
    let log = dir.join("fake-strata.log");
    let requests = dir.join("requests.jsonl");
    let slow = dir.join("slow-start");
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let mut env = vec![
        ("LLAMA_CODE_STRATA_DIR", leak(strata.display().to_string())),
        ("FAKE_STRATA_LOG", leak(log.display().to_string())),
        ("FAKE_STRATA_REQUESTS", leak(requests.display().to_string())),
        ("FAKE_STRATA_SLOW_START", leak(slow.display().to_string())),
        ("FAKE_STRATA_GO", leak(dir.join("go").display().to_string())),
        ("FAKE_STRATA_TUNE_GO", leak(dir.join("tune-go").display().to_string())),
    ];
    for (k, v) in extra_env {
        env.push((k, leak(v.clone())));
    }
    let env: &'static [(&'static str, &'static str)] = Box::leak(env.into_boxed_slice());
    let config = leak(format!(
        "[strata]\ndata_dir = {:?}\nauto_update = false\nmodel = \"inkling-2-mini-sq-15\"\n",
        models.display().to_string()
    ));
    (env, "model_source = \"strata\"", config, log, requests, slow)
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// A run on a Strata model (a fake Strata): the composer names the model and its
/// default effort, the run starts Strata and shows its status lines, the agent uses
/// tools and answers; requests carry Strata's fields (effort as `reasoning_effort`,
/// the thinking budget), Inkling-2-Mini's levels are offered, the sidebar shows
/// Strata, and "Unload model" stops Strata.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_run() {
    let dir = tempfile::tempdir().unwrap();
    let (env, top, config, log, requests, slow) = strata_model_setup(dir.path(), &[]);
    let Some(h) = Harness::start("strata-run", Opts { env, top, config, ..Default::default() }) else {
        return;
    };
    let text = |sel: &str| h.js(&format!("return document.querySelector({})?.textContent ?? '';", Value::from(sel))).as_str().unwrap_or_default().to_string();
    h.wait_js("model named", "document.querySelector('#model-btn')?.textContent === 'Inkling-2-Mini SQ-15Low'", 15);
    assert_eq!(text(".side-footer-text"), "Inkling-2-Mini SQ-15");
    assert_eq!(text(".side-footer-sub"), "Strata 0.2.99");
    h.screenshot("idle");

    // Strata starts for the run; its status lines show meanwhile.
    std::fs::write(&slow, "").unwrap();
    h.send_prompt("List the files here.");
    h.wait_js("starting", "document.querySelector('.side-footer-text')?.textContent === 'Starting Strata…'", 15);
    h.wait_js("status line", "document.querySelector('.transcript')?.textContent.includes(\"Starting the engine: reading the model's weights ...\")", 10);
    h.screenshot("starting");
    std::fs::remove_file(&slow).unwrap();
    h.wait_idle(30);
    assert!(text(".transcript").contains("Done: the folder has calc.py."), "{}", text(".transcript"));
    assert_eq!(text(".side-footer-text"), "Inkling-2-Mini SQ-15");
    assert!(h.js_bool("document.querySelector('.side-footer .dot').classList.contains('dot-ok')"));
    let reqs: Vec<Value> = read_jsonl(&requests).into_iter().filter(|r| r.get("tools").is_some()).collect();
    assert_eq!(reqs.len(), 2, "LS, then the answer");
    assert_eq!(reqs[0]["model"], "inkling-2-mini-sq-15");
    assert!(reqs[0].get("chat_template_kwargs").is_none() && reqs[0].get("reasoning_budget_message").is_none(), "llama.cpp's fields aren't Strata's");
    assert!(reqs[0].get("reasoning_effort").is_none(), "the model's default effort");
    assert!(reqs[0]["reasoning_budget_tokens"].as_u64().is_some(), "a thinking budget");
    let serve = std::fs::read_to_string(&log).unwrap();
    assert_eq!(serve.lines().filter(|l| l.starts_with("serve inkling-2-mini-sq-15")).count(), 1, "{serve}");
    assert!(serve.contains("no_acquire=1"), "serving never downloads: {serve}");
    h.screenshot("answered");
    // Session details name Strata's version, not llama.cpp's.
    h.click(".tb-btn[title='Session details']");
    h.wait_js("details", "!!document.querySelector('#info-engine')", 5);
    assert_eq!(text("#info-engine"), "Strata 0.2.99");
    assert!(!text(".info-pane").contains("llama"), "{}", text(".info-pane"));
    h.screenshot("details");
    h.click(".tb-btn[title='Session details']");
    h.wait_js("details closed", "!document.querySelector('.info-pane')", 5);

    // Inkling-2-Mini's levels; High goes to Strata as `reasoning_effort`.
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    assert!(h.js_bool("[...document.querySelectorAll('.model-menu-keys .menu-heading')].some(e => e.textContent === 'Strata')") || text(".model-menu-keys").contains("Strata"));
    assert!(h.js_bool("!!document.querySelector('.strata-model-row svg')"), "checked");
    let levels = h.js("return [...document.querySelectorAll('.submenu .model-row-name')].map(e => e.textContent);");
    assert_eq!(levels, serde_json::json!(["None", "Minimal", "Low", "Medium", "High", "Extra high", "Max"]));
    let flyout = "getComputedStyle(document.querySelector('.submenu')).visibility === 'visible'";
    let trigger = h.point(".sub-trigger", None, 0.5, 0.5);
    let other_row = h.point(".strata-model-row", None, 0.5, 0.5);
    h.move_to(trigger);
    h.wait_js("effort flyout", flyout, 5);
    h.screenshot("effort-menu");
    // It opens to the right of the menu.
    assert!(
        h.js_bool("document.querySelector('.submenu').getBoundingClientRect().left >= document.querySelector('[data-menu=model-menu]').getBoundingClientRect().right"),
        "{}",
        h.js("return [document.querySelector('.submenu').getBoundingClientRect().left, document.querySelector('[data-menu=model-menu]').getBoundingClientRect().right];")
    );
    // Resting on another row closes it after a moment.
    h.move_to(other_row);
    h.wait_js("flyout closed", "getComputedStyle(document.querySelector('.submenu')).visibility === 'hidden'", 5);
    // A move from Effort to a level across another row keeps it open.
    h.move_to(trigger);
    h.wait_js("effort flyout again", flyout, 5);
    let high = h.point(".submenu .model-row", Some("High"), 0.5, 0.5);
    h.move_to(other_row);
    h.move_to(high);
    h.wait_js("still open over High", &format!("{flyout} && document.querySelector('.menu-sub').matches(':hover')"), 2);
    h.click_at(high);
    h.wait_js("menu closed", "!document.querySelector('.model-menu-keys')", 5);
    assert_eq!(h.config()["strata"]["models"]["inkling-2-mini-sq-15"]["effort"].as_str(), Some("high"));
    h.send_prompt("List them again.");
    h.wait_idle(30);
    let reqs: Vec<Value> = read_jsonl(&requests).into_iter().filter(|r| r.get("tools").is_some()).collect();
    assert_eq!(reqs.last().unwrap()["reasoning_effort"], "high");
    let serve = std::fs::read_to_string(&log).unwrap();
    assert_eq!(serve.lines().filter(|l| l.starts_with("serve inkling")).count(), 1, "the server is reused");

    // Settings → Model: Strata is the source, the model chosen; llama.cpp's
    // settings don't apply.
    h.click_text(".side-item", "Settings");
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("model section", "!!document.getElementById('strata-model')", 10);
    assert_eq!(text("#model-source button.on"), "Strata");
    assert_eq!(text("#strata-model"), "Inkling-2-Mini SQ-15");
    assert!(text(".settings-content").contains("Inkling-2-Mini SQ-15 · 32K context · reads images"), "{}", text(".settings-content"));
    assert!(!h.js_bool("[...document.querySelectorAll('.settings-nav-item')].some(b => b.textContent.trim() === 'llama.cpp')"));
    h.screenshot("settings");
    // Sampling: Inkling's seven levels are a menu, on one line beside the description.
    h.click_text(".settings-nav-item", "Sampling");
    h.wait_js("effort button", "!!document.querySelector('#s-effort')", 10);
    assert_eq!(text("#s-effort"), "High");
    assert!(h.js_bool("document.querySelector('#s-effort').getBoundingClientRect().height <= 32"));
    h.click("#s-effort");
    h.wait_js("effort menu", "getComputedStyle(document.querySelector('[data-menu=effort-menu]')).visibility === 'visible'", 5);
    assert_eq!(
        h.js("return [...document.querySelectorAll('[data-menu=effort-menu] .menu-item')].map(e => e.textContent.trim());"),
        serde_json::json!(["None", "Minimal", "Lowdefault", "Medium", "High", "Extra high", "Max"])
    );
    assert!(h.js_bool("[...document.querySelectorAll('[data-menu=effort-menu] .menu-item')].find(e => e.querySelector('.menu-check'))?.textContent.trim() === 'High'"));
    h.screenshot("settings-effort");
    h.click_text("[data-menu=effort-menu] .menu-item", "Max");
    h.wait_js("max chosen", "document.querySelector('#s-effort')?.textContent === 'Max'", 5);
    assert_eq!(h.config()["strata"]["models"]["inkling-2-mini-sq-15"]["effort"].as_str(), Some("max"));
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);

    // Unload model: Strata stops and lets go of the GPU.
    h.click(".tb-btn[title=More]");
    h.wait_js("more menu", "!!document.querySelector('[data-menu=more-menu]')", 5);
    h.click_text("[data-menu=more-menu] .menu-item", "Unload model");
    h.wait_js("stopped", "document.querySelector('.side-footer .dot')?.classList.contains('dot-idle')", 15);
    let t = Instant::now();
    while !std::fs::read_to_string(&log).unwrap().contains("stopped inkling-2-mini-sq-15") {
        assert!(t.elapsed() < Duration::from_secs(10), "Strata wasn't stopped");
        sleep(Duration::from_millis(100));
    }

    // In the narrowest window, with Session details open, the effort flyout stays
    // inside the window (to the left of the menu when the right has no room).
    if h.window("state")["maximized"] == true {
        h.window("unmaximize");
        h.wait_window("unmaximized", |s| s["maximized"] == false, 10);
    }
    h.xdo(&["windowsize", "--sync", &h.wid(), "860", "640"]);
    h.wait_js("narrow window", "innerWidth <= 870", 5);
    h.click(".tb-btn[title='Session details']");
    h.wait_js("details", "!!document.querySelector('.info-pane')", 5);
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    h.move_to(h.point(".sub-trigger", None, 0.5, 0.5));
    h.wait_js("effort flyout", "getComputedStyle(document.querySelector('.submenu')).visibility === 'visible'", 5);
    sleep(Duration::from_millis(100));
    let r = h.js("const r = document.querySelector('.submenu').getBoundingClientRect(); return [r.left, r.right, innerWidth];");
    assert!(r[0].as_f64().unwrap() >= 0.0 && r[1].as_f64().unwrap() <= r[2].as_f64().unwrap(), "{r}");
    h.screenshot("effort-menu-narrow");
}

/// Strata's programs and its setup wait for runs, and setup gets the graphics card
/// free: while a run starts Strata, downloads and "Remove Strata" wait; a download
/// unloads the model in use first (Strata's setup sizes a model by the graphics
/// memory free when it starts); after "Remove Strata" the model menu offers no
/// Strata model.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_waits_for_runs_and_frees_the_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let (env, top, config, log, _requests, slow) = strata_model_setup(dir.path(), &[]);
    let Some(h) = Harness::start("strata-waits", Opts { env, top, config, ..Default::default() }) else {
        return;
    };
    let text = |sel: &str| h.js(&format!("return document.querySelector({})?.textContent ?? '';", Value::from(sel))).as_str().unwrap_or_default().to_string();
    let row = |family: &str, model: &str| format!("#strata-catalog .sv-row[data-family='{family}'][data-model='{model}']");
    h.wait_js("model named", "document.querySelector('#model-btn')?.textContent.startsWith('Inkling-2-Mini SQ-15')", 15);

    // A run starts Strata, held while it loads.
    std::fs::write(&slow, "").unwrap();
    h.send_prompt("List the files here.");
    h.wait_js("starting", "document.querySelector('.side-footer-text')?.textContent === 'Starting Strata…'", 15);
    h.click_text(".side-item", "Models");
    h.wait_js("models page", "!!document.querySelector('#models-tab')", 10);
    h.click_text("#models-tab button", "Strata");
    h.wait_js("catalog", &format!("!!document.querySelector(\"{} .strata-download\")", row("qwen", "IQ3_S")), 15);
    assert!(
        h.js_bool("[...document.querySelectorAll('.strata-download')].every(b => b.disabled && b.title.startsWith('Available when no run or auto-tune is active'))"),
        "downloads wait for the run"
    );
    h.screenshot("download-waits");
    h.click_text(".side-item", "Settings");
    h.click_text(".settings-nav-item", "Strata");
    h.wait_js("strata section", "!!document.getElementById('strata-remove')", 10);
    assert!(h.js_bool("document.getElementById('strata-remove').disabled && document.getElementById('strata-remove').title === 'Available when no run is active'"));
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);

    // The run ends; the model stays loaded.
    h.click_text(".side-session", "");
    h.wait_js("chat", "!!document.querySelector('.cmp-input')", 5);
    std::fs::remove_file(&slow).unwrap();
    h.wait_idle(30);
    h.wait_js("loaded", "document.querySelector('.side-footer .dot')?.classList.contains('dot-ok')", 5);

    // A download unloads it first, then runs Strata's setup.
    h.click_text(".side-item", "Models");
    h.wait_js("models page", "!!document.querySelector('#models-tab')", 10);
    h.click_text("#models-tab button", "Strata");
    h.wait_js("catalog", &format!("!!document.querySelector(\"{} .strata-download:not(:disabled)\")", row("qwen", "IQ3_S")), 15);
    h.click(&format!("{} .strata-download", row("qwen", "IQ3_S")));
    h.wait_js("plan", "!!document.getElementById('strata-plan') && !document.getElementById('strata-confirm-download').disabled", 10);
    assert!(text("#strata-unloads").starts_with("The model in use is unloaded first"), "{}", text(".confirm-modal"));
    h.screenshot("download-unloads");
    h.click("#strata-confirm-download");
    h.wait_js("downloading", "document.getElementById('strata-download-sub')?.textContent.includes('50%')", 15);
    let calls = std::fs::read_to_string(&log).unwrap();
    let stopped = calls.find("stopped inkling-2-mini-sq-15").unwrap_or_else(|| panic!("Strata wasn't stopped:\n{calls}"));
    let setup = calls.find("setup --yes").unwrap_or_else(|| panic!("no setup:\n{calls}"));
    assert!(stopped < setup, "Strata let go of the GPU before setup measured it:\n{calls}");
    assert!(h.js_bool("document.querySelector('.side-footer .dot')?.classList.contains('dot-idle')"));
    std::fs::write(dir.path().join("go"), "").unwrap();
    h.wait_js("set up", "!document.getElementById('strata-download')", 15);

    // "Remove Strata": its models leave the model menu.
    h.click_text(".side-item", "Settings");
    h.click_text(".settings-nav-item", "Strata");
    h.wait_js("remove offered", "document.getElementById('strata-remove') && !document.getElementById('strata-remove').disabled", 10);
    h.click("#strata-remove");
    h.wait_js("asks", "!!document.getElementById('strata-remove-confirm')", 5);
    h.click("#strata-remove-confirm");
    h.wait_js("removed", "!!document.getElementById('strata-install')", 15);
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);
    h.click_text(".side-session", "");
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    assert!(!h.js_bool("!!document.querySelector('.strata-model-row')"), "{}", text(".model-menu-keys"));
    h.screenshot("menu-after-remove");
}

/// GenerateImage with a Strata model (a fake Strata and a fake ComfyUI): Strata is
/// paused for the image and comes back on its port, and the run goes on.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_pauses_for_images() {
    let png = png_sized(64, 64, "red");
    let (comfy, _calls) = fake_comfy(3, 100, png.clone());
    let dir = tempfile::tempdir().unwrap();
    let (env, top, config, log, requests, _slow) =
        strata_model_setup(dir.path(), &[("LLAMA_CODE_COMFY_URL", format!("http://127.0.0.1:{comfy}"))]);
    let config: &'static str = Box::leak(format!("{config}\n[images]\nenabled = true\n").into_boxed_str());
    let Some(h) = Harness::start("strata-image", Opts { env, top, config, mode: "bypass", ..Default::default() }) else {
        return;
    };
    h.wait_js("model named", "document.querySelector('#model-btn')?.textContent.startsWith('Inkling-2-Mini SQ-15')", 15);
    h.send_prompt("Make an image of a red square.");
    h.wait_idle(60);
    assert_eq!(std::fs::read(h.project.join("red.png")).unwrap(), png);
    let serve = std::fs::read_to_string(&log).unwrap();
    let events: Vec<&str> = serve.lines().filter(|l| l.starts_with("serve inkling") || l.starts_with("stopped ")).collect();
    assert_eq!(events.len(), 3, "started, paused for the image, started again: {serve}");
    assert!(events[1].starts_with("stopped "), "{serve}");
    let port = |l: &str| l.split("port=").nth(1).unwrap().split_whitespace().next().unwrap().to_string();
    assert_eq!(port(events[0]), port(events[2]), "back on its port");
    let reqs: Vec<Value> = read_jsonl(&requests).into_iter().filter(|r| r.get("tools").is_some()).collect();
    assert_eq!(reqs.len(), 2, "the run went on after the image");
    let tool = reqs[1]["messages"].as_array().unwrap().iter().find(|m| m["role"] == "tool").unwrap().to_string();
    assert!(tool.contains("data:image/png;base64,"), "the image went to the model");
    assert!(h.js_bool("document.querySelector('.transcript').textContent.includes('Done: the folder has calc.py.')"));
    h.screenshot("done");
}

/// The real Strata and the real llama-server take turns on the GPU: a run on a
/// Strata model (`LLAMA_CODE_TEST_STRATA_DIR`: an app Strata folder with
/// `LLAMA_CODE_TEST_STRATA_MODEL`, default `inkling-2-mini-sq-15`, installed into
/// `LLAMA_CODE_TEST_STRATA_MODELS`), then on the local test model (Strata is stopped
/// first), then on Strata again (llama-server is stopped first). Only with
/// `LLAMA_CODE_TEST_STRATA_DIR` set.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_and_llama_take_turns_real() {
    let Ok(strata_dir) = std::env::var("LLAMA_CODE_TEST_STRATA_DIR") else {
        eprintln!("skipping strata_and_llama_take_turns_real: set LLAMA_CODE_TEST_STRATA_DIR");
        return;
    };
    let id = std::env::var("LLAMA_CODE_TEST_STRATA_MODEL").unwrap_or_else(|_| "inkling-2-mini-sq-15".into());
    let models = std::env::var("LLAMA_CODE_TEST_STRATA_MODELS").unwrap_or_default();
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let env: &'static [(&'static str, &'static str)] = Box::leak(Box::new([("LLAMA_CODE_STRATA_DIR", leak(strata_dir))]));
    let config = leak(format!("[strata]\ndata_dir = {models:?}\nauto_update = false\nmodel = {id:?}\n"));
    let Some(h) = Harness::start(
        "strata-turns",
        Opts { with_model: true, server: Server::Own, mode: "bypass", env, top: "model_source = \"strata\"", config, ..Default::default() },
    ) else {
        return;
    };
    // Strata's engines: the Qwen engine (`strata`) or a model shape's (`strata-inkling`…).
    let engines = || {
        let out = Command::new("pgrep").args(["-af", "/components/(engine|shapes)/"]).output().unwrap();
        String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.contains("python")).map(String::from).collect::<Vec<_>>()
    };
    let llama = || {
        let out = Command::new("ps").args(["-C", "llama-server", "-o", "pid=,stat="]).output().unwrap();
        String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.contains('Z')).count()
    };
    let reply = |h: &Harness| h.js("return [...document.querySelectorAll('.transcript .md')].pop()?.textContent ?? '';").as_str().unwrap_or_default().to_string();
    h.wait_js("strata model", "document.querySelector('#model-btn')?.textContent.length > 0 && document.querySelector('.strata-model-row, #model-btn')", 15);
    std::fs::write(h.project.join("notes.txt"), "the secret word is heliotrope\n").unwrap();

    h.send_prompt("Read notes.txt and tell me the secret word. Answer with the word only.");
    h.wait_idle(300);
    assert!(reply(&h).to_lowercase().contains("heliotrope"), "Strata's answer: {}", reply(&h));
    assert!(!engines().is_empty(), "Strata's engine runs");
    assert_eq!(llama(), 0, "no llama-server meanwhile");
    h.screenshot("strata");

    // The local model: Strata lets go of the GPU first.
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    let local = h.model.clone().unwrap().display().to_string();
    h.click(&format!(".model-menu-keys .model-row[title^={}]", Value::from(local)));
    h.wait_js("local", "!document.querySelector('.model-menu-keys')", 5);
    h.send_prompt("Say only the word: blue.");
    h.wait_idle(300);
    assert!(reply(&h).to_lowercase().contains("blue"), "llama-server's answer: {}", reply(&h));
    assert!(engines().is_empty(), "Strata stopped for llama-server: {:?}", engines());
    assert!(llama() > 0);

    // Back to Strata: llama-server lets go first.
    h.click("#model-btn");
    h.wait_js("model menu", "!!document.querySelector('.model-menu-keys')", 5);
    h.click(".model-menu-keys .strata-model-row");
    h.send_prompt("Say only the word: green.");
    h.wait_idle(300);
    assert!(reply(&h).to_lowercase().contains("green"), "Strata's answer: {}", reply(&h));
    assert_eq!(llama(), 0, "llama-server stopped for Strata");
    assert!(!engines().is_empty());
    h.screenshot("strata-again");
}

/// Settings → Model's Strata rows (a fake Strata): a new context sets the model up
/// again through Strata's plan (the controls wait meanwhile); "Leave RAM for my
/// work", "Unload when idle" and engine options reach Strata with the next start;
/// Inkling-2-Mini has no KV format, drafter or tuning, a Qwen3.8-Flash-Next size
/// has all three; a tune shows Strata's status, can be stopped, and saves a preset.
#[test]
#[ignore = "needs Xvfb/openbox/xdotool; run with --ignored"]
fn strata_model_settings() {
    let dir = tempfile::tempdir().unwrap();
    let (env, top, config, log, _requests, _slow) = strata_model_setup(dir.path(), &[]);
    let Some(h) = Harness::start("strata-settings", Opts { env, top, config, ..Default::default() }) else {
        return;
    };
    let go = dir.path().join("go");
    let tune_go = dir.path().join("tune-go");
    let strata = dir.path().join("strata");
    let models = dir.path().join("strata-models").display().to_string();
    let text = |sel: &str| h.js(&format!("return document.querySelector({})?.textContent ?? '';", Value::from(sel))).as_str().unwrap_or_default().to_string();
    let on = |id: &str| text(&format!("#{id} button.on"));
    let calls = || std::fs::read_to_string(&log).unwrap_or_default();
    h.wait_js("model named", "document.querySelector('#model-btn')?.textContent.startsWith('Inkling-2-Mini SQ-15')", 15);
    h.click_text(".side-item", "Settings");
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("rows", "!!document.getElementById('strata-context')", 10);
    assert_eq!(on("strata-context"), "32K");
    assert_eq!(on("strata-vision"), "CPU");
    assert_eq!(on("strata-idle"), "Never");
    assert!(!h.js_bool("!!document.getElementById('strata-kv') || !!document.getElementById('strata-drafter')"), "Inkling has neither");
    h.wait_js("no tuning", "document.querySelector('.settings-content').textContent.includes('Inkling-2-Mini needs no tuning')", 10);
    assert!(!h.js_bool("!!document.getElementById('strata-tune-quick')"));
    h.screenshot("inkling");

    // A new context: Strata's plan, then its setup, while the controls wait.
    h.click_text("#strata-context button", "64K");
    h.wait_js("setting up", "document.getElementById('strata-setting-up')?.textContent.includes('Setting the model up again: ')", 15);
    assert!(h.js_bool("[...document.querySelectorAll('#strata-context button')].every(b => b.disabled)"), "the controls wait");
    h.screenshot("setting-up");
    std::fs::write(&go, "").unwrap();
    h.wait_js("set up", "!document.getElementById('strata-setting-up') && document.querySelector('#strata-context button.on')?.textContent === '64K'", 15);
    assert_eq!(h.config()["strata"]["models"]["inkling-2-mini-sq-15"]["context"].as_integer(), Some(65536));
    let setup = calls().lines().find(|l| l.starts_with("setup ")).map(String::from).unwrap_or_else(|| panic!("{}", calls()));
    assert!(
        setup.starts_with(&format!("setup --yes --no-start --family inkling-2-mini --model SQ-15 --context 65536 --vision yes --data-dir {models} --output jsonl")),
        "{setup}"
    );
    assert!(calls().contains("mcp strata_install {\"context\": 65536, \"family\": \"inkling-2-mini\", \"model\": \"SQ-15\"}"), "{}", calls());

    // What each start adds: RAM left free, idle unloading, engine options.
    h.click("#strata-ram-keep");
    h.click_text("#strata-idle button", "10 min");
    h.set_field("strata-extra-args", "--pool-workers 6");
    h.key("Tab");
    h.wait_js("saved", "true", 1);
    let ms = &h.config()["strata"]["models"]["inkling-2-mini-sq-15"];
    assert_eq!(ms["ram_keep"].as_bool(), Some(true));
    assert_eq!(ms["idle_unload_s"].as_integer(), Some(600));
    assert_eq!(ms["extra_args"].as_str(), Some("--pool-workers 6"));
    h.screenshot("serving");
    h.click(".settings-modal .modal-head .tb-btn[title=Close]");
    h.wait_js("settings closed", "!document.querySelector('.settings-modal')", 5);
    h.send_prompt("List the files here.");
    h.wait_idle(30);
    let serve = calls().lines().rfind(|l| l.starts_with("serve inkling")).map(String::from).unwrap_or_else(|| panic!("{}", calls()));
    let added: Value = serde_json::from_str(serve.split("added=").nth(1).unwrap()).unwrap();
    assert_eq!(added["env"]["STRATA_RAM_KEEP_GIB"].as_str().map(|s| s.parse::<u64>().unwrap()).map(|g| (5..=8).contains(&g)), Some(true));
    assert_eq!(added["idle_unload_s"], 600);
    assert_eq!(added["user_args"], serde_json::json!(["--pool-workers", "6"]));
    assert_eq!(added["config"], strata.join("serving/strata-inkling-2-mini-sq-15.json").display().to_string(), "a copy; Strata's own run config stays as setup wrote it");
    let own: Value = serde_json::from_str(&std::fs::read_to_string(strata.join("install/strata-inkling-2-mini-sq-15.json")).unwrap()).unwrap();
    assert!(own.get("idle_unload_s").is_none() && own.get("env").is_none());

    // A Qwen3.8-Flash-Next size: KV format, drafter and tuning.
    h.click_text(".side-item", "Settings");
    h.click_text(".settings-nav-item", "Model");
    h.wait_js("rows", "!!document.getElementById('strata-model')", 10);
    h.click("#strata-model");
    h.click_text("[data-menu=strata-model-menu] .menu-item", "Qwen3.8-Flash-Next Q2_0");
    h.wait_js("flash rows", "!!document.getElementById('strata-kv') && !!document.getElementById('strata-drafter')", 10);
    assert_eq!(on("strata-context"), "128K");
    assert_eq!(on("strata-kv"), "8-bit");
    assert_eq!(on("strata-drafter"), "Auto");
    h.wait_js("tune offered", "!!document.getElementById('strata-tune-quick')", 10);
    assert!(text(".settings-content").contains("Quick takes up to 20 minutes"), "{}", text(".settings-content"));
    std::fs::remove_file(&go).unwrap();
    h.click_text("#strata-drafter button", "Off");
    h.wait_js("setting up", "!!document.getElementById('strata-setting-up')", 15);
    std::fs::write(&go, "").unwrap();
    h.wait_js("set up", "!document.getElementById('strata-setting-up') && document.querySelector('#strata-drafter button.on')?.textContent === 'Off'", 15);
    let setup = calls().lines().rfind(|l| l.starts_with("setup ")).map(String::from).unwrap();
    assert!(setup.contains("--family qwen --model Q2_0 --context 131072 --vision yes --mtp off --data-dir"), "{setup}");
    h.screenshot("flash-next");

    // Tuning: Strata's status line, Stop, then a tune that saves a preset.
    h.click("#strata-tune-quick");
    h.wait_js("tuning", "document.querySelector('.settings-content').textContent.includes('Finding the fastest settings for your PC… about 14 min left')", 15);
    assert!(h.js_bool("!!document.getElementById('strata-tune-cancel')"));
    assert!(h.js_bool("[...document.querySelectorAll('#strata-context button')].every(b => b.disabled)"));
    h.screenshot("tuning");
    h.click("#strata-tune-cancel");
    h.wait_js("stopped", "document.querySelector('.settings-content').textContent.includes('Stopped. Your settings were not changed.')", 15);
    std::fs::write(&tune_go, "").unwrap();
    h.click("#strata-tune-quick");
    h.wait_js("tuned", "document.querySelector('.settings-content').textContent.includes('Writes 12% faster on this PC. Saved as “Qwen fast”, used at every start.')", 15);
    let tune = calls().lines().rfind(|l| l.starts_with("tune ") && !l.contains("--plan")).map(String::from).unwrap();
    assert!(tune.contains("serving/strata-q2_0.json --mode quick --status-file"), "the served config is tuned: {tune}");
    assert!(tune.contains("--use coding"), "{tune}");
    h.screenshot("tuned");
}
