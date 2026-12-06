//! Spawns and supervises a `llama-server` subprocess.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use crate::config::Config;

const LOG_LINES: usize = 400;

/// Ring buffer of the server's recent output lines.
pub type Logs = Arc<Mutex<VecDeque<String>>>;

pub struct Server {
    child: Child,
    pub port: u16,
    pub spec: ServerSpec,
    pub n_ctx: Option<u64>,
    pub vision: bool,
    pub logs: Logs,
}

/// Everything that determines whether a running server can be reused.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerSpec {
    pub binary: PathBuf,
    pub model: PathBuf,
    /// `-c`; 0 = the largest context that keeps the model in VRAM.
    pub ctx_size: u32,
    pub n_gpu_layers: i32,
    pub extra_args: String,
    /// Vision projector to load with the model.
    pub mmproj: Option<PathBuf>,
    pub mmproj_on_cpu: bool,
    /// Image token budget per image (`--image-min-tokens` / `--image-max-tokens`).
    pub image_min_tokens: Option<u32>,
    pub image_max_tokens: Option<u32>,
    /// Draft with the model's multi-token prediction head (`--spec-type draft-mtp`).
    pub mtp: bool,
    /// KV cache type (`-ctk`/`-ctv`), `None` = llama.cpp's default (f16).
    pub kv_cache: Option<String>,
}

/// Whether an argument list sets `flag` (also as `flag=value`).
fn has_flag(args: &[String], flags: &[&str]) -> bool {
    args.iter().any(|a| {
        flags
            .iter()
            .any(|f| a == f || a.strip_prefix(f).is_some_and(|r| r.starts_with('=')))
    })
}

/// Context, KV cache and speculative decoding arguments for `spec`. Flags the user
/// already put in the extra arguments win, so they aren't passed twice.
pub fn tuning_args(spec: &ServerSpec, extra: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |a: &str, b: String| {
        out.push(a.to_string());
        out.push(b);
    };
    if !has_flag(extra, &["-c", "--ctx-size"]) {
        if spec.ctx_size > 0 {
            push("-c", spec.ctx_size.to_string());
        } else if !has_flag(extra, &["-fitc", "--fit-ctx"]) {
            // No -c: llama.cpp's --fit lowers the context from the model's maximum
            // until everything fits in VRAM, down to this floor.
            push("-fitc", crate::config::AUTO_CTX_MIN.to_string());
        }
    }
    // One slot: the app runs one agent at a time, and a title request that overlaps
    // a run just waits (the RAM prompt cache brings the conversation back after it).
    // llama-server's default of 4 slots keeps a recurrent state per slot: 4x that
    // memory on hybrid models (Qwen3.5 and later), VRAM the context could use.
    if !has_flag(extra, &["-np", "--parallel"]) {
        push("-np", "1".into());
    }
    if let Some(kv) = spec.kv_cache.as_deref().filter(|k| *k != "f16") {
        if !has_flag(extra, &["-ctk", "--cache-type-k"]) {
            push("-ctk", kv.to_string());
        }
        if !has_flag(extra, &["-ctv", "--cache-type-v"]) {
            push("-ctv", kv.to_string());
        }
    }
    if spec.mtp && !has_flag(extra, &["--spec-type"]) {
        push("--spec-type", "draft-mtp".into());
        // The draft context's batches can be small: at the default (512) its compute
        // buffer takes ~130 MiB of VRAM; at 64, 16 MiB, at no cost in speed.
        if !has_flag(extra, &["--spec-draft-n-ubatch"]) {
            push("--spec-draft-n-ubatch", "64".into());
        }
    }
    out
}

/// Automatic minimum image tokens. Qwen-VL models read small text badly at
/// llama.cpp's default image resolution (it warns that they need at least 1024).
pub fn image_min_tokens(architecture: Option<&str>, extra_args: &str) -> Option<u32> {
    let qwen = architecture.is_some_and(|a| a.starts_with("qwen"));
    (qwen && !extra_args.contains("--image-min-tokens")).then_some(1024)
}

impl ServerSpec {
    pub fn from_config(binary: PathBuf, cfg: &Config) -> Option<Self> {
        let model = cfg.model_path.clone()?;
        let ms = cfg.model_settings();
        let mmproj = if ms.vision {
            crate::models::download::find_mmproj(&model)
        } else {
            None
        };
        let extra_args = cfg.effective_extra_args();
        let info = crate::models::gguf::cached_info(&model);
        let (image_min_tokens, image_max_tokens) = match &mmproj {
            Some(_) => (
                ms.image_min_tokens.or_else(|| {
                    let arch = info.as_ref().and_then(|i| i.architecture.as_deref());
                    image_min_tokens(arch, &extra_args)
                }),
                ms.image_max_tokens,
            ),
            None => (None, None),
        };
        Some(Self {
            binary,
            ctx_size: cfg.effective_ctx(),
            n_gpu_layers: cfg.effective_gpu_layers(),
            extra_args,
            image_min_tokens,
            image_max_tokens,
            mmproj,
            mmproj_on_cpu: ms.mmproj_on_cpu,
            mtp: ms.mtp && info.is_some_and(|i| i.mtp),
            kv_cache: ms.kv_cache.clone(),
            model,
        })
    }
}

fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

fn push_log(logs: &Logs, line: String) {
    let mut l = logs.lock().unwrap();
    if l.len() >= LOG_LINES {
        l.pop_front();
    }
    l.push_back(line);
}

/// Call `f` with every line of `r` (lossily decoded) until EOF. Invalid UTF-8 or a
/// read error doesn't stop the loop early: the pipe must be drained to the end, or
/// the writer blocks or dies from SIGPIPE.
pub async fn for_each_line(mut r: impl AsyncBufRead + Unpin, mut f: impl FnMut(String)) {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match r.read_until(b'\n', &mut buf).await {
            Ok(0) => break,
            Ok(_) => {
                while matches!(buf.last(), Some(b'\n' | b'\r')) {
                    buf.pop();
                }
                f(String::from_utf8_lossy(&buf).into_owned());
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
}

/// Environment variables for llama-server, `(name, value)`.
pub type EnvVars = Vec<(String, String)>;

/// Split user-supplied extra arguments like a shell would (quotes group words),
/// into environment variables and arguments.
/// Leading `NAME=value` words set llama-server's environment, as on a shell's
/// command line: `GGML_OP_OFFLOAD_MIN_BATCH=384 -ub 2048` (that variable is the
/// batch size from which llama.cpp copies weights kept in RAM to the GPU for a
/// batch; below it the CPU computes with them in place).
pub fn split_command(extra: &str) -> Result<(EnvVars, Vec<String>)> {
    let words = shlex::split(extra).with_context(|| format!("invalid quoting in extra arguments: {extra}"))?;
    let n = words.iter().take_while(|w| env_assignment(w).is_some()).count();
    let env = words[..n].iter().filter_map(|w| env_assignment(w)).collect();
    Ok((env, words[n..].to_vec()))
}

/// `NAME=value` with a shell variable name: letters, digits and `_`, not starting
/// with a digit.
fn env_assignment(word: &str) -> Option<(String, String)> {
    let (name, value) = word.split_once('=')?;
    let mut chars = name.chars();
    let first = chars.next()?;
    ((first.is_ascii_alphabetic() || first == '_') && chars.all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then(|| (name.to_string(), value.to_string()))
}

/// The llama-server command line for `spec`, listening on `port` (also used by
/// `llama_code serve`).
pub fn command(spec: &ServerSpec, port: u16) -> Result<std::process::Command> {
    if !spec.binary.is_file() {
        bail!("llama-server binary not found at {}", spec.binary.display());
    }
    if !spec.model.is_file() {
        bail!("model file not found: {}", spec.model.display());
    }
    let mut cmd = std::process::Command::new(&spec.binary);
    // A ROCm build finds ROCm's own libraries through LD_LIBRARY_PATH.
    if let Some(p) = super::gpu::rocm_library_path(&spec.binary) {
        cmd.env("LD_LIBRARY_PATH", p);
    }
    cmd.arg("-m")
        .arg(&spec.model)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .arg("--jinja")
        .args(["--alias", &model_alias(&spec.model)]);
    // A negative value leaves -ngl unset so llama.cpp fits the model to free VRAM
    // itself (--fit), offloading MoE experts / layers to the CPU as needed.
    if spec.n_gpu_layers >= 0 {
        cmd.args(["-ngl", &spec.n_gpu_layers.to_string()]);
    }
    if let Some(mm) = &spec.mmproj {
        cmd.arg("--mmproj").arg(mm);
        if spec.mmproj_on_cpu {
            cmd.arg("--no-mmproj-offload");
        }
        if let Some(n) = spec.image_min_tokens {
            cmd.args(["--image-min-tokens", &n.to_string()]);
        }
        if let Some(n) = spec.image_max_tokens {
            cmd.args(["--image-max-tokens", &n.to_string()]);
        }
    }
    let (env, extra) = split_command(&spec.extra_args)?;
    cmd.envs(env);
    cmd.args(tuning_args(spec, &extra));
    // Reuse cached chunks after an edit in the middle of the prompt (e.g. old tool
    // outputs cleared) instead of reprocessing everything after it. llama-server
    // turns this off by itself where it can't work (multimodal, hybrid models).
    if !extra.iter().any(|a| a == "--cache-reuse") {
        cmd.args(["--cache-reuse", "256"]);
    }
    // Where GenerateImage saves the slot while llama-server is paused for it
    // (`ServerHandle::suspend`).
    if !has_flag(&extra, &["--slot-save-path"]) {
        let dir = slots_dir();
        let _ = std::fs::create_dir_all(&dir);
        prune_slots(&dir, |pid| Path::new(&format!("/proc/{pid}")).exists());
        cmd.arg("--slot-save-path").arg(&dir);
    }
    if !has_flag(&extra, &["-cram", "--cache-ram"])
        && let Some(mib) = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| cache_ram_mib(&m))
    {
        cmd.args(["--cache-ram", &mib.to_string()]);
    }
    cmd.args(extra);
    Ok(cmd)
}

/// Size of llama-server's RAM prompt cache (`--cache-ram`, MiB) for a machine
/// with this `/proc/meminfo`: a third of the RAM, 8 to 32 GiB.
///
/// The cache keeps conversations the one slot isn't holding: the main agent's
/// while a subagent or a title request runs, other sessions. On hybrid models
/// most of a saved state is context checkpoints (Qwen3.8 27B: ~155 MiB each, up
/// to 32 per slot, next to 34 KiB of KV per token), so a long agent conversation
/// takes ~7.5 GiB; llama.cpp's default of 8 GiB would drop the main
/// conversation as soon as a finished subagent's state is saved next to it.
/// It is a ceiling: memory is only taken as states are cached.
pub fn cache_ram_mib(meminfo: &str) -> Option<u64> {
    let kib: u64 = meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some((kib / 1024 / 3).clamp(8 * 1024, 32 * 1024))
}

/// Folder llama-server saves slots in (`--slot-save-path`).
pub fn slots_dir() -> PathBuf {
    crate::config::data_dir().join("slots")
}

/// Delete slots saved for a pause by app processes that are gone (`alive` says
/// whether a pid still runs): an app that quit or crashed while llama-server was
/// paused leaves a few GB behind.
fn prune_slots(dir: &Path, alive: impl Fn(u32) -> bool) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let pid = name
            .strip_prefix("gpu-pause-")
            .and_then(|r| r.strip_suffix(".bin"))
            .and_then(|p| p.parse::<u32>().ok());
        if let Some(pid) = pid
            && !alive(pid)
        {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// The port to start on: `want` if it is free, else any free one.
fn port_for(want: Option<u16>) -> Result<u16> {
    match want {
        Some(p) if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() => Ok(p),
        _ => free_port(),
    }
}

/// A llama-server that is already running, to use instead of starting one:
/// `LLAMA_CODE_SERVER_URL`, e.g. `http://127.0.0.1:8080` from `llama_code serve
/// --port 8080`. The GUI tests share one this way instead of loading the model
/// for every test. The app's own server settings don't apply to it.
pub fn external_url() -> Option<String> {
    std::env::var("LLAMA_CODE_SERVER_URL")
        .ok()
        .map(|u| u.trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
}

/// Poll `base`/health until the server answers, then read its /props.
/// `check` is called between polls and can give up (e.g. the process exited).
async fn wait_healthy(
    base: &str,
    mut check: impl FnMut() -> Result<()>,
) -> Result<(Option<u64>, bool)> {
    let client = reqwest::Client::new();
    let health = format!("{base}/health");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(900);
    loop {
        check()?;
        if tokio::time::Instant::now() > deadline {
            bail!("timed out waiting for llama-server to load the model");
        }
        if let Ok(resp) = client
            .get(&health)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            && resp.status().is_success()
        {
            return Ok(fetch_props(&client, base).await);
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
}

impl Server {
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Start llama-server and wait until the model is loaded. Output goes to `logs`.
    /// Cancelling `cancel` kills the server and returns an error at once.
    pub async fn start(
        spec: &ServerSpec,
        port: Option<u16>,
        logs: Logs,
        cancel: &CancellationToken,
        status: impl Fn(String),
    ) -> Result<Server> {
        let port = port_for(port)?;
        let mut cmd = Command::from(command(spec, port)?);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Its own process group: Ctrl+C in a terminal running the CLI stops
            // the agent, not the server in the middle of a request.
            .process_group(0)
            .kill_on_drop(true);
        // Make sure the server dies with us even if we exit without running destructors.
        // SIGKILL, not SIGTERM: llama-server handles SIGTERM itself and can hang once
        // its parent is gone, leaving the model loaded in VRAM.
        // SAFETY: prctl is async-signal-safe and only affects the child.
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }

        status(format!("Starting llama-server on port {port}"));
        let mut child = cmd.spawn().context("spawning llama-server")?;
        for stream in [
            child
                .stdout
                .take()
                .map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
            child
                .stderr
                .take()
                .map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let logs = logs.clone();
            tokio::spawn(async move {
                for_each_line(BufReader::new(stream), |line| push_log(&logs, line)).await;
            });
        }

        let mut server = Server {
            child,
            port,
            spec: spec.clone(),
            n_ctx: None,
            vision: false,
            logs,
        };

        status("Loading model ...".into());
        let base = server.base_url();
        let loaded = wait_healthy(&base, || {
            if let Some(exit) = server.child.try_wait()? {
                let tail = log_tail(&server.logs, 25).join("\n");
                bail!("llama-server exited ({exit}) while loading:\n{tail}");
            }
            Ok(())
        });
        let props = tokio::select! {
            r = loaded => r,
            _ = cancel.cancelled() => Err(anyhow::Error::new(Cancelled)),
        };
        match props {
            Ok((n_ctx, vision)) => {
                (server.n_ctx, server.vision) = (n_ctx, vision);
                status("Ready".into());
                Ok(server)
            }
            Err(e) => {
                server.stop().await;
                Err(e)
            }
        }
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
    }
}

fn log_tail(logs: &Logs, n: usize) -> Vec<String> {
    let l = logs.lock().unwrap();
    l.iter().rev().take(n).rev().cloned().collect()
}

/// The error a start returns when it was cancelled.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.is::<Cancelled>()
}

/// Shared handle that lazily (re)starts the server when the wanted spec changes.
#[derive(Default)]
pub struct ServerHandle {
    inner: tokio::sync::Mutex<Option<Server>>,
    /// Output of the running or loading server. Kept outside `inner`, which is held
    /// for the whole load, so the log can be read while a model loads.
    logs: Mutex<Option<Logs>>,
    /// Cancels the load in progress, if any (used by `stop`).
    loading: Mutex<Option<CancellationToken>>,
    /// The server [`ServerHandle::suspend`] stopped, to bring back as it was.
    suspended: Mutex<Option<Suspended>>,
}

/// A server stopped to free the GPU: started again with the same spec on the same
/// port, with its slot (the conversation's cache) restored from `slot`.
#[derive(Debug)]
struct Suspended {
    spec: ServerSpec,
    port: u16,
    /// File name in [`slots_dir`], if saving the slot worked.
    slot: Option<String>,
}

/// What happened to the app's llama-server while a tool paused it (GenerateImage),
/// for the app's status display.
#[derive(Debug, Clone, PartialEq)]
pub enum ServerChange {
    /// Stopped to free the GPU; comes back by itself.
    Paused,
    /// Loading again (llama-server's status line).
    Loading(String),
    /// Back and ready.
    Back { n_ctx: Option<u64> },
    /// Not brought back: the run was stopped (the next message starts it), or it
    /// failed to start (the error).
    Down(Option<String>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServerInfo {
    pub base_url: String,
    pub n_ctx: Option<u64>,
    pub model: PathBuf,
    /// The loaded model accepts images.
    pub vision: bool,
}

impl ServerInfo {
    /// Where a run on this server sends its requests.
    pub fn target(&self) -> crate::llama::client::Target {
        let least_effort = crate::models::gguf::cached_info(&self.model).and_then(|i| i.least_effort);
        crate::llama::client::Target {
            endpoint: crate::llama::client::Endpoint {
                least_effort,
                ..crate::llama::client::Endpoint::llama(&self.base_url)
            },
            n_ctx: self.n_ctx,
            vision: self.vision,
            name: model_alias(&self.model),
        }
    }
}

impl ServerHandle {
    /// Return the running server for `spec`, starting it (and stopping any other)
    /// if needed. Cancelling `cancel` abandons the wait and kills a server that is
    /// still loading; the error then satisfies [`is_cancelled`].
    pub async fn ensure(
        &self,
        spec: &ServerSpec,
        cancel: &CancellationToken,
        status: impl Fn(String),
    ) -> Result<ServerInfo> {
        if let Some(base_url) = external_url() {
            status(format!("Connecting to llama-server at {base_url}"));
            let (n_ctx, vision) = tokio::select! {
                r = wait_healthy(&base_url, || Ok(())) => r?,
                _ = cancel.cancelled() => return Err(anyhow::Error::new(Cancelled)),
            };
            status("Ready".into());
            return Ok(ServerInfo {
                base_url,
                n_ctx,
                model: spec.model.clone(),
                vision,
            });
        }
        let mut guard = tokio::select! {
            g = self.inner.lock() => g,
            _ = cancel.cancelled() => return Err(anyhow::Error::new(Cancelled)),
        };
        if let Some(s) = guard.as_mut()
            && s.is_alive()
            && &s.spec == spec
        {
            return Ok(ServerInfo {
                base_url: s.base_url(),
                n_ctx: s.n_ctx,
                model: s.spec.model.clone(),
                vision: s.vision,
            });
        }
        if let Some(old) = guard.take() {
            status("Stopping previous llama-server".into());
            old.stop().await;
        }
        // Coming back from a pause for the same model: the same port (the run
        // in progress keeps using its URL) and the saved slot.
        let resumed = {
            let mut slot = self.suspended.lock().unwrap();
            match slot.take() {
                Some(s) if &s.spec == spec => Some(s),
                Some(s) => {
                    remove_slot(s.slot.as_deref());
                    None
                }
                None => None,
            }
        };
        let logs: Logs = Default::default();
        *self.logs.lock().unwrap() = Some(logs.clone());
        let load = cancel.child_token();
        *self.loading.lock().unwrap() = Some(load.clone());
        let started = Server::start(spec, resumed.as_ref().map(|r| r.port), logs, &load, &status).await;
        *self.loading.lock().unwrap() = None;
        let s = match started {
            Ok(s) => s,
            Err(e) => {
                // Cancelled while loading: the next start still restores it.
                if let Some(r) = resumed {
                    *self.suspended.lock().unwrap() = Some(r);
                }
                return Err(e);
            }
        };
        if let Some(file) = resumed.and_then(|r| r.slot) {
            status("Restoring the conversation's cache".into());
            match slot_action(&s.base_url(), "restore", &file).await {
                Ok(v) => push_log(&s.logs, format!("llama_code: restored slot 0 from {file}: {v}")),
                Err(e) => push_log(&s.logs, format!("llama_code: restoring slot 0 from {file} failed: {e:#}")),
            }
            remove_slot(Some(&file));
        }
        let info = ServerInfo {
            base_url: s.base_url(),
            n_ctx: s.n_ctx,
            model: s.spec.model.clone(),
            vision: s.vision,
        };
        *guard = Some(s);
        Ok(info)
    }

    /// Free the GPU for something else (GenerateImage): save the slot to disk and
    /// stop the server. The next [`ensure`](Self::ensure) for the same spec (or
    /// [`resume`](Self::resume)) brings it back on the same port with that slot.
    /// `false` when there was nothing to stop (none running, or an external one,
    /// which isn't the app's to stop).
    pub async fn suspend(&self) -> bool {
        if external_url().is_some() {
            return false;
        }
        if let Some(c) = self.loading.lock().unwrap().take() {
            c.cancel();
        }
        let mut guard = self.inner.lock().await;
        let Some(mut s) = guard.take() else {
            return false;
        };
        if !s.is_alive() {
            return false;
        }
        let file = format!("gpu-pause-{}.bin", std::process::id());
        let slot = match slot_action(&s.base_url(), "save", &file).await {
            Ok(v) => {
                push_log(&s.logs, format!("llama_code: saved slot 0 to {file}: {v}"));
                Some(file)
            }
            Err(e) => {
                push_log(&s.logs, format!("llama_code: saving slot 0 failed: {e:#}"));
                remove_slot(Some(&file));
                None
            }
        };
        let (spec, port) = (s.spec.clone(), s.port);
        // Waits until it has exited, so its VRAM is free.
        s.stop().await;
        if let Some(old) = self.suspended.lock().unwrap().replace(Suspended { spec, port, slot }) {
            remove_slot(old.slot.as_deref());
        }
        true
    }

    /// Bring back the server [`suspend`](Self::suspend) stopped. `None` if there
    /// was none (e.g. another model was chosen meanwhile and started already).
    pub async fn resume(&self, cancel: &CancellationToken, status: impl Fn(String)) -> Result<Option<ServerInfo>> {
        let spec = match self.suspended.lock().unwrap().as_ref() {
            Some(s) => s.spec.clone(),
            None => return Ok(None),
        };
        self.ensure(&spec, cancel, status).await.map(Some)
    }

    /// A server of the app's is running or loading (a paused one isn't).
    pub fn busy(&self) -> bool {
        self.loading.lock().unwrap().is_some() || self.inner.try_lock().map_or(true, |g| g.is_some())
    }

    /// Stop the server, cancelling a load in progress.
    pub async fn stop(&self) {
        if let Some(c) = self.loading.lock().unwrap().take() {
            c.cancel();
        }
        if let Some(s) = self.inner.lock().await.take() {
            s.stop().await;
        }
    }

    /// The last `n` lines of output of the running or loading server.
    pub fn logs(&self, n: usize) -> Vec<String> {
        match self.logs.lock().unwrap().as_ref() {
            Some(l) => log_tail(l, n),
            None => Vec::new(),
        }
    }
}

/// Save or restore slot 0 (`action`) to or from `file` in [`slots_dir`].
async fn slot_action(base: &str, action: &str, file: &str) -> Result<serde_json::Value> {
    let resp = reqwest::Client::new()
        .post(format!("{base}/slots/0?action={action}"))
        .json(&serde_json::json!({ "filename": file }))
        // A long conversation's state is a few GB.
        .timeout(Duration::from_secs(300))
        .send()
        .await?;
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.unwrap_or_default();
    if !status.is_success() {
        bail!("{status}: {}", body.pointer("/error/message").and_then(|m| m.as_str()).unwrap_or(""));
    }
    Ok(body)
}

fn remove_slot(file: Option<&str>) {
    if let Some(f) = file.filter(|f| !f.contains('/')) {
        let _ = std::fs::remove_file(slots_dir().join(f));
    }
}

/// Context size and vision support reported by /props.
async fn fetch_props(client: &reqwest::Client, base: &str) -> (Option<u64>, bool) {
    let Some(v): Option<serde_json::Value> = async {
        client
            .get(format!("{base}/props"))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .ok()?
            .json()
            .await
            .ok()
    }
    .await
    else {
        return (None, false);
    };
    let n_ctx = v
        .pointer("/default_generation_settings/n_ctx")
        .and_then(|x| x.as_u64())
        .or_else(|| v.get("n_ctx").and_then(|x| x.as_u64()));
    let vision = v
        .pointer("/modalities/vision")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    (n_ctx, vision)
}

pub fn model_alias(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "local".into())
}

#[cfg(test)]
mod tests {
    fn split_args(extra: &str) -> Result<Vec<String>> {
        split_command(extra).map(|(_, args)| args)
    }

    use super::*;

    /// A llama-server stand-in that logs forever and never becomes healthy.
    fn stuck_server(dir: &Path) -> ServerSpec {
        use std::os::unix::fs::PermissionsExt;
        let bin = dir.join("llama-server");
        std::fs::write(&bin, "#!/bin/sh\nwhile true; do echo loading >&2; sleep 0.1; done\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"").unwrap();
        ServerSpec {
            binary: bin,
            model,
            ctx_size: 1024,
            n_gpu_layers: 0,
            extra_args: String::new(),
            mmproj: None,
            mmproj_on_cpu: false,
            image_min_tokens: None,
            image_max_tokens: None,
            mtp: false,
            kv_cache: None,
        }
    }

    #[tokio::test]
    async fn loading_can_be_cancelled_and_logs_read_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let spec = stuck_server(dir.path());
        let handle = Arc::new(ServerHandle::default());
        let cancel = CancellationToken::new();
        let task = {
            let (handle, cancel, spec) = (handle.clone(), cancel.clone(), spec.clone());
            tokio::spawn(async move { handle.ensure(&spec, &cancel, |_| {}).await })
        };
        // The log fills while `ensure` holds the server lock.
        let t = std::time::Instant::now();
        while !handle.logs(5).iter().any(|l| l == "loading") {
            assert!(t.elapsed() < Duration::from_secs(5), "no log lines during load");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        cancel.cancel();
        let r = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("ensure returns soon after cancel")
            .unwrap();
        assert!(is_cancelled(&r.unwrap_err()));

        // `stop` cancels a load too, and the handle can start again afterwards.
        let task = {
            let (handle, spec) = (handle.clone(), spec.clone());
            tokio::spawn(async move { handle.ensure(&spec, &CancellationToken::new(), |_| {}).await })
        };
        tokio::time::sleep(Duration::from_millis(300)).await;
        tokio::time::timeout(Duration::from_secs(2), handle.stop())
            .await
            .expect("stop doesn't wait for the load");
        let r = tokio::time::timeout(Duration::from_secs(2), task).await.unwrap().unwrap();
        assert!(is_cancelled(&r.unwrap_err()));
    }

    /// A llama-server stand-in (Python) that loads at once and saves and restores
    /// slots, writing what it was asked to `calls.log` next to it.
    fn slot_server(dir: &Path) -> ServerSpec {
        use std::os::unix::fs::PermissionsExt;
        let mut spec = stuck_server(dir);
        std::fs::write(
            &spec.binary,
            r#"#!/usr/bin/env python3
import sys, os, json, http.server
a = sys.argv[1:]
port = int(a[a.index('--port') + 1])
slots = a[a.index('--slot-save-path') + 1]
log = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), 'calls.log')
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def reply(self, code, body):
        b = json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.reply(200, {'status': 'ok'} if self.path == '/health' else {'default_generation_settings': {'n_ctx': 4096}})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        action = self.path.split('action=')[1]
        f = os.path.join(slots, req['filename'])
        if action == 'save':
            open(f, 'w').write('state')
        with open(log, 'a') as l:
            l.write(f"{action} {req['filename']} {port}\n")
        if os.path.exists(f):
            self.reply(200, {'id_slot': 0, 'n_tokens': 5})
        else:
            self.reply(400, {'error': {'message': 'no such file'}})
http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()
"#,
        )
        .unwrap();
        std::fs::set_permissions(&spec.binary, std::fs::Permissions::from_mode(0o755)).unwrap();
        spec.ctx_size = 4096;
        spec
    }

    #[tokio::test]
    async fn a_paused_server_comes_back_on_its_port_with_its_slot() {
        let dir = tempfile::tempdir().unwrap();
        let spec = slot_server(dir.path());
        let handle = ServerHandle::default();
        let cancel = CancellationToken::new();
        assert!(!handle.suspend().await, "nothing to pause yet");
        let first = handle.ensure(&spec, &cancel, |_| {}).await.unwrap();
        assert!(handle.suspend().await);
        let health = format!("{}/health", first.base_url);
        assert!(reqwest::get(&health).await.is_err(), "stopped while paused");
        let back = handle.resume(&cancel, |_| {}).await.unwrap().expect("resumed");
        assert_eq!(back.base_url, first.base_url, "same port");
        assert!(reqwest::get(&health).await.unwrap().status().is_success());
        let calls = std::fs::read_to_string(dir.path().join("calls.log")).unwrap();
        let file = format!("gpu-pause-{}.bin", std::process::id());
        let port = first.base_url.rsplit(':').next().unwrap();
        assert_eq!(calls, format!("save {file} {port}\nrestore {file} {port}\n"));
        assert!(!slots_dir().join(&file).exists(), "slot file removed after the restore");
        assert!(handle.logs(50).iter().any(|l| l.starts_with("llama_code: restored slot 0")));
        // Nothing left to resume.
        assert!(handle.resume(&cancel, |_| {}).await.unwrap().is_none());
        handle.stop().await;
    }

    #[test]
    fn slots_of_gone_processes_are_pruned() {
        let dir = tempfile::tempdir().unwrap();
        for f in ["gpu-pause-10.bin", "gpu-pause-20.bin", "mine.bin", "gpu-pause-x.bin"] {
            std::fs::write(dir.path().join(f), b"s").unwrap();
        }
        prune_slots(dir.path(), |pid| pid == 20);
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        left.sort();
        assert_eq!(left, ["gpu-pause-20.bin", "gpu-pause-x.bin", "mine.bin"]);
    }

    #[test]
    fn tuning_args_for_context_kv_cache_and_mtp() {
        let dir = tempfile::tempdir().unwrap();
        let mut spec = stuck_server(dir.path());
        let args = |spec: &ServerSpec, extra: &str| tuning_args(spec, &split_args(extra).unwrap()).join(" ");
        assert_eq!(args(&spec, ""), "-c 1024 -np 1");
        spec.ctx_size = 0;
        assert_eq!(args(&spec, ""), "-fitc 16384 -np 1");
        assert_eq!(args(&spec, "-fitc 8192"), "-np 1");
        assert_eq!(args(&spec, "-c 4096"), "-np 1");
        assert_eq!(args(&spec, "--ctx-size=4096 -np 2"), "");
        assert_eq!(args(&spec, "--parallel=4"), "-fitc 16384");
        spec.ctx_size = 32768;
        spec.mtp = true;
        spec.kv_cache = Some("q8_0".into());
        assert_eq!(
            args(&spec, ""),
            "-c 32768 -np 1 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-ubatch 64"
        );
        // The user's own flags win; the draft batch size only goes with MTP drafting.
        assert_eq!(
            args(&spec, "--spec-type ngram-mod -ctv f16"),
            "-c 32768 -np 1 -ctk q8_0"
        );
        assert_eq!(
            args(&spec, "--spec-draft-n-ubatch 128"),
            "-c 32768 -np 1 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp"
        );
        spec.kv_cache = Some("f16".into());
        spec.mtp = false;
        assert_eq!(args(&spec, ""), "-c 32768 -np 1");
    }

    #[test]
    fn prompt_cache_is_a_third_of_the_ram() {
        let mem = |gib: u64| format!("MemTotal:       {} kB\nMemFree:        1000 kB\n", gib * 1024 * 1024);
        assert_eq!(cache_ram_mib(&mem(62)), Some(62 * 1024 / 3));
        assert_eq!(cache_ram_mib(&mem(16)), Some(8 * 1024), "at least llama.cpp's default");
        assert_eq!(cache_ram_mib(&mem(256)), Some(32 * 1024));
        assert_eq!(cache_ram_mib("nothing here"), None);
    }

    #[test]
    fn extra_args_keep_quoted_words_together() {
        assert_eq!(
            split_args(r#"-ub 128 --chat-template-kwargs '{"enable_thinking": false}'"#).unwrap(),
            vec![
                "-ub",
                "128",
                "--chat-template-kwargs",
                r#"{"enable_thinking": false}"#
            ]
        );
        assert_eq!(split_args("  ").unwrap(), Vec::<String>::new());
        assert!(split_args("--foo 'unterminated").is_err());
    }

    #[test]
    fn extra_args_start_with_environment_variables() {
        let (env, args) = split_command("GGML_OP_OFFLOAD_MIN_BATCH=384 _X1='a b' -ub 2048 --foo=bar NOT=env").unwrap();
        assert_eq!(
            env,
            vec![("GGML_OP_OFFLOAD_MIN_BATCH".into(), "384".into()), ("_X1".into(), "a b".into())]
        );
        assert_eq!(args, vec!["-ub", "2048", "--foo=bar", "NOT=env"], "only leading words are variables");
        assert_eq!(split_args("A=1 -ub 64").unwrap(), vec!["-ub", "64"]);
        // Not variable names: a flag, a leading digit, an empty name.
        for word in ["--fit=on", "1X=2", "=3"] {
            assert_eq!(split_command(word).unwrap().0, vec![], "{word}");
        }

        let dir = tempfile::tempdir().unwrap();
        let mut spec = stuck_server(dir.path());
        // (A slot folder given, so the app's own isn't touched.)
        spec.extra_args = format!("GGML_OP_OFFLOAD_MIN_BATCH=384 --slot-save-path {} -ub 2048", dir.path().display());
        let cmd = command(&spec, 8080).unwrap();
        let envs: Vec<_> = cmd.get_envs().map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned()))).collect();
        assert!(envs.contains(&("GGML_OP_OFFLOAD_MIN_BATCH".into(), Some("384".into()))));
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(!args.iter().any(|a| a.contains("GGML")), "{args:?}");
        assert!(args.ends_with(&["-ub".into(), "2048".into()]), "{args:?}");
    }

    #[tokio::test]
    async fn log_reader_survives_invalid_utf8() {
        let input: &[u8] = b"first\nbad \xff\xfe bytes\r\nlast without newline";
        let mut lines = Vec::new();
        for_each_line(input, |l| lines.push(l)).await;
        assert_eq!(
            lines,
            vec![
                "first",
                "bad \u{fffd}\u{fffd} bytes",
                "last without newline"
            ]
        );
    }

    #[test]
    fn qwen_vision_gets_more_image_tokens() {
        assert_eq!(image_min_tokens(Some("qwen35"), ""), Some(1024));
        assert_eq!(image_min_tokens(Some("qwen2vl"), "-ub 128"), Some(1024));
        assert_eq!(
            image_min_tokens(Some("qwen35"), "--image-min-tokens 512"),
            None
        );
        assert_eq!(image_min_tokens(Some("gemma3"), ""), None);
        assert_eq!(image_min_tokens(None, ""), None);
    }
}

/// A model server of the app's own that GenerateImage may pause to free the GPU.
#[derive(Clone)]
pub enum Pausable {
    Llama(Arc<ServerHandle>),
    Strata(Arc<crate::strata::server::StrataHandle>),
}

impl Pausable {
    /// Its name in status lines.
    pub fn name(&self) -> &'static str {
        match self {
            Pausable::Llama(_) => "llama-server",
            Pausable::Strata(_) => "Strata",
        }
    }

    /// Stop it to free the GPU; `false` when nothing was running.
    pub async fn suspend(&self) -> bool {
        match self {
            Pausable::Llama(s) => s.suspend().await,
            Pausable::Strata(s) => s.suspend().await,
        }
    }

    /// Bring back what [`suspend`](Self::suspend) stopped.
    pub async fn resume(&self, cancel: &CancellationToken, status: impl Fn(String)) -> Result<Option<ServerInfo>> {
        match self {
            Pausable::Llama(s) => s.resume(cancel, status).await,
            Pausable::Strata(s) => s.resume(cancel, status).await,
        }
    }
}
