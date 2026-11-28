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

/// Split user-supplied extra arguments like a shell would (quotes group words).
pub fn split_args(extra: &str) -> Result<Vec<String>> {
    shlex::split(extra).with_context(|| format!("invalid quoting in extra arguments: {extra}"))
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
    let extra = split_args(&spec.extra_args)?;
    cmd.args(tuning_args(spec, &extra));
    // Reuse cached chunks after an edit in the middle of the prompt (e.g. old tool
    // outputs cleared) instead of reprocessing everything after it. llama-server
    // turns this off by itself where it can't work (multimodal, hybrid models).
    if !extra.iter().any(|a| a == "--cache-reuse") {
        cmd.args(["--cache-reuse", "256"]);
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
        logs: Logs,
        cancel: &CancellationToken,
        status: impl Fn(String),
    ) -> Result<Server> {
        let port = free_port()?;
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
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServerInfo {
    pub base_url: String,
    pub n_ctx: Option<u64>,
    pub model: PathBuf,
    /// The loaded model accepts images.
    pub vision: bool,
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
        let logs: Logs = Default::default();
        *self.logs.lock().unwrap() = Some(logs.clone());
        let load = cancel.child_token();
        *self.loading.lock().unwrap() = Some(load.clone());
        let started = Server::start(spec, logs, &load, status).await;
        *self.loading.lock().unwrap() = None;
        let s = started?;
        let info = ServerInfo {
            base_url: s.base_url(),
            n_ctx: s.n_ctx,
            model: s.spec.model.clone(),
            vision: s.vision,
        };
        *guard = Some(s);
        Ok(info)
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
