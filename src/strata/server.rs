//! Serving an installed Strata model: `strata serve --config <run config> --output
//! jsonl`, a foreground server of the app's own, like llama-server. It is started for
//! a run (its API is llama-server's: `/v1/chat/completions`, `/props`, `/health`),
//! stopped when another source or model takes over, and paused while GenerateImage
//! needs the GPU. Its engine runs in a process group of its own and ends by itself
//! within seconds when the server dies, so the server can be killed with the app.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Child;
use tokio_util::sync::CancellationToken;

use crate::llama::server::{Cancelled, Logs, ServerInfo, for_each_line};

const LOG_LINES: usize = 400;

/// What to serve: an installed model by Strata's id, and its run config.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataSpec {
    pub id: String,
    pub config: PathBuf,
}

impl StrataSpec {
    pub fn new(id: &str) -> Self {
        Self {
            id: id.to_string(),
            config: super::install_dir().join(format!("strata-{id}.json")),
        }
    }

    /// The Strata model chosen in the config, if any.
    pub fn from_config(cfg: &crate::config::Config) -> Option<Self> {
        cfg.strata.model.as_deref().map(Self::new)
    }
}

/// Where a run on the Strata server `info` (serving `id`) sends its requests.
pub fn target(info: &ServerInfo, id: &str) -> crate::llama::client::Target {
    crate::llama::client::Target {
        endpoint: crate::llama::client::Endpoint::strata(&info.base_url, id),
        n_ctx: info.n_ctx,
        vision: info.vision,
        name: super::catalog::title(id),
    }
}

fn push(logs: &Logs, line: String) {
    let mut l = logs.lock().unwrap();
    if l.len() >= LOG_LINES {
        l.pop_front();
    }
    l.push_back(line);
}

fn tail(logs: &Logs, n: usize) -> Vec<String> {
    let l = logs.lock().unwrap();
    l.iter().rev().take(n).rev().cloned().collect()
}

fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// A port to listen on: `wanted` if it is free (a resumed server keeps its URL).
fn port_for(wanted: Option<u16>) -> Result<u16> {
    if let Some(p) = wanted
        && std::net::TcpListener::bind(("127.0.0.1", p)).is_ok()
    {
        return Ok(p);
    }
    free_port()
}

/// A status line from the server's output while it starts: Strata's own lines
/// ("[strata] starting the engine: reading the model's weights ...").
pub fn status_line(line: &str) -> Option<String> {
    let t = line.trim();
    let t = t.strip_prefix("[strata]").map(str::trim).unwrap_or(t);
    if t.is_empty() || t.starts_with('{') || t.starts_with("open http") {
        return None;
    }
    let mut c = t.chars();
    let first = c.next()?.to_uppercase().collect::<String>() + c.as_str();
    Some(if first.chars().count() > 120 {
        first.chars().take(117).collect::<String>() + "…"
    } else {
        first
    })
}

/// What the running model is: its context window and whether it reads images
/// (`/props`, as llama-server reports them).
pub fn parse_props(v: &Value) -> (Option<u64>, bool) {
    let n_ctx = v
        .get("default_generation_settings")
        .and_then(|d| d.get("n_ctx"))
        .and_then(Value::as_u64)
        .filter(|n| *n > 0);
    let vision = v
        .get("modalities")
        .and_then(|m| m.get("vision"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    (n_ctx, vision)
}

struct Running {
    child: Child,
    port: u16,
    spec: StrataSpec,
    n_ctx: Option<u64>,
    vision: bool,
}

impl Running {
    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn info(&self) -> ServerInfo {
        ServerInfo {
            base_url: self.base_url(),
            n_ctx: self.n_ctx,
            model: self.spec.config.clone(),
            vision: self.vision,
        }
    }

    /// Start `strata serve` for `spec` and wait until it reports ready. Cancelling
    /// `cancel` stops it and returns an error at once.
    async fn start(
        spec: &StrataSpec,
        port: Option<u16>,
        logs: Logs,
        cancel: &CancellationToken,
        status: &impl Fn(String),
    ) -> Result<Running> {
        let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed. Install it in Settings → Strata."))?;
        if !spec.config.is_file() {
            bail!("The Strata model {} isn't installed. Download it on the Models page.", spec.id);
        }
        let port = port_for(port)?;
        let config = spec.config.display().to_string();
        let mut cmd = super::control::command(
            &c,
            &["serve", "--config", &config, "--port", &port.to_string(), "--output", "jsonl", "--shutdown-timeout", "15"],
            false,
        );
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        // The server dies with the app even when the app can't stop it; its engine
        // then ends by itself.
        // SAFETY: prctl is async-signal-safe and only affects the child.
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }
        status("Starting Strata".into());
        let mut child = cmd.spawn().context("couldn't start Strata")?;
        let (etx, mut erx) = tokio::sync::mpsc::unbounded_channel::<Value>();
        let out = child.stdout.take().expect("piped");
        tokio::spawn(async move {
            let mut lines = BufReader::new(out).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                    let _ = etx.send(v);
                }
            }
        });
        let (ltx, mut lrx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let err = child.stderr.take().expect("piped");
        let err_logs = logs.clone();
        tokio::spawn(async move {
            for_each_line(BufReader::new(err), |line| {
                push(&err_logs, line.clone());
                let _ = ltx.send(line);
            })
            .await;
        });
        let mut running = Running { child, port, spec: spec.clone(), n_ctx: None, vision: false };
        let ready: Result<()> = loop {
            tokio::select! {
                e = erx.recv() => match e {
                    Some(v) => match v.get("event").and_then(Value::as_str) {
                        Some("ready") => break Ok(()),
                        Some("failed") => {
                            // The output may still be arriving.
                            tokio::time::sleep(Duration::from_millis(300)).await;
                            break Err(anyhow!("Strata couldn't start the model:\n{}", tail(&logs, 15).join("\n")));
                        }
                        _ => {}
                    },
                    None => {
                        let code = running.child.wait().await.ok().and_then(|s| s.code());
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        break Err(anyhow!(
                            "Strata exited ({}) while starting the model:\n{}",
                            code.map_or("by a signal".into(), |c| format!("code {c}")),
                            tail(&logs, 15).join("\n")
                        ));
                    }
                },
                Some(line) = lrx.recv() => {
                    if let Some(s) = status_line(&line) {
                        status(s);
                    }
                }
                _ = cancel.cancelled() => break Err(anyhow::Error::new(Cancelled)),
            }
        };
        if let Err(e) = ready {
            running.stop().await;
            return Err(e);
        }
        let client = reqwest::Client::new();
        let base = running.base_url();
        if let Ok(r) = client.get(format!("{base}/props")).timeout(Duration::from_secs(10)).send().await
            && let Ok(v) = r.json::<Value>().await
        {
            (running.n_ctx, running.vision) = parse_props(&v);
        }
        status("Ready".into());
        Ok(running)
    }

    /// Stop the server: SIGTERM lets it drain and stop its engine; past 30 s it is
    /// killed. Waits until it has exited.
    async fn stop(mut self) {
        if let Some(pid) = self.child.id() {
            // SAFETY: kill(2) on our own child.
            unsafe {
                libc::kill(pid as i32, libc::SIGTERM);
            }
            if tokio::time::timeout(Duration::from_secs(30), self.child.wait()).await.is_err() {
                // SAFETY: as above; its process group is its own.
                unsafe {
                    libc::killpg(pid as i32, libc::SIGKILL);
                }
            }
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

/// The app's Strata server: started when a run needs it, one model at a time.
#[derive(Default)]
pub struct StrataHandle {
    inner: tokio::sync::Mutex<Option<Running>>,
    /// Output of the running or starting server (readable while it starts).
    logs: Mutex<Option<Logs>>,
    /// Cancels the start in progress (used by `stop`).
    loading: Mutex<Option<CancellationToken>>,
    /// The server [`StrataHandle::suspend`] stopped, and its port.
    suspended: Mutex<Option<(StrataSpec, u16)>>,
}

impl StrataHandle {
    /// The running server for `spec`, starting it (and stopping another) if needed.
    /// Cancelling `cancel` abandons the start; the error then satisfies
    /// [`crate::llama::server::is_cancelled`].
    pub async fn ensure(&self, spec: &StrataSpec, cancel: &CancellationToken, status: impl Fn(String)) -> Result<ServerInfo> {
        let mut guard = tokio::select! {
            g = self.inner.lock() => g,
            _ = cancel.cancelled() => return Err(anyhow::Error::new(Cancelled)),
        };
        if let Some(r) = guard.as_mut()
            && r.is_alive()
            && &r.spec == spec
        {
            return Ok(r.info());
        }
        if let Some(old) = guard.take() {
            status("Stopping the previous Strata model".into());
            old.stop().await;
        }
        let port = {
            let mut s = self.suspended.lock().unwrap();
            match s.take() {
                Some((sp, port)) if &sp == spec => Some(port),
                _ => None,
            }
        };
        let logs: Logs = Default::default();
        *self.logs.lock().unwrap() = Some(logs.clone());
        let load = cancel.child_token();
        *self.loading.lock().unwrap() = Some(load.clone());
        let started = Running::start(spec, port, logs, &load, &status).await;
        *self.loading.lock().unwrap() = None;
        let r = match started {
            Ok(r) => r,
            Err(e) => {
                if let Some(p) = port {
                    *self.suspended.lock().unwrap() = Some((spec.clone(), p));
                }
                return Err(e);
            }
        };
        let info = r.info();
        *guard = Some(r);
        Ok(info)
    }

    /// Free the GPU (GenerateImage): stop the server, to start again on the same
    /// port with [`resume`](Self::resume) or the next `ensure`. `false` when none ran.
    pub async fn suspend(&self) -> bool {
        if let Some(c) = self.loading.lock().unwrap().take() {
            c.cancel();
        }
        let mut guard = self.inner.lock().await;
        let Some(mut r) = guard.take() else { return false };
        if !r.is_alive() {
            return false;
        }
        let (spec, port) = (r.spec.clone(), r.port);
        r.stop().await;
        *self.suspended.lock().unwrap() = Some((spec, port));
        true
    }

    /// Bring back the server [`suspend`](Self::suspend) stopped (`None` if none).
    pub async fn resume(&self, cancel: &CancellationToken, status: impl Fn(String)) -> Result<Option<ServerInfo>> {
        let spec = match self.suspended.lock().unwrap().as_ref() {
            Some((s, _)) => s.clone(),
            None => return Ok(None),
        };
        self.ensure(&spec, cancel, status).await.map(Some)
    }

    /// Stop the server, cancelling a start in progress, and forget a paused one.
    pub async fn stop(&self) {
        if let Some(c) = self.loading.lock().unwrap().take() {
            c.cancel();
        }
        self.suspended.lock().unwrap().take();
        if let Some(r) = self.inner.lock().await.take() {
            r.stop().await;
        }
    }

    /// A server is running or starting.
    pub fn busy(&self) -> bool {
        self.loading.lock().unwrap().is_some() || self.inner.try_lock().map_or(true, |g| g.is_some())
    }

    /// The last `n` lines of the running or starting server's output.
    pub fn logs(&self, n: usize) -> Vec<String> {
        match self.logs.lock().unwrap().as_ref() {
            Some(l) => tail(l, n),
            None => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn status_lines_from_strata() {
        assert_eq!(
            status_line("[strata] starting the engine: reading the model's weights ...").as_deref(),
            Some("Starting the engine: reading the model's weights ...")
        );
        assert_eq!(
            status_line("loading the model (the first start takes a minute or two) ...").as_deref(),
            Some("Loading the model (the first start takes a minute or two) ...")
        );
        assert_eq!(status_line("       open http://127.0.0.1:18555/ in a browser to chat"), None);
        assert_eq!(status_line("   "), None);
        assert!(status_line(&"x".repeat(300)).unwrap().chars().count() <= 118);
    }

    #[test]
    fn props_as_strata_reports_them() {
        // Recorded from Inkling-2-Mini SQ-15 on Strata 0.2.23.
        let v = json!({"default_generation_settings": {"n_ctx": 32768, "params": {"temperature": 1.0, "n_predict": -1}},
            "total_slots": 1, "model_alias": "inkling-2-mini-sq-15", "modalities": {"vision": true},
            "build_info": "Strata strata-inkling-0.1.71"});
        assert_eq!(parse_props(&v), (Some(32768), true));
        assert_eq!(parse_props(&json!({})), (None, false));
    }

    #[test]
    fn spec_of_an_installed_model() {
        let s = StrataSpec::new("inkling-2-mini-sq-15");
        assert!(s.config.ends_with("install/strata-inkling-2-mini-sq-15.json"));
    }
}
