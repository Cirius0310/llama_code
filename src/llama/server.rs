//! Spawns and supervises a `llama-server` subprocess.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use crate::config::Config;

const LOG_LINES: usize = 400;

pub struct Server {
    child: Child,
    pub port: u16,
    pub spec: ServerSpec,
    pub n_ctx: Option<u64>,
    pub logs: Arc<Mutex<VecDeque<String>>>,
}

/// Everything that determines whether a running server can be reused.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerSpec {
    pub binary: PathBuf,
    pub model: PathBuf,
    pub ctx_size: u32,
    pub n_gpu_layers: i32,
    pub extra_args: String,
}

impl ServerSpec {
    pub fn from_config(binary: PathBuf, cfg: &Config) -> Option<Self> {
        Some(Self {
            binary,
            model: cfg.model_path.clone()?,
            ctx_size: cfg.ctx_size,
            n_gpu_layers: cfg.n_gpu_layers,
            extra_args: cfg.extra_args.clone(),
        })
    }
}

fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

fn push_log(logs: &Arc<Mutex<VecDeque<String>>>, line: String) {
    let mut l = logs.lock().unwrap();
    if l.len() >= LOG_LINES {
        l.pop_front();
    }
    l.push_back(line);
}

impl Server {
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn log_tail(&self, n: usize) -> Vec<String> {
        let l = self.logs.lock().unwrap();
        l.iter().rev().take(n).rev().cloned().collect()
    }

    /// Start llama-server and wait until the model is loaded.
    pub async fn start(spec: &ServerSpec, status: impl Fn(String)) -> Result<Server> {
        if !spec.binary.is_file() {
            bail!("llama-server binary not found at {}", spec.binary.display());
        }
        if !spec.model.is_file() {
            bail!("model file not found: {}", spec.model.display());
        }
        let port = free_port()?;
        let mut cmd = Command::new(&spec.binary);
        cmd.arg("-m")
            .arg(&spec.model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["-c", &spec.ctx_size.to_string()])
            .arg("--jinja")
            .args(["--alias", &model_alias(&spec.model)]);
        // A negative value leaves -ngl unset so llama.cpp fits the model to free VRAM
        // itself (--fit), offloading MoE experts / layers to the CPU as needed.
        if spec.n_gpu_layers >= 0 {
            cmd.args(["-ngl", &spec.n_gpu_layers.to_string()]);
        }
        cmd.args(spec.extra_args.split_whitespace());
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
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
        let logs = Arc::new(Mutex::new(VecDeque::new()));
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
                let mut lines = BufReader::new(stream).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_log(&logs, line);
                }
            });
        }

        let mut server = Server {
            child,
            port,
            spec: spec.clone(),
            n_ctx: None,
            logs,
        };

        let client = reqwest::Client::new();
        let health = format!("{}/health", server.base_url());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(900);
        status("Loading model ...".into());
        loop {
            if let Some(exit) = server.child.try_wait()? {
                let tail = server.log_tail(25).join("\n");
                bail!("llama-server exited ({exit}) while loading:\n{tail}");
            }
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
                break;
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
        server.n_ctx = fetch_n_ctx(&client, &server.base_url()).await;
        status("Ready".into());
        Ok(server)
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
    }
}

/// Shared handle that lazily (re)starts the server when the wanted spec changes.
#[derive(Default)]
pub struct ServerHandle {
    inner: tokio::sync::Mutex<Option<Server>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServerInfo {
    pub base_url: String,
    pub n_ctx: Option<u64>,
    pub model: PathBuf,
}

impl ServerHandle {
    pub async fn ensure(&self, spec: &ServerSpec, status: impl Fn(String)) -> Result<ServerInfo> {
        let mut guard = self.inner.lock().await;
        if let Some(s) = guard.as_mut()
            && s.is_alive()
            && &s.spec == spec
        {
            return Ok(ServerInfo {
                base_url: s.base_url(),
                n_ctx: s.n_ctx,
                model: s.spec.model.clone(),
            });
        }
        if let Some(old) = guard.take() {
            status("Stopping previous llama-server".into());
            old.stop().await;
        }
        let s = Server::start(spec, status).await?;
        let info = ServerInfo {
            base_url: s.base_url(),
            n_ctx: s.n_ctx,
            model: s.spec.model.clone(),
        };
        *guard = Some(s);
        Ok(info)
    }

    pub async fn stop(&self) {
        if let Some(s) = self.inner.lock().await.take() {
            s.stop().await;
        }
    }

    pub async fn logs(&self, n: usize) -> Vec<String> {
        match self.inner.lock().await.as_ref() {
            Some(s) => s.log_tail(n),
            None => Vec::new(),
        }
    }
}

async fn fetch_n_ctx(client: &reqwest::Client, base: &str) -> Option<u64> {
    let v: serde_json::Value = client
        .get(format!("{base}/props"))
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    v.pointer("/default_generation_settings/n_ctx")
        .and_then(|x| x.as_u64())
        .or_else(|| v.get("n_ctx").and_then(|x| x.as_u64()))
}

pub fn model_alias(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "local".into())
}
