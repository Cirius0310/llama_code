//! Running the app's ComfyUI: started for an image and stopped right after, so its
//! GPU memory is free again before llama-server comes back.

use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tokio::io::BufReader;
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use super::{base_dir, checkout_dir, python};
use crate::llama::server::{Logs, for_each_line};

const LOG_LINES: usize = 400;

/// Output of the last ComfyUI the app started (Settings → Images shows it).
static LOGS: Mutex<Option<Logs>> = Mutex::new(None);

pub fn logs(n: usize) -> Vec<String> {
    let Some(l) = LOGS.lock().unwrap().clone() else {
        return Vec::new();
    };
    let l = l.lock().unwrap();
    l.iter().rev().take(n).rev().cloned().collect()
}

fn push(logs: &Logs, line: String) {
    let mut l = logs.lock().unwrap();
    if l.len() >= LOG_LINES {
        l.pop_front();
    }
    l.push_back(line);
}

pub struct Comfy {
    child: Child,
    pub url: String,
}

fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

impl Comfy {
    /// Start ComfyUI and wait until it answers. Cancelling kills it.
    pub async fn start(cancel: &CancellationToken) -> Result<Comfy> {
        let port = free_port()?;
        let base = base_dir();
        std::fs::create_dir_all(&base)?;
        let mut cmd = Command::new(python());
        cmd.arg(checkout_dir().join("main.py"))
            .args(["--listen", "127.0.0.1", "--port", &port.to_string()])
            .arg("--base-directory")
            .arg(&base)
            .args(["--disable-auto-launch", "--disable-all-custom-nodes"])
            .current_dir(checkout_dir())
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        // SAFETY: prctl is async-signal-safe and only affects the child: ComfyUI
        // dies with the app, so it can't hold the GPU after a crash.
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }
        let mut child = cmd.spawn().context("starting ComfyUI")?;
        let logs: Logs = Default::default();
        *LOGS.lock().unwrap() = Some(logs.clone());
        for stream in [
            child.stdout.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
            child.stderr.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let logs = logs.clone();
            tokio::spawn(async move {
                for_each_line(BufReader::new(stream), |line| push(&logs, line)).await;
            });
        }
        let mut comfy = Comfy {
            child,
            url: format!("http://127.0.0.1:{port}"),
        };
        let ready = tokio::select! {
            r = comfy.wait_ready() => r,
            _ = cancel.cancelled() => Err(anyhow::Error::new(crate::llama::server::Cancelled)),
        };
        match ready {
            Ok(()) => Ok(comfy),
            Err(e) => {
                comfy.stop().await;
                Err(e)
            }
        }
    }

    async fn wait_ready(&mut self) -> Result<()> {
        let client = reqwest::Client::new();
        let url = format!("{}/system_stats", self.url);
        // The first start after an install compiles Python files and sets up its database.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(300);
        loop {
            if let Some(exit) = self.child.try_wait()? {
                let tail = logs(25).join("\n");
                bail!("ComfyUI exited ({exit}) while starting:\n{tail}");
            }
            if tokio::time::Instant::now() > deadline {
                bail!("ComfyUI didn't start within 5 minutes");
            }
            if let Ok(r) = client.get(&url).timeout(Duration::from_secs(2)).send().await
                && r.status().is_success()
            {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }

    /// Kill ComfyUI and wait until it is gone, so its GPU memory is free.
    pub async fn stop(mut self) {
        // The id is gone once the child has been waited for.
        let pid = self.child.id();
        if let Some(pid) = pid {
            // SAFETY: plain libc call on the process group we created.
            unsafe {
                libc::killpg(pid as i32, libc::SIGKILL);
            }
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
        if let Some(pid) = pid {
            wait_gpu_released(pid).await;
        }
    }
}

/// Wait (up to 10 s) until the driver no longer lists `pid` as using the GPU.
async fn wait_gpu_released(pid: u32) {
    for _ in 0..50 {
        let out = Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid", "--format=csv,noheader"])
            .output()
            .await;
        let Ok(out) = out else { return };
        let text = String::from_utf8_lossy(&out.stdout);
        if !text.lines().any(|l| l.trim() == pid.to_string()) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}
