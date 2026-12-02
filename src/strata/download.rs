//! Downloading and setting up a model with Strata's own setup: `setup.py` with the
//! arguments of Strata's install plan and `--output jsonl`, the interface Strata
//! documents for programs that install a model for their user. Downloads resume when
//! started again.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use super::catalog::Plan;
use super::control::{self, Event};

/// How setup's run ended, from its `error` and `done` lines.
#[derive(Debug, Default, PartialEq)]
pub struct Outcome {
    pub error: Option<String>,
    pub exit_code: Option<i64>,
    /// The run config setup wrote (`strata-<id>.json`).
    pub run_config: Option<PathBuf>,
}

impl Outcome {
    /// Take in one line of setup's JSON output; returns the event to show, if any.
    pub fn take(&mut self, v: &Value) -> Option<Event> {
        match v.get("event").and_then(Value::as_str)? {
            "done" => {
                self.exit_code = v.get("exit_code").and_then(Value::as_i64);
                self.run_config = v.get("run_config").and_then(Value::as_str).map(PathBuf::from);
                None
            }
            "error" => {
                let msg = v.get("message").and_then(Value::as_str).unwrap_or("Strata's setup failed");
                let msg = match v.get("hint").and_then(Value::as_str) {
                    Some(h) if !h.is_empty() => format!("{msg} {h}"),
                    _ => msg.to_string(),
                };
                self.exit_code = v.get("exit_code").and_then(Value::as_i64).or(self.exit_code);
                self.error = Some(msg.clone());
                Some(Event::Log(format!("Error: {msg}")))
            }
            _ => control::parse_event(v),
        }
    }
}

/// Download and set up the model of `plan` into `data_dir`, reporting setup's steps
/// and downloads. Returns the run config setup wrote. Takes [`super::LOCK`].
pub async fn install(
    plan: &Plan,
    data_dir: &Path,
    mut on: impl FnMut(Event),
    cancel: &CancellationToken,
) -> Result<Option<PathBuf>> {
    let _lock = super::LOCK.lock().await;
    let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed"))?;
    super::catalog::share_data_dir(data_dir)?;
    std::fs::create_dir_all(data_dir).with_context(|| format!("couldn't make {}", data_dir.display()))?;
    std::fs::create_dir_all(super::install_dir())?;
    let mut cmd = Command::new(super::mcp::python(&c));
    cmd.arg(c.dir.join("setup.py"))
        .args(&plan.args)
        .arg("--data-dir")
        .arg(data_dir)
        .args(["--output", "jsonl"])
        .current_dir(&c.dir);
    for k in ["PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV", "STRATA_API_KEY", "STRATA_DATA_DIR", "STRATA_NO_ACQUIRE"] {
        cmd.env_remove(k);
    }
    for (k, v) in control::env_vars(&c) {
        cmd.env(k, v);
    }
    // The installer's own mode (no pip, compiler or engine fetch), allowed to download
    // this model's files because the user asked for them; it ends with the app.
    cmd.env("STRATA_CONTROL_INSTALL", "1")
        .env("STRATA_EXIT_WITH_PARENT", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .process_group(0);
    let mut child = cmd.spawn().context("couldn't start Strata's setup")?;
    let mut out = BufReader::new(child.stdout.take().expect("piped")).lines();
    // setup's own text (with download bars) goes to stderr: only its last lines are
    // kept, for an error without a message.
    let mut err = BufReader::new(child.stderr.take().expect("piped"));
    let mut outcome = Outcome::default();
    let mut tail: Vec<String> = Vec::new();
    let (mut out_open, mut err_open) = (true, true);
    let mut buf = Vec::new();
    while out_open || err_open {
        tokio::select! {
            line = out.next_line(), if out_open => match line {
                Ok(Some(line)) => {
                    if let Ok(v) = serde_json::from_str::<Value>(line.trim())
                        && let Some(e) = outcome.take(&v)
                    {
                        on(e);
                    }
                }
                _ => out_open = false,
            },
            n = err.read_until(b'\n', &mut buf), if err_open => match n {
                Ok(0) | Err(_) => err_open = false,
                Ok(_) => {
                    let text = String::from_utf8_lossy(&buf);
                    for part in text.split(['\r', '\n']).map(str::trim).filter(|l| !l.is_empty()) {
                        tail.push(part.to_string());
                    }
                    if tail.len() > 20 {
                        tail.drain(..tail.len() - 20);
                    }
                    buf.clear();
                }
            },
            _ = cancel.cancelled() => {
                control::stop_group(&child);
                let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                bail!("cancelled");
            }
        }
    }
    let status = child.wait().await?;
    if let Some(e) = outcome.error {
        bail!("{e}");
    }
    if !status.success() || outcome.exit_code.is_some_and(|c| c != 0) {
        let last = tail.last().cloned().unwrap_or_default();
        bail!("Strata's setup stopped (exit {}){}", status.code().map_or("by a signal".into(), |c| c.to_string()),
            if last.is_empty() { String::new() } else { format!(": {last}") });
    }
    Ok(outcome.run_config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn setup_lines() {
        let mut o = Outcome::default();
        assert_eq!(
            o.take(&json!({"schema_version": 1, "event": "step", "n": 5, "title": "downloading Inkling-2-Mini SQ-15"})),
            Some(Event::Phase("downloading Inkling-2-Mini SQ-15".into()))
        );
        assert_eq!(
            o.take(&json!({"schema_version": 1, "event": "progress", "label": "Inkling-2-Mini-SQ-15.strata", "done_bytes": 206569472u64, "total_bytes": 14348316672u64})),
            Some(Event::Progress { label: "Inkling-2-Mini-SQ-15.strata".into(), done: 206569472, total: 14348316672 })
        );
        assert_eq!(o.take(&json!({"event": "done", "exit_code": 0, "run_config": "/x/strata-inkling-2-mini-sq-15.json"})), None);
        assert_eq!(o.run_config.as_deref(), Some(Path::new("/x/strata-inkling-2-mini-sq-15.json")));
        assert_eq!(o.exit_code, Some(0));
        let mut o = Outcome::default();
        let e = o.take(&json!({"event": "error", "message": "not enough free disk space", "hint": "Free 10 GB.", "exit_code": 3, "kind": "no_space"}));
        assert_eq!(e, Some(Event::Log("Error: not enough free disk space Free 10 GB.".into())));
        assert_eq!(o.error.as_deref(), Some("not enough free disk space Free 10 GB."));
        assert_eq!(o.exit_code, Some(3));
    }
}
