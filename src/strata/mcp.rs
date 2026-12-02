//! Strata's own tool server (`tools/strata_mcp.py` in Control), which Strata's desktop
//! app also uses for its model catalog, install plans and removals: MCP (JSON-RPC 2.0,
//! one message per line) over its stdin and stdout. A server is started for each
//! question and stopped after it (it starts in a fraction of a second).

use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use super::Control;

/// The protocol revision asked for (Strata answers this one and two older ones).
const PROTOCOL: &str = "2025-06-18";

pub struct Mcp {
    _child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    next: u64,
}

/// The Python of a Control bundle.
pub fn python(c: &Control) -> std::path::PathBuf {
    c.dir.join("python").join("bin").join("python3")
}

impl Mcp {
    /// Start Control's tool server in the app's folders, in the installer's mode
    /// (Strata's desktop app runs it the same way): it may read Strata's files and
    /// the computer's hardware, and downloads nothing itself.
    pub async fn start(c: &Control) -> Result<Mcp> {
        let mut cmd = Command::new(python(c));
        cmd.arg(c.dir.join("tools").join("strata_mcp.py"))
            .arg("--root")
            .arg(super::install_dir())
            .arg("--src")
            .arg(&c.dir)
            .current_dir(&c.dir);
        for k in ["PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV", "STRATA_API_KEY", "STRATA_DATA_DIR"] {
            cmd.env_remove(k);
        }
        for (k, v) in super::control::env_vars(c) {
            cmd.env(k, v);
        }
        cmd.env("STRATA_NO_ACQUIRE", "1")
            .env("STRATA_CONTROL_INSTALL", "1")
            .env("STRATA_NO_DEFAULT_PORT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        std::fs::create_dir_all(super::install_dir())?;
        let mut child = cmd.spawn().context("couldn't start Strata's tools")?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = BufReader::new(child.stdout.take().expect("piped")).lines();
        let mut mcp = Mcp { _child: child, stdin, stdout, next: 1 };
        mcp.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": { "name": "llama_code", "version": env!("CARGO_PKG_VERSION") },
            }),
            Duration::from_secs(60),
        )
        .await?;
        mcp.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })).await?;
        Ok(mcp)
    }

    async fn send(&mut self, msg: &Value) -> Result<()> {
        let mut line = msg.to_string();
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    /// Send a request and wait for its answer's `result`.
    async fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next;
        self.next += 1;
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })).await?;
        let wait = async {
            loop {
                let line = self
                    .stdout
                    .next_line()
                    .await?
                    .ok_or_else(|| anyhow!("Strata's tools stopped answering"))?;
                let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
                if msg.get("id").and_then(Value::as_u64) != Some(id) {
                    continue;
                }
                if let Some(e) = msg.get("error") {
                    bail!("{}", e.get("message").and_then(Value::as_str).unwrap_or("Strata's tools refused the request"));
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
        };
        tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| anyhow!("Strata's tools didn't answer within {} s", timeout.as_secs()))?
    }

    /// Call the tool `name` and return its structured answer. A tool error is an error
    /// with its text.
    pub async fn call(&mut self, name: &str, args: Value, timeout: Duration) -> Result<Value> {
        let r = self
            .request("tools/call", json!({ "name": name, "arguments": args }), timeout)
            .await?;
        tool_result(&r)
    }
}

/// A `tools/call` result: its `structuredContent` (or the JSON in its text), or the
/// error it reports.
pub fn tool_result(r: &Value) -> Result<Value> {
    let text = r
        .get("content")
        .and_then(Value::as_array)
        .and_then(|c| c.iter().find_map(|p| p.get("text").and_then(Value::as_str)))
        .unwrap_or_default();
    if r.get("isError").and_then(Value::as_bool) == Some(true) {
        let msg = serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(String::from))
            .unwrap_or_else(|| text.trim().to_string());
        bail!("{}", if msg.is_empty() { "Strata's tools refused the request".into() } else { msg });
    }
    if let Some(s) = r.get("structuredContent").filter(|s| s.is_object()) {
        return Ok(s.clone());
    }
    serde_json::from_str(text).map_err(|_| anyhow!("Strata's tools gave an answer the app can't read"))
}

/// Start Control's tool server, call one tool, stop it.
pub async fn call_once(name: &str, args: Value, timeout: Duration) -> Result<Value> {
    let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed"))?;
    let mut mcp = Mcp::start(&c).await?;
    mcp.call(name, args, timeout).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_results() {
        let ok = json!({"content": [{"type": "text", "text": "{\"a\": 1}"}], "isError": false, "structuredContent": {"a": 2}});
        assert_eq!(tool_result(&ok).unwrap()["a"], 2, "structured content first");
        let text_only = json!({"content": [{"type": "text", "text": "{\"a\": 1}"}]});
        assert_eq!(tool_result(&text_only).unwrap()["a"], 1);
        let err = json!({"content": [{"type": "text", "text": "unknown family foo; the families: qwen"}], "isError": true});
        assert_eq!(tool_result(&err).unwrap_err().to_string(), "unknown family foo; the families: qwen");
        let err_json = json!({"content": [{"type": "text", "text": "{\"error\": \"Stop the model first.\"}"}], "isError": true});
        assert_eq!(tool_result(&err_json).unwrap_err().to_string(), "Stop the model first.");
    }
}
