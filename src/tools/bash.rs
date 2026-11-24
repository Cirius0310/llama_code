//! Bash tool with a persistent working directory.

use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use super::{ToolContext, ToolOutput};

const CWD_MARKER: &str = "__LLAMA_CODE_CWD__";
const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const MAX_TIMEOUT_MS: u64 = 600_000;

fn kill_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        // SAFETY: plain libc call; negative pid targets the process group we created.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
}

pub async fn run(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
        return ToolOutput::err("Missing `command`");
    };
    let timeout_ms = args
        .get("timeout_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_TIMEOUT_MS)
        .clamp(1000, MAX_TIMEOUT_MS);
    let cwd = {
        let c = ctx.cwd.lock().unwrap().clone();
        if c.is_dir() { c } else { ctx.project.clone() }
    };

    // Merge stderr into stdout and report the final working directory.
    let script = format!(
        "exec 2>&1\n{command}\n__lc_status=$?\nprintf '\\n{CWD_MARKER}%s\\n' \"$PWD\"\nexit $__lc_status\n"
    );
    let mut cmd = Command::new("bash");
    cmd.arg("-c")
        .arg(script)
        .current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("TERM", "dumb")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat")
        .process_group(0)
        .kill_on_drop(true);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ToolOutput::err(format!("Failed to start bash: {e}")),
    };
    let pid = child.id();
    let mut stdout = child.stdout.take().unwrap();
    let reader = tokio::spawn(async move {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf).await;
        buf
    });

    let (status, note) = tokio::select! {
        s = child.wait() => (s.ok(), None),
        _ = tokio::time::sleep(Duration::from_millis(timeout_ms)) => {
            kill_group(pid);
            let _ = child.wait().await;
            (None, Some(format!("Command timed out after {} s and was killed.", timeout_ms / 1000)))
        }
        _ = ctx.cancel.cancelled() => {
            kill_group(pid);
            let _ = child.wait().await;
            (None, Some("Command interrupted by user.".to_string()))
        }
    };
    // Background children may still hold the pipe open; don't wait forever.
    let raw = match tokio::time::timeout(Duration::from_secs(2), reader).await {
        Ok(Ok(b)) => b,
        _ => {
            kill_group(pid);
            Vec::new()
        }
    };
    let mut text = String::from_utf8_lossy(&raw).to_string();

    if let Some(idx) = text.rfind(CWD_MARKER) {
        let new_cwd = text[idx + CWD_MARKER.len()..].trim().to_string();
        text.truncate(idx);
        if !new_cwd.is_empty() {
            *ctx.cwd.lock().unwrap() = new_cwd.into();
        }
    }
    let text = text.trim_end().to_string();

    let code = status.and_then(|s| s.code());
    let mut out = if text.is_empty() {
        "(no output)".to_string()
    } else {
        text
    };
    if let Some(n) = note {
        out.push_str(&format!("\n{n}"));
        return ToolOutput::err(out);
    }
    match code {
        Some(0) => ToolOutput::ok(out),
        Some(c) => ToolOutput::err(format!("{out}\n[exit code {c}]")),
        None => ToolOutput::err(format!("{out}\n[terminated by signal]")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn runs_and_persists_cwd() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let ctx = ToolContext::new(dir.path().to_path_buf());
        let out = run(&json!({"command":"cd sub && echo hi"}), &ctx).await;
        assert!(!out.is_error);
        assert_eq!(out.content, "hi");
        let out = run(&json!({"command":"basename \"$PWD\""}), &ctx).await;
        assert_eq!(out.content, "sub");
    }

    #[tokio::test]
    async fn reports_exit_code_and_stderr() {
        let ctx = ToolContext::new(std::env::temp_dir());
        let out = run(&json!({"command":"echo oops >&2; exit 3"}), &ctx).await;
        assert!(out.is_error);
        assert!(out.content.contains("oops"));
        assert!(out.content.contains("exit code 3"));
    }

    #[tokio::test]
    async fn times_out() {
        let ctx = ToolContext::new(std::env::temp_dir());
        let start = std::time::Instant::now();
        let out = run(&json!({"command":"sleep 30","timeout_ms":1000}), &ctx).await;
        assert!(out.is_error);
        assert!(out.content.contains("timed out"));
        assert!(start.elapsed() < Duration::from_secs(10));
    }
}
