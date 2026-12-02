//! Running Strata's Control: its `strata` CLI with JSON or JSON lines out, in an
//! environment of the app's own (the folders in [`super`]'s module docs).

use std::ffi::OsString;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use super::Control;

/// Variables of the user's environment that would point Control's Python elsewhere
/// (or at another Strata's data, feed or key). Every process the app starts from
/// Control goes without them: the CLI, setup and the tool server.
pub const REMOVED: &[&str] = &[
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "STRATA_PYTHON",
    "STRATA_NATIVE_PYTHON",
    "STRATA_API_KEY",
    "STRATA_DATA_DIR",
    "STRATA_UPDATE_FEED",
];

/// The environment Control runs in: its folders under [`super::root`], nothing from
/// the user's Python.
pub fn env_vars(c: &Control) -> Vec<(&'static str, OsString)> {
    let p = |p: std::path::PathBuf| p.into_os_string();
    let mut vars = vec![
        ("XDG_CONFIG_HOME", p(super::xdg_dir("config"))),
        ("XDG_DATA_HOME", p(super::xdg_dir("data"))),
        ("XDG_STATE_HOME", p(super::xdg_dir("state"))),
        ("XDG_CACHE_HOME", p(super::xdg_dir("cache"))),
        ("XDG_DOCUMENTS_DIR", p(super::xdg_dir("documents"))),
        ("STRATA_DOCUMENTS_DIR", p(super::xdg_dir("documents"))),
        ("STRATA_COMPONENTS_DIR", p(super::components_dir())),
        ("STRATA_INSTALL_DIR", p(super::install_dir())),
        ("STRATA_SETTINGS_FILE", p(super::settings_file())),
        ("STRATA_CONTROL_DIR", c.dir.clone().into_os_string()),
        ("PYTHONNOUSERSITE", "1".into()),
        ("PYTHONUTF8", "1".into()),
        ("PYTHONUNBUFFERED", "1".into()),
        ("PYTHONIOENCODING", "utf-8".into()),
    ];
    if super::release_overridden() {
        vars.push(("STRATA_UPDATE_FEED", super::release_url().into()));
    }
    vars
}

/// The `strata` command of `c` with `args`. `acquire` lets it download (an install or
/// update the user asked for); every other command runs with downloads forbidden, as
/// in Strata's own app. It runs in a process group of its own, so stopping it stops
/// everything it started.
pub fn command(c: &Control, args: &[&str], acquire: bool) -> Command {
    let mut cmd = Command::new(c.launcher());
    cmd.args(args).current_dir(&c.dir);
    for k in REMOVED {
        cmd.env_remove(k);
    }
    for (k, v) in env_vars(c) {
        cmd.env(k, v);
    }
    if acquire {
        cmd.env_remove("STRATA_NO_ACQUIRE");
        // A long download ends with the app, even when the app is killed.
        cmd.env("STRATA_EXIT_WITH_PARENT", "1");
    } else {
        cmd.env("STRATA_NO_ACQUIRE", "1");
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .process_group(0);
    cmd
}

/// Stop `child` and everything in its process group.
pub fn stop_group(child: &Child) {
    if let Some(pid) = child.id() {
        // SAFETY: kill(2) on our own child's process group.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGTERM);
        }
    }
}

/// Control's message in a JSON answer: `error` as text or `{code, message}`.
pub fn error_message(v: &Value) -> Option<String> {
    let e = v.get("error")?;
    let msg = match e {
        Value::String(s) => s.clone(),
        Value::Object(_) => e.get("message")?.as_str()?.to_string(),
        _ => return None,
    };
    let hint = v.get("hint").or_else(|| e.get("hint")).and_then(Value::as_str);
    Some(match hint {
        Some(h) if !h.is_empty() => format!("{msg} {h}"),
        _ => msg,
    })
}

/// The last JSON object Control printed (its answer); diagnostics go to stderr, but a
/// stray line before the answer is tolerated.
pub fn last_object(stdout: &str) -> Option<Value> {
    if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(stdout.trim()) {
        return Some(v);
    }
    stdout
        .lines()
        .rev()
        .filter(|l| l.trim_start().starts_with('{'))
        .find_map(|l| serde_json::from_str::<Value>(l.trim()).ok().filter(Value::is_object))
}

/// The last meaningful line of stderr, for an error message.
fn last_line(stderr: &str) -> Option<String> {
    stderr
        .lines()
        .map(str::trim)
        .rfind(|l| !l.is_empty())
        .map(String::from)
}

/// Turn an answer into a result: `ok: false` is an error with Control's message.
fn answer(v: Option<Value>, code: Option<i32>, stderr: &str) -> Result<Value> {
    match v {
        Some(v) if v.get("ok").and_then(Value::as_bool) == Some(false) => {
            bail!("{}", error_message(&v).or_else(|| last_line(stderr)).unwrap_or_else(|| "Strata failed".into()))
        }
        Some(v) if code == Some(0) || v.get("ok").and_then(Value::as_bool) == Some(true) => Ok(v),
        Some(v) => bail!(
            "{}",
            error_message(&v)
                .or_else(|| last_line(stderr))
                .unwrap_or_else(|| format!("Strata exited with {}", code.map_or("a signal".into(), |c| c.to_string())))
        ),
        None => bail!(
            "{}",
            last_line(stderr).unwrap_or_else(|| format!(
                "Strata gave no answer (exit {})",
                code.map_or("by a signal".into(), |c| c.to_string())
            ))
        ),
    }
}

/// Run a command to its end within `timeout`; returns (exit code, stdout, stderr).
pub async fn output_of(mut cmd: Command, timeout: Duration) -> Result<(Option<i32>, String, String)> {
    let mut child = cmd.spawn().map_err(|e| anyhow!("couldn't start Strata's Control: {e}"))?;
    let mut out = child.stdout.take().expect("piped");
    let mut err = child.stderr.take().expect("piped");
    let done = {
        let read = async {
            let (mut o, mut e) = (Vec::new(), Vec::new());
            let _ = tokio::join!(out.read_to_end(&mut o), err.read_to_end(&mut e));
            let status = child.wait().await;
            (status, o, e)
        };
        tokio::time::timeout(timeout, read).await
    };
    match done {
        Ok((status, o, e)) => Ok((
            status?.code(),
            String::from_utf8_lossy(&o).into_owned(),
            String::from_utf8_lossy(&e).into_owned(),
        )),
        Err(_) => {
            stop_group(&child);
            bail!("Strata's Control didn't answer within {} s", timeout.as_secs())
        }
    }
}

/// Run `strata args…` (downloads forbidden) and return what it printed on stdout.
pub async fn text(c: &Control, args: &[&str], timeout: Duration) -> Result<String> {
    let (code, out, err) = output_of(command(c, args, false), timeout).await?;
    if code != Some(0) {
        bail!("{}", last_line(&err).unwrap_or_else(|| format!("Strata exited with {code:?}")));
    }
    Ok(out)
}

/// Run `strata args…` (downloads forbidden; the args ask for `--output json`) and
/// return its answer.
pub async fn json(c: &Control, args: &[&str], timeout: Duration) -> Result<Value> {
    json_with(c, args, false, timeout).await
}

/// [`json`], allowed to reach the network when `acquire` (an update check).
pub async fn json_with(c: &Control, args: &[&str], acquire: bool, timeout: Duration) -> Result<Value> {
    let (code, out, err) = output_of(command(c, args, acquire), timeout).await?;
    answer(last_object(&out), code, &err)
}

/// What a long Control command reports while it runs (`--output jsonl`), and what
/// the app's own install steps report the same way.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A step starts: "Downloading engine 0.1.69 linux-x86_64-cuda-cuda13 (593 MB)".
    Phase(String),
    /// Bytes of a download.
    Progress { label: String, done: u64, total: u64 },
    /// A line for the setup log (Control's stderr, warnings).
    Log(String),
}

/// One line of `--output jsonl`: an event, or `None` for the answer and other lines.
pub fn parse_event(v: &Value) -> Option<Event> {
    let kind = v.get("event")?.as_str()?;
    let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    Some(match kind {
        "progress" => Event::Progress {
            label: text("label"),
            done: v.get("done").or_else(|| v.get("done_bytes")).and_then(Value::as_u64).unwrap_or(0),
            total: v.get("total").or_else(|| v.get("total_bytes")).and_then(Value::as_u64).unwrap_or(0),
        },
        "phase" | "step" | "ok" => {
            let m = text("message");
            Event::Phase(if m.is_empty() { text("title") } else { m })
        }
        "warning" => Event::Log(format!("Warning: {}", text("message"))),
        "error" => Event::Log(format!("Error: {}", text("message"))),
        _ => Event::Log(v.to_string()),
    })
}

/// Run a long `strata args…` that prints JSON lines (`--output jsonl`), reporting its
/// events, and return its answer (the last line that is no event). Stopped, with
/// everything it started, when `cancel` fires.
pub async fn jsonl(
    c: &Control,
    args: &[&str],
    acquire: bool,
    mut on_event: impl FnMut(Event),
    cancel: &CancellationToken,
) -> Result<Value> {
    let mut child = command(c, args, acquire)
        .spawn()
        .map_err(|e| anyhow!("couldn't start Strata's Control: {e}"))?;
    let mut out = BufReader::new(child.stdout.take().expect("piped")).lines();
    let mut err = BufReader::new(child.stderr.take().expect("piped")).lines();
    let mut result = None;
    let mut tail: Vec<String> = Vec::new();
    let (mut out_open, mut err_open) = (true, true);
    while out_open || err_open {
        tokio::select! {
            line = out.next_line(), if out_open => match line {
                Ok(Some(line)) => match serde_json::from_str::<Value>(line.trim()) {
                    Ok(v) if v.is_object() => match parse_event(&v) {
                        Some(e) => on_event(e),
                        None => result = Some(v),
                    },
                    _ if !line.trim().is_empty() => on_event(Event::Log(line)),
                    _ => {}
                },
                _ => out_open = false,
            },
            line = err.next_line(), if err_open => match line {
                Ok(Some(line)) => {
                    if !line.trim().is_empty() {
                        tail.push(line.clone());
                        if tail.len() > 20 {
                            tail.remove(0);
                        }
                        on_event(Event::Log(line));
                    }
                }
                _ => err_open = false,
            },
            _ = cancel.cancelled() => {
                stop_group(&child);
                let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                bail!("cancelled");
            }
        }
    }
    let status = child.wait().await?;
    answer(result, status.code(), &tail.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn events_as_strata_prints_them() {
        let phase = json!({"schema_version": 1, "event": "phase", "phase": "download",
            "message": "Downloading engine 0.1.69 linux-x86_64-cuda-cuda13 (593 MB)", "component": "engine"});
        assert_eq!(parse_event(&phase), Some(Event::Phase("Downloading engine 0.1.69 linux-x86_64-cuda-cuda13 (593 MB)".into())));
        let progress = json!({"schema_version": 1, "event": "progress", "phase": "download", "component": "engine",
            "label": "engine 0.1.69 linux-x86_64-cuda-cuda13", "done": 16793600, "total": 593430761, "percent": 2});
        assert_eq!(
            parse_event(&progress),
            Some(Event::Progress { label: "engine 0.1.69 linux-x86_64-cuda-cuda13".into(), done: 16793600, total: 593430761 })
        );
        // setup.py's own names (`--output jsonl` of a model install).
        let setup = json!({"schema_version": 1, "event": "progress", "label": "Q2_0 shard 1", "done_bytes": 5, "total_bytes": 10});
        assert_eq!(parse_event(&setup), Some(Event::Progress { label: "Q2_0 shard 1".into(), done: 5, total: 10 }));
        let step = json!({"schema_version": 1, "event": "step", "n": 2, "title": "Downloading the model"});
        assert_eq!(parse_event(&step), Some(Event::Phase("Downloading the model".into())));
        assert_eq!(parse_event(&json!({"schema_version": 1, "ok": true})), None);
    }

    #[test]
    fn answers_and_errors() {
        let ok = answer(Some(json!({"ok": true, "x": 1})), Some(0), "").unwrap();
        assert_eq!(ok["x"], 1);
        let e = answer(Some(json!({"ok": false, "error": {"code": 5, "message": "No engine for this PC was found."}})), Some(5), "")
            .unwrap_err();
        assert_eq!(e.to_string(), "No engine for this PC was found.");
        let e = answer(Some(json!({"ok": false, "error": "the feed is older than one already accepted"})), Some(3), "").unwrap_err();
        assert_eq!(e.to_string(), "the feed is older than one already accepted");
        let e = answer(None, Some(1), "Traceback…\nValueError: bad\n\n").unwrap_err();
        assert_eq!(e.to_string(), "ValueError: bad");
        // An answer without `ok` counts by the exit code.
        assert!(answer(Some(json!({"usable": true})), Some(0), "").is_ok());
        assert!(answer(Some(json!({"usable": true})), Some(2), "boom").is_err());
    }

    #[test]
    fn answer_after_stray_lines() {
        let out = "note: something\n{\"ok\": true, \"a\": 2}\n";
        assert_eq!(last_object(out).unwrap()["a"], 2);
        assert_eq!(last_object("{\n \"ok\": true\n}\n").unwrap()["ok"], true);
        assert_eq!(last_object("nothing"), None);
    }

    #[test]
    fn environment_keeps_strata_in_the_apps_folders() {
        let c = Control { dir: "/x/control/0.1.70".into(), version: "0.1.70".into() };
        let vars: std::collections::HashMap<_, _> = env_vars(&c).into_iter().collect();
        let root = super::super::root();
        for k in ["XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "STRATA_COMPONENTS_DIR",
            "STRATA_INSTALL_DIR", "STRATA_SETTINGS_FILE", "STRATA_DOCUMENTS_DIR"] {
            assert!(std::path::Path::new(&vars[k]).starts_with(&root), "{k} outside {}", root.display());
        }
        assert_eq!(vars["STRATA_CONTROL_DIR"], OsString::from("/x/control/0.1.70"));
    }
}
