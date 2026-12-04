//! Bash tool with a persistent working directory.

use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use super::tasks::{Task, TaskStatus, registry};
use crate::pty::{Pty, Secret, Settled, Waiting};
use super::{ToolContext, ToolOutput};

const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const MAX_TIMEOUT_MS: u64 = 600_000;
/// Told to the model when a foreground command left processes running.
const KILLED_CHILDREN_NOTE: &str = "[Note: processes this command left running in the background (e.g. started with `&`) were stopped when it finished, so they are no longer running. To keep a server or watcher running, start it in its own Bash call with run_in_background: true and without `&`.]";

/// Told to the model, in the task's output, when a background task's shell finished
/// but left processes running.
const KILLED_TASK_CHILDREN_NOTE: &str = "[Note: processes this task left running in the background (e.g. started with `&`) were stopped when it finished. To keep a server or watcher running, make it the task's own command, without `&`.]";

pub(crate) fn kill_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        // SAFETY: plain libc call; negative pid targets the process group we created.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
}

/// Whether a process the shell started is still running in its group (`pgid`, the
/// shell's pid) after the shell itself ended, e.g. `(server >/dev/null 2>&1 &)`,
/// which doesn't keep the output pipe open. Ended processes that only wait to be
/// reaped (zombies) don't count. Processes that left the group (`setsid`) aren't seen.
fn group_still_running(pgid: Option<u32>) -> bool {
    let Some(pgid) = pgid else { return false };
    // SAFETY: plain libc call; signal 0 only asks whether the group has members.
    if unsafe { libc::kill(-(pgid as i32), 0) } != 0 {
        return false;
    }
    let pgid = pgid.to_string();
    let Ok(procs) = std::fs::read_dir("/proc") else { return true };
    procs.flatten().any(|entry| {
        std::fs::read_to_string(entry.path().join("stat")).is_ok_and(|stat| {
            // `pid (comm) state ppid pgrp …`; comm may hold spaces and parentheses.
            stat.rsplit_once(')').is_some_and(|(_, rest)| {
                let mut fields = rest.split_whitespace();
                let state = fields.next();
                state != Some("Z") && fields.nth(1) == Some(pgid.as_str())
            })
        })
    })
}

/// Environment variable that hands the script to bash (see [`shell`]).
const SCRIPT_VAR: &str = "__LLAMA_CODE_SCRIPT";

/// Bash running `script`. The script goes in an environment variable, not in the
/// arguments, so it isn't in the shell's command line: there `pkill -f wine` or
/// `ps aux | grep wine` in a command would find the shell running that very
/// command (models killed their own shell that way, losing the rest of the
/// command and its output). The shell unsets the variable before running it, so
/// the commands don't inherit it.
pub(crate) fn shell_base(script: String, cwd: &std::path::Path) -> Command {
    let mut cmd = Command::new("bash");
    cmd.arg("-c")
        .arg(format!("eval \"unset {SCRIPT_VAR}; ${SCRIPT_VAR}\""))
        .env(SCRIPT_VAR, script)
        .current_dir(cwd)
        .kill_on_drop(true);
    cmd
}

/// [`shell_base`] for the model's commands: no input, output in a pipe.
fn shell(script: String, cwd: &std::path::Path) -> Command {
    let mut cmd = shell_base(script, cwd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        // The script sends stderr to stdout itself (`exec 2>&1`).
        .stderr(Stdio::null())
        .env("TERM", "dumb")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat")
        .process_group(0);
    cmd
}

/// Copy the command's output into the task as it arrives.
fn collect(mut stdout: tokio::process::ChildStdout, task: Arc<Task>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut buf = vec![0u8; 16 * 1024];
        while let Ok(n) = stdout.read(&mut buf).await {
            if n == 0 {
                break;
            }
            task.append(&buf[..n]);
        }
    })
}

fn title_of(args: &Value, command: &str) -> String {
    args.get("description")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| command.lines().next().unwrap_or("").trim().to_string())
}

pub async fn run(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
        return ToolOutput::err("Missing `command`");
    };
    let cwd = {
        let c = ctx.cwd.lock().unwrap().clone();
        if c.is_dir() { c } else { ctx.project.clone() }
    };
    let background = args
        .get("run_in_background")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if background {
        return run_background(args, command, &cwd, ctx);
    }
    let timeout_ms = timeout_of(args);
    if args.get("interactive").and_then(|v| v.as_bool()).unwrap_or(false) {
        return match crate::pty::spawn(command, ctx, &title_of(args, command), true) {
            Ok(pty) => answer(&pty, Duration::from_millis(timeout_ms), ctx).await,
            Err(e) => ToolOutput::err(format!("Failed to start bash: {e}")),
        };
    }

    // Merge stderr into stdout. The final working directory goes to a file of its
    // own (written on exit, also after `exit` or a `set -e` failure), so nothing the
    // command prints can be mistaken for it.
    let cwd_file = std::env::temp_dir().join(format!("llama-code-cwd-{}", uuid::Uuid::new_v4()));
    let script = format!(
        "trap 'printf %s \"$PWD\" > \"$__LLAMA_CODE_CWD_FILE\" 2>/dev/null' EXIT\nexec 2>&1\n{command}\n"
    );
    let mut cmd = shell(script, &cwd);
    cmd.env("__LLAMA_CODE_CWD_FILE", &cwd_file);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ToolOutput::err(format!("Failed to start bash: {e}")),
    };
    let task = registry().start(&ctx.owner, &title_of(args, command), command, false);
    let pid = child.id();
    task.set_pgid(pid);
    let reader = collect(child.stdout.take().unwrap(), task.clone());

    let (status, note, how) = tokio::select! {
        s = child.wait() => (s.ok(), None, None),
        _ = tokio::time::sleep(Duration::from_millis(timeout_ms)) => {
            kill_group(pid);
            let _ = child.wait().await;
            (None, Some(format!("Command timed out after {} s and was killed.", timeout_ms / 1000)), Some(TaskStatus::Failed))
        }
        _ = ctx.cancel.cancelled() => {
            kill_group(pid);
            let _ = child.wait().await;
            (None, Some("Command interrupted by user.".to_string()), Some(TaskStatus::Stopped))
        }
        _ = task.stop.cancelled() => {
            kill_group(pid);
            let _ = child.wait().await;
            (None, Some("Command stopped by the user.".to_string()), Some(TaskStatus::Stopped))
        }
    };
    // Background children may still hold the pipe open; don't wait forever.
    let mut killed_children = false;
    let mut reader = reader;
    if tokio::time::timeout(Duration::from_secs(2), &mut reader).await.is_err() {
        kill_group(pid);
        killed_children = note.is_none();
        // A process that left our group may still hold the pipe: stop reading it.
        reader.abort();
    } else if note.is_none() && group_still_running(pid) {
        // Left running without the output pipe, e.g. `(server >/dev/null 2>&1 &)`.
        kill_group(pid);
        killed_children = true;
    }
    if let Ok(new_cwd) = std::fs::read_to_string(&cwd_file) {
        let new_cwd = std::path::PathBuf::from(new_cwd.trim_end_matches('\n'));
        if new_cwd.is_dir() {
            *ctx.cwd.lock().unwrap() = new_cwd;
        }
    }
    let _ = std::fs::remove_file(&cwd_file);
    let text = String::from_utf8_lossy(&task.raw_output())
        .trim_end()
        .to_string();
    task.set_output(&text);

    let code = status.and_then(|s| s.code());
    let signal = status.and_then(|s| std::os::unix::process::ExitStatusExt::signal(&s));
    task.finish(
        how.unwrap_or(if code == Some(0) { TaskStatus::Done } else { TaskStatus::Failed }),
        code,
    );
    let mut out = if text.is_empty() {
        "(no output)".to_string()
    } else {
        text
    };
    if killed_children {
        out.push_str(&format!("\n{KILLED_CHILDREN_NOTE}"));
    }
    if let Some(n) = note {
        out.push_str(&format!("\n{n}"));
        return ToolOutput::err(out);
    }
    match code {
        Some(0) => ToolOutput::ok(out),
        Some(c) => ToolOutput::err(format!("{out}\n[exit code {c}]")),
        None => ToolOutput::err(format!("{out}\n[terminated by {}]", signal_name(signal))),
    }
}

fn timeout_of(args: &Value) -> u64 {
    args.get("timeout_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_TIMEOUT_MS)
        .clamp(1000, MAX_TIMEOUT_MS)
}

/// Wait until an interactive command (Bash `interactive`) ends or wants input,
/// and tell the model what it printed meanwhile and what it can do next.
async fn answer(pty: &Arc<Pty>, timeout: Duration, ctx: &ToolContext) -> ToolOutput {
    let id = pty.task.id.clone();
    let interrupted = || async {
        pty.task.mark_notified();
        pty.task.request_stop();
        let _ = tokio::time::timeout(Duration::from_secs(5), pty.wait_end()).await;
        ToolOutput::err(format!("{}\nCommand interrupted by user.", pty.report()).trim_start().to_string())
    };
    let settled = loop {
        let Some(s) = pty.settle(timeout, &ctx.cancel).await else {
            return interrupted().await;
        };
        // A password prompt waits for the user (the app's password card): what
        // they type goes to the command, and the model only sees what follows.
        if s != Settled::Waiting(Waiting::Password) || !ctx.user_types_secrets || pty.secret_state() == Secret::Skipped {
            break s;
        }
        pty.ask_secret();
        tokio::select! {
            _ = pty.secret_answered() => {}
            _ = pty.wait_end() => {}
            _ = ctx.cancel.cancelled() => {
                pty.skip_secret();
                return interrupted().await;
            }
        }
        if pty.secret_state() == Secret::Skipped {
            break s;
        }
    };
    let screen = pty.report();
    let screen = if screen.trim().is_empty() { "(no output yet)".to_string() } else { screen };
    let next = |what: String| ToolOutput::ok(format!("{screen}\n[{what}]"));
    match settled {
        Settled::Ended => {
            pty.task.mark_notified();
            if pty.failed().unwrap_or(false) {
                ToolOutput::err(screen)
            } else {
                ToolOutput::ok(screen)
            }
        }
        Settled::Waiting(Waiting::Line) => next(format!(
            "Task {id} is waiting for input. Answer with TaskInput (task_id \"{id}\"): text is typed, and a newline in it presses Enter. TaskStop stops it."
        )),
        Settled::Waiting(Waiting::Keys) => next(format!(
            "Task {id} reads keys itself (a menu, REPL, pager or editor). Send them with TaskInput (task_id \"{id}\"): text to type, keys such as [\"Down\", \"Enter\"]. TaskStop stops it."
        )),
        Settled::Waiting(Waiting::Password) if pty.secret_state() == Secret::Skipped => next(format!(
            "Task {id} asks for a password or another secret, and the user chose not to type it. Don't type or guess one: stop it with TaskStop and find a way that needs no password, or ask the user what to do."
        )),
        Settled::Waiting(Waiting::Password) => next(format!(
            "Task {id} asks for a password or another secret (what is typed isn't shown). Don't type or guess one: stop it with TaskStop, then ask the user to run the command themselves (in the app's Terminal pane), or find a way that needs no password."
        )),
        Settled::Quiet => next(format!(
            "Task {id} is still running and has printed nothing for {} s. If it is asking something, answer with TaskInput; to wait for more, call TaskInput with no text or keys; TaskStop stops it.",
            crate::pty::QUIET_LONG.as_secs()
        )),
        Settled::Running => next(format!(
            "Task {id} is still running after {} s. Call TaskInput with no text or keys to wait for more, or TaskStop to stop it.",
            timeout.as_secs()
        )),
    }
}

/// TaskInput tool: type into an interactive command, then wait like Bash did.
pub async fn task_input(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let id = args.get("task_id").and_then(|v| v.as_str()).unwrap_or("").trim();
    let Some(task) = registry().get(id).filter(|t| t.owner == ctx.owner) else {
        return ToolOutput::err(format!("No task `{id}`."));
    };
    let Some(pty) = crate::pty::session(id) else {
        if !task.is_interactive() {
            return ToolOutput::err(format!(
                "Task {id} doesn't take input: only commands started with Bash interactive: true do."
            ));
        }
        let out = task_output(&serde_json::json!({ "task_id": id }), ctx).await;
        return ToolOutput::err(format!("It has ended, so it takes no input. {}", out.content));
    };
    let mut bytes = args
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .replace("\r\n", "\n")
        .replace('\n', "\r")
        .into_bytes();
    let keys: Vec<String> = match args.get("keys") {
        Some(Value::Array(a)) => a.iter().filter_map(|k| k.as_str().map(str::to_string)).collect(),
        Some(Value::String(k)) if !k.trim().is_empty() => vec![k.clone()],
        _ => Vec::new(),
    };
    for k in &keys {
        match crate::pty::named_key(k, pty.application_cursor()) {
            Some(b) => bytes.extend(b),
            None => {
                return ToolOutput::err(format!("Unknown key `{k}`. Keys: {}.", crate::pty::KEY_NAMES));
            }
        }
    }
    if !bytes.is_empty() {
        pty.write(&bytes);
    }
    answer(&pty, Duration::from_millis(timeout_of(args)), ctx).await
}

/// What TaskInput types, for labels: `"y" Enter`.
pub fn input_summary(args: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(t) = args.get("text").and_then(|v| v.as_str()).filter(|t| !t.is_empty()) {
        let shown = t.trim_end_matches('\n');
        if !shown.is_empty() {
            parts.push(format!("\"{}\"", shown.replace('\n', "⏎")));
        }
        if t.ends_with('\n') {
            parts.push("Enter".into());
        }
    }
    match args.get("keys") {
        Some(Value::Array(a)) => parts.extend(a.iter().filter_map(|k| k.as_str().map(str::to_string))),
        Some(Value::String(k)) => parts.push(k.clone()),
        _ => {}
    }
    parts.join(" ")
}

/// "signal 15 (SIGTERM)" for the common ones.
pub(crate) fn signal_name(signal: Option<i32>) -> String {
    let Some(n) = signal else {
        return "a signal".into();
    };
    let name = match n {
        libc::SIGHUP => "SIGHUP",
        libc::SIGINT => "SIGINT",
        libc::SIGQUIT => "SIGQUIT",
        libc::SIGABRT => "SIGABRT",
        libc::SIGKILL => "SIGKILL",
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGPIPE => "SIGPIPE",
        libc::SIGTERM => "SIGTERM",
        _ => return format!("signal {n}"),
    };
    format!("signal {n} ({name})")
}

/// Start the command and return at once; it keeps running as a task.
fn run_background(args: &Value, command: &str, cwd: &std::path::Path, ctx: &ToolContext) -> ToolOutput {
    let mut child = match shell(format!("exec 2>&1\n{command}\n"), cwd).spawn() {
        Ok(c) => c,
        Err(e) => return ToolOutput::err(format!("Failed to start bash: {e}")),
    };
    let task = registry().start(&ctx.owner, &title_of(args, command), command, true);
    let pid = child.id();
    task.set_pgid(pid);
    let reader = collect(child.stdout.take().unwrap(), task.clone());
    let t = task.clone();
    tokio::spawn(async move {
        let (code, mut stopped) = tokio::select! {
            s = child.wait() => (s.ok().and_then(|s| s.code()), false),
            _ = t.stop.cancelled() => {
                kill_group(pid);
                let _ = child.wait().await;
                (None, true)
            }
        };
        // Processes the shell left running (`server &`) keep the output pipe
        // open: the task runs until they exit too, or until it is stopped.
        if !stopped {
            tokio::select! {
                _ = reader => {}
                _ = t.stop.cancelled() => {
                    kill_group(pid);
                    stopped = true;
                }
            }
            // Ones without the pipe (`(server >/dev/null 2>&1 &)`) would outlive the
            // task, where TaskStop can't reach them.
            if !stopped && group_still_running(pid) {
                kill_group(pid);
                let ends_line = t.raw_output().last().is_none_or(|&b| b == b'\n');
                let sep = if ends_line { "" } else { "\n" };
                t.append(format!("{sep}{KILLED_TASK_CHILDREN_NOTE}\n").as_bytes());
            }
        } else if tokio::time::timeout(Duration::from_secs(2), reader).await.is_err() {
            kill_group(pid);
        }
        let status = match (stopped, code) {
            (true, _) => TaskStatus::Stopped,
            (_, Some(0)) => TaskStatus::Done,
            _ => TaskStatus::Failed,
        };
        t.finish(status, code);
    });
    ToolOutput::ok(format!(
        "Started background task {id}. You will be notified automatically when it exits (a <task-notification> with its status and the end of its output), so don't poll or sleep: carry on with other work, or end your turn and you'll be woken up when it finishes. To block until it's done, call TaskOutput with task_id \"{id}\" and wait_ms; stop it with TaskStop.",
        id = task.id
    ))
}

/// TaskOutput tool: status and output of a background task, optionally waiting for it.
pub async fn task_output(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let id = args.get("task_id").and_then(|v| v.as_str()).unwrap_or("").trim();
    let Some(task) = registry().get(id).filter(|t| t.owner == ctx.owner) else {
        return ToolOutput::err(format!("No task `{id}`."));
    };
    let wait_ms = args
        .get("wait_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        .min(MAX_TIMEOUT_MS);
    if wait_ms > 0 && task.status() == TaskStatus::Running {
        tokio::select! {
            _ = task.wait(Duration::from_millis(wait_ms)) => {}
            _ = ctx.cancel.cancelled() => {}
        }
    }
    let v = task.view();
    if v.status != TaskStatus::Running {
        // The model sees how it ended here; no separate notification.
        task.mark_notified();
    }
    let status = match (v.status, v.exit_code) {
        (TaskStatus::Running, _) => format!("running for {} s", v.elapsed.as_secs()),
        (s, Some(c)) => format!("{} (exit code {c})", s.label()),
        (s, None) => s.label().to_string(),
    };
    let out = task.output();
    let out = out.trim_end();
    ToolOutput::ok(format!(
        "Task {} ({}): {status}\n{}",
        v.id,
        v.title,
        if out.is_empty() { "(no output yet)" } else { out }
    ))
}

/// TaskStop tool.
pub async fn task_stop(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let id = args.get("task_id").and_then(|v| v.as_str()).unwrap_or("").trim();
    let Some(task) = registry().get(id).filter(|t| t.owner == ctx.owner) else {
        return ToolOutput::err(format!("No task `{id}`."));
    };
    if task.status() != TaskStatus::Running {
        return ToolOutput::ok(format!("Task {id} already {}.", task.status().label()));
    }
    task.mark_notified();
    task.request_stop();
    task.wait(Duration::from_secs(5)).await;
    ToolOutput::ok(format!("Task {id} stopped."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn interactive_ctx() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        let mut ctx = ToolContext::new(dir.path().to_path_buf());
        ctx.owner = format!("interactive-test-{}", uuid::Uuid::new_v4());
        (dir, ctx)
    }

    /// The task id in an interactive command's note.
    fn task_of(out: &str) -> String {
        let i = out.rfind("[Task ").unwrap_or_else(|| panic!("no task note in {out:?}"));
        out[i + 6..].split(' ').next().unwrap().to_string()
    }

    #[tokio::test]
    async fn interactive_commands_take_answers() {
        let (_d, ctx) = interactive_ctx();
        let cmd = r#"read -p 'name? ' n; read -p 'sure? [y/N] ' a; echo "hi $n ($a)""#;
        let out = run(&json!({"command": cmd, "interactive": true}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.starts_with("name?\n[Task "), "{}", out.content);
        assert!(out.content.contains("is waiting for input"), "{}", out.content);
        let id = task_of(&out.content);
        // The line the cursor was on comes again, with the answer.
        let out = task_input(&json!({"task_id": id, "text": "llama\n"}), &ctx).await;
        assert!(out.content.starts_with("name? llama\nsure? [y/N]\n[Task "), "{}", out.content);
        let out = task_input(&json!({"task_id": id, "text": "y", "keys": ["Enter"]}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, "sure? [y/N] y\nhi llama (y)");
        // The model saw the end: no notification for it.
        assert!(registry().take_finished(&ctx.owner).is_empty());
        let out = task_input(&json!({"task_id": id, "text": "more\n"}), &ctx).await;
        assert!(out.is_error && out.content.starts_with("It has ended"), "{}", out.content);
    }

    #[tokio::test]
    async fn interactive_failures_and_passwords() {
        let (_d, ctx) = interactive_ctx();
        let out = run(&json!({"command": "read -s -p 'Password: ' p", "interactive": true}), &ctx).await;
        assert!(out.content.contains("asks for a password"), "{}", out.content);
        let id = task_of(&out.content);
        task_stop(&json!({"task_id": id}), &ctx).await;
        // A command that fails without asking anything.
        let out = run(&json!({"command": "echo nope; exit 4", "interactive": true}), &ctx).await;
        assert!(out.is_error);
        assert_eq!(out.content, "nope\n[exit code 4]");
    }

    /// The command of `owner` whose password card is up, once it is.
    async fn asking(owner: &str) -> Arc<Pty> {
        for _ in 0..200 {
            if let Some(p) = crate::pty::asking_secret(owner).into_iter().next() {
                return p;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("no password card");
    }

    #[tokio::test]
    async fn passwords_are_typed_by_the_user() {
        let (_d, mut ctx) = interactive_ctx();
        ctx.user_types_secrets = true;
        let owner = ctx.owner.clone();
        let user = tokio::spawn(async move {
            let p = asking(&owner).await;
            p.send_secret("x");
            // A second prompt brings the card back.
            tokio::time::sleep(Duration::from_millis(100)).await;
            let p = asking(&owner).await;
            assert!(p.tail_text(3).ends_with("Again:"), "{}", p.tail_text(3));
            p.send_secret("hunter2");
        });
        let cmd = r#"read -s -p 'Password: ' a; echo; read -s -p 'Again: ' b; echo; echo "got ${#a}+${#b}""#;
        let out = run(&json!({"command": cmd, "interactive": true}), &ctx).await;
        user.await.unwrap();
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, "Password:\nAgain:\ngot 1+7");
        assert!(crate::pty::asking_secret(&ctx.owner).is_empty());
    }

    #[tokio::test]
    async fn skipped_and_cancelled_password_prompts() {
        let (_d, mut ctx) = interactive_ctx();
        ctx.user_types_secrets = true;
        let owner = ctx.owner.clone();
        tokio::spawn(async move { asking(&owner).await.skip_secret() });
        let out = run(&json!({"command": "read -s -p 'Password: ' p", "interactive": true}), &ctx).await;
        assert!(out.content.contains("the user chose not to type it"), "{}", out.content);
        // The model's next look doesn't bring the card back.
        let id = task_of(&out.content);
        let out = task_input(&json!({"task_id": id, "timeout_ms": 1000}), &ctx).await;
        assert!(out.content.contains("chose not to type it"), "{}", out.content);
        task_stop(&json!({"task_id": id}), &ctx).await;
        // Stopping the run while the card is up stops the command.
        let cancel = ctx.cancel.clone();
        let owner = ctx.owner.clone();
        tokio::spawn(async move {
            asking(&owner).await;
            cancel.cancel();
        });
        let out = run(&json!({"command": "read -s -p 'Password: ' p", "interactive": true}), &ctx).await;
        assert!(out.is_error && out.content.ends_with("Command interrupted by user."), "{}", out.content);
        assert!(crate::pty::asking_secret(&ctx.owner).is_empty());
    }

    #[tokio::test]
    async fn interactive_repls_read_keys() {
        let (_d, ctx) = interactive_ctx();
        let out = run(&json!({"command": "python3 -q", "interactive": true}), &ctx).await;
        assert!(out.content.contains(">>>") && out.content.contains("reads keys itself"), "{}", out.content);
        let id = task_of(&out.content);
        let out = task_input(&json!({"task_id": id, "text": "6*7\n"}), &ctx).await;
        assert!(out.content.starts_with(">>> 6*7\n42\n>>>"), "{}", out.content);
        let out = task_input(&json!({"task_id": id, "keys": ["Ctrl+D"]}), &ctx).await;
        assert!(!out.is_error && !out.content.contains("[Task"), "{}", out.content);
    }

    #[tokio::test]
    async fn interactive_timeouts_and_bad_input() {
        let (_d, ctx) = interactive_ctx();
        let cmd = "while true; do echo tick; sleep 0.2; done";
        let out = run(&json!({"command": cmd, "interactive": true, "timeout_ms": 1000}), &ctx).await;
        assert!(out.content.contains("tick") && out.content.contains("still running after 1 s"), "{}", out.content);
        let id = task_of(&out.content);
        let out = task_input(&json!({"task_id": id, "keys": ["Hyper+Q"]}), &ctx).await;
        assert!(out.is_error && out.content.starts_with("Unknown key `Hyper+Q`"), "{}", out.content);
        // Waiting again reports only what is new.
        let out = task_input(&json!({"task_id": id, "timeout_ms": 1000}), &ctx).await;
        assert!(out.content.starts_with("tick\n"), "{}", out.content);
        let out = task_input(&json!({"task_id": id, "keys": ["Ctrl+C"]}), &ctx).await;
        assert!(out.is_error && !out.content.contains("[Task"), "{}", out.content);
        // Commands that weren't started interactive take no input.
        let bg = run(&json!({"command": "sleep 5", "run_in_background": true}), &ctx).await;
        let bg_id = background_id(&bg.content);
        let out = task_input(&json!({"task_id": bg_id, "text": "x"}), &ctx).await;
        assert!(out.is_error && out.content.contains("doesn't take input"), "{}", out.content);
        task_stop(&json!({"task_id": bg_id}), &ctx).await;
    }

    fn background_id(out: &str) -> String {
        out.strip_prefix("Started background task ").unwrap().split('.').next().unwrap().to_string()
    }

    #[test]
    fn input_summaries() {
        assert_eq!(input_summary(&json!({"text": "y\n"})), "\"y\" Enter");
        assert_eq!(input_summary(&json!({"text": "a", "keys": ["Down", "Enter"]})), "\"a\" Down Enter");
        assert_eq!(input_summary(&json!({"keys": "Ctrl+C"})), "Ctrl+C");
        assert_eq!(input_summary(&json!({})), "");
    }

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
    async fn cwd_survives_exit_and_odd_output() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("a")).unwrap();
        let ctx = ToolContext::new(dir.path().to_path_buf());
        // `exit` before the end still records where the shell was.
        let out = run(&json!({"command":"cd a; echo __LLAMA_CODE_CWD__/etc; exit 0"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, "__LLAMA_CODE_CWD__/etc", "output is kept as printed");
        assert!(ctx.cwd.lock().unwrap().ends_with("a"));
        // A failing command keeps its exit code.
        let out = run(&json!({"command":"cd ..; false"}), &ctx).await;
        assert!(out.is_error && out.content.contains("[exit code 1]"), "{}", out.content);
        assert_eq!(*ctx.cwd.lock().unwrap(), dir.path().to_path_buf());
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
    async fn pkill_in_a_command_does_not_find_its_own_shell() {
        let ctx = ToolContext::new(std::env::temp_dir());
        let marker = format!("llama-code-pkill-test-{}", std::process::id());
        // Before, the pattern matched the shell's `bash -c <command>` and killed it.
        let out = run(&json!({"command": format!("pkill -f {marker}; ps -eo args | grep -c {marker}; echo survived")}), &ctx).await;
        assert!(out.content.ends_with("survived"), "{}", out.content);
        assert!(out.content.starts_with('1'), "only grep itself lists the marker: {}", out.content);
        // The script's variable isn't passed on to the commands.
        let out = run(&json!({"command": "echo \"[${__LLAMA_CODE_SCRIPT:-unset}]\"; env | grep -c __LLAMA_CODE_SCRIPT"}), &ctx).await;
        assert_eq!(out.content, "[unset]\n0\n[exit code 1]");
    }

    #[tokio::test]
    async fn names_the_signal_that_ended_a_command() {
        let ctx = ToolContext::new(std::env::temp_dir());
        let out = run(&json!({"command": "echo before; kill -TERM $$; echo after"}), &ctx).await;
        assert!(out.is_error);
        assert_eq!(out.content, "before\n[terminated by signal 15 (SIGTERM)]");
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

    #[tokio::test]
    async fn background_task_runs_and_can_be_stopped() {
        let mut ctx = ToolContext::new(std::env::temp_dir());
        ctx.owner = "bash-bg-test".into();
        let out = run(
            &json!({"command":"echo started; sleep 30", "run_in_background": true, "description": "Sleep a while"}),
            &ctx,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        let id = out.content.split_whitespace().nth(3).unwrap().trim_end_matches('.').to_string();
        let task = registry().get(&id).expect("task registered");
        assert_eq!(task.title, "Sleep a while");
        // Output arrives while it runs.
        let o = task_output(&json!({"task_id": id, "wait_ms": 500}), &ctx).await;
        assert!(o.content.contains("running") && o.content.contains("started"), "{}", o.content);
        // Another session can't see it.
        let other = ToolContext::new(std::env::temp_dir());
        assert!(task_output(&json!({"task_id": id}), &other).await.is_error);
        let start = std::time::Instant::now();
        let s = task_stop(&json!({"task_id": id}), &ctx).await;
        assert!(s.content.contains("stopped"), "{}", s.content);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(task.status(), TaskStatus::Stopped);
    }

    #[tokio::test]
    async fn foreground_command_is_tracked_and_stoppable() {
        let mut ctx = ToolContext::new(std::env::temp_dir());
        ctx.owner = "bash-fg-test".into();
        let c2 = ctx.clone();
        let h = tokio::spawn(async move { run(&json!({"command":"echo go; sleep 30"}), &c2).await });
        let task = loop {
            if let Some(t) = registry().latest("bash-fg-test") {
                break t;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(task.output().contains("go"));
        task.request_stop();
        let out = h.await.unwrap();
        assert!(out.is_error && out.content.contains("stopped by the user"), "{}", out.content);
        assert_eq!(task.status(), TaskStatus::Stopped);
        assert_eq!(task.output(), "go");
    }

    #[tokio::test]
    async fn foreground_says_when_it_stops_leftover_processes() {
        let ctx = ToolContext::new(std::env::temp_dir());
        let out = run(&json!({"command":"sleep 30 &\necho up"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.starts_with("up"), "{}", out.content);
        assert!(out.content.contains("run_in_background"), "{}", out.content);
        // A command that leaves nothing running gets no note.
        let out = run(&json!({"command":"echo plain"}), &ctx).await;
        assert_eq!(out.content, "plain");
    }

    #[tokio::test]
    async fn background_task_keeps_processes_the_shell_left_running() {
        let mut ctx = ToolContext::new(std::env::temp_dir());
        ctx.owner = "bash-bg-amp-test".into();
        // Like `python3 -m http.server &`: the shell exits at once, the child stays.
        let out = run(
            &json!({"command":"(sleep 1; echo child done) &\necho shell done", "run_in_background": true}),
            &ctx,
        )
        .await;
        let id = out.content.split_whitespace().nth(3).unwrap().trim_end_matches('.').to_string();
        let task = registry().get(&id).expect("task registered");
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(task.status(), TaskStatus::Running, "the child is still running");
        assert!(task.wait(Duration::from_secs(5)).await);
        assert_eq!(task.status(), TaskStatus::Done);
        assert!(task.output().contains("child done"), "{}", task.output());

        // Stopping it kills what the shell left behind.
        let out = run(&json!({"command":"sleep 30 &\necho bye", "run_in_background": true}), &ctx).await;
        let id = out.content.split_whitespace().nth(3).unwrap().trim_end_matches('.').to_string();
        let task = registry().get(&id).unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(task.status(), TaskStatus::Running);
        let s = task_stop(&json!({"task_id": id}), &ctx).await;
        assert!(s.content.contains("stopped"), "{}", s.content);
        assert_eq!(task.status(), TaskStatus::Stopped);
    }

    /// Whether process `pid` still runs (a zombie has ended, it only waits to be reaped).
    fn running(pid: &str) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .is_ok_and(|s| s.rsplit_once(')').is_some_and(|(_, rest)| !rest.trim_start().starts_with('Z')))
    }

    async fn ends_soon(pid: &str) -> bool {
        for _ in 0..50 {
            if !running(pid) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        false
    }

    #[tokio::test]
    async fn foreground_stops_leftovers_that_let_go_of_the_output() {
        let ctx = ToolContext::new(std::env::temp_dir());
        // Like `(python3 -m http.server >/dev/null 2>&1 &)`: nothing holds the output,
        // and before, the server ran on after the command (a Qwen4 run used one two
        // calls later, then started a second on the same port).
        let out = run(&json!({"command":"(sleep 30 >/dev/null 2>&1 & echo $!)\necho up"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        let (pid, rest) = out.content.split_once('\n').unwrap();
        assert!(rest.starts_with("up") && rest.contains(KILLED_CHILDREN_NOTE), "{}", out.content);
        assert!(ends_soon(pid).await, "sleep {pid} still runs");
        // A child that ended before the command did gets no note.
        let out = run(&json!({"command":"true &\nsleep 0.2\necho done"}), &ctx).await;
        assert_eq!(out.content, "done");
    }

    #[tokio::test]
    async fn background_task_stops_leftovers_when_it_finishes() {
        let mut ctx = ToolContext::new(std::env::temp_dir());
        ctx.owner = "bash-bg-detached-test".into();
        let out = run(
            &json!({"command":"(sleep 30 >/dev/null 2>&1 & echo $!)\necho shell done", "run_in_background": true}),
            &ctx,
        )
        .await;
        let task = registry().get(&background_id(&out.content)).expect("task registered");
        assert!(task.wait(Duration::from_secs(5)).await, "the task ends with its shell");
        assert_eq!(task.status(), TaskStatus::Done);
        let output = task.output();
        assert!(output.ends_with(&format!("shell done\n{KILLED_TASK_CHILDREN_NOTE}\n")), "{output}");
        let pid = output.lines().next().unwrap();
        assert!(ends_soon(pid).await, "sleep {pid} still runs");
    }
}
