//! Shell tasks: every command the Bash tool runs (in the foreground or the
//! background) is registered here with its live output, so the UI can list it,
//! show its output and stop it, and the model can check on background ones.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Local};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

/// Output kept per task (the start is dropped beyond this).
const MAX_KEPT: usize = 512 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TaskStatus {
    Running,
    Done,
    Failed,
    Stopped,
}

impl TaskStatus {
    pub fn label(self) -> &'static str {
        match self {
            TaskStatus::Running => "running",
            TaskStatus::Done => "completed",
            TaskStatus::Failed => "failed",
            TaskStatus::Stopped => "stopped",
        }
    }
}

struct State {
    output: Vec<u8>,
    /// Bytes dropped from the start of `output`.
    dropped: usize,
    status: TaskStatus,
    exit_code: Option<i32>,
    ended: Option<Instant>,
    pgid: Option<u32>,
}

pub struct Task {
    pub id: String,
    /// Who started it: a session id, or `term:<tab>` for the Terminal pane.
    pub owner: String,
    pub title: String,
    pub command: String,
    pub background: bool,
    pub started: Instant,
    pub started_at: DateTime<Local>,
    /// Cancelled when the user (or the model) stops the task.
    pub stop: CancellationToken,
    /// The model has been told how the task ended (a background task is reported once).
    notified: AtomicBool,
    /// Started with Bash `interactive`: runs in a terminal that takes input (TaskInput).
    interactive: AtomicBool,
    state: Mutex<State>,
    done: watch::Sender<bool>,
}

/// A snapshot for display.
#[derive(Clone, PartialEq, Debug)]
pub struct TaskView {
    pub id: String,
    pub title: String,
    pub command: String,
    pub background: bool,
    pub interactive: bool,
    pub status: TaskStatus,
    pub exit_code: Option<i32>,
    pub elapsed: Duration,
    pub started_at: DateTime<Local>,
}

impl Task {
    pub fn append(&self, bytes: &[u8]) {
        {
            let mut s = self.state.lock().unwrap();
            s.output.extend_from_slice(bytes);
            if s.output.len() > MAX_KEPT {
                let cut = s.output.len() - MAX_KEPT / 2;
                s.output.drain(..cut);
                s.dropped += cut;
            }
        }
        registry().bump();
    }

    /// Everything printed so far (the end, if it was very long).
    pub fn output(&self) -> String {
        let s = self.state.lock().unwrap();
        let text = String::from_utf8_lossy(&s.output);
        if s.dropped > 0 {
            format!("[… {} earlier bytes not kept …]\n{text}", s.dropped)
        } else {
            text.to_string()
        }
    }

    /// The last `max` bytes or so of the output, for live views that only show the
    /// end (copying all of a long output on every refresh is slow).
    pub fn output_tail(&self, max: usize) -> String {
        let s = self.state.lock().unwrap();
        let start = s.output.len().saturating_sub(max);
        // Start on a line boundary when one is near.
        let start = match s.output[start..].iter().position(|&b| b == b'\n') {
            Some(i) if start > 0 && i < 1024 => start + i + 1,
            _ => start,
        };
        let text = String::from_utf8_lossy(&s.output[start..]);
        if start > 0 || s.dropped > 0 {
            format!("[… earlier output not shown …]\n{text}")
        } else {
            text.to_string()
        }
    }

    pub fn raw_output(&self) -> Vec<u8> {
        self.state.lock().unwrap().output.clone()
    }

    pub fn set_output(&self, text: &str) {
        let mut s = self.state.lock().unwrap();
        s.output = text.as_bytes().to_vec();
    }

    pub fn set_pgid(&self, pid: Option<u32>) {
        self.state.lock().unwrap().pgid = pid;
    }

    pub fn status(&self) -> TaskStatus {
        self.state.lock().unwrap().status
    }

    pub fn finish(&self, status: TaskStatus, exit_code: Option<i32>) {
        {
            let mut s = self.state.lock().unwrap();
            if s.status != TaskStatus::Running {
                return;
            }
            s.status = status;
            s.exit_code = exit_code;
            s.ended = Some(Instant::now());
            s.pgid = None;
        }
        self.done.send_replace(true);
        registry().bump();
    }

    /// Wait until the task ends or `timeout` passes; true if it ended.
    pub async fn wait(&self, timeout: Duration) -> bool {
        let mut rx = self.done.subscribe();
        tokio::time::timeout(timeout, rx.wait_for(|d| *d))
            .await
            .is_ok()
    }

    pub fn view(&self) -> TaskView {
        let s = self.state.lock().unwrap();
        TaskView {
            id: self.id.clone(),
            title: self.title.clone(),
            command: self.command.clone(),
            background: self.background,
            interactive: self.is_interactive(),
            status: s.status,
            exit_code: s.exit_code,
            elapsed: s.ended.unwrap_or_else(Instant::now) - self.started,
            started_at: self.started_at,
        }
    }

    pub fn set_interactive(&self) {
        self.interactive.store(true, Ordering::SeqCst);
    }

    pub fn is_interactive(&self) -> bool {
        self.interactive.load(Ordering::SeqCst)
    }

    /// Don't report this task's end to the model (it already knows).
    pub fn mark_notified(&self) {
        self.notified.store(true, Ordering::SeqCst);
    }

    /// Ask the task to stop (the runner kills its process group).
    pub fn request_stop(&self) {
        self.stop.cancel();
    }
}

/// What the model is told when a background task ends: status, exit code and the
/// end of its output, in the `<task-notification>` shape Claude Code uses.
pub fn notification(task: &Task) -> String {
    const MAX_LINES: usize = 60;
    const MAX_CHARS: usize = 6000;
    let v = task.view();
    let status = match v.status {
        TaskStatus::Done => "completed",
        TaskStatus::Failed => "failed",
        TaskStatus::Stopped => "killed",
        TaskStatus::Running => "running",
    };
    let how = match (v.status, v.exit_code) {
        (TaskStatus::Stopped, _) => "was stopped by the user".to_string(),
        (_, Some(c)) => format!("{status} (exit code {c})"),
        (_, None) => format!("{status} (terminated by a signal)"),
    };
    let out = task.output();
    let lines: Vec<&str> = out.trim_end().lines().collect();
    let mut tail = lines[lines.len().saturating_sub(MAX_LINES)..].join("\n");
    if tail.len() > MAX_CHARS {
        let cut = tail.len() - MAX_CHARS;
        let cut = (cut..tail.len()).find(|&i| tail.is_char_boundary(i)).unwrap_or(cut);
        tail = tail[cut..].to_string();
    }
    let note = if lines.len() > MAX_LINES || tail.len() < out.trim_end().len() {
        "\n(end of the output; TaskOutput shows more)"
    } else {
        ""
    };
    format!(
        "<task-notification>\n<task-id>{}</task-id>\n<status>{status}</status>\n<summary>Background command \"{}\" {how} after {} s.</summary>\n<output>\n{}\n</output>{note}\n</task-notification>",
        v.id,
        v.title,
        v.elapsed.as_secs(),
        if tail.trim().is_empty() { "(no output)" } else { &tail },
    )
}

pub struct Registry {
    tasks: Mutex<Vec<Arc<Task>>>,
    next: AtomicU64,
    rev: watch::Sender<u64>,
}

static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    // Don't leave background processes behind when the app exits.
    extern "C" fn on_exit() {
        registry().kill_all();
    }
    // SAFETY: registering a plain extern "C" function with libc.
    unsafe {
        libc::atexit(on_exit);
    }
    Registry {
        tasks: Mutex::new(Vec::new()),
        next: AtomicU64::new(1),
        rev: watch::channel(0).0,
    }
});

/// Finished foreground commands kept per owner (each holds up to `MAX_KEPT`).
const KEEP_FINISHED: usize = 50;

/// Forget the oldest finished foreground commands of `owner` beyond
/// `KEEP_FINISHED`. Background tasks stay until the user clears them.
fn prune_finished(tasks: &mut Vec<Arc<Task>>, owner: &str) {
    let finished = tasks
        .iter()
        .filter(|t| t.owner == owner && !t.background && t.status() != TaskStatus::Running)
        .count();
    let mut excess = finished.saturating_sub(KEEP_FINISHED);
    tasks.retain(|t| {
        let drop = excess > 0
            && t.owner == owner
            && !t.background
            && t.status() != TaskStatus::Running;
        if drop {
            excess -= 1;
        }
        !drop
    });
}

pub fn registry() -> &'static Registry {
    &REGISTRY
}

impl Registry {
    pub fn start(&self, owner: &str, title: &str, command: &str, background: bool) -> Arc<Task> {
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        let task = Arc::new(Task {
            id: format!("bg{n}"),
            owner: owner.to_string(),
            title: title.to_string(),
            command: command.to_string(),
            background,
            started: Instant::now(),
            started_at: Local::now(),
            stop: CancellationToken::new(),
            notified: AtomicBool::new(false),
            interactive: AtomicBool::new(false),
            state: Mutex::new(State {
                output: Vec::new(),
                dropped: 0,
                status: TaskStatus::Running,
                exit_code: None,
                ended: None,
                pgid: None,
            }),
            done: watch::channel(false).0,
        });
        {
            let mut tasks = self.tasks.lock().unwrap();
            tasks.push(task.clone());
            prune_finished(&mut tasks, owner);
        }
        self.bump();
        task
    }

    pub fn get(&self, id: &str) -> Option<Arc<Task>> {
        self.tasks
            .lock()
            .unwrap()
            .iter()
            .find(|t| t.id == id)
            .cloned()
    }

    /// Tasks of `owner`, oldest first.
    pub fn list(&self, owner: &str) -> Vec<TaskView> {
        self.tasks
            .lock()
            .unwrap()
            .iter()
            .filter(|t| t.owner == owner)
            .map(|t| t.view())
            .collect()
    }

    /// The newest task of `owner`.
    pub fn latest(&self, owner: &str) -> Option<Arc<Task>> {
        self.tasks
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find(|t| t.owner == owner)
            .cloned()
    }

    pub fn any_running(&self) -> bool {
        self.tasks
            .lock()
            .unwrap()
            .iter()
            .any(|t| t.status() == TaskStatus::Running)
    }

    /// Background tasks of `owner` that ended since the model last heard about them;
    /// they count as reported from now on. Oldest first.
    pub fn take_finished(&self, owner: &str) -> Vec<Arc<Task>> {
        self.tasks
            .lock()
            .unwrap()
            .iter()
            .filter(|t| t.owner == owner && t.background && t.status() != TaskStatus::Running)
            .filter(|t| !t.notified.swap(true, Ordering::SeqCst))
            .cloned()
            .collect()
    }

    /// A background task of `owner` exited on its own and the model hasn't been
    /// told yet (tasks the user stopped don't wake the agent).
    pub fn wake_pending(&self, owner: &str) -> bool {
        self.tasks.lock().unwrap().iter().any(|t| {
            t.owner == owner
                && t.background
                && matches!(t.status(), TaskStatus::Done | TaskStatus::Failed)
                && !t.notified.load(Ordering::SeqCst)
        })
    }

    /// Forget the finished tasks of `owner`.
    pub fn clear_finished(&self, owner: &str) {
        self.tasks
            .lock()
            .unwrap()
            .retain(|t| t.owner != owner || t.status() == TaskStatus::Running);
        self.bump();
    }

    /// Changes whenever a task starts, prints or ends.
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.rev.subscribe()
    }

    fn bump(&self) {
        self.rev.send_modify(|r| *r += 1);
    }

    fn kill_all(&self) {
        let Ok(tasks) = self.tasks.try_lock() else {
            return;
        };
        for t in tasks.iter() {
            if let Ok(s) = t.state.try_lock() {
                super::bash::kill_group(s.pgid);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn tracks_output_and_completion() {
        let owner = "test-owner-tracks";
        let t = registry().start(owner, "say hi", "echo hi", true);
        t.append(b"hi\n");
        assert_eq!(t.output(), "hi\n");
        assert!(!t.wait(Duration::from_millis(10)).await);
        t.finish(TaskStatus::Done, Some(0));
        assert!(t.wait(Duration::from_millis(10)).await);
        let v = registry().list(owner);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].status, TaskStatus::Done);
        registry().clear_finished(owner);
        assert!(registry().list(owner).is_empty());
    }

    #[test]
    fn finished_background_tasks_are_reported_once() {
        let owner = "test-owner-notify";
        let fg = registry().start(owner, "fg", "true", false);
        fg.finish(TaskStatus::Done, Some(0));
        let bg = registry().start(owner, "Build it", "make", true);
        assert!(!registry().wake_pending(owner), "still running");
        bg.append(b"compiling\nerror: boom\n");
        bg.finish(TaskStatus::Failed, Some(2));
        assert!(registry().wake_pending(owner));
        let got = registry().take_finished(owner);
        assert_eq!(got.len(), 1, "only background tasks are reported");
        let text = notification(&got[0]);
        assert!(text.starts_with("<task-notification>"));
        assert!(text.contains("<status>failed</status>"));
        assert!(text.contains("\"Build it\" failed (exit code 2)"));
        assert!(text.contains("error: boom"));
        assert!(!registry().wake_pending(owner));
        assert!(registry().take_finished(owner).is_empty(), "reported once");
        // Stopped by the user: reported, but doesn't wake the agent.
        let st = registry().start(owner, "Serve", "serve", true);
        st.finish(TaskStatus::Stopped, None);
        assert!(!registry().wake_pending(owner));
        assert!(notification(&registry().take_finished(owner)[0]).contains("stopped by the user"));
    }

    #[test]
    fn old_finished_commands_are_forgotten() {
        let reg = registry();
        let owner = "prune-test";
        let bg = reg.start(owner, "bg", "sleep", true);
        bg.finish(TaskStatus::Done, Some(0));
        for i in 0..(KEEP_FINISHED + 10) {
            let t = reg.start(owner, "fg", &format!("echo {i}"), false);
            t.finish(TaskStatus::Done, Some(0));
        }
        let running = reg.start(owner, "fg", "running", false);
        let list = reg.list(owner);
        let fg_done = list
            .iter()
            .filter(|t| !t.background && t.status != TaskStatus::Running)
            .count();
        assert_eq!(fg_done, KEEP_FINISHED);
        assert!(list.iter().any(|t| t.id == bg.id), "background tasks are kept");
        assert!(list.iter().any(|t| t.id == running.id));
        assert!(!list.iter().any(|t| t.command == "echo 0"), "oldest went first");
        running.finish(TaskStatus::Done, Some(0));
    }

    #[test]
    fn output_tail_keeps_the_end() {
        let t = registry().start("tail-test", "t", "x", false);
        for i in 0..5000 {
            t.append(format!("line {i}\n").as_bytes());
        }
        let tail = t.output_tail(1000);
        assert!(tail.starts_with("[… earlier output not shown …]\nline "), "{}", &tail[..60]);
        assert!(tail.ends_with("line 4999\n"));
        assert!(tail.len() < 1100);
        t.finish(TaskStatus::Done, Some(0));
    }
}
