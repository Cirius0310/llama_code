//! Shell tasks: every command the Bash tool runs (in the foreground or the
//! background) is registered here with its live output, so the UI can list it,
//! show its output and stop it, and the model can check on background ones.

use std::sync::atomic::{AtomicU64, Ordering};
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
        let text = match text.find(super::bash::CWD_MARKER) {
            Some(i) => &text[..i],
            None => &text,
        };
        if s.dropped > 0 {
            format!("[… {} earlier bytes not kept …]\n{text}", s.dropped)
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
            status: s.status,
            exit_code: s.exit_code,
            elapsed: s.ended.unwrap_or_else(Instant::now) - self.started,
            started_at: self.started_at,
        }
    }

    /// Ask the task to stop (the runner kills its process group).
    pub fn request_stop(&self) {
        self.stop.cancel();
    }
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
        self.tasks.lock().unwrap().push(task.clone());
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
}
