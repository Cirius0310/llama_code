//! Background tasks panel: every shell command the agent ran in this session,
//! running ones first, each expandable to its command and output.

use std::time::Duration;

use dioxus::prelude::*;

use crate::tools::tasks::{TaskStatus, TaskView, registry};
use crate::ui::highlight;
use crate::ui::icons::{Icon, Spinner};
use crate::ui::state::use_app;

/// "5s", "1m 03s", "2h 05m".
pub fn short_duration(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m {:02}s", s / 60, s % 60),
        _ => format!("{}h {:02}m", s / 3600, s % 3600 / 60),
    }
}

/// Stop a running task (the square button).
#[component]
pub fn StopTask(id: String) -> Element {
    rsx! {
        button { class: "stop-sq", title: "Stop",
            onclick: move |e: MouseEvent| {
                e.stop_propagation();
                if let Some(t) = registry().get(&id) { t.request_stop(); }
            },
            span { class: "sq" }
        }
    }
}

/// How much of a task's output the panel shows (the end of it).
const LIVE_TAIL: usize = 64 * 1024;

#[component]
pub fn TasksPanel() -> Element {
    let mut app = use_app();
    let _rev = app.tasks_rev.read();
    let owner = (app.session_id)();
    let tasks = registry().list(&owner);
    let mut show_running = use_signal(|| true);
    let mut show_finished = use_signal(|| true);
    let mut wide = use_signal(|| false);
    let (running, mut finished): (Vec<TaskView>, Vec<TaskView>) = tasks
        .into_iter()
        .partition(|t| t.status == TaskStatus::Running);
    finished.reverse();
    let none = running.is_empty() && finished.is_empty();
    let n_running = running.len();
    let n_finished = finished.len();
    let owner2 = owner.clone();

    rsx! {
        aside { class: if wide() { "pane tasks-pane wide" } else { "pane tasks-pane" },
            div { class: "pane-head",
                div { class: "pane-title", span { "Background tasks" } }
                div { class: "pane-actions",
                    button { class: "tb-btn small", title: "Clear finished", disabled: n_finished == 0,
                        onclick: move |_| registry().clear_finished(&owner2),
                        Icon { name: "trash", size: 16 }
                    }
                    button { class: "tb-btn small", title: if wide() { "Shrink" } else { "Expand" }, onclick: move |_| wide.set(!wide()), Icon { name: "expand", size: 16 } }
                    button { class: "tb-btn small", title: "Close", onclick: move |_| app.tasks_open.set(false), Icon { name: "close", size: 17 } }
                }
            }
            div { class: "pane-body tasks-body",
                if none {
                    div { class: "pane-empty", "Commands the agent runs show up here." }
                }
                if n_running > 0 {
                    button { class: "tasks-sec", onclick: move |_| show_running.set(!show_running()),
                        Icon { name: if show_running() { "chevron-down" } else { "chevron-right" }, size: 14 }
                        span { "Running {n_running}" }
                    }
                    if show_running() {
                        for t in running.into_iter() { TaskCard { key: "{t.id}", task: t } }
                    }
                }
                if n_finished > 0 {
                    button { class: "tasks-sec", onclick: move |_| show_finished.set(!show_finished()),
                        Icon { name: if show_finished() { "chevron-down" } else { "chevron-right" }, size: 14 }
                        span { "Finished {n_finished}" }
                    }
                    if show_finished() {
                        for t in finished.into_iter() { TaskCard { key: "{t.id}", task: t } }
                    }
                }
            }
        }
    }
}

#[component]
fn TaskCard(task: TaskView) -> Element {
    let app = use_app();
    let id = task.id.clone();
    let focused = app.task_focus.read().as_deref() == Some(id.as_str());
    let mut open = use_signal(|| focused);
    let dom_id = format!("task-{id}");
    // Opening the panel on this task: expand it and bring it into view.
    let id2 = id.clone();
    use_effect(move || {
        if app.task_focus.read().as_deref() == Some(id2.as_str()) {
            open.set(true);
            document::eval(&format!(
                "setTimeout(() => document.getElementById('task-{id2}')?.scrollIntoView({{block: 'nearest'}}), 30)"
            ));
        }
    });
    let dark = app.config.read().theme != "light";
    let running = task.status == TaskStatus::Running;
    let output = if open() {
        registry().get(&id).map(|t| t.output_tail(LIVE_TAIL)).unwrap_or_default()
    } else {
        String::new()
    };
    let out_id = format!("task-out-{id}");
    // Keep a running task's output scrolled to the end.
    if open() && running {
        document::eval(&format!(
            "requestAnimationFrame(() => {{ const e = document.getElementById('{out_id}'); if (e && e.scrollHeight - e.scrollTop - e.clientHeight < 60) e.scrollTop = e.scrollHeight; }})"
        ));
    }
    let cmd_html = highlight::highlight(&task.command, "bash", dark);
    let status_class = match task.status {
        TaskStatus::Failed => "task-card failed",
        TaskStatus::Stopped => "task-card stopped",
        _ => "task-card",
    };
    rsx! {
        div { class: "{status_class}", id: "{dom_id}",
            button { class: "task-head", onclick: move |_| open.set(!open()),
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
                if running { Spinner {} }
                span { class: "task-title ellipsis", title: "{task.title}", "{task.title}" }
                if task.interactive {
                    span { class: "task-tag", "interactive" }
                } else if task.background {
                    span { class: "task-tag", "background" }
                }
                match task.status {
                    TaskStatus::Failed => rsx! { span { class: "task-state err", if let Some(c) = task.exit_code { "exit {c}" } else { "failed" } } },
                    TaskStatus::Stopped => rsx! { span { class: "task-state", "stopped" } },
                    _ => rsx! {},
                }
                span { class: "task-time", "{short_duration(task.elapsed)}" }
                if running { StopTask { id: id.clone() } }
            }
            if open() {
                div { class: "task-body",
                    pre { class: "task-cmd", span { class: "prompt", "$ " } span { dangerous_inner_html: "{cmd_html}" } }
                    pre { class: "task-out", id: "{out_id}",
                        if output.trim().is_empty() {
                            span { class: "muted", if running { "Waiting for output…" } else { "No output" } }
                        } else { "{output}" }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_read_like_the_reference() {
        assert_eq!(short_duration(Duration::from_secs(5)), "5s");
        assert_eq!(short_duration(Duration::from_secs(63)), "1m 03s");
        assert_eq!(short_duration(Duration::from_secs(194)), "3m 14s");
        assert_eq!(short_duration(Duration::from_secs(7500)), "2h 05m");
    }
}
