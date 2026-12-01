//! Conversation view: user bubbles, assistant text, grouped tool calls.

use std::time::Instant;

use chrono::{DateTime, Local};

use dioxus::prelude::*;

use super::blocks::{self, Block, RunView, Step, StepState, ViewImage};
use super::composer::Composer;
use super::diffview::{CodeBlock, DiffBlock};
use super::highlight;
use super::icons::{Icon, Spinner};
use super::markdown::{to_html, to_html_in};
use super::permission::PermissionCard;
use super::secret::SecretCard;
use super::plan::{PlanCard, PlanRow};
use super::question::QuestionCard;
use super::state::{Pane, use_app, use_core};
use crate::tools::{Display, Todo, ask};

pub(super) fn elapsed_label(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m {}s", secs / 60, secs % 60)
    }
}

/// Keeps the transcript pinned to the bottom while output streams, unless the
/// user scrolled up (then a "jump to bottom" button appears). Installed once per
/// transcript element; re-running it scrolls to the bottom (session switch).
const SCROLL_JS: &str = r#"
(function () {
  const t = document.querySelector('.transcript');
  if (!t) return;
  const inner = t.querySelector('.transcript-inner');
  const users = () => inner.querySelectorAll('.user-row').length;
  if (!t.__lc) {
    const st = (t.__lc = { stick: true, userUntil: 0, users: 0 });
    const atBottom = () => t.scrollHeight - t.scrollTop - t.clientHeight < 48;
    const mark = () => st.stick ? t.removeAttribute('data-away') : t.setAttribute('data-away', '1');
    st.toBottom = () => { st.stick = true; t.scrollTop = t.scrollHeight; mark(); };
    t.addEventListener('scroll', () => { st.stick = atBottom(); mark(); }, { passive: true });
    t.addEventListener('wheel', (e) => { if (e.deltaY < 0) { st.stick = false; mark(); } }, { passive: true });
    // Clicks that expand or collapse something shouldn't yank the view.
    t.addEventListener('pointerdown', () => { st.userUntil = Date.now() + 400; });
    const grow = () => {
      const n = users();
      if (n > st.users) st.stick = true; // a new message was sent
      st.users = n;
      if (Date.now() < st.userUntil) st.stick = atBottom();
      else if (st.stick) t.scrollTop = t.scrollHeight;
      mark();
    };
    const ro = new ResizeObserver(grow);
    ro.observe(inner);
    ro.observe(t);
    window.llamaToBottom = () => t.__lc && t.__lc.toBottom();
    // Image previews open below the row when there's no room above it.
    t.addEventListener('mouseover', (e) => {
      const s = e.target.closest && e.target.closest('.step.has-image');
      if (!s) return;
      const room = s.getBoundingClientRect().top - t.getBoundingClientRect().top;
      s.classList.toggle('below', room < 290);
    });
  }
  t.__lc.users = users();
  t.__lc.toBottom();
})();
"#;

/// The newest part of the reasoning, for the one-line preview while thinking.
pub fn reasoning_preview(text: &str) -> String {
    const MAX: usize = 110;
    let line = text
        .lines()
        .map(|l| l.trim())
        .rfind(|l| !l.is_empty())
        .unwrap_or("");
    let line = line.trim_start_matches(['#', '-', '*', '>', ' ']).replace("**", "");
    let n = line.chars().count();
    if n <= MAX {
        return line;
    }
    let tail: String = line.chars().skip(n - MAX).collect();
    // Start at a word boundary.
    let tail = match tail.find(' ') {
        Some(i) if i < 30 => &tail[i + 1..],
        _ => &tail[..],
    };
    format!("…{tail}")
}

#[component]
pub fn ChatView() -> Element {
    let app = use_app();
    let session_id = app.session_id;
    use_effect(move || {
        let _ = session_id();
        document::eval(SCROLL_JS);
    });
    super::automation::count_render("chat");
    let dark = app.config.read().theme != "light";
    let session = app.session.read();
    let run = app.run.read();
    let list = blocks::build_keyed(
        &session.messages,
        &session.tool_results,
        &session.compactions,
        &RunView {
            running: run.running,
            running_tools: &run.running_tools,
            pending: run.waiting_on(),
        },
    );
    // Messages can't be rewound or edited while any session runs (here, or
    // out of sight: this one is read-only then).
    let busy = run.running || (app.read_only)();
    let n = list.len();
    // When the step running right now started (for the spinner line's timer).
    let active_since = run
        .tool_started
        .iter()
        .filter(|(id, _)| run.running_tools.contains(*id))
        .map(|(_, t)| *t)
        .min();
    let todos = session.todos.clone();
    let show_todos =
        !todos.is_empty() && (run.running || todos.iter().any(|t| t.status != "completed"));
    let has_pending = run.pending.is_some();
    let has_question = run.question.is_some();
    let has_plan = run.plan.is_some();
    let read_only = (app.read_only)();
    let empty = session.messages.is_empty() && !run.running;
    let project = session.project.display().to_string();
    let project_path = session.project.clone();
    // A run ended with an error and the model has something left to answer.
    let can_retry = !run.running && !read_only && session.error.is_some() && session.can_retry();
    let core = use_core();

    rsx! {
        div { class: "chat",
            div { class: "transcript",
                div { class: "transcript-inner",
                    if empty {
                        EmptyState { project: project.clone() }
                    }
                    for (i, (key, b)) in list.into_iter().enumerate() {
                        match b {
                            Block::User { idx, text, images, time } => rsx! { UserBubble { key: "{key}", idx, text, images, time, busy } },
                            Block::Reply { text, time } => rsx! { ReplyActions { key: "{key}", text, time } },
                            Block::Notice { task_id, summary, time } => rsx! { TaskNoticeRow { key: "{key}", task_id, summary, time } },
                            Block::Note { summary, time, plan } => rsx! { NoteRow { key: "{key}", summary, time, plan } },
                            Block::Text(t) => {
                                let images = image_versions(&t, &project_path);
                                rsx! { Markdown { key: "{key}", text: t, images, dark, project: project_path.clone() } }
                            }
                            Block::Thinking(t) => rsx! { Thinking { key: "{key}", text: t, live: false } },
                            Block::Compacted(c) => rsx! { CompactedDivider { key: "{key}", compaction: c, dark } },
                            Block::Question(step) => rsx! { QuestionRow { key: "{key}", step } },
                            Block::Plan(step) => rsx! { PlanRow { key: "{key}", step, dark, project: project_path.clone() } },
                            Block::Agent(step) => rsx! { super::subagent::AgentRow { key: "{key}", step, dark, project: project_path.clone() } },
                            Block::Tools(steps) => rsx! {
                                ToolGroup {
                                    key: "{key}",
                                    steps,
                                    since: if i + 1 == n { active_since } else { None },
                                    dark,
                                }
                            },
                        }
                    }
                    if run.running {
                        Streaming { dark, project: project_path.clone() }
                    }
                    if let Some(err) = run.error.clone() {
                        div { class: "error-block",
                            div { class: "error-line",
                                Icon { name: "close", size: 15 }
                                span { class: "error-text-body", "{err}" }
                            }
                            // Like a reply's Copy: shown on hover.
                            if can_retry {
                                div { class: "msg-actions error-actions",
                                    TipButton { icon: "refresh", label: "Retry", onclick: move |_| super::actions::retry(app, core.clone()) }
                                }
                            }
                        }
                    }
                    if show_todos { TaskList { todos } }
                }
            }
            div { class: "dock",
                button { class: "jump-bottom", title: "Scroll to bottom",
                    onclick: move |_| { document::eval("window.llamaToBottom && llamaToBottom()"); },
                    Icon { name: "arrow-down", size: 16 }
                }
                if has_pending { PermissionCard {} }
                if run.running { SecretCard {} }
                if has_question { QuestionCard {} }
                if has_plan { PlanCard {} }
                if read_only { RunningElsewhere {} }
                Composer {}
            }
        }
    }
}

/// A finished piece of assistant text. Re-renders only when the text changes.
#[component]
pub(super) fn Markdown(text: String, images: String, dark: bool, project: std::path::PathBuf) -> Element {
    let _ = images; // only here so a changed image file re-renders the text
    let html = to_html_in(&text, dark, Some(&project));
    rsx! { div { class: "md", dangerous_inner_html: "{html}" } }
}

/// Seconds since `since`, updated once a second while a run is active.
#[component]
pub(super) fn Elapsed(since: Instant) -> Element {
    let app = use_app();
    let _tick = app.tick.read();
    rsx! { span { class: "tg-time", "{elapsed_label(since.elapsed().as_secs())}" } }
}

#[component]
fn EmptyState(project: String) -> Element {
    let app = use_app();
    let has_model = app
        .config
        .read()
        .model_path
        .as_ref()
        .is_some_and(|p| p.is_file());
    let mut view = app.view;
    // Like Claude's new-session card: this session's folder and the latest other
    // ones, three at most, then a row to open another.
    let current = std::path::PathBuf::from(&project);
    let folders: Vec<std::path::PathBuf> = std::iter::once(current.clone())
        .chain(
            app.config
                .read()
                .recent_projects
                .iter()
                .filter(|p| **p != current && p.is_dir())
                .cloned(),
        )
        .take(3)
        .collect();
    rsx! {
        div { class: "empty",
            div { class: "empty-card",
                span { class: "empty-mark", Icon { name: "llama", size: 30 } }
                for f in folders {
                    {
                        let checked = f == current;
                        let title = f.display().to_string();
                        let name = f
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| title.clone());
                        rsx! {
                            button { key: "{title}", class: "empty-folder", title: "{title}",
                                onclick: move |_| super::actions::set_project(app, f.clone()),
                                Icon { name: "folder", size: 17 }
                                span { class: "empty-folder-name", "{name}" }
                                if checked { span { class: "empty-check", Icon { name: "check", size: 17 } } }
                            }
                        }
                    }
                }
                div { class: "empty-sep" }
                button { class: "empty-folder empty-open", onclick: move |_| super::actions::pick_project(app),
                    span { class: "empty-folder-name", "Open folder…" }
                }
            }
            if !has_model {
                p { class: "muted",
                    "No model selected. "
                    a { class: "link", onclick: move |_| view.set(super::state::View::Models), "Choose or download one" }
                    "."
                }
            }
        }
    }
}

/// "just now", "5 minutes ago", "yesterday", …
pub fn ago(t: DateTime<Local>, now: DateTime<Local>) -> String {
    let s = (now - t).num_seconds().max(0);
    match s {
        0..45 => "just now".into(),
        45..90 => "1 minute ago".into(),
        90..3600 => format!("{} minutes ago", (s + 30) / 60),
        3600..5400 => "1 hour ago".into(),
        5400..86_400 => format!("{} hours ago", (s + 1800) / 3600),
        86_400..172_800 => "yesterday".into(),
        172_800..2_592_000 => format!("{} days ago", s / 86_400),
        _ => t.format("%b %-d, %Y").to_string(),
    }
}

/// Relative time, with the full date on hover.
#[component]
fn Ago(time: DateTime<Local>) -> Element {
    let app = use_app();
    let _clock = app.clock.read();
    let full = time.format("%b %-d, %Y, %-I:%M %p").to_string();
    rsx! {
        span { class: "msg-time has-tip",
            "{ago(time, Local::now())}"
            span { class: "tip", span { class: "tip-title", "{full}" } }
        }
    }
}

/// Icon button with a tooltip (a label and, optionally, what it does).
#[component]
fn TipButton(
    icon: String,
    label: String,
    #[props(default)] desc: String,
    onclick: EventHandler<MouseEvent>,
) -> Element {
    rsx! {
        button { class: "msg-btn has-tip", "aria-label": "{label}",
            onclick: move |e| onclick.call(e),
            Icon { name: icon.clone(), size: 16 }
            span { class: if desc.is_empty() { "tip" } else { "tip wide" },
                span { class: "tip-title", "{label}" }
                if !desc.is_empty() { span { class: "tip-desc", "{desc}" } }
            }
        }
    }
}

#[component]
fn CopyAction(text: String) -> Element {
    let mut copied = use_signal(|| false);
    rsx! {
        TipButton {
            icon: if copied() { "check" } else { "copy" },
            label: if copied() { "Copied" } else { "Copy" },
            onclick: move |_| {
                let js = format!("navigator.clipboard.writeText({})", serde_json::to_string(&text).unwrap_or_default());
                document::eval(&js);
                copied.set(true);
                spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                    copied.set(false);
                });
            },
        }
    }
}

/// A background command ended (the model was told): click to see its output.
#[component]
fn TaskNoticeRow(task_id: String, summary: String, time: Option<DateTime<Local>>) -> Element {
    let mut app = use_app();
    let failed = summary.contains(" failed ");
    rsx! {
        div { class: "task-notice",
            button { class: if failed { "task-notice-btn failed" } else { "task-notice-btn" },
                title: "Show output",
                onclick: move |_| app.open_tasks(Some(task_id.clone())),
                Icon { name: "tasks", size: 15 }
                span { "{summary}" }
            }
            if let Some(t) = time { Ago { time: t } }
        }
    }
}

/// A note the app sent to the model (e.g. after a reply was cut off).
#[component]
fn NoteRow(summary: String, time: Option<DateTime<Local>>, plan: bool) -> Element {
    rsx! {
        div { class: "task-notice app-note",
            span { class: "app-note-text",
                Icon { name: if plan { "plan" } else { "refresh" }, size: 15 }
                span { "{summary}" }
            }
            if let Some(t) = time { Ago { time: t } }
        }
    }
}

/// Shown under a finished reply on hover: copy it, and when it was written.
#[component]
fn ReplyActions(text: String, time: Option<DateTime<Local>>) -> Element {
    rsx! {
        div { class: "msg-actions reply",
            CopyAction { text }
            if let Some(t) = time { Ago { time: t } }
        }
    }
}

/// Files listed by name when asking whether to restore them.
const RESTORE_LISTED: usize = 6;

/// Asking whether to restore the files changed since a message, before
/// rewinding to it or resending it edited (`resend`).
#[derive(Clone, PartialEq)]
struct RestoreAsk {
    files: Vec<String>,
    resend: Option<String>,
}

#[component]
fn UserBubble(
    idx: usize,
    text: String,
    images: Vec<ViewImage>,
    time: Option<DateTime<Local>>,
    busy: bool,
) -> Element {
    let mut app = use_app();
    let core = use_core();
    let mut editing = use_signal(|| None::<String>);
    // Files to restore, asked about before rewinding or resending.
    let mut asking = use_signal(|| None::<RestoreAsk>);
    // Hide the hint we append for @file mentions.
    let shown = text
        .split("\n\n(Referenced files:")
        .next()
        .unwrap_or(&text)
        .to_string();
    // The files the agent changed since this message, as the user knows them.
    let changed_files = move || -> Vec<String> {
        let project = app.session.peek().project.clone();
        super::actions::files_to_restore(app, idx)
            .into_iter()
            .map(|b| {
                b.path
                    .strip_prefix(&project)
                    .unwrap_or(&b.path)
                    .display()
                    .to_string()
            })
            .collect()
    };
    let save = {
        let core = core.clone();
        move || {
            if let Some(t) = editing() {
                editing.set(None);
                let files = changed_files();
                if files.is_empty() {
                    super::actions::edit_and_resend(app, core.clone(), idx, t, false);
                } else {
                    asking.set(Some(RestoreAsk { files, resend: Some(t) }));
                }
            }
        }
    };
    let finish = {
        let core = core.clone();
        move |restore: bool| {
            let Some(ask) = asking() else { return };
            asking.set(None);
            match ask.resend {
                Some(t) => super::actions::edit_and_resend(app, core.clone(), idx, t, restore),
                None => super::actions::rewind(app, idx, restore),
            }
        }
    };
    let edit_id = format!("edit-{idx}");
    rsx! {
        div { class: "user-row",
            div { class: "user-col",
                if !images.is_empty() {
                    div { class: "user-images",
                        for im in images.into_iter() {
                            img { key: "{im.key}", class: "user-image", src: "{im.url}", alt: "{im.name}", title: "Open image",
                                onclick: move |_| app.view_image(&im.key) }
                        }
                    }
                }
                if let Some(draft) = editing() {
                    div { class: "user-edit",
                        textarea { id: "{edit_id}", class: "user-edit-input", rows: "3", initial_value: "{draft}",
                            onmounted: move |e| async move { let _ = e.data().set_focus(true).await; },
                            oninput: move |e| editing.set(Some(e.value())),
                            onkeydown: {
                                let mut save = save.clone();
                                move |e: KeyboardEvent| match e.key() {
                                    Key::Enter if !e.modifiers().shift() => { e.prevent_default(); save() }
                                    Key::Escape => editing.set(None),
                                    _ => {}
                                }
                            },
                        }
                        div { class: "user-edit-bar",
                            button { class: "btn", onclick: move |_| editing.set(None), "Cancel" }
                            button { class: "btn primary", onclick: {
                                let mut save = save.clone();
                                move |_| save()
                            }, "Save" }
                        }
                    }
                } else if !shown.trim().is_empty() {
                    div { class: "user-bubble", "{shown}" }
                }
                if let Some(ask) = asking().filter(|_| !busy) {
                    div { class: "restore-ask",
                        div { class: "restore-q", "Restore the files changed since this message?" }
                        div { class: "restore-files",
                            for f in ask.files.iter().take(RESTORE_LISTED) {
                                div { key: "{f}", class: "restore-file", Icon { name: "file", size: 14 } span { "{f}" } }
                            }
                            if ask.files.len() > RESTORE_LISTED {
                                div { class: "restore-more", "and {ask.files.len() - RESTORE_LISTED} more" }
                            }
                        }
                        div { class: "restore-note",
                            "Restoring puts them back as they were before this message. Changes made by commands aren't undone."
                        }
                        div { class: "user-edit-bar",
                            button { class: "btn", onclick: move |_| {
                                asking.set(None);
                                if let Some(t) = ask.resend.clone() { editing.set(Some(t)); }
                            }, "Cancel" }
                            button { class: "btn", onclick: {
                                let mut finish = finish.clone();
                                move |_| finish(false)
                            }, "Keep files" }
                            button { class: "btn primary", onclick: {
                                let mut finish = finish.clone();
                                move |_| finish(true)
                            }, "Restore files" }
                        }
                    }
                }
                if editing().is_none() && asking().is_none() {
                    div { class: "msg-actions",
                        if let Some(t) = time { Ago { time: t } }
                        if !busy {
                            TipButton { icon: "rewind", label: "Rewind to here",
                                desc: "Takes this message and everything after it out of the conversation, and can restore the files changed since.",
                                onclick: move |_| {
                                    let files = changed_files();
                                    if files.is_empty() {
                                        super::actions::rewind(app, idx, false);
                                    } else {
                                        asking.set(Some(RestoreAsk { files, resend: None }));
                                    }
                                } }
                            TipButton { icon: "pencil", label: "Edit",
                                desc: "Saving sends this as your latest message and restarts from here.",
                                onclick: {
                                    let shown = shown.clone();
                                    move |_| editing.set(Some(shown.clone()))
                                } }
                        }
                        CopyAction { text: shown.clone() }
                    }
                }
            }
        }
    }
}

/// Questions the model asked (AskUserQuestion) and the user's answers.
#[component]
fn QuestionRow(step: Step) -> Element {
    let asked: Vec<String> = ask::parse(&step.args)
        .map(|qs| qs.into_iter().map(|q| q.question).collect())
        .unwrap_or_default();
    let answers = match step.result.as_ref().and_then(|r| r.display.clone()) {
        Some(Display::Answers { answers }) => answers,
        _ => Vec::new(),
    };
    let n = asked.len().max(answers.len()).max(1);
    let what = if n == 1 { "a question".to_string() } else { format!("{n} questions") };
    let failed = step.state == StepState::Error && asked.is_empty();
    let (dot, head) = match step.state {
        StepState::Waiting | StepState::Running | StepState::Queued => {
            ("wait", format!("Asking {what} — waiting for your answer"))
        }
        StepState::Done => ("", format!("Asked {what}")),
        StepState::Interrupted => ("off", format!("Asked {what} · stopped")),
        StepState::Error if failed => ("err", "Couldn't ask a question".to_string()),
        StepState::Error => ("off", format!("Asked {what} · dismissed")),
    };
    let error = failed.then(|| step.result.as_ref().map(|r| r.content.clone()).unwrap_or_default());
    let waiting = dot == "wait";
    rsx! {
        div { class: "ask-row",
            div { class: "muted-line static",
                if dot.is_empty() { Icon { name: "ask", size: 16 } } else { span { class: "step-dot {dot}" } }
                span { class: "tg-text", "{head}" }
            }
            if !answers.is_empty() {
                div { class: "ask-pairs",
                    for (i, a) in answers.into_iter().enumerate() {
                        div { key: "{i}", class: "ask-pair",
                            span { class: "ask-pair-q", "{a.question}" }
                            span { class: "ask-pair-a", "{a.answer}" }
                        }
                    }
                }
            } else if !waiting && !asked.is_empty() {
                div { class: "ask-pairs",
                    for (i, q) in asked.into_iter().enumerate() {
                        div { key: "{i}", class: "ask-pair", span { class: "ask-pair-q", "{q}" } }
                    }
                }
            }
            if let Some(e) = error { div { class: "step-output err", pre { "{e}" } } }
        }
    }
}

/// Above the composer of a session that can't run now, because another session's
/// run is active: which one, and a way to go there.
#[component]
fn RunningElsewhere() -> Element {
    let app = use_app();
    let Some((id, waiting)) = (app.live_status)() else {
        return rsx! {};
    };
    // From the sidebar's list (updated on renames); the parked copy is read
    // without subscribing to it, since the run writes it many times a second.
    let title = app
        .sessions
        .read()
        .iter()
        .find(|s| s.id == id)
        .map(|s| s.title.clone())
        .or_else(|| {
            app.parked
                .peek()
                .as_ref()
                .filter(|p| p.session.id == id)
                .map(|p| p.session.title.clone())
        })
        .unwrap_or_else(|| "Another session".into());
    let what = if waiting {
        "is waiting for your answer. This session can't run until that one finishes."
    } else {
        "is running. This session is read-only until it finishes."
    };
    rsx! {
        div { class: "elsewhere",
            if waiting { span { class: "step-dot wait" } } else { Spinner {} }
            span { class: "elsewhere-text", span { class: "elsewhere-title", "“{title}”" } " {what}" }
            button { class: "btn small", onclick: move |_| super::actions::open_session(app, &id), "Go to it" }
        }
    }
}

#[component]
pub(super) fn Thinking(text: String, live: bool) -> Element {
    let mut open = use_signal(|| false);
    rsx! {
        div { class: "thinking",
            button { class: "muted-line", onclick: move |_| open.set(!open()),
                if live { Spinner { kind: "think" } }
                span { class: if live { "shimmer" } else { "" }, if live { "Thinking" } else { "Thought" } }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
            }
            if open() { div { class: "thinking-text", "{text}" } }
        }
    }
}

#[component]
pub(super) fn ToolGroup(steps: Vec<Step>, since: Option<Instant>, dark: bool) -> Element {
    let mut app = use_app();
    // Dev aid: LLAMA_CODE_EXPAND_TOOLS opens every group (for screenshots).
    let mut open = use_signal(|| std::env::var("LLAMA_CODE_EXPAND_TOOLS").is_ok());
    let active = steps.iter().find(|s| {
        matches!(
            s.state,
            StepState::Running | StepState::Waiting | StepState::Queued
        )
    });
    let failed = steps.iter().filter(|s| s.state == StepState::Error).count();
    let edits: Vec<(String, usize, usize)> = steps
        .iter()
        .filter_map(|s| s.diff_stats())
        .map(|(a, d, p)| (p, a, d))
        .collect();
    let headline: Vec<(String, bool)> = match active {
        Some(s) if s.state == StepState::Waiting => {
            vec![(format!("{} — waiting for permission", s.title()), false)]
        }
        // What a long tool says it is doing ("Generating an image — Step 12/25").
        // Read only then, so other groups don't redraw with the run's state.
        Some(s) if s.state == StepState::Running && s.name() == crate::tools::image::NAME => {
            let progress = app.run.read().tool_progress.get(&s.call.id).cloned();
            match progress {
                Some(p) => vec![(format!("{} — {p}", s.title()), false)],
                None => vec![(s.title(), false)],
            }
        }
        Some(s) => vec![(s.title(), false)],
        None => blocks::summary_parts(&steps),
    };
    // The last image the group looked at, shown small on the summary line.
    let thumb = steps.iter().rev().find_map(|s| s.images.last().cloned());
    let is_active = active.is_some();
    // The headline sweeps while a step works, not while it waits for the user.
    let shimmer = active.is_some_and(|s| s.state != StepState::Waiting);
    // "2 of 4" positions for steps that show an image.
    let image_total = steps.iter().filter(|s| !s.images.is_empty()).count();
    let mut seen = 0;
    let image_pos: Vec<Option<(usize, usize)>> = steps
        .iter()
        .map(|s| {
            (!s.images.is_empty()).then(|| {
                seen += 1;
                (seen, image_total)
            })
        })
        .collect();
    rsx! {
        div { class: "tool-group",
            button { class: if is_active { "muted-line active" } else { "muted-line" }, onclick: move |_| open.set(!open()),
                if is_active { Spinner {} }
                span { class: if shimmer { "tg-text shimmer" } else { "tg-text" },
                    for (i, (t, name)) in headline.into_iter().enumerate() {
                        if name { span { key: "{i}", class: "tg-name", "{t}" } } else { span { key: "{i}", "{t}" } }
                    }
                }
                if let Some(t) = since.filter(|_| is_active) { Elapsed { since: t } }
                if failed > 0 && !is_active { span { class: "tg-failed", "· {failed} failed" } }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
                if let Some(im) = thumb.filter(|_| !open() && !is_active) {
                    img { class: "tg-thumb", src: "{im.url}", alt: "{im.name}", title: "Open image",
                        onclick: move |e: MouseEvent| { e.stop_propagation(); app.view_image(&im.key); } }
                }
            }
            if !open() && !edits.is_empty() {
                div { class: "edit-chips",
                    for (path, a, d) in edits.into_iter() {
                        button { class: "edit-chip",
                            onclick: {
                                let path = path.clone();
                                move |_| { app.diff_focus.set(Some(path.clone())); app.pane.set(Some(Pane::Diff)); }
                            },
                            Icon { name: "file", size: 14 }
                            span { "{path}" }
                            span { class: "plus", "+{a}" }
                            span { class: "minus", "-{d}" }
                        }
                    }
                }
            }
            if open() {
                div { class: "tg-panel",
                    for (s, pos) in steps.into_iter().zip(image_pos) {
                        if let Some(t) = s.thought.clone() {
                            div { key: "{s.call.id}-thought", class: "step thought", Thinking { text: t, live: false } }
                        }
                        if let Some(image) = s.images.first().cloned() {
                            ImageStep { key: "{s.call.id}-img", title: s.title(), image, pos }
                        } else {
                            StepView { key: "{s.call.id}", step: s, dark }
                        }
                    }
                }
            }
        }
    }
}

/// A tool step that returned an image: title, thumbnail, a larger preview on
/// hover, and the full viewer on click.
#[component]
fn ImageStep(title: String, image: ViewImage, pos: Option<(usize, usize)>) -> Element {
    let mut app = use_app();
    let key = image.key.clone();
    rsx! {
        div { class: "step has-image",
            button { class: "step-head img-row", title: "Open image",
                onclick: move |_| app.view_image(&key),
                span { class: "step-title", "{title}" }
                Icon { name: "chevron-right", size: 14 }
                img { class: "step-thumb", src: "{image.url}", alt: "" }
            }
            div { class: "img-hover",
                img { src: "{image.url}", alt: "{image.name}" }
                div { class: "img-hover-cap",
                    span { class: "img-hover-name", "{image.name}" }
                    if let Some((k, n)) = pos.filter(|p| p.1 > 1) { span { class: "muted", "{k} of {n}" } }
                }
            }
        }
    }
}

#[component]
fn StepView(step: Step, dark: bool) -> Element {
    let name = step.name().to_string();
    // Commands start collapsed to their description (open one to see it and its
    // output); edits show their diff.
    let default_open = matches!(name.as_str(), "Edit" | "Write" | "TodoWrite")
        || step.state == StepState::Error
        || (name == "Bash" && step.state == StepState::Running);
    let mut open = use_signal(move || default_open);
    let title = step.title();
    let arg = |k: &str| {
        step.args
            .get(k)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    let file = arg("file_path");
    let out = step.result.clone();
    let is_err = out.as_ref().is_some_and(|o| o.is_error);
    let body: Element = match name.as_str() {
        "Bash" => {
            let cmd = arg("command");
            let cmd_html = highlight::highlight(&cmd, "bash", dark);
            let output = out.as_ref().map(|o| o.content.clone()).unwrap_or_default();
            rsx! {
                div { class: "code-block cmd",
                    CopyButton { text: cmd.clone() }
                    pre { code { span { class: "prompt", "$ " } span { dangerous_inner_html: "{cmd_html}" } } }
                }
                if let Some(id) = background_task_id(&output) {
                    BackgroundNote { id }
                } else if out.is_none() && step.state == StepState::Running {
                    LiveOutput {}
                } else if out.is_some() {
                    if output.trim() == "(no output)" {
                        div { class: "step-note", "No output" }
                    } else {
                        div { class: if is_err { "step-output err" } else { "step-output" },
                            CopyButton { text: output.clone() }
                            pre { "{output}" }
                        }
                    }
                }
            }
        }
        "Write" if !is_err => {
            let content = arg("content");
            rsx! {
                div { class: "step-file", "{file}" }
                CodeBlock { code: content, hint: highlight::hint_for_path(&file), dark, added: true }
            }
        }
        "Edit" | "Write" if !is_err => match out.as_ref().and_then(|o| o.display.clone()) {
            Some(Display::Diff { diff, path }) => rsx! {
                div { class: "step-file", "{path}" }
                DiffBlock { diff, path, dark }
            },
            _ => rsx! {},
        },
        "Read" if !is_err => {
            let text = out.as_ref().map(|o| o.content.clone()).unwrap_or_default();
            let mut first = 1usize;
            let mut code = Vec::new();
            for (i, l) in text.lines().enumerate() {
                match l.split_once('\t') {
                    Some((n, rest)) if n.trim().parse::<usize>().is_ok() => {
                        if i == 0 {
                            first = n.trim().parse().unwrap_or(1);
                        }
                        code.push(rest.to_string());
                    }
                    _ => {}
                }
            }
            rsx! { CodeBlock { code: code.join("\n"), hint: highlight::hint_for_path(&file), dark, first_line: first, max_height: 320 } }
        }
        "TodoWrite" => match out.as_ref().and_then(|o| o.display.clone()) {
            Some(Display::Todos { todos }) => rsx! { Checklist { todos } },
            _ => rsx! {},
        },
        _ => {
            let text = out.as_ref().map(|o| o.content.clone()).unwrap_or_default();
            rsx! { div { class: if is_err { "step-output err" } else { "step-output" }, pre { "{text}" } } }
        }
    };
    // Most failed steps already show their output in the body; TodoWrite doesn't.
    let error_text = if is_err && name == "TodoWrite" {
        out.as_ref().map(|o| o.content.clone())
    } else {
        None
    };
    rsx! {
        div { class: "step",
            button { class: "step-head", onclick: move |_| open.set(!open()),
                match step.state {
                    StepState::Running | StepState::Queued => rsx! { Spinner {} },
                    StepState::Error => rsx! { span { class: "step-dot err" } },
                    StepState::Waiting => rsx! { span { class: "step-dot wait" } },
                    StepState::Interrupted => rsx! { span { class: "step-dot off" } },
                    StepState::Done => rsx! {},
                }
                span { "{title}" }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
            }
            if open() {
                div { class: "step-body",
                    {body}
                    if let Some(e) = error_text { div { class: "step-output err", pre { "{e}" } } }
                }
            }
        }
    }
}

/// The task id in Bash's reply to `run_in_background`.
fn background_task_id(output: &str) -> Option<String> {
    let rest = output.strip_prefix("Started background task ")?;
    Some(rest.split(['.', ' ']).next()?.to_string())
}

/// Output of the command running right now, as it arrives.
#[component]
fn LiveOutput() -> Element {
    let app = use_app();
    let _rev = app.tasks_rev.read();
    let owner = (app.session_id)();
    let text = crate::tools::tasks::registry()
        .latest(&owner)
        .filter(|t| t.status() == crate::tools::tasks::TaskStatus::Running && (!t.background || t.is_interactive()))
        .map(|t| t.output_tail(16 * 1024))
        .unwrap_or_default();
    // Show the end of long output.
    let tail: String = {
        let lines: Vec<&str> = text.trim_end().lines().collect();
        lines[lines.len().saturating_sub(40)..].join("\n")
    };
    if tail.trim().is_empty() {
        return rsx! {};
    }
    rsx! { div { class: "step-output live", pre { "{tail}" } } }
}

/// A command the model started in the background: its state and a link to it.
#[component]
fn BackgroundNote(id: String) -> Element {
    let mut app = use_app();
    let _rev = app.tasks_rev.read();
    let task = crate::tools::tasks::registry().get(&id).map(|t| t.view());
    let state = match task.as_ref().map(|t| t.status) {
        Some(crate::tools::tasks::TaskStatus::Running) => "Running in the background".to_string(),
        Some(s) => format!("Background task {}", s.label()),
        None => "Background task".to_string(),
    };
    rsx! {
        button { class: "bg-note", onclick: move |_| app.open_tasks(Some(id.clone())),
            Icon { name: "tasks", size: 15 }
            span { "{state}" }
            span { class: "link", "Show output" }
        }
    }
}

#[component]
pub fn CopyButton(text: String) -> Element {
    let mut copied = use_signal(|| false);
    rsx! {
        button { class: "copy-btn", title: "Copy",
            onclick: move |e: MouseEvent| {
                e.stop_propagation();
                let js = format!("navigator.clipboard.writeText({})", serde_json::to_string(&text).unwrap_or_default());
                document::eval(&js);
                copied.set(true);
            },
            Icon { name: if copied() { "check" } else { "copy" }, size: 15 }
        }
    }
}

/// The reply being generated: live reasoning, text and what the agent is doing.
/// Reads the stream itself, so new text re-renders only this part.
#[component]
fn Streaming(dark: bool, project: std::path::PathBuf) -> Element {
    let app = use_app();
    super::automation::count_render("streaming");
    let stream = app.stream.read();
    let run = app.run.read();
    let content = &stream.content;
    let reasoning = &stream.reasoning;
    let busy_tool = !run.running_tools.is_empty() || run.waiting();
    let since = run.phase.or(run.started);
    // Finished blocks keep their DOM; only the last one (still growing) changes,
    // so WebKit re-lays-out and repaints just that part on each update instead
    // of the whole reply.
    let parts: Vec<String> = super::markdown::split_blocks(content)
        .into_iter()
        .map(str::to_string)
        .collect();
    let thinking_now = !reasoning.is_empty()
        && content.is_empty()
        && stream.tool.is_none()
        && run.status.is_none()
        && !busy_tool;
    let line = if let Some(s) = run.status.clone() {
        Some(s)
    } else if let Some(t) = &stream.tool {
        Some(format!("Preparing {t}"))
    } else if content.is_empty() && !busy_tool && !thinking_now {
        Some("Working".to_string())
    } else {
        None
    };
    rsx! {
        if !reasoning.is_empty() {
            LiveThinking { text: reasoning.clone(), active: thinking_now, since }
        }
        if !content.is_empty() {
            div { class: "md",
                for (i, text) in parts.into_iter().enumerate() {
                    MdPart { key: "{i}", text, dark, project: project.clone() }
                }
            }
        }
        if let Some(l) = line {
            div { class: "muted-line active",
                Spinner {}
                span { class: "tg-text shimmer", "{l}" }
                if let Some(t) = since { Elapsed { since: t } }
            }
        }
    }
}

/// The versioned URLs of the local images `text` shows (see `localimg::url_for`).
/// Passed to `Markdown` so that the same text re-renders, with new image URLs,
/// when one of its image files was rewritten.
fn image_versions(text: &str, project: &std::path::Path) -> String {
    if !text.contains("![") {
        return String::new();
    }
    super::markdown::image_urls(text, Some(project))
        .into_iter()
        .map(|(_, url)| url)
        .collect::<Vec<_>>()
        .join(" ")
}

/// One top-level block of a reply that is still streaming (see `Streaming`).
#[component]
fn MdPart(text: String, dark: bool, project: std::path::PathBuf) -> Element {
    let html = to_html_in(&text, dark, Some(&project));
    rsx! { div { class: "md-part", dangerous_inner_html: "{html}" } }
}

/// Reasoning of the message being generated: while the model is thinking it
/// shows a spinner and, collapsed, the latest line of its reasoning.
#[component]
fn LiveThinking(text: String, active: bool, since: Option<Instant>) -> Element {
    let mut open = use_signal(|| false);
    let preview = if active && !open() {
        reasoning_preview(&text)
    } else {
        String::new()
    };
    rsx! {
        div { class: "thinking live",
            button { class: "muted-line", onclick: move |_| open.set(!open()),
                if active { Spinner { kind: "think" } }
                span { class: if active { "shimmer" } else { "" }, if active { "Thinking" } else { "Thought" } }
                if let Some(t) = since.filter(|_| active) { Elapsed { since: t } }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
            }
            if open() {
                div { class: "thinking-text", div { "{text}" } }
            } else if !preview.is_empty() {
                div { class: "thinking-preview", span { "{preview}" } }
            }
        }
    }
}

#[component]
fn Checklist(todos: Vec<Todo>) -> Element {
    rsx! {
        ul { class: "checklist",
            for (i, t) in todos.into_iter().enumerate() {
                li { key: "{i}", class: "check-item {t.status}",
                    span { class: "check-box",
                        if t.status == "completed" { Icon { name: "check", size: 12 } }
                    }
                    span { "{t.content}" }
                }
            }
        }
    }
}

#[component]
fn TaskList(todos: Vec<Todo>) -> Element {
    let done = todos.iter().filter(|t| t.status == "completed").count();
    let total = todos.len();
    rsx! {
        div { class: "tasklist",
            div { class: "tasklist-head", span { "Tasks" } span { class: "muted", "{done} of {total}" } }
            Checklist { todos }
        }
    }
}

#[component]
pub(super) fn CompactedDivider(compaction: crate::agent::compact::Compaction, dark: bool) -> Element {
    let mut open = use_signal(|| false);
    let mut doc = String::new();
    if let Some(f) = compaction.focus.as_deref() {
        doc.push_str(&format!("*Focus: {f}*\n\n"));
    }
    doc.push_str(compaction.summary.trim());
    if !compaction.ledger.trim().is_empty() {
        doc.push_str("\n\n## Recorded state\n\n");
        doc.push_str(compaction.ledger.trim());
    }
    if !compaction.restored.is_empty() {
        doc.push_str("\n\n## Files restored\n\n");
        for f in &compaction.restored {
            doc.push_str(&format!("- `{}`\n", f.path));
        }
    }
    let html = to_html(&doc, dark);
    let k = |n: u64| {
        if n >= 1000 {
            format!("{:.1}k", n as f64 / 1000.0)
        } else {
            n.to_string()
        }
    };
    let label = if compaction.manual {
        "Conversation compacted"
    } else {
        "Context compacted automatically"
    };
    rsx! {
        div { class: "compact-divider",
            button { class: "compact-line", onclick: move |_| open.set(!open()),
                span { class: "compact-rule" }
                span { class: "compact-label",
                    "{label}"
                    span { class: "muted", " · ~{k(compaction.tokens_before)} → ~{k(compaction.tokens_after)} tokens" }
                    Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 13 }
                }
                span { class: "compact-rule" }
            }
            if open() {
                div { class: "compact-summary md", dangerous_inner_html: "{html}" }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ago, reasoning_preview};
    use chrono::Local;

    #[test]
    fn relative_times() {
        let now = Local::now();
        let m = |s: i64| ago(now - chrono::Duration::seconds(s), now);
        assert_eq!(m(5), "just now");
        assert_eq!(m(60), "1 minute ago");
        assert_eq!(m(13 * 60), "13 minutes ago");
        assert_eq!(m(3 * 3600), "3 hours ago");
        assert_eq!(m(30 * 3600), "yesterday");
        assert_eq!(m(4 * 86_400), "4 days ago");
    }

    #[test]
    fn preview_shows_latest_line_tail() {
        assert_eq!(reasoning_preview(""), "");
        assert_eq!(
            reasoning_preview("First idea.\n\n**Plan:** read the file\n  "),
            "Plan: read the file"
        );
        let long = format!("start {}end of thought", "word ".repeat(80));
        let p = reasoning_preview(&long);
        assert!(p.starts_with('…'), "{p}");
        assert!(p.ends_with("end of thought"));
        assert!(p.chars().count() <= 111);
        assert!(!p[3..].starts_with(' '));
    }
}
