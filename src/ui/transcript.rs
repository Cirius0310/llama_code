//! Conversation view: user bubbles, assistant text, grouped tool calls.

use dioxus::prelude::*;

use super::blocks::{self, Block, RunView, Step, StepState, ViewImage};
use super::composer::Composer;
use super::diffview::{CodeBlock, DiffBlock};
use super::highlight;
use super::icons::{Icon, Spinner};
use super::markdown::{to_html, to_html_in};
use super::permission::PermissionCard;
use super::state::{Pane, use_app};
use crate::tools::{Display, Todo};

fn elapsed_label(secs: u64) -> String {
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
    let session_id = use_memo(move || app.session.read().id.clone());
    use_effect(move || {
        let _ = session_id();
        document::eval(SCROLL_JS);
    });
    let _tick = app.tick.read();
    let dark = app.config.read().theme != "light";
    let session = app.session.read();
    let run = app.run.read();
    let list = blocks::build(
        &session.messages,
        &session.tool_results,
        &session.compactions,
        &RunView {
            running: run.running,
            running_tools: &run.running_tools,
            pending: run.pending.as_ref().map(|p| p.id.as_str()),
        },
    );
    let n = list.len();
    // Elapsed time of the step currently running (for the spinner line).
    let active_elapsed = run
        .tool_started
        .iter()
        .filter(|(id, _)| run.running_tools.contains(*id))
        .map(|(_, t)| t.elapsed().as_secs())
        .max();
    let phase_elapsed = run
        .phase
        .or(run.started)
        .map(|t| t.elapsed().as_secs())
        .unwrap_or(0);
    let todos = session.todos.clone();
    let show_todos =
        !todos.is_empty() && (run.running || todos.iter().any(|t| t.status != "completed"));
    let has_pending = run.pending.is_some();
    let empty = session.messages.is_empty() && !run.running;
    let project = session.project.display().to_string();
    let project_path = session.project.clone();

    rsx! {
        div { class: "chat",
            div { class: "transcript",
                div { class: "transcript-inner",
                    if empty {
                        EmptyState { project: project.clone() }
                    }
                    for (i, b) in list.into_iter().enumerate() {
                        match b {
                            Block::User(t, imgs) => rsx! { UserBubble { key: "{i}", text: t, images: imgs } },
                            Block::Text(t) => rsx! { div { key: "{i}", class: "md", dangerous_inner_html: to_html_in(&t, dark, Some(&project_path)) } },
                            Block::Thinking(t) => rsx! { Thinking { key: "{i}", text: t, live: false } },
                            Block::Compacted(c) => rsx! { CompactedDivider { key: "{i}", compaction: c, dark } },
                            Block::Tools(steps) => rsx! {
                                ToolGroup {
                                    key: "{i}",
                                    steps,
                                    elapsed: if i + 1 == n { active_elapsed } else { None },
                                    dark,
                                }
                            },
                        }
                    }
                    if run.running {
                        Streaming {
                            content: run.content.clone(),
                            reasoning: run.reasoning.clone(),
                            tool: run.streaming_tool.clone(),
                            status: run.status.clone(),
                            busy_tool: !run.running_tools.is_empty() || has_pending,
                            elapsed: phase_elapsed,
                            dark,
                            project: project_path.clone(),
                        }
                    }
                    if let Some(err) = run.error.clone() {
                        div { class: "error-line", Icon { name: "close", size: 15 } span { "{err}" } }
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
                Composer {}
            }
        }
    }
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
    let name = std::path::Path::new(&project)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or(project.clone());
    rsx! {
        div { class: "empty",
            div { class: "empty-mark", Icon { name: "llama", size: 40 } }
            h1 { "What should we work on?" }
            button { class: "empty-folder", title: "{project}", onclick: move |_| super::actions::pick_project(app),
                Icon { name: "folder", size: 16 } span { "{name}" } Icon { name: "chevron-down", size: 14 }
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

#[component]
fn UserBubble(text: String, images: Vec<ViewImage>) -> Element {
    let mut app = use_app();
    // Hide the hint we append for @file mentions.
    let shown = text
        .split("\n\n(Referenced files:")
        .next()
        .unwrap_or(&text)
        .to_string();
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
                if !shown.trim().is_empty() {
                    div { class: "user-bubble", "{shown}" }
                }
            }
        }
    }
}

#[component]
fn Thinking(text: String, live: bool) -> Element {
    let mut open = use_signal(|| false);
    rsx! {
        div { class: "thinking",
            button { class: "muted-line", onclick: move |_| open.set(!open()),
                if live { Spinner {} }
                span { if live { "Thinking" } else { "Thought" } }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
            }
            if open() { div { class: "thinking-text", "{text}" } }
        }
    }
}

#[component]
fn ToolGroup(steps: Vec<Step>, elapsed: Option<u64>, dark: bool) -> Element {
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
    let headline = match active {
        Some(s) if s.state == StepState::Waiting => {
            format!("{} — waiting for permission", s.title())
        }
        Some(s) => s.title(),
        None => blocks::summarize(&steps),
    };
    let is_active = active.is_some();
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
                span { class: "tg-text", "{headline}" }
                if let Some(e) = elapsed.filter(|_| is_active) { span { class: "tg-time", "{elapsed_label(e)}" } }
                if failed > 0 && !is_active { span { class: "tg-failed", "· {failed} failed" } }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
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
    let default_open = matches!(name.as_str(), "Bash" | "Edit" | "Write" | "TodoWrite")
        || step.state == StepState::Error;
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
                if out.is_some() {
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

#[component]
fn Streaming(
    content: String,
    reasoning: String,
    tool: Option<String>,
    status: Option<String>,
    busy_tool: bool,
    elapsed: u64,
    dark: bool,
    project: std::path::PathBuf,
) -> Element {
    let html = to_html_in(&content, dark, Some(&project));
    let thinking_now = !reasoning.is_empty()
        && content.is_empty()
        && tool.is_none()
        && status.is_none()
        && !busy_tool;
    let line = if let Some(s) = status {
        Some(s)
    } else if let Some(t) = tool {
        Some(format!("Preparing {t}"))
    } else if content.is_empty() && !busy_tool && !thinking_now {
        Some("Working".to_string())
    } else {
        None
    };
    rsx! {
        if !reasoning.is_empty() {
            LiveThinking { text: reasoning, active: thinking_now, elapsed }
        }
        if !content.is_empty() {
            div { class: "md", dangerous_inner_html: "{html}" }
        }
        if let Some(l) = line {
            div { class: "muted-line active",
                Spinner {}
                span { class: "tg-text", "{l}" }
                span { class: "tg-time", "{elapsed_label(elapsed)}" }
            }
        }
    }
}

/// Reasoning of the message being generated: while the model is thinking it
/// shows a spinner and, collapsed, the latest line of its reasoning.
#[component]
fn LiveThinking(text: String, active: bool, elapsed: u64) -> Element {
    let mut open = use_signal(|| false);
    let preview = if active && !open() {
        reasoning_preview(&text)
    } else {
        String::new()
    };
    rsx! {
        div { class: "thinking live",
            button { class: "muted-line", onclick: move |_| open.set(!open()),
                if active { Spinner {} }
                span { if active { "Thinking" } else { "Thought" } }
                if active { span { class: "tg-time", "{elapsed_label(elapsed)}" } }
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
fn CompactedDivider(compaction: crate::agent::compact::Compaction, dark: bool) -> Element {
    let mut open = use_signal(|| false);
    let html = to_html(&compaction.summary, dark);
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
    use super::reasoning_preview;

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
