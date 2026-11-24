//! Transcript, tool cards, permission prompt, task list and composer.

use std::path::PathBuf;

use dioxus::prelude::*;
use serde_json::Value;

use super::actions;
use super::markdown::to_html;
use super::state::{ServerStatus, use_app, use_core};
use crate::agent::PermissionReply;
use crate::agent::permissions::{PermissionMode, rule_key};
use crate::llama::client::{ChatMessage, ToolCall};
use crate::llama::server::model_alias;
use crate::models::download;
use crate::tools::{self, Display, Todo, ToolContext, ToolOutput};

#[component]
pub fn ChatView() -> Element {
    let app = use_app();
    let session = app.session.read();
    let run = app.run.read();
    let project = session.project.to_string_lossy().to_string();
    let pending_id = run.pending.as_ref().map(|p| p.id.clone());
    let has_pending = run.pending.is_some();
    let todos = session.todos.clone();
    let show_todos = !todos.is_empty() && todos.iter().any(|t| t.status != "completed");

    rsx! {
        div { class: "chat",
            TopBar {}
            div { class: "transcript",
                div { class: "transcript-inner",
                    if session.messages.is_empty() && !run.running {
                        EmptyState { project: project.clone() }
                    }
                    for (i, m) in session.messages.iter().enumerate() {
                        if m.role == "user" {
                            UserMessage { key: "{i}", text: m.content.clone().unwrap_or_default() }
                        } else if m.role == "assistant" {
                            AssistantMessage {
                                key: "{i}",
                                msg: m.clone(),
                                results: m.tool_calls.as_ref().map(|calls| calls.iter().map(|c| session.tool_results.get(&c.id).cloned()).collect()).unwrap_or_default(),
                                running: m.tool_calls.as_ref().map(|calls| calls.iter().map(|c| run.running_tools.contains(&c.id)).collect()).unwrap_or_default(),
                                pending_id: pending_id.clone(),
                                project: project.clone(),
                                live: run.running,
                            }
                        }
                    }
                    if run.running {
                        StreamingBlock {
                            content: run.content.clone(),
                            reasoning: run.reasoning.clone(),
                            tool: run.streaming_tool.clone(),
                            status: run.status.clone(),
                            waiting: has_pending,
                        }
                    }
                    if let Some(err) = run.error.clone() {
                        div { class: "error-box",
                            span { class: "error-icon", "!" }
                            div { class: "error-text", "{err}" }
                        }
                    }
                }
            }
            div { class: "bottom-dock",
                if show_todos { TaskList { todos } }
                if has_pending { PermissionCard {} }
                Composer {}
            }
        }
    }
}

#[component]
fn TopBar() -> Element {
    let app = use_app();
    let session = app.session.read();
    let title = session.title.clone();
    let project = session.project.to_string_lossy().to_string();
    let status = app.server.read().clone();
    let (dot, label) = match &status {
        ServerStatus::Stopped => ("dot-idle", "Server idle".to_string()),
        ServerStatus::Starting(s) => ("dot-busy", s.clone()),
        ServerStatus::Ready { model, .. } => ("dot-ok", model.clone()),
        ServerStatus::Error(_) => ("dot-err", "Server error".to_string()),
    };
    rsx! {
        div { class: "topbar",
            div { class: "topbar-title",
                span { class: "title-text", "{title}" }
                span { class: "title-path", "{project}" }
            }
            div { class: "status-pill", title: "{label}",
                span { class: "dot {dot}" }
                span { class: "status-text", "{label}" }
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
    rsx! {
        div { class: "empty",
            div { class: "empty-logo", "🦙" }
            h1 { "What are we building?" }
            p { class: "muted", "Working in " code { "{project}" } }
            if !has_model {
                p { class: "muted",
                    "No model selected yet. "
                    a { class: "link", onclick: move |_| view.set(super::state::View::Models), "Download or choose a model" }
                    " to get started."
                }
            }
            div { class: "empty-hints",
                div { class: "hint", "Explain how this project is structured" }
                div { class: "hint", "Find and fix the failing tests" }
                div { class: "hint", "Add a --verbose flag to the CLI" }
            }
        }
    }
}

#[component]
fn UserMessage(text: String) -> Element {
    rsx! {
        div { class: "msg-user",
            div { class: "msg-user-bubble", "{text}" }
        }
    }
}

#[component]
fn AssistantMessage(
    msg: ChatMessage,
    results: Vec<Option<ToolOutput>>,
    running: Vec<bool>,
    pending_id: Option<String>,
    project: String,
    live: bool,
) -> Element {
    let html = msg.content.as_deref().map(to_html).unwrap_or_default();
    let reasoning = msg.reasoning_content.clone().unwrap_or_default();
    let calls = msg.tool_calls.clone().unwrap_or_default();
    rsx! {
        div { class: "msg-assistant",
            if !reasoning.trim().is_empty() {
                details { class: "thinking",
                    summary { "Thought" }
                    div { class: "thinking-body", "{reasoning}" }
                }
            }
            if !html.is_empty() {
                div { class: "md", dangerous_inner_html: "{html}" }
            }
            for (i, call) in calls.into_iter().enumerate() {
                ToolCard {
                    key: "{call.id}",
                    state: tool_state(&call, results.get(i).cloned().flatten().as_ref(), running.get(i).copied().unwrap_or(false), pending_id.as_deref(), live),
                    result: results.get(i).cloned().flatten(),
                    call,
                    project: project.clone(),
                }
            }
        }
    }
}

fn tool_state(
    call: &ToolCall,
    result: Option<&ToolOutput>,
    running: bool,
    pending: Option<&str>,
    live: bool,
) -> String {
    match result {
        Some(r) if r.is_error => "error".into(),
        Some(_) => "done".into(),
        None if pending == Some(call.id.as_str()) => "waiting".into(),
        None if running => "running".into(),
        None if live => "queued".into(),
        None => "error".into(),
    }
}

fn tool_icon(name: &str) -> &'static str {
    match name {
        "Read" => "📄",
        "Write" => "✏️",
        "Edit" => "✏️",
        "Bash" => "⌘",
        "Glob" | "Grep" => "🔍",
        "LS" => "📁",
        "TodoWrite" => "☑",
        _ => "⚙",
    }
}

fn result_hint(name: &str, out: &ToolOutput) -> String {
    if out.is_error {
        return out
            .content
            .lines()
            .next()
            .unwrap_or("Error")
            .chars()
            .take(140)
            .collect();
    }
    let lines = out.content.lines().count();
    match name {
        "Read" => format!(
            "Read {} lines",
            out.content.lines().filter(|l| l.contains('\t')).count()
        ),
        "Glob" | "Grep" | "LS" => {
            if out.content.starts_with("No ") {
                out.content.clone()
            } else {
                format!("{lines} results")
            }
        }
        "Bash" => {
            let first = out
                .content
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(120)
                .collect::<String>();
            if lines > 1 {
                format!("{first}  (+{} lines)", lines - 1)
            } else {
                first
            }
        }
        _ => out
            .content
            .lines()
            .next()
            .unwrap_or("")
            .chars()
            .take(140)
            .collect(),
    }
}

#[component]
fn ToolCard(call: ToolCall, result: Option<ToolOutput>, state: String, project: String) -> Element {
    let name = call.function.name.clone();
    let args: Value = tools::parse_args(&call.function.arguments).unwrap_or(Value::Null);
    let ctx = ToolContext::new(PathBuf::from(&project));
    let summary = tools::summarize(&name, &args, Some(&ctx));
    let has_diff = matches!(
        result.as_ref().and_then(|r| r.display.as_ref()),
        Some(Display::Diff { .. })
    );
    let mut expanded = use_signal(|| false);
    let open = expanded();
    let show_diff_inline = has_diff;
    let hint = result
        .as_ref()
        .map(|r| result_hint(&name, r))
        .unwrap_or_else(|| match state.as_str() {
            "running" => "Running…".into(),
            "waiting" => "Waiting for permission".into(),
            "queued" => "Queued".into(),
            _ => "Interrupted".into(),
        });
    let command = if name == "Bash" {
        args.get("command")
            .and_then(|c| c.as_str())
            .map(String::from)
    } else {
        None
    };

    rsx! {
        div { class: "tool tool-{state}",
            div { class: "tool-head", onclick: move |_| expanded.set(!expanded()),
                span { class: "tool-bullet" }
                span { class: "tool-icon", "{tool_icon(&name)}" }
                span { class: "tool-name", "{name}" }
                span { class: "tool-summary", "{summary}" }
                span { class: "tool-chevron", if open { "▾" } else { "▸" } }
            }
            if !show_diff_inline || result.as_ref().is_some_and(|r| r.is_error) {
                div { class: "tool-hint", span { class: "elbow", "⎿" } span { "{hint}" } }
            }
            if let Some(Display::Diff { diff, .. }) = result.as_ref().and_then(|r| r.display.clone()) {
                if !result.as_ref().is_some_and(|r| r.is_error) {
                    DiffView { diff, collapsed: !open }
                }
            }
            if let Some(Display::Todos { todos }) = result.as_ref().and_then(|r| r.display.clone()) {
                if open { TodoChecklist { todos } }
            }
            if open {
                div { class: "tool-body",
                    if let Some(cmd) = command.clone() {
                        pre { class: "tool-cmd", "$ {cmd}" }
                    }
                    if let Some(r) = result.clone() {
                        if !has_diff || r.is_error {
                            pre { class: if r.is_error { "tool-output err" } else { "tool-output" }, "{r.content}" }
                        }
                    } else {
                        pre { class: "tool-output", "{serde_json::to_string_pretty(&args).unwrap_or_default()}" }
                    }
                }
            }
        }
    }
}

#[component]
fn DiffView(diff: String, collapsed: bool) -> Element {
    let lines: Vec<(String, String)> = diff
        .lines()
        .filter(|l| !l.starts_with("---") && !l.starts_with("+++") && !l.starts_with('\\'))
        .map(|l| {
            let class = if l.starts_with("@@") {
                "d-hunk"
            } else if l.starts_with('+') {
                "d-add"
            } else if l.starts_with('-') {
                "d-del"
            } else {
                "d-ctx"
            };
            (class.to_string(), l.to_string())
        })
        .collect();
    let added = lines.iter().filter(|l| l.0 == "d-add").count();
    let removed = lines.iter().filter(|l| l.0 == "d-del").count();
    let max = if collapsed { 40 } else { usize::MAX };
    let hidden = lines.len().saturating_sub(max);
    rsx! {
        div { class: "diff",
            div { class: "diff-stats",
                span { class: "d-add-count", "+{added}" }
                span { class: "d-del-count", "-{removed}" }
            }
            div { class: "diff-lines",
                for (i, (class, text)) in lines.into_iter().take(max).enumerate() {
                    div { key: "{i}", class: "dl {class}", "{text}" }
                }
                if hidden > 0 {
                    div { class: "dl d-more", "… {hidden} more lines (click the header to expand)" }
                }
            }
        }
    }
}

#[component]
fn TodoChecklist(todos: Vec<Todo>) -> Element {
    rsx! {
        ul { class: "todo-list",
            for (i, t) in todos.into_iter().enumerate() {
                li { key: "{i}", class: "todo todo-{t.status}",
                    span { class: "todo-box",
                        match t.status.as_str() {
                            "completed" => "✓",
                            "in_progress" => "◐",
                            _ => "○",
                        }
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
    let mut open = use_signal(|| true);
    rsx! {
        div { class: "tasklist",
            div { class: "tasklist-head", onclick: move |_| open.set(!open()),
                span { "Tasks" }
                span { class: "muted", "{done}/{total}" }
                span { class: "tool-chevron", if open() { "▾" } else { "▸" } }
            }
            if open() { TodoChecklist { todos } }
        }
    }
}

#[component]
fn StreamingBlock(
    content: String,
    reasoning: String,
    tool: Option<String>,
    status: Option<String>,
    waiting: bool,
) -> Element {
    let html = to_html(&content);
    rsx! {
        div { class: "msg-assistant streaming",
            if !reasoning.is_empty() {
                details { class: "thinking", open: content.is_empty(),
                    summary { "Thinking…" }
                    div { class: "thinking-body", "{reasoning}" }
                }
            }
            if !content.is_empty() {
                div { class: "md", dangerous_inner_html: "{html}" }
            }
            if let Some(t) = tool {
                div { class: "working", span { class: "spinner" } "Preparing {t}…" }
            } else if let Some(s) = status {
                div { class: "working", span { class: "spinner" } "{s}" }
            } else if content.is_empty() && reasoning.is_empty() && !waiting {
                div { class: "working", span { class: "spinner" } "Working…" }
            }
        }
    }
}

#[component]
fn PermissionCard() -> Element {
    let app = use_app();
    let mut feedback = use_signal(String::new);
    let run = app.run.read();
    let Some(p) = run.pending.as_ref() else {
        return rsx! {};
    };
    let name = p.name.clone();
    let args = p.args.clone();
    let project = app.session.read().project.clone();
    let ctx = ToolContext::new(project);
    let summary = tools::summarize(&name, &args, Some(&ctx));
    let rule = rule_key(&name, &args);
    let always_label = match name.as_str() {
        "Edit" | "Write" => "Allow all edits this session".to_string(),
        _ => format!("Always allow {rule}"),
    };
    let preview: Element = match name.as_str() {
        "Bash" => {
            let cmd = args
                .get("command")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            rsx! { pre { class: "perm-cmd", "$ {cmd}" } }
        }
        "Edit" => {
            let old = args
                .get("old_string")
                .and_then(|c| c.as_str())
                .unwrap_or("");
            let new = args
                .get("new_string")
                .and_then(|c| c.as_str())
                .unwrap_or("");
            let diff = crate::tools::fs::unified_diff(&summary, old, new);
            rsx! { DiffView { diff, collapsed: true } }
        }
        "Write" => {
            let content = args.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let path = ctx.resolve(args.get("file_path").and_then(|c| c.as_str()).unwrap_or(""));
            let old = std::fs::read_to_string(&path).unwrap_or_default();
            let diff = crate::tools::fs::unified_diff(&summary, &old, content);
            rsx! { DiffView { diff, collapsed: true } }
        }
        _ => {
            let json = serde_json::to_string_pretty(&args).unwrap_or_default();
            rsx! { pre { class: "perm-cmd", "{json}" } }
        }
    };
    let verb = match name.as_str() {
        "Bash" => "run this command",
        "Edit" => "make this edit",
        "Write" => "write this file",
        _ => "use this tool",
    };
    rsx! {
        div { class: "perm-card",
            div { class: "perm-title",
                span { class: "perm-icon", "{tool_icon(&name)}" }
                span { "Allow Llama Code to {verb}?" }
                span { class: "perm-target", "{name} · {summary}" }
            }
            {preview}
            div { class: "perm-actions",
                button { class: "btn primary", autofocus: true,
                    onclick: move |_| actions::reply_permission(app, PermissionReply::Allow),
                    "Allow once"
                }
                button { class: "btn",
                    onclick: move |_| actions::reply_permission(app, PermissionReply::AlwaysAllow),
                    "{always_label}"
                }
                input { class: "perm-feedback", placeholder: "Tell it what to do instead (optional)",
                    value: "{feedback}",
                    oninput: move |e| feedback.set(e.value()),
                    onkeydown: move |e: KeyboardEvent| {
                        if e.key() == Key::Enter {
                            let f = feedback();
                            feedback.set(String::new());
                            actions::reply_permission(app, PermissionReply::Deny(Some(f)));
                        }
                    },
                }
                button { class: "btn danger",
                    onclick: move |_| {
                        let f = feedback();
                        feedback.set(String::new());
                        actions::reply_permission(app, PermissionReply::Deny(Some(f)));
                    },
                    "Deny"
                }
            }
        }
    }
}

#[component]
fn Composer() -> Element {
    let app = use_app();
    let core = use_core();
    let mut text = use_signal(String::new);
    let running = app.run.read().running;
    let mode = app.config.read().permission_mode;
    let project_name = app
        .session
        .read()
        .project
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "/".into());
    let core_a = core.clone();
    let core_b = core.clone();
    let mut config = app.config;
    let mode_shared = core.mode.clone();
    let can_send = !text.read().trim().is_empty() && !running;

    rsx! {
        div { class: "composer",
            textarea {
                class: "composer-input",
                placeholder: if running { "Working… (you can type your next message)" } else { "Describe a task or ask a question" },
                value: "{text}",
                rows: "3",
                autofocus: true,
                oninput: move |e| text.set(e.value()),
                onkeydown: move |e: KeyboardEvent| {
                    if e.key() == Key::Enter && !e.modifiers().shift() {
                        e.prevent_default();
                        if !app.run.read().running {
                            let t = text();
                            if !t.trim().is_empty() {
                                text.set(String::new());
                                actions::send_message(app, core_a.clone(), t);
                            }
                        }
                    }
                },
            }
            div { class: "composer-bar",
                button { class: "chip", title: "Change project folder",
                    onclick: move |_| actions::pick_project(app),
                    span { "📁" }
                    span { "{project_name}" }
                }
                select { class: "chip select mode-{mode.key()}",
                    title: "Permission mode",
                    onchange: move |e| {
                        let m = PermissionMode::from_key(&e.value());
                        *mode_shared.lock().unwrap() = m;
                        config.write().permission_mode = m;
                        app.save_config();
                    },
                    for m in PermissionMode::ALL {
                        option { value: "{m.key()}", selected: m == mode, "{m.label()}" }
                    }
                }
                ModelPicker {}
                div { class: "spacer" }
                ContextMeter {}
                if running {
                    button { class: "send-btn stop", title: "Stop", onclick: move |_| actions::stop(app), "■" }
                } else {
                    button { class: "send-btn", title: "Send (Enter)", disabled: !can_send,
                        onclick: move |_| {
                            let t = text();
                            text.set(String::new());
                            actions::send_message(app, core_b.clone(), t);
                        },
                        "↑"
                    }
                }
            }
        }
    }
}

#[component]
fn ModelPicker() -> Element {
    let app = use_app();
    let rev = app.models_rev;
    let models = use_memo(move || {
        let _ = rev.read();
        download::local_models()
    });
    let current = app.config.read().model_path.clone();
    let current_s = current
        .as_ref()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let mut view = app.view;
    rsx! {
        select { class: "chip select model-select", title: "Model",
            onchange: move |e| {
                let v = e.value();
                if v == "__manage" {
                    view.set(super::state::View::Models);
                } else if !v.is_empty() {
                    actions::select_model(app, PathBuf::from(v));
                }
            },
            if current.is_none() {
                option { value: "", selected: true, "No model" }
            }
            for m in models.read().iter() {
                option { value: "{m.path.to_string_lossy()}", selected: m.path.to_string_lossy() == current_s, "{m.name}" }
            }
            if let Some(c) = current.clone().filter(|c| !models.read().iter().any(|m| &m.path == c)) {
                option { value: "{c.to_string_lossy()}", selected: true, "{model_alias(&c)}" }
            }
            option { value: "__manage", "Manage models…" }
        }
    }
}

#[component]
fn ContextMeter() -> Element {
    let app = use_app();
    let usage = app.session.read().last_usage;
    let n_ctx = match &*app.server.read() {
        ServerStatus::Ready { n_ctx: Some(n), .. } => *n,
        _ => app.config.read().ctx_size as u64,
    };
    let Some(u) = usage else { return rsx! {} };
    let used = u.prompt_tokens + u.completion_tokens;
    let pct = (used as f64 / n_ctx.max(1) as f64 * 100.0).min(100.0);
    let class = if pct > 85.0 {
        "ctx-meter hot"
    } else if pct > 60.0 {
        "ctx-meter warm"
    } else {
        "ctx-meter"
    };
    let label = format!("{} / {}", kfmt(used), kfmt(n_ctx));
    rsx! {
        div { class: "{class}", title: "Context used: {label} tokens",
            div { class: "ctx-bar", div { class: "ctx-fill", style: "width: {pct:.0}%" } }
            span { "{label}" }
        }
    }
}

fn kfmt(n: u64) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}
