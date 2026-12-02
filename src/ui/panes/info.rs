//! Session details pane: environment, context usage, tasks, outputs.

use dioxus::prelude::*;

use super::diff::{git_branch, git_changes};
use super::tasks::{StopTask, short_duration};
use crate::tools::tasks::{TaskStatus, registry};
use crate::llama::build::short;
use crate::tools::Display;
use crate::ui::icons::Icon;
use crate::ui::state::{Pane, ServerStatus, use_app};

#[component]
pub fn InfoPane() -> Element {
    let mut app = use_app();
    let session = app.session.read();
    let project = session.project.clone();
    let name = crate::ui::actions::folder_name(&project);
    let path = project.display().to_string();
    let p2 = project.clone();
    // Re-read when the session's project changes.
    let branch = use_resource(use_reactive!(|p2| {
        let p = p2.clone();
        async move {
            tokio::spawn(async move { git_branch(&p).await })
                .await
                .ok()
                .flatten()
        }
    }));
    let server = app.server.read().clone();
    let (on_api, api_model, on_strata, strata_model) = {
        let c = app.config.read();
        (
            c.model_source == crate::config::ModelSource::OpenRouter,
            c.openrouter.model.clone(),
            c.model_source == crate::config::ModelSource::Strata,
            c.strata.model.clone(),
        )
    };
    let (dot, server_text) = match &server {
        ServerStatus::Starting(s) if on_api => ("dot-busy", s.clone()),
        ServerStatus::Error(e) if on_api => ("dot-err", e.clone()),
        ServerStatus::Ready { model, .. } if on_api => ("dot-ok", model.clone()),
        _ if on_api => ("dot-idle", api_model.clone().unwrap_or_else(|| "No OpenRouter model chosen".into())),
        ServerStatus::Stopped if on_strata => (
            "dot-idle",
            strata_model
                .as_deref()
                .map(|id| format!("{} · Strata idle", app.strata_title(id)))
                .unwrap_or_else(|| "No Strata model chosen".into()),
        ),
        ServerStatus::Stopped => ("dot-idle", "llama-server idle".to_string()),
        ServerStatus::Starting(s) => ("dot-busy", s.clone()),
        ServerStatus::Ready { model, .. } => ("dot-ok", model.clone()),
        ServerStatus::Paused { model, .. } => ("dot-paused", format!("{model} · paused for an image")),
        ServerStatus::Error(e) => ("dot-err", e.clone()),
    };
    let window = crate::ui::state::ctx_window(&server, &app.config.read());
    let used = session
        .last_usage
        .map(|u| u.prompt_tokens + u.completion_tokens)
        .unwrap_or(0);
    let pct = window.map_or(0.0, |(n, _)| (used as f64 / n.max(1) as f64 * 100.0).min(100.0));
    let (ctx_text, ctx_tip) = match window {
        Some((n, true)) => (format!("{used} of {n} tokens"), String::new()),
        Some((n, false)) => (
            format!("{used} of ~{n} tokens"),
            "Automatic context size: the size llama.cpp picked last time. It is set again when the model loads.".to_string(),
        ),
        None => (
            format!("{used} tokens · automatic size"),
            "Automatic context size: llama.cpp picks it when the model loads.".to_string(),
        ),
    };
    // Speed of the last reply, and how well speculative decoding (MTP) drafted.
    let speed = session.last_usage.and_then(|u| {
        let tps = u.gen_tps?;
        let mut text = format!("{tps:.0} tokens/s");
        let mut tip = "Generation speed of the last reply".to_string();
        if let Some((drafted, accepted)) = u.draft {
            let rate = accepted as f64 / drafted.max(1) as f64 * 100.0;
            text.push_str(&format!(" · {rate:.0}% of drafts accepted"));
            tip.push_str(&format!(
                ". Speculative decoding: the model accepted {accepted} of {drafted} drafted tokens."
            ));
        }
        Some((text, tip))
    });
    let mut outputs: Vec<String> = Vec::new();
    for m in &session.messages {
        for c in m.tool_calls.iter().flatten() {
            if let Some(Display::Diff { path, .. }) = session
                .tool_results
                .get(&c.id)
                .and_then(|r| r.display.as_ref())
                && !outputs.contains(path)
            {
                outputs.push(path.clone());
            }
        }
    }
    let todos = session.todos.clone();
    let cost = session.cost;
    let installed = app.build.read().installed.clone();
    // Strata's version; "not installed" only once its status was read.
    let strata_version = match app.strata.read().status.as_ref() {
        Some(s) if !s.installed() => "not installed".to_string(),
        Some(s) => s.strata.clone().unwrap_or_default(),
        None => String::new(),
    };
    // Working-tree changes (git), refreshed as the conversation moves on.
    let n_msgs = session.messages.len();
    let p3 = project.clone();
    let changes = use_resource(use_reactive!(|(n_msgs, p3)| {
        let p = p3.clone();
        let _ = n_msgs;
        async move {
            tokio::spawn(async move { git_changes(&p).await })
                .await
                .ok()
                .flatten()
                .map(|files| {
                    files
                        .iter()
                        .fold((files.len(), 0, 0), |(n, a, d), f| (n, a + f.added, d + f.removed))
                })
        }
    }));
    let _rev = app.tasks_rev.read();
    let tasks = registry().list(&session.id);
    let running: Vec<_> = tasks
        .iter()
        .filter(|t| t.status == TaskStatus::Running)
        .cloned()
        .collect();
    let n_finished = tasks.len() - running.len();
    let n_failed = tasks
        .iter()
        .filter(|t| t.status == TaskStatus::Failed)
        .count();

    rsx! {
        div { class: "info-pane",
            section { class: "info-sec",
                div { class: "info-h", "Environment" }
                div { class: "info-row", Icon { name: "laptop", size: 17 } span { "This computer" } }
                div { class: "info-row", title: "{path}", Icon { name: "folder", size: 17 }
                    span { class: "ellipsis", "{name}" span { class: "muted", " · {path}" } }
                }
                if let Some(Some(b)) = branch.read().clone() {
                    div { class: "info-row", Icon { name: "branch", size: 17 } span { "{b}" } }
                }
                div { class: "info-row", title: "{server_text}", Icon { name: "server", size: 17 }
                    span { class: "ellipsis", "{server_text}" }
                    span { class: "dot {dot}" }
                }
                if on_api {
                    div { class: "info-row muted small", Icon { name: "globe", size: 17 } span { "OpenRouter" } }
                } else if on_strata {
                    div { class: "info-row muted small", id: "info-engine", Icon { name: "layers", size: 17 }
                        span { "Strata " span { class: "mono", "{strata_version}" } }
                    }
                } else {
                    div { class: "info-row muted small", id: "info-engine", Icon { name: "llama", size: 17 }
                        span { "llama.cpp " span { class: "mono", "{installed.as_deref().map(short).unwrap_or(\"not built\")}" } }
                    }
                }
            }
            section { class: "info-sec",
                div { class: "info-row between",
                    span { class: "info-h inline", "Context" }
                    span { class: "ctx-inline",
                        span { class: "muted", "{pct:.0}%" }
                        span { class: "mini-bar", span { class: "mini-fill", style: "width: {pct:.0}%" } }
                    }
                }
                div { class: "muted small", id: "ctx-size", title: "{ctx_tip}", "{ctx_text}" }
                if let Some((text, tip)) = speed {
                    div { class: "muted small", id: "gen-speed", title: "{tip}", "{text}" }
                }
                if on_api || cost > 0.0 {
                    div { class: "muted small", id: "session-cost",
                        title: "What this session's requests cost on OpenRouter: the agent's steps, subagents, summaries and the title. Free models cost nothing.",
                        "{money(cost)} spent on OpenRouter"
                    }
                }
            }
            if !todos.is_empty() {
                section { class: "info-sec",
                    div { class: "info-h", "Tasks" }
                    for (i, t) in todos.into_iter().enumerate() {
                        div { key: "{i}", class: "info-row task {t.status}",
                            span { class: "check-box", if t.status == "completed" { Icon { name: "check", size: 12 } } }
                            span { "{t.content}" }
                        }
                    }
                }
            }
            section { class: "info-sec",
                div { class: "info-h", "Outputs" }
                if outputs.is_empty() { div { class: "muted small", "Files the agent changes appear here." } }
                for o in outputs.into_iter() {
                    button { key: "{o}", class: "info-row link-row",
                        onclick: {
                            let o = o.clone();
                            move |_| { app.diff_focus.set(Some(o.clone())); app.pane.set(Some(Pane::Diff)); }
                        },
                        Icon { name: "file", size: 17 } span { class: "ellipsis", "{o}" }
                    }
                }
            }
            if let Some(Some((n, added, removed))) = (*changes.read()).filter(|c| c.is_some_and(|c| c.0 > 0)) {
                section { class: "info-sec",
                    div { class: "info-h", "Changes" }
                    button { class: "info-row link-row", title: "Show changes",
                        onclick: move |_| app.pane.set(Some(Pane::Diff)),
                        Icon { name: "diff", size: 17 }
                        span { class: "add", "+{added}" }
                        span { class: "del", "−{removed}" }
                        span { class: "muted", if n == 1 { "1 file" } else { "{n} files" } }
                    }
                }
            }
            section { class: "info-sec",
                div { class: "info-h", "Background tasks" }
                if tasks.is_empty() {
                    div { class: "muted small", "Commands the agent runs appear here." }
                }
                for t in running.into_iter() {
                    div { key: "{t.id}", class: "info-row link-row task-row", role: "button", title: "{t.command}",
                        onclick: {
                            let id = t.id.clone();
                            move |_| app.open_tasks(Some(id.clone()))
                        },
                        Icon { name: "terminal", size: 17 }
                        span { class: "ellipsis grow", "{t.title}" }
                        span { class: "muted", "{short_duration(t.elapsed)}" }
                        StopTask { id: t.id.clone() }
                    }
                }
                if n_finished > 0 {
                    button { class: "info-row link-row", onclick: move |_| app.open_tasks(None),
                        Icon { name: "tasks", size: 17 }
                        span { class: "grow", "{n_finished} finished" }
                        if n_failed > 0 { span { class: "del", "{n_failed} failed" } }
                    }
                }
            }
        }
    }
}

/// $0.0041, $1.23.
fn money(c: f64) -> String {
    if c > 0.0 && c < 0.01 { format!("${c:.4}") } else { format!("${c:.2}") }
}
