//! Inline permission prompt shown above the composer.

use dioxus::prelude::*;

use super::actions;
use super::diffview::{CodeBlock, DiffBlock};
use super::highlight;
use super::icons::Icon;
use super::state::use_app;
use super::widgets::set_input_value;
use crate::agent::PermissionReply;
use crate::agent::permissions::{kept_per_project, rule_key, rule_keys};
use crate::tools::{self, ToolContext};

#[component]
pub fn PermissionCard() -> Element {
    let app = use_app();
    let mut feedback = use_signal(String::new);
    let dark = app.config.read().theme != "light";
    let run = app.run.read();
    let Some(p) = run.pending.as_ref() else {
        return rsx! {};
    };
    let name = p.name.clone();
    let args = p.args.clone();
    let ctx = ToolContext::new(app.session.read().project.clone());
    let summary = tools::summarize(&name, &args, Some(&ctx));
    // A subagent's call: which one asks (its Agent call is in the conversation).
    let from = run
        .subagents
        .iter()
        .find(|(_, l)| l.messages.iter().flat_map(|m| m.tool_calls.iter().flatten()).any(|c| c.id == p.id))
        .and_then(|(agent_call, _)| {
            let session = app.session.read();
            let c = session
                .messages
                .iter()
                .flat_map(|m| m.tool_calls.iter().flatten())
                .find(|c| c.id == *agent_call)?;
            tools::subagent::parse(&tools::parse_args(&c.function.arguments).unwrap_or_default()).ok()
        })
        .map(|c| format!("Requested by the {} subagent · {}", c.kind.label(), c.description));
    let arg = |k: &str| {
        args.get(k)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    let (question, always) = match name.as_str() {
        "Bash" => (
            "Allow this command?".to_string(),
            format!(
                "Always allow `{}` commands",
                rule_key(&name, &args)
                    .trim_start_matches("Bash(")
                    .trim_end_matches(')')
            ),
        ),
        "Edit" => (
            format!("Allow edit to {summary}?"),
            "Allow all edits this session".to_string(),
        ),
        "Write" => (
            format!("Allow writing {summary}?"),
            "Allow all edits this session".to_string(),
        ),
        "WebFetch" => match tools::web::urls(&args).as_slice() {
            [one] => {
                let host = tools::web::host_of(one);
                (format!("Allow fetching {host}?"), format!("Always allow {host}"))
            }
            _ => (
                "Allow fetching these pages?".to_string(),
                "Always allow these sites".to_string(),
            ),
        },
        "WebSearch" => (
            "Allow searching the web?".to_string(),
            "Always allow web searches".to_string(),
        ),
        "TaskInput" => (
            "Allow typing into this command?".to_string(),
            "Always allow typing into commands".to_string(),
        ),
        tools::image::NAME => (
            "Generate this image?".to_string(),
            "Always allow image generation".to_string(),
        ),
        _ => (format!("Allow {name}?"), format!("Always allow {name}")),
    };
    let always_tip = if rule_keys(&name, &args).iter().all(|r| kept_per_project(r)) {
        "Saved for this project folder. Remove it in Settings → Permissions."
    } else {
        "Until this session ends."
    };
    let preview: Element = match name.as_str() {
        "Bash" => {
            let cmd = arg("command");
            let html = highlight::highlight(&cmd, "bash", dark);
            let desc = arg("description");
            rsx! {
                if !desc.is_empty() { div { class: "perm-desc", "{desc}" } }
                div { class: "code-block cmd", pre { code { span { class: "prompt", "$ " } span { dangerous_inner_html: "{html}" } } } }
            }
        }
        "Edit" => {
            let diff = tools::fs::unified_diff(&summary, &arg("old_string"), &arg("new_string"));
            rsx! { DiffBlock { diff, path: summary.clone(), dark, max_height: 260 } }
        }
        "Write" => {
            let path = ctx.resolve(&arg("file_path"));
            match std::fs::read_to_string(&path) {
                Ok(old) => {
                    let diff = tools::fs::unified_diff(&summary, &old, &arg("content"));
                    rsx! { DiffBlock { diff, path: summary.clone(), dark, max_height: 260 } }
                }
                Err(_) => {
                    rsx! { CodeBlock { code: arg("content"), hint: highlight::hint_for_path(&summary), dark, added: true, max_height: 260 } }
                }
            }
        }
        "WebFetch" => {
            let list = tools::web::urls(&args).join("\n");
            rsx! { div { class: "code-block perm-urls", pre { "{list}" } } }
        }
        "WebSearch" => {
            let q = tools::web_search::query(&args);
            rsx! { div { class: "code-block perm-query", pre { "{q}" } } }
        }
        "TaskInput" => {
            // The command, the end of its screen (the question) and what is typed.
            let id = arg("task_id");
            let command = tools::tasks::registry().get(&id).map(|t| t.command.clone()).unwrap_or_default();
            let screen = crate::pty::session(&id).map(|p| p.tail_text(8)).unwrap_or_default();
            let typed = tools::bash::input_summary(&args);
            let typed = if typed.is_empty() { "(nothing: waits for more output)".to_string() } else { typed };
            rsx! {
                if !command.is_empty() { div { class: "perm-desc", "{command}" } }
                if !screen.is_empty() { div { class: "code-block perm-screen", pre { "{screen}" } } }
                div { class: "perm-typed", span { class: "muted", "Types " } code { "{typed}" } }
            }
        }
        tools::image::NAME => match tools::image::parse(&args) {
            Ok(call) => {
                let dest = ctx.display_path(&tools::image::destination(&call, &ctx));
                let size = format!("{}×{}", call.width, call.height);
                rsx! {
                    div { class: "code-block perm-image-prompt", pre { "{call.prompt}" } }
                    div { class: "perm-desc perm-image-meta", "{size} · saves {dest} · pauses the model while it draws" }
                }
            }
            Err(_) => {
                let json = serde_json::to_string_pretty(&args).unwrap_or_default();
                rsx! { div { class: "code-block", pre { "{json}" } } }
            }
        },
        _ => {
            let json = serde_json::to_string_pretty(&args).unwrap_or_default();
            rsx! { div { class: "code-block", pre { "{json}" } } }
        }
    };
    let mut deny = move || {
        let f = feedback();
        feedback.set(String::new());
        set_input_value("perm-input", "");
        actions::reply_permission(app, PermissionReply::Deny(Some(f)));
    };
    rsx! {
        div { class: "perm-card",
            div { class: "perm-head",
                Icon { name: match name.as_str() { "Bash" | "TaskInput" => "terminal", "WebFetch" => "globe", "WebSearch" => "search", tools::image::NAME => "image", _ => "file" }, size: 17 }
                span { class: "perm-q", "{question}" }
            }
            if let Some(f) = from { div { class: "perm-from", "{f}" } }
            {preview}
            div { class: "perm-actions",
                button { class: "btn primary", onclick: move |_| actions::reply_permission(app, PermissionReply::Allow),
                    "Allow once"
                }
                button { class: "btn perm-always", title: "{always_tip}",
                    onclick: move |_| actions::reply_permission(app, PermissionReply::AlwaysAllow), "{always}" }
                input { class: "perm-input", placeholder: "Or tell it what to do instead",
                    id: "perm-input",
                    oninput: move |e| feedback.set(e.value()),
                    onkeydown: move |e: KeyboardEvent| if e.key() == Key::Enter { deny() },
                }
                button { class: "btn", onclick: move |_| deny(), "Deny" }
            }
        }
    }
}
