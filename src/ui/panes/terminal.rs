//! Terminal pane: run shell commands in the project (non-interactive).

use dioxus::prelude::*;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::PaneHeader;
use crate::tools::bash;
use crate::ui::icons::{Icon, Spinner};
use crate::ui::state::{TermEntry, use_app, use_core};
use crate::ui::widgets::set_input_value;

#[component]
pub fn TerminalPane(wide: bool, on_expand: EventHandler<MouseEvent>) -> Element {
    let app = use_app();
    let core = use_core();
    let mut entries = app.terminal;
    let mut input = use_signal(String::new);
    let mut running = use_signal(|| None::<CancellationToken>);
    let project = app.session.read().project.clone();
    let cwd = core.terminal_context(&project).cwd.lock().unwrap().clone();
    let cwd_name = cwd
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "/".into());
    let busy = running.read().is_some();

    let mut run_cmd = move || {
        let cmd = input().trim().to_string();
        if cmd.is_empty() || running.read().is_some() {
            return;
        }
        input.set(String::new());
        set_input_value("term-input", "");
        if cmd == "clear" {
            entries.write().clear();
            return;
        }
        entries.write().push(TermEntry {
            command: cmd.clone(),
            output: None,
            is_error: false,
        });
        let ctx = core.terminal_context(&app.session.read().project);
        running.set(Some(ctx.cancel.clone()));
        spawn(async move {
            let res = tokio::spawn(async move {
                bash::run(&json!({"command": cmd, "timeout_ms": 600000}), &ctx).await
            })
            .await;
            let (out, err) = match res {
                Ok(o) => (o.content, o.is_error),
                Err(e) => (e.to_string(), true),
            };
            if let Some(last) = entries.write().last_mut() {
                last.output = Some(if out == "(no output)" {
                    String::new()
                } else {
                    out
                });
                last.is_error = err;
            }
            running.set(None);
            document::eval("document.getElementById('term-input')?.focus()");
        });
    };

    rsx! {
        PaneHeader {
            title: rsx! { span { "Terminal" } span { class: "muted", " · {cwd.display()}" } },
            wide, on_expand,
            actions: rsx! {
                if busy {
                    button { class: "tb-btn small", title: "Interrupt", onclick: move |_| {
                            if let Some(c) = running.read().as_ref() { c.cancel(); }
                            document::eval("document.getElementById('term-input')?.focus()");
                        }, Icon { name: "stop", size: 15 } }
                }
            },
        }
        div { class: "pane-body term",
            div { class: "term-scroll",
                div { class: "term-inner",
                    for (i, e) in entries.read().iter().cloned().enumerate() {
                        div { key: "{i}", class: "term-entry",
                            div { class: "term-cmd", span { class: "prompt", "$ " } "{e.command}" }
                            match e.output {
                                None => rsx! { div { class: "term-running", Spinner {} } },
                                Some(o) if o.is_empty() => rsx! {},
                                Some(o) => rsx! { pre { class: if e.is_error { "term-out err" } else { "term-out" }, "{o}" } },
                            }
                        }
                    }
                }
            }
            div { class: "term-input-row",
                span { class: "term-cwd", "{cwd_name}" }
                span { class: "prompt", "$" }
                input { class: "term-input", id: "term-input", placeholder: if busy { "running…" } else { "" },
                    spellcheck: false,
                    oninput: move |e| input.set(e.value()),
                    onkeydown: move |e: KeyboardEvent| if e.key() == Key::Enter { run_cmd() },
                }
            }
        }
    }
}
