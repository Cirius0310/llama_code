//! Settings page: llama.cpp build, server parameters, agent options.

use dioxus::prelude::*;

use super::actions;
use super::state::{ServerStatus, use_app, use_core};
use crate::agent::permissions::PermissionMode;
use crate::llama::build::{self, short};

#[component]
pub fn SettingsView() -> Element {
    rsx! {
        div { class: "page",
            div { class: "page-inner",
                h1 { "Settings" }
                LlamaSection {}
                ServerSection {}
                AgentSection {}
            }
        }
    }
}

#[component]
fn LlamaSection() -> Element {
    let app = use_app();
    let b = app.build.read().clone();
    let backend = use_hook(|| build::detect_backend().label());
    let mut build_sig = app.build;
    let installed = b
        .installed
        .as_deref()
        .map(short)
        .unwrap_or("not built")
        .to_string();
    let remote = b
        .remote
        .as_deref()
        .map(short)
        .unwrap_or("unknown")
        .to_string();
    let up_to_date = b.installed.is_some() && b.installed == b.remote;
    let log_tail: String = b
        .log
        .iter()
        .rev()
        .take(300)
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    rsx! {
        section { class: "card",
            div { class: "card-head", h2 { "llama.cpp" } }
            div { class: "kv",
                span { "Installed" } code { "{installed}" }
                span { "Latest on master" } code { "{remote}" }
                span { "Backend" } span { "{backend}" }
            }
            div { class: "actions",
                button { class: "btn", disabled: b.checking, onclick: move |_| actions::check_updates(app),
                    if b.checking { "Checking…" } else { "Check for updates" }
                }
                button { class: "btn primary", disabled: b.building, onclick: move |_| actions::start_build(app),
                    if b.building { "Building…" } else if up_to_date { "Rebuild" } else { "Build latest" }
                }
                button { class: "btn ghost", onclick: move |_| { let v = !build_sig.read().show_log; build_sig.write().show_log = v; },
                    if b.show_log { "Hide log" } else { "Show log" }
                }
            }
            if let Some(e) = &b.error { div { class: "error-text", "{e}" } }
            if b.show_log {
                div { class: "log", pre { "{log_tail}" } }
            }
        }
    }
}

#[component]
fn ServerSection() -> Element {
    let app = use_app();
    let core = use_core();
    let mut config = app.config;
    let cfg = config.read().clone();
    let mut server = app.server;
    let mut logs = use_signal(Vec::<String>::new);
    let mut saved = use_signal(|| false);
    let core_stop = core.clone();
    let core_logs = core.clone();
    let status = match &*server.read() {
        ServerStatus::Stopped => "Stopped (starts with the next message)".to_string(),
        ServerStatus::Starting(s) => format!("Starting: {s}"),
        ServerStatus::Ready { model, n_ctx } => format!(
            "Running {model}{}",
            n_ctx.map(|n| format!(" · context {n}")).unwrap_or_default()
        ),
        ServerStatus::Error(e) => format!("Error: {e}"),
    };
    let temp = cfg.temperature.map(|t| t.to_string()).unwrap_or_default();
    rsx! {
        section { class: "card",
            div { class: "card-head", h2 { "Server" } }
            p { class: "muted", "{status}" }
            div { class: "form",
                label { "Context size (tokens)"
                    input { class: "input", r#type: "number", value: "{cfg.ctx_size}",
                        onchange: move |e| { if let Ok(v) = e.value().parse() { config.write().ctx_size = v; saved.set(false); } } }
                }
                label { "GPU layers (-ngl, -1 = auto-fit to VRAM)"
                    input { class: "input", r#type: "number", value: "{cfg.n_gpu_layers}",
                        onchange: move |e| { if let Ok(v) = e.value().parse() { config.write().n_gpu_layers = v; saved.set(false); } } }
                }
                label { "Temperature (blank = model default)"
                    input { class: "input", value: "{temp}",
                        onchange: move |e| { config.write().temperature = e.value().trim().parse().ok(); saved.set(false); } }
                }
                label { class: "wide", "Extra llama-server arguments"
                    input { class: "input mono", value: "{cfg.extra_args}", placeholder: "e.g. --n-cpu-moe 20 -fa on",
                        onchange: move |e| { config.write().extra_args = e.value(); saved.set(false); } }
                }
            }
            div { class: "actions",
                button { class: "btn primary",
                    onclick: move |_| {
                        app.save_config();
                        saved.set(true);
                        let core = core_stop.clone();
                        spawn(async move {
                            let _ = tokio::spawn(async move { core.server.stop().await }).await;
                            server.set(ServerStatus::Stopped);
                        });
                    },
                    "Save & restart server"
                }
                button { class: "btn ghost",
                    onclick: move |_| {
                        let core = core_logs.clone();
                        spawn(async move {
                            if let Ok(l) = tokio::spawn(async move { core.server.logs(200).await }).await {
                                logs.set(l);
                            }
                        });
                    },
                    "Show server log"
                }
                if saved() { span { class: "muted", "Saved. The server restarts with the next message." } }
            }
            if !logs.read().is_empty() {
                div { class: "log", pre { "{logs.read().join(\"\\n\")}" } }
            }
        }
    }
}

#[component]
fn AgentSection() -> Element {
    let app = use_app();
    let core = use_core();
    let mut config = app.config;
    let cfg = config.read().clone();
    rsx! {
        section { class: "card",
            div { class: "card-head", h2 { "Agent" } }
            div { class: "form",
                label { class: "wide", "Default permission mode"
                    div { class: "segmented",
                        for m in PermissionMode::ALL {
                            {
                                let core = core.clone();
                                rsx! {
                                    button { key: "{m.key()}", class: if m == cfg.permission_mode { "on" } else { "" },
                                        onclick: move |_| {
                                            *core.mode.lock().unwrap() = m;
                                            config.write().permission_mode = m;
                                            app.save_config();
                                        },
                                        "{m.label()}"
                                    }
                                }
                            }
                        }
                    }
                }
                label { "Max tool iterations per message"
                    input { class: "input", r#type: "number", value: "{cfg.max_iterations}",
                        onchange: move |e| { if let Ok(v) = e.value().parse() { config.write().max_iterations = v; app.save_config(); } } }
                }
                label { "Theme"
                    div { class: "segmented",
                        for (key, label) in [("dark", "Dark"), ("light", "Light")] {
                            button { key: "{key}", class: if cfg.theme == key { "on" } else { "" },
                                onclick: move |_| { config.write().theme = key.into(); app.save_config(); },
                                "{label}"
                            }
                        }
                    }
                }
                label { class: "check",
                    input { r#type: "checkbox", checked: cfg.check_updates_on_launch,
                        onchange: move |e| { config.write().check_updates_on_launch = e.checked(); app.save_config(); } }
                    "Check for llama.cpp updates on launch"
                }
            }
            p { class: "muted small",
                "Project instructions are read from AGENTS.md, CLAUDE.md or LLAMA.md in the project root."
            }
        }
    }
}
