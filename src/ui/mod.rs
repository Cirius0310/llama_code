//! Desktop UI (Dioxus).

mod actions;
mod chat;
mod markdown;
mod models;
mod settings;
mod state;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use dioxus::desktop::{Config as DesktopConfig, LogicalSize, WindowBuilder};
use dioxus::prelude::*;

use crate::config::{Config, data_dir};
use crate::llama::build::{self, short};
use crate::session::{Session, SessionSummary};
use state::{AppState, BuildState, Core, ServerStatus, View, use_app};

const CSS: &str = include_str!("../../assets/style.css");

pub fn launch() {
    let cfg = DesktopConfig::new()
        .with_window(
            WindowBuilder::new()
                .with_title("Llama Code")
                .with_inner_size(LogicalSize::new(1320.0, 860.0))
                .with_min_inner_size(LogicalSize::new(820.0, 560.0)),
        )
        .with_menu(None)
        .with_background_color((30, 30, 28, 255))
        .with_data_directory(data_dir().join("webview"));
    dioxus::LaunchBuilder::desktop().with_cfg(cfg).launch(App);
}

#[component]
fn App() -> Element {
    let initial = use_hook(Config::load);
    use_context_provider(|| {
        Arc::new(Core {
            server: Default::default(),
            mode: Arc::new(Mutex::new(initial.permission_mode)),
            tool_ctx: Default::default(),
            vram_mib: build::gpu_vram_mib(),
        })
    });
    let app = use_context_provider(|| {
        let project = initial
            .recent_projects
            .iter()
            .find(|p| p.is_dir())
            .cloned()
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("/"));
        AppState {
            config: Signal::new(initial.clone()),
            sessions: Signal::new(Session::list()),
            session: Signal::new(Session::new(project)),
            run: Signal::new(Default::default()),
            server: Signal::new(ServerStatus::Stopped),
            build: Signal::new(BuildState {
                installed: build::installed_sha(),
                ..Default::default()
            }),
            view: Signal::new(View::Chat),
            downloads: Signal::new(Vec::new()),
            models_rev: Signal::new(0),
        }
    });
    let core = use_context::<Arc<Core>>();
    use_hook(move || {
        if app.config.read().check_updates_on_launch {
            actions::check_updates(app);
        }
        // Dev aid: send a prompt on startup (used for smoke-testing the GUI).
        if let Ok(prompt) = std::env::var("LLAMA_CODE_AUTOPROMPT") {
            actions::send_message(app, core.clone(), prompt);
        }
    });

    let theme = app.config.read().theme.clone();
    let view = *app.view.read();
    rsx! {
        style { {CSS} }
        div { class: "app theme-{theme}",
            Sidebar {}
            div { class: "main",
                Banner {}
                match view {
                    View::Chat => rsx! { chat::ChatView {} },
                    View::Models => rsx! { models::ModelsView {} },
                    View::Settings => rsx! { settings::SettingsView {} },
                }
            }
        }
    }
}

fn ago(dt: &chrono::DateTime<chrono::Local>) -> String {
    let secs = (chrono::Local::now() - *dt).num_seconds().max(0);
    match secs {
        0..60 => "now".into(),
        60..3600 => format!("{}m", secs / 60),
        3600..86400 => format!("{}h", secs / 3600),
        _ => format!("{}d", secs / 86400),
    }
}

fn group_by_project(list: &[SessionSummary]) -> Vec<(PathBuf, Vec<SessionSummary>)> {
    let mut groups: Vec<(PathBuf, Vec<SessionSummary>)> = Vec::new();
    for s in list {
        match groups.iter_mut().find(|(p, _)| p == &s.project) {
            Some((_, v)) => v.push(s.clone()),
            None => groups.push((s.project.clone(), vec![s.clone()])),
        }
    }
    groups
}

#[component]
fn Sidebar() -> Element {
    let app = use_app();
    let mut view = app.view;
    let current_view = *view.read();
    let current_id = app.session.read().id.clone();
    let running = app.run.read().running;
    let groups = group_by_project(&app.sessions.read());
    let server = app.server.read().clone();
    let installed = app.build.read().installed.clone();
    let (dot, server_label) = match &server {
        ServerStatus::Stopped => ("dot-idle", "llama-server idle".to_string()),
        ServerStatus::Starting(_) => ("dot-busy", "llama-server starting".to_string()),
        ServerStatus::Ready { model, .. } => ("dot-ok", model.clone()),
        ServerStatus::Error(_) => ("dot-err", "llama-server error".to_string()),
    };
    rsx! {
        aside { class: "sidebar",
            div { class: "brand",
                span { class: "brand-logo", "🦙" }
                span { class: "brand-name", "Llama Code" }
            }
            button { class: "new-btn", disabled: running,
                onclick: move |_| {
                    let project = app.session.read().project.clone();
                    actions::new_session(app, Some(project));
                },
                span { class: "plus", "+" }
                span { "New session" }
            }
            nav { class: "nav",
                button { class: if current_view == View::Models { "nav-item active" } else { "nav-item" },
                    onclick: move |_| view.set(View::Models), span { class: "nav-icon", "◫" } "Models" }
                button { class: if current_view == View::Settings { "nav-item active" } else { "nav-item" },
                    onclick: move |_| view.set(View::Settings), span { class: "nav-icon", "⚙" } "Settings" }
            }
            div { class: "session-list",
                for (project, items) in groups.into_iter() {
                    div { key: "{project.display()}", class: "group",
                        div { class: "group-label", title: "{project.display()}",
                            "{project.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| project.display().to_string())}"
                        }
                        for s in items.into_iter() {
                            {
                                let id = s.id.clone();
                                let id_del = s.id.clone();
                                let active = s.id == current_id && current_view == View::Chat;
                                rsx! {
                                    div { key: "{s.id}",
                                        class: if active { "session-item active" } else if running { "session-item disabled" } else { "session-item" },
                                        onclick: move |_| actions::open_session(app, &id),
                                        span { class: "session-title", "{s.title}" }
                                        span { class: "session-time", "{ago(&s.updated)}" }
                                        button { class: "session-del", title: "Delete session",
                                            onclick: move |e: MouseEvent| {
                                                e.stop_propagation();
                                                if !running { actions::delete_session(app, &id_del); }
                                            },
                                            "×"
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            div { class: "sidebar-footer",
                div { class: "footer-row", title: "{server_label}",
                    span { class: "dot {dot}" }
                    span { class: "footer-text", "{server_label}" }
                }
                div { class: "footer-row muted",
                    "llama.cpp "
                    code { "{installed.as_deref().map(short).unwrap_or(\"not built\")}" }
                }
            }
        }
    }
}

#[component]
fn Banner() -> Element {
    let app = use_app();
    let mut b = app.build;
    let s = b.read().clone();
    let last = s.log.last().cloned().unwrap_or_default();
    let toggle_log = move |_| {
        let v = !b.read().show_log;
        b.write().show_log = v;
    };
    let log_tail: String = s
        .log
        .iter()
        .rev()
        .take(200)
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    let content = if s.building {
        rsx! {
            div { class: "banner info",
                span { class: "spinner" }
                span { class: "banner-text", "Building llama.cpp… " span { class: "muted mono", "{last}" } }
                button { class: "btn small ghost", onclick: toggle_log, if s.show_log { "Hide log" } else { "Log" } }
            }
        }
    } else if let Some(e) = &s.error {
        rsx! {
            div { class: "banner error",
                span { class: "banner-text", "{e}" }
                button { class: "btn small", onclick: move |_| actions::start_build(app), "Retry build" }
                button { class: "btn small ghost", onclick: toggle_log, if s.show_log { "Hide log" } else { "Log" } }
                button { class: "btn small ghost", onclick: move |_| b.write().error = None, "Dismiss" }
            }
        }
    } else if s.installed.is_none() {
        rsx! {
            div { class: "banner warn",
                span { class: "banner-text", "llama.cpp isn't built yet. Build the latest commit to run models." }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), "Build now" }
            }
        }
    } else if let (Some(r), Some(i)) = (&s.remote, &s.installed)
        && r != i
        && !s.dismissed
    {
        rsx! {
            div { class: "banner update",
                span { class: "banner-text",
                    "llama.cpp update available: "
                    code { "{short(i)}" }
                    " → "
                    code { "{short(r)}" }
                }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), "Build update" }
                button { class: "btn small ghost", onclick: move |_| b.write().dismissed = true, "Later" }
            }
        }
    } else {
        rsx! {}
    };
    rsx! {
        {content}
        if s.show_log && !s.log.is_empty() {
            div { class: "banner-log", pre { "{log_tail}" } }
        }
    }
}
