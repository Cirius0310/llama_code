//! Left sidebar: nav, sessions grouped by project, status footer.

use std::collections::HashSet;
use std::path::PathBuf;

use dioxus::prelude::*;

use super::actions;
use super::icons::Icon;
use super::state::{ServerStatus, View, use_app};
use super::widgets::{MenuItem, Popover};
use crate::llama::build::short;
use crate::session::SessionSummary;

const PER_GROUP: usize = 5;

fn group_by_project(list: &[SessionSummary], filter: &str) -> Vec<(PathBuf, Vec<SessionSummary>)> {
    let filter = filter.trim().to_lowercase();
    let mut groups: Vec<(PathBuf, Vec<SessionSummary>)> = Vec::new();
    for s in list {
        if !filter.is_empty() && !s.title.to_lowercase().contains(&filter) {
            continue;
        }
        match groups.iter_mut().find(|(p, _)| p == &s.project) {
            Some((_, v)) => v.push(s.clone()),
            None => groups.push((s.project.clone(), vec![s.clone()])),
        }
    }
    groups
}

#[component]
pub fn Sidebar() -> Element {
    let app = use_app();
    let mut view = app.view;
    let current_view = *view.read();
    let current_id = app.session.read().id.clone();
    let running = app.run.read().running;
    let mut searching = use_signal(|| false);
    let mut query = use_signal(String::new);
    let mut collapsed = use_signal(HashSet::<PathBuf>::new);
    let mut expanded = use_signal(HashSet::<PathBuf>::new);
    let mut renaming = use_signal(|| None::<(String, String)>);
    let groups = group_by_project(&app.sessions.read(), &query.read());
    let server = app.server.read().clone();
    let installed = app.build.read().installed.clone();
    let (dot, server_label) = match &server {
        ServerStatus::Stopped => ("dot-idle", "llama-server idle".to_string()),
        ServerStatus::Starting(_) => ("dot-busy", "Starting llama-server…".to_string()),
        ServerStatus::Ready { model, .. } => ("dot-ok", model.clone()),
        ServerStatus::Error(_) => ("dot-err", "llama-server error".to_string()),
    };

    rsx! {
        aside { class: "sidebar",
            nav { class: "side-nav",
                button { class: "side-item", disabled: running,
                    onclick: move |_| { let p = app.session.read().project.clone(); actions::new_session(app, Some(p)); },
                    Icon { name: "plus" } span { "New" }
                }
                button { class: if searching() { "side-item active" } else { "side-item" },
                    onclick: move |_| { let v = !searching(); searching.set(v); if !v { query.set(String::new()); } },
                    Icon { name: "search" } span { "Search" }
                }
                if searching() {
                    input { class: "side-search", placeholder: "Search sessions", autofocus: true,
                        oninput: move |e| query.set(e.value()),
                        onkeydown: move |e: KeyboardEvent| if e.key() == Key::Escape { searching.set(false); query.set(String::new()); },
                    }
                }
                button { class: if current_view == View::Models { "side-item active" } else { "side-item" },
                    onclick: move |_| view.set(View::Models), Icon { name: "box" } span { "Models" } }
                button { class: if app.settings.read().is_some() { "side-item active" } else { "side-item" },
                    onclick: move |_| super::settings::open(app, "general"), Icon { name: "settings" } span { "Settings" } }
            }
            div { class: "side-sessions",
                for (project, items) in groups.into_iter() {
                    {
                        let name = project.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| project.display().to_string());
                        let is_collapsed = collapsed.read().contains(&project);
                        let show_all = expanded.read().contains(&project) || !query.read().is_empty();
                        let total = items.len();
                        let p1 = project.clone();
                        let p2 = project.clone();
                        rsx! {
                            div { key: "{project.display()}", class: "side-group",
                                button { class: "group-label", title: "{project.display()}",
                                    onclick: move |_| { let mut c = collapsed.write(); if !c.remove(&p1) { c.insert(p1.clone()); } },
                                    span { "{name}" }
                                    Icon { name: if is_collapsed { "chevron-right" } else { "chevron-down" }, size: 14 }
                                }
                                if !is_collapsed {
                                    for s in items.into_iter().take(if show_all { usize::MAX } else { PER_GROUP }) {
                                        {
                                            let id = s.id.clone();
                                            let id_r = s.id.clone();
                                            let id_d = s.id.clone();
                                            let title_r = s.title.clone();
                                            let active = s.id == current_id && current_view == View::Chat;
                                            let editing = renaming.read().as_ref().filter(|(i, _)| i == &s.id).map(|(_, t)| t.clone());
                                            rsx! {
                                                div { key: "{s.id}",
                                                    class: if active { "side-session active" } else if running { "side-session disabled" } else { "side-session" },
                                                    onclick: move |_| actions::open_session(app, &id),
                                                    if let Some(t) = editing {
                                                        input { class: "side-rename", initial_value: "{t}", autofocus: true,
                                                            onclick: move |e: MouseEvent| e.stop_propagation(),
                                                            oninput: move |e| { let id = id_r.clone(); renaming.set(Some((id, e.value()))); },
                                                            onkeydown: move |e: KeyboardEvent| {
                                                                if e.key() == Key::Enter {
                                                                    if let Some((i, t)) = renaming() { actions::rename_session(app, &i, t); }
                                                                    renaming.set(None);
                                                                } else if e.key() == Key::Escape { renaming.set(None); }
                                                            },
                                                            onblur: move |_| {
                                                                if let Some((i, t)) = renaming() { actions::rename_session(app, &i, t); }
                                                                renaming.set(None);
                                                            },
                                                        }
                                                    } else {
                                                        span { class: "side-session-title", "{s.title}" }
                                                    }
                                                    div { class: "side-session-menu", onclick: move |e: MouseEvent| e.stop_propagation(),
                                                        Popover { id: "s-{s.id}", placement: "below-right",
                                                            trigger: rsx! { button { class: "dots-btn", Icon { name: "dots", size: 16 } } },
                                                            MenuItem { label: "Rename", onclick: move |_| renaming.set(Some((id_d.clone(), title_r.clone()))) }
                                                            MenuItem { label: "Delete", danger: true, onclick: {
                                                                let id = s.id.clone();
                                                                move |_| if !running { actions::delete_session(app, &id); }
                                                            } }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if total > PER_GROUP && !show_all {
                                        button { class: "show-more", onclick: move |_| { expanded.write().insert(p2.clone()); }, "Show more" }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            div { class: "side-footer",
                div { class: "side-footer-row", title: "{server_label}",
                    span { class: "dot {dot}" }
                    span { class: "side-footer-text", "{server_label}" }
                }
                div { class: "side-footer-sub",
                    "llama.cpp "
                    span { class: "mono", "{installed.as_deref().map(short).unwrap_or(\"not built\")}" }
                }
            }
        }
    }
}
