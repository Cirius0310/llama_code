//! Left sidebar: nav, sessions grouped by project, status footer.

use std::collections::HashSet;
use std::path::PathBuf;

use dioxus::prelude::*;

use super::actions;
use super::icons::{Icon, Spinner};
use super::state::{ServerStatus, View, use_app};
use super::widgets::{MenuItem, MenuSeparator, Popover};
use crate::llama::build::short;
use crate::session::SessionSummary;

const PER_GROUP: usize = 5;

/// Sessions matching `filter`: the pinned ones, then the rest grouped by project
/// (both keep the list's order, newest first). Sessions without a folder work in
/// their scratchpads, under `no_folder`: they share one group, keyed by it.
fn group_sessions(
    list: &[SessionSummary],
    filter: &str,
    no_folder: &std::path::Path,
) -> (Vec<SessionSummary>, Vec<(PathBuf, Vec<SessionSummary>)>) {
    let filter = filter.trim().to_lowercase();
    let mut pinned = Vec::new();
    let mut groups: Vec<(PathBuf, Vec<SessionSummary>)> = Vec::new();
    for s in list {
        if !filter.is_empty() && !s.title.to_lowercase().contains(&filter) {
            continue;
        }
        if s.pinned {
            pinned.push(s.clone());
            continue;
        }
        let key = if s.project.starts_with(no_folder) { no_folder } else { s.project.as_path() };
        match groups.iter_mut().find(|(p, _)| p == key) {
            Some((_, v)) => v.push(s.clone()),
            None => groups.push((key.to_path_buf(), vec![s.clone()])),
        }
    }
    (pinned, groups)
}

#[component]
pub fn Sidebar() -> Element {
    let app = use_app();
    let mut view = app.view;
    let current_view = *view.read();
    let mut searching = use_signal(|| false);
    let mut query = use_signal(String::new);
    let mut collapsed = use_signal(HashSet::<PathBuf>::new);
    let mut expanded = use_signal(HashSet::<PathBuf>::new);
    let renaming = use_signal(|| None::<(String, String)>);
    let (pinned, groups) = group_sessions(&app.sessions.read(), &query.read(), &crate::scratch::root());
    let server = app.server.read().clone();
    let installed = app.build.read().installed.clone();
    let tuning = app.tune.read().running();
    let (source, api_model, strata_model) = {
        let c = app.config.read();
        (c.model_source, c.openrouter.model.clone(), c.strata.model.clone())
    };
    let on_api = source == crate::config::ModelSource::OpenRouter;
    let on_strata = source == crate::config::ModelSource::Strata;
    let strata_name = strata_model.as_deref().map(|id| app.strata_title(id));
    let strata_version = app.strata.read().status.as_ref().and_then(|s| s.strata.clone());
    let api_name = api_model.as_deref().map(|id| {
        crate::openrouter::cached_model(id)
            .map(|m| m.short_name().to_string())
            .unwrap_or_else(|| id.to_string())
    });
    let (dot, server_label) = match &server {
        // OpenRouter: the model, and whether the last request got through.
        ServerStatus::Starting(_) if on_api => ("dot-busy", "Connecting to OpenRouter…".to_string()),
        ServerStatus::Error(_) if on_api => ("dot-err", "OpenRouter error".to_string()),
        ServerStatus::Ready { .. } if on_api => ("dot-ok", api_name.clone().unwrap_or_default()),
        _ if on_api => ("dot-idle", api_name.clone().unwrap_or_else(|| "No model chosen".into())),
        // Strata: its model, and the server's state.
        ServerStatus::Starting(_) if on_strata => ("dot-busy", "Starting Strata…".to_string()),
        ServerStatus::Ready { model, .. } if on_strata => ("dot-ok", model.clone()),
        ServerStatus::Paused { .. } if on_strata => ("dot-paused", "Paused for an image".to_string()),
        ServerStatus::Error(_) if on_strata => ("dot-err", "Strata error".to_string()),
        _ if on_strata => ("dot-idle", strata_name.clone().unwrap_or_else(|| "No Strata model chosen".into())),
        _ if tuning => ("dot-busy", "Auto-tuning…".to_string()),
        ServerStatus::Stopped => ("dot-idle", "llama-server idle".to_string()),
        ServerStatus::Starting(_) => ("dot-busy", "Starting llama-server…".to_string()),
        ServerStatus::Ready { model, .. } => ("dot-ok", model.clone()),
        ServerStatus::Paused { .. } => ("dot-paused", "Paused for an image".to_string()),
        ServerStatus::Error(_) => ("dot-err", "llama-server error".to_string()),
    };

    rsx! {
        aside { class: "sidebar",
            nav { class: "side-nav",
                // Highlighted while a new, empty session is shown, like Claude's.
                button { class: if current_view == View::Chat && !searching() && app.settings.read().is_none() && app.session.read().is_empty() { "side-item active" } else { "side-item" },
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
                if !pinned.is_empty() {
                    div { class: "side-group side-pinned",
                        div { class: "group-label static", span { "Pinned" } }
                        for s in pinned.into_iter() {
                            SessionRow { key: "{s.id}", s: s.clone(), renaming }
                        }
                    }
                }
                for (project, items) in groups.into_iter() {
                    {
                        let name = actions::folder_name(&project);
                        let path = if crate::scratch::is_no_folder(&project) { "Sessions without a project folder".to_string() } else { project.display().to_string() };
                        let is_collapsed = collapsed.read().contains(&project);
                        let show_all = expanded.read().contains(&project) || !query.read().is_empty();
                        let total = items.len();
                        let p1 = project.clone();
                        let p2 = project.clone();
                        let p3 = project.clone();
                        rsx! {
                            div { key: "{project.display()}", class: "side-group",
                                // Like Claude's: the folder's name folds the group, and a
                                // + at the right starts a new session in that folder.
                                div { class: "group-head",
                                    button { class: "group-label", title: "{path}",
                                        onclick: move |_| { let mut c = collapsed.write(); if !c.remove(&p1) { c.insert(p1.clone()); } },
                                        span { class: "group-name", "{name}" }
                                        Icon { name: if is_collapsed { "chevron-right" } else { "chevron-down" }, size: 14 }
                                    }
                                    button { class: "group-add", title: "New session in {name}", "aria-label": "New session in {name}",
                                        onclick: move |_| actions::new_session(app, Some(p3.clone())),
                                        Icon { name: "plus", size: 16 }
                                    }
                                }
                                if !is_collapsed {
                                    for s in items.into_iter().take(if show_all { usize::MAX } else { PER_GROUP }) {
                                        SessionRow { key: "{s.id}", s: s.clone(), renaming }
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
                    if on_api {
                        "OpenRouter"
                    } else if on_strata {
                        "Strata "
                        span { class: "mono", "{strata_version.as_deref().unwrap_or(\"\")}" }
                    } else {
                        "llama.cpp "
                        span { class: "mono", "{installed.as_deref().map(short).unwrap_or(\"not built\")}" }
                    }
                }
            }
        }
    }
}

/// One session in the sidebar, with its "…" menu (or the rename field).
#[component]
fn SessionRow(s: SessionSummary, renaming: Signal<Option<(String, String)>>) -> Element {
    let app = use_app();
    let current_id = (app.session_id)();
    // The session whose run is active (shown or not), and whether it waits for
    // the user.
    let status = (app.live_status)().filter(|(id, _)| *id == s.id).map(|(_, w)| w);
    let active = s.id == current_id && *app.view.read() == View::Chat;
    let menu_id = format!("s-{}", s.id);
    let menu_open = app.menu.read().as_deref() == Some(menu_id.as_str());
    let editing = renaming.read().as_ref().filter(|(i, _)| i == &s.id).map(|(_, t)| t.clone());
    let mut class = String::from("side-session");
    if active {
        class.push_str(" active");
    }
    if menu_open {
        class.push_str(" menu-open");
    }
    // The running session can't be copied mid-turn or deleted under the agent.
    let can_fork = status.is_none();
    let can_delete = status.is_none();
    let pinned = s.pinned;

    let id = s.id.clone();
    let open = move |_| actions::open_session(app, &id);
    let id = s.id.clone();
    let pin = move || actions::set_pinned(app, &id, !pinned);
    let (id, title) = (s.id.clone(), s.title.clone());
    let mut rename = move || {
        renaming.set(Some((id.clone(), title.clone())));
        document::eval("setTimeout(() => { const i = document.querySelector('.side-rename'); i?.focus(); i?.select(); }, 30)");
    };
    let id = s.id.clone();
    let fork = move || if can_fork { actions::fork_session(app, &id) };
    let id = s.id.clone();
    let delete = move || if can_delete { actions::confirm_delete(app, &id) };
    let (mut pin2, mut rename2, mut fork2, mut delete2) = (pin.clone(), rename.clone(), fork.clone(), delete.clone());
    let mut menu = app.menu;
    let id_r = s.id.clone();

    rsx! {
        div { class: "{class}", onclick: open,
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
                span { class: "side-session-title", title: "{s.title}", "{s.title}" }
            }
            match status {
                Some(true) => rsx! { span { class: "side-status", title: "Waiting for your answer", span { class: "step-dot wait" } } },
                Some(false) => rsx! { span { class: "side-status", title: "Running", Spinner {} } },
                None => rsx! {},
            }
            div { class: "side-session-menu", onclick: move |e: MouseEvent| e.stop_propagation(),
                Popover { id: menu_id.clone(), placement: "float",
                    trigger: rsx! { button { class: "dots-btn", title: "More options", Icon { name: "dots", size: 16 } } },
                    div { class: "menu-keys", tabindex: "0",
                        onkeydown: move |e: KeyboardEvent| {
                            let Key::Character(c) = e.key() else { return };
                            let act: &mut dyn FnMut() = match c.to_lowercase().as_str() {
                                "p" => &mut pin2,
                                "r" => &mut rename2,
                                "f" => &mut fork2,
                                "d" => &mut delete2,
                                _ => return,
                            };
                            e.prevent_default();
                            menu.set(None);
                            act();
                        },
                        MenuItem { label: if pinned { "Unpin" } else { "Pin" }, hint: "P", onclick: move |_| pin() }
                        MenuItem { label: "Rename", hint: "R", onclick: move |_| rename() }
                        MenuItem { label: "Fork", hint: "F", disabled: !can_fork, onclick: move |_| fork() }
                        MenuSeparator {}
                        MenuItem { label: "Delete", hint: "D", danger: true, disabled: !can_delete, onclick: move |_| delete() }
                    }
                }
            }
        }
    }
}

/// "Delete session?" dialog for `app.confirm_delete`.
#[component]
pub fn ConfirmDelete() -> Element {
    let app = use_app();
    let mut confirm = app.confirm_delete;
    let Some(id) = confirm() else { return rsx! {} };
    let title = app.sessions.read().iter().find(|s| s.id == id).map(|s| s.title.clone())
        .unwrap_or_else(|| app.session.read().title.clone());
    let id2 = id.clone();
    let delete = move || {
        confirm.set(None);
        actions::delete_session(app, &id2);
    };
    let mut delete2 = delete.clone();
    let mut delete3 = delete.clone();
    document::eval("setTimeout(() => document.querySelector('.confirm-modal .btn.danger-fill')?.focus(), 30)");
    rsx! {
        div { class: "modal-backdrop", onclick: move |_| confirm.set(None),
            div { class: "modal confirm-modal", onclick: move |e: MouseEvent| e.stop_propagation(),
                onkeydown: move |e: KeyboardEvent| {
                    if e.key() == Key::Escape { confirm.set(None); }
                    else if e.key() == Key::Enter { e.prevent_default(); delete2(); }
                },
                div { class: "confirm-title", "Delete session?" }
                div { class: "confirm-text",
                    "“{title}” will be permanently deleted. This can’t be undone."
                }
                div { class: "confirm-actions",
                    button { class: "btn", onclick: move |_| confirm.set(None), "Cancel" }
                    button { class: "btn danger-fill", onclick: move |_| delete3(), "Delete" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Local;

    fn summary(id: &str, title: &str, project: &str, pinned: bool) -> SessionSummary {
        SessionSummary { id: id.into(), title: title.into(), project: project.into(), updated: Local::now(), pinned }
    }

    #[test]
    fn pinned_sessions_get_their_own_group() {
        let list = vec![
            summary("a", "Parser fix", "/p1", false),
            summary("b", "Docs", "/p2", true),
            summary("c", "Parser tests", "/p1", false),
            summary("d", "Parser pinned", "/p2", true),
        ];
        let none = std::path::Path::new("/s/scratch");
        let (pinned, groups) = group_sessions(&list, "", none);
        assert_eq!(pinned.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["b", "d"]);
        assert_eq!(groups.len(), 1, "/p2 has only pinned sessions");
        assert_eq!(groups[0].1.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["a", "c"]);

        let (pinned, groups) = group_sessions(&list, "parser", none);
        assert_eq!(pinned.len(), 1);
        assert_eq!(groups[0].1.len(), 2);
    }

    #[test]
    fn sessions_without_a_folder_share_a_group() {
        let none = std::path::Path::new("/s/scratch");
        let list = vec![
            summary("a", "Chat", "/s/scratch/a", false),
            summary("b", "Parser", "/p1", false),
            summary("c", "Other chat", "/s/scratch/c", false),
        ];
        let (_, groups) = group_sessions(&list, "", none);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].0, none);
        assert_eq!(groups[0].1.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["a", "c"]);
        assert_eq!(groups[1].0, std::path::Path::new("/p1"));
    }
}
