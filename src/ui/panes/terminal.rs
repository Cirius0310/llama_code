//! Terminal pane: shell tabs that run commands in the project (non-interactive),
//! with live output, history (Up/Down), Ctrl+C to stop and Ctrl+L to clear.

use std::path::Path;

use dioxus::prelude::*;
use dioxus::core::spawn_forever;
use serde_json::json;

use super::PaneHeader;
use crate::tools::bash;
use crate::tools::tasks::{TaskStatus, registry};
use crate::ui::icons::Icon;
use crate::ui::state::{AppState, Core, TermEntry, term_owner, use_app, use_core};
use crate::ui::widgets::{MenuItem, MenuSeparator, Popover, set_input_value};

/// Focus the prompt (or, while a command runs, the element that takes Ctrl+C).
const FOCUS_INPUT: &str = "setTimeout(() => (document.getElementById('term-keys') || document.getElementById('term-input'))?.focus(), 0)";
/// Focus the prompt once a finished command's output is on screen.
const FOCUS_PROMPT: &str = "setTimeout(() => document.getElementById('term-input')?.focus(), 30)";

/// `user@host`, as a shell prompt shows it.
fn user_host() -> String {
    let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
    let mut buf = [0u8; 256];
    // SAFETY: the buffer is valid for its length; gethostname NUL-terminates on success.
    let host = if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } == 0 {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).to_string()
    } else {
        "localhost".into()
    };
    format!("{user}@{host}")
}

/// Directory as a prompt shows it (`~` for the home folder).
pub fn prompt_path(p: &Path) -> String {
    if let Some(home) = dirs::home_dir()
        && let Ok(rest) = p.strip_prefix(&home)
    {
        return if rest.as_os_str().is_empty() {
            "~".into()
        } else {
            format!("~/{}", rest.display())
        };
    }
    p.display().to_string()
}

fn base_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "/".into())
}

#[component]
fn Prompt(who: String, cwd: String) -> Element {
    rsx! {
        span { class: "t-user", "{who}" }
        span { ":" }
        span { class: "t-path", "{cwd}" }
        span { "$ " }
    }
}

#[component]
pub fn TerminalPane(wide: bool, on_expand: EventHandler<MouseEvent>) -> Element {
    let app = use_app();
    let core = use_core();
    let mut term = app.terminal;
    let mut input = use_signal(String::new);
    let mut hist_pos = use_signal(|| None::<usize>);
    let who = use_hook(user_host);
    let _rev = app.tasks_rev.read();
    let project = app.session.read().project.clone();

    // Copy only the tab on screen (and the tab ids), not every tab's history.
    let (active, tab, tab_ids) = {
        let state = term.read();
        let active = state.active.min(state.tabs.len().saturating_sub(1));
        let ids: Vec<u64> = state.tabs.iter().map(|t| t.id).collect();
        (active, state.tabs.get(active).cloned(), ids)
    };
    let Some(tab) = tab else {
        return rsx! {};
    };
    let tab_id = tab.id;
    let cwd_of = {
        let core = core.clone();
        let project = project.clone();
        move |id: u64| {
            core.terminal_context(id, &project)
                .cwd
                .lock()
                .unwrap()
                .clone()
        }
    };
    let cwd = cwd_of(tab_id);
    let tab_names: Vec<(u64, String)> = tab_ids
        .iter()
        .map(|&id| (id, base_name(&cwd_of(id))))
        .collect();
    let busy = tab.running;
    let live = registry()
        .latest(&term_owner(tab_id))
        .filter(|t| t.status() == TaskStatus::Running)
        .map(|t| t.output_tail(64 * 1024));

    let stop = move || {
        if let Some(t) = registry().latest(&term_owner(tab_id)) {
            t.request_stop();
        }
        document::eval(FOCUS_INPUT);
    };
    let mut clear = move || {
        if let Some(t) = term.write().tab_mut(tab_id) {
            t.entries.clear();
        }
    };
    let run_cmd = {
        let core = core.clone();
        move || {
            let cmd = input().trim().to_string();
            if busy {
                return;
            }
            input.set(String::new());
            hist_pos.set(None);
            set_input_value("term-input", "");
            if cmd.is_empty() {
                return;
            }
            if cmd == "clear" {
                clear();
                return;
            }
            let ctx = core.terminal_context(tab_id, &app.session.read().project);
            let shown_cwd = prompt_path(&ctx.cwd.lock().unwrap());
            if let Some(t) = term.write().tab_mut(tab_id) {
                t.entries.push(TermEntry {
                    command: cmd.clone(),
                    cwd: shown_cwd,
                    output: None,
                    is_error: false,
                });
                if t.history.last() != Some(&cmd) {
                    t.history.push(cmd.clone());
                }
                t.running = true;
            }
            spawn_forever(async move {
                let res = tokio::spawn(async move {
                    bash::run(&json!({"command": cmd, "timeout_ms": 600000}), &ctx).await
                })
                .await;
                let (out, err) = match res {
                    Ok(o) => (o.content, o.is_error),
                    Err(e) => (e.to_string(), true),
                };
                if let Some(t) = term.write().tab_mut(tab_id) {
                    if let Some(last) = t.entries.last_mut() {
                        let out = out.strip_prefix("(no output)").unwrap_or(&out);
                        last.output = Some(out.trim_start_matches('\n').to_string());
                        last.is_error = err;
                    }
                    t.running = false;
                }
                document::eval(FOCUS_PROMPT);
            });
        }
    };
    let history = tab.history.clone();
    let mut recall = move |up: bool| {
        if history.is_empty() {
            return;
        }
        let pos = match (hist_pos(), up) {
            (None, true) => Some(history.len() - 1),
            (None, false) => None,
            (Some(p), true) => Some(p.saturating_sub(1)),
            (Some(p), false) if p + 1 < history.len() => Some(p + 1),
            (Some(_), false) => None,
        };
        hist_pos.set(pos);
        let text = pos.map(|p| history[p].clone()).unwrap_or_default();
        set_input_value("term-input", &text);
        input.set(text);
    };
    let n_tabs = tab_names.len();

    rsx! {
        PaneHeader {
            title: rsx! {
                span { class: "term-title", "Terminal" }
                div { class: "term-tabs",
                    for (i, (id, name)) in tab_names.into_iter().enumerate() {
                        div { key: "{id}", class: if i == active { "term-tab active" } else { "term-tab" },
                            onclick: move |_| { term.write().active = i; document::eval(FOCUS_INPUT); },
                            span { class: "term-cwd", "{name}" }
                            if n_tabs > 1 {
                                button { class: "term-tab-x", title: "Close tab",
                                    onclick: {
                                        let core = core.clone();
                                        move |e: MouseEvent| {
                                            e.stop_propagation();
                                            close_tab(app, &core, id);
                                        }
                                    },
                                    Icon { name: "close", size: 12 }
                                }
                            }
                        }
                    }
                    button { class: "tb-btn small", title: "New terminal",
                        onclick: move |_| { term.write().add(); document::eval(FOCUS_INPUT); },
                        Icon { name: "plus", size: 16 }
                    }
                }
            },
            wide, on_expand,
            actions: rsx! {
                if busy {
                    button { class: "tb-btn small", title: "Interrupt", onclick: move |_| stop(), Icon { name: "stop", size: 15 } }
                }
                Popover { id: "term-menu", placement: "below-right",
                    trigger: rsx! { button { class: "tb-btn small", title: "More", Icon { name: "dots", size: 17 } } },
                    MenuItem { label: "Clear", hint: "Ctrl+L", onclick: move |_| clear() }
                    if busy {
                        MenuItem { label: "Interrupt", hint: "Ctrl+C", onclick: move |_| stop() }
                    }
                    MenuSeparator {}
                    MenuItem { label: "New terminal", onclick: move |_| term.write().add() }
                    if n_tabs > 1 {
                        MenuItem { label: "Close terminal", onclick: {
                            let core = core.clone();
                            move |_| close_tab(app, &core, tab_id)
                        } }
                    }
                }
            },
        }
        div { class: "pane-body term",
            onclick: move |_| { document::eval(&format!("if (!String(getSelection())) {FOCUS_INPUT}")); },
            div { class: "term-scroll",
                div { class: "term-inner",
                    for (i, e) in tab.entries.iter().cloned().enumerate() {
                        div { key: "{tab_id}-{i}", class: "term-entry",
                            div { class: "term-cmd", Prompt { who: who.clone(), cwd: e.cwd.clone() } "{e.command}" }
                            match e.output {
                                None => rsx! {
                                    if let Some(o) = live.clone().filter(|o| !o.is_empty()) { pre { class: "term-out", "{o}" } }
                                    span { class: "term-running" }
                                },
                                Some(o) if o.is_empty() => rsx! {},
                                Some(o) => rsx! { pre { class: if e.is_error { "term-out err" } else { "term-out" }, "{o}" } },
                            }
                        }
                    }
                    div { class: if busy { "term-input-row hidden" } else { "term-input-row" },
                        Prompt { who: who.clone(), cwd: prompt_path(&cwd) }
                        input { class: "term-input", id: "term-input", key: "{tab_id}",
                            spellcheck: false, autocomplete: "off",
                            oninput: move |e| input.set(e.value()),
                            onkeydown: {
                                let mut run_cmd = run_cmd.clone();
                                move |e: KeyboardEvent| {
                                    let ctrl = e.modifiers().ctrl();
                                    match e.key() {
                                        Key::Enter => run_cmd(),
                                        Key::ArrowUp => { e.prevent_default(); recall(true) }
                                        Key::ArrowDown => { e.prevent_default(); recall(false) }
                                        Key::Character(c) if ctrl && c.eq_ignore_ascii_case("l") => { e.prevent_default(); clear() }
                                        _ => {}
                                    }
                                }
                            },
                        }
                    }
                }
            }
            // Ctrl+C while a command runs (the input is hidden then).
            if busy {
                div { class: "term-keys", tabindex: "0", id: "term-keys",
                    onmounted: move |e| async move { let _ = e.data().set_focus(true).await; },
                    onkeydown: move |e: KeyboardEvent| {
                        if e.modifiers().ctrl() && matches!(e.key(), Key::Character(ref c) if c.eq_ignore_ascii_case("c")) {
                            stop();
                        }
                    },
                }
            }
        }
    }
}

/// Close a terminal tab (stopping what runs in it).
fn close_tab(app: AppState, core: &Core, id: u64) {
    if let Some(t) = registry().latest(&term_owner(id))
        && t.status() == TaskStatus::Running
    {
        t.request_stop();
    }
    core.term_ctx.lock().unwrap().remove(&id);
    let mut term = app.terminal;
    let mut s = term.write();
    if s.tabs.len() <= 1 {
        return;
    }
    if let Some(i) = s.tabs.iter().position(|t| t.id == id) {
        s.tabs.remove(i);
        if s.active >= s.tabs.len() || s.active > i {
            s.active = s.active.saturating_sub(1).min(s.tabs.len() - 1);
        }
    }
    document::eval(FOCUS_PROMPT);
}
